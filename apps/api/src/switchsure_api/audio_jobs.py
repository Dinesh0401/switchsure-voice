"""Owner-bound submission and lifecycle of encrypted audio jobs."""

from __future__ import annotations

import os
import ssl
from collections.abc import Awaitable, Callable
from datetime import timedelta
from pathlib import Path
from threading import BoundedSemaphore, Event, Thread

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from pydantic import BaseModel
from switchsure_core import (
    BoundedInferenceWorker,
    InferenceContext,
    InvalidJobTransitionError,
    JobNotFoundError,
    JobSnapshot,
    JobState,
    Permission,
    PilotJobQueue,
    Principal,
    PrincipalKind,
    QueueFullError,
    WorkerVersions,
)
from switchsure_core.secure_transport import SecureTransportError

from .audio_transport import (
    MAX_WAV_BYTES,
    MODEL_REVISION,
    AudioDispatch,
    EnvelopeMailbox,
    GpuTranscript,
    HttpsWorker,
    InvalidAudioInput,
    bounded_body,
    decode_envelope,
    seal_audio,
    validate_wav,
)


class AudioJobOut(BaseModel):
    job_id: str
    state: JobState
    error_code: str | None
    result: GpuTranscript | None = None


class AudioJobs:
    def __init__(
        self,
        mailbox: EnvelopeMailbox,
        exchange: Callable[[AudioDispatch], bytes],
        ready: Callable[[], bool],
        *,
        database: str = ":memory:",
    ) -> None:
        self.mailbox = mailbox
        self._exchange = exchange
        self._remote_ready = ready
        self.queue: PilotJobQueue[AudioDispatch, GpuTranscript] = PilotJobQueue(
            database, capacity=8
        )
        self.worker = BoundedInferenceWorker(
            self.queue,
            processor=self._dispatch,
            backend_ready=ready,
            versions=WorkerVersions(
                "audio-jobs-v1", "faster-whisper", "large-v3-turbo", MODEL_REVISION
            ),
            execution_timeout=timedelta(seconds=45),
            heartbeat_interval=timedelta(seconds=1),
        )
        self._stop = Event()
        self._runner = Thread(target=self._run, name="switchsure-audio-dispatch", daemon=True)

    @classmethod
    def from_env(cls, origin: str) -> AudioJobs:
        from switchsure_core.managed_identity import create_worker_client_context

        ca, cert, key = (
            Path(os.environ[name])
            for name in (
                "SWITCHSURE_WORKER_CA_FILE",
                "SWITCHSURE_WORKER_CERT_FILE",
                "SWITCHSURE_WORKER_KEY_FILE",
            )
        )

        def tls_context() -> ssl.SSLContext:
            return create_worker_client_context(ca, cert, key)

        tls_context()
        remote = HttpsWorker(origin, tls_context)
        mailbox = EnvelopeMailbox.from_env()
        try:
            return cls(mailbox, remote, remote.ready)
        except BaseException:
            mailbox.close()
            raise

    def submit(self, owner: str, audio: bytes, idempotency_key: str | None) -> AudioJobOut:
        validate_wav(audio)
        snapshot = self.queue.submit_with_factory(
            owner_id=owner,
            make_payload=lambda job_id: seal_audio(self.mailbox, job_id, audio),
            idempotency_key=idempotency_key,
            max_attempts=1,
        )
        return self._status(snapshot)

    def get(self, owner: str, job_id: str) -> AudioJobOut:
        snapshot = self.queue.snapshot(owner_id=owner, job_id=job_id)
        result = (
            self.queue.result(owner_id=owner, job_id=job_id)
            if snapshot.state is JobState.SUCCEEDED
            else None
        )
        return self._status(snapshot, result)

    def cancel(self, owner: str, job_id: str) -> AudioJobOut:
        return self._status(self.queue.cancel(owner_id=owner, job_id=job_id))

    def _status(self, job: JobSnapshot, result: GpuTranscript | None = None) -> AudioJobOut:
        return AudioJobOut(
            job_id=job.job_id, state=job.state, error_code=job.error_code, result=result
        )

    def _dispatch(self, dispatch: AudioDispatch, context: InferenceContext) -> GpuTranscript:
        context.raise_if_cancelled()
        response = decode_envelope(self._exchange(dispatch))
        message_id = dispatch.envelope.metadata.message_id
        result = self.mailbox.consume(response, f"result.{message_id}")
        context.raise_if_cancelled()
        return GpuTranscript.model_validate_json(result)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.queue.purge_expired()
            if not self.worker.run_next():
                self._stop.wait(0.2)

    def ready(self) -> bool:
        return self.worker.readiness.backend_ready and self.queue.healthcheck()

    def start(self) -> None:
        self._runner.start()

    def close(self) -> None:
        self._stop.set()
        # Let the leasing loop finish any current exchange before closing its queue.
        self.worker.drain()
        if self._runner.is_alive():
            self._runner.join()
        self.worker.shutdown(wait=True)
        self.queue.close()
        self.mailbox.close()


def register_audio_jobs(
    app: FastAPI,
    jobs: AudioJobs,
    authenticate: Callable[[Request], Awaitable[Principal]],
    authorize: Callable[[Principal, Permission], None],
) -> None:
    uploads = BoundedSemaphore(4)

    def owner(principal: Principal, permission: Permission) -> str:
        if principal.kind is not PrincipalKind.AUTHENTICATED:
            raise HTTPException(403, detail={"code": "permission_denied"})
        authorize(principal, permission)
        return principal.subject_id

    @app.post("/v1/audio-jobs", response_model=AudioJobOut, status_code=202, tags=["jobs"])
    async def submit_audio(
        request: Request,
        response: Response,
        principal: Principal = Depends(authenticate),  # noqa: B008
        idempotency_key: str | None = Header(
            default=None, min_length=8, max_length=128, alias="Idempotency-Key"
        ),
    ) -> AudioJobOut:
        principal_id = owner(principal, Permission.SUBMIT_JOB)
        if not uploads.acquire(blocking=False):
            raise HTTPException(503, detail={"code": "queue_full"})
        try:
            audio = await bounded_body(request, MAX_WAV_BYTES, "audio/wav")
            result = jobs.submit(principal_id, audio, idempotency_key)
            response.headers["Cache-Control"] = "no-store"
            return result
        except InvalidAudioInput as exc:
            raise HTTPException(422, detail={"code": "invalid_request"}) from exc
        except (QueueFullError, SecureTransportError) as exc:
            raise HTTPException(503, detail={"code": "queue_unavailable"}) from exc
        finally:
            uploads.release()

    @app.get("/v1/audio-jobs/{job_id}", response_model=AudioJobOut, tags=["jobs"])
    def read_audio(
        job_id: str,
        response: Response,
        principal: Principal = Depends(authenticate),  # noqa: B008
    ) -> AudioJobOut:
        try:
            result = jobs.get(owner(principal, Permission.READ_JOB), job_id)
            response.headers["Cache-Control"] = "no-store"
            return result
        except JobNotFoundError as exc:
            raise HTTPException(404, detail={"code": "job_not_found"}) from exc

    @app.post("/v1/audio-jobs/{job_id}/cancel", response_model=AudioJobOut, tags=["jobs"])
    def cancel_audio(
        job_id: str,
        principal: Principal = Depends(authenticate),  # noqa: B008
    ) -> AudioJobOut:
        try:
            return jobs.cancel(owner(principal, Permission.CANCEL_JOB), job_id)
        except JobNotFoundError as exc:
            raise HTTPException(404, detail={"code": "job_not_found"}) from exc
        except InvalidJobTransitionError as exc:
            raise HTTPException(409, detail={"code": "invalid_job_state"}) from exc
