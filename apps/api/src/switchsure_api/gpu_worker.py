"""Private mTLS worker. Run with python -m switchsure_api.gpu_worker."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from threading import BoundedSemaphore

import uvicorn
from fastapi import FastAPI, Request, Response
from starlette.concurrency import run_in_threadpool
from switchsure_core.secure_transport import SecureTransportError

from .audio_transport import (
    JOB_HEADER,
    JOB_ID,
    MAX_WIRE_BYTES,
    MEDIA_TYPE,
    MODEL_DIGEST,
    MODEL_REVISION,
    WORKER_PATH,
    EnvelopeMailbox,
    GpuTranscript,
    bounded_body,
    decode_envelope,
    encode_envelope,
    validate_wav,
)


def create_worker(
    mailbox: EnvelopeMailbox,
    infer: Callable[[bytes, str], str],
    backend_ready: Callable[[], bool],
) -> FastAPI:
    """One native GPU call per worker process, including calls outliving an API deadline."""
    slot = BoundedSemaphore(1)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            mailbox.close()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.get("/health/ready")
    def ready() -> Response:
        try:
            available = backend_ready()
        except Exception:
            available = False
        return Response(status_code=200 if available else 503)

    def execute(wire: bytes, job_id: str) -> bytes:
        envelope = decode_envelope(wire)
        pcm = mailbox.consume(envelope, f"gpu.{job_id}")
        validate_wav(pcm)
        result = GpuTranscript(text=infer(pcm, job_id), model_revision=MODEL_REVISION)
        reply = mailbox.codec.seal(
            result.model_dump_json().encode(),
            audience=f"result.{envelope.metadata.message_id}",
            ttl=timedelta(minutes=1),
        )
        return encode_envelope(reply)

    @app.post(WORKER_PATH)
    async def transcribe(request: Request) -> Response:
        job_id = request.headers.get(JOB_HEADER, "")
        if not JOB_ID.fullmatch(job_id):
            return Response(status_code=422)
        if not slot.acquire(blocking=False):
            return Response(status_code=503)
        try:
            wire = await bounded_body(request, MAX_WIRE_BYTES, MEDIA_TYPE)
            encrypted = await run_in_threadpool(execute, wire, job_id)
            return Response(encrypted, media_type=MEDIA_TYPE, headers={"Cache-Control": "no-store"})
        except (SecureTransportError, ValueError):
            return Response(status_code=422)
        except Exception:
            # Model exceptions can contain user content or a local model path.
            return Response(status_code=503)
        finally:
            slot.release()

    return app


def load_gpu_worker(model_snapshot: Path) -> FastAPI:
    from switchsure_eval.whisper_benchmark import hash_directory
    from switchsure_ml.asr_contracts import AsrRequest, AudioSource
    from switchsure_ml.worker_adapters import FasterWhisperWorkerAdapter, FasterWhisperWorkerConfig

    if not model_snapshot.is_absolute() or hash_directory(model_snapshot) != MODEL_DIGEST:
        raise ValueError("GPU model snapshot digest verification failed")
    adapter = FasterWhisperWorkerAdapter(
        FasterWhisperWorkerConfig(
            model_snapshot=model_snapshot,
            snapshot_id=MODEL_REVISION,
            model_name="large-v3-turbo",
            device="cuda",
            compute_type="float16",
        )
    )
    if not adapter.ready():
        raise RuntimeError("pinned CUDA model unavailable")

    from switchsure_core import CancellationToken

    def infer(audio: bytes, job_id: str) -> str:
        command = AsrRequest(job_id, job_id, AudioSource(data=audio, media_type="audio/wav"))
        return adapter(command, CancellationToken()).transcript

    return create_worker(EnvelopeMailbox.from_env(), infer, adapter.ready)


def main() -> None:
    from switchsure_core.managed_identity import worker_server_ssl_options

    tls = worker_server_ssl_options(
        *(
            Path(os.environ[name])
            for name in (
                "SWITCHSURE_WORKER_CA_FILE",
                "SWITCHSURE_WORKER_CERT_FILE",
                "SWITCHSURE_WORKER_KEY_FILE",
            )
        )
    )
    app = load_gpu_worker(Path(os.environ["SWITCHSURE_MODEL_SNAPSHOT"]))
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8443,
        access_log=False,
        workers=1,
        limit_concurrency=16,
        proxy_headers=False,
        **tls,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
