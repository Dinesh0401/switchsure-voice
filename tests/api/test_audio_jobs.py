from __future__ import annotations

import io
import os
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from threading import Event, Thread

import pytest
from fastapi.testclient import TestClient
from switchsure_api.audio_jobs import AudioJobs
from switchsure_api.audio_transport import (
    JOB_HEADER,
    MAX_WAV_BYTES,
    MEDIA_TYPE,
    MODEL_REVISION,
    WORKER_PATH,
    AudioDispatch,
    EnvelopeMailbox,
    HttpsWorker,
    decode_envelope,
    encode_envelope,
    seal_audio,
)
from switchsure_api.gpu_worker import create_worker, load_gpu_worker
from switchsure_api.main import create_app
from switchsure_api.security import ApiKeyConfig, AuthMode, SecuritySettings
from switchsure_core import ALL_PERMISSIONS, Permission
from switchsure_core.secure_transport import EnvelopeNotFoundError, RotatingKeyRing

TOKEN = "a" * 40
OTHER = "b" * 40
JOB = "job_" + "1" * 32
OTHER_JOB = "job_" + "2" * 32
HEADERS = {"Authorization": "Bearer " + TOKEN, "Content-Type": "audio/wav"}
SETTINGS = SecuritySettings(
    AuthMode.AUTHENTICATED,
    (
        ApiKeyConfig("owner", TOKEN, ALL_PERMISSIONS),
        ApiKeyConfig("reader", OTHER, frozenset({Permission.READ_JOB.value})),
    ),
)


def waveform() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((1, 2, 16000, 100, "NONE", ""))
        out.writeframes(b"\x03\x04" * 100)
    return buf.getvalue()


@contextmanager
def boxes(tmp_path: Path) -> Iterator[tuple[EnvelopeMailbox, EnvelopeMailbox]]:
    keys = RotatingKeyRing({"k1": os.urandom(32)}, active_key_id="k1")
    client_box = EnvelopeMailbox(keys, tmp_path / "client.sqlite3")
    server_box = EnvelopeMailbox(keys, tmp_path / "server.sqlite3")
    try:
        yield client_box, server_box
    finally:
        client_box.close()
        server_box.close()


def test_audio_jobs_use_authenticated_encrypted_request_and_bound_result(tmp_path: Path) -> None:
    audio = waveform()
    threads: list[str] = []

    def infer(pcm: bytes, job_id: str) -> str:
        assert pcm == audio
        threads.append(job_id)
        return "fixture output"

    with (
        boxes(tmp_path) as (outbox, inbox),
        TestClient(create_worker(inbox, infer, lambda: True)) as gpu,
    ):

        def exchange(ticket: AudioDispatch) -> bytes:
            wire = encode_envelope(ticket.envelope)
            assert audio not in wire
            resp = gpu.post(
                WORKER_PATH,
                content=wire,
                headers={
                    JOB_HEADER: ticket.job_id,
                    "Content-Type": MEDIA_TYPE,
                },
            )
            assert resp.status_code == 200
            assert b"fixture output" not in resp.content
            with pytest.raises(EnvelopeNotFoundError):
                inbox.channel.fetch(ticket.envelope.metadata.message_id)
            return bytes(resp.content)

        jobs = AudioJobs(outbox, exchange, lambda: gpu.get("/health/ready").status_code == 200)
        with TestClient(
            create_app(audio_jobs=jobs, auto_process_jobs=False, security_settings=SETTINGS)
        ) as api:
            assert api.get("/health/ready").status_code == 200
            assert api.post("/v1/audio-jobs", content=audio).status_code == 401
            headers = {**HEADERS, "Idempotency-Key": "submission-01"}
            response = api.post("/v1/audio-jobs", headers=headers, content=audio)
            assert response.status_code == 202
            loc = "/v1/audio-jobs/" + response.json()["job_id"]
            assert (
                api.post("/v1/audio-jobs", headers=headers, content=audio).json() == response.json()
            )
            other = {**headers, "Authorization": "Bearer " + OTHER}
            assert api.post("/v1/audio-jobs", headers=other, content=audio).status_code == 403
            assert api.get(loc, headers=other).status_code == 404
            assert jobs.worker.run_next()
            result = api.get(loc, headers=HEADERS)
            assert result.headers["Cache-Control"] == "no-store"
            assert result.json()["result"] == {
                "model_revision": MODEL_REVISION,
                "text": "fixture output",
                "requires_review": True,
            }
            assert threads == [response.json()["job_id"]]
            assert not jobs.worker.run_next()
            assert api.post(loc + "/cancel", headers=HEADERS).status_code == 409


def test_worker_drops_invalid_replayed_and_unbound_messages(tmp_path: Path) -> None:
    calls = []

    def infer(_pcm: bytes, job: str) -> str:
        calls.append(job)
        return "fixture"

    with (
        boxes(tmp_path) as (outbox, inbox),
        TestClient(create_worker(inbox, infer, lambda: True)) as gpu,
    ):
        ticket = seal_audio(outbox, JOB, waveform())
        wire = encode_envelope(ticket.envelope)
        headers = {JOB_HEADER: JOB, "Content-Type": MEDIA_TYPE}
        assert (
            gpu.post(
                WORKER_PATH, headers={**headers, JOB_HEADER: OTHER_JOB}, content=wire
            ).status_code
            == 422
        )
        assert gpu.post(WORKER_PATH, headers=headers, content=b"invalid").status_code == 422
        assert gpu.post(WORKER_PATH, content=wire).status_code == 422
        assert gpu.post(WORKER_PATH, headers=headers, content=wire).status_code == 200
        assert gpu.post(WORKER_PATH, headers=headers, content=wire).status_code == 422
        assert calls == [JOB]
        with pytest.raises(EnvelopeNotFoundError):
            inbox.channel.fetch(ticket.envelope.metadata.message_id)


def test_invalid_audio_capacity_cancel_and_failed_response(tmp_path: Path) -> None:
    with boxes(tmp_path) as (outbox, inbox):

        def bad_exchange(_job: AudioDispatch) -> bytes:
            return encode_envelope(
                inbox.codec.seal(b"{}", audience="result.wrong", ttl=timedelta(seconds=10))
            )

        jobs = AudioJobs(outbox, bad_exchange, lambda: True)
        with pytest.raises(ValueError, match="authenticated"):
            create_app(
                audio_jobs=jobs, security_settings=SecuritySettings(AuthMode.ANONYMOUS_PILOT)
            )
        with TestClient(
            create_app(audio_jobs=jobs, auto_process_jobs=False, security_settings=SETTINGS)
        ) as api:
            for content, content_type in [
                (waveform(), "text/plain"),
                (b"xx", "audio/wav"),
                (bytes(88), "audio/wav"),
                (bytes(MAX_WAV_BYTES + 1), "audio/wav"),
            ]:
                res = api.post(
                    "/v1/audio-jobs",
                    headers={**HEADERS, "Content-Type": content_type},
                    content=content,
                )
                assert res.status_code == 422
            ids = [
                api.post("/v1/audio-jobs", headers=HEADERS, content=waveform()).json()["job_id"]
                for _ in range(8)
            ]
            assert (
                api.post("/v1/audio-jobs", headers=HEADERS, content=waveform()).status_code == 503
            )
            path = "/v1/audio-jobs/" + ids[0] + "/cancel"
            assert api.post(path, headers=HEADERS).json()["state"] == "cancelled"
            assert jobs.worker.run_next()
            failed = api.get("/v1/audio-jobs/" + ids[1], headers=HEADERS).json()
            assert (failed["state"], failed["error_code"], failed["result"]) == (
                "failed",
                "inference_failed",
                None,
            )


def test_worker_backpressure_and_failure_redaction(tmp_path: Path) -> None:
    running, release = Event(), Event()
    output = []

    def infer(_audio: bytes, _job: str) -> str:
        running.set()
        assert release.wait(5)
        raise RuntimeError("private model detail")

    with (
        boxes(tmp_path) as (outbox, inbox),
        TestClient(create_worker(inbox, infer, lambda: False)) as gpu,
    ):
        ticket = seal_audio(outbox, JOB, waveform())
        wire = encode_envelope(ticket.envelope)

        def call() -> None:
            output.append(
                gpu.post(
                    WORKER_PATH, content=wire, headers={JOB_HEADER: JOB, "Content-Type": MEDIA_TYPE}
                )
            )

        assert gpu.get("/health/ready").status_code == 503
        runner = Thread(target=call)
        runner.start()
        try:
            assert running.wait(5)
            call()
            assert output[0].status_code == 503
        finally:
            release.set()
            runner.join(5)
        assert output[1].status_code == 503
        assert output[1].text == ""
        with pytest.raises(EnvelopeNotFoundError):
            inbox.channel.fetch(ticket.envelope.metadata.message_id)


def test_runtime_requires_pinned_snapshot_and_https_origin(tmp_path: Path) -> None:
    import ssl

    with pytest.raises(ValueError, match="HTTPS origin"):
        HttpsWorker("http://worker.invalid", ssl.create_default_context)
    (tmp_path / "model.bin").write_bytes(b"fixture")
    with pytest.raises(ValueError, match="digest"):
        load_gpu_worker(tmp_path)
    with pytest.raises(ValueError, match="length"):
        decode_envelope(b"")
