from __future__ import annotations

import threading
import time
from datetime import timedelta
from pathlib import Path

from switchsure_core import (
    BoundedInferenceWorker,
    InferenceContext,
    JobState,
    PilotJobQueue,
    WorkerState,
    WorkerVersions,
)


def versions() -> WorkerVersions:
    return WorkerVersions(
        runtime="worker-v1",
        backend="fixture",
        model="fixture-model",
        model_revision="snapshot-123",
        calibrator="not-configured",
        policy="not-configured",
    )


def make_queue(tmp_path: Path) -> PilotJobQueue[str, str]:
    return PilotJobQueue(
        tmp_path / "worker.sqlite3",
        lease_timeout=timedelta(milliseconds=20),
    )


def test_worker_completes_ephemeral_job_and_reports_versions(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)

    def process(payload: str, context: InferenceContext) -> str:
        context.raise_if_cancelled()
        return payload.upper()

    worker = BoundedInferenceWorker(
        queue,
        processor=process,
        versions=versions(),
        backend_ready=lambda: True,
        heartbeat_interval=timedelta(milliseconds=5),
    )
    submitted = queue.submit(owner_id="owner", payload="private content")
    try:
        assert worker.readiness.state is WorkerState.READY
        assert worker.readiness.versions.model_revision == "snapshot-123"
        assert worker.run_next() is True
        assert queue.snapshot(owner_id="owner", job_id=submitted.job_id).state is JobState.SUCCEEDED
        assert queue.result(owner_id="owner", job_id=submitted.job_id) == "PRIVATE CONTENT"
        assert "private content" not in repr(worker.readiness)
    finally:
        worker.shutdown(wait=True)
        queue.close()


def test_unavailable_backend_fails_closed_without_calling_processor(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    called = False

    def process(_payload: str, _context: InferenceContext) -> str:
        nonlocal called
        called = True
        return "unsafe"

    worker = BoundedInferenceWorker(
        queue,
        processor=process,
        versions=versions(),
        backend_ready=lambda: False,
        heartbeat_interval=timedelta(milliseconds=5),
    )
    submitted = queue.submit(owner_id="owner", payload="private content")
    try:
        readiness = worker.readiness
        assert readiness.state is WorkerState.DEGRADED
        assert readiness.reason_code == "backend_unavailable"
        assert readiness.accepting_work is False
        assert worker.run_next() is True
        failed = queue.snapshot(owner_id="owner", job_id=submitted.job_id)
        assert failed.state is JobState.FAILED
        assert failed.error_code == "model_unavailable"
        assert called is False
    finally:
        worker.shutdown(wait=True)
        queue.close()


def test_timeout_cancels_cooperatively_and_holds_backpressure(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    release = threading.Event()
    saw_cancel = threading.Event()

    def process(_payload: str, context: InferenceContext) -> str:
        while not release.wait(0.002):
            if context.cancellation.is_cancelled:
                saw_cancel.set()
        return "late private result"

    worker = BoundedInferenceWorker(
        queue,
        processor=process,
        versions=versions(),
        backend_ready=lambda: True,
        execution_timeout=timedelta(milliseconds=20),
        heartbeat_interval=timedelta(milliseconds=5),
    )
    first = queue.submit(owner_id="owner", payload="private content")
    try:
        assert worker.run_next() is True
        assert saw_cancel.wait(0.2)
        failed = queue.snapshot(owner_id="owner", job_id=first.job_id)
        assert failed.state is JobState.FAILED
        assert failed.error_code == "model_timeout"
        assert worker.readiness.reason_code == "execution_capacity_exhausted"
        queue.submit(owner_id="owner", payload="second private content")
        assert worker.run_next() is False
    finally:
        release.set()
        time.sleep(0.01)
        worker.shutdown(wait=True)
        queue.close()


def test_owner_cancellation_invalidates_lease_and_discards_late_result(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    started = threading.Event()
    cancellation_seen = threading.Event()

    def process(_payload: str, context: InferenceContext) -> str:
        started.set()
        while not context.cancellation.is_cancelled:
            time.sleep(0.001)
        cancellation_seen.set()
        context.raise_if_cancelled()
        return "must not escape"

    worker = BoundedInferenceWorker(
        queue,
        processor=process,
        versions=versions(),
        backend_ready=lambda: True,
        execution_timeout=timedelta(seconds=1),
        heartbeat_interval=timedelta(milliseconds=5),
    )
    submitted = queue.submit(owner_id="owner", payload="private content")
    thread = threading.Thread(target=worker.run_next)
    thread.start()
    try:
        assert started.wait(0.2)
        queue.cancel(owner_id="owner", job_id=submitted.job_id)
        thread.join(0.5)
        assert not thread.is_alive()
        assert cancellation_seen.wait(0.2)
        cancelled = queue.snapshot(owner_id="owner", job_id=submitted.job_id)
        assert cancelled.state is JobState.CANCELLED
        assert cancelled.error_code == "cancelled_by_owner"
    finally:
        worker.shutdown(wait=True)
        queue.close()


def test_backend_probe_exceptions_are_safe_degraded_state(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)

    def broken_probe() -> bool:
        raise RuntimeError("private backend detail")

    worker = BoundedInferenceWorker(
        queue,
        processor=lambda payload, _context: payload,
        versions=versions(),
        backend_ready=broken_probe,
        heartbeat_interval=timedelta(milliseconds=5),
    )
    try:
        readiness = worker.readiness
        assert readiness.state is WorkerState.DEGRADED
        assert readiness.reason_code == "backend_unavailable"
        assert "private backend detail" not in repr(readiness)
    finally:
        worker.shutdown(wait=True)
        queue.close()


def test_shutdown_signals_active_processor_and_fails_job_closed(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    started = threading.Event()

    def process(_payload: str, context: InferenceContext) -> str:
        started.set()
        while True:
            context.raise_if_cancelled()
            time.sleep(0.001)

    worker = BoundedInferenceWorker(
        queue,
        processor=process,
        versions=versions(),
        backend_ready=lambda: True,
        execution_timeout=timedelta(seconds=1),
        heartbeat_interval=timedelta(milliseconds=5),
    )
    submitted = queue.submit(owner_id="owner", payload="private content")
    thread = threading.Thread(target=worker.run_next)
    thread.start()
    try:
        assert started.wait(0.2)
        worker.shutdown(wait=False)
        thread.join(0.5)
        assert not thread.is_alive()
        failed = queue.snapshot(owner_id="owner", job_id=submitted.job_id)
        assert failed.state is JobState.FAILED
        assert failed.error_code == "inference_cancelled"
        assert worker.readiness.state is WorkerState.STOPPED
    finally:
        queue.close()
