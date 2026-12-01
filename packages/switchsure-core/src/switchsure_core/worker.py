"""Model-neutral bounded inference worker runtime.

Payloads and results remain inside the existing ephemeral queue. Runtime
status contains only lifecycle counts, safe reason codes, and version data.
Late output is discarded after timeout or owner cancellation.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from threading import BoundedSemaphore, Event, RLock
from typing import TypeVar
from uuid import uuid4

from .jobs import InvalidJobTransitionError, PilotJobQueue

PayloadT = TypeVar("PayloadT")
ResultT = TypeVar("ResultT")


class WorkerState(StrEnum):
    READY = "ready"
    DEGRADED = "degraded"
    DRAINING = "draining"
    STOPPED = "stopped"


class InferenceRuntimeError(RuntimeError):
    """Base class for safe, content-free runtime failures."""


class InferenceCancelledError(InferenceRuntimeError):
    """Raised after cooperative inference cancellation."""


class InferenceBackendUnavailableError(InferenceRuntimeError):
    """Raised when the configured model backend is unavailable."""


@dataclass(frozen=True, slots=True)
class WorkerVersions:
    runtime: str
    backend: str
    model: str
    model_revision: str | None = None
    calibrator: str | None = None
    policy: str | None = None

    def __post_init__(self) -> None:
        if any(not value.strip() for value in (self.runtime, self.backend, self.model)):
            raise ValueError("runtime, backend, and model versions cannot be blank")


@dataclass(frozen=True, slots=True)
class WorkerReadiness:
    state: WorkerState
    accepting_work: bool
    queue_healthy: bool
    backend_ready: bool
    active_jobs: int
    queue_capacity: int
    executing_calls: int
    execution_capacity: int
    versions: WorkerVersions
    reason_code: str | None = None


class CancellationToken:
    """Thread-safe cooperative cancellation signal with safe representation."""

    __slots__ = ("_event",)

    def __init__(self) -> None:
        self._event = Event()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> None:
        self._event.set()

    def raise_if_cancelled(self) -> None:
        if self.is_cancelled:
            raise InferenceCancelledError("inference was cancelled")


@dataclass(frozen=True, slots=True)
class InferenceContext:
    attempt: int
    deadline: datetime
    cancellation: CancellationToken = field(repr=False)

    def raise_if_cancelled(self) -> None:
        self.cancellation.raise_if_cancelled()


type InferenceProcessor[PayloadT, ResultT] = Callable[[PayloadT, InferenceContext], ResultT]


def _utc_now() -> datetime:
    return datetime.now(UTC)


class BoundedInferenceWorker[PayloadT, ResultT]:
    """Execute ephemeral jobs with bounded concurrency and fail-closed output."""

    def __init__(
        self,
        queue: PilotJobQueue[PayloadT, ResultT],
        *,
        processor: InferenceProcessor[PayloadT, ResultT],
        versions: WorkerVersions,
        backend_ready: Callable[[], bool],
        execution_timeout: timedelta = timedelta(seconds=30),
        heartbeat_interval: timedelta = timedelta(seconds=5),
        execution_capacity: int = 1,
        clock: Callable[[], datetime] = _utc_now,
        worker_id: str | None = None,
    ) -> None:
        if execution_timeout <= timedelta(0):
            raise ValueError("execution_timeout must be positive")
        if heartbeat_interval <= timedelta(0):
            raise ValueError("heartbeat_interval must be positive")
        if heartbeat_interval >= execution_timeout:
            raise ValueError("heartbeat_interval must be shorter than execution_timeout")
        if not 1 <= execution_capacity <= 128:
            raise ValueError("execution_capacity must be between 1 and 128")
        self._queue = queue
        self._processor = processor
        self._versions = versions
        self._backend_ready = backend_ready
        self._execution_timeout = execution_timeout
        self._heartbeat_interval = heartbeat_interval
        self._execution_capacity = execution_capacity
        self._clock = clock
        self._worker_id = worker_id or f"worker-{uuid4().hex}"
        self._slots = BoundedSemaphore(execution_capacity)
        self._executor = ThreadPoolExecutor(
            max_workers=execution_capacity,
            thread_name_prefix="switchsure-inference",
        )
        self._lock = RLock()
        self._inflight: set[Future[ResultT]] = set()
        self._tokens: dict[Future[ResultT], CancellationToken] = {}
        self._draining = False
        self._stopped = False

    @property
    def readiness(self) -> WorkerReadiness:
        queue_healthy = self._queue.healthcheck()
        backend_ready = self._safe_backend_ready()
        load = self._queue.load()
        with self._lock:
            executing = len(self._inflight)
            stopped = self._stopped
            draining = self._draining
        saturated = executing >= self._execution_capacity
        accepting = (
            queue_healthy and backend_ready and not stopped and not draining and not saturated
        )
        if stopped:
            state, reason = WorkerState.STOPPED, "worker_stopped"
        elif draining:
            state, reason = WorkerState.DRAINING, "worker_draining"
        elif not queue_healthy:
            state, reason = WorkerState.DEGRADED, "queue_unavailable"
        elif not backend_ready:
            state, reason = WorkerState.DEGRADED, "backend_unavailable"
        elif saturated:
            state, reason = WorkerState.DEGRADED, "execution_capacity_exhausted"
        else:
            state, reason = WorkerState.READY, None
        return WorkerReadiness(
            state=state,
            accepting_work=accepting,
            queue_healthy=queue_healthy,
            backend_ready=backend_ready,
            active_jobs=load.active,
            queue_capacity=load.capacity,
            executing_calls=executing,
            execution_capacity=self._execution_capacity,
            versions=self._versions,
            reason_code=reason,
        )

    def run_next(self) -> bool:
        """Process at most one lease; false means no slot or job was available."""

        if not self._slots.acquire(blocking=False):
            return False
        try:
            with self._lock:
                unavailable = (
                    self._draining
                    or self._stopped
                    or len(self._inflight) >= self._execution_capacity
                )
            if unavailable:
                return False
            lease = self._queue.lease_next(worker_id=self._worker_id)
            if lease is None:
                return False
            if not self._safe_backend_ready():
                self._queue.fail(
                    job_id=lease.job_id,
                    worker_id=self._worker_id,
                    error_code="model_unavailable",
                )
                return True

            context = InferenceContext(
                attempt=lease.attempt,
                deadline=self._now() + self._execution_timeout,
                cancellation=CancellationToken(),
            )
            future = self._executor.submit(self._processor, lease.payload, context)
            with self._lock:
                self._inflight.add(future)
                self._tokens[future] = context.cancellation
                # The processor can start before this registration. If shutdown won that race,
                # propagate its cancellation to the newly registered call before awaiting it.
                if self._stopped:
                    context.cancellation.cancel()
            future.add_done_callback(self._forget_future)
            self._await_result(lease.job_id, future, context)
            return True
        finally:
            self._slots.release()

    def drain(self) -> None:
        with self._lock:
            self._draining = True

    def shutdown(self, *, wait: bool = False) -> None:
        with self._lock:
            self._draining = True
            self._stopped = True
            tokens = tuple(self._tokens.values())
        for token in tokens:
            token.cancel()
        self._executor.shutdown(wait=wait, cancel_futures=True)

    def _await_result(
        self,
        job_id: str,
        future: Future[ResultT],
        context: InferenceContext,
    ) -> None:
        while True:
            remaining = (context.deadline - self._now()).total_seconds()
            if remaining <= 0:
                context.cancellation.cancel()
                future.cancel()
                self._safe_fail(job_id, "model_timeout")
                return
            try:
                result = future.result(
                    timeout=min(remaining, self._heartbeat_interval.total_seconds())
                )
            except TimeoutError:
                if context.cancellation.is_cancelled:
                    future.cancel()
                    self._safe_fail(job_id, "inference_cancelled")
                    return
                try:
                    self._queue.renew_lease(job_id=job_id, worker_id=self._worker_id)
                except InvalidJobTransitionError:
                    context.cancellation.cancel()
                    future.cancel()
                    return
                continue
            except InferenceCancelledError:
                self._safe_fail(job_id, "inference_cancelled")
                return
            except InferenceBackendUnavailableError:
                self._safe_fail(job_id, "model_unavailable")
                return
            except Exception:
                self._safe_fail(job_id, "inference_failed")
                return
            try:
                self._queue.complete(
                    job_id=job_id,
                    worker_id=self._worker_id,
                    result=result,
                )
            except InvalidJobTransitionError:
                context.cancellation.cancel()
            return

    def _safe_fail(self, job_id: str, error_code: str) -> None:
        with suppress(InvalidJobTransitionError):
            self._queue.fail(
                job_id=job_id,
                worker_id=self._worker_id,
                error_code=error_code,
            )

    def _safe_backend_ready(self) -> bool:
        try:
            return bool(self._backend_ready())
        except Exception:
            return False

    def _now(self) -> datetime:
        value = self._clock()
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("clock must return a timezone-aware datetime")
        return value.astimezone(UTC)

    def _forget_future(self, future: Future[ResultT]) -> None:
        with self._lock:
            self._inflight.discard(future)
            self._tokens.pop(future, None)


__all__ = [
    "BoundedInferenceWorker",
    "CancellationToken",
    "InferenceBackendUnavailableError",
    "InferenceCancelledError",
    "InferenceContext",
    "InferenceProcessor",
    "InferenceRuntimeError",
    "WorkerReadiness",
    "WorkerState",
    "WorkerVersions",
]
