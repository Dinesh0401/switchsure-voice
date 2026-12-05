"""SwitchSure HTTP application factory."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any, cast
from uuid import uuid4

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Request,
    Response,
    status,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from switchsure_core import (
    AuthenticationError,
    AuthenticationUnavailableError,
    AuthorizationDeniedError,
    AuthorizationPolicy,
    InvalidJobTransitionError,
    JobNotFoundError,
    JobResultUnavailableError,
    JobSnapshot,
    Permission,
    PilotJobQueue,
    Principal,
    QueueFullError,
    ScopeAuthorizationPolicy,
    analyze_transcript,
)

from .audio_jobs import AudioJobs, register_audio_jobs
from .job_service import EvidenceJobService
from .schemas import (
    AnalyzeEvidenceRequest,
    ApiErrorOut,
    HealthOut,
    JobStatusOut,
    TranscriptAssessmentOut,
)
from .security import AuthMode, SecurityContext, SecuritySettings, credential_for_headers

LOGGER = logging.getLogger("switchsure.api")
REQUEST_ID_HEADER = "X-Request-ID"
CAPABILITY_HEADER = "X-Job-Capability"
IDEMPOTENCY_HEADER = "Idempotency-Key"
SAFE_MESSAGES = {
    "invalid_request": "Please check the submitted fields and try again.",
    "authentication_required": "Valid authentication is required.",
    "authentication_unavailable": "Authentication is not configured for this deployment.",
    "permission_denied": "This identity is not permitted to perform that action.",
    "rate_limited": "Too many requests. Please retry shortly.",
    "invalid_evidence": "The supplied evidence could not be analyzed.",
    "job_not_found": "The job was not found.",
    "invalid_job_state": "The job cannot perform that action in its current state.",
    "queue_unavailable": "The job service is not ready.",
    "queue_full": "The service is busy. Please retry shortly.",
    "result_unavailable": "The temporary result is no longer available. Please retry the job.",
    "internal_error": "The request could not be completed safely.",
}


def _default_job_service() -> EvidenceJobService:
    path = os.environ.get("SWITCHSURE_JOB_DB_PATH", ":memory:")
    queue: PilotJobQueue[AnalyzeEvidenceRequest, TranscriptAssessmentOut] = PilotJobQueue(path)
    return EvidenceJobService(queue)


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", uuid4()))


def _error_response(
    request: Request,
    *,
    status_code: int,
    code: str,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    body = ApiErrorOut(
        code=code,
        message=SAFE_MESSAGES[code],
        request_id=_request_id(request),
    )
    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(mode="json"),
        headers=headers,
    )


def _job_status(
    snapshot: JobSnapshot,
    result: TranscriptAssessmentOut | None = None,
) -> JobStatusOut:
    return JobStatusOut(
        job_id=snapshot.job_id,
        state=snapshot.state.value,
        created_at=snapshot.created_at,
        updated_at=snapshot.updated_at,
        expires_at=snapshot.expires_at,
        attempts=snapshot.attempts,
        max_attempts=snapshot.max_attempts,
        retention_class=snapshot.retention_class.value,
        error_code=snapshot.error_code,
        result=result,
    )


def create_app(
    *,
    job_service: EvidenceJobService | None = None,
    auto_process_jobs: bool = True,
    security_settings: SecuritySettings | None = None,
    security_context: SecurityContext | None = None,
    authorization_policy: AuthorizationPolicy | None = None,
    audio_jobs: AudioJobs | None = None,
) -> FastAPI:
    if security_settings is not None and security_context is not None:
        raise ValueError("provide security_settings or security_context, not both")
    service = job_service or _default_job_service()
    context = security_context or SecurityContext.build(
        security_settings or SecuritySettings.from_env()
    )
    policy = authorization_policy or ScopeAuthorizationPolicy()
    gpu_origin = os.environ.get("SWITCHSURE_GPU_WORKER_URL")
    if audio_jobs is not None or gpu_origin:
        if context.settings.auth_mode is not AuthMode.AUTHENTICATED:
            raise ValueError("GPU audio jobs require authenticated API mode")
        if audio_jobs is None:
            assert gpu_origin
            audio_jobs = AudioJobs.from_env(gpu_origin)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if audio_jobs is not None and auto_process_jobs:
            audio_jobs.start()
        try:
            yield
        finally:
            if audio_jobs is not None:
                await run_in_threadpool(audio_jobs.close)

    app = FastAPI(
        title="SwitchSure Voice API",
        summary="Risk-aware multilingual transcript evidence API",
        version="0.1.0",
        docs_url="/docs",
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.job_service = service
    app.state.security_context = context

    async def authenticated_principal(request: Request) -> Principal:
        authorization = request.headers.get("Authorization")
        capability = request.headers.get(CAPABILITY_HEADER)
        try:
            credential = credential_for_headers(
                context.settings,
                authorization=authorization,
                capability=capability,
            )
            principal = context.authenticator.authenticate(credential)
        except AuthenticationUnavailableError as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"code": "authentication_unavailable"},
            ) from error
        except (AuthenticationError, ValueError) as error:
            headers = None
            if context.settings.auth_mode is AuthMode.AUTHENTICATED:
                headers = {"WWW-Authenticate": "Bearer"}
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"code": "authentication_required"},
                headers=headers,
            ) from error
        decision = context.rate_limiter.consume(principal)
        if not decision.allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={"code": "rate_limited"},
                headers={"Retry-After": str(decision.retry_after_seconds)},
            )
        request.state.principal = principal
        return principal

    def authorize(principal: Principal, permission: Permission) -> None:
        try:
            policy.authorize(principal, permission)
        except AuthorizationDeniedError as error:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"code": "permission_denied"},
            ) from error

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, _error: RequestValidationError) -> JSONResponse:
        return _error_response(
            request,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code="invalid_request",
        )

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, error: HTTPException) -> JSONResponse:
        code = "internal_error"
        detail = cast(object, error.detail)
        if isinstance(detail, dict):
            candidate = detail.get("code")
            if isinstance(candidate, str) and candidate in SAFE_MESSAGES:
                code = candidate
        return _error_response(
            request,
            status_code=error.status_code,
            code=code,
            headers=error.headers,
        )

    @app.middleware("http")
    async def attach_request_id(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = str(uuid4())
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers[REQUEST_ID_HEADER] = request_id
        LOGGER.info(
            "request_complete",
            extra={
                "request_id": request_id,
                "method": request.method,
                "route": request.url.path,
                "status_code": response.status_code,
            },
        )
        return response

    @app.get("/health/live", response_model=HealthOut, tags=["health"])
    async def live() -> HealthOut:
        return HealthOut(status="ok", service="switchsure-api")

    @app.get("/health/ready", response_model=HealthOut, tags=["health"])
    async def ready() -> HealthOut:
        if not service.ready or (
            audio_jobs is not None and not await run_in_threadpool(audio_jobs.ready)
        ):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"code": "queue_unavailable", "message": "Job metadata is unavailable."},
            )
        return HealthOut(status="ready", service="switchsure-api")

    @app.post(
        "/v1/demo/analyze-evidence",
        response_model=TranscriptAssessmentOut,
        status_code=status.HTTP_200_OK,
        tags=["demo"],
        summary="Analyze model-neutral word evidence without running an ASR model",
    )
    async def analyze_evidence(
        payload: AnalyzeEvidenceRequest,
        principal: Principal = Depends(authenticated_principal),  # noqa: B008
    ) -> TranscriptAssessmentOut:
        authorize(principal, Permission.ANALYZE_EVIDENCE)
        transcript_id = payload.transcript_id or str(uuid4())
        try:
            evidence, supplied_entities = payload.to_domain(transcript_id)
            result = analyze_transcript(evidence, supplied_entities=supplied_entities)
        except ValueError as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"code": "invalid_evidence", "message": str(error)},
            ) from error
        return TranscriptAssessmentOut.from_domain(result)

    @app.post(
        "/v1/jobs/analyze-evidence",
        response_model=JobStatusOut,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["jobs"],
    )
    async def submit_job(
        request: Request,
        payload: AnalyzeEvidenceRequest,
        background_tasks: BackgroundTasks,
        principal: Principal = Depends(authenticated_principal),  # noqa: B008
        idempotency_key: str | None = Header(
            default=None,
            min_length=8,
            max_length=128,
            alias=IDEMPOTENCY_HEADER,
        ),
    ) -> JobStatusOut | JSONResponse:
        authorize(principal, Permission.SUBMIT_JOB)
        try:
            snapshot = service.submit(
                owner_id=principal.subject_id,
                payload=payload,
                idempotency_key=idempotency_key,
            )
        except QueueFullError:
            return _error_response(
                request,
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                code="queue_full",
                headers={"Retry-After": "2"},
            )
        if auto_process_jobs:
            background_tasks.add_task(service.process_pending)
        return _job_status(snapshot)

    @app.get(
        "/v1/jobs/{job_id}",
        response_model=JobStatusOut,
        tags=["jobs"],
    )
    async def get_job(
        request: Request,
        job_id: str,
        principal: Principal = Depends(authenticated_principal),  # noqa: B008
    ) -> JobStatusOut | JSONResponse:
        authorize(principal, Permission.READ_JOB)
        try:
            snapshot = service.snapshot(owner_id=principal.subject_id, job_id=job_id)
            result = service.result(owner_id=principal.subject_id, job_id=job_id)
        except JobNotFoundError:
            return _error_response(
                request,
                status_code=status.HTTP_404_NOT_FOUND,
                code="job_not_found",
            )
        except JobResultUnavailableError:
            return _error_response(
                request,
                status_code=status.HTTP_410_GONE,
                code="result_unavailable",
            )
        return _job_status(snapshot, result)

    @app.post(
        "/v1/jobs/{job_id}/cancel",
        response_model=JobStatusOut,
        tags=["jobs"],
    )
    async def cancel_job(
        request: Request,
        job_id: str,
        principal: Principal = Depends(authenticated_principal),  # noqa: B008
    ) -> JobStatusOut | JSONResponse:
        authorize(principal, Permission.CANCEL_JOB)
        try:
            return _job_status(service.cancel(owner_id=principal.subject_id, job_id=job_id))
        except JobNotFoundError:
            return _error_response(
                request,
                status_code=status.HTTP_404_NOT_FOUND,
                code="job_not_found",
            )
        except InvalidJobTransitionError:
            return _error_response(
                request,
                status_code=status.HTTP_409_CONFLICT,
                code="invalid_job_state",
            )

    @app.post(
        "/v1/jobs/{job_id}/retry",
        response_model=JobStatusOut,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["jobs"],
    )
    async def retry_job(
        request: Request,
        job_id: str,
        payload: AnalyzeEvidenceRequest,
        background_tasks: BackgroundTasks,
        principal: Principal = Depends(authenticated_principal),  # noqa: B008
    ) -> JobStatusOut | JSONResponse:
        authorize(principal, Permission.RETRY_JOB)
        try:
            snapshot = service.retry(
                owner_id=principal.subject_id,
                job_id=job_id,
                payload=payload,
            )
        except JobNotFoundError:
            return _error_response(
                request,
                status_code=status.HTTP_404_NOT_FOUND,
                code="job_not_found",
            )
        except InvalidJobTransitionError:
            return _error_response(
                request,
                status_code=status.HTTP_409_CONFLICT,
                code="invalid_job_state",
            )
        except QueueFullError:
            return _error_response(
                request,
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                code="queue_full",
                headers={"Retry-After": "2"},
            )
        if auto_process_jobs:
            background_tasks.add_task(service.process_pending)
        return _job_status(snapshot)

    if audio_jobs is not None:
        register_audio_jobs(app, audio_jobs, authenticated_principal, authorize)
    return app


app = create_app()


def run() -> Any:
    """Local development entry point."""

    import uvicorn

    return uvicorn.run("switchsure_api.main:app", host="127.0.0.1", port=8000, reload=True)
