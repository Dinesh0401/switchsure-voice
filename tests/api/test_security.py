from __future__ import annotations

import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from switchsure_api import create_app
from switchsure_api.security import (
    ApiKeyConfig,
    AuthMode,
    SecuritySettings,
    StaticBearerAuthenticator,
)
from switchsure_core import ALL_PERMISSIONS, Credential, Permission, RateLimitPolicy

TOKEN_A = "token-a-0000000000000000000000000000"
TOKEN_B = "token-b-0000000000000000000000000000"
CAPABILITY = "pilot-capability-000000000000000000000"


def payload(surface: str = "hello") -> dict[str, object]:
    return {
        "model_version": "fixture-v1",
        "words": [
            {
                "surface": surface,
                "start_ms": 0,
                "end_ms": 100,
                "decoder_confidence": 0.9,
            }
        ],
    }


def settings(
    *keys: ApiKeyConfig,
    rate_limit: RateLimitPolicy | None = None,
) -> SecuritySettings:
    return SecuritySettings(
        auth_mode=AuthMode.AUTHENTICATED,
        api_keys=keys,
        rate_limit=rate_limit or RateLimitPolicy(),
    )


def key(
    subject: str,
    token: str,
    scopes: frozenset[str] = ALL_PERMISSIONS,
) -> ApiKeyConfig:
    return ApiKeyConfig(subject_id=subject, token=token, scopes=scopes)


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_default_deployment_fails_closed_for_content_endpoint() -> None:
    with TestClient(create_app()) as api:
        response = api.post("/v1/demo/analyze-evidence", json=payload())

    assert response.status_code == 503
    assert response.json()["code"] == "authentication_unavailable"
    assert response.headers["X-Request-ID"] == response.json()["request_id"]


def test_anonymous_capability_requires_explicit_pilot_mode() -> None:
    with TestClient(
        create_app(security_settings=SecuritySettings(auth_mode=AuthMode.ANONYMOUS_PILOT))
    ) as api:
        accepted = api.post(
            "/v1/demo/analyze-evidence",
            headers={"X-Job-Capability": CAPABILITY},
            json=payload(),
        )
        bearer_rejected = api.post(
            "/v1/demo/analyze-evidence",
            headers=bearer(TOKEN_A),
            json=payload(),
        )

    assert accepted.status_code == 200
    assert bearer_rejected.status_code == 401


def test_authenticated_mode_accepts_bearer_and_ignores_capability_as_authority() -> None:
    config = settings(key("principal_a", TOKEN_A))
    with TestClient(create_app(security_settings=config)) as api:
        accepted = api.post(
            "/v1/demo/analyze-evidence",
            headers=bearer(TOKEN_A),
            json=payload(),
        )
        capability_rejected = api.post(
            "/v1/demo/analyze-evidence",
            headers={"X-Job-Capability": CAPABILITY},
            json=payload(),
        )

    assert accepted.status_code == 200
    assert capability_rejected.status_code == 401
    assert capability_rejected.headers["WWW-Authenticate"] == "Bearer"


def test_scope_authorization_is_enforced_before_job_creation() -> None:
    read_only = key(
        "principal_a",
        TOKEN_A,
        frozenset({Permission.READ_JOB.value}),
    )
    with TestClient(create_app(security_settings=settings(read_only))) as api:
        response = api.post(
            "/v1/jobs/analyze-evidence",
            headers=bearer(TOKEN_A),
            json=payload(),
        )

    assert response.status_code == 403
    assert response.json()["code"] == "permission_denied"


def test_authenticated_job_ownership_mismatch_remains_indistinguishable() -> None:
    config = settings(key("principal_a", TOKEN_A), key("principal_b", TOKEN_B))
    with TestClient(create_app(security_settings=config, auto_process_jobs=False)) as api:
        submitted = api.post(
            "/v1/jobs/analyze-evidence",
            headers=bearer(TOKEN_A),
            json=payload(),
        )
        hidden = api.get(
            f"/v1/jobs/{submitted.json()['job_id']}",
            headers=bearer(TOKEN_B),
        )
        missing = api.get(
            "/v1/jobs/job_00000000000000000000000000000000",
            headers=bearer(TOKEN_B),
        )

    assert hidden.status_code == missing.status_code == 404
    assert hidden.json()["code"] == missing.json()["code"] == "job_not_found"
    assert hidden.json()["message"] == missing.json()["message"]


def test_rate_limit_is_per_owner_and_returns_retry_guidance() -> None:
    config = settings(
        key("principal_a", TOKEN_A),
        key("principal_b", TOKEN_B),
        rate_limit=RateLimitPolicy(capacity=1, refill_per_second=0.001),
    )
    with TestClient(create_app(security_settings=config)) as api:
        first = api.post("/v1/demo/analyze-evidence", headers=bearer(TOKEN_A), json=payload())
        limited = api.post("/v1/demo/analyze-evidence", headers=bearer(TOKEN_A), json=payload())
        isolated = api.post("/v1/demo/analyze-evidence", headers=bearer(TOKEN_B), json=payload())

    assert first.status_code == 200
    assert limited.status_code == 429
    assert limited.json()["code"] == "rate_limited"
    assert int(limited.headers["Retry-After"]) >= 1
    assert isolated.status_code == 200


def test_auth_failures_and_request_logs_do_not_expose_token_or_content(
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = settings(key("principal_a", TOKEN_A))
    private_surface = "private-medication-entity"
    caplog.set_level(logging.INFO, logger="switchsure.api")

    with TestClient(create_app(security_settings=config)) as api:
        response = api.post(
            "/v1/demo/analyze-evidence",
            headers=bearer("invalid-secret-00000000000000000000000"),
            json=payload(private_surface),
        )

    assert response.status_code == 401
    combined = " ".join(record.getMessage() for record in caplog.records)
    assert "invalid-secret" not in combined
    assert private_surface not in combined
    assert "invalid-secret" not in response.text
    assert private_surface not in response.text


def test_configuration_and_authenticator_representations_redact_tokens() -> None:
    configured = key("principal_a", TOKEN_A)

    assert TOKEN_A not in repr(configured)
    assert TOKEN_A not in repr(settings(configured))
    assert TOKEN_A not in repr(StaticBearerAuthenticator((configured,)))


def test_authenticated_mode_rejects_missing_keys_and_duplicate_tokens() -> None:
    with pytest.raises(ValueError, match="requires at least one API key"):
        SecuritySettings(auth_mode=AuthMode.AUTHENTICATED)

    with pytest.raises(ValueError, match="must be unique"):
        StaticBearerAuthenticator((key("a", TOKEN_A), key("b", TOKEN_A)))


def test_api_keys_can_be_loaded_from_bounded_secret_file(tmp_path: Path) -> None:
    secret_file = tmp_path / "api_keys.json"
    secret_file.write_text(
        '[{"subject_id":"principal_a","token":"' + TOKEN_A + '","scopes":["evidence:analyze"]}]',
        encoding="utf-8",
    )

    configured = SecuritySettings.from_env(
        {
            "SWITCHSURE_AUTH_MODE": "authenticated",
            "SWITCHSURE_API_KEYS_FILE": str(secret_file),
        }
    )

    assert configured.api_keys == (
        key("principal_a", TOKEN_A, frozenset({Permission.ANALYZE_EVIDENCE.value})),
    )
    assert TOKEN_A not in repr(configured)


def test_api_key_secret_sources_are_mutually_exclusive(tmp_path: Path) -> None:
    secret_file = tmp_path / "api_keys.json"
    secret_file.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="configure only one"):
        SecuritySettings.from_env(
            {
                "SWITCHSURE_AUTH_MODE": "authenticated",
                "SWITCHSURE_API_KEYS_JSON": "[]",
                "SWITCHSURE_API_KEYS_FILE": str(secret_file),
            }
        )


def test_api_key_secret_file_fails_closed_when_missing_or_too_large(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(ValueError, match="could not be read safely"):
        SecuritySettings.from_env({"SWITCHSURE_API_KEYS_FILE": str(missing)})

    oversized = tmp_path / "oversized.json"
    oversized.write_text("x" * (256 * 1024 + 1), encoding="utf-8")
    with pytest.raises(ValueError, match="size limit"):
        SecuritySettings.from_env({"SWITCHSURE_API_KEYS_FILE": str(oversized)})


def test_static_authenticator_never_returns_principal_for_wrong_scheme() -> None:
    authenticator = StaticBearerAuthenticator((key("principal_a", TOKEN_A),))

    with pytest.raises(Exception, match="unsupported credential scheme"):
        authenticator.authenticate(Credential("Basic", TOKEN_A))
