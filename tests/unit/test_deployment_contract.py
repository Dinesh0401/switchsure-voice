from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parents[2]
DEPLOY = REPO_ROOT / "deploy"


@pytest.mark.parametrize(
    "compose_name",
    ("compose.controlled-pilot.yaml", "compose.authenticated-api.yaml"),
)
def test_compose_topologies_keep_api_hardened(compose_name: str) -> None:
    compose = (DEPLOY / compose_name).read_text(encoding="utf-8")

    # These are intentionally text-level checks: the CI environment does not
    # need a Docker daemon to catch an accidental weakening of the contract.
    assert "read_only: true" in compose
    assert "no-new-privileges:true" in compose
    assert "cap_drop:\n      - ALL" in compose
    assert "pids_limit:" in compose
    assert "mem_limit:" in compose
    assert "restart: unless-stopped" in compose
    assert "job-metadata:" in compose


def test_controlled_pilot_is_loopback_only_and_private_networked() -> None:
    compose = (DEPLOY / "compose.controlled-pilot.yaml").read_text(encoding="utf-8")

    assert '"127.0.0.1:8080:8080"' in compose
    assert '"0.0.0.0:' not in compose
    assert "networks:\n      - private" in compose
    assert "SWITCHSURE_AUTH_MODE: anonymous_pilot" in compose


def test_authenticated_api_keeps_credentials_out_of_the_environment() -> None:
    compose = (DEPLOY / "compose.authenticated-api.yaml").read_text(encoding="utf-8")

    assert "SWITCHSURE_API_KEYS_FILE: /run/secrets/api_keys" in compose
    assert "secrets:\n      - api_keys" in compose
    assert "file: ./secrets/api_keys.json" in compose
    assert "SWITCHSURE_API_KEYS_JSON" not in compose
    assert '"127.0.0.1:8000:8000"' in compose


def test_api_image_contract_is_non_root_and_has_readiness_probe() -> None:
    dockerfile = (DEPLOY / "api.Dockerfile").read_text(encoding="utf-8")

    assert "USER 10001:10001" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "/health/ready" in dockerfile
    assert '"--no-access-log"' in dockerfile


def test_web_proxy_contract_keeps_browser_security_headers_and_api_boundary() -> None:
    caddy = (DEPLOY / "Caddyfile").read_text(encoding="utf-8")

    assert "auto_https off" in caddy
    assert "Content-Security-Policy" in caddy
    assert "Permissions-Policy" in caddy
    assert "Referrer-Policy" in caddy
    assert "X-Content-Type-Options" in caddy
    assert "X-Frame-Options" in caddy
    assert "handle /api/*" in caddy
    assert "reverse_proxy api:8000" in caddy
    assert "try_files {path} /index.html" in caddy
