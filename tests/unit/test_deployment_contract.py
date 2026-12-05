from __future__ import annotations

import subprocess
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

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


def _render(*, api_image: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(DEPLOY / "gke" / "render.py"),
            "--project",
            "fixture-project",
            "--hostname",
            "voice.example.test",
            "--certificate-map",
            "fixture-map",
            "--api-image",
            api_image,
            "--worker-image",
            "registry.test/switchsure-worker@sha256:" + "b" * 64,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_managed_deployment_requires_images_by_digest() -> None:
    response = _render(api_image="registry.test/switchsure:latest")
    assert response.returncode == 2
    assert not response.stdout


def test_managed_gateway_worker_and_secret_mounts_are_connected() -> None:
    response = _render(api_image="registry.test/switchsure-api@sha256:" + "a" * 64)
    response.check_returncode()
    yaml = import_module("yaml")
    resources = {
        (doc["kind"], doc["metadata"]["name"]): doc for doc in yaml.safe_load_all(response.stdout)
    }
    gateway = resources[("Gateway", "switchsure")]
    assert gateway["metadata"]["annotations"]["networking.gke.io/certmap"] == "fixture-map"
    assert [(row["protocol"], row["port"]) for row in gateway["spec"]["listeners"]] == [
        ("HTTPS", 443)
    ]
    assert resources[("HTTPRoute", "authenticated-api")]["spec"]["rules"][0]["backendRefs"] == [
        {"name": "switchsure-api", "port": 443}
    ]
    api_ports = resources[("Service", "switchsure-api")]["spec"]["ports"]
    assert api_ports[0]["appProtocol"] == "HTTPS"
    assert resources[("Service", "switchsure-gpu")]["spec"]["type"] == "ClusterIP"
    gpu_rule = resources[("NetworkPolicy", "private-gpu")]["spec"]["ingress"]
    assert gpu_rule == [
        {
            "from": [{"podSelector": {"matchLabels": {"app": "switchsure-api"}}}],
            "ports": [{"protocol": "TCP", "port": 8443}],
        }
    ]
    secrets_per_role: list[set[str]] = []
    for role in ("api", "gpu"):
        name = "switchsure-" + role
        deploy = resources[("Deployment", name)]["spec"]
        assert deploy["replicas"] == 1 and deploy["strategy"]["type"] == "Recreate"
        spec = deploy["template"]["spec"]
        assert spec["serviceAccountName"] == name
        assert resources[("ServiceAccount", name)]["automountServiceAccountToken"] is False
        container = spec["containers"][0]
        env = {entry["name"]: entry["value"] for entry in container["env"]}
        volumes = {v["name"]: v for v in spec["volumes"]}
        mounts = {m["name"]: m for m in container["volumeMounts"]}
        assert mounts["identity"]["readOnly"] is True
        provider = volumes["identity"]["csi"]
        assert provider["readOnly"] and provider["driver"] == "secrets-store-gke.csi.k8s.io"
        spc = provider["volumeAttributes"]["secretProviderClass"]
        provision = resources[("SecretProviderClass", spc)]["spec"]
        assert provision["provider"] == "gke"
        secrets: list[dict[str, Any]] = yaml.safe_load(provision["parameters"]["secrets"])
        paths = {mounts["identity"]["mountPath"] + "/" + secret["path"] for secret in secrets}
        assert {env[key] for key in env if key.endswith("_FILE")} <= paths
        secrets_per_role.append({s["resourceName"] for s in secrets})
        assert volumes["state"]["persistentVolumeClaim"]["claimName"] == name + "-state"
        if role == "api":
            assert env["SWITCHSURE_AUTH_MODE"] == "authenticated"
            assert (
                env["SWITCHSURE_GPU_WORKER_URL"]
                == "https://switchsure-gpu.switchsure.svc.cluster.local:8443"
            )
            assert container["command"][container["command"].index("--ssl-keyfile") + 1] in paths
        else:
            assert container["command"] == ["python", "-m", "switchsure_api.gpu_worker"]
            assert container["resources"]["limits"]["nvidia.com/gpu"] == "1"
            assert mounts["model"]["readOnly"]
            assert env["SWITCHSURE_MODEL_SNAPSHOT"] == mounts["model"]["mountPath"]
    assert secrets_per_role[0] & secrets_per_role[1] == {
        "projects/fixture-project/secrets/switchsure-envelope-ring/versions/latest"
    }


def test_worker_build_uses_locked_gpu_dependencies_and_omits_local_data() -> None:
    gpu_image = (DEPLOY / "gpu-worker.Dockerfile").read_text()
    assert "--frozen" in gpu_image and "--extra asr --extra crypto" in gpu_image
    assert "USER 10001:10001" in gpu_image and "HF_HUB_OFFLINE=1" in gpu_image
    assert 'CMD ["python", "-m", "switchsure_api.gpu_worker"]' in gpu_image
    ignored = (REPO_ROOT / ".dockerignore").read_text().splitlines()
    assert {"data/raw", "data/processed", "artifacts", "deploy/secrets"} <= set(ignored)
