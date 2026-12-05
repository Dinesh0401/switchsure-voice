from __future__ import annotations

import base64
import json
import secrets
import shutil
import socket
import ssl
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
import uvicorn
from switchsure_core.managed_identity import create_worker_client_context, worker_server_ssl_options
from switchsure_core.managed_keys import MountedKeyProvider
from switchsure_core.secure_transport import (
    Aes256GcmCipher,
    EnvelopeCodec,
    KeyUnavailableError,
    SqliteReplayProtector,
)


def _project(path: Path, active_id: str, keys: dict[str, bytes]) -> None:
    staged = path.with_suffix(".new")
    staged.write_text(
        json.dumps(
            {
                "active_key_id": active_id,
                "keys": {key: base64.b64encode(raw).decode("ascii") for key, raw in keys.items()},
            }
        )
    )
    staged.replace(path)


def test_managed_key_rotation_and_revocation(tmp_path: Path) -> None:
    path = tmp_path / "keys.json"
    first, second = secrets.token_bytes(32), secrets.token_bytes(32)
    keys = MountedKeyProvider(path)
    with pytest.raises(KeyUnavailableError):
        keys.active_key()
    _project(path, "v1", {"v1": first})
    assert keys.active_key().secret == first
    _project(path, "v2", {"v1": first, "v2": second})
    assert keys.active_key().key_id == "v2"
    assert keys.decryption_key("v1").secret == first
    _project(path, "v2", {"v2": second})
    with pytest.raises(KeyUnavailableError):
        keys.decryption_key("v1")
    path.unlink()
    with pytest.raises(KeyUnavailableError):
        keys.active_key()


@pytest.mark.parametrize(
    "bad_file",
    [
        b'{"active_key_id":"bad","keys":{"bad":"private-value"}}',
        b'{"active_key_id":"x","active_key_id":"y","keys":{}}',
        b'{"active_key_id":4,"keys":[]}',
        b'{"active_key_id":"x","keys":{"x":3}}',
        b'{"active_key_id":"v1","keys":{"v1":"eA=="}}',
        b"[" * 8193,
        b"[]",
    ],
)
def test_unavailable_key_file_is_fail_closed_and_redacted(tmp_path: Path, bad_file: bytes) -> None:
    path = tmp_path / "keys.json"
    path.write_bytes(bad_file)
    with pytest.raises(KeyUnavailableError, match=r"^managed envelope keys are unavailable$"):
        MountedKeyProvider(path).active_key()
    with pytest.raises(ValueError, match="absolute"):
        MountedKeyProvider(Path("relative.json"))


def test_two_key_consumers_open_inflight_envelope_after_csi_refresh(tmp_path: Path) -> None:
    pytest.importorskip("cryptography")
    path = tmp_path / "keys.json"
    first, second = secrets.token_bytes(32), secrets.token_bytes(32)
    _project(path, "v1", {"v1": first})
    with SqliteReplayProtector(tmp_path / "replay") as replay:
        publisher = EnvelopeCodec(MountedKeyProvider(path), Aes256GcmCipher(), replay)
        receiver = EnvelopeCodec(MountedKeyProvider(path), Aes256GcmCipher(), replay)
        message = publisher.seal(b"fixture", audience="gpu", ttl=timedelta(seconds=5))
        _project(path, "v2", {"v1": first, "v2": second})
        assert receiver.open(message, audience="gpu").payload == b"fixture"
        assert (
            publisher.seal(b"x", audience="gpu", ttl=timedelta(seconds=5)).metadata.key_id == "v2"
        )


@pytest.fixture(scope="module")
def pki(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tool = shutil.which("openssl")
    if tool is None:
        pytest.skip("the TLS handshake integration test needs the OpenSSL executable")
    root = tmp_path_factory.mktemp("local-pki")

    def run(*args: str) -> None:
        subprocess.run([tool, *args], cwd=root, check=True, capture_output=True)

    for role, purpose, alt_name in [
        ("worker", "serverAuth", "DNS:worker.test"),
        ("api", "clientAuth", "URI:spiffe://switchsure.test/api"),
    ]:
        ca = f"{role}-ca"
        run(
            "req",
            "-x509",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:P-256",
            "-nodes",
            "-keyout",
            f"{ca}.key",
            "-out",
            f"{ca}.crt",
            "-days",
            "2",
            "-subj",
            f"/CN={ca}",
            "-addext",
            "basicConstraints=critical,CA:TRUE",
            "-addext",
            "keyUsage=critical,keyCertSign",
        )
        run(
            "req",
            "-new",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:P-256",
            "-nodes",
            "-keyout",
            f"{role}.key",
            "-out",
            f"{role}.csr",
            "-subj",
            f"/CN={role}",
        )
        (root / "extensions.cnf").write_text(
            f"basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\n"
            f"extendedKeyUsage={purpose}\nsubjectAltName={alt_name}\n"
        )
        run(
            "x509",
            "-req",
            "-in",
            f"{role}.csr",
            "-CA",
            f"{ca}.crt",
            "-CAkey",
            f"{ca}.key",
            "-CAcreateserial",
            "-out",
            f"{role}.crt",
            "-extfile",
            "extensions.cnf",
            "-days",
            "2",
        )
    return root


@pytest.mark.parametrize("case", ["valid", "absent_client", "wrong_hostname", "untrusted_client"])
def test_worker_mtls_handshake(pki: Path, case: str) -> None:
    # Use the TLS context built by the same Uvicorn options as the real worker entry point.
    server_config = uvicorn.Config(
        Mock(),
        log_config=None,
        **worker_server_ssl_options(pki / "api-ca.crt", pki / "worker.crt", pki / "worker.key"),
    )
    server_config.load()
    server = server_config.ssl
    assert isinstance(server, ssl.SSLContext)
    assert server.verify_mode == ssl.CERT_REQUIRED
    assert server.minimum_version >= ssl.TLSVersion.TLSv1_2
    if case == "absent_client":
        client = ssl.create_default_context(cafile=pki / "worker-ca.crt")
    else:
        role = "worker" if case == "untrusted_client" else "api"
        client = create_worker_client_context(
            pki / "worker-ca.crt", pki / f"{role}.crt", pki / f"{role}.key"
        )
    name = "wrong.test" if case == "wrong_hostname" else "worker.test"
    left, right = socket.socketpair()
    left.settimeout(5)
    right.settimeout(5)

    def serve() -> None:
        with server.wrap_socket(left, server_side=True) as conn:
            conn.sendall(b"ok")

    with left, right, ThreadPoolExecutor(max_workers=1) as pool:
        done = pool.submit(serve)
        if case == "valid":
            with client.wrap_socket(right, server_hostname=name) as conn:
                assert conn.recv(2) == b"ok"
            done.result()
        else:
            with (
                pytest.raises(OSError),
                client.wrap_socket(right, server_hostname=name) as conn,
            ):
                conn.recv(2)
            with pytest.raises(OSError):
                done.result()
