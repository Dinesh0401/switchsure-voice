"""Mutual TLS configuration for the authenticated API-to-GPU connection."""

from __future__ import annotations

import ssl
from pathlib import Path
from typing import TypedDict


class WorkerServerTLSOptions(TypedDict):
    ssl_certfile: str
    ssl_keyfile: str
    ssl_ca_certs: str
    ssl_cert_reqs: int
    ssl_version: int


def create_worker_client_context(ca_file: Path, cert_file: Path, key_file: Path) -> ssl.SSLContext:
    """Trust the worker's private CA, verify its DNS name and present the API identity."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.hostname_checks_common_name = False
    context.load_verify_locations(cafile=ca_file)
    context.load_cert_chain(certfile=cert_file, keyfile=key_file)
    return context


def worker_server_ssl_options(
    ca_file: Path, cert_file: Path, key_file: Path
) -> WorkerServerTLSOptions:
    """Require certificates issued by the dedicated API workload trust anchor in Uvicorn."""
    return {
        "ssl_version": ssl.PROTOCOL_TLS_SERVER,
        "ssl_cert_reqs": ssl.CERT_REQUIRED,
        "ssl_ca_certs": str(ca_file),
        "ssl_certfile": str(cert_file),
        "ssl_keyfile": str(key_file),
    }
