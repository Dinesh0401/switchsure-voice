from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from switchsure_api.pilot_probe import ProbeConfig, ProbeReport, run_probe


def _responses(*items: tuple[int, Any]) -> Iterator[tuple[int, Any]]:
    yield from items


def test_probe_reports_only_bounded_lifecycle_aggregates() -> None:
    per_capability: dict[str, Iterator[tuple[int, Any]]] = {}

    def request(
        method: str,
        _url: str,
        headers: dict[str, str],
        payload: dict[str, Any] | None,
        _timeout: float,
    ) -> tuple[int, Any]:
        capability = headers["X-Job-Capability"]
        if method == "POST":
            assert payload is not None
            assert payload["model_version"] == "synthetic-probe-v1"
            per_capability[capability] = _responses(
                (200, {"state": "running"}),
                (200, {"state": "succeeded", "result": {"text": "must-not-leak"}}),
            )
            return 202, {"job_id": f"job-{len(per_capability)}", "state": "queued"}
        return next(per_capability[capability])

    report = run_probe(
        ProbeConfig(
            base_url="https://pilot.example.test",
            requests=4,
            concurrency=2,
            poll_interval_seconds=0.01,
        ),
        request_json=request,
    )

    serialized = report.as_json()
    assert report.attempted == 4
    assert report.outcomes == {"succeeded": 4}
    assert report.total_polls == 8
    assert "must-not-leak" not in serialized
    assert "job-" not in serialized


def test_probe_normalizes_unknown_server_errors() -> None:
    def request(
        _method: str,
        _url: str,
        _headers: dict[str, str],
        _payload: dict[str, Any] | None,
        _timeout: float,
    ) -> tuple[int, Any]:
        return 500, {"code": "secret_database_failure", "message": "private detail"}

    report = run_probe(
        ProbeConfig(base_url="http://127.0.0.1:8000", requests=1, concurrency=1),
        request_json=request,
    )

    assert report.outcomes == {"submit_rejected": 1}
    assert report.safe_errors == {"unknown": 1}
    assert "secret" not in report.as_json()
    assert "private" not in report.as_json()


def test_probe_uses_injected_authenticated_headers_without_reporting_them() -> None:
    bearer = "secret-bearer-value-that-must-not-appear"

    def request(
        method: str,
        _url: str,
        headers: dict[str, str],
        _payload: dict[str, Any] | None,
        _timeout: float,
    ) -> tuple[int, Any]:
        assert headers["Authorization"] == f"Bearer {bearer}"
        assert "X-Job-Capability" not in headers
        if method == "POST":
            return 202, {"job_id": "opaque-job", "state": "queued"}
        return 200, {"state": "succeeded", "result": {"text": bearer}}

    report = run_probe(
        ProbeConfig(base_url="https://pilot.example.test", requests=1, concurrency=1),
        request_json=request,
        credential_headers=lambda: {"Authorization": f"Bearer {bearer}"},
    )

    assert report.outcomes == {"succeeded": 1}
    assert bearer not in report.as_json()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"base_url": "file:///tmp/socket"}, "absolute HTTP"),
        ({"base_url": "http://host", "requests": 0}, "requests"),
        (
            {"base_url": "http://host", "requests": 1, "concurrency": 2},
            "cannot exceed",
        ),
        ({"base_url": "http://host", "timeout_seconds": 0.01}, "timeout_seconds"),
    ],
)
def test_probe_configuration_is_bounded(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ProbeConfig(**kwargs)


def test_report_json_has_no_per_request_identifiers() -> None:
    report = ProbeReport(
        attempted=2,
        outcomes={"succeeded": 2},
        safe_errors={},
        latency_p50_ms=10.0,
        latency_p95_ms=12.0,
        latency_max_ms=12.0,
        total_polls=2,
    )

    payload = json.loads(report.as_json())
    assert set(payload) == {"attempted", "outcomes", "safe_errors", "latency_ms", "total_polls"}
