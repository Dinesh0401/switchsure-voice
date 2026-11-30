"""Content-free controlled-pilot service probe.

The probe sends synthetic model-neutral evidence and records only lifecycle,
latency, and safe error-class aggregates. It is deliberately unsuitable for
real user audio or transcript fixtures.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import statistics
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Final
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

_TERMINAL_STATES: Final = frozenset({"succeeded", "failed", "cancelled"})
_SAFE_ERRORS: Final = frozenset(
    {
        "cancelled_by_owner",
        "invalid_evidence",
        "model_timeout",
        "model_unavailable",
        "queue_full",
        "queue_unavailable",
        "result_unavailable",
        "unknown",
    }
)


@dataclass(frozen=True, slots=True)
class ProbeConfig:
    base_url: str
    requests: int = 20
    concurrency: int = 4
    timeout_seconds: float = 10.0
    poll_interval_seconds: float = 0.05

    def __post_init__(self) -> None:
        parsed = urlparse(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base_url must be an absolute HTTP(S) URL")
        if not 1 <= self.requests <= 10_000:
            raise ValueError("requests must be between 1 and 10000")
        if not 1 <= self.concurrency <= 256:
            raise ValueError("concurrency must be between 1 and 256")
        if self.concurrency > self.requests:
            raise ValueError("concurrency cannot exceed requests")
        if not 0.1 <= self.timeout_seconds <= 300.0:
            raise ValueError("timeout_seconds must be between 0.1 and 300")
        if not 0.01 <= self.poll_interval_seconds <= 5.0:
            raise ValueError("poll_interval_seconds must be between 0.01 and 5")


@dataclass(frozen=True, slots=True)
class ProbeObservation:
    outcome: str
    latency_ms: float
    polls: int
    safe_error: str | None = None


@dataclass(frozen=True, slots=True)
class ProbeReport:
    attempted: int
    outcomes: dict[str, int]
    safe_errors: dict[str, int]
    latency_p50_ms: float
    latency_p95_ms: float
    latency_max_ms: float
    total_polls: int

    @classmethod
    def from_observations(cls, observations: Sequence[ProbeObservation]) -> ProbeReport:
        if not observations:
            raise ValueError("at least one observation is required")
        latencies = sorted(item.latency_ms for item in observations)
        p95_index = max(0, min(len(latencies) - 1, int(len(latencies) * 0.95) - 1))
        return cls(
            attempted=len(observations),
            outcomes=dict(sorted(Counter(item.outcome for item in observations).items())),
            safe_errors=dict(
                sorted(Counter(item.safe_error for item in observations if item.safe_error).items())
            ),
            latency_p50_ms=round(statistics.median(latencies), 3),
            latency_p95_ms=round(latencies[p95_index], 3),
            latency_max_ms=round(max(latencies), 3),
            total_polls=sum(item.polls for item in observations),
        )

    def as_json(self) -> str:
        return json.dumps(
            {
                "attempted": self.attempted,
                "outcomes": self.outcomes,
                "safe_errors": self.safe_errors,
                "latency_ms": {
                    "p50": self.latency_p50_ms,
                    "p95": self.latency_p95_ms,
                    "max": self.latency_max_ms,
                },
                "total_polls": self.total_polls,
            },
            indent=2,
            sort_keys=True,
        )


JsonRequest = Callable[[str, str, dict[str, str], dict[str, Any] | None, float], tuple[int, Any]]
CredentialHeaders = Callable[[], dict[str, str]]


def synthetic_evidence() -> dict[str, Any]:
    """Return non-personal fixture evidence; never replace it with user content."""

    return {
        "model_version": "synthetic-probe-v1",
        "words": [
            {
                "surface": "probe",
                "start_ms": 0,
                "end_ms": 100,
                "decoder_confidence": 0.9,
                "languages": [{"code": "en", "probability": 1.0}],
            }
        ],
    }


def _json_request(
    method: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any] | None,
    timeout: float,
) -> tuple[int, Any]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(url, data=body, headers=headers, method=method)
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except HTTPError as error:
        try:
            parsed: Any = json.loads(error.read())
        except (json.JSONDecodeError, UnicodeDecodeError):
            parsed = {"code": "unknown"}
        return error.code, parsed


def _safe_error(body: object) -> str:
    if isinstance(body, dict):
        candidate = body.get("error_code") or body.get("code")
        if isinstance(candidate, str) and candidate in _SAFE_ERRORS:
            return candidate
    return "unknown"


def _anonymous_pilot_headers() -> dict[str, str]:
    return {"X-Job-Capability": secrets.token_hex(32)}


def _single_probe(
    config: ProbeConfig,
    request_json: JsonRequest,
    credential_headers: CredentialHeaders,
) -> ProbeObservation:
    headers = {"Content-Type": "application/json", **credential_headers()}
    started = time.perf_counter()
    try:
        status_code, body = request_json(
            "POST",
            f"{config.base_url.rstrip('/')}/v1/jobs/analyze-evidence",
            headers,
            synthetic_evidence(),
            config.timeout_seconds,
        )
        if status_code != 202 or not isinstance(body, dict):
            return ProbeObservation(
                outcome="submit_rejected",
                latency_ms=(time.perf_counter() - started) * 1000.0,
                polls=0,
                safe_error=_safe_error(body),
            )
        job_id = body.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            return ProbeObservation(
                outcome="invalid_contract",
                latency_ms=(time.perf_counter() - started) * 1000.0,
                polls=0,
                safe_error="unknown",
            )

        deadline = started + config.timeout_seconds
        polls = 0
        while time.perf_counter() < deadline:
            polls += 1
            status_code, body = request_json(
                "GET",
                f"{config.base_url.rstrip('/')}/v1/jobs/{job_id}",
                headers,
                None,
                config.timeout_seconds,
            )
            if status_code != 200 or not isinstance(body, dict):
                return ProbeObservation(
                    outcome="poll_rejected",
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    polls=polls,
                    safe_error=_safe_error(body),
                )
            state = body.get("state")
            if isinstance(state, str) and state in _TERMINAL_STATES:
                return ProbeObservation(
                    outcome=state,
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    polls=polls,
                    safe_error=None if state == "succeeded" else _safe_error(body),
                )
            time.sleep(config.poll_interval_seconds)
        return ProbeObservation(
            outcome="client_timeout",
            latency_ms=(time.perf_counter() - started) * 1000.0,
            polls=polls,
            safe_error="model_timeout",
        )
    except (OSError, URLError, TimeoutError):
        return ProbeObservation(
            outcome="transport_error",
            latency_ms=(time.perf_counter() - started) * 1000.0,
            polls=0,
            safe_error="queue_unavailable",
        )


def run_probe(
    config: ProbeConfig,
    *,
    request_json: JsonRequest = _json_request,
    credential_headers: CredentialHeaders = _anonymous_pilot_headers,
) -> ProbeReport:
    observations: list[ProbeObservation] = []
    with ThreadPoolExecutor(max_workers=config.concurrency) as executor:
        futures = [
            executor.submit(_single_probe, config, request_json, credential_headers)
            for _ in range(config.requests)
        ]
        for future in as_completed(futures):
            observations.append(future.result())
    return ProbeReport.from_observations(observations)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the synthetic SwitchSure pilot probe.")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=float, default=10.0)
    parser.add_argument("--poll-interval-seconds", type=float, default=0.05)
    parser.add_argument(
        "--auth-mode",
        choices=("authenticated", "anonymous_pilot"),
        default="authenticated",
    )
    parser.add_argument(
        "--bearer-token-env",
        default="SWITCHSURE_PROBE_BEARER_TOKEN",
        help=(
            "Environment variable containing the bearer token; never pass the token as an argument."
        ),
    )
    parser.add_argument(
        "--acknowledge-synthetic-only",
        action="store_true",
        help="Required acknowledgement that the probe must never carry user content.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.acknowledge_synthetic_only:
        raise SystemExit("pass --acknowledge-synthetic-only to run the content-free probe")
    config = ProbeConfig(
        base_url=args.base_url,
        requests=args.requests,
        concurrency=args.concurrency,
        timeout_seconds=args.timeout_seconds,
        poll_interval_seconds=args.poll_interval_seconds,
    )
    credential_headers = _anonymous_pilot_headers
    if args.auth_mode == "authenticated":
        env_name = args.bearer_token_env
        if not env_name or not env_name.replace("_", "A").isalnum():
            raise SystemExit("--bearer-token-env must be an environment variable name")
        token = os.environ.get(env_name)
        if token is None or not 32 <= len(token) <= 4096:
            raise SystemExit(f"{env_name} must contain a 32 to 4096 character bearer token")

        def authenticated_headers() -> dict[str, str]:
            return {"Authorization": f"Bearer {token}"}

        credential_headers = authenticated_headers
    report = run_probe(config, credential_headers=credential_headers)
    print(report.as_json())
    return 0 if report.outcomes == {"succeeded": report.attempted} else 1


if __name__ == "__main__":
    raise SystemExit(main())
