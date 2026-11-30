from __future__ import annotations

from dataclasses import dataclass

import pytest
from switchsure_core import (
    AuthorizationDeniedError,
    Credential,
    Permission,
    PerPrincipalRateLimiter,
    Principal,
    PrincipalKind,
    RateLimitPolicy,
    ScopeAuthorizationPolicy,
)


@dataclass
class Clock:
    value: float = 0.0

    def __call__(self) -> float:
        return self.value


def principal(subject: str = "user_opaque_1") -> Principal:
    return Principal(
        subject_id=subject,
        kind=PrincipalKind.AUTHENTICATED,
        scopes=frozenset({Permission.READ_JOB.value}),
    )


def test_credential_and_principal_representations_do_not_expose_secrets() -> None:
    credential = Credential("Bearer", "secret-token-value")

    assert "secret-token-value" not in repr(credential)
    assert "secret=" not in repr(credential)


def test_scope_policy_requires_exact_verified_permission() -> None:
    policy = ScopeAuthorizationPolicy()
    policy.authorize(principal(), Permission.READ_JOB)

    with pytest.raises(AuthorizationDeniedError):
        policy.authorize(principal(), Permission.SUBMIT_JOB)


def test_rate_limiter_refills_and_isolates_principals() -> None:
    clock = Clock()
    limiter = PerPrincipalRateLimiter(
        RateLimitPolicy(capacity=2, refill_per_second=1.0, max_principals=2),
        clock=clock,
    )

    assert limiter.consume(principal()).allowed
    assert limiter.consume(principal()).allowed
    limited = limiter.consume(principal())
    assert not limited.allowed
    assert limited.retry_after_seconds == 1

    assert limiter.consume(principal("user_opaque_2")).allowed
    clock.value = 1.0
    assert limiter.consume(principal()).allowed


def test_rate_limiter_fails_closed_when_identity_bound_is_exhausted() -> None:
    limiter = PerPrincipalRateLimiter(
        RateLimitPolicy(capacity=2, refill_per_second=1.0, max_principals=1),
        clock=Clock(),
    )

    assert limiter.consume(principal("first")).allowed
    denied = limiter.consume(principal("unseen"))

    assert not denied.allowed
    assert limiter.tracked_principals == 1
