"""Framework-independent authentication, authorization, and quota contracts."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from threading import RLock
from time import monotonic
from typing import Protocol


class PrincipalKind(StrEnum):
    AUTHENTICATED = "authenticated"
    ANONYMOUS_PILOT = "anonymous_pilot"


class Permission(StrEnum):
    ANALYZE_EVIDENCE = "evidence:analyze"
    SUBMIT_JOB = "jobs:submit"
    READ_JOB = "jobs:read"
    CANCEL_JOB = "jobs:cancel"
    RETRY_JOB = "jobs:retry"


ALL_PERMISSIONS = frozenset(permission.value for permission in Permission)


@dataclass(frozen=True, slots=True)
class Credential:
    """Transport-neutral credential whose secret is always representation-redacted."""

    scheme: str
    secret: str = field(repr=False)

    def __post_init__(self) -> None:
        if not self.scheme or len(self.scheme) > 32:
            raise ValueError("credential scheme must contain 1 to 32 characters")
        if not self.secret or len(self.secret) > 4096:
            raise ValueError("credential secret must contain 1 to 4096 characters")


@dataclass(frozen=True, slots=True)
class Principal:
    """Stable non-content identity used for authorization and resource ownership."""

    subject_id: str
    kind: PrincipalKind
    scopes: frozenset[str]

    def __post_init__(self) -> None:
        subject = self.subject_id.strip()
        if not subject or len(subject) > 256:
            raise ValueError("subject_id must contain 1 to 256 characters")
        if subject != self.subject_id:
            raise ValueError("subject_id must not contain surrounding whitespace")
        if not self.scopes or not self.scopes <= ALL_PERMISSIONS:
            raise ValueError("principal scopes must be non-empty supported permissions")


class AuthenticationError(RuntimeError):
    """Raised when a credential cannot establish an identity."""


class AuthenticationUnavailableError(AuthenticationError):
    """Raised when the deployment has no usable authentication configuration."""


class AuthorizationDeniedError(RuntimeError):
    """Raised when an authenticated principal lacks a required permission."""


class Authenticator(Protocol):
    """Port implemented by deployment-specific credential verifiers."""

    def authenticate(self, credential: Credential) -> Principal: ...


class AuthorizationPolicy(Protocol):
    """Port for deployment policy without a dependency on an HTTP framework."""

    def authorize(self, principal: Principal, permission: Permission) -> None: ...


class ScopeAuthorizationPolicy:
    """Require the exact permission in a principal's verified scopes."""

    def authorize(self, principal: Principal, permission: Permission) -> None:
        if permission.value not in principal.scopes:
            raise AuthorizationDeniedError("principal lacks required permission")


@dataclass(frozen=True, slots=True)
class RateLimitPolicy:
    capacity: int = 60
    refill_per_second: float = 1.0
    max_principals: int = 10_000

    def __post_init__(self) -> None:
        if not 1 <= self.capacity <= 100_000:
            raise ValueError("rate limit capacity must be between 1 and 100000")
        if not math.isfinite(self.refill_per_second) or not (
            0.001 <= self.refill_per_second <= 100_000
        ):
            raise ValueError("refill_per_second must be between 0.001 and 100000")
        if not 1 <= self.max_principals <= 1_000_000:
            raise ValueError("max_principals must be between 1 and 1000000")


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    allowed: bool
    remaining: int
    retry_after_seconds: int


@dataclass(slots=True)
class _Bucket:
    tokens: float
    updated_at: float


class PerPrincipalRateLimiter:
    """Bounded token buckets keyed only by a one-way principal digest.

    When identity capacity is exhausted, an unseen principal is rejected instead of
    evicting an active bucket and enabling quota bypass.
    """

    def __init__(
        self,
        policy: RateLimitPolicy = RateLimitPolicy(),
        *,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._policy = policy
        self._clock = clock
        self._buckets: dict[str, _Bucket] = {}
        self._lock = RLock()

    @property
    def tracked_principals(self) -> int:
        with self._lock:
            return len(self._buckets)

    def consume(self, principal: Principal, *, cost: int = 1) -> RateLimitDecision:
        if not 1 <= cost <= self._policy.capacity:
            raise ValueError("rate limit cost must be between 1 and capacity")
        now = self._clock()
        if not math.isfinite(now):
            raise ValueError("rate limit clock must be finite")
        key = hashlib.sha256(f"{principal.kind.value}:{principal.subject_id}".encode()).hexdigest()
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                if len(self._buckets) >= self._policy.max_principals:
                    return RateLimitDecision(
                        allowed=False,
                        remaining=0,
                        retry_after_seconds=max(
                            1,
                            math.ceil(cost / self._policy.refill_per_second),
                        ),
                    )
                bucket = _Bucket(tokens=float(self._policy.capacity), updated_at=now)
                self._buckets[key] = bucket
            elapsed = max(0.0, now - bucket.updated_at)
            bucket.tokens = min(
                float(self._policy.capacity),
                bucket.tokens + elapsed * self._policy.refill_per_second,
            )
            bucket.updated_at = now
            if bucket.tokens < cost:
                wait = (cost - bucket.tokens) / self._policy.refill_per_second
                return RateLimitDecision(
                    allowed=False,
                    remaining=math.floor(bucket.tokens),
                    retry_after_seconds=max(1, math.ceil(wait)),
                )
            bucket.tokens -= cost
            return RateLimitDecision(
                allowed=True,
                remaining=math.floor(bucket.tokens),
                retry_after_seconds=0,
            )


__all__ = [
    "ALL_PERMISSIONS",
    "AuthenticationError",
    "AuthenticationUnavailableError",
    "Authenticator",
    "AuthorizationDeniedError",
    "AuthorizationPolicy",
    "Credential",
    "PerPrincipalRateLimiter",
    "Permission",
    "Principal",
    "PrincipalKind",
    "RateLimitDecision",
    "RateLimitPolicy",
    "ScopeAuthorizationPolicy",
]
