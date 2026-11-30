"""Fail-closed API authentication adapters and security configuration."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from switchsure_core import (
    ALL_PERMISSIONS,
    AuthenticationError,
    AuthenticationUnavailableError,
    Authenticator,
    Credential,
    PerPrincipalRateLimiter,
    Principal,
    PrincipalKind,
    RateLimitPolicy,
)


class AuthMode(StrEnum):
    DISABLED = "disabled"
    AUTHENTICATED = "authenticated"
    ANONYMOUS_PILOT = "anonymous_pilot"


MAX_API_KEY_FILE_BYTES = 256 * 1024


@dataclass(frozen=True, slots=True)
class ApiKeyConfig:
    subject_id: str
    token: str = field(repr=False)
    scopes: frozenset[str]

    def __post_init__(self) -> None:
        # Principal performs subject and scope validation without retaining a second policy.
        Principal(self.subject_id, PrincipalKind.AUTHENTICATED, self.scopes)
        if not 32 <= len(self.token) <= 4096:
            raise ValueError("API bearer tokens must contain 32 to 4096 characters")


@dataclass(frozen=True, slots=True)
class SecuritySettings:
    """Security settings loaded once; secrets are excluded from representation."""

    auth_mode: AuthMode = AuthMode.DISABLED
    api_keys: tuple[ApiKeyConfig, ...] = ()
    rate_limit: RateLimitPolicy = field(default_factory=RateLimitPolicy)

    def __post_init__(self) -> None:
        if self.auth_mode is AuthMode.AUTHENTICATED and not self.api_keys:
            raise ValueError("authenticated mode requires at least one API key")
        if self.auth_mode is not AuthMode.AUTHENTICATED and self.api_keys:
            raise ValueError("API keys are only valid in authenticated mode")

    def __repr__(self) -> str:
        return (
            "SecuritySettings("
            f"auth_mode={self.auth_mode!r}, api_key_count={len(self.api_keys)}, "
            f"rate_limit={self.rate_limit!r})"
        )

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> SecuritySettings:
        values = os.environ if environ is None else environ
        raw_mode = values.get("SWITCHSURE_AUTH_MODE", AuthMode.DISABLED.value)
        try:
            mode = AuthMode(raw_mode)
        except ValueError as error:
            raise ValueError("SWITCHSURE_AUTH_MODE is invalid") from error
        api_keys = _parse_api_keys(_load_api_keys_json(values))
        return cls(
            auth_mode=mode,
            api_keys=api_keys,
            rate_limit=RateLimitPolicy(
                capacity=_bounded_int(values, "SWITCHSURE_RATE_LIMIT_CAPACITY", 60),
                refill_per_second=_bounded_float(
                    values,
                    "SWITCHSURE_RATE_LIMIT_REFILL_PER_SECOND",
                    1.0,
                ),
                max_principals=_bounded_int(
                    values,
                    "SWITCHSURE_RATE_LIMIT_MAX_PRINCIPALS",
                    10_000,
                ),
            ),
        )


def _bounded_int(values: Mapping[str, str], name: str, default: int) -> int:
    try:
        return int(values.get(name, str(default)))
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error


def _bounded_float(values: Mapping[str, str], name: str, default: float) -> float:
    try:
        return float(values.get(name, str(default)))
    except ValueError as error:
        raise ValueError(f"{name} must be numeric") from error


def _load_api_keys_json(values: Mapping[str, str]) -> str | None:
    inline = values.get("SWITCHSURE_API_KEYS_JSON")
    secret_file = values.get("SWITCHSURE_API_KEYS_FILE")
    if inline and inline.strip() and secret_file and secret_file.strip():
        raise ValueError(
            "configure only one of SWITCHSURE_API_KEYS_JSON or SWITCHSURE_API_KEYS_FILE"
        )
    if not secret_file or not secret_file.strip():
        return inline

    path = Path(secret_file)
    try:
        size = path.stat().st_size
        if size > MAX_API_KEY_FILE_BYTES:
            raise ValueError("SWITCHSURE_API_KEYS_FILE exceeds the configured size limit")
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise ValueError("SWITCHSURE_API_KEYS_FILE could not be read safely") from error


def _parse_api_keys(raw: str | None) -> tuple[ApiKeyConfig, ...]:
    if raw is None or not raw.strip():
        return ()
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("SWITCHSURE_API_KEYS_JSON must be valid JSON") from error
    if not isinstance(decoded, list) or not 1 <= len(decoded) <= 1_000:
        raise ValueError("SWITCHSURE_API_KEYS_JSON must be an array of 1 to 1000 keys")
    keys: list[ApiKeyConfig] = []
    for item in decoded:
        if not isinstance(item, dict):
            raise ValueError("each API key entry must be an object")
        subject_id = item.get("subject_id")
        token = item.get("token")
        scopes = item.get("scopes")
        if not isinstance(subject_id, str) or not isinstance(token, str):
            raise ValueError("API key subject_id and token must be strings")
        if not isinstance(scopes, list) or not all(isinstance(scope, str) for scope in scopes):
            raise ValueError("API key scopes must be an array of strings")
        keys.append(ApiKeyConfig(subject_id, token, frozenset(scopes)))
    return tuple(keys)


class StaticBearerAuthenticator:
    """Constant-time verifier for high-entropy keys supplied by a secret manager."""

    def __init__(self, keys: tuple[ApiKeyConfig, ...]) -> None:
        if not keys:
            raise ValueError("at least one API key is required")
        records: list[tuple[bytes, Principal]] = []
        fingerprints: set[bytes] = set()
        for key in keys:
            fingerprint = hashlib.sha256(key.token.encode("utf-8")).digest()
            if fingerprint in fingerprints:
                raise ValueError("API bearer tokens must be unique")
            fingerprints.add(fingerprint)
            records.append(
                (
                    fingerprint,
                    Principal(key.subject_id, PrincipalKind.AUTHENTICATED, key.scopes),
                )
            )
        self._records = tuple(records)

    def authenticate(self, credential: Credential) -> Principal:
        if credential.scheme.casefold() != "bearer":
            raise AuthenticationError("unsupported credential scheme")
        candidate = hashlib.sha256(credential.secret.encode("utf-8")).digest()
        matched: Principal | None = None
        # Evaluate every configured key so position does not determine comparison work.
        for expected, principal in self._records:
            if secrets.compare_digest(candidate, expected):
                matched = principal
        if matched is None:
            raise AuthenticationError("credential was not accepted")
        return matched


class AnonymousPilotAuthenticator:
    """Capability adapter available only in explicitly selected pilot mode."""

    def authenticate(self, credential: Credential) -> Principal:
        if credential.scheme != "JobCapability" or not 32 <= len(credential.secret) <= 128:
            raise AuthenticationError("pilot capability was not accepted")
        subject = "pilot_" + hashlib.sha256(credential.secret.encode("utf-8")).hexdigest()
        return Principal(subject, PrincipalKind.ANONYMOUS_PILOT, ALL_PERMISSIONS)


class UnavailableAuthenticator:
    """Default adapter: protected operations remain unavailable until configured."""

    def authenticate(self, credential: Credential) -> Principal:
        del credential
        raise AuthenticationUnavailableError("authentication is not configured")


@dataclass(slots=True)
class SecurityContext:
    settings: SecuritySettings
    authenticator: Authenticator
    rate_limiter: PerPrincipalRateLimiter

    @classmethod
    def build(cls, settings: SecuritySettings) -> SecurityContext:
        authenticator: Authenticator
        if settings.auth_mode is AuthMode.AUTHENTICATED:
            authenticator = StaticBearerAuthenticator(settings.api_keys)
        elif settings.auth_mode is AuthMode.ANONYMOUS_PILOT:
            authenticator = AnonymousPilotAuthenticator()
        else:
            authenticator = UnavailableAuthenticator()
        return cls(
            settings=settings,
            authenticator=authenticator,
            rate_limiter=PerPrincipalRateLimiter(settings.rate_limit),
        )


def credential_for_headers(
    settings: SecuritySettings,
    *,
    authorization: str | None,
    capability: str | None,
) -> Credential:
    if settings.auth_mode is AuthMode.DISABLED:
        raise AuthenticationUnavailableError("authentication is not configured")
    if settings.auth_mode is AuthMode.ANONYMOUS_PILOT:
        if authorization is not None or capability is None:
            raise AuthenticationError("pilot capability is required")
        return Credential("JobCapability", capability)
    if capability is not None or authorization is None:
        raise AuthenticationError("bearer credential is required")
    scheme, separator, secret = authorization.partition(" ")
    if separator != " " or scheme.casefold() != "bearer" or not secret:
        raise AuthenticationError("bearer credential is malformed")
    return Credential("Bearer", secret)


def settings_from_mapping(values: Mapping[str, Any]) -> SecuritySettings:
    """Small validated helper for deployment tooling that already parsed strings."""

    return SecuritySettings.from_env({key: str(value) for key, value in values.items()})


__all__ = [
    "ApiKeyConfig",
    "AuthMode",
    "SecurityContext",
    "SecuritySettings",
    "StaticBearerAuthenticator",
    "credential_for_headers",
    "settings_from_mapping",
]
