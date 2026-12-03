"""Encrypted, bounded, framework-neutral payload transport contracts.

Only authenticated ciphertext and content-free lifecycle metadata may cross the
process boundary.  The optional AES-GCM adapter delegates all cryptographic
operations to ``cryptography`` and fails closed when that dependency is absent.
"""

from __future__ import annotations

import json
import re
import secrets
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import RLock
from typing import Protocol
from uuid import uuid4

_PROTOCOL_VERSION = "switchsure-envelope-v1"
_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _aware_utc(value: datetime, name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(UTC)


def _safe_identifier(value: str, name: str) -> str:
    if not _SAFE_IDENTIFIER.fullmatch(value):
        raise ValueError(f"{name} must be a safe content-free identifier")
    return value


class SecureTransportError(RuntimeError):
    """Base class for safe errors that never contain payload content."""


class CryptoBackendUnavailableError(SecureTransportError):
    """Raised when the configured vetted AEAD implementation is unavailable."""


class KeyUnavailableError(SecureTransportError):
    """Raised when a required encryption or decryption key is unavailable."""


class EnvelopeAuthenticationError(SecureTransportError):
    """Raised when authenticated envelope verification fails."""


class EnvelopeExpiredError(SecureTransportError):
    """Raised when an envelope is outside its permitted lifetime."""


class ReplayDetectedError(SecureTransportError):
    """Raised when an authenticated message identifier was already consumed."""


class ReplayCapacityError(SecureTransportError):
    """Raised instead of evicting live replay records when capacity is exhausted."""


class PayloadTooLargeError(SecureTransportError):
    """Raised before encrypting or decrypting an oversized payload."""


class EnvelopeNotFoundError(SecureTransportError):
    """Raised without distinguishing absent, expired, or unauthorized content."""


class TransportCapacityError(SecureTransportError):
    """Raised when bounded encrypted transport storage is full."""


class EnvelopeAlreadyExistsError(SecureTransportError):
    """Raised when a message identifier collision prevents publication."""


class DeletionNotAcknowledgedError(SecureTransportError):
    """Raised when logical envelope deletion cannot be verified."""


@dataclass(frozen=True, slots=True)
class KeyMaterial:
    """Versioned 256-bit key material with a representation-safe secret."""

    key_id: str
    secret: bytes = field(repr=False)

    def __post_init__(self) -> None:
        _safe_identifier(self.key_id, "key_id")
        if len(self.secret) != 32:
            raise ValueError("key material must contain exactly 32 bytes")


class KeyProvider(Protocol):
    """Port normally backed by a deployment secret manager or KMS."""

    def active_key(self) -> KeyMaterial: ...

    def decryption_key(self, key_id: str) -> KeyMaterial: ...


class RotatingKeyRing:
    """Bounded immutable key view supporting active-key rotation and old-key reads."""

    def __init__(
        self,
        keys: Mapping[str, bytes],
        *,
        active_key_id: str,
        max_keys: int = 16,
    ) -> None:
        if not 1 <= max_keys <= 128:
            raise ValueError("max_keys must be between 1 and 128")
        if not keys or len(keys) > max_keys:
            raise ValueError("key ring must contain between 1 and max_keys entries")
        self._keys = {key_id: KeyMaterial(key_id, bytes(secret)) for key_id, secret in keys.items()}
        if active_key_id not in self._keys:
            raise ValueError("active_key_id must reference a configured key")
        self._active_key_id = active_key_id

    def active_key(self) -> KeyMaterial:
        return self._keys[self._active_key_id]

    def decryption_key(self, key_id: str) -> KeyMaterial:
        try:
            return self._keys[key_id]
        except KeyError as exc:
            raise KeyUnavailableError("envelope key is unavailable") from exc


class AuthenticatedCipher(Protocol):
    """Vetted AEAD adapter; implementations must authenticate associated data."""

    nonce_size: int
    tag_size: int

    def encrypt(self, key: bytes, nonce: bytes, plaintext: bytes, aad: bytes) -> bytes: ...

    def decrypt(self, key: bytes, nonce: bytes, ciphertext: bytes, aad: bytes) -> bytes: ...


class Aes256GcmCipher:
    """Optional AES-256-GCM adapter implemented solely by ``cryptography``."""

    nonce_size = 12
    tag_size = 16

    def __init__(self) -> None:
        try:
            from cryptography.exceptions import InvalidTag  # type: ignore[import-not-found]
            from cryptography.hazmat.primitives.ciphers.aead import (  # type: ignore[import-not-found]
                AESGCM,
            )
        except ImportError as exc:
            raise CryptoBackendUnavailableError(
                "install switchsure-core[crypto] to enable encrypted transport"
            ) from exc
        self._aesgcm_type = AESGCM
        self._invalid_tag_type = InvalidTag

    def encrypt(self, key: bytes, nonce: bytes, plaintext: bytes, aad: bytes) -> bytes:
        self._validate_inputs(key, nonce)
        return bytes(self._aesgcm_type(key).encrypt(nonce, plaintext, aad))

    def decrypt(self, key: bytes, nonce: bytes, ciphertext: bytes, aad: bytes) -> bytes:
        self._validate_inputs(key, nonce)
        try:
            return bytes(self._aesgcm_type(key).decrypt(nonce, ciphertext, aad))
        except self._invalid_tag_type as exc:
            raise EnvelopeAuthenticationError("envelope authentication failed") from exc

    def _validate_inputs(self, key: bytes, nonce: bytes) -> None:
        if len(key) != 32 or len(nonce) != self.nonce_size:
            raise ValueError("AES-256-GCM requires a 32-byte key and 12-byte nonce")


@dataclass(frozen=True, slots=True)
class EnvelopeMetadata:
    protocol_version: str
    message_id: str
    key_id: str
    audience: str
    created_at: datetime
    expires_at: datetime

    def __post_init__(self) -> None:
        if self.protocol_version != _PROTOCOL_VERSION:
            raise ValueError("unsupported envelope protocol version")
        _safe_identifier(self.message_id, "message_id")
        _safe_identifier(self.key_id, "key_id")
        _safe_identifier(self.audience, "audience")
        created = _aware_utc(self.created_at, "created_at")
        expires = _aware_utc(self.expires_at, "expires_at")
        if expires <= created:
            raise ValueError("expires_at must be later than created_at")


@dataclass(frozen=True, slots=True)
class EncryptedEnvelope:
    metadata: EnvelopeMetadata
    nonce: bytes = field(repr=False)
    ciphertext: bytes = field(repr=False)


@dataclass(frozen=True, slots=True)
class EnvelopeReceipt:
    message_id: str
    protocol_version: str
    key_id: str
    audience: str
    expires_at: datetime


@dataclass(frozen=True, slots=True)
class ReceivedPayload:
    message_id: str
    expires_at: datetime
    payload: bytes = field(repr=False)


@dataclass(frozen=True, slots=True)
class DeletionAcknowledgement:
    message_id: str
    deleted_at: datetime
    was_present: bool
    verified_absent: bool


class ReplayProtector(Protocol):
    """Atomic replay-claim port; production adapters must be shared by all workers."""

    def claim(self, message_id: str, *, expires_at: datetime, now: datetime) -> bool: ...


class EnvelopeChannel(Protocol):
    """Ciphertext-only channel port implemented by deployment infrastructure."""

    def publish(self, envelope: EncryptedEnvelope) -> None: ...

    def fetch(self, message_id: str) -> EncryptedEnvelope: ...

    def delete(self, message_id: str) -> DeletionAcknowledgement: ...


def _authenticated_metadata(metadata: EnvelopeMetadata) -> bytes:
    document = {
        "audience": metadata.audience,
        "created_at": metadata.created_at.astimezone(UTC).isoformat(),
        "expires_at": metadata.expires_at.astimezone(UTC).isoformat(),
        "key_id": metadata.key_id,
        "message_id": metadata.message_id,
        "protocol_version": metadata.protocol_version,
    }
    return json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")


class EnvelopeCodec:
    """Seal/open bounded payloads with versioned keys, TTL and replay enforcement."""

    def __init__(
        self,
        keys: KeyProvider,
        cipher: AuthenticatedCipher,
        replay_protector: ReplayProtector,
        *,
        max_payload_bytes: int = 25 * 1024 * 1024,
        max_ttl: timedelta = timedelta(minutes=15),
        clock_skew: timedelta = timedelta(seconds=30),
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        if not 1 <= max_payload_bytes <= 100 * 1024 * 1024:
            raise ValueError("max_payload_bytes must be between 1 byte and 100 MiB")
        if not timedelta(seconds=1) <= max_ttl <= timedelta(hours=1):
            raise ValueError("max_ttl must be between 1 second and 1 hour")
        if not timedelta(0) <= clock_skew <= timedelta(minutes=5):
            raise ValueError("clock_skew must be between 0 and 5 minutes")
        if not 8 <= cipher.nonce_size <= 32 or not 12 <= cipher.tag_size <= 64:
            raise ValueError("cipher must declare safe nonce and authentication-tag sizes")
        self._keys = keys
        self._cipher = cipher
        self._replay = replay_protector
        self._max_payload_bytes = max_payload_bytes
        self._max_ttl = max_ttl
        self._clock_skew = clock_skew
        self._clock = clock

    def seal(self, payload: bytes, *, audience: str, ttl: timedelta) -> EncryptedEnvelope:
        if len(payload) > self._max_payload_bytes:
            raise PayloadTooLargeError("payload exceeds configured encrypted transport limit")
        if not timedelta(seconds=1) <= ttl <= self._max_ttl:
            raise ValueError("ttl must be between 1 second and configured max_ttl")
        now = self._now()
        key = self._keys.active_key()
        metadata = EnvelopeMetadata(
            protocol_version=_PROTOCOL_VERSION,
            message_id=f"msg-{uuid4().hex}",
            key_id=key.key_id,
            audience=_safe_identifier(audience, "audience"),
            created_at=now,
            expires_at=now + ttl,
        )
        nonce = secrets.token_bytes(self._cipher.nonce_size)
        ciphertext = self._cipher.encrypt(
            key.secret,
            nonce,
            bytes(payload),
            _authenticated_metadata(metadata),
        )
        if len(ciphertext) > self._max_payload_bytes + self._cipher.tag_size:
            raise PayloadTooLargeError("ciphertext exceeds configured encrypted transport limit")
        return EncryptedEnvelope(metadata=metadata, nonce=nonce, ciphertext=ciphertext)

    def open(self, envelope: EncryptedEnvelope, *, audience: str) -> ReceivedPayload:
        metadata = envelope.metadata
        expected_audience = _safe_identifier(audience, "audience")
        now = self._now()
        if metadata.created_at > now + self._clock_skew:
            raise EnvelopeExpiredError("envelope creation time is outside allowed clock skew")
        if now >= metadata.expires_at or metadata.expires_at - metadata.created_at > self._max_ttl:
            raise EnvelopeExpiredError("envelope has expired or exceeds maximum lifetime")
        if metadata.audience != expected_audience:
            raise EnvelopeAuthenticationError("envelope authentication failed")
        if len(envelope.nonce) != self._cipher.nonce_size:
            raise EnvelopeAuthenticationError("envelope authentication failed")
        if len(envelope.ciphertext) > self._max_payload_bytes + self._cipher.tag_size:
            raise PayloadTooLargeError("ciphertext exceeds configured encrypted transport limit")
        key = self._keys.decryption_key(metadata.key_id)
        payload = self._cipher.decrypt(
            key.secret,
            envelope.nonce,
            envelope.ciphertext,
            _authenticated_metadata(metadata),
        )
        if len(payload) > self._max_payload_bytes:
            raise PayloadTooLargeError(
                "decrypted payload exceeds configured encrypted transport limit"
            )
        if not self._replay.claim(metadata.message_id, expires_at=metadata.expires_at, now=now):
            raise ReplayDetectedError("authenticated envelope was already consumed")
        return ReceivedPayload(
            message_id=metadata.message_id,
            expires_at=metadata.expires_at,
            payload=payload,
        )

    def _now(self) -> datetime:
        return _aware_utc(self._clock(), "clock")


class SqliteReplayProtector:
    """Atomic, cross-process replay claims containing no payload content."""

    def __init__(self, database_path: str | Path, *, capacity: int = 100_000) -> None:
        if not 1 <= capacity <= 10_000_000:
            raise ValueError("replay capacity must be between 1 and 10000000")
        self._capacity = capacity
        self._connection = sqlite3.connect(
            database_path, check_same_thread=False, isolation_level=None
        )
        self._connection.execute("PRAGMA busy_timeout = 5000")
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS secure_transport_replays (
                message_id TEXT PRIMARY KEY,
                expires_at TEXT NOT NULL
            )
            """
        )
        self._lock = RLock()

    def __enter__(self) -> SqliteReplayProtector:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def claim(self, message_id: str, *, expires_at: datetime, now: datetime) -> bool:
        _safe_identifier(message_id, "message_id")
        expiry = _aware_utc(expires_at, "expires_at")
        current = _aware_utc(now, "now")
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                self._connection.execute(
                    "DELETE FROM secure_transport_replays WHERE expires_at <= ?",
                    (current.isoformat(),),
                )
                exists = self._connection.execute(
                    "SELECT 1 FROM secure_transport_replays WHERE message_id = ?", (message_id,)
                ).fetchone()
                if exists is not None:
                    self._connection.execute("COMMIT")
                    return False
                count = int(
                    self._connection.execute(
                        "SELECT COUNT(*) FROM secure_transport_replays"
                    ).fetchone()[0]
                )
                if count >= self._capacity:
                    raise ReplayCapacityError("replay protection capacity is exhausted")
                self._connection.execute(
                    "INSERT INTO secure_transport_replays(message_id, expires_at) VALUES (?, ?)",
                    (message_id, expiry.isoformat()),
                )
                self._connection.execute("COMMIT")
                return True
            except Exception:
                if self._connection.in_transaction:
                    self._connection.execute("ROLLBACK")
                raise

    def close(self) -> None:
        with self._lock:
            self._connection.close()


class SqliteEncryptedEnvelopeChannel:
    """Bounded cross-process ciphertext channel with verified logical deletion.

    This adapter never stores plaintext.  SQLite deletion acknowledges logical
    absence, not physical media sanitization or backup deletion.
    """

    def __init__(
        self,
        database_path: str | Path,
        *,
        capacity: int = 10_000,
        max_ciphertext_bytes: int = 100 * 1024 * 1024 + 64,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        if not 1 <= capacity <= 1_000_000:
            raise ValueError("channel capacity must be between 1 and 1000000")
        if not 65 <= max_ciphertext_bytes <= 100 * 1024 * 1024 + 64:
            raise ValueError("max_ciphertext_bytes is outside supported bounds")
        self._capacity = capacity
        self._max_ciphertext_bytes = max_ciphertext_bytes
        self._clock = clock
        self._connection = sqlite3.connect(
            database_path, check_same_thread=False, isolation_level=None
        )
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA busy_timeout = 5000")
        self._connection.execute("PRAGMA secure_delete = ON")
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS encrypted_payload_envelopes (
                message_id TEXT PRIMARY KEY,
                protocol_version TEXT NOT NULL,
                key_id TEXT NOT NULL,
                audience TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                nonce BLOB NOT NULL,
                ciphertext BLOB NOT NULL
            )
            """
        )
        self._lock = RLock()

    def __enter__(self) -> SqliteEncryptedEnvelopeChannel:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def publish(self, envelope: EncryptedEnvelope) -> None:
        metadata = envelope.metadata
        if not 8 <= len(envelope.nonce) <= 32:
            raise EnvelopeAuthenticationError("envelope authentication failed")
        if len(envelope.ciphertext) > self._max_ciphertext_bytes:
            raise PayloadTooLargeError("ciphertext exceeds channel limit")
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                now = _aware_utc(self._clock(), "clock").isoformat()
                self._connection.execute(
                    "DELETE FROM encrypted_payload_envelopes WHERE expires_at <= ?", (now,)
                )
                count = int(
                    self._connection.execute(
                        "SELECT COUNT(*) FROM encrypted_payload_envelopes"
                    ).fetchone()[0]
                )
                if count >= self._capacity:
                    raise TransportCapacityError("encrypted transport capacity is exhausted")
                try:
                    self._connection.execute(
                        """
                        INSERT INTO encrypted_payload_envelopes(
                            message_id, protocol_version, key_id, audience,
                            created_at, expires_at, nonce, ciphertext
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            metadata.message_id,
                            metadata.protocol_version,
                            metadata.key_id,
                            metadata.audience,
                            metadata.created_at.astimezone(UTC).isoformat(),
                            metadata.expires_at.astimezone(UTC).isoformat(),
                            envelope.nonce,
                            envelope.ciphertext,
                        ),
                    )
                except sqlite3.IntegrityError as exc:
                    raise EnvelopeAlreadyExistsError(
                        "encrypted envelope identifier is unavailable"
                    ) from exc
                self._connection.execute("COMMIT")
            except Exception:
                if self._connection.in_transaction:
                    self._connection.execute("ROLLBACK")
                raise

    def fetch(self, message_id: str) -> EncryptedEnvelope:
        _safe_identifier(message_id, "message_id")
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM encrypted_payload_envelopes WHERE message_id = ?", (message_id,)
            ).fetchone()
            now = _aware_utc(self._clock(), "clock")
            if row is None or datetime.fromisoformat(row["expires_at"]) <= now:
                if row is not None:
                    self._connection.execute(
                        "DELETE FROM encrypted_payload_envelopes WHERE message_id = ?",
                        (message_id,),
                    )
                raise EnvelopeNotFoundError("encrypted envelope is unavailable")
        metadata = EnvelopeMetadata(
            protocol_version=str(row["protocol_version"]),
            message_id=str(row["message_id"]),
            key_id=str(row["key_id"]),
            audience=str(row["audience"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            expires_at=datetime.fromisoformat(row["expires_at"]),
        )
        return EncryptedEnvelope(metadata, bytes(row["nonce"]), bytes(row["ciphertext"]))

    def delete(self, message_id: str) -> DeletionAcknowledgement:
        _safe_identifier(message_id, "message_id")
        with self._lock:
            cursor = self._connection.execute(
                "DELETE FROM encrypted_payload_envelopes WHERE message_id = ?", (message_id,)
            )
            absent = (
                self._connection.execute(
                    "SELECT 1 FROM encrypted_payload_envelopes WHERE message_id = ?", (message_id,)
                ).fetchone()
                is None
            )
        return DeletionAcknowledgement(
            message_id=message_id,
            deleted_at=_aware_utc(self._clock(), "clock"),
            was_present=cursor.rowcount == 1,
            verified_absent=absent,
        )

    def close(self) -> None:
        with self._lock:
            self._connection.close()


class SecurePayloadTransport:
    """High-level encrypted producer/consumer service over a ciphertext channel."""

    def __init__(self, codec: EnvelopeCodec, channel: EnvelopeChannel) -> None:
        self._codec = codec
        self._channel = channel

    def publish(self, payload: bytes, *, audience: str, ttl: timedelta) -> EnvelopeReceipt:
        envelope = self._codec.seal(payload, audience=audience, ttl=ttl)
        self._channel.publish(envelope)
        metadata = envelope.metadata
        return EnvelopeReceipt(
            message_id=metadata.message_id,
            protocol_version=metadata.protocol_version,
            key_id=metadata.key_id,
            audience=metadata.audience,
            expires_at=metadata.expires_at,
        )

    def receive(self, message_id: str, *, audience: str) -> ReceivedPayload:
        return self._codec.open(self._channel.fetch(message_id), audience=audience)

    def receive_and_acknowledge(self, message_id: str, *, audience: str) -> ReceivedPayload:
        """Consume a payload and return it only after verified channel deletion.

        A worker should use this operation when it does not need to retain the
        ciphertext envelope after successful authentication.  If deletion cannot
        be verified, the payload is not returned to the caller; this prevents a
        successful inference from being reported as cleaned up when the channel
        still contains the envelope.  Authentication, expiry, replay, and
        deletion failures remain typed safe errors.
        """

        received = self.receive(message_id, audience=audience)
        self.acknowledge_deletion(received.message_id)
        return received

    def acknowledge_deletion(self, message_id: str) -> DeletionAcknowledgement:
        acknowledgement = self._channel.delete(message_id)
        if not acknowledgement.verified_absent:
            raise DeletionNotAcknowledgedError("encrypted envelope deletion was not verified")
        return acknowledgement


__all__ = [
    "Aes256GcmCipher",
    "AuthenticatedCipher",
    "CryptoBackendUnavailableError",
    "DeletionAcknowledgement",
    "DeletionNotAcknowledgedError",
    "EncryptedEnvelope",
    "EnvelopeAlreadyExistsError",
    "EnvelopeAuthenticationError",
    "EnvelopeChannel",
    "EnvelopeCodec",
    "EnvelopeExpiredError",
    "EnvelopeMetadata",
    "EnvelopeNotFoundError",
    "EnvelopeReceipt",
    "KeyMaterial",
    "KeyProvider",
    "KeyUnavailableError",
    "PayloadTooLargeError",
    "ReceivedPayload",
    "ReplayCapacityError",
    "ReplayDetectedError",
    "ReplayProtector",
    "RotatingKeyRing",
    "SecurePayloadTransport",
    "SecureTransportError",
    "SqliteEncryptedEnvelopeChannel",
    "SqliteReplayProtector",
    "TransportCapacityError",
]
