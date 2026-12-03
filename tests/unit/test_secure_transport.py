from __future__ import annotations

import builtins
import hashlib
import hmac
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType

import pytest
from switchsure_core import (
    Aes256GcmCipher,
    CryptoBackendUnavailableError,
    DeletionAcknowledgement,
    DeletionNotAcknowledgedError,
    EncryptedEnvelope,
    EnvelopeAlreadyExistsError,
    EnvelopeAuthenticationError,
    EnvelopeCodec,
    EnvelopeExpiredError,
    EnvelopeMetadata,
    EnvelopeNotFoundError,
    KeyMaterial,
    KeyUnavailableError,
    PayloadTooLargeError,
    ReplayCapacityError,
    ReplayDetectedError,
    RotatingKeyRing,
    SecurePayloadTransport,
    SqliteEncryptedEnvelopeChannel,
    SqliteReplayProtector,
    TransportCapacityError,
)


class MutableClock:
    def __init__(self, value: datetime) -> None:
        self.value = value

    def __call__(self) -> datetime:
        return self.value

    def advance(self, delta: timedelta) -> None:
        self.value += delta


class AuthenticatedTestCipher:
    """Deterministic test double; deliberately not a production cipher."""

    nonce_size = 12
    tag_size = 16

    def encrypt(self, key: bytes, nonce: bytes, plaintext: bytes, aad: bytes) -> bytes:
        tag = hmac.digest(key, aad + nonce + plaintext, "sha256")[: self.tag_size]
        return plaintext + tag

    def decrypt(self, key: bytes, nonce: bytes, ciphertext: bytes, aad: bytes) -> bytes:
        if len(ciphertext) < self.tag_size:
            raise EnvelopeAuthenticationError("envelope authentication failed")
        plaintext, tag = ciphertext[: -self.tag_size], ciphertext[-self.tag_size :]
        expected = hmac.digest(key, aad + nonce + plaintext, "sha256")[: self.tag_size]
        if not hmac.compare_digest(tag, expected):
            raise EnvelopeAuthenticationError("envelope authentication failed")
        return plaintext


NOW = datetime(2026, 11, 30, 12, tzinfo=UTC)
KEY_ONE = b"1" * 32
KEY_TWO = b"2" * 32


def make_codec(
    tmp_path: Path,
    clock: MutableClock,
    *,
    keys: RotatingKeyRing | None = None,
    max_payload_bytes: int = 1024,
    max_ttl: timedelta = timedelta(minutes=5),
) -> tuple[EnvelopeCodec, SqliteReplayProtector]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    replay = SqliteReplayProtector(tmp_path / "replays.sqlite3")
    codec = EnvelopeCodec(
        keys or RotatingKeyRing({"key-v1": KEY_ONE}, active_key_id="key-v1"),
        AuthenticatedTestCipher(),
        replay,
        max_payload_bytes=max_payload_bytes,
        max_ttl=max_ttl,
        clock_skew=timedelta(seconds=10),
        clock=clock,
    )
    return codec, replay


def test_key_material_and_key_ring_validate_and_hide_secrets() -> None:
    material = KeyMaterial("key-v1", KEY_ONE)
    assert material.key_id == "key-v1"
    assert KEY_ONE.hex() not in repr(material)
    with pytest.raises(ValueError, match="safe content-free"):
        KeyMaterial("private key name", KEY_ONE)
    with pytest.raises(ValueError, match="exactly 32 bytes"):
        KeyMaterial("key-v1", b"short")
    with pytest.raises(ValueError, match="configured key"):
        RotatingKeyRing({"key-v1": KEY_ONE}, active_key_id="missing")
    with pytest.raises(ValueError, match="between 1 and max_keys"):
        RotatingKeyRing({}, active_key_id="missing")

    ring = RotatingKeyRing({"key-v1": KEY_ONE}, active_key_id="key-v1")
    with pytest.raises(KeyUnavailableError, match="key is unavailable"):
        ring.decryption_key("retired-key")


def test_envelope_metadata_rejects_unsafe_or_ambiguous_time_values() -> None:
    def metadata(
        *,
        protocol_version: str = "switchsure-envelope-v1",
        audience: str = "worker-a",
        created_at: datetime = NOW,
        expires_at: datetime = NOW + timedelta(minutes=1),
    ) -> EnvelopeMetadata:
        return EnvelopeMetadata(
            protocol_version=protocol_version,
            message_id="msg-1",
            key_id="key-v1",
            audience=audience,
            created_at=created_at,
            expires_at=expires_at,
        )

    assert metadata().audience == "worker-a"
    with pytest.raises(ValueError, match="unsupported"):
        metadata(protocol_version="v0")
    with pytest.raises(ValueError, match="timezone-aware"):
        metadata(created_at=NOW.replace(tzinfo=None))
    with pytest.raises(ValueError, match="later than"):
        metadata(expires_at=NOW)
    with pytest.raises(ValueError, match="safe content-free"):
        metadata(audience="worker/a")


def test_codec_round_trip_replay_protection_and_private_representations(tmp_path: Path) -> None:
    clock = MutableClock(NOW)
    codec, replay = make_codec(tmp_path, clock)
    try:
        envelope = codec.seal(
            b"private Tamil-English audio", audience="gpu-worker", ttl=timedelta(minutes=1)
        )
        opened = codec.open(envelope, audience="gpu-worker")
        assert opened.payload == b"private Tamil-English audio"
        assert "private Tamil-English audio" not in repr(envelope)
        assert "private Tamil-English audio" not in repr(opened)
        assert KEY_ONE.hex() not in repr(envelope)
        with pytest.raises(ReplayDetectedError, match="already consumed"):
            codec.open(envelope, audience="gpu-worker")
    finally:
        replay.close()


def test_codec_authenticates_audience_metadata_nonce_and_ciphertext(tmp_path: Path) -> None:
    clock = MutableClock(NOW)
    codec, replay = make_codec(tmp_path, clock)
    try:
        envelope = codec.seal(b"sensitive", audience="gpu-worker", ttl=timedelta(minutes=1))
        with pytest.raises(EnvelopeAuthenticationError, match="authentication failed"):
            codec.open(envelope, audience="other-worker")

        altered_metadata = EnvelopeMetadata(
            protocol_version=envelope.metadata.protocol_version,
            message_id=envelope.metadata.message_id,
            key_id=envelope.metadata.key_id,
            audience=envelope.metadata.audience,
            created_at=envelope.metadata.created_at,
            expires_at=envelope.metadata.expires_at + timedelta(seconds=1),
        )
        with pytest.raises(EnvelopeAuthenticationError, match="authentication failed"):
            codec.open(
                EncryptedEnvelope(altered_metadata, envelope.nonce, envelope.ciphertext),
                audience="gpu-worker",
            )
        with pytest.raises(EnvelopeAuthenticationError, match="authentication failed"):
            codec.open(
                EncryptedEnvelope(envelope.metadata, b"short", envelope.ciphertext),
                audience="gpu-worker",
            )
        tampered = envelope.ciphertext[:-1] + bytes([envelope.ciphertext[-1] ^ 1])
        with pytest.raises(EnvelopeAuthenticationError, match="authentication failed"):
            codec.open(
                EncryptedEnvelope(envelope.metadata, envelope.nonce, tampered),
                audience="gpu-worker",
            )
    finally:
        replay.close()


def test_codec_enforces_time_payload_and_constructor_bounds(tmp_path: Path) -> None:
    clock = MutableClock(NOW)
    codec, replay = make_codec(tmp_path, clock, max_payload_bytes=8)
    try:
        with pytest.raises(PayloadTooLargeError, match="payload exceeds"):
            codec.seal(b"123456789", audience="worker", ttl=timedelta(seconds=1))
        with pytest.raises(ValueError, match="ttl"):
            codec.seal(b"ok", audience="worker", ttl=timedelta(0))
        envelope = codec.seal(b"12345678", audience="worker", ttl=timedelta(seconds=2))
        clock.advance(timedelta(seconds=2))
        with pytest.raises(EnvelopeExpiredError, match="expired"):
            codec.open(envelope, audience="worker")
    finally:
        replay.close()

    with SqliteReplayProtector(tmp_path / "future.sqlite3") as future_replay:
        future_clock = MutableClock(NOW)
        future_codec = EnvelopeCodec(
            RotatingKeyRing({"key-v1": KEY_ONE}, active_key_id="key-v1"),
            AuthenticatedTestCipher(),
            future_replay,
            max_payload_bytes=100,
            max_ttl=timedelta(minutes=1),
            clock_skew=timedelta(0),
            clock=future_clock,
        )
        future_clock.advance(timedelta(seconds=20))
        envelope = future_codec.seal(b"payload", audience="worker", ttl=timedelta(seconds=20))
        future_clock.advance(timedelta(seconds=-21))
        with pytest.raises(EnvelopeExpiredError, match="clock skew"):
            future_codec.open(envelope, audience="worker")

    with SqliteReplayProtector(tmp_path / "bounds.sqlite3") as bounds_replay:
        ring = RotatingKeyRing({"key-v1": KEY_ONE}, active_key_id="key-v1")
        with pytest.raises(ValueError, match="max_payload_bytes"):
            EnvelopeCodec(ring, AuthenticatedTestCipher(), bounds_replay, max_payload_bytes=0)
        with pytest.raises(ValueError, match="max_ttl"):
            EnvelopeCodec(ring, AuthenticatedTestCipher(), bounds_replay, max_ttl=timedelta(0))
        with pytest.raises(ValueError, match="clock_skew"):
            EnvelopeCodec(
                ring, AuthenticatedTestCipher(), bounds_replay, clock_skew=timedelta(minutes=6)
            )


def test_key_rotation_reads_old_key_and_fails_after_retirement(tmp_path: Path) -> None:
    clock = MutableClock(NOW)
    old_codec, old_replay = make_codec(tmp_path / "old", clock)
    try:
        old_envelope = old_codec.seal(
            b"before rotation", audience="worker", ttl=timedelta(minutes=1)
        )
    finally:
        old_replay.close()

    rotated_keys = RotatingKeyRing({"key-v1": KEY_ONE, "key-v2": KEY_TWO}, active_key_id="key-v2")
    rotated_codec, rotated_replay = make_codec(tmp_path / "rotated", clock, keys=rotated_keys)
    try:
        assert rotated_codec.open(old_envelope, audience="worker").payload == b"before rotation"
        assert (
            rotated_codec.seal(
                b"after rotation", audience="worker", ttl=timedelta(minutes=1)
            ).metadata.key_id
            == "key-v2"
        )
    finally:
        rotated_replay.close()

    retired_codec, retired_replay = make_codec(
        tmp_path / "retired",
        clock,
        keys=RotatingKeyRing({"key-v2": KEY_TWO}, active_key_id="key-v2"),
    )
    try:
        with pytest.raises(KeyUnavailableError, match="key is unavailable"):
            retired_codec.open(old_envelope, audience="worker")
    finally:
        retired_replay.close()


def test_sqlite_replay_protector_is_cross_connection_bounded_and_purges(tmp_path: Path) -> None:
    database = tmp_path / "replay.sqlite3"
    first = SqliteReplayProtector(database, capacity=1)
    second = SqliteReplayProtector(database, capacity=1)
    try:
        assert first.claim("msg-1", expires_at=NOW + timedelta(seconds=5), now=NOW) is True
        assert second.claim("msg-1", expires_at=NOW + timedelta(seconds=5), now=NOW) is False
        with pytest.raises(ReplayCapacityError, match="capacity"):
            second.claim("msg-2", expires_at=NOW + timedelta(seconds=10), now=NOW)
        assert second.claim(
            "msg-2", expires_at=NOW + timedelta(seconds=10), now=NOW + timedelta(seconds=5)
        )
        with pytest.raises(ValueError, match="safe content-free"):
            first.claim("unsafe id", expires_at=NOW + timedelta(seconds=1), now=NOW)
    finally:
        first.close()
        second.close()


def test_sqlite_encrypted_channel_round_trip_capacity_expiry_and_deletion(tmp_path: Path) -> None:
    clock = MutableClock(NOW)
    codec, replay = make_codec(tmp_path, clock)
    channel = SqliteEncryptedEnvelopeChannel(
        tmp_path / "channel.sqlite3", capacity=1, max_ciphertext_bytes=128, clock=clock
    )
    try:
        first = codec.seal(b"one", audience="worker", ttl=timedelta(seconds=2))
        channel.publish(first)
        fetched = channel.fetch(first.metadata.message_id)
        assert fetched == first
        with pytest.raises(TransportCapacityError, match="capacity"):
            channel.publish(codec.seal(b"two", audience="worker", ttl=timedelta(seconds=3)))

        clock.advance(timedelta(seconds=2))
        with pytest.raises(EnvelopeNotFoundError, match="unavailable"):
            channel.fetch(first.metadata.message_id)
        second = codec.seal(b"two", audience="worker", ttl=timedelta(seconds=3))
        channel.publish(second)
        acknowledgement = channel.delete(second.metadata.message_id)
        assert acknowledgement.was_present is True
        assert acknowledgement.verified_absent is True
        assert channel.delete(second.metadata.message_id).was_present is False
    finally:
        channel.close()
        replay.close()


def test_sqlite_encrypted_channel_rejects_bad_sizes_and_duplicate_ids(tmp_path: Path) -> None:
    clock = MutableClock(NOW)
    codec, replay = make_codec(tmp_path, clock)
    channel = SqliteEncryptedEnvelopeChannel(
        tmp_path / "channel.sqlite3", capacity=2, max_ciphertext_bytes=65, clock=clock
    )
    try:
        envelope = codec.seal(b"payload", audience="worker", ttl=timedelta(minutes=1))
        channel.publish(envelope)
        with pytest.raises(EnvelopeAlreadyExistsError, match="identifier is unavailable"):
            channel.publish(envelope)
        with pytest.raises(EnvelopeAuthenticationError, match="authentication failed"):
            channel.publish(EncryptedEnvelope(envelope.metadata, b"tiny", envelope.ciphertext))
        oversized = EncryptedEnvelope(envelope.metadata, envelope.nonce, b"x" * 66)
        with pytest.raises(PayloadTooLargeError, match="channel limit"):
            channel.publish(oversized)
    finally:
        channel.close()
        replay.close()


class RefusingDeletionChannel:
    def __init__(self, envelope: EncryptedEnvelope) -> None:
        self.envelope = envelope

    def publish(self, envelope: EncryptedEnvelope) -> None:
        self.envelope = envelope

    def fetch(self, message_id: str) -> EncryptedEnvelope:
        return self.envelope

    def delete(self, message_id: str) -> DeletionAcknowledgement:
        return DeletionAcknowledgement(message_id, NOW, was_present=True, verified_absent=False)


def test_secure_payload_transport_returns_safe_receipts_and_requires_verified_deletion(
    tmp_path: Path,
) -> None:
    clock = MutableClock(NOW)
    codec, replay = make_codec(tmp_path, clock)
    initial = codec.seal(b"initial", audience="worker", ttl=timedelta(minutes=1))
    channel = RefusingDeletionChannel(initial)
    transport = SecurePayloadTransport(codec, channel)
    try:
        receipt = transport.publish(b"private request", audience="worker", ttl=timedelta(minutes=1))
        assert receipt.audience == "worker"
        assert "private request" not in repr(receipt)
        assert (
            transport.receive(receipt.message_id, audience="worker").payload == b"private request"
        )
        with pytest.raises(DeletionNotAcknowledgedError, match="not verified"):
            transport.acknowledge_deletion(receipt.message_id)
    finally:
        replay.close()


def test_secure_payload_transport_consumes_only_after_verified_deletion(tmp_path: Path) -> None:
    clock = MutableClock(NOW)
    codec, replay = make_codec(tmp_path, clock)
    channel = SqliteEncryptedEnvelopeChannel(
        tmp_path / "channel.sqlite3", capacity=2, max_ciphertext_bytes=128, clock=clock
    )
    transport = SecurePayloadTransport(codec, channel)
    try:
        receipt = transport.publish(b"private request", audience="worker", ttl=timedelta(minutes=1))
        received = transport.receive_and_acknowledge(receipt.message_id, audience="worker")
        assert received.payload == b"private request"
        with pytest.raises(EnvelopeNotFoundError, match="unavailable"):
            channel.fetch(receipt.message_id)
    finally:
        channel.close()
        replay.close()


def test_aes_adapter_fails_closed_when_optional_backend_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import = builtins.__import__

    def blocked_import(
        name: str,
        globals: Mapping[str, object] | None = None,
        locals: Mapping[str, object] | None = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> object:
        if name.startswith("cryptography"):
            raise ImportError("simulated missing optional dependency")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(CryptoBackendUnavailableError, match=r"switchsure-core\[crypto\]"):
        Aes256GcmCipher()


def test_aes_adapter_delegates_to_backend_and_maps_invalid_tags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeInvalidTag(Exception):
        pass

    class FakeAesGcm:
        def __init__(self, key: bytes) -> None:
            self.key = key

        def encrypt(self, nonce: bytes, plaintext: bytes, aad: bytes) -> bytes:
            return self.key[:1] + nonce + plaintext + hashlib.sha256(aad).digest()[:16]

        def decrypt(self, nonce: bytes, ciphertext: bytes, aad: bytes) -> bytes:
            prefix = self.key[:1] + nonce
            suffix = hashlib.sha256(aad).digest()[:16]
            if not ciphertext.startswith(prefix) or not ciphertext.endswith(suffix):
                raise FakeInvalidTag
            return ciphertext[len(prefix) : -len(suffix)]

    modules = {
        "cryptography": ModuleType("cryptography"),
        "cryptography.exceptions": ModuleType("cryptography.exceptions"),
        "cryptography.hazmat": ModuleType("cryptography.hazmat"),
        "cryptography.hazmat.primitives": ModuleType("cryptography.hazmat.primitives"),
        "cryptography.hazmat.primitives.ciphers": ModuleType(
            "cryptography.hazmat.primitives.ciphers"
        ),
        "cryptography.hazmat.primitives.ciphers.aead": ModuleType(
            "cryptography.hazmat.primitives.ciphers.aead"
        ),
    }
    modules["cryptography.exceptions"].InvalidTag = FakeInvalidTag  # type: ignore[attr-defined]
    modules["cryptography.hazmat.primitives.ciphers.aead"].AESGCM = FakeAesGcm  # type: ignore[attr-defined]
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    cipher = Aes256GcmCipher()
    nonce = b"n" * 12
    ciphertext = cipher.encrypt(KEY_ONE, nonce, b"payload", b"metadata")
    assert cipher.decrypt(KEY_ONE, nonce, ciphertext, b"metadata") == b"payload"
    with pytest.raises(EnvelopeAuthenticationError, match="authentication failed"):
        cipher.decrypt(KEY_ONE, nonce, ciphertext, b"different-metadata")
    with pytest.raises(ValueError, match="32-byte key"):
        cipher.encrypt(b"short", nonce, b"payload", b"metadata")
