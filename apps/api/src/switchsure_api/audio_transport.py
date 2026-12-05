"""Encrypted, one-use audio job messages shared by the API and private GPU process."""

from __future__ import annotations

import asyncio
import os
import re
import ssl
import struct
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from http.client import HTTPSConnection
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import Request
from pydantic import BaseModel, ConfigDict, Field
from starlette.requests import ClientDisconnect
from switchsure_core.secure_transport import (
    Aes256GcmCipher,
    EncryptedEnvelope,
    EnvelopeCodec,
    EnvelopeMetadata,
    KeyProvider,
    SecurePayloadTransport,
    SqliteEncryptedEnvelopeChannel,
    SqliteReplayProtector,
)

MAX_WAV_BYTES = 16_000 * 2 * 30 + 44
MAX_WIRE_BYTES = MAX_WAV_BYTES + 4096
MEDIA_TYPE = "application/vnd.switchsure.envelope"
JOB_HEADER = "X-SwitchSure-Job"
WORKER_PATH = "/internal/v1/transcribe"
JOB_ID = re.compile(r"job_[0-9a-f]{32}")
MODEL_REVISION = "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
MODEL_DIGEST = "1282821b092f9083adfdb28519965a632b6667a51dc0f1cfbd106cdf90a88ab0"


class InvalidAudioInput(ValueError):
    """A bounded upload could not be validated."""


async def bounded_body(request: Request, limit: int, media_type: str) -> bytes:
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != media_type:
        raise InvalidAudioInput("unsupported media type")
    length = request.headers.get("content-length")
    if length is not None and (
        not length.isascii() or not length.isdigit() or len(length) > 10 or int(length) > limit
    ):
        raise InvalidAudioInput("invalid content length")
    body = bytearray()
    try:
        async with asyncio.timeout(15):
            async for chunk in request.stream():
                if len(body) + len(chunk) > limit:
                    raise InvalidAudioInput("payload too large")
                body.extend(chunk)
    except (TimeoutError, ClientDisconnect) as exc:
        raise InvalidAudioInput("upload incomplete") from exc
    return bytes(body)


_WAV_HEADER = struct.Struct("<4sI4s4sIHHIIHH4sI")


def validate_wav(audio: bytes) -> None:
    """Accept canonical mono 16-bit, 16 kHz PCM WAV of at most 30 seconds."""
    size = len(audio) - _WAV_HEADER.size
    if not 0 < size <= MAX_WAV_BYTES - 44 or size % 2:
        raise InvalidAudioInput("invalid PCM size")
    expected = (
        b"RIFF",
        len(audio) - 8,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        16_000,
        32_000,
        2,
        16,
        b"data",
        size,
    )
    if _WAV_HEADER.unpack_from(audio) != expected:
        raise InvalidAudioInput("unsupported PCM layout")


class _Header(BaseModel):
    model_config = ConfigDict(extra="forbid")
    protocol_version: str
    message_id: str
    key_id: str
    audience: str
    created_at: datetime
    expires_at: datetime


def encode_envelope(envelope: EncryptedEnvelope) -> bytes:
    header = (
        _Header.model_validate(envelope.metadata, from_attributes=True).model_dump_json().encode()
    )
    return len(header).to_bytes(2, "big") + header + envelope.nonce + envelope.ciphertext


def decode_envelope(wire: bytes) -> EncryptedEnvelope:
    length = int.from_bytes(wire[:2], "big")
    if not 0 < length <= 2048 or not 2 + length + 12 + 16 <= len(wire) <= MAX_WIRE_BYTES:
        raise ValueError("invalid envelope length")
    header = _Header.model_validate_json(wire[2 : 2 + length])
    offset = 2 + length
    return EncryptedEnvelope(
        EnvelopeMetadata(**header.model_dump()), wire[offset : offset + 12], wire[offset + 12 :]
    )


class EnvelopeMailbox:
    """Consume through a bounded in-memory ciphertext channel and durable replay ledger."""

    def __init__(self, keys: KeyProvider, replay_db: Path) -> None:
        if not replay_db.is_absolute():
            raise ValueError("worker replay ledger requires an absolute path")
        cipher = Aes256GcmCipher()
        self.replay = SqliteReplayProtector(replay_db)
        self.codec = EnvelopeCodec(keys, cipher, self.replay, max_payload_bytes=MAX_WAV_BYTES)
        self.channel = SqliteEncryptedEnvelopeChannel(
            ":memory:", capacity=8, max_ciphertext_bytes=MAX_WAV_BYTES + 16
        )
        self.transport = SecurePayloadTransport(self.codec, self.channel)

    @classmethod
    def from_env(cls) -> EnvelopeMailbox:
        from switchsure_core.managed_keys import MountedKeyProvider

        keys = MountedKeyProvider(Path(os.environ["SWITCHSURE_ENVELOPE_KEYS_FILE"]))
        keys.active_key()
        return cls(keys, Path(os.environ["SWITCHSURE_WORKER_REPLAY_DB"]))

    def consume(self, envelope: EncryptedEnvelope, audience: str) -> bytes:
        self.channel.publish(envelope)
        try:
            return self.transport.receive_and_acknowledge(
                envelope.metadata.message_id,
                audience=audience,
            ).payload
        except BaseException:
            self.transport.acknowledge_deletion(envelope.metadata.message_id)
            raise

    def close(self) -> None:
        self.channel.close()
        self.replay.close()


@dataclass(frozen=True, slots=True)
class AudioDispatch:
    job_id: str
    envelope: EncryptedEnvelope


class GpuTranscript(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    text: str = Field(min_length=1, max_length=16384, repr=False)
    model_revision: str = Field(pattern=f"^{MODEL_REVISION}$")
    # The worker has no fitted confidence estimator. Every result needs user review.
    requires_review: Literal[True] = True


def seal_audio(mailbox: EnvelopeMailbox, job_id: str, audio: bytes) -> AudioDispatch:
    validate_wav(audio)
    envelope = mailbox.codec.seal(audio, audience=f"gpu.{job_id}", ttl=timedelta(minutes=2))
    return AudioDispatch(job_id, envelope)


class HttpsWorker:
    """Direct authenticated HTTPS, fixed origin and route, with bounded responses."""

    def __init__(self, origin: str, tls_context: Callable[[], ssl.SSLContext]) -> None:
        url = urlsplit(origin)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.path not in ("", "/")
            or url.query
            or url.fragment
        ):
            raise ValueError("worker URL must be an HTTPS origin")
        self._host, self._port = url.hostname, url.port
        self._tls_context = tls_context

    def _connect(self, timeout: float) -> HTTPSConnection:
        return HTTPSConnection(self._host, self._port, timeout=timeout, context=self._tls_context())

    def ready(self) -> bool:
        connection = self._connect(2.0)
        try:
            connection.request("GET", "/health/ready")
            return connection.getresponse().status == 200
        finally:
            connection.close()

    def __call__(self, job: AudioDispatch) -> bytes:
        connection = self._connect(40.0)
        try:
            connection.request(
                "POST",
                WORKER_PATH,
                encode_envelope(job.envelope),
                headers={JOB_HEADER: job.job_id, "Content-Type": MEDIA_TYPE},
            )
            response = connection.getresponse()
            if response.status != 200 or response.getheader("Content-Type") != MEDIA_TYPE:
                raise RuntimeError("GPU worker unavailable")
            wire = response.read(MAX_WIRE_BYTES + 1)
            if len(wire) > MAX_WIRE_BYTES:
                raise ValueError("oversized GPU worker response")
            return wire
        finally:
            connection.close()
