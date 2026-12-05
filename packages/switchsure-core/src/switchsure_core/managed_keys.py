"""KeyProvider for an atomically projected, read-only Secret Manager key ring."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from .secure_transport import KeyMaterial, KeyUnavailableError, RotatingKeyRing

_MAX_DOCUMENT_BYTES = 8192


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate field")
    return fields


class MountedKeyProvider:
    """Read one complete CSI secret revision on each operation, including after rotation."""

    def __init__(self, path: Path) -> None:
        if not path.is_absolute():
            raise ValueError("the managed key file must be an absolute path")
        self._path = path

    def active_key(self) -> KeyMaterial:
        return self._read().active_key()

    def decryption_key(self, key_id: str) -> KeyMaterial:
        return self._read().decryption_key(key_id)

    def _read(self) -> RotatingKeyRing:
        try:
            with self._path.open("rb") as stream:
                content = stream.read(_MAX_DOCUMENT_BYTES + 1)
            if len(content) > _MAX_DOCUMENT_BYTES:
                raise ValueError("key file exceeds size limit")
            document = json.loads(content, object_pairs_hook=_unique_fields)
            if not isinstance(document, dict) or set(document) != {"active_key_id", "keys"}:
                raise ValueError("invalid key ring")
            keys = document["keys"]
            active_key_id = document["active_key_id"]
            if not isinstance(active_key_id, str) or not isinstance(keys, dict):
                raise ValueError("invalid key ring")
            decoded: dict[str, bytes] = {}
            for key_id, value in keys.items():
                if not isinstance(value, str):
                    raise ValueError("invalid key material")
                decoded[key_id] = base64.b64decode(value, validate=True)
            return RotatingKeyRing(decoded, active_key_id=active_key_id)
        except (OSError, ValueError, RecursionError):
            raise KeyUnavailableError("managed envelope keys are unavailable") from None
