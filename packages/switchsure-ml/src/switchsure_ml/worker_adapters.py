"""Optional ASR wiring for the model-neutral bounded worker runtime."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .asr_adapters import FasterWhisperAdapter, MissingOptionalDependencyError
from .asr_contracts import AsrEvidence, AsrRequest

_SNAPSHOT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{6,127}$")


class InferenceCancellationContext(Protocol):
    """Structural subset of ``switchsure_core.InferenceContext``."""

    def raise_if_cancelled(self) -> None: ...


@dataclass(frozen=True, slots=True)
class FasterWhisperWorkerConfig:
    """Pinned local model configuration safe to expose in worker status."""

    model_snapshot: Path
    snapshot_id: str
    model_name: str
    device: str = "auto"
    compute_type: str = "default"

    def __post_init__(self) -> None:
        if not self.model_snapshot.is_absolute():
            raise ValueError("model_snapshot must be an absolute local path")
        if not _SNAPSHOT_ID.fullmatch(self.snapshot_id):
            raise ValueError("snapshot_id must be a pinned, content-free revision identifier")
        if not self.model_name.strip():
            raise ValueError("model_name cannot be blank")


class FasterWhisperWorkerAdapter:
    """Ephemeral audio command processor for a pinned local model snapshot.

    The validated audio gateway can submit ``AsrRequest`` objects containing
    bytes or an absolute temporary path. This adapter never persists either.
    """

    def __init__(
        self,
        config: FasterWhisperWorkerConfig,
        *,
        model_factory: Any | None = None,
    ) -> None:
        self.config = config
        self._adapter = FasterWhisperAdapter(
            str(config.model_snapshot),
            model_revision=config.snapshot_id,
            device=config.device,
            compute_type=config.compute_type,
            model_factory=model_factory,
        )

    def ready(self) -> bool:
        """Require both an existing local snapshot and a loadable backend."""

        return self.config.model_snapshot.is_dir() and self._adapter.ready()

    def __call__(
        self,
        command: AsrRequest,
        context: InferenceCancellationContext,
    ) -> AsrEvidence:
        context.raise_if_cancelled()
        if not self.ready():
            raise MissingOptionalDependencyError(
                "the pinned faster-whisper worker backend is unavailable"
            )
        result = self._adapter.transcribe(command)
        context.raise_if_cancelled()
        return result


__all__ = [
    "FasterWhisperWorkerAdapter",
    "FasterWhisperWorkerConfig",
    "InferenceCancellationContext",
]
