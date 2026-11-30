from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from switchsure_ml import (
    AsrRequest,
    AudioSource,
    FasterWhisperWorkerAdapter,
    FasterWhisperWorkerConfig,
    MissingOptionalDependencyError,
)


class Context:
    def __init__(self) -> None:
        self.cancelled = False

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise RuntimeError("cancelled")


class FakeModel:
    def transcribe(self, _audio: object, **_kwargs: object) -> tuple[object, object]:
        segment = SimpleNamespace(
            text=" hello",
            start=0.0,
            end=0.4,
            avg_logprob=-0.2,
            words=(),
        )
        info = SimpleNamespace(language="en", language_probability=0.9)
        return iter((segment,)), info


def config(snapshot: Path) -> FasterWhisperWorkerConfig:
    return FasterWhisperWorkerConfig(
        model_snapshot=snapshot,
        snapshot_id="sha256-1234567890abcdef",
        model_name="whisper-small",
        device="cpu",
        compute_type="int8",
    )


def request() -> AsrRequest:
    return AsrRequest(
        request_id="opaque-request",
        source_id="opaque-source",
        audio=AudioSource(data=b"private-audio", media_type="audio/wav"),
    )


def test_pinned_worker_adapter_processes_ephemeral_audio(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    calls = 0

    def factory(*_args: object, **_kwargs: object) -> FakeModel:
        nonlocal calls
        calls += 1
        return FakeModel()

    adapter = FasterWhisperWorkerAdapter(config(snapshot), model_factory=factory)

    assert adapter.ready() is True
    evidence = adapter(request(), Context())

    assert calls == 1
    assert evidence.transcript == "hello"
    assert evidence.provenance.model_revision == "sha256-1234567890abcdef"
    assert "private-audio" not in repr(adapter)


def test_worker_adapter_fails_closed_when_snapshot_is_missing(tmp_path: Path) -> None:
    calls = 0

    def factory(*_args: object, **_kwargs: object) -> FakeModel:
        nonlocal calls
        calls += 1
        return FakeModel()

    adapter = FasterWhisperWorkerAdapter(config(tmp_path / "missing"), model_factory=factory)

    assert adapter.ready() is False
    with pytest.raises(MissingOptionalDependencyError, match="backend is unavailable"):
        adapter(request(), Context())
    assert calls == 0


def test_worker_config_requires_absolute_pinned_snapshot(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="absolute local path"):
        config(Path("relative/snapshot"))
    with pytest.raises(ValueError, match="pinned"):
        FasterWhisperWorkerConfig(
            model_snapshot=tmp_path,
            snapshot_id="latest",
            model_name="whisper-small",
        )
