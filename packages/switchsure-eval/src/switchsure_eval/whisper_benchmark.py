"""Fail-closed, privacy-safe execution for the Phase-1 Whisper baseline.

The runner deliberately keeps transcripts in memory.  Its artifact contains
only aggregate/edit statistics and salted record keys, never audio paths,
reference text, hypotheses, or entity surfaces.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, suppress
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import ModuleType
from typing import Final, Self

from switchsure_ml.asr_adapters import AsrAdapterError
from switchsure_ml.asr_contracts import AsrEvidencePort, AsrOptions, AsrRequest, AudioSource
from switchsure_ml.data_governance import (
    DatasetApproval,
    DatasetUse,
    DatasetUseNotApproved,
    require_approved_dataset,
)
from switchsure_ml.dataset_manifest import (
    DataRecord,
    DatasetManifest,
    DataSplit,
    ManifestValidationError,
)

from .metrics import EditCounts, word_error_counts
from .normalization import NORMALIZATION_VERSION, normalize_transcript

_SHA256_PREFIX: Final = "sha256:"
_SCENARIOS: Final = ("Conversation", "Extempore", "Read")


class BenchmarkBackend(StrEnum):
    FASTER_WHISPER = "faster-whisper"
    FIXTURE = "fixture"


class RunStatus(StrEnum):
    BLOCKED = "blocked"
    SMOKE = "smoke"
    COMPLETE = "complete"


class RecordOutcome(StrEnum):
    SUCCESS = "success"
    MISSING_AUDIO = "missing_audio"
    AUDIO_HASH_MISMATCH = "audio_hash_mismatch"
    MISSING_REFERENCE = "missing_reference"
    INVALID_REFERENCE = "invalid_reference"
    TIMEOUT = "timeout"
    DECODER_FAILURE = "decoder_failure"
    BACKEND_PROVENANCE_MISMATCH = "backend_provenance_mismatch"


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    run_id: str
    backend: BenchmarkBackend
    model_id: str
    model_revision: str
    split: DataSplit
    seed: int
    git_commit: str
    environment_lock_hash: str
    device: str = "auto"
    compute_type: str = "default"
    beam_size: int = 5
    word_timestamps: bool = True
    vad_filter: bool = True
    multilingual: bool = True
    allow_locked_test: bool = False
    fixture_smoke_only: bool = False
    local_model_snapshot: Path | None = None
    bootstrap_resamples: int = 10_000
    confidence_level: float = 0.95
    minimum_reportable_subgroup: int = 20

    def __post_init__(self) -> None:
        required = (
            self.run_id,
            self.model_id,
            self.model_revision,
            self.git_commit,
            self.environment_lock_hash,
            self.device,
            self.compute_type,
        )
        if any(not value.strip() for value in required):
            raise ValueError("benchmark provenance fields cannot be blank")
        if self.beam_size < 1:
            raise ValueError("beam_size must be positive")
        if self.bootstrap_resamples < 100 or not 0.0 < self.confidence_level < 1.0:
            raise ValueError("invalid speaker bootstrap configuration")
        if self.minimum_reportable_subgroup < 2:
            raise ValueError("subgroup reporting requires at least two speakers")
        if self.backend is BenchmarkBackend.FIXTURE and not self.fixture_smoke_only:
            raise ValueError("fixture backend must be explicitly marked smoke-only")
        if self.split is DataSplit.TEST and not self.allow_locked_test:
            raise ValueError("locked test execution requires explicit authorization")


@dataclass(frozen=True, slots=True)
class PreflightIssue:
    code: str
    detail: str


@dataclass(frozen=True, slots=True)
class HardwareSnapshot:
    operating_system: str
    machine: str
    processor: str
    python_version: str
    logical_cpu_count: int | None
    accelerator: str | None
    accelerator_driver_version: str | None = None
    accelerator_memory_total_mb: float | None = None
    accelerator_probe: str | None = None


@dataclass(frozen=True, slots=True)
class PrivateEditSummary:
    substitutions: int
    deletions: int
    insertions: int
    correct: int

    @classmethod
    def from_counts(cls, counts: EditCounts) -> PrivateEditSummary:
        return cls(
            substitutions=counts.substitutions,
            deletions=counts.deletions,
            insertions=counts.insertions,
            correct=counts.correct,
        )

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def reference_length(self) -> int:
        return self.substitutions + self.deletions + self.correct


@dataclass(frozen=True, slots=True)
class RecordResult:
    record_key: str
    outcome: RecordOutcome
    duration_ms: int
    latency_ms: float | None = None
    real_time_factor: float | None = None
    normalized_word_edits: PrivateEditSummary | None = None
    surface_word_edits: PrivateEditSummary | None = None
    normalized_character_edits: PrivateEditSummary | None = None
    surface_character_edits: PrivateEditSummary | None = None
    failure_code: str | None = None


@dataclass(frozen=True, slots=True)
class RecognitionSummary:
    speaker_count: int
    scored_record_count: int
    reference_words: int
    reference_characters: int
    normalized_wer: float | None
    normalized_cer: float | None
    wer_interval: tuple[float, float] | None
    cer_interval: tuple[float, float] | None


@dataclass(frozen=True, slots=True)
class AggregateResult:
    record_count: int
    outcome_counts: tuple[tuple[str, int], ...]
    normalized_wer: float | None
    surface_wer: float | None
    normalized_cer: float | None
    surface_cer: float | None
    recognition: RecognitionSummary
    scenario_subgroups: dict[str, RecognitionSummary | None]
    bootstrap_resamples: int
    confidence_level: float
    minimum_reportable_subgroup: int
    metric_limitations: tuple[str, ...]
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    cold_start_ms: float | None
    real_time_factor: float | None
    peak_memory_mb: float | None
    peak_memory_method: str | None
    peak_gpu_memory_mb: float | None = None
    peak_gpu_memory_method: str | None = None


@dataclass(frozen=True, slots=True)
class BenchmarkArtifact:
    schema_version: str
    status: RunStatus
    run_id: str
    config_hash: str
    git_commit: str
    environment_lock_hash: str
    dataset_manifest_hash: str | None
    split_hash: str | None
    split: str
    device: str | None
    normalization_version: str
    backend: str
    backend_version: str | None
    model_id: str
    model_revision: str
    seed: int
    hardware: HardwareSnapshot
    preflight_issues: tuple[PreflightIssue, ...]
    aggregate: AggregateResult | None
    records: tuple[RecordResult, ...]
    privacy_notice: str = (
        "No audio path, transcript, hypothesis, or entity surface is stored in this artifact."
    )

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_directory(path: Path) -> str:
    """Hash a local model snapshot without exposing its absolute path."""

    digest = hashlib.sha256()
    files = sorted(candidate for candidate in path.rglob("*") if candidate.is_file())
    if not files:
        raise ValueError("model snapshot contains no files")
    for candidate in files:
        relative = candidate.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(_digest_file(candidate)))
    return digest.hexdigest()


def _config_hash(config: BenchmarkConfig) -> str:
    public = {
        "backend": config.backend.value,
        "beam_size": config.beam_size,
        "compute_type": config.compute_type,
        "device": config.device,
        "fixture_smoke_only": config.fixture_smoke_only,
        "model_id": config.model_id,
        "model_revision": config.model_revision,
        "multilingual": config.multilingual,
        "run_id": config.run_id,
        "seed": config.seed,
        "split": config.split.value,
        "vad_filter": config.vad_filter,
        "word_timestamps": config.word_timestamps,
        "bootstrap_resamples": config.bootstrap_resamples,
        "confidence_level": config.confidence_level,
        "minimum_reportable_subgroup": config.minimum_reportable_subgroup,
    }
    encoded = json.dumps(public, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return _SHA256_PREFIX + _digest_bytes(encoded)


def _percentile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _accelerator_name() -> str | None:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return None
    try:
        result = subprocess.run(
            [executable, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            check=False,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    names = tuple(line.strip() for line in result.stdout.splitlines() if line.strip())
    return ", ".join(names) or None


@dataclass(frozen=True, slots=True)
class _NvmlHardware:
    names: tuple[str, ...]
    driver_version: str | None
    total_memory_mb: float | None


def _load_pynvml() -> ModuleType | None:
    try:
        module = importlib.import_module("pynvml")
    except ImportError:
        return None
    return module


def _as_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _nvml_hardware() -> _NvmlHardware | None:
    nvml = _load_pynvml()
    if nvml is None:
        return None
    initialized = False
    try:
        nvml.nvmlInit()
        initialized = True
        handles = tuple(
            nvml.nvmlDeviceGetHandleByIndex(index) for index in range(nvml.nvmlDeviceGetCount())
        )
        if not handles:
            return None
        names = tuple(_as_text(nvml.nvmlDeviceGetName(handle)) for handle in handles)
        driver = _as_text(nvml.nvmlSystemGetDriverVersion())
        total_bytes = sum(int(nvml.nvmlDeviceGetMemoryInfo(handle).total) for handle in handles)
        return _NvmlHardware(
            names=names,
            driver_version=driver,
            total_memory_mb=total_bytes / (1024 * 1024),
        )
    except Exception:  # pragma: no cover - hardware/driver dependent
        return None
    finally:
        if initialized:
            with suppress(Exception):
                nvml.nvmlShutdown()


def hardware_snapshot() -> HardwareSnapshot:
    nvml = _nvml_hardware()
    smi_name = _accelerator_name()
    return HardwareSnapshot(
        operating_system=platform.platform(),
        machine=platform.machine(),
        processor=platform.processor(),
        python_version=platform.python_version(),
        logical_cpu_count=os.cpu_count(),
        accelerator=smi_name or (", ".join(nvml.names) if nvml else None),
        accelerator_driver_version=nvml.driver_version if nvml else None,
        accelerator_memory_total_mb=nvml.total_memory_mb if nvml else None,
        accelerator_probe="nvidia-smi" if smi_name else ("pynvml" if nvml else None),
    )


class _GpuMemoryTracker(AbstractContextManager["_GpuMemoryTracker"]):
    """Sample this process' NVML allocation, with a labelled device-use fallback."""

    def __init__(self, *, interval_seconds: float = 0.05) -> None:
        self._interval_seconds = interval_seconds
        self._nvml: ModuleType | None = None
        self._handles: tuple[object, ...] = ()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._process_peak_bytes: int | None = None
        self._device_peak_bytes: int | None = None

    def __enter__(self) -> Self:
        nvml = _load_pynvml()
        if nvml is None:
            return self
        try:
            nvml.nvmlInit()
            handles = tuple(
                nvml.nvmlDeviceGetHandleByIndex(index) for index in range(nvml.nvmlDeviceGetCount())
            )
        except Exception:  # pragma: no cover - hardware/driver dependent
            with suppress(Exception):
                nvml.nvmlShutdown()
            return self
        if not handles:
            nvml.nvmlShutdown()
            return self
        self._nvml = nvml
        self._handles = handles
        self._stop.clear()
        self._sample()
        self._thread = threading.Thread(target=self._sample_until_stopped, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self._interval_seconds * 4))
        self._sample()
        if self._nvml is not None:
            with suppress(Exception):
                self._nvml.nvmlShutdown()
        self._nvml = None
        self._handles = ()

    def _sample_until_stopped(self) -> None:
        while not self._stop.wait(self._interval_seconds):
            self._sample()

    def _sample(self) -> None:
        nvml = self._nvml
        if nvml is None:
            return
        pid = os.getpid()
        process_total = 0
        process_seen = False
        device_total = 0
        for handle in self._handles:
            with suppress(Exception):
                device_total += int(nvml.nvmlDeviceGetMemoryInfo(handle).used)
            device_process_bytes: list[int] = []
            for method_name in (
                "nvmlDeviceGetComputeRunningProcesses",
                "nvmlDeviceGetGraphicsRunningProcesses",
            ):
                method = getattr(nvml, method_name, None)
                if method is None:
                    continue
                try:
                    processes = method(handle)
                except Exception:
                    continue
                for process in processes:
                    used = getattr(process, "usedGpuMemory", None)
                    if (
                        getattr(process, "pid", None) == pid
                        and isinstance(used, int)
                        and 0 <= used < 2**63
                    ):
                        device_process_bytes.append(used)
            if device_process_bytes:
                process_seen = True
                process_total += max(device_process_bytes)
        if device_total:
            self._device_peak_bytes = max(self._device_peak_bytes or 0, device_total)
        if process_seen:
            self._process_peak_bytes = max(self._process_peak_bytes or 0, process_total)

    def result(self) -> tuple[float | None, str | None]:
        if self._process_peak_bytes is not None:
            return self._process_peak_bytes / (1024 * 1024), "nvml_sampled_process_allocation"
        if self._device_peak_bytes is not None:
            return (
                self._device_peak_bytes / (1024 * 1024),
                "nvml_sampled_device_used_fallback_includes_other_processes",
            )
        return None, None


def _peak_memory_mb() -> tuple[float | None, str | None]:
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            process = ctypes.windll.kernel32.GetCurrentProcess()
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                process, ctypes.byref(counters), counters.cb
            )
            if ok:
                return counters.PeakWorkingSetSize / (1024 * 1024), "process_peak_working_set"
        except (AttributeError, OSError):
            return None, None
    return None, None


def preflight(
    manifest: DatasetManifest,
    config: BenchmarkConfig,
    data_root: Path,
    approvals: tuple[DatasetApproval, ...] = (),
) -> tuple[PreflightIssue, ...]:
    """Return every blocker; an experiment may run only when this tuple is empty."""

    issues: list[PreflightIssue] = []
    try:
        manifest.validate(require_governance_approval=True)
    except ManifestValidationError as error:
        issues.extend(
            PreflightIssue(code, "manifest validation failed")
            for code in sorted({item.code for item in error.issues})
        )

    if manifest.normalization_version != NORMALIZATION_VERSION:
        issues.append(
            PreflightIssue(
                "normalization_version_mismatch",
                "manifest normalization version does not match the evaluator",
            )
        )
    if config.model_revision.upper() == "UNPINNED":
        issues.append(PreflightIssue("model_revision_unpinned", "model revision must be immutable"))

    selected = tuple(record for record in manifest.records if record.split is config.split)
    if not selected:
        issues.append(PreflightIssue("empty_split", "selected split has no records"))

    if config.backend is BenchmarkBackend.FASTER_WHISPER:
        sources = {source.dataset_id: source for source in manifest.sources}
        selected_source_ids = sorted({record.dataset_id for record in selected})
        if config.run_id == "phase1-tamil-english-zero-shot":
            indicvoices = sources.get("ai4bharat-indicvoices-tamil")
            if (
                selected_source_ids != ["ai4bharat-indicvoices-tamil"]
                or indicvoices is None
                or indicvoices.version != "c96f9088f138cf89d419da7e8e643e1f05c00a87"
            ):
                issues.append(
                    PreflightIssue("registered_source_mismatch", "expected audited Tamil snapshot")
                )
            if config.device != "cuda" or config.model_id != "large-v3-turbo":
                issues.append(
                    PreflightIssue(
                        "registered_backbone_mismatch", "expected large-v3-turbo on CUDA"
                    )
                )
        required_uses = [DatasetUse.CODE_SWITCH_EVALUATION]
        if config.split is DataSplit.TEST:
            required_uses.append(DatasetUse.LOCKED_TEST)
        for dataset_id in selected_source_ids:
            source = sources.get(dataset_id)
            if source is None:
                continue
            for intended_use in required_uses:
                try:
                    require_approved_dataset(
                        approvals,
                        dataset_id=source.dataset_id,
                        version=source.version,
                        intended_use=intended_use,
                    )
                except DatasetUseNotApproved:
                    issues.append(
                        PreflightIssue(
                            "dataset_use_not_approved",
                            f"an exact dataset version is not approved for {intended_use.value}",
                        )
                    )
        if importlib.util.find_spec("faster_whisper") is None:
            issues.append(
                PreflightIssue(
                    "backend_missing",
                    "faster-whisper is not installed in this environment",
                )
            )
        snapshot = config.local_model_snapshot
        if snapshot is None:
            issues.append(
                PreflightIssue(
                    "immutable_model_snapshot_required",
                    "faster-whisper execution requires a pinned local model snapshot",
                )
            )
        elif not snapshot.is_absolute() or not snapshot.is_dir():
            issues.append(
                PreflightIssue("model_snapshot_missing", "local model snapshot is unavailable")
            )
        elif config.model_revision.startswith(_SHA256_PREFIX):
            observed: str | None = None
            try:
                observed = hash_directory(snapshot)
            except (OSError, ValueError):
                issues.append(
                    PreflightIssue(
                        "model_snapshot_unreadable",
                        "local model snapshot is empty or unreadable",
                    )
                )
            if observed is not None and observed != config.model_revision.removeprefix(
                _SHA256_PREFIX
            ):
                issues.append(
                    PreflightIssue(
                        "model_hash_mismatch",
                        "local model snapshot hash does not match",
                    )
                )
        else:
            issues.append(
                PreflightIssue(
                    "model_revision_not_content_hash",
                    "local faster-whisper model revision must use sha256:<digest>",
                )
            )

    if config.split is DataSplit.TEST and issues:
        return tuple(issues)
    for record in selected:
        audio_path = data_root / Path(record.audio_path)
        if not audio_path.is_file():
            issues.append(
                PreflightIssue("missing_audio", "one or more audio files are unavailable")
            )
            break
    for record in selected:
        if record.transcript_path is None or not (data_root / record.transcript_path).is_file():
            issues.append(
                PreflightIssue(
                    "missing_reference",
                    "one or more reference transcripts are unavailable",
                )
            )
            break
    return tuple(issues)


def _read_reference(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        payload = json.loads(text)
        if not isinstance(payload, Mapping) or not isinstance(payload.get("transcript"), str):
            raise ValueError("reference JSON must contain a transcript string")
        text = payload["transcript"]
    if not text.strip():
        raise ValueError("reference transcript is empty")
    return text


def _record_key(manifest_hash: str, record_id: str) -> str:
    return _digest_bytes(f"{manifest_hash}:{record_id}".encode())


def _empty_result(record: DataRecord, key: str, outcome: RecordOutcome) -> RecordResult:
    return RecordResult(
        record_key=key,
        outcome=outcome,
        duration_ms=record.duration_ms,
        failure_code=outcome.value,
    )


def _recognition_summary(
    rows: Sequence[tuple[DataRecord, RecordResult]],
    config: BenchmarkConfig,
    *,
    minimum_speakers: int = 0,
) -> RecognitionSummary | None:
    by_speaker: dict[str, list[int]] = {}
    scored = 0
    for record, result in rows:
        words = result.normalized_word_edits
        chars = result.normalized_character_edits
        if (
            words is None
            or chars is None
            or not words.reference_length
            or not chars.reference_length
        ):
            continue
        totals = by_speaker.setdefault(record.speaker_id, [0, 0, 0, 0])
        totals[0] += words.errors
        totals[1] += words.reference_length
        totals[2] += chars.errors
        totals[3] += chars.reference_length
        scored += 1
    if len(by_speaker) < minimum_speakers:
        return None
    clusters = [by_speaker[key] for key in sorted(by_speaker)]
    word_errors, words_total, char_errors, chars_total = (
        sum(row[i] for row in clusters) for i in range(4)
    )
    wer_interval = cer_interval = None
    if len(clusters) >= 2:
        rng = random.Random(config.seed)
        wers, cers = [], []
        for _ in range(config.bootstrap_resamples):
            sample = rng.choices(clusters, k=len(clusters))
            words_err, words_n, chars_err, chars_n = map(sum, zip(*sample, strict=True))
            wers.append(words_err / words_n)
            cers.append(chars_err / chars_n)
        tail = (1 - config.confidence_level) / 2

        def bounds(draws: list[float]) -> tuple[float, float]:
            lo, hi = _percentile(draws, tail), _percentile(draws, 1 - tail)
            assert lo is not None and hi is not None
            return lo, hi

        wer_interval, cer_interval = bounds(wers), bounds(cers)
    return RecognitionSummary(
        speaker_count=len(clusters),
        scored_record_count=scored,
        reference_words=words_total,
        reference_characters=chars_total,
        normalized_wer=word_errors / words_total if words_total else None,
        normalized_cer=char_errors / chars_total if chars_total else None,
        wer_interval=wer_interval,
        cer_interval=cer_interval,
    )


def _aggregate(
    selected: Sequence[DataRecord],
    results: Sequence[RecordResult],
    config: BenchmarkConfig,
    gpu_peak: tuple[float | None, str | None] = (None, None),
) -> AggregateResult:
    rows = list(zip(selected, results, strict=True))
    recognition = _recognition_summary(rows, config)
    assert recognition is not None
    by_scenario: dict[str, list[tuple[DataRecord, RecordResult]]] = defaultdict(list)
    for record, result in rows:
        scenario = dict(record.metadata).get("scenario")
        if scenario in _SCENARIOS:
            by_scenario[scenario].append((record, result))
    surface = [item.surface_word_edits for item in results if item.surface_word_edits]
    surface_chars = [
        item.surface_character_edits for item in results if item.surface_character_edits
    ]

    def error_rate(items: Sequence[PrivateEditSummary]) -> float | None:
        denominator = sum(item.reference_length for item in items)
        return sum(item.errors for item in items) / denominator if denominator else None

    latencies = [item.latency_ms for item in results if item.latency_ms is not None]
    durations = [item.duration_ms for item in results if item.latency_ms is not None]
    peak_memory, peak_method = _peak_memory_mb()
    counts = Counter(item.outcome.value for item in results)
    return AggregateResult(
        record_count=len(results),
        outcome_counts=tuple(sorted(counts.items())),
        normalized_wer=recognition.normalized_wer,
        surface_wer=error_rate(surface),
        normalized_cer=recognition.normalized_cer,
        surface_cer=error_rate(surface_chars),
        recognition=recognition,
        scenario_subgroups={
            scenario: _recognition_summary(
                by_scenario[scenario], config, minimum_speakers=config.minimum_reportable_subgroup
            )
            for scenario in _SCENARIOS
        },
        bootstrap_resamples=config.bootstrap_resamples,
        confidence_level=config.confidence_level,
        minimum_reportable_subgroup=config.minimum_reportable_subgroup,
        metric_limitations=(
            "switch_region_and_per_language_wer_require_gold_token_alignments",
            "entity_and_calibration_metrics_require_gold_annotations",
        ),
        latency_p50_ms=_percentile(latencies, 0.5),
        latency_p95_ms=_percentile(latencies, 0.95),
        cold_start_ms=latencies[0] if latencies else None,
        real_time_factor=(sum(latencies) / sum(durations))
        if durations and sum(durations)
        else None,
        peak_memory_mb=peak_memory,
        peak_memory_method=peak_method,
        peak_gpu_memory_mb=gpu_peak[0],
        peak_gpu_memory_method=gpu_peak[1],
    )


def _backend_version(backend: BenchmarkBackend) -> str | None:
    if backend is BenchmarkBackend.FIXTURE:
        return "deterministic-fixture-v1"
    try:
        from importlib.metadata import version

        return version("faster-whisper")
    except Exception:  # pragma: no cover - defensive metadata lookup
        return None


def blocked_artifact(
    manifest: DatasetManifest | None,
    config: BenchmarkConfig,
    issues: tuple[PreflightIssue, ...],
) -> BenchmarkArtifact:
    return BenchmarkArtifact(
        schema_version="1.2",
        status=RunStatus.BLOCKED,
        run_id=config.run_id,
        config_hash=_config_hash(config),
        git_commit=config.git_commit,
        environment_lock_hash=config.environment_lock_hash,
        dataset_manifest_hash=_SHA256_PREFIX + manifest.stable_hash() if manifest else None,
        split_hash=_SHA256_PREFIX + manifest.split_hash(config.split) if manifest else None,
        split=config.split.value,
        device=None,
        normalization_version=NORMALIZATION_VERSION,
        backend=config.backend.value,
        backend_version=_backend_version(config.backend),
        model_id=config.model_id,
        model_revision=config.model_revision,
        seed=config.seed,
        hardware=hardware_snapshot(),
        preflight_issues=issues,
        aggregate=None,
        records=(),
    )


def run_benchmark(
    manifest: DatasetManifest,
    config: BenchmarkConfig,
    data_root: Path,
    adapter: AsrEvidencePort,
    *,
    approvals: tuple[DatasetApproval, ...] = (),
    monotonic: Callable[[], float] = time.perf_counter,
    runtime_device: Callable[[], str | None] | None = None,
) -> BenchmarkArtifact:
    """Run a validated split and return a content-redacted research artifact."""

    issues = preflight(manifest, config, data_root, approvals)
    if issues:
        return blocked_artifact(manifest, config, issues)
    if config.backend is BenchmarkBackend.FASTER_WHISPER and runtime_device is None:
        return blocked_artifact(
            manifest,
            config,
            (PreflightIssue("runtime_device_unverified", "loaded backend device is required"),),
        )

    manifest_hash = manifest.stable_hash()
    results: list[RecordResult] = []
    gpu_peak_mb: float | None = None
    gpu_peak_method: str | None = None
    selected = tuple(record for record in manifest.records if record.split is config.split)
    for record in selected:
        key = _record_key(manifest_hash, record.record_id)
        audio_path = (data_root / record.audio_path).resolve()
        reference_path = (
            (data_root / record.transcript_path).resolve() if record.transcript_path else None
        )
        if not audio_path.is_file():
            results.append(_empty_result(record, key, RecordOutcome.MISSING_AUDIO))
            continue
        if _digest_file(audio_path) != record.audio_sha256:
            results.append(_empty_result(record, key, RecordOutcome.AUDIO_HASH_MISMATCH))
            continue
        if reference_path is None or not reference_path.is_file():
            results.append(_empty_result(record, key, RecordOutcome.MISSING_REFERENCE))
            continue
        try:
            reference = _read_reference(reference_path)
        except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
            results.append(_empty_result(record, key, RecordOutcome.INVALID_REFERENCE))
            continue
        normalized_reference = normalize_transcript(reference)
        if not normalized_reference.tokens:
            results.append(_empty_result(record, key, RecordOutcome.INVALID_REFERENCE))
            continue

        request = AsrRequest(
            request_id=key,
            source_id=record.record_id,
            audio=AudioSource(path=audio_path),
            options=AsrOptions(
                beam_size=config.beam_size,
                word_timestamps=config.word_timestamps,
                vad_filter=config.vad_filter,
                multilingual=config.multilingual,
            ),
        )
        started = monotonic()
        outcome = RecordOutcome.SUCCESS
        hypothesis = ""
        try:
            if config.backend is BenchmarkBackend.FASTER_WHISPER:
                with _GpuMemoryTracker() as gpu_tracker:
                    evidence = adapter.transcribe(request)
                observed_peak, observed_method = gpu_tracker.result()
                if observed_peak is not None and (
                    gpu_peak_mb is None or observed_peak > gpu_peak_mb
                ):
                    gpu_peak_mb = observed_peak
                    gpu_peak_method = observed_method
            else:
                evidence = adapter.transcribe(request)
            if config.backend is BenchmarkBackend.FASTER_WHISPER and (
                evidence.provenance.adapter != config.backend.value
                or evidence.provenance.model_revision != config.model_revision
                or evidence.provenance.model_id
                not in {config.model_id, str(config.local_model_snapshot)}
                or runtime_device is None
                or runtime_device() not in {"cuda", "cpu", "mps"}
                or (config.device != "auto" and runtime_device() != config.device)
            ):
                results.append(
                    _empty_result(record, key, RecordOutcome.BACKEND_PROVENANCE_MISMATCH)
                )
                continue
            hypothesis = evidence.transcript
        except TimeoutError:
            outcome = RecordOutcome.TIMEOUT
        except (AsrAdapterError, OSError, RuntimeError):
            outcome = RecordOutcome.DECODER_FAILURE
        latency_ms = (monotonic() - started) * 1000
        normalized_hypothesis = normalize_transcript(hypothesis)
        normalized_words = word_error_counts(
            normalized_reference.tokens, normalized_hypothesis.tokens
        )
        surface_words = word_error_counts(reference.split(), hypothesis.split())
        characters = word_error_counts(
            tuple(normalized_reference.normalized), tuple(normalized_hypothesis.normalized)
        )
        results.append(
            RecordResult(
                record_key=key,
                outcome=outcome,
                failure_code=outcome.value if outcome is not RecordOutcome.SUCCESS else None,
                duration_ms=record.duration_ms,
                latency_ms=latency_ms,
                real_time_factor=latency_ms / record.duration_ms,
                normalized_word_edits=PrivateEditSummary.from_counts(normalized_words),
                surface_word_edits=PrivateEditSummary.from_counts(surface_words),
                normalized_character_edits=PrivateEditSummary.from_counts(characters),
                surface_character_edits=PrivateEditSummary.from_counts(
                    word_error_counts(tuple(reference), tuple(hypothesis))
                ),
            )
        )

    issues = ()
    status = RunStatus.SMOKE if config.fixture_smoke_only else RunStatus.COMPLETE
    if status is RunStatus.COMPLETE:
        if not any(row.outcome is RecordOutcome.SUCCESS for row in results):
            issues += (PreflightIssue("no_successful_decodes", "no successful model outputs"),)
        if any(row.outcome is RecordOutcome.BACKEND_PROVENANCE_MISMATCH for row in results):
            issues += (PreflightIssue("backend_provenance_mismatch", "backend provenance differs"),)
        if any(
            row.outcome
            in {
                RecordOutcome.AUDIO_HASH_MISMATCH,
                RecordOutcome.MISSING_AUDIO,
                RecordOutcome.INVALID_REFERENCE,
                RecordOutcome.MISSING_REFERENCE,
            }
            for row in results
        ):
            issues += (
                PreflightIssue("incomplete_scoring_cohort", "some inputs failed integrity checks"),
            )
        if issues:
            status = RunStatus.BLOCKED
    return BenchmarkArtifact(
        schema_version="1.2",
        status=status,
        run_id=config.run_id,
        config_hash=_config_hash(config),
        git_commit=config.git_commit,
        environment_lock_hash=config.environment_lock_hash,
        dataset_manifest_hash=_SHA256_PREFIX + manifest_hash,
        split_hash=_SHA256_PREFIX + manifest.split_hash(config.split),
        split=config.split.value,
        device=runtime_device() if runtime_device else None,
        normalization_version=NORMALIZATION_VERSION,
        backend=config.backend.value,
        backend_version=_backend_version(config.backend),
        model_id=config.model_id,
        model_revision=config.model_revision,
        seed=config.seed,
        hardware=hardware_snapshot(),
        preflight_issues=issues,
        aggregate=(
            None
            if status is RunStatus.BLOCKED
            else _aggregate(selected, results, config, (gpu_peak_mb, gpu_peak_method))
        ),
        records=tuple(results),
    )


def write_artifact(path: Path, artifact: BenchmarkArtifact) -> None:
    """Atomically write a redacted artifact."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(artifact.to_json().encode("utf-8"))
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
