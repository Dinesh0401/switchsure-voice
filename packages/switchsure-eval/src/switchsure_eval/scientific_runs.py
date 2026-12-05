"""Fail-closed Phase 2 orchestration and Phase 3 entity evaluation.

The public artifacts produced here are content-redacted.  Audio paths,
transcripts, hypothesis surfaces, and canonical entity values never leave the
in-memory evaluation objects.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import Final

from switchsure_ml.boundary_uncertainty import BoundaryObservation
from switchsure_ml.data_governance import (
    DatasetApproval,
    DatasetUse,
    DatasetUseNotApproved,
    require_approved_dataset,
)
from switchsure_ml.dataset_manifest import (
    DatasetManifest,
    DataSplit,
    ManifestValidationError,
)
from switchsure_ml.entity_lattice import (
    EntityHypothesis,
    EntityKind,
    EntityRoute,
    build_entity_lattice,
    recognize_structured_entities,
)

from .boundary_annotation import (
    BoundaryAnnotationSummary,
    boundary_observation_hash,
    validate_boundary_annotation_files,
)
from .experiments import SpeakerMetricPair, paired_speaker_bootstrap
from .normalization import NORMALIZATION_VERSION
from .phase2_metrics import Phase2SeedMetrics, TokenPrediction, paired_seed_metrics
from .research_io import (
    load_boundary_observations,
    load_dataset_approvals,
    load_dataset_manifest,
)

REGISTERED_SEEDS: Final = (20261123, 20261124, 20261125)
_DEVELOPMENT_SPLITS = (DataSplit.TRAIN, DataSplit.CALIBRATION, DataSplit.VALIDATION)
PHASE1_MODEL_REVISION: Final = (
    "sha256:1282821b092f9083adfdb28519965a632b6667a51dc0f1cfbd106cdf90a88ab0"
)

_PINNED_REVISION: Final = re.compile(
    r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64}|sha256:[0-9a-fA-F]{64})$"
)
_SHA256: Final = re.compile(r"^(?:sha256:)?[0-9a-f]{64}$")


class ScientificRunStatus(StrEnum):
    BLOCKED = "blocked"
    READY = "ready"
    COMPLETE = "complete"
    FAILED = "failed"


class AcceleratorBackend(StrEnum):
    """Accelerator runtime actually used by a scientific seed."""

    CUDA = "cuda"
    ROCM = "rocm"


@dataclass(frozen=True, slots=True)
class ScientificIssue:
    code: str
    detail: str


@dataclass(frozen=True, slots=True)
class Phase2RunConfig:
    experiment_id: str
    git_commit: str
    environment_lock_hash: str
    phase1_evidence_hash: str
    model_id: str
    model_revision: str
    reference_accelerator: str
    accelerator_backend: AcceleratorBackend
    seeds: tuple[int, int, int]
    evaluation_split: DataSplit = DataSplit.VALIDATION
    allow_locked_test: bool = False
    locked_test_ledger: Path | None = None
    phase1_evidence_path: Path | None = None

    def __post_init__(self) -> None:
        required = (
            self.experiment_id,
            self.git_commit,
            self.model_id,
            self.reference_accelerator,
        )
        if any(not value.strip() for value in required):
            raise ValueError("Phase 2 provenance fields cannot be blank")
        if self.seeds != REGISTERED_SEEDS:
            raise ValueError("Phase 2 requires the three registered seeds in order")
        if self.evaluation_split not in (DataSplit.VALIDATION, DataSplit.TEST):
            raise ValueError("evaluation split must be validation or separately authorized test")
        if not _SHA256.fullmatch(self.environment_lock_hash):
            raise ValueError("environment_lock_hash must be a SHA-256 digest")
        if not _SHA256.fullmatch(self.phase1_evidence_hash):
            raise ValueError("phase1_evidence_hash must be a SHA-256 digest")
        if not _PINNED_REVISION.fullmatch(self.model_revision):
            raise ValueError("model_revision must be an immutable revision or content hash")
        if not _PINNED_REVISION.fullmatch(self.git_commit):
            raise ValueError("git_commit must be an immutable commit hash")
        if not isinstance(self.accelerator_backend, AcceleratorBackend):
            raise ValueError("accelerator_backend must be cuda or rocm")
        if self.evaluation_split is DataSplit.TEST:
            if not self.allow_locked_test or self.locked_test_ledger is None:
                raise ValueError("locked test requires authorization and a one-use ledger")
            if not self.locked_test_ledger.is_absolute():
                raise ValueError("locked_test_ledger must be an absolute path")


@dataclass(frozen=True, slots=True)
class SeedEvidence:
    seed: int
    status: str
    output_sha256: str | None = None
    failure_code: str | None = None
    accelerator_name: str | None = None
    accelerator_backend: str | None = None
    runtime_version: str | None = None
    device_index: int | None = None
    metrics: Phase2SeedMetrics | None = None


@dataclass(frozen=True, slots=True)
class SeedRunOutput:
    """Private seed output plus an explicit attestation of the device used.

    The evidence bytes are hashed immediately and are never copied into the
    public manifest.  Callers must obtain these fields from the runtime that
    performed inference/training, not from a requested-device configuration.
    """

    evidence_bytes: bytes = field(repr=False)
    accelerator_name: str
    accelerator_backend: AcceleratorBackend
    runtime_version: str
    device_index: int
    predictions: tuple[TokenPrediction, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        if not self.evidence_bytes:
            raise ValueError("seed evidence bytes cannot be empty")
        if not self.accelerator_name.strip() or not self.runtime_version.strip():
            raise ValueError("accelerator name and runtime version are required")
        if not isinstance(self.accelerator_backend, AcceleratorBackend):
            raise ValueError("accelerator_backend must be cuda or rocm")
        if self.device_index < 0:
            raise ValueError("device_index cannot be negative")


@dataclass(frozen=True, slots=True)
class SeedPartitions:
    train: tuple[BoundaryObservation, ...]
    calibration: tuple[BoundaryObservation, ...]
    predict: tuple[BoundaryObservation, ...]


type SeedExecutor = Callable[[int, SeedPartitions], SeedRunOutput]


@dataclass(frozen=True, slots=True)
class Phase2EvidenceManifest:
    schema_version: str
    status: ScientificRunStatus
    experiment_id: str
    config_hash: str
    dataset_manifest_hash: str
    split_hashes: tuple[tuple[str, str], ...]
    observation_hash: str | None
    normalization_version: str
    git_commit: str
    environment_lock_hash: str
    phase1_evidence_hash: str
    model_id: str
    model_revision: str
    evaluation_split: str
    seeds: tuple[SeedEvidence, ...]
    issues: tuple[ScientificIssue, ...]
    boundary_review_hash: str | None = None
    privacy_notice: str = (
        "No audio path, transcript, hypothesis surface, or entity value is stored."
    )

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _sha256_json(payload: object) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _phase2_config_hash(config: Phase2RunConfig) -> str:
    return _sha256_json(
        {
            "evaluation_split": config.evaluation_split.value,
            "experiment_id": config.experiment_id,
            "model_id": config.model_id,
            "model_revision": config.model_revision,
            "reference_accelerator": config.reference_accelerator,
            "accelerator_backend": config.accelerator_backend.value,
            "seeds": list(config.seeds),
            "git_commit": config.git_commit,
            "environment_lock_hash": config.environment_lock_hash,
            "phase1_evidence_hash": config.phase1_evidence_hash,
        }
    )


def _digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _required_use(split: DataSplit) -> DatasetUse:
    if split is DataSplit.TRAIN:
        return DatasetUse.CODE_SWITCH_TRAINING
    if split is DataSplit.TEST:
        return DatasetUse.LOCKED_TEST
    return DatasetUse.CODE_SWITCH_EVALUATION


def _data_issues(
    manifest: DatasetManifest,
    approvals: tuple[DatasetApproval, ...],
    data_root: Path,
    *,
    splits: Sequence[DataSplit] = tuple(DataSplit),
    verify_files: bool = True,
) -> list[ScientificIssue]:
    issues: list[ScientificIssue] = []
    try:
        manifest.validate(require_governance_approval=True)
    except ManifestValidationError as error:
        issues.extend(
            ScientificIssue(item.code, "manifest validation failed") for item in error.issues
        )

    if manifest.normalization_version != NORMALIZATION_VERSION:
        issues.append(
            ScientificIssue(
                "normalization_version_mismatch",
                "dataset and evaluator normalization revisions differ",
            )
        )
    records_by_split = {
        split: tuple(record for record in manifest.records if record.split is split)
        for split in splits
    }
    for split, records in records_by_split.items():
        if not records:
            issues.append(ScientificIssue("empty_required_split", f"{split.value} is empty"))

    sources = {source.dataset_id: source for source in manifest.sources}
    checked: set[tuple[str, str, DatasetUse]] = set()
    records_in_scope = [record for record in manifest.records if record.split in splits]
    for record in records_in_scope:
        source = sources.get(record.dataset_id)
        if source is None:
            continue
        intended_use = _required_use(record.split)
        key = (source.dataset_id, source.version, intended_use)
        if key not in checked:
            try:
                require_approved_dataset(
                    approvals,
                    dataset_id=source.dataset_id,
                    version=source.version,
                    intended_use=intended_use,
                )
            except DatasetUseNotApproved:
                issues.append(
                    ScientificIssue(
                        "dataset_use_not_approved",
                        f"exact source version is not approved for {intended_use.value}",
                    )
                )
            checked.add(key)

    if issues or not verify_files:
        return _deduplicate_issues(issues)
    for record in records_in_scope:
        audio = data_root / record.audio_path
        if not audio.is_file():
            issues.append(ScientificIssue("missing_audio", "one or more audio files are absent"))
        elif _digest_file(audio) != record.audio_sha256:
            issues.append(
                ScientificIssue("audio_hash_mismatch", "one or more audio hashes do not match")
            )
        if record.transcript_path is None:
            issues.append(
                ScientificIssue("missing_reference", "one or more references are undeclared")
            )
        elif not (data_root / record.transcript_path).is_file():
            issues.append(
                ScientificIssue("missing_reference", "one or more reference files are absent")
            )
        elif (data_root / record.transcript_path).stat().st_size == 0:
            issues.append(
                ScientificIssue("empty_reference", "one or more reference files are empty")
            )
    return _deduplicate_issues(issues)


def _deduplicate_issues(issues: Sequence[ScientificIssue]) -> list[ScientificIssue]:
    unique: dict[tuple[str, str], ScientificIssue] = {}
    for issue in issues:
        unique[(issue.code, issue.detail)] = issue
    return [unique[key] for key in sorted(unique)]


def _phase1_issue(manifest: DatasetManifest, config: Phase2RunConfig) -> ScientificIssue | None:
    if config.phase1_evidence_path is None:
        return ScientificIssue(
            "missing_phase1_artifact", "registered validation evidence is required"
        )
    try:
        content = config.phase1_evidence_path.read_bytes()
    except OSError:
        return ScientificIssue(
            "missing_phase1_artifact", "registered validation evidence is unavailable"
        )
    if hashlib.sha256(content).hexdigest() != config.phase1_evidence_hash.removeprefix("sha256:"):
        return ScientificIssue(
            "phase1_hash_mismatch", "validation artifact bytes differ from the pin"
        )
    try:
        artifact = json.loads(content)
    except (UnicodeError, ValueError):
        artifact = None
    manifest_hash = manifest.stable_hash()
    expected_keys = {
        hashlib.sha256(f"{manifest_hash}:{row.record_id}".encode()).hexdigest()
        for row in manifest.records
        if row.split is DataSplit.VALIDATION
    }
    required = {
        "status": "complete",
        "backend": "faster-whisper",
        "device": "cuda",
        "split": "validation",
        "run_id": "phase1-tamil-english-zero-shot",
        "seed": REGISTERED_SEEDS[0],
        "dataset_manifest_hash": "sha256:" + manifest_hash,
        "split_hash": "sha256:" + manifest.split_hash(DataSplit.VALIDATION),
        "normalization_version": NORMALIZATION_VERSION,
        "model_id": "large-v3-turbo",
        "model_revision": PHASE1_MODEL_REVISION,
        "preflight_issues": [],
    }
    if (
        not isinstance(artifact, dict)
        or any(artifact.get(key) != value for key, value in required.items())
        or config.model_revision != PHASE1_MODEL_REVISION
        or config.model_id != "large-v3-turbo"
    ):
        return ScientificIssue(
            "invalid_phase1_artifact", "registered GPU validation provenance mismatched"
        )
    aggregate, hardware, records = (
        artifact.get("aggregate"),
        artifact.get("hardware"),
        artifact.get("records"),
    )
    if (
        not isinstance(aggregate, dict)
        or not isinstance(hardware, dict)
        or not hardware.get("accelerator")
        or not artifact.get("backend_version")
        or not isinstance(records, list)
        or not all(isinstance(row, dict) for row in records)
        or len(records) != len(expected_keys)
        or aggregate.get("record_count") != len(records)
        or {row.get("record_key") for row in records if isinstance(row.get("record_key"), str)}
        != expected_keys
        or not any(row.get("outcome") == "success" for row in records)
        or not all(
            type(aggregate.get(key)) in (float, int)
            and math.isfinite(aggregate[key])
            and aggregate[key] >= 0
            for key in ("normalized_wer", "normalized_cer")
        )
    ):
        return ScientificIssue(
            "invalid_phase1_results", "complete measured validation evidence is required"
        )
    return None


def phase2_preflight(
    manifest: DatasetManifest,
    approvals: tuple[DatasetApproval, ...],
    data_root: Path,
    config: Phase2RunConfig,
    observations: Sequence[BoundaryObservation],
    *,
    boundary_review: BoundaryAnnotationSummary | None = None,
) -> tuple[ScientificIssue, ...]:
    splits = tuple(DataSplit) if config.evaluation_split is DataSplit.TEST else _DEVELOPMENT_SPLITS
    issues = _data_issues(manifest, approvals, data_root, splits=splits, verify_files=False)
    phase1_issue = _phase1_issue(manifest, config)
    if phase1_issue is not None:
        issues.append(phase1_issue)
    if any(item.split not in splits for item in observations):
        issues.append(
            ScientificIssue(
                "locked_test_observations_forbidden", "supply development observations only"
            )
        )
        return tuple(_deduplicate_issues(issues))
    if (
        boundary_review is None
        or boundary_review.status != "ready"
        or boundary_review.review is None
        or boundary_review.issues
        or boundary_review.dataset_manifest_hash != "sha256:" + manifest.stable_hash()
        or set(boundary_review.required_splits) != {split.value for split in splits}
        or boundary_review.observation_hash != boundary_observation_hash(observations)
    ):
        issues.append(
            ScientificIssue(
                "unverified_boundary_review", "exact adjudicated review evidence is required"
            )
        )
    if {item.record_id for item in observations} != {
        item.record_id for item in manifest.records if item.split in splits
    }:
        issues.append(
            ScientificIssue(
                "incomplete_record_coverage", "each in-scope record needs gold evidence"
            )
        )
    if len({item.speaker_id for item in observations if item.split is config.evaluation_split}) < 2:
        issues.append(
            ScientificIssue(
                "insufficient_evaluation_speakers", "paired bootstrap requires two speakers"
            )
        )
    if len({item.speaker_id for item in observations if item.split is DataSplit.TRAIN}) < 5:
        issues.append(
            ScientificIssue(
                "insufficient_training_speakers", "registered OOF training requires five speakers"
            )
        )
    records = {record.record_id: record for record in manifest.records}
    if not observations:
        issues.append(ScientificIssue("missing_observations", "token evidence is unavailable"))
    elif len({item.example_id for item in observations}) != len(observations):
        issues.append(ScientificIssue("duplicate_example_id", "token example IDs are not unique"))
    for item in observations:
        record = records.get(item.record_id)
        if record is None:
            issues.append(
                ScientificIssue("unknown_record_id", "token evidence references an unknown record")
            )
        elif (
            item.speaker_id != record.speaker_id
            or item.session_id != record.session_id
            or item.split is not record.split
        ):
            issues.append(
                ScientificIssue(
                    "observation_identity_mismatch",
                    "token evidence identity or split differs from the dataset manifest",
                )
            )
        if item.target_is_boundary is None or item.target_is_error is None:
            issues.append(
                ScientificIssue("missing_gold_label", "boundary and word-error labels are required")
            )
    observed_splits = {item.split for item in observations}
    missing = [split.value for split in splits if split not in observed_splits]
    if missing:
        issues.append(
            ScientificIssue(
                "missing_observation_split", "missing token evidence for " + ", ".join(missing)
            )
        )
    if (
        config.evaluation_split is DataSplit.TEST
        and config.locked_test_ledger is not None
        and config.locked_test_ledger.exists()
    ):
        issues.append(
            ScientificIssue(
                "locked_test_budget_consumed",
                "the one-use locked-test ledger already exists",
            )
        )
    if not issues:
        issues.extend(_data_issues(manifest, approvals, data_root, splits=splits))
    return tuple(_deduplicate_issues(issues))


def orchestrate_phase2(
    manifest: DatasetManifest,
    approvals: tuple[DatasetApproval, ...],
    data_root: Path,
    config: Phase2RunConfig,
    observations: Sequence[BoundaryObservation],
    *,
    executor: SeedExecutor | None = None,
    boundary_review: BoundaryAnnotationSummary | None = None,
) -> Phase2EvidenceManifest:
    """Preflight, then optionally run exactly three seeds and hash their outputs."""

    issues = phase2_preflight(
        manifest, approvals, data_root, config, observations, boundary_review=boundary_review
    )
    config_hash = _phase2_config_hash(config)
    seed_evidence: list[SeedEvidence] = []
    if issues:
        status = ScientificRunStatus.BLOCKED
        seed_evidence = [SeedEvidence(seed, "blocked") for seed in config.seeds]
    elif executor is None:
        status = ScientificRunStatus.READY
        seed_evidence = [SeedEvidence(seed, "not_started") for seed in config.seeds]
    else:
        if config.evaluation_split is DataSplit.TEST:
            assert config.locked_test_ledger is not None
            config.locked_test_ledger.parent.mkdir(parents=True, exist_ok=True)
            try:
                with config.locked_test_ledger.open("x", encoding="utf-8") as handle:
                    json.dump(
                        {"config_hash": config_hash, "experiment_id": config.experiment_id},
                        handle,
                        sort_keys=True,
                    )
            except FileExistsError:
                issues = (
                    ScientificIssue(
                        "locked_test_budget_consumed",
                        "the one-use locked-test ledger already exists",
                    ),
                )
                status = ScientificRunStatus.BLOCKED
                seed_evidence = [SeedEvidence(seed, "blocked") for seed in config.seeds]
        if not seed_evidence:
            gold = tuple(item for item in observations if item.split is config.evaluation_split)
            partitions = SeedPartitions(
                tuple(item for item in observations if item.split is DataSplit.TRAIN),
                tuple(item for item in observations if item.split is DataSplit.CALIBRATION),
                tuple(
                    replace(
                        item,
                        target_is_boundary=None,
                        target_is_error=None,
                        nearest_boundary_distance_tokens=0,
                        monolingual_control_eligible=False,
                    )
                    for item in gold
                ),
            )
            for seed in config.seeds:
                try:
                    output = executor(seed, partitions)
                    if not isinstance(output, SeedRunOutput):
                        raise TypeError("executor must return SeedRunOutput")
                    if output.accelerator_backend is not config.accelerator_backend:
                        raise ValueError("seed used a different accelerator backend")
                    if output.accelerator_name != config.reference_accelerator:
                        raise ValueError("seed used a different reference accelerator")
                    seed_evidence.append(
                        SeedEvidence(
                            seed,
                            "complete",
                            "sha256:" + hashlib.sha256(output.evidence_bytes).hexdigest(),
                            accelerator_name=output.accelerator_name,
                            accelerator_backend=output.accelerator_backend.value,
                            runtime_version=output.runtime_version,
                            device_index=output.device_index,
                            metrics=paired_seed_metrics(gold, output.predictions, seed=seed),
                        )
                    )
                except Exception as error:  # outcome must remain visible in evidence
                    seed_evidence.append(
                        SeedEvidence(seed, "failed", failure_code=type(error).__name__)
                    )
            status = (
                ScientificRunStatus.COMPLETE
                if all(item.status == "complete" for item in seed_evidence)
                else ScientificRunStatus.FAILED
            )

    return Phase2EvidenceManifest(
        schema_version="2.0",
        status=status,
        experiment_id=config.experiment_id,
        config_hash=config_hash,
        dataset_manifest_hash="sha256:" + manifest.stable_hash(),
        split_hashes=tuple(
            (split.value, "sha256:" + manifest.split_hash(split)) for split in DataSplit
        ),
        observation_hash=boundary_observation_hash(observations)
        if observations and not issues
        else None,
        boundary_review_hash=_sha256_json(asdict(boundary_review))
        if boundary_review is not None
        else None,
        normalization_version=NORMALIZATION_VERSION,
        git_commit=config.git_commit,
        environment_lock_hash=config.environment_lock_hash,
        phase1_evidence_hash=config.phase1_evidence_hash,
        model_id=config.model_id,
        model_revision=config.model_revision,
        evaluation_split=config.evaluation_split.value,
        seeds=tuple(seed_evidence),
        issues=tuple(issues),
    )


def orchestrate_phase2_files(
    manifest_path: Path,
    approvals_path: Path,
    observations_path: Path,
    data_root: Path,
    config: Phase2RunConfig,
    *,
    executor: SeedExecutor | None = None,
    reviewer_a_path: Path | None = None,
    reviewer_b_path: Path | None = None,
    adjudication_path: Path | None = None,
    agreement_sample_path: Path | None = None,
) -> Phase2EvidenceManifest:
    """Load prepared real-data inputs, then apply the unchanged Phase 2 contract.

    This adapter deliberately does not infer approvals, synthesize observations,
    select a GPU, or weaken locked-test controls. With no executor it performs a
    complete preflight and returns ``ready`` or ``blocked`` without training.
    """

    review = validate_boundary_annotation_files(
        manifest_path,
        observations_path,
        reviewer_a_path=reviewer_a_path,
        reviewer_b_path=reviewer_b_path,
        adjudication_path=adjudication_path,
        agreement_sample_path=agreement_sample_path,
        allow_locked_test=config.evaluation_split is DataSplit.TEST,
    )
    return orchestrate_phase2(
        load_dataset_manifest(manifest_path),
        load_dataset_approvals(approvals_path),
        data_root,
        config,
        load_boundary_observations(observations_path),
        executor=executor,
        boundary_review=review,
    )


@dataclass(frozen=True, slots=True)
class GoldEntity:
    entity_kind: EntityKind
    canonical_value: str = field(repr=False)

    def __post_init__(self) -> None:
        if not self.canonical_value:
            raise ValueError("gold canonical value cannot be blank")


@dataclass(frozen=True, slots=True)
class EntityEvaluationCase:
    case_id: str
    record_id: str
    speaker_id: str
    session_id: str
    split: DataSplit
    hypotheses: tuple[EntityHypothesis, ...] = field(repr=False)
    gold_entities: tuple[GoldEntity, ...] = field(repr=False)
    reference_complete: bool = True
    distractor_case: bool = False

    def __post_init__(self) -> None:
        if not all(
            value.strip()
            for value in (self.case_id, self.record_id, self.speaker_id, self.session_id)
        ):
            raise ValueError("entity case identity fields cannot be blank")
        if not self.hypotheses:
            raise ValueError("entity cases require at least one aligned hypothesis")
        if self.distractor_case and self.gold_entities:
            raise ValueError("distractor cases cannot declare gold entities")


@dataclass(frozen=True, slots=True)
class EntitySystemMetrics:
    gold_count: int
    detected_kind_count: int
    exact_value_count: int
    entity_error_count: int
    detected_kind_recall: float | None
    normalized_value_accuracy: float | None


@dataclass(frozen=True, slots=True)
class EntityTypeMetrics:
    entity_kind: str
    gold_count: int
    baseline_exact_count: int
    lattice_exact_count: int


@dataclass(frozen=True, slots=True)
class EntityCaseResult:
    record_key: str
    speaker_key: str
    gold_count: int
    baseline_exact_count: int
    lattice_exact_count: int
    lattice_review_count: int
    lattice_preserve_count: int
    high_severity_accepted_error_count: int
    distractor_false_positive: bool | None


@dataclass(frozen=True, slots=True)
class EntityEvaluationArtifact:
    schema_version: str
    status: ScientificRunStatus
    run_id: str
    dataset_manifest_hash: str
    split_hash: str
    split: str
    git_commit: str
    environment_lock_hash: str
    model_revision: str
    normalization_version: str
    issues: tuple[ScientificIssue, ...]
    baseline: EntitySystemMetrics | None
    lattice: EntitySystemMetrics | None
    by_type: tuple[EntityTypeMetrics, ...]
    distractor_case_count: int
    distractor_false_positive_count: int
    distractor_false_positive_rate: float | None
    review_decision_count: int
    total_decision_count: int
    review_burden: float | None
    paired_error_difference_ci: Mapping[str, float | int] | None
    cases: tuple[EntityCaseResult, ...]
    privacy_notice: str = (
        "Per-case output uses salted keys and counts; entity values and surfaces are omitted."
    )

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _redacted_key(manifest_hash: str, namespace: str, value: str) -> str:
    return hashlib.sha256(f"{manifest_hash}:{namespace}:{value}".encode()).hexdigest()


def _entity_preflight(
    manifest: DatasetManifest,
    approvals: tuple[DatasetApproval, ...],
    data_root: Path,
    split: DataSplit,
    git_commit: str,
    environment_lock_hash: str,
    model_revision: str,
    cases: Sequence[EntityEvaluationCase],
) -> tuple[ScientificIssue, ...]:
    issues = _data_issues(manifest, approvals, data_root)
    if not _PINNED_REVISION.fullmatch(git_commit):
        issues.append(ScientificIssue("git_commit_unpinned", "git commit is mutable"))
    if not _SHA256.fullmatch(environment_lock_hash):
        issues.append(
            ScientificIssue(
                "environment_lock_hash_invalid",
                "environment lock hash must be a SHA-256 digest",
            )
        )
    if not _PINNED_REVISION.fullmatch(model_revision):
        issues.append(ScientificIssue("model_revision_unpinned", "model revision is mutable"))
    selected = {record.record_id: record for record in manifest.records if record.split is split}
    supplied = {case.record_id: case for case in cases if case.split is split}
    if set(selected) != set(supplied):
        issues.append(
            ScientificIssue(
                "incomplete_case_coverage",
                "evaluation cases must cover the selected split exactly once",
            )
        )
    if len({case.case_id for case in cases}) != len(cases):
        issues.append(ScientificIssue("duplicate_case_id", "entity case IDs are not unique"))
    selected_record_ids = [case.record_id for case in cases if case.split is split]
    if len(set(selected_record_ids)) != len(selected_record_ids):
        issues.append(
            ScientificIssue(
                "duplicate_case_record",
                "each selected record must have exactly one entity evaluation case",
            )
        )
    gold_cases = tuple(case for case in cases if case.split is split and case.gold_entities)
    if not gold_cases:
        issues.append(ScientificIssue("missing_gold_entities", "no gold entities are available"))
    if len({case.speaker_id for case in gold_cases}) < 2:
        issues.append(
            ScientificIssue(
                "insufficient_gold_speakers",
                "at least two gold-entity speakers are required for paired inference",
            )
        )
    if not any(case.split is split and case.distractor_case for case in cases):
        issues.append(
            ScientificIssue(
                "missing_distractor_cases",
                "at least one declared distractor case is required",
            )
        )
    for case in cases:
        record = selected.get(case.record_id)
        if case.split is not split or record is None:
            issues.append(ScientificIssue("case_split_mismatch", "case is outside selected split"))
            continue
        if case.speaker_id != record.speaker_id or case.session_id != record.session_id:
            issues.append(
                ScientificIssue(
                    "case_identity_mismatch", "case speaker/session differs from manifest"
                )
            )
        if not case.reference_complete:
            issues.append(ScientificIssue("missing_entity_reference", "entity gold is incomplete"))
        if any(not hypothesis.provenance.is_pinned for hypothesis in case.hypotheses):
            issues.append(
                ScientificIssue(
                    "hypothesis_revision_unpinned", "all hypotheses require pinned provenance"
                )
            )
    return tuple(_deduplicate_issues(issues))


def evaluate_phase3_entities(
    manifest: DatasetManifest,
    approvals: tuple[DatasetApproval, ...],
    data_root: Path,
    *,
    run_id: str,
    git_commit: str,
    environment_lock_hash: str,
    model_revision: str,
    split: DataSplit,
    cases: Sequence[EntityEvaluationCase],
    bootstrap_resamples: int = 10_000,
    bootstrap_seed: int = 17,
) -> EntityEvaluationArtifact:
    """Evaluate top-1 recognition versus candidate exposure without leaking values."""

    if not run_id.strip() or not git_commit.strip():
        raise ValueError("run_id and git_commit cannot be blank")
    if bootstrap_resamples < 100:
        raise ValueError("at least 100 bootstrap resamples are required")
    issues = _entity_preflight(
        manifest,
        approvals,
        data_root,
        split,
        git_commit,
        environment_lock_hash,
        model_revision,
        cases,
    )
    manifest_hash = manifest.stable_hash()
    if issues:
        return EntityEvaluationArtifact(
            "1.0",
            ScientificRunStatus.BLOCKED,
            run_id,
            "sha256:" + manifest_hash,
            "sha256:" + manifest.split_hash(split),
            split.value,
            git_commit,
            environment_lock_hash,
            model_revision,
            NORMALIZATION_VERSION,
            issues,
            None,
            None,
            (),
            0,
            0,
            None,
            0,
            0,
            None,
            None,
            (),
        )

    gold_total = baseline_kind = baseline_exact = lattice_kind = lattice_exact = 0
    review_total = decision_total = distractor_total = distractor_fp = 0
    by_kind: dict[EntityKind, list[int]] = defaultdict(lambda: [0, 0, 0])
    case_results: list[EntityCaseResult] = []
    speaker_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for case in cases:
        top_mentions = recognize_structured_entities(case.hypotheses[0])
        lattice = build_entity_lattice(case.hypotheses)
        baseline_values = [
            (mention.entity_kind, mention.canonical.canonical_value)
            for mention in top_mentions
            if mention.canonical.canonical_value is not None
        ]
        lattice_values = [
            (candidate.entity_kind, candidate.canonical_value)
            for candidate in lattice.candidates
            if candidate.canonical_value is not None
        ]
        gold_values = [(gold.entity_kind, gold.canonical_value) for gold in case.gold_entities]
        baseline_value_counts = Counter(baseline_values)
        lattice_value_counts = Counter(lattice_values)
        gold_value_counts = Counter(gold_values)
        baseline_kind_counts = Counter(mention.entity_kind for mention in top_mentions)
        lattice_kind_counts = Counter(candidate.entity_kind for candidate in lattice.candidates)
        gold_kind_counts = Counter(gold.entity_kind for gold in case.gold_entities)
        case_baseline_exact = sum((gold_value_counts & baseline_value_counts).values())
        case_lattice_exact = sum((gold_value_counts & lattice_value_counts).values())
        baseline_exact += case_baseline_exact
        lattice_exact += case_lattice_exact
        baseline_kind += sum((gold_kind_counts & baseline_kind_counts).values())
        lattice_kind += sum((gold_kind_counts & lattice_kind_counts).values())
        gold_total += len(case.gold_entities)
        for gold in case.gold_entities:
            counts = by_kind[gold.entity_kind]
            counts[0] += 1
            key = (gold.entity_kind, gold.canonical_value)
            counts[1] += int(baseline_value_counts[key] > 0)
            counts[2] += int(lattice_value_counts[key] > 0)
            baseline_value_counts[key] -= int(baseline_value_counts[key] > 0)
            lattice_value_counts[key] -= int(lattice_value_counts[key] > 0)

        review_count = sum(decision.route is EntityRoute.REVIEW for decision in lattice.decisions)
        preserve_count = len(lattice.decisions) - review_count
        review_total += review_count
        decision_total += len(lattice.decisions)
        candidates = {candidate.candidate_id: candidate for candidate in lattice.candidates}
        accepted_errors = 0
        for decision in lattice.decisions:
            if decision.route is not EntityRoute.PRESERVE_SURFACE:
                continue
            assert decision.selected_candidate_id is not None
            selected_candidate = candidates[decision.selected_candidate_id]
            if (
                selected_candidate.entity_kind,
                selected_candidate.canonical_value,
            ) not in gold_values:
                accepted_errors += 1

        distractor_result: bool | None = None
        if case.distractor_case:
            distractor_total += 1
            distractor_result = bool(lattice.candidates)
            distractor_fp += int(distractor_result)
        speaker = speaker_counts[case.speaker_id]
        speaker[0] += len(case.gold_entities)
        speaker[1] += len(case.gold_entities) - case_baseline_exact
        speaker[2] += len(case.gold_entities) - case_lattice_exact
        case_results.append(
            EntityCaseResult(
                _redacted_key(manifest_hash, "record", case.record_id),
                _redacted_key(manifest_hash, "speaker", case.speaker_id),
                len(case.gold_entities),
                case_baseline_exact,
                case_lattice_exact,
                review_count,
                preserve_count,
                accepted_errors,
                distractor_result,
            )
        )

    def metrics(kind_count: int, exact_count: int) -> EntitySystemMetrics:
        return EntitySystemMetrics(
            gold_total,
            kind_count,
            exact_count,
            gold_total - exact_count,
            kind_count / gold_total if gold_total else None,
            exact_count / gold_total if gold_total else None,
        )

    pairs = tuple(
        SpeakerMetricPair(speaker, values[1], values[0], values[2], values[0])
        for speaker, values in sorted(speaker_counts.items())
        if values[0] > 0
    )
    interval_payload: Mapping[str, float | int] | None = None
    if len(pairs) >= 2:
        interval = paired_speaker_bootstrap(
            pairs, resamples=bootstrap_resamples, seed=bootstrap_seed
        )
        interval_payload = asdict(interval)

    return EntityEvaluationArtifact(
        "1.0",
        ScientificRunStatus.COMPLETE,
        run_id,
        "sha256:" + manifest_hash,
        "sha256:" + manifest.split_hash(split),
        split.value,
        git_commit,
        environment_lock_hash,
        model_revision,
        NORMALIZATION_VERSION,
        (),
        metrics(baseline_kind, baseline_exact),
        metrics(lattice_kind, lattice_exact),
        tuple(
            EntityTypeMetrics(kind.value, *counts)
            for kind, counts in sorted(by_kind.items(), key=lambda item: item[0].value)
        ),
        distractor_total,
        distractor_fp,
        distractor_fp / distractor_total if distractor_total else None,
        review_total,
        decision_total,
        review_total / decision_total if decision_total else None,
        interval_payload,
        tuple(case_results),
    )
