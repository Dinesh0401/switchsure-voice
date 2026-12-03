"""Fail-closed validation and handoff summaries for acoustic gold labels.

The annotation worksheet is intentionally separate from model training.  Human
annotators provide the token-level labels; this module only checks that those
labels are tied to the frozen manifest, contain no surface text, and satisfy
the preregistered schema.  It never infers a label or upgrades a governance
decision.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from switchsure_ml.boundary_uncertainty import BoundaryObservation
from switchsure_ml.dataset_manifest import DatasetManifest, DataSplit

from .research_io import load_boundary_observations, load_dataset_manifest

LANGUAGE_LABELS = frozenset(("ta", "en", "ambiguous/neutral"))
ACOUSTIC_BANDS = frozenset(("clean", "mild_noise", "heavy_noise", "overlap", "unclear"))


class BoundaryAnnotationError(ValueError):
    """Raised when a gold-label handoff cannot be validated."""


@dataclass(frozen=True, slots=True)
class BoundaryAnnotationSummary:
    """Surface-free, reproducible result of annotation validation."""

    schema_version: str
    status: str
    dataset_manifest_hash: str
    observation_hash: str | None
    required_splits: tuple[str, ...]
    split_counts: tuple[tuple[str, int], ...]
    language_counts: tuple[tuple[str, int], ...]
    acoustic_band_counts: tuple[tuple[str, int], ...]
    boundary_label_counts: tuple[tuple[str, int], ...]
    error_label_counts: tuple[tuple[str, int], ...]
    issues: tuple[str, ...]

    def to_json(self) -> str:
        """Serialize a public summary without IDs, paths, or transcript content."""

        return json.dumps(asdict(self), ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _observation_hash(observations: Sequence[BoundaryObservation]) -> str:
    rows = [
        {
            "acoustic_band": item.acoustic_band,
            "decoder_error_evidence": item.decoder_error_evidence,
            "example_id": item.example_id,
            "hypothesis_disagreement": item.hypothesis_disagreement,
            "is_entity": item.is_entity,
            "language": item.language,
            "language_transition_evidence": item.language_transition_evidence,
            "lid_entropy": item.lid_entropy,
            "monolingual_control_eligible": item.monolingual_control_eligible,
            "nearest_boundary_distance_tokens": item.nearest_boundary_distance_tokens,
            "record_id": item.record_id,
            "session_id": item.session_id,
            "speaker_id": item.speaker_id,
            "split": item.split.value,
            "target_is_boundary": item.target_is_boundary,
            "target_is_error": item.target_is_error,
            "timestamp_gap_ms": item.timestamp_gap_ms,
            "token_index": item.token_index,
            "token_length": item.token_length,
        }
        for item in sorted(observations, key=lambda row: row.example_id)
    ]
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _counts(values: Iterable[str]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted(Counter(values).items()))


def validate_boundary_annotations(
    manifest: DatasetManifest,
    observations: Sequence[BoundaryObservation],
    *,
    required_splits: Sequence[DataSplit] = (
        DataSplit.TRAIN,
        DataSplit.CALIBRATION,
        DataSplit.VALIDATION,
    ),
    allow_locked_test: bool = False,
    require_gold: bool = True,
) -> BoundaryAnnotationSummary:
    """Validate a human annotation handoff against a frozen manifest.

    The default handoff covers train/calibration/validation only.  Test labels
    are rejected unless ``allow_locked_test`` is explicitly enabled, protecting
    the one-use test ledger from accidental annotation leakage.
    """

    if not observations:
        raise BoundaryAnnotationError("boundary annotation handoff is empty")
    requested = tuple(dict.fromkeys(required_splits))
    if not requested:
        raise BoundaryAnnotationError("required_splits cannot be empty")
    if any(not isinstance(split, DataSplit) for split in requested):
        raise BoundaryAnnotationError("required_splits must contain DataSplit values")

    issues: list[str] = []
    records = {record.record_id: record for record in manifest.records}
    example_ids = [item.example_id for item in observations]
    if len(set(example_ids)) != len(example_ids):
        issues.append("duplicate_example_id")
    token_keys = [(item.record_id, item.token_index) for item in observations]
    if len(set(token_keys)) != len(token_keys):
        issues.append("duplicate_record_token")

    for item in observations:
        record = records.get(item.record_id)
        if record is None:
            issues.append("unknown_record_id")
            continue
        if (
            item.speaker_id != record.speaker_id
            or item.session_id != record.session_id
            or item.split is not record.split
        ):
            issues.append("observation_identity_mismatch")
        if item.split is DataSplit.TEST and not allow_locked_test:
            issues.append("locked_test_annotation_forbidden")
        if item.language not in LANGUAGE_LABELS:
            issues.append("invalid_language_label")
        if item.acoustic_band not in ACOUSTIC_BANDS:
            issues.append("invalid_acoustic_band")
        if require_gold and (item.target_is_boundary is None or item.target_is_error is None):
            issues.append("missing_gold_label")
        if item.language == "ambiguous/neutral" and item.monolingual_control_eligible:
            issues.append("neutral_token_marked_control_eligible")
        if item.target_is_boundary and item.monolingual_control_eligible:
            issues.append("boundary_token_marked_control_eligible")

    observed_splits = {item.split for item in observations}
    for split in requested:
        if split not in observed_splits:
            issues.append(f"missing_{split.value}_split")
    label_languages = {item.language for item in observations}
    if not {"ta", "en"} <= label_languages:
        issues.append("missing_tamil_or_english_label")
    for split in (DataSplit.TRAIN, DataSplit.CALIBRATION):
        split_rows = [item for item in observations if item.split is split]
        if split not in requested or not require_gold:
            continue
        boundaries = {item.target_is_boundary for item in split_rows}
        errors = {item.target_is_error for item in split_rows}
        if boundaries != {False, True}:
            issues.append(f"non_binary_boundary_labels_{split.value}")
        if errors != {False, True}:
            issues.append(f"non_binary_error_labels_{split.value}")

    unique_issues = tuple(dict.fromkeys(issues))
    split_counts = _counts([item.split.value for item in observations])
    language_counts = _counts([item.language for item in observations])
    acoustic_counts = _counts([item.acoustic_band for item in observations])
    boundary_counts = _counts(
        "missing" if item.target_is_boundary is None else str(item.target_is_boundary).lower()
        for item in observations
    )
    error_counts = _counts(
        "missing" if item.target_is_error is None else str(item.target_is_error).lower()
        for item in observations
    )
    return BoundaryAnnotationSummary(
        schema_version="1.0.0",
        status="ready" if not unique_issues else "blocked",
        dataset_manifest_hash="sha256:" + manifest.stable_hash(),
        observation_hash=None if unique_issues else _observation_hash(observations),
        required_splits=tuple(split.value for split in requested),
        split_counts=split_counts,
        language_counts=language_counts,
        acoustic_band_counts=acoustic_counts,
        boundary_label_counts=boundary_counts,
        error_label_counts=error_counts,
        issues=unique_issues,
    )


def validate_boundary_annotation_files(
    manifest_path: Path,
    observations_path: Path,
    *,
    allow_locked_test: bool = False,
) -> BoundaryAnnotationSummary:
    """Load and validate a handoff without starting training or inference."""

    try:
        manifest = load_dataset_manifest(manifest_path)
        observations = load_boundary_observations(observations_path)
    except (OSError, ValueError) as error:
        raise BoundaryAnnotationError(str(error)) from error
    return validate_boundary_annotations(
        manifest,
        observations,
        required_splits=(
            DataSplit.TRAIN,
            DataSplit.CALIBRATION,
            DataSplit.VALIDATION,
            DataSplit.TEST,
        )
        if allow_locked_test
        else (DataSplit.TRAIN, DataSplit.CALIBRATION, DataSplit.VALIDATION),
        allow_locked_test=allow_locked_test,
    )


def write_boundary_annotation_summary(path: Path, summary: BoundaryAnnotationSummary) -> None:
    """Write the public validation summary atomically."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(summary.to_json(), encoding="utf-8")
    temporary.replace(path)
