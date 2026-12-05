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
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from switchsure_ml.boundary_uncertainty import BoundaryObservation
from switchsure_ml.dataset_manifest import DatasetManifest, DataSplit, IssueSeverity

from .boundary_review import (
    ACOUSTIC_BANDS as ACOUSTIC_BANDS,
)
from .boundary_review import (
    LANGUAGE_LABELS as LANGUAGE_LABELS,
)
from .boundary_review import (
    BoundaryReviewError,
    BoundaryReviewEvidence,
    score_boundary_review,
)
from .research_io import load_boundary_observations, load_dataset_manifest

_PRETEST = (DataSplit.TRAIN, DataSplit.CALIBRATION, DataSplit.VALIDATION)


class BoundaryAnnotationError(ValueError):
    """Raised when a gold-label handoff cannot be validated."""


@dataclass(frozen=True, slots=True)
class BoundaryAnnotationSummary:
    """Surface-free, reproducible result of annotation validation."""

    schema_version: str
    status: str
    dataset_manifest_hash: str | None
    observation_hash: str | None
    required_splits: tuple[str, ...]
    split_counts: tuple[tuple[str, int], ...]
    language_counts: tuple[tuple[str, int], ...]
    acoustic_band_counts: tuple[tuple[str, int], ...]
    boundary_label_counts: tuple[tuple[str, int], ...]
    error_label_counts: tuple[tuple[str, int], ...]
    issues: tuple[str, ...]
    review: BoundaryReviewEvidence | None = None

    def to_json(self) -> str:
        """Serialize a public summary without IDs, paths, or transcript content."""

        return json.dumps(asdict(self), ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def boundary_observation_hash(observations: Sequence[BoundaryObservation]) -> str:
    """Bind every label, identity and numeric model input in canonical example order."""

    rows = [asdict(item) for item in sorted(observations, key=lambda row: row.example_id)]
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

    issues = [item.code for item in manifest.issues() if item.severity is IssueSeverity.ERROR]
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
    split_counts = _counts(item.split.value for item in observations)
    language_counts = _counts(
        item.language if item.language in LANGUAGE_LABELS else "invalid" for item in observations
    )
    acoustic_counts = _counts(
        item.acoustic_band if item.acoustic_band in ACOUSTIC_BANDS else "invalid"
        for item in observations
    )
    boundary_counts = _counts(
        "missing" if item.target_is_boundary is None else str(item.target_is_boundary).lower()
        for item in observations
    )
    error_counts = _counts(
        "missing" if item.target_is_error is None else str(item.target_is_error).lower()
        for item in observations
    )
    return BoundaryAnnotationSummary(
        schema_version="2.0.0",
        status="schema_valid" if not unique_issues else "blocked",
        dataset_manifest_hash="sha256:" + manifest.stable_hash(),
        observation_hash=None if unique_issues else boundary_observation_hash(observations),
        required_splits=tuple(split.value for split in requested),
        split_counts=split_counts,
        language_counts=language_counts,
        acoustic_band_counts=acoustic_counts,
        boundary_label_counts=boundary_counts,
        error_label_counts=error_counts,
        issues=unique_issues,
    )


def _review_coverage(
    manifest: DatasetManifest,
    observations: Sequence[BoundaryObservation],
    splits: Sequence[DataSplit],
) -> list[str]:
    groups: dict[str, list[BoundaryObservation]] = {}
    for item in observations:
        groups.setdefault(item.record_id, []).append(item)
    if groups.keys() != {record.record_id for record in manifest.records if record.split in splits}:
        return ["review_record_coverage_mismatch"]
    for tokens in groups.values():
        previous: str | None = None
        for index, token in enumerate(sorted(tokens, key=lambda item: item.token_index)):
            if token.token_index != index:
                return ["review_token_index_gap"]
            adjacent_switch = (
                previous in ("en", "ta")
                and token.language in ("en", "ta")
                and previous != token.language
            )
            if token.target_is_boundary != adjacent_switch:
                return ["boundary_inconsistent_with_adjacent_languages"]
            previous = token.language
    return []


def validate_boundary_annotation_files(
    manifest_path: Path,
    observations_path: Path,
    *,
    allow_locked_test: bool = False,
    reviewer_a_path: Path | None = None,
    reviewer_b_path: Path | None = None,
    adjudication_path: Path | None = None,
    agreement_sample_path: Path | None = None,
    require_review: bool = False,
) -> BoundaryAnnotationSummary:
    """Validate private JSONL inputs and, when supplied, the independent human review."""

    splits = (*_PRETEST, DataSplit.TEST) if allow_locked_test else _PRETEST
    summary = BoundaryAnnotationSummary(
        schema_version="2.0.0",
        status="blocked",
        dataset_manifest_hash=None,
        observation_hash=None,
        required_splits=tuple(split.value for split in splits),
        split_counts=(),
        language_counts=(),
        acoustic_band_counts=(),
        boundary_label_counts=(),
        error_label_counts=(),
        issues=(),
    )
    review_requested = require_review or any(
        path is not None
        for path in (reviewer_a_path, reviewer_b_path, adjudication_path, agreement_sample_path)
    )
    paths = {"manifest": manifest_path, "observations": observations_path}
    if review_requested:
        if reviewer_a_path is not None:
            paths["reviewer_a"] = reviewer_a_path
        if reviewer_b_path is not None:
            paths["reviewer_b"] = reviewer_b_path
    issues = [f"{role}_missing" for role, path in paths.items() if not path.is_file()]
    if review_requested and (reviewer_a_path is None or reviewer_b_path is None):
        issues.append("two_reviewer_sheets_required")
    if issues:
        return replace(summary, issues=tuple(issues))
    try:
        manifest = load_dataset_manifest(manifest_path)
    except (ValueError, OSError, TypeError, OverflowError, RecursionError):
        return replace(summary, issues=("manifest_invalid_or_unreadable",))
    try:
        observations = load_boundary_observations(observations_path)
    except (ValueError, OSError, TypeError, OverflowError, RecursionError):
        return replace(
            summary,
            dataset_manifest_hash="sha256:" + manifest.stable_hash(),
            issues=("observations_invalid_or_unreadable",),
        )
    summary = validate_boundary_annotations(
        manifest, observations, required_splits=splits, allow_locked_test=allow_locked_test
    )
    if summary.issues or reviewer_a_path is None or reviewer_b_path is None:
        return summary
    issues = _review_coverage(manifest, observations, splits)
    if issues:
        return replace(summary, status="blocked", observation_hash=None, issues=tuple(issues))
    try:
        review, review_issues = score_boundary_review(
            observations,
            "sha256:" + manifest.stable_hash(),
            reviewer_a_path,
            reviewer_b_path,
            adjudication_path=adjudication_path,
            agreement_sample_path=agreement_sample_path,
        )
    except BoundaryReviewError as error:
        return replace(summary, status="blocked", observation_hash=None, issues=(str(error),))
    return replace(
        summary,
        status="blocked" if review_issues else "ready",
        issues=review_issues,
        observation_hash=None if review_issues else summary.observation_hash,
        review=review,
    )


def write_boundary_annotation_summary(path: Path, summary: BoundaryAnnotationSummary) -> None:
    """Publish one complete decision, including blocked reruns, through atomic replacement."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(summary.to_json())
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
