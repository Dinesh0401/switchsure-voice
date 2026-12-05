"""Compare independent, categorical human token labels on a frozen annotation handoff."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from switchsure_ml.boundary_uncertainty import BoundaryObservation

from .fidelity_review import cohen_kappa

LANGUAGE_LABELS = frozenset(("ta", "en", "ambiguous/neutral"))
ACOUSTIC_BANDS = frozenset(("clean", "mild_noise", "heavy_noise", "overlap", "unclear"))
type TokenKey = tuple[str, int]


class BoundaryReviewError(ValueError):
    """A content-free reason a review cannot be scored."""


@dataclass(frozen=True, slots=True)
class BoundaryReviewEvidence:
    reviewed_token_count: int
    agreement_token_count: int
    disagreement_count: int
    adjudicated_token_count: int
    kappa_language: float | None
    kappa_boundary: float | None
    reviewer_a_hash: str
    reviewer_b_hash: str
    agreement_sample_hash: str | None
    adjudication_hash: str | None


@dataclass(frozen=True, slots=True)
class _Judgment:
    language: str
    acoustic_band: str
    is_entity: bool
    target_is_boundary: bool
    target_is_error: bool


@dataclass(frozen=True, slots=True)
class _Sheet:
    reviewer: str
    labels: dict[TokenKey, _Judgment]
    digest: str


def _digest(content: bytes) -> str:
    return "sha256:" + hashlib.sha256(content).hexdigest()


def _read(path: Path, role: str) -> bytes:
    try:
        return path.read_bytes()
    except FileNotFoundError as error:
        raise BoundaryReviewError(f"{role}_missing") from error
    except OSError as error:
        raise BoundaryReviewError(f"{role}_unreadable") from error


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate field")
    return obj


def _key(row: Mapping[str, object], role: str) -> TokenKey:
    record_id = row["record_id"]
    index = row["token_index"]
    if not isinstance(record_id, str) or not record_id or record_id.strip() != record_id:
        raise BoundaryReviewError(f"{role}_invalid_record_id")
    if type(index) is not int or index < 0:
        raise BoundaryReviewError(f"{role}_invalid_token_index")
    return record_id, index


def _load_sheet(path: Path, role: str, manifest_hash: str) -> _Sheet:
    content = _read(path, role)
    labels: dict[TokenKey, _Judgment] = {}
    reviewers: set[str] = set()
    fields = {
        "dataset_manifest_hash",
        "reviewer_id",
        "record_id",
        "token_index",
        "language",
        "acoustic_band",
        "is_entity",
        "target_is_boundary",
        "target_is_error",
    }
    try:
        for line in content.decode("utf-8").splitlines():
            row = json.loads(line, object_pairs_hook=_unique_fields)
            if not isinstance(row, dict) or set(row) != fields:
                raise BoundaryReviewError(f"{role}_invalid_fields")
            if row["dataset_manifest_hash"] != manifest_hash:
                raise BoundaryReviewError(f"{role}_manifest_mismatch")
            reviewer = row["reviewer_id"]
            if not isinstance(reviewer, str) or not reviewer.strip():
                raise BoundaryReviewError(f"{role}_invalid_reviewer")
            reviewers.add(reviewer.strip().casefold())
            key = _key(row, role)
            if key in labels:
                raise BoundaryReviewError(f"{role}_duplicate_token")
            language, acoustic_band = row["language"], row["acoustic_band"]
            if not isinstance(language, str) or language not in LANGUAGE_LABELS:
                raise BoundaryReviewError(f"{role}_invalid_language")
            if not isinstance(acoustic_band, str) or acoustic_band not in ACOUSTIC_BANDS:
                raise BoundaryReviewError(f"{role}_invalid_acoustic_band")
            if any(
                type(row[k]) is not bool
                for k in ("is_entity", "target_is_boundary", "target_is_error")
            ):
                raise BoundaryReviewError(f"{role}_invalid_boolean_label")
            labels[key] = _Judgment(
                language,
                acoustic_band,
                row["is_entity"],
                row["target_is_boundary"],
                row["target_is_error"],
            )
    except BoundaryReviewError:
        raise
    except (ValueError, RecursionError) as error:
        raise BoundaryReviewError(f"{role}_invalid_jsonl") from error
    if len(reviewers) != 1:
        raise BoundaryReviewError(f"{role}_requires_one_reviewer")
    return _Sheet(reviewers.pop(), labels, _digest(content))


def _agreement_sample(path: Path, manifest_hash: str) -> tuple[set[TokenKey], str]:
    content = _read(path, "agreement_sample")
    try:
        sample = json.loads(content.decode("utf-8"), object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError) as error:
        raise BoundaryReviewError("agreement_sample_invalid_json") from error
    if not isinstance(sample, dict) or set(sample) != {"dataset_manifest_hash", "tokens"}:
        raise BoundaryReviewError("agreement_sample_invalid_fields")
    if sample["dataset_manifest_hash"] != manifest_hash:
        raise BoundaryReviewError("agreement_sample_manifest_mismatch")
    tokens = sample["tokens"]
    if not isinstance(tokens, list) or not tokens:
        raise BoundaryReviewError("agreement_sample_empty")
    keys: set[TokenKey] = set()
    for item in tokens:
        if not isinstance(item, dict) or set(item) != {"record_id", "token_index"}:
            raise BoundaryReviewError("agreement_sample_invalid_fields")
        key = _key(item, "agreement_sample")
        if key in keys:
            raise BoundaryReviewError("agreement_sample_duplicate_token")
        keys.add(key)
    return keys, _digest(content)


def score_boundary_review(
    observations: Sequence[BoundaryObservation],
    manifest_hash: str,
    reviewer_a_path: Path,
    reviewer_b_path: Path,
    *,
    adjudication_path: Path | None,
    agreement_sample_path: Path | None,
) -> tuple[BoundaryReviewEvidence, tuple[str, ...]]:
    """Compare original sheets, adjudicate exact disagreements and match final labels to gold."""

    by_key = {(item.record_id, item.token_index): item for item in observations}
    first = _load_sheet(reviewer_a_path, "reviewer_a", manifest_hash)
    second = _load_sheet(reviewer_b_path, "reviewer_b", manifest_hash)
    if first.reviewer == second.reviewer:
        raise BoundaryReviewError("reviewers_not_independent")
    if first.labels.keys() != by_key.keys():
        raise BoundaryReviewError("primary_review_token_coverage_mismatch")
    sample = set(by_key)
    sample_hash = None
    if agreement_sample_path is not None:
        sample, sample_hash = _agreement_sample(agreement_sample_path, manifest_hash)
    if not sample <= by_key.keys() or second.labels.keys() != sample:
        raise BoundaryReviewError("agreement_sample_token_coverage_mismatch")
    if {by_key[key].split for key in sample} != {item.split for item in observations}:
        raise BoundaryReviewError("agreement_sample_split_coverage_mismatch")

    # Both kappas use the original independent judgments on exactly the same ordered tokens.
    keys = sorted(sample)
    language = cohen_kappa(
        [first.labels[key].language for key in keys], [second.labels[key].language for key in keys]
    )
    boundary = cohen_kappa(
        [str(first.labels[key].target_is_boundary) for key in keys],
        [str(second.labels[key].target_is_boundary) for key in keys],
    )
    issues: list[str] = []
    for name, value in (("language", language), ("boundary", boundary)):
        if value is None:
            issues.append(f"kappa_{name}_undefined")
        elif value < 0.80:
            issues.append(f"kappa_{name}_below_0.80")

    conflicts = {key for key in keys if first.labels[key] != second.labels[key]}
    decided: dict[TokenKey, _Judgment] = {}
    adjudication_hash = None
    if adjudication_path is not None:
        third = _load_sheet(adjudication_path, "adjudication", manifest_hash)
        if third.reviewer in (first.reviewer, second.reviewer):
            raise BoundaryReviewError("adjudicator_not_independent")
        if third.labels.keys() != conflicts:
            raise BoundaryReviewError("adjudication_disagreement_coverage_mismatch")
        decided = third.labels
        adjudication_hash = third.digest
    elif conflicts:
        issues.append("adjudication_required")

    for key, item in by_key.items():
        if key in conflicts and key not in decided:
            continue
        final = decided.get(key, first.labels[key])
        if (
            item.language != final.language
            or item.acoustic_band != final.acoustic_band
            or item.is_entity != final.is_entity
            or item.target_is_boundary != final.target_is_boundary
            or item.target_is_error != final.target_is_error
        ):
            issues.append("observation_gold_differs_from_review")
            break
    evidence = BoundaryReviewEvidence(
        reviewed_token_count=len(first.labels),
        agreement_token_count=len(keys),
        disagreement_count=len(conflicts),
        adjudicated_token_count=len(decided),
        kappa_language=language,
        kappa_boundary=boundary,
        reviewer_a_hash=first.digest,
        reviewer_b_hash=second.digest,
        agreement_sample_hash=sample_hash,
        adjudication_hash=adjudication_hash,
    )
    return evidence, tuple(issues)
