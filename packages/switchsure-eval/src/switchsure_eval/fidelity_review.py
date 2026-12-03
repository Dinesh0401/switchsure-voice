"""Fail-closed scoring for the human IndicVoices fidelity review."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


class FidelityReviewError(ValueError):
    """Raised when a review sheet is malformed or does not match the pack."""


_FORBIDDEN_FIELDS = {
    "text",
    "transcript",
    "reference",
    "hypothesis",
    "surface",
    "token",
    "audio_path",
    "reference_path",
}
_FIELDS = (
    "record_id",
    "reviewer_id",
    "audio_usable",
    "transcript_faithful",
    "english_acoustic_realized",
    "switch_topology",
    "notes",
)
_CATEGORICAL = {
    "audio_usable": frozenset(("yes", "no", "unclear")),
    "transcript_faithful": frozenset(("yes", "no", "unclear")),
    "english_acoustic_realized": frozenset(("yes", "no", "unclear")),
    "switch_topology": frozenset(
        ("none", "inter_sentential", "intra_sentential", "tag", "ambiguous")
    ),
}


@dataclass(frozen=True, slots=True)
class FidelityReviewScore:
    """Machine-checkable, surface-free outcome of the human review."""

    schema_version: str
    status: str
    dataset_manifest_hash: str
    sample_size: int
    audio_usable_rate: float
    transcript_faithful_rate_among_usable: float
    kappa_audio_usable: float
    kappa_english_acoustic_realized: float
    disagreement_count: int
    privacy_consent_clear: bool
    issues: tuple[str, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _read_jsonl(path: Path) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            raise FidelityReviewError(f"{path.name} line {line_number} is blank")
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise FidelityReviewError(f"{path.name} line {line_number} is not JSON") from error
        if not isinstance(value, Mapping):
            raise FidelityReviewError(f"{path.name} line {line_number} must be an object")
        rows.append(dict(value))
    if not rows:
        raise FidelityReviewError(f"{path.name} is empty")
    return tuple(rows)


def load_fidelity_review_sheet(path: Path) -> tuple[dict[str, Any], ...]:
    """Load one reviewer JSONL sheet and reject content-bearing fields."""

    rows = _read_jsonl(path)
    seen: set[str] = set()
    for line_number, row in enumerate(rows, 1):
        forbidden = sorted(_FORBIDDEN_FIELDS & set(row))
        if forbidden:
            raise FidelityReviewError(
                f"{path.name} line {line_number} contains forbidden fields: {', '.join(forbidden)}"
            )
        unknown = sorted(set(row) - set(_FIELDS))
        if unknown:
            raise FidelityReviewError(
                f"{path.name} line {line_number} contains unknown fields: {', '.join(unknown)}"
            )
        record_id = row.get("record_id")
        if not isinstance(record_id, str) or not record_id.strip():
            raise FidelityReviewError(f"{path.name} line {line_number} has an invalid record_id")
        if record_id in seen:
            raise FidelityReviewError(f"{path.name} contains duplicate record_id {record_id}")
        seen.add(record_id)
        reviewer_id = row.get("reviewer_id")
        if not isinstance(reviewer_id, str) or not reviewer_id.strip():
            raise FidelityReviewError(f"{path.name} line {line_number} needs reviewer_id")
        for field, allowed in _CATEGORICAL.items():
            value = row.get(field)
            if value not in allowed:
                raise FidelityReviewError(
                    f"{path.name} line {line_number} has invalid {field}: {value!r}"
                )
        notes = row.get("notes")
        if notes is not None and not isinstance(notes, str):
            raise FidelityReviewError(
                f"{path.name} line {line_number} notes must be a string or null"
            )
    return rows


def _load_pack(path: Path) -> tuple[str, tuple[str, ...]]:
    try:
        root = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise FidelityReviewError("review pack is not valid JSON") from error
    if not isinstance(root, Mapping):
        raise FidelityReviewError("review pack must be an object")
    if root.get("review_schema_version") != "1.0.0":
        raise FidelityReviewError("unsupported review_schema_version")
    privacy = root.get("privacy")
    if privacy != {
        "contains_audio_bytes": False,
        "contains_transcripts": False,
        "contains_unsanitized_fields": False,
    }:
        raise FidelityReviewError("review pack privacy declaration is not fail-closed")
    manifest_hash = root.get("dataset_manifest_hash")
    if not isinstance(manifest_hash, str) or not manifest_hash.startswith("sha256:"):
        raise FidelityReviewError("review pack dataset_manifest_hash must be pinned")
    items = root.get("items")
    if not isinstance(items, list) or not items:
        raise FidelityReviewError("review pack items must be non-empty")
    record_ids: list[str] = []
    for item in items:
        if not isinstance(item, Mapping):
            raise FidelityReviewError("review pack item must be an object")
        record_id = item.get("record_id")
        if not isinstance(record_id, str) or not record_id.strip():
            raise FidelityReviewError("review pack item has an invalid record_id")
        if record_id in record_ids:
            raise FidelityReviewError(f"review pack contains duplicate record_id {record_id}")
        record_ids.append(record_id)
        if item.get("review") != {
            "audio_usable": None,
            "english_acoustic_realized": None,
            "notes": None,
            "reviewer_id": None,
            "switch_topology": None,
            "transcript_faithful": None,
        }:
            raise FidelityReviewError("review pack must contain blank review fields")
    return manifest_hash, tuple(record_ids)


def _kappa(left: Sequence[str], right: Sequence[str]) -> float:
    if len(left) != len(right) or not left:
        raise FidelityReviewError("Cohen's kappa requires equally sized non-empty sheets")
    n = len(left)
    observed = sum(a == b for a, b in zip(left, right, strict=True)) / n
    left_counts = Counter(left)
    right_counts = Counter(right)
    categories = set(left_counts) | set(right_counts)
    expected = sum(left_counts[item] * right_counts[item] for item in categories) / (n * n)
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def score_fidelity_review(
    pack_path: Path,
    reviewer_a_path: Path,
    reviewer_b_path: Path,
    *,
    privacy_consent_clear: bool,
) -> FidelityReviewScore:
    """Score two independent sheets and adjudicate only disagreements.

    A disagreement requires a matching ``adjudication`` JSONL row in both sheets' parent
    directory named ``<pack-stem>-adjudication.jsonl``. The adjudication file is optional
    when reviewers agree on every categorical field.
    """

    manifest_hash, expected_ids = _load_pack(pack_path)
    left = load_fidelity_review_sheet(reviewer_a_path)
    right = load_fidelity_review_sheet(reviewer_b_path)
    left_reviewers = {str(row["reviewer_id"]) for row in left}
    right_reviewers = {str(row["reviewer_id"]) for row in right}
    if left_reviewers & right_reviewers:
        raise FidelityReviewError("reviewer sheets must identify independent reviewers")
    left_by_id = {row["record_id"]: row for row in left}
    right_by_id = {row["record_id"]: row for row in right}
    expected = set(expected_ids)
    if set(left_by_id) != expected or set(right_by_id) != expected:
        raise FidelityReviewError("reviewer sheets must exactly match review-pack record IDs")

    mismatches = {
        record_id
        for record_id in expected_ids
        if any(
            left_by_id[record_id][field] != right_by_id[record_id][field]
            for field in _CATEGORICAL
        )
    }
    adjudication_path = pack_path.with_name(f"{pack_path.stem}-adjudication.jsonl")
    adjudicated: dict[str, dict[str, Any]] = {}
    if mismatches:
        if not adjudication_path.is_file():
            raise FidelityReviewError(
                f"{len(mismatches)} reviewer disagreements require {adjudication_path.name}"
            )
        for row in load_fidelity_review_sheet(adjudication_path):
            adjudicated[row["record_id"]] = row
        if set(adjudicated) != mismatches:
            raise FidelityReviewError(
                "adjudication must contain exactly the disagreement record IDs"
            )

    final_rows: list[Mapping[str, Any]] = []
    for record_id in expected_ids:
        final_rows.append(adjudicated.get(record_id, left_by_id[record_id]))
    usable = [row["audio_usable"] == "yes" for row in final_rows]
    audio_rate = sum(usable) / len(usable)
    usable_rows = [row for row, is_usable in zip(final_rows, usable, strict=True) if is_usable]
    faithful_rate = (
        sum(row["transcript_faithful"] == "yes" for row in usable_rows) / len(usable_rows)
        if usable_rows
        else 0.0
    )
    issues: list[str] = []
    kappa_audio = _kappa(
        [left_by_id[item]["audio_usable"] for item in expected_ids],
        [right_by_id[item]["audio_usable"] for item in expected_ids],
    )
    kappa_english = _kappa(
        [left_by_id[item]["english_acoustic_realized"] for item in expected_ids],
        [right_by_id[item]["english_acoustic_realized"] for item in expected_ids],
    )
    if audio_rate < 0.95:
        issues.append("audio_usable_rate_below_0.95")
    if faithful_rate < 0.90:
        issues.append("transcript_faithful_rate_below_0.90")
    if kappa_audio < 0.80:
        issues.append("kappa_audio_usable_below_0.80")
    if kappa_english < 0.80:
        issues.append("kappa_english_acoustic_realized_below_0.80")
    if not privacy_consent_clear:
        issues.append("privacy_or_consent_review_not_cleared")
    return FidelityReviewScore(
        schema_version="1.0.0",
        status="pass" if not issues else "blocked",
        dataset_manifest_hash=manifest_hash,
        sample_size=len(final_rows),
        audio_usable_rate=audio_rate,
        transcript_faithful_rate_among_usable=faithful_rate,
        kappa_audio_usable=kappa_audio,
        kappa_english_acoustic_realized=kappa_english,
        disagreement_count=len(mismatches),
        privacy_consent_clear=privacy_consent_clear,
        issues=tuple(issues),
    )


def write_fidelity_review_score(path: Path, score: FidelityReviewScore) -> None:
    """Write a review score atomically."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(score.to_json(), encoding="utf-8")
    temporary.replace(path)
