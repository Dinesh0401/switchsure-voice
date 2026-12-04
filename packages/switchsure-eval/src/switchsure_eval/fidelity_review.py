"""Fail-closed scoring for the human IndicVoices fidelity review."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


class FidelityReviewError(ValueError):
    """Raised when a review sheet is malformed or does not match the pack."""

    def __init__(self, *issues: str) -> None:
        self.issues = issues
        super().__init__(", ".join(issues))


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
_CONFIRMED_TOPOLOGIES = frozenset(("inter_sentential", "intra_sentential", "tag"))


@dataclass(frozen=True, slots=True)
class FidelityReviewScore:
    """Machine-checkable, surface-free outcome of the human review."""

    status: str
    issues: tuple[str, ...]
    schema_version: str = "3.0.0"
    dataset_manifest_hash: str | None = None
    input_hashes: dict[str, str] = field(default_factory=dict)
    sample_size: int | None = None
    confirmed_switch_count: int | None = None
    audio_usable_rate: float | None = None
    transcript_faithful_rate_among_usable: float | None = None
    kappa_audio_usable: float | None = None
    kappa_english_acoustic_realized: float | None = None
    disagreement_count: int | None = None
    privacy_consent_clear: bool | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _parse_review_sheet(content: bytes, role: str) -> tuple[dict[str, Any], ...]:
    try:
        lines = content.decode("utf-8").splitlines()
    except UnicodeDecodeError as error:
        raise FidelityReviewError(f"{role} must be UTF-8") from error
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            raise FidelityReviewError(f"{role} line {line_number} is blank")
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise FidelityReviewError(f"{role} line {line_number} is not JSON") from error
        if not isinstance(value, Mapping):
            raise FidelityReviewError(f"{role} line {line_number} must be an object")
        rows.append(dict(value))
    if not rows:
        raise FidelityReviewError(f"{role} is empty")
    seen: set[str] = set()
    for line_number, row in enumerate(rows, 1):
        if _FORBIDDEN_FIELDS.intersection(row):
            raise FidelityReviewError(f"{role} line {line_number} contains forbidden fields")
        if set(row).difference(_FIELDS):
            raise FidelityReviewError(f"{role} line {line_number} contains undeclared fields")
        record_id = row.get("record_id")
        if not isinstance(record_id, str) or not record_id.strip():
            raise FidelityReviewError(f"{role} line {line_number} has an invalid record_id")
        if record_id in seen:
            raise FidelityReviewError(f"{role} line {line_number} repeats a record_id")
        seen.add(record_id)
        reviewer_id = row.get("reviewer_id")
        if not isinstance(reviewer_id, str) or not reviewer_id.strip():
            raise FidelityReviewError(f"{role} line {line_number} needs reviewer_id")
        for label, allowed in _CATEGORICAL.items():
            value = row.get(label)
            if not isinstance(value, str) or value not in allowed:
                raise FidelityReviewError(f"{role} line {line_number} has invalid {label}")
        if (
            row["switch_topology"] in _CONFIRMED_TOPOLOGIES
            and row["english_acoustic_realized"] != "yes"
        ):
            raise FidelityReviewError(
                f"{role} line {line_number} has a switch without confirmed spoken English"
            )
        if row.get("notes") is not None:
            raise FidelityReviewError(f"{role} line {line_number} must omit notes or use null")
    return tuple(rows)


def load_fidelity_review_sheet(path: Path) -> tuple[dict[str, Any], ...]:
    """Load one reviewer JSONL sheet and reject content-bearing fields."""

    return _parse_review_sheet(path.read_bytes(), "reviewer sheet")


def _load_pack(content: bytes) -> tuple[str, tuple[str, ...]]:
    try:
        root = json.loads(content.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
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
    if not isinstance(manifest_hash, str) or not re.fullmatch(
        r"sha256:[0-9a-f]{64}", manifest_hash
    ):
        raise FidelityReviewError("review pack dataset_manifest_hash must be pinned")
    items = root.get("items")
    sample = root.get("sample")
    if (
        not isinstance(sample, Mapping)
        or sample.get("split") != "validation"
        or sample.get("seed") != 20261203
        or not isinstance(items, list)
        or len(items) != 48
    ):
        raise FidelityReviewError("expected the registered 48-item validation review pack")
    record_ids: list[str] = []
    for item in items:
        if not isinstance(item, Mapping):
            raise FidelityReviewError("review pack item must be an object")
        record_id = item.get("record_id")
        if not isinstance(record_id, str) or not record_id.strip():
            raise FidelityReviewError("review pack item has an invalid record_id")
        if record_id in record_ids:
            raise FidelityReviewError("review pack contains a duplicate record_id")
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


def cohen_kappa(left: Sequence[str], right: Sequence[str]) -> float | None:
    """Return nominal Cohen's kappa for paired labels, or None for zero denominator."""
    if len(left) != len(right) or not left:
        raise FidelityReviewError("Cohen's kappa requires equally sized non-empty sheets")
    n = len(left)
    matches = sum(a == b for a, b in zip(left, right, strict=True))
    left_counts = Counter(left)
    right_counts = Counter(right)
    categories = set(left_counts) | set(right_counts)
    chance_pairs = sum(left_counts[item] * right_counts[item] for item in categories)
    denominator = n * n - chance_pairs
    if denominator == 0:
        return None
    return (n * matches - chance_pairs) / denominator


def _agreement(
    left: Sequence[str], right: Sequence[str], field: str, issues: list[str]
) -> float | None:
    kappa = cohen_kappa(left, right)
    if kappa is None:
        issues.append(f"kappa_{field}_undefined")
    elif kappa < 0.80:
        issues.append(f"kappa_{field}_below_0.80")
    return kappa


def _reviewer_identity(rows: Sequence[Mapping[str, Any]]) -> str:
    reviewer_ids = {str(row["reviewer_id"]).strip().casefold() for row in rows}
    if len(reviewer_ids) != 1:
        raise FidelityReviewError("each review sheet must identify a single reviewer")
    return reviewer_ids.pop()


def _read_inputs(paths: Mapping[str, Path]) -> dict[str, bytes]:
    inputs: dict[str, bytes] = {}
    issues: list[str] = []
    for role, path in paths.items():
        try:
            inputs[role] = path.read_bytes()
        except FileNotFoundError:
            issues.append(f"{role}_missing")
        except OSError:
            issues.append(f"{role}_unreadable")
    if issues:
        raise FidelityReviewError(*issues)
    return inputs


def score_fidelity_review(
    pack_path: Path,
    reviewer_a_path: Path,
    reviewer_b_path: Path,
    *,
    privacy_consent_clear: bool,
) -> FidelityReviewScore:
    """Score two independent sheets and adjudicate only disagreements.

    A disagreement requires a matching ``adjudication`` JSONL row in the pack's parent
    directory named ``<pack-stem>-adjudication.jsonl``. The adjudication file is optional
    when reviewers agree on every categorical field.
    """

    inputs = _read_inputs(
        {"pack": pack_path, "reviewer_a": reviewer_a_path, "reviewer_b": reviewer_b_path}
    )
    manifest_hash, expected_ids = _load_pack(inputs["pack"])
    left = _parse_review_sheet(inputs["reviewer_a"], "reviewer_a")
    right = _parse_review_sheet(inputs["reviewer_b"], "reviewer_b")
    reviewers = {_reviewer_identity(left), _reviewer_identity(right)}
    if len(reviewers) != 2:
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
            left_by_id[record_id][field] != right_by_id[record_id][field] for field in _CATEGORICAL
        )
    }
    adjudication_path = pack_path.with_name(f"{pack_path.stem}-adjudication.jsonl")
    adjudicated: dict[str, dict[str, Any]] = {}
    if mismatches:
        inputs.update(_read_inputs({"adjudication": adjudication_path}))
        adjudication = _parse_review_sheet(inputs["adjudication"], "adjudication")
        if _reviewer_identity(adjudication) in reviewers:
            raise FidelityReviewError("adjudication must identify an independent third reviewer")
        adjudicated = {row["record_id"]: row for row in adjudication}
        if set(adjudicated) != mismatches:
            raise FidelityReviewError(
                "adjudication must contain exactly the disagreement record IDs"
            )
        for record_id, row in adjudicated.items():
            for label in _CATEGORICAL:
                agreed = left_by_id[record_id][label] == right_by_id[record_id][label]
                if agreed and left_by_id[record_id][label] != row[label]:
                    raise FidelityReviewError("adjudication changed an agreed categorical label")

    final_rows: list[Mapping[str, Any]] = []
    for record_id in expected_ids:
        final_rows.append(adjudicated.get(record_id, left_by_id[record_id]))
    usable = [row["audio_usable"] == "yes" for row in final_rows]
    audio_rate = sum(usable) / len(usable)
    usable_rows = [row for row, is_usable in zip(final_rows, usable, strict=True) if is_usable]
    faithful_rate = (
        sum(row["transcript_faithful"] == "yes" for row in usable_rows) / len(usable_rows)
        if usable_rows
        else None
    )
    confirmed_switch_count = sum(
        row["transcript_faithful"] == "yes"
        and row["english_acoustic_realized"] == "yes"
        and row["switch_topology"] in _CONFIRMED_TOPOLOGIES
        for row in usable_rows
    )
    issues: list[str] = []
    kappa_audio = _agreement(
        [left_by_id[item]["audio_usable"] for item in expected_ids],
        [right_by_id[item]["audio_usable"] for item in expected_ids],
        "audio_usable",
        issues,
    )
    kappa_english = _agreement(
        [left_by_id[item]["english_acoustic_realized"] for item in expected_ids],
        [right_by_id[item]["english_acoustic_realized"] for item in expected_ids],
        "english_acoustic_realized",
        issues,
    )
    if audio_rate < 0.95:
        issues.append("audio_usable_rate_below_0.95")
    if faithful_rate is None:
        issues.append("transcript_faithful_rate_undefined")
    elif faithful_rate < 0.90:
        issues.append("transcript_faithful_rate_below_0.90")
    if confirmed_switch_count == 0:
        issues.append("no_confirmed_switch_in_usable_faithful_audio")
    if not privacy_consent_clear:
        issues.append("privacy_or_consent_review_not_cleared")
    return FidelityReviewScore(
        status="pass" if not issues else "blocked",
        dataset_manifest_hash=manifest_hash,
        input_hashes={
            label: "sha256:" + sha256(content).hexdigest() for label, content in inputs.items()
        },
        sample_size=len(final_rows),
        confirmed_switch_count=confirmed_switch_count,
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
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_text(score.to_json(), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
