from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from switchsure_eval.boundary_annotation import (
    BoundaryAnnotationSummary,
    boundary_observation_hash,
    validate_boundary_annotation_files,
    validate_boundary_annotations,
)
from switchsure_eval.boundary_annotation_cli import main
from switchsure_eval.research_io import load_boundary_observations
from switchsure_ml.boundary_uncertainty import BoundaryObservation
from switchsure_ml.dataset_manifest import (
    DataRecord,
    DatasetManifest,
    DatasetSource,
    DataSplit,
    EvidenceStatus,
)


def _fixture() -> tuple[DatasetManifest, tuple[BoundaryObservation, ...]]:
    source = DatasetSource(
        "fixture",
        "Annotation fixture",
        "v1",
        "registry://fixture",
        "fixture-evidence",
        EvidenceStatus.VERIFIED,
        EvidenceStatus.VERIFIED,
        "CC0-1.0",
        "consent-v1",
    )
    records: list[DataRecord] = []
    observations: list[BoundaryObservation] = []
    for split in (DataSplit.TRAIN, DataSplit.CALIBRATION, DataSplit.VALIDATION):
        record_id = f"private-{split.value}"
        records.append(
            DataRecord(
                record_id,
                source.dataset_id,
                f"audio/{record_id}.wav",
                "a" * 64,
                split,
                f"speaker-{record_id}",
                f"session-{record_id}",
                1000,
                ("ta", "en"),
            )
        )
        for index, (language, boundary, error) in enumerate(
            (("ta", False, False), ("en", True, True), ("ambiguous/neutral", False, False))
        ):
            observations.append(
                BoundaryObservation(
                    f"{record_id}-{index}",
                    record_id,
                    f"speaker-{record_id}",
                    f"session-{record_id}",
                    split,
                    index,
                    language,
                    "clean",
                    4,
                    False,
                    False,
                    abs(index - 1),
                    0.2,
                    0.3,
                    0.4,
                    20.0,
                    0.1,
                    boundary,
                    error,
                )
            )
    manifest = DatasetManifest(
        "fixture-manifest",
        "1.0",
        "switchsure-normalization-v1",
        (source,),
        tuple(records),
    )
    return manifest, tuple(observations)


def test_schema_check_alone_cannot_certify_human_gold() -> None:
    manifest, observations = _fixture()
    summary = validate_boundary_annotations(manifest, observations)

    assert summary.status == "schema_valid"
    assert summary.review is None
    assert summary.observation_hash and summary.observation_hash.startswith("sha256:")
    assert dict(summary.split_counts) == {"calibration": 3, "train": 3, "validation": 3}
    assert summary.issues == ()


def test_annotation_handoff_rejects_test_rows_and_unresolved_gold() -> None:
    manifest, observations = _fixture()
    test_record = DataRecord(
        "test-0",
        "fixture",
        "audio/test-0.wav",
        "a" * 64,
        DataSplit.TEST,
        "speaker-test-0",
        "session-test-0",
        1000,
        ("ta", "en"),
    )
    test_observation = replace(
        observations[0],
        example_id="example-test-0",
        record_id=test_record.record_id,
        speaker_id=test_record.speaker_id,
        session_id=test_record.session_id,
        split=DataSplit.TEST,
        target_is_boundary=None,
        target_is_error=None,
    )
    manifest = replace(manifest, records=(*manifest.records, test_record))
    summary = validate_boundary_annotations(manifest, (*observations, test_observation))

    assert summary.status == "blocked"
    assert "locked_test_annotation_forbidden" in summary.issues
    assert "missing_gold_label" in summary.issues
    assert summary.observation_hash is None


def test_annotation_handoff_rejects_identity_and_protocol_values() -> None:
    manifest, observations = _fixture()
    bad = replace(
        observations[0],
        speaker_id="wrong-speaker",
        language="unknown",
        acoustic_band="quiet",
    )
    summary = validate_boundary_annotations(
        manifest,
        (bad, *observations[1:]),
    )

    assert summary.status == "blocked"
    assert "observation_identity_mismatch" in summary.issues
    assert "invalid_language_label" in summary.issues
    assert "invalid_acoustic_band" in summary.issues


@dataclass
class _ReviewFiles:
    manifest: Path
    observations: Path
    first: Path
    second: Path
    rows: list[dict[str, Any]]


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def reviewed(tmp_path: Path) -> _ReviewFiles:
    manifest, observations = _fixture()
    manifest_path = tmp_path / "manifest.json"
    manifest_data = asdict(manifest)
    for record in manifest_data["records"]:
        record["metadata"] = dict(record["metadata"])
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    observation_file = tmp_path / "observations.jsonl"
    _jsonl(observation_file, [asdict(row) for row in observations])
    rows = [
        {
            "record_id": row.record_id,
            "token_index": row.token_index,
            "dataset_manifest_hash": "sha256:" + manifest.stable_hash(),
            "reviewer_id": "person-a",
            "language": row.language,
            "acoustic_band": row.acoustic_band,
            "is_entity": row.is_entity,
            "target_is_boundary": row.target_is_boundary,
            "target_is_error": row.target_is_error,
        }
        for row in observations
    ]
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _jsonl(first, rows)
    _jsonl(second, [row | {"reviewer_id": "person-b"} for row in reversed(rows)])
    return _ReviewFiles(manifest_path, observation_file, first, second, rows)


def _score(
    files: _ReviewFiles, *, adjudication: Path | None = None, sample: Path | None = None
) -> BoundaryAnnotationSummary:
    return validate_boundary_annotation_files(
        files.manifest,
        files.observations,
        reviewer_a_path=files.first,
        reviewer_b_path=files.second,
        adjudication_path=adjudication,
        agreement_sample_path=sample,
    )


def test_review_binds_all_labels_and_inputs_without_exposing_private_values(
    reviewed: _ReviewFiles,
) -> None:
    summary = validate_boundary_annotation_files(
        reviewed.manifest,
        reviewed.observations,
        reviewer_a_path=reviewed.first,
        reviewer_b_path=reviewed.second,
    )
    assert summary.status == "ready" and summary.review is not None
    assert summary.review.kappa_language == summary.review.kappa_boundary == 1.0
    assert summary.review.agreement_token_count == summary.review.reviewed_token_count == 9
    assert "person-a" not in summary.to_json() and "private-" not in summary.to_json()
    observations = load_boundary_observations(reviewed.observations)
    assert summary.observation_hash == boundary_observation_hash(tuple(reversed(observations)))
    changed = (replace(observations[0], decoder_error_evidence=0.5), *observations[1:])
    assert summary.observation_hash != boundary_observation_hash(changed)


def test_adjudicated_disagreement_uses_independent_sheets_for_kappa(
    reviewed: _ReviewFiles, tmp_path: Path
) -> None:
    second = _read_rows(reviewed.second)
    second[-1]["acoustic_band"] = "unclear"
    _jsonl(reviewed.second, second)
    missing = _score(reviewed)
    assert missing.issues == ("adjudication_required",)
    third = tmp_path / "third.jsonl"
    _jsonl(third, [reviewed.rows[0]])
    bad = _score(reviewed, adjudication=third)
    assert bad.issues == ("adjudicator_not_independent",)
    _jsonl(third, [reviewed.rows[0] | {"reviewer_id": "person-c"}])
    good = _score(reviewed, adjudication=third)
    assert good.status == "ready" and good.review is not None
    assert good.review.adjudicated_token_count == good.review.disagreement_count == 1
    assert good.review.adjudication_hash

    # Adjudication cannot rescue low agreement on the independent boundary labels.
    second[-1]["target_is_boundary"] = True
    _jsonl(reviewed.second, second)
    below = _score(reviewed, adjudication=third)
    assert below.status == "blocked"
    assert "kappa_boundary_below_0.80" in below.issues


def test_stratified_frozen_subset_must_match_second_reviewer_exactly(
    reviewed: _ReviewFiles, tmp_path: Path
) -> None:
    selected = [row for row in reviewed.rows if row["token_index"] in (0, 1)]
    _jsonl(reviewed.second, [row | {"reviewer_id": "b"} for row in selected])
    sample = tmp_path / "sample.json"
    sample_data = {
        "dataset_manifest_hash": selected[0]["dataset_manifest_hash"],
        "tokens": [
            {"record_id": row["record_id"], "token_index": row["token_index"]} for row in selected
        ],
    }
    sample.write_text(json.dumps(sample_data), encoding="utf-8")
    summary = _score(reviewed, sample=sample)
    assert summary.status == "ready" and summary.review
    assert summary.review.reviewed_token_count == 9 and summary.review.agreement_token_count == 6
    _jsonl(reviewed.second, [])
    assert _score(reviewed, sample=sample).status == "blocked"


def test_undefined_sample_kappa_blocks_public_handoff(
    reviewed: _ReviewFiles, tmp_path: Path
) -> None:
    subset = [row for row in reviewed.rows if row["token_index"] == 0]
    _jsonl(reviewed.second, [row | {"reviewer_id": "b"} for row in subset])
    sample = tmp_path / "sample.json"
    sample.write_text(
        json.dumps(
            {
                "dataset_manifest_hash": subset[0]["dataset_manifest_hash"],
                "tokens": [{k: row[k] for k in ("record_id", "token_index")} for row in subset],
            }
        ),
        encoding="utf-8",
    )
    summary = validate_boundary_annotation_files(
        reviewed.manifest,
        reviewed.observations,
        reviewer_a_path=reviewed.first,
        reviewer_b_path=reviewed.second,
        agreement_sample_path=sample,
    )
    assert summary.status == "blocked" and summary.review
    assert summary.review.kappa_boundary is None and summary.review.kappa_language is None
    assert summary.observation_hash is None


@pytest.mark.parametrize(
    ("field", "value", "issue"),
    [
        ("record_id", "unknown-private", "primary_review_token_coverage_mismatch"),
        ("dataset_manifest_hash", "different-version", "reviewer_a_manifest_mismatch"),
        ("audio_path", "private/path", "reviewer_a_invalid_fields"),
        ("target_is_error", "false", "reviewer_a_invalid_boolean_label"),
    ],
)
def test_mismatched_or_private_review_rejected(
    reviewed: _ReviewFiles, field: str, value: str, issue: str
) -> None:
    reviewed.rows[0][field] = value
    _jsonl(reviewed.first, reviewed.rows)
    summary = validate_boundary_annotation_files(
        reviewed.manifest,
        reviewed.observations,
        reviewer_a_path=reviewed.first,
        reviewer_b_path=reviewed.second,
    )
    assert summary.issues == (issue,)
    assert summary.review is None
    assert "private/path" not in summary.to_json()


def test_cli_blocks_missing_reviews_and_replaces_prior_ready_artifact(
    reviewed: _ReviewFiles, tmp_path: Path
) -> None:
    output = tmp_path / "score.json"
    command = [
        "--manifest",
        str(reviewed.manifest),
        "--observations",
        str(reviewed.observations),
        "--output",
        str(output),
    ]
    assert (
        main([*command, "--reviewer-a", str(reviewed.first), "--reviewer-b", str(reviewed.second)])
        == 0
    )
    assert json.loads(output.read_text())["status"] == "ready"
    assert main(command) == 3
    assert json.loads(output.read_text())["issues"] == ["two_reviewer_sheets_required"]
    assert main([*command, "--schema-only"]) == 0
    assert json.loads(output.read_text())["status"] == "schema_valid"
    reviewed.manifest.unlink()
    assert main(command) == 3
    assert "manifest_missing" in json.loads(output.read_text())["issues"]


@pytest.mark.parametrize(
    ("field", "value"),
    [("audio_path", "extra-private-text"), ("token_index", 0.5), ("token_index", True)],
)
def test_token_index_and_field_schema_are_strict(
    reviewed: _ReviewFiles, field: str, value: object
) -> None:
    rows = _read_rows(reviewed.observations)
    rows[0][field] = value
    _jsonl(reviewed.observations, rows)
    summary = validate_boundary_annotation_files(reviewed.manifest, reviewed.observations)
    assert summary.issues == ("observations_invalid_or_unreadable",)
    assert "extra-private-text" not in summary.to_json()
