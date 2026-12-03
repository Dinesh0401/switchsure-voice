from __future__ import annotations

import json
from pathlib import Path

import pytest
from switchsure_eval.research_io import (
    load_boundary_observations,
    load_dataset_approvals,
    load_dataset_manifest,
)
from switchsure_ml.dataset_manifest import DataSplit


def test_shared_loaders_accept_strict_manifest_approvals_and_numeric_observations(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "manifest_id": "real-data-v1",
                "schema_version": "1.0",
                "normalization_version": "switchsure-normalization-v1",
                "sources": [
                    {
                        "dataset_id": "source",
                        "title": "Approved source",
                        "version": "immutable-revision",
                        "source_uri": "registry://source",
                        "provenance": "sha256:source-artifact",
                        "license_status": "verified",
                        "consent_status": "verified",
                        "license_expression": "research-license",
                        "consent_statement": "consent-v1",
                    }
                ],
                "records": [
                    {
                        "record_id": "record-1",
                        "dataset_id": "source",
                        "audio_path": "audio/record-1.wav",
                        "audio_sha256": "a" * 64,
                        "split": "train",
                        "speaker_id": "speaker-1",
                        "session_id": "session-1",
                        "duration_ms": 1000,
                        "languages": ["ta", "en"],
                        "transcript_path": "references/record-1.json",
                        "metadata": {"scenario": "conversation"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    approvals_path = tmp_path / "approvals.toml"
    approvals_path.write_text(
        """
reviewed_on = "2026-12-02"

[[dataset]]
id = "source"
version = "immutable-revision"
decision = "approved"
evidence = ["registry://review"]
permitted_uses = ["code_switch_training"]
conditions = []
rationale = "License, consent, and use scope verified."
""".strip(),
        encoding="utf-8",
    )
    observations_path = tmp_path / "observations.jsonl"
    observations_path.write_text(
        json.dumps(
            {
                "example_id": "record-1:0",
                "record_id": "record-1",
                "speaker_id": "speaker-1",
                "session_id": "session-1",
                "split": "train",
                "token_index": 0,
                "language": "ta",
                "acoustic_band": "quiet",
                "token_length": 4,
                "is_entity": False,
                "monolingual_control_eligible": True,
                "nearest_boundary_distance_tokens": 4,
                "decoder_error_evidence": 0.2,
                "lid_entropy": 0.3,
                "language_transition_evidence": 0.4,
                "timestamp_gap_ms": 20.0,
                "hypothesis_disagreement": 0.1,
                "target_is_boundary": False,
                "target_is_error": False,
            }
        ),
        encoding="utf-8",
    )

    manifest = load_dataset_manifest(manifest_path)
    approvals = load_dataset_approvals(approvals_path)
    observations = load_boundary_observations(observations_path)

    assert manifest.records[0].split is DataSplit.TRAIN
    assert approvals[0].version == "immutable-revision"
    assert observations[0].record_id == manifest.records[0].record_id


@pytest.mark.parametrize("surface_field", ["text", "transcript", "reference", "hypothesis"])
def test_observation_loader_rejects_surface_text(tmp_path: Path, surface_field: str) -> None:
    path = tmp_path / "observations.jsonl"
    path.write_text(json.dumps({surface_field: "sensitive words"}), encoding="utf-8")

    with pytest.raises(ValueError, match="surface-text fields"):
        load_boundary_observations(path)


def test_observation_loader_rejects_empty_or_unlabelled_shapes(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be empty"):
        load_boundary_observations(empty)

    wrong_boolean = tmp_path / "wrong.jsonl"
    wrong_boolean.write_text(
        json.dumps(
            {
                "example_id": "e",
                "record_id": "r",
                "speaker_id": "s",
                "session_id": "x",
                "split": "train",
                "token_index": 0,
                "language": "ta",
                "acoustic_band": "quiet",
                "token_length": 1,
                "is_entity": 0,
                "monolingual_control_eligible": True,
                "nearest_boundary_distance_tokens": 1,
                "decoder_error_evidence": 0.0,
                "lid_entropy": 0.0,
                "language_transition_evidence": 0.0,
                "timestamp_gap_ms": 0.0,
                "hypothesis_disagreement": 0.0,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="is_entity must be a boolean"):
        load_boundary_observations(wrong_boolean)
