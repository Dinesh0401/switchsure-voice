from __future__ import annotations

from dataclasses import replace

from switchsure_eval.boundary_annotation import validate_boundary_annotations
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
        for index, (language, boundary, error) in enumerate(
            (("ta", False, False), ("en", True, True))
        ):
            record_id = f"{split.value}-{index}"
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
            observations.append(
                BoundaryObservation(
                    f"example-{record_id}",
                    record_id,
                    f"speaker-{record_id}",
                    f"session-{record_id}",
                    split,
                    0,
                    language,
                    "clean",
                    4,
                    False,
                    not boundary,
                    0 if boundary else 8,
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


def test_annotation_handoff_is_ready_without_opening_locked_test() -> None:
    manifest, observations = _fixture()
    summary = validate_boundary_annotations(manifest, observations)

    assert summary.status == "ready"
    assert summary.observation_hash and summary.observation_hash.startswith("sha256:")
    assert dict(summary.split_counts) == {"calibration": 2, "train": 2, "validation": 2}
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
