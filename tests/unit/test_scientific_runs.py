from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import date
from pathlib import Path

from switchsure_eval.normalization import NORMALIZATION_VERSION
from switchsure_eval.scientific_runs import (
    AcceleratorBackend,
    EntityEvaluationCase,
    GoldEntity,
    Phase2RunConfig,
    ScientificRunStatus,
    SeedRunOutput,
    evaluate_phase3_entities,
    orchestrate_phase2,
)
from switchsure_ml.boundary_uncertainty import BoundaryObservation
from switchsure_ml.data_governance import (
    ApprovalDecision,
    DatasetApproval,
    DatasetUse,
)
from switchsure_ml.dataset_manifest import (
    DataRecord,
    DatasetManifest,
    DatasetSource,
    DataSplit,
    EvidenceStatus,
)
from switchsure_ml.entity_lattice import (
    EntityHypothesis,
    EntityKind,
    EntityWord,
    HypothesisProvenance,
)

_REVISION = "1" * 40
_LOCK_HASH = "a" * 64
_PHASE1_HASH = "b" * 64
_AUDIO = b"real-fixture-audio"
_AUDIO_HASH = hashlib.sha256(_AUDIO).hexdigest()


def _dataset(tmp_path: Path) -> tuple[DatasetManifest, tuple[DatasetApproval, ...], Path]:
    source = DatasetSource(
        "approved-ta-en",
        "Approved Tamil-English pilot",
        "2026-11-30",
        "registry://approved-ta-en",
        "governance-record-1",
        EvidenceStatus.VERIFIED,
        EvidenceStatus.VERIFIED,
        "research-agreement-1",
        "consent-revision-1",
    )
    rows = (
        ("train", DataSplit.TRAIN),
        ("calibration", DataSplit.CALIBRATION),
        ("validation-a", DataSplit.VALIDATION),
        ("validation-b", DataSplit.VALIDATION),
        ("validation-distractor", DataSplit.VALIDATION),
        ("test", DataSplit.TEST),
    )
    records = []
    for record_id, split in rows:
        audio_path = tmp_path / "audio" / f"{record_id}.wav"
        reference_path = tmp_path / "references" / f"{record_id}.json"
        audio_path.parent.mkdir(exist_ok=True)
        reference_path.parent.mkdir(exist_ok=True)
        audio_path.write_bytes(_AUDIO)
        reference_path.write_text('{"reference": "private"}', encoding="utf-8")
        records.append(
            DataRecord(
                record_id,
                source.dataset_id,
                f"audio/{record_id}.wav",
                _AUDIO_HASH,
                split,
                f"speaker-{record_id}",
                f"session-{record_id}",
                1_000,
                ("ta", "en"),
                f"references/{record_id}.json",
            )
        )
    manifest = DatasetManifest(
        "approved-run",
        "1.0",
        NORMALIZATION_VERSION,
        (source,),
        tuple(records),
    )
    approval = DatasetApproval(
        source.dataset_id,
        source.version,
        date(2026, 11, 30),
        ("registry://review/1",),
        ApprovalDecision.APPROVED,
        frozenset(
            {
                DatasetUse.CODE_SWITCH_TRAINING,
                DatasetUse.CODE_SWITCH_EVALUATION,
                DatasetUse.LOCKED_TEST,
            }
        ),
        rationale="license, consent, and use scope verified",
    )
    return manifest, (approval,), tmp_path


def _observations(manifest: DatasetManifest) -> tuple[BoundaryObservation, ...]:
    return tuple(
        BoundaryObservation(
            f"example-{record.record_id}",
            record.record_id,
            record.speaker_id,
            record.session_id,
            record.split,
            0,
            "ta",
            "quiet",
            4,
            False,
            True,
            4,
            0.2,
            0.3,
            0.4,
            20.0,
            0.1,
            False,
            False,
        )
        for record in manifest.records
    )


def _phase2_config() -> Phase2RunConfig:
    return Phase2RunConfig(
        "phase2-real",
        _REVISION,
        _LOCK_HASH,
        _PHASE1_HASH,
        "whisper-large-v3",
        _REVISION,
        "NVIDIA A100-SXM4-80GB",
        AcceleratorBackend.CUDA,
        (17, 29, 43),
    )


def _gpu_output(seed: int) -> SeedRunOutput:
    return SeedRunOutput(
        f"seed={seed}".encode(),
        "NVIDIA A100-SXM4-80GB",
        AcceleratorBackend.CUDA,
        "CUDA 12.6 / ctranslate2 4.6.0",
        0,
    )


def _hypothesis(hypothesis_id: str, surfaces: tuple[str, ...]) -> EntityHypothesis:
    words = tuple(
        EntityWord(index, surface, index * 100, (index + 1) * 100)
        for index, surface in enumerate(surfaces)
    )
    return EntityHypothesis(
        hypothesis_id,
        words,
        HypothesisProvenance("fixture", "whisper", _REVISION, "beam-5"),
    )


def test_phase2_completes_only_with_three_attested_gpu_seed_outputs(tmp_path: Path) -> None:
    manifest, approvals, data_root = _dataset(tmp_path)
    artifact = orchestrate_phase2(
        manifest,
        approvals,
        data_root,
        _phase2_config(),
        _observations(manifest),
        executor=_gpu_output,
    )

    assert artifact.status is ScientificRunStatus.COMPLETE
    assert [seed.seed for seed in artifact.seeds] == [17, 29, 43]
    assert all(seed.accelerator_backend == "cuda" for seed in artifact.seeds)
    assert all(
        seed.output_sha256 and seed.output_sha256.startswith("sha256:") for seed in artifact.seeds
    )


def test_phase2_fails_closed_for_wrong_hardware_and_changed_audio(tmp_path: Path) -> None:
    manifest, approvals, data_root = _dataset(tmp_path)

    def wrong_hardware(seed: int) -> SeedRunOutput:
        return replace(_gpu_output(seed), accelerator_name="unregistered GPU")

    failed = orchestrate_phase2(
        manifest,
        approvals,
        data_root,
        _phase2_config(),
        _observations(manifest),
        executor=wrong_hardware,
    )
    assert failed.status is ScientificRunStatus.FAILED
    assert {seed.failure_code for seed in failed.seeds} == {"ValueError"}

    (tmp_path / "audio" / "train.wav").write_bytes(b"tampered")
    blocked = orchestrate_phase2(
        manifest,
        approvals,
        data_root,
        _phase2_config(),
        _observations(manifest),
    )
    assert blocked.status is ScientificRunStatus.BLOCKED
    assert "audio_hash_mismatch" in {issue.code for issue in blocked.issues}


def test_observation_hash_commits_numeric_scientific_evidence(tmp_path: Path) -> None:
    manifest, approvals, data_root = _dataset(tmp_path)
    observations = _observations(manifest)
    first = orchestrate_phase2(manifest, approvals, data_root, _phase2_config(), observations)
    changed = (replace(observations[0], lid_entropy=0.31), *observations[1:])
    second = orchestrate_phase2(manifest, approvals, data_root, _phase2_config(), changed)

    assert first.status is ScientificRunStatus.READY
    assert first.observation_hash != second.observation_hash


def test_phase3_reports_multiset_entity_metrics_ci_and_no_sensitive_values(tmp_path: Path) -> None:
    manifest, approvals, data_root = _dataset(tmp_path)
    selected = {record.record_id: record for record in manifest.records}
    cases = (
        EntityEvaluationCase(
            "case-a",
            "validation-a",
            selected["validation-a"].speaker_id,
            selected["validation-a"].session_id,
            DataSplit.VALIDATION,
            (
                _hypothesis("a-top", ("call", "+919876543211")),
                _hypothesis("a-alt", ("call", "+919876543210")),
            ),
            (GoldEntity(EntityKind.PHONE, "+919876543210"),),
        ),
        EntityEvaluationCase(
            "case-b",
            "validation-b",
            selected["validation-b"].speaker_id,
            selected["validation-b"].session_id,
            DataSplit.VALIDATION,
            (_hypothesis("b-top", ("ID", "AB-12345")),),
            (
                GoldEntity(EntityKind.IDENTIFIER, "AB-12345"),
                GoldEntity(EntityKind.IDENTIFIER, "AB-12345"),
            ),
        ),
        EntityEvaluationCase(
            "case-d",
            "validation-distractor",
            selected["validation-distractor"].speaker_id,
            selected["validation-distractor"].session_id,
            DataSplit.VALIDATION,
            (_hypothesis("d-top", ("hello", "friend")),),
            (),
            distractor_case=True,
        ),
    )
    artifact = evaluate_phase3_entities(
        manifest,
        approvals,
        data_root,
        run_id="phase3-real",
        git_commit=_REVISION,
        environment_lock_hash=_LOCK_HASH,
        model_revision=_REVISION,
        split=DataSplit.VALIDATION,
        cases=cases,
        bootstrap_resamples=100,
    )

    assert artifact.status is ScientificRunStatus.COMPLETE
    assert artifact.baseline is not None and artifact.baseline.exact_value_count == 1
    assert artifact.lattice is not None and artifact.lattice.exact_value_count == 2
    assert artifact.paired_error_difference_ci is not None
    assert artifact.distractor_false_positive_rate == 0.0
    serialized = artifact.to_json()
    assert "+919876543210" not in serialized
    assert "AB-12345" not in serialized
