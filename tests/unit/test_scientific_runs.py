from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
from switchsure_eval.boundary_annotation import (
    BoundaryAnnotationSummary,
    validate_boundary_annotation_files,
)
from switchsure_eval.normalization import NORMALIZATION_VERSION
from switchsure_eval.phase2_cli import main as phase2_cli
from switchsure_eval.phase2_metrics import TokenPrediction
from switchsure_eval.scientific_runs import (
    PHASE1_MODEL_REVISION,
    REGISTERED_SEEDS,
    AcceleratorBackend,
    EntityEvaluationCase,
    GoldEntity,
    Phase2RunConfig,
    ScientificRunStatus,
    SeedPartitions,
    SeedRunOutput,
    evaluate_phase3_entities,
    orchestrate_phase2,
    orchestrate_phase2_files,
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
        *((f"train-{i}", DataSplit.TRAIN) for i in range(1, 5)),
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
            f"example-{record.record_id}-{index}",
            record.record_id,
            record.speaker_id,
            record.session_id,
            record.split,
            index,
            "en" if index else "ta",
            "clean",
            4,
            False,
            False,
            1 - index,
            0.2 + 0.5 * index,
            0.3,
            0.4 + 0.2 * index,
            20.0,
            0.1,
            bool(index),
            bool(index),
        )
        for record in manifest.records
        if record.split is not DataSplit.TEST
        for index in range(2)
    )


def _phase2_config(root: Path, manifest: DatasetManifest) -> Phase2RunConfig:
    """Construct a private upstream-contract fixture exclusively for unit tests."""
    path = root / "phase1-fixture.json"
    manifest_hash = manifest.stable_hash()
    records = [
        {
            "record_key": hashlib.sha256(f"{manifest_hash}:{row.record_id}".encode()).hexdigest(),
            "outcome": "success",
        }
        for row in manifest.records
        if row.split is DataSplit.VALIDATION
    ]
    path.write_text(
        json.dumps(
            {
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
                "hardware": {"accelerator": "fixture"},
                "backend_version": "fixture",
                "records": records,
                "aggregate": {
                    "record_count": len(records),
                    "normalized_wer": 0.2,
                    "normalized_cer": 0.1,
                },
            }
        )
    )
    return Phase2RunConfig(
        "phase2-fixture",
        _REVISION,
        _LOCK_HASH,
        hashlib.sha256(path.read_bytes()).hexdigest(),
        "large-v3-turbo",
        PHASE1_MODEL_REVISION,
        "fixture GPU",
        AcceleratorBackend.CUDA,
        REGISTERED_SEEDS,
        phase1_evidence_path=path,
    )


def _fixture_seed_output(seed: int, splits: SeedPartitions) -> SeedRunOutput:
    assert {row.split for row in splits.train} == {DataSplit.TRAIN}
    assert {row.split for row in splits.calibration} == {DataSplit.CALIBRATION}
    assert {row.split for row in splits.predict} == {DataSplit.VALIDATION}
    assert all(
        row.target_is_error is None and row.target_is_boundary is None for row in splits.predict
    )
    return SeedRunOutput(
        f"contract-fixture-{seed}".encode(),
        "fixture GPU",
        AcceleratorBackend.CUDA,
        "fixture runtime",
        0,
        tuple(TokenPrediction(row.example_id, 0.5, 0.5, 0.5) for row in splits.predict),
    )


def _write_phase2_inputs(
    root: Path,
    manifest: DatasetManifest,
    observations: tuple[BoundaryObservation, ...],
) -> tuple[Path, Path, Path]:
    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "manifest_id": manifest.manifest_id,
                "schema_version": manifest.schema_version,
                "normalization_version": manifest.normalization_version,
                "sources": [
                    {
                        "dataset_id": source.dataset_id,
                        "title": source.title,
                        "version": source.version,
                        "source_uri": source.source_uri,
                        "provenance": source.provenance,
                        "license_status": source.license_status.value,
                        "consent_status": source.consent_status.value,
                        "license_expression": source.license_expression,
                        "consent_statement": source.consent_statement,
                    }
                    for source in manifest.sources
                ],
                "records": [
                    {
                        "record_id": record.record_id,
                        "dataset_id": record.dataset_id,
                        "audio_path": record.audio_path,
                        "audio_sha256": record.audio_sha256,
                        "split": record.split.value,
                        "speaker_id": record.speaker_id,
                        "session_id": record.session_id,
                        "duration_ms": record.duration_ms,
                        "languages": list(record.languages),
                        "transcript_path": record.transcript_path,
                        "metadata": dict(record.metadata),
                    }
                    for record in manifest.records
                ],
            }
        ),
        encoding="utf-8",
    )
    approvals_path = root / "approvals.toml"
    approvals_path.write_text(
        f'''reviewed_on = "2026-11-30"

[[dataset]]
id = "{manifest.sources[0].dataset_id}"
version = "{manifest.sources[0].version}"
decision = "approved"
evidence = ["registry://review/1"]
permitted_uses = ["code_switch_training", "code_switch_evaluation", "locked_test"]
conditions = []
rationale = "license, consent, and use scope verified"
''',
        encoding="utf-8",
    )
    observations_path = root / "observations.jsonl"
    observations_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "example_id": item.example_id,
                    "record_id": item.record_id,
                    "speaker_id": item.speaker_id,
                    "session_id": item.session_id,
                    "split": item.split.value,
                    "token_index": item.token_index,
                    "language": item.language,
                    "acoustic_band": item.acoustic_band,
                    "token_length": item.token_length,
                    "is_entity": item.is_entity,
                    "monolingual_control_eligible": item.monolingual_control_eligible,
                    "nearest_boundary_distance_tokens": item.nearest_boundary_distance_tokens,
                    "decoder_error_evidence": item.decoder_error_evidence,
                    "lid_entropy": item.lid_entropy,
                    "language_transition_evidence": item.language_transition_evidence,
                    "timestamp_gap_ms": item.timestamp_gap_ms,
                    "hypothesis_disagreement": item.hypothesis_disagreement,
                    "target_is_boundary": item.target_is_boundary,
                    "target_is_error": item.target_is_error,
                }
            )
            for item in observations
        ),
        encoding="utf-8",
    )
    return manifest_path, approvals_path, observations_path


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


def _test_review(
    root: Path, manifest: DatasetManifest, rows: tuple[BoundaryObservation, ...]
) -> tuple[BoundaryAnnotationSummary, tuple[Path, Path, Path], Path, Path]:
    paths = _write_phase2_inputs(root, manifest, rows)
    a, b = root / "fixture-a.jsonl", root / "fixture-b.jsonl"
    for path in (a, b):
        path.write_text(
            "\n".join(
                json.dumps(
                    {
                        "dataset_manifest_hash": "sha256:" + manifest.stable_hash(),
                        "reviewer_id": path.stem,
                        "record_id": row.record_id,
                        "token_index": row.token_index,
                        "language": row.language,
                        "acoustic_band": row.acoustic_band,
                        "is_entity": row.is_entity,
                        "target_is_boundary": row.target_is_boundary,
                        "target_is_error": row.target_is_error,
                    }
                )
                for row in rows
            ),
            encoding="utf-8",
        )
    review = validate_boundary_annotation_files(
        paths[0], paths[2], reviewer_a_path=a, reviewer_b_path=b
    )
    assert review.status == "ready", review.issues
    return review, paths, a, b


def test_three_registered_seed_contract_seals_test_and_calibration(tmp_path: Path) -> None:
    manifest, approvals, root = _dataset(tmp_path)
    observations = _observations(manifest)
    review, _, _, _ = _test_review(root, manifest, observations)
    config = _phase2_config(root, manifest)
    # The manifest reserves metadata for the locked split, but its contents and approval are absent.
    (root / "audio/test.wav").unlink()
    (root / "references/test.json").unlink()
    approvals = (
        replace(
            approvals[0],
            permitted_uses=frozenset(
                {DatasetUse.CODE_SWITCH_EVALUATION, DatasetUse.CODE_SWITCH_TRAINING}
            ),
        ),
    )
    result = orchestrate_phase2(
        manifest,
        approvals,
        root,
        config,
        observations,
        executor=_fixture_seed_output,
        boundary_review=review,
    )
    assert result.status is ScientificRunStatus.COMPLETE, result.issues
    assert tuple(row.seed for row in result.seeds) == REGISTERED_SEEDS
    for row in result.seeds:
        assert row.accelerator_backend == "cuda" and row.output_sha256 and row.metrics
        assert row.metrics.baseline.aurc == pytest.approx(0.5)
        assert row.metrics.boundary_aware.brier == pytest.approx(0.25)
        assert row.metrics.speaker_macro_aurc_difference.estimate == 0
        assert row.metrics.speaker_count == 3 and row.metrics.token_count == 6
    assert "example-" not in result.to_json()
    assert "speaker-validation" not in result.to_json()
    with pytest.raises(ValueError, match="registered seeds"):
        replace(config, seeds=(17, 29, 43))
    with pytest.raises(ValueError, match="validation"):
        replace(config, evaluation_split=DataSplit.CALIBRATION)


@pytest.mark.parametrize(
    "problem",
    [
        "missing_upstream",
        "hash",
        "smoke",
        "other_split",
        "other_model",
        "missing_review",
        "modified_label",
        "missing_tokens",
        "locked_rows",
        "unapproved_training",
        "unusable_results",
    ],
)
def test_phase2_fails_closed_for_inadmissible_evidence(tmp_path: Path, problem: str) -> None:
    manifest, approvals, root = _dataset(tmp_path)
    observations = _observations(manifest)
    reviewed, _, _, _ = _test_review(root, manifest, observations)
    review: BoundaryAnnotationSummary | None = reviewed
    config = _phase2_config(root, manifest)
    if problem == "missing_upstream":
        config = replace(config, phase1_evidence_path=None)
    elif problem == "hash":
        config = replace(config, phase1_evidence_hash="0" * 64)
    elif problem in ("smoke", "other_split", "other_model", "unusable_results"):
        path = root / "phase1-fixture.json"
        artifact = json.loads(path.read_bytes())
        field, value = {
            "smoke": ("status", "smoke"),
            "other_split": ("split", "test"),
            "other_model": ("model_id", "other"),
            "unusable_results": ("aggregate", None),
        }[problem]
        artifact[field] = value
        path.write_text(json.dumps(artifact))
        config = replace(config, phase1_evidence_hash=hashlib.sha256(path.read_bytes()).hexdigest())
    elif problem == "missing_review":
        review = None
    elif problem == "modified_label":
        observations = (replace(observations[0], lid_entropy=0.31), *observations[1:])
    elif problem == "missing_tokens":
        observations = observations[:-2]
    elif problem == "locked_rows":
        observations = (*observations, replace(observations[0], split=DataSplit.TEST))
    elif problem == "unapproved_training":
        approvals = (
            replace(approvals[0], permitted_uses=frozenset({DatasetUse.CODE_SWITCH_EVALUATION})),
        )
    artifact = orchestrate_phase2(
        manifest,
        approvals,
        root,
        config,
        observations,
        executor=_fixture_seed_output,
        boundary_review=review,
    )
    assert artifact.status is ScientificRunStatus.BLOCKED
    assert all(seed.status == "blocked" and seed.metrics is None for seed in artifact.seeds)


def test_seed_executor_cannot_report_wrong_device_or_partial_predictions(tmp_path: Path) -> None:
    manifest, approvals, root = _dataset(tmp_path)
    observations = _observations(manifest)
    config = _phase2_config(root, manifest)
    review, _, _, _ = _test_review(root, manifest, observations)

    def invalid(seed: int, data: SeedPartitions) -> SeedRunOutput:
        output = _fixture_seed_output(seed, data)
        return (
            replace(output, accelerator_name="other")
            if seed == config.seeds[0]
            else replace(output, predictions=())
        )

    result = orchestrate_phase2(
        manifest, approvals, root, config, observations, executor=invalid, boundary_review=review
    )
    assert result.status is ScientificRunStatus.FAILED
    assert all(row.metrics is None for row in result.seeds)
    (root / "audio/train.wav").write_bytes(b"changed")
    result = orchestrate_phase2(
        manifest, approvals, root, config, observations, boundary_review=review
    )
    assert "audio_hash_mismatch" in {issue.code for issue in result.issues}


def test_phase2_file_and_cli_paths_require_two_sheets(tmp_path: Path) -> None:
    manifest, _, root = _dataset(tmp_path)
    observations = _observations(manifest)
    _, paths, a, b = _test_review(root, manifest, observations)
    config = _phase2_config(root, manifest)
    artifact = orchestrate_phase2_files(*paths, root, config, reviewer_a_path=a, reviewer_b_path=b)
    assert artifact.status is ScientificRunStatus.READY
    artifact = orchestrate_phase2_files(*paths, root, config)
    assert artifact.status is ScientificRunStatus.BLOCKED
    output = tmp_path / "phase2.json"
    assert config.phase1_evidence_path
    args = [
        "--manifest",
        str(paths[0]),
        "--approvals",
        str(paths[1]),
        "--observations",
        str(paths[2]),
        "--reviewer-a",
        str(a),
        "--reviewer-b",
        str(b),
        "--data-root",
        str(root),
        "--phase1-evidence",
        str(config.phase1_evidence_path),
        "--phase1-sha256",
        config.phase1_evidence_hash,
        "--reference-accelerator",
        config.reference_accelerator,
        "--output",
        str(output),
    ]
    assert phase2_cli(args) == 0
    assert json.loads(output.read_bytes())["status"] == "ready"
    a.unlink()
    assert phase2_cli(args) == 2
    assert json.loads(output.read_bytes())["issues"] == [{"code": "missing_reviewer_a"}]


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


def test_hand_calculated_metrics_and_ties(tmp_path: Path) -> None:
    from switchsure_eval.phase2_metrics import paired_seed_metrics

    manifest, _, _ = _dataset(tmp_path)
    gold = tuple(row for row in _observations(manifest) if row.split is DataSplit.VALIDATION)
    scores = tuple(
        TokenPrediction(
            row.example_id,
            0.5,
            float(bool(row.target_is_error)),
            float(bool(row.target_is_boundary)),
        )
        for row in gold
    )
    metrics = paired_seed_metrics(gold, scores, seed=42, resamples=100)
    assert metrics.boundary_f1 == metrics.boundary_f1_within_one_token == 1
    assert metrics.speaker_macro_aurc_difference.estimate == pytest.approx(-0.25)
    assert metrics.baseline.aurc == 0.5 and metrics.boundary_aware.aurc < 0.5
    assert metrics.baseline.adaptive_ece == metrics.boundary_aware.adaptive_ece == 0
    assert metrics.boundary_aware.brier == metrics.boundary_aware.nll == 0
    assert metrics.boundary_aware.risk_coverage[0] == (0.5, 0.0)
    assert paired_seed_metrics(gold[::-1], scores, seed=42, resamples=100) == metrics


def test_cli_refuses_unavailable_cuda_even_with_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from switchsure_eval import phase2_cli as cli_module

    def unavailable(*args: object, **kwargs: object) -> None:
        raise RuntimeError("fixture missing driver")

    monkeypatch.setattr(cli_module, "CudaSeedTrainer", unavailable)
    manifest, _, root = _dataset(tmp_path)
    _, paths, a, b = _test_review(root, manifest, _observations(manifest))
    config = _phase2_config(root, manifest)
    assert config.phase1_evidence_path
    output = root / "blocked.json"
    code = phase2_cli(
        [
            "--manifest",
            str(paths[0]),
            "--approvals",
            str(paths[1]),
            "--observations",
            str(paths[2]),
            "--reviewer-a",
            str(a),
            "--reviewer-b",
            str(b),
            "--data-root",
            str(root),
            "--phase1-evidence",
            str(config.phase1_evidence_path),
            "--phase1-sha256",
            config.phase1_evidence_hash,
            "--reference-accelerator",
            config.reference_accelerator,
            "--output",
            str(output),
            "--run",
        ]
    )
    assert code == 2
    result = json.loads(output.read_bytes())
    assert result["issues"] == [{"code": "registered_cuda_runtime_unavailable"}]
    assert all(row["metrics"] is None for row in result["seeds"])
