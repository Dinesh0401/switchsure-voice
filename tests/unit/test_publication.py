import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from switchsure_eval.experiments import GateStatus, MetricEstimate, OutcomeCounts
from switchsure_eval.publication import (
    ApprovalStatus,
    ArtifactStatus,
    CheckStatus,
    ClaimStatus,
    CommandParameter,
    DatasetRecord,
    EvidenceArtifact,
    HardwareRecord,
    NamedMetric,
    PublicationEvidence,
    RevisionRecord,
    ScientificClaim,
    SplitRecord,
    assess_publication,
    build_bundle,
    publication_evidence_from_mapping,
    render_data_card,
    render_report,
    write_publication_bundle,
)
from switchsure_eval.publication_cli import main

HASH = "sha256:" + "a" * 64


def _passing_metrics() -> tuple[NamedMetric, ...]:
    values = {
        "general_wer_absolute_difference": MetricEstimate(
            0.0, lower=-0.01, upper=0.01, denominator=100
        ),
        "critical_entity_error_relative_reduction": MetricEstimate(
            0.25, lower=0.20, upper=0.30, denominator=30
        ),
        "switch_region_wer_relative_reduction": MetricEstimate(
            0.20, lower=0.15, upper=0.25, denominator=40
        ),
        "word_error_ece": MetricEstimate(0.04, denominator=100),
        "major_slice_max_word_error_ece": MetricEstimate(0.07, denominator=30),
        "aurc_difference": MetricEstimate(-0.02, lower=-0.03, upper=-0.01, denominator=20),
        "major_subgroup_max_severity_ratio": MetricEstimate(1.2, denominator=30),
        "p95_latency_target_met": MetricEstimate(1.0, denominator=100),
        "critical_accessibility_violations": MetricEstimate(0.0, denominator=12),
    }
    return tuple(NamedMetric(name, estimate) for name, estimate in values.items())


def _dataset() -> DatasetRecord:
    return DatasetRecord(
        dataset_id="approved-ta-en",
        version="2026.1",
        manifest_hash=HASH,
        approval_status=ApprovalStatus.APPROVED,
        license_id="research-dua-2026.1",
        consent_status="verified",
        intended_use="code_switch_evaluation",
        splits=tuple(
            SplitRecord(name, HASH, example_count=20, speaker_count=5)
            for name in ("train", "calibration", "validation", "test")
        ),
        exclusions=("Invalid consent records",),
        known_blind_spots=("No children represented",),
    )


def _ready_evidence() -> PublicationEvidence:
    artifacts = (
        EvidenceArtifact(
            "aggregate", "aggregate_results", HASH, ArtifactStatus.COMPLETE, True, True
        ),
        EvidenceArtifact(
            "examples", "per_example_outputs", HASH, ArtifactStatus.COMPLETE, True, True
        ),
    )
    return PublicationEvidence(
        artifact_id="switchsure-phase5-2026-01",
        generated_at_utc="2026-11-30T08:00:00Z",
        git_commit="a" * 40,
        repository_clean=True,
        environment_lock_hash=HASH,
        normalization_version="ta-en-v1",
        models=(RevisionRecord("whisper", HASH), RevisionRecord("boundary-head", HASH)),
        calibrator=RevisionRecord("beta-calibrator", HASH),
        policy=RevisionRecord("entity-review-policy", "v1.0.0"),
        datasets=(_dataset(),),
        seeds=(17, 29, 43),
        trained_components=True,
        hardware=HardwareRecord(
            "Ubuntu 24.04", "AMD EPYC", "NVIDIA L4", "Python 3.12 / CUDA 12", "float16"
        ),
        command_configuration=(
            CommandParameter("beam_size", "5"),
            CommandParameter("split", "locked_test"),
        ),
        evidence_artifacts=artifacts,
        metrics=_passing_metrics(),
        outcome_counts=OutcomeCounts(success=96, timeout=2, decoder_failure=2),
        claims=(
            ScientificClaim(
                "primary",
                "Candidate entity policy reduced the preregistered primary error measure.",
                ClaimStatus.SUPPORTED,
                ("aggregate", "examples"),
                "Evidence applies only to the declared Tamil-English test population.",
            ),
        ),
        limitations=("No evidence for language pairs other than Tamil-English.",),
        primary_comparison="Full SwitchSure versus pinned Whisper baseline",
        primary_metric="critical_entity_error_rate",
    )


def test_complete_evidence_passes_completeness_and_mechanical_gates() -> None:
    assessment = assess_publication(_ready_evidence())

    assert assessment.publication_ready
    assert assessment.release_ready
    assert all(check.status is CheckStatus.PASS for check in assessment.checks)
    assert all(
        result.status is GateStatus.PASS for result in assessment.release_decision.gate_results
    )


def test_current_unrun_science_is_truthfully_blocked() -> None:
    evidence = replace(
        _ready_evidence(),
        repository_clean=False,
        datasets=(),
        seeds=(17,),
        evidence_artifacts=(
            EvidenceArtifact(
                "fixture", "aggregate_results", HASH, ArtifactStatus.SMOKE, False, True
            ),
        ),
        metrics=(),
        outcome_counts=OutcomeCounts(),
        claims=(
            ScientificClaim(
                "boundary",
                "Boundary-aware uncertainty has not been run on approved real data.",
                ClaimStatus.UNRUN,
                (),
                "No approved natural Tamil-English corpus is available in the workspace.",
            ),
        ),
    )

    assessment = assess_publication(evidence)

    assert not assessment.publication_ready
    assert not assessment.release_ready
    blocked = {check.check_id for check in assessment.checks if check.status is CheckStatus.BLOCKED}
    assert {
        "clean-repository",
        "dataset-governance-and-splits",
        "seeds",
        "scientific-artifacts",
        "failure-accounting",
    } <= blocked
    assert all(
        result.status is GateStatus.NOT_EVALUABLE
        for result in assessment.release_decision.gate_results
    )


def test_claim_cannot_cite_smoke_or_blocked_artifact_as_scientific_support() -> None:
    smoke = EvidenceArtifact("smoke", "aggregate_results", HASH, ArtifactStatus.SMOKE, False, True)
    claim = ScientificClaim(
        "invalid",
        "This claim must remain blocked.",
        ClaimStatus.SUPPORTED,
        ("smoke",),
        "Fixture behavior is not scientific evidence.",
    )
    evidence = replace(_ready_evidence(), evidence_artifacts=(smoke,), claims=(claim,))

    assessment = assess_publication(evidence)

    assert next(check for check in assessment.checks if check.check_id == "claims").status is (
        CheckStatus.BLOCKED
    )
    assert not assessment.release_ready


@pytest.mark.parametrize("unsafe_name", ["audio_path", "transcript", "access_token"])
def test_command_configuration_rejects_content_bearing_or_secret_fields(
    unsafe_name: str,
) -> None:
    evidence = replace(
        _ready_evidence(),
        command_configuration=(CommandParameter(unsafe_name, "redacted-but-still-forbidden"),),
    )

    check = next(
        check
        for check in assess_publication(evidence).checks
        if check.check_id == "command-configuration"
    )

    assert check.status is CheckStatus.BLOCKED


def test_duplicate_metrics_and_seeds_fail_fast() -> None:
    metric = NamedMetric("word_error_ece", MetricEstimate(0.04))
    with pytest.raises(ValueError, match="metric names"):
        assess_publication(replace(_ready_evidence(), metrics=(metric, metric)))
    with pytest.raises(ValueError, match="seeds"):
        assess_publication(replace(_ready_evidence(), seeds=(17, 17, 29)))


def test_report_and_cards_mark_blocked_evidence_without_performance_claim() -> None:
    evidence = replace(
        _ready_evidence(),
        datasets=(),
        metrics=(),
        claims=(
            ScientificClaim(
                "entity",
                "Critical-entity preservation benchmark is not run.",
                ClaimStatus.BLOCKED,
                (),
                "Approved real speech and distractor evaluation are pending.",
            ),
        ),
    )
    bundle = build_bundle(evidence)

    report = render_report(bundle)
    data_card = render_data_card(bundle)

    assert "Publication evidence: **BLOCKED**" in report
    assert "entity: blocked" in report
    assert "not run" in report
    assert "No approved scientific dataset is recorded" in data_card
    assert "not evidence that Tamil-English validation has occurred" in data_card


def test_bundle_writer_emits_authority_cards_and_verified_checksums(tmp_path: Path) -> None:
    bundle = build_bundle(_ready_evidence())

    write_publication_bundle(tmp_path, bundle)

    expected = {"publication.json", "REPORT.md", "MODEL_CARD.md", "DATA_CARD.md"}
    assert expected <= {path.name for path in tmp_path.iterdir()}
    publication = json.loads((tmp_path / "publication.json").read_text("utf-8"))
    assert publication["assessment"]["release_ready"] is True
    checksum_lines = (tmp_path / "SHA256SUMS").read_text("utf-8").splitlines()
    observed = {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in checksum_lines}
    for name in expected:
        assert observed[name] == hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    assert not tuple(tmp_path.glob("*.tmp"))


def test_mapping_parser_and_cli_write_blocked_bundle_with_fail_closed_exit(
    tmp_path: Path,
) -> None:
    payload = asdict(
        replace(
            _ready_evidence(),
            datasets=(),
            metrics=(),
            evidence_artifacts=(),
            outcome_counts=OutcomeCounts(),
            claims=(
                ScientificClaim(
                    "baseline",
                    "Actual Whisper baseline is unrun.",
                    ClaimStatus.UNRUN,
                    (),
                    "Approved data and a pinned local model snapshot are pending.",
                ),
            ),
        )
    )
    parsed = publication_evidence_from_mapping(json.loads(json.dumps(payload)))
    assert parsed.claims[0].status is ClaimStatus.UNRUN
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    output = tmp_path / "publication"

    assert main(["--manifest", str(manifest), "--output", str(output)]) == 0
    assert (
        main(
            [
                "--manifest",
                str(manifest),
                "--output",
                str(output),
                "--require-ready",
            ]
        )
        == 2
    )
    rendered = json.loads((output / "publication.json").read_text("utf-8"))
    assert rendered["assessment"]["publication_ready"] is False
    assert rendered["assessment"]["release_ready"] is False
