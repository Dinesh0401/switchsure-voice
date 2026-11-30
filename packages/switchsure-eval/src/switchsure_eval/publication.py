"""Fail-closed publication bundles for SwitchSure research evidence.

This module renders only the evidence supplied to it.  It never computes missing
scientific results, promotes smoke runs, or turns narrative assertions into release
evidence.  The generated JSON is the authority; Markdown files are human-readable views.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from .experiments import (
    PHASE1_RELEASE_GATES,
    MetricEstimate,
    OutcomeCounts,
    ReleaseDecision,
    evaluate_release_gates,
)

_SHA256: Final = re.compile(r"^sha256:[0-9a-f]{64}$")
_GIT_COMMIT: Final = re.compile(r"^[0-9a-f]{7,64}$")
_PLACEHOLDERS: Final = {"", "tbd", "todo", "unknown", "unavailable", "unpinned"}
_SENSITIVE_KEY_PARTS: Final = (
    "audio",
    "transcript",
    "hypothesis",
    "entity_surface",
    "token",
    "secret",
    "password",
)


class ApprovalStatus(StrEnum):
    APPROVED = "approved"
    CONDITIONAL = "conditional"
    REJECTED = "rejected"
    UNKNOWN = "unknown"


class ArtifactStatus(StrEnum):
    COMPLETE = "complete"
    BLOCKED = "blocked"
    SMOKE = "smoke"
    UNRUN = "unrun"


class ClaimStatus(StrEnum):
    SUPPORTED = "supported"
    NOT_SUPPORTED = "not_supported"
    BLOCKED = "blocked"
    UNRUN = "unrun"


class CheckStatus(StrEnum):
    PASS = "pass"
    BLOCKED = "blocked"


@dataclass(frozen=True, slots=True)
class RevisionRecord:
    name: str
    revision: str


@dataclass(frozen=True, slots=True)
class SplitRecord:
    name: str
    digest: str
    example_count: int
    speaker_count: int


@dataclass(frozen=True, slots=True)
class DatasetRecord:
    dataset_id: str
    version: str
    manifest_hash: str
    approval_status: ApprovalStatus
    license_id: str
    consent_status: str
    intended_use: str
    splits: tuple[SplitRecord, ...]
    exclusions: tuple[str, ...] = ()
    known_blind_spots: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class HardwareRecord:
    operating_system: str
    processor: str
    accelerator: str
    runtime: str
    precision: str


@dataclass(frozen=True, slots=True)
class CommandParameter:
    name: str
    value: str


@dataclass(frozen=True, slots=True)
class EvidenceArtifact:
    artifact_id: str
    kind: str
    digest: str
    status: ArtifactStatus
    scientific: bool
    privacy_reviewed: bool


@dataclass(frozen=True, slots=True)
class NamedMetric:
    name: str
    estimate: MetricEstimate


@dataclass(frozen=True, slots=True)
class ScientificClaim:
    claim_id: str
    statement: str
    status: ClaimStatus
    evidence_artifact_ids: tuple[str, ...]
    limitation: str


@dataclass(frozen=True, slots=True)
class PublicationEvidence:
    artifact_id: str
    generated_at_utc: str
    git_commit: str
    repository_clean: bool
    environment_lock_hash: str
    normalization_version: str
    models: tuple[RevisionRecord, ...]
    calibrator: RevisionRecord
    policy: RevisionRecord
    datasets: tuple[DatasetRecord, ...]
    seeds: tuple[int, ...]
    trained_components: bool
    hardware: HardwareRecord
    command_configuration: tuple[CommandParameter, ...]
    evidence_artifacts: tuple[EvidenceArtifact, ...]
    metrics: tuple[NamedMetric, ...]
    outcome_counts: OutcomeCounts
    claims: tuple[ScientificClaim, ...]
    limitations: tuple[str, ...]
    primary_comparison: str
    primary_metric: str


@dataclass(frozen=True, slots=True)
class CompletenessCheck:
    check_id: str
    status: CheckStatus
    detail: str


@dataclass(frozen=True, slots=True)
class PublicationAssessment:
    checks: tuple[CompletenessCheck, ...]
    release_decision: ReleaseDecision
    publication_ready: bool
    release_ready: bool


@dataclass(frozen=True, slots=True)
class PublicationBundle:
    evidence: PublicationEvidence
    assessment: PublicationAssessment

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _is_pinned(value: str) -> bool:
    return value.strip().lower() not in _PLACEHOLDERS


def _is_utc_timestamp(value: str) -> bool:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    offset = parsed.utcoffset()
    return parsed.tzinfo is not None and offset is not None and offset.total_seconds() == 0


def _check(check_id: str, passed: bool, pass_detail: str, block_detail: str) -> CompletenessCheck:
    return CompletenessCheck(
        check_id,
        CheckStatus.PASS if passed else CheckStatus.BLOCKED,
        pass_detail if passed else block_detail,
    )


def _datasets_complete(datasets: Sequence[DatasetRecord]) -> bool:
    required_splits = {"train", "calibration", "validation", "test"}
    for dataset in datasets:
        split_names = {split.name for split in dataset.splits}
        if (
            dataset.approval_status is not ApprovalStatus.APPROVED
            or not _SHA256.fullmatch(dataset.manifest_hash)
            or not _is_pinned(dataset.version)
            or not _is_pinned(dataset.license_id)
            or dataset.consent_status.strip().lower() != "verified"
            or not _is_pinned(dataset.intended_use)
            or split_names != required_splits
            or len(dataset.splits) != len(required_splits)
            or any(
                not _SHA256.fullmatch(split.digest)
                or split.example_count <= 0
                or split.speaker_count <= 0
                for split in dataset.splits
            )
        ):
            return False
    return bool(datasets)


def _revisions_complete(evidence: PublicationEvidence) -> bool:
    revisions = (*evidence.models, evidence.calibrator, evidence.policy)
    return bool(evidence.models) and all(
        _is_pinned(item.name) and _is_pinned(item.revision) for item in revisions
    )


def _command_safe(parameters: Sequence[CommandParameter]) -> bool:
    names = [parameter.name for parameter in parameters]
    return (
        bool(parameters)
        and len(names) == len(set(names))
        and all(
            _is_pinned(parameter.name)
            and _is_pinned(parameter.value)
            and not any(part in parameter.name.lower() for part in _SENSITIVE_KEY_PARTS)
            for parameter in parameters
        )
    )


def _artifacts_complete(artifacts: Sequence[EvidenceArtifact]) -> bool:
    required_kinds = {"aggregate_results", "per_example_outputs"}
    if len({artifact.artifact_id for artifact in artifacts}) != len(artifacts):
        return False
    complete_kinds = {
        artifact.kind
        for artifact in artifacts
        if artifact.status is ArtifactStatus.COMPLETE
        and artifact.scientific
        and artifact.privacy_reviewed
        and _SHA256.fullmatch(artifact.digest)
    }
    return required_kinds <= complete_kinds


def _claims_valid(claims: Sequence[ScientificClaim], artifacts: Sequence[EvidenceArtifact]) -> bool:
    artifacts_by_id = {artifact.artifact_id: artifact for artifact in artifacts}
    if not claims or len({claim.claim_id for claim in claims}) != len(claims):
        return False
    for claim in claims:
        if not _is_pinned(claim.statement) or not _is_pinned(claim.limitation):
            return False
        if claim.status in {ClaimStatus.SUPPORTED, ClaimStatus.NOT_SUPPORTED}:
            if not claim.evidence_artifact_ids:
                return False
            cited = [artifacts_by_id.get(item) for item in claim.evidence_artifact_ids]
            if any(
                item is None
                or item.status is not ArtifactStatus.COMPLETE
                or not item.scientific
                or not item.privacy_reviewed
                or not _SHA256.fullmatch(item.digest)
                for item in cited
            ):
                return False
        elif claim.evidence_artifact_ids:
            return False
    return True


def _metrics_complete(metrics: Sequence[NamedMetric]) -> bool:
    comparison_fragments = ("difference", "relative_reduction")
    for metric in metrics:
        estimate = metric.estimate
        if not _is_pinned(metric.name) or estimate.denominator is None or estimate.denominator <= 0:
            return False
        if any(fragment in metric.name for fragment in comparison_fragments) and (
            estimate.lower is None or estimate.upper is None
        ):
            return False
    return bool(metrics)


def assess_publication(evidence: PublicationEvidence) -> PublicationAssessment:
    """Mechanically assess evidence; every incomplete requirement blocks publication."""

    metric_names = [metric.name for metric in evidence.metrics]
    if len(metric_names) != len(set(metric_names)):
        raise ValueError("metric names must be unique")
    if len(evidence.seeds) != len(set(evidence.seeds)):
        raise ValueError("seeds must be unique")
    if any(
        split.example_count < 0 or split.speaker_count < 0
        for d in evidence.datasets
        for split in d.splits
    ):
        raise ValueError("dataset counts cannot be negative")

    checks = (
        _check(
            "identity",
            _is_pinned(evidence.artifact_id)
            and _is_utc_timestamp(evidence.generated_at_utc)
            and bool(_GIT_COMMIT.fullmatch(evidence.git_commit)),
            "Publication identity and immutable git commit are recorded.",
            "Artifact id, generation time, or immutable git commit is missing.",
        ),
        _check(
            "clean-repository",
            evidence.repository_clean,
            "Repository was clean when evidence was captured.",
            "Repository had uncommitted changes; provenance is not reproducible.",
        ),
        _check(
            "environment-lock",
            bool(_SHA256.fullmatch(evidence.environment_lock_hash)),
            "Environment lock is content-addressed.",
            "Environment lock must be a sha256 content digest.",
        ),
        _check(
            "model-policy-revisions",
            _revisions_complete(evidence),
            "Model, calibrator, and policy revisions are pinned.",
            "A model, calibrator, or policy revision is absent or unpinned.",
        ),
        _check(
            "dataset-governance-and-splits",
            _datasets_complete(evidence.datasets),
            "Approved datasets and four non-empty split hashes are recorded.",
            "An approved, consent-verified dataset with all four split hashes is absent.",
        ),
        _check(
            "normalization",
            _is_pinned(evidence.normalization_version),
            "Normalization version is pinned.",
            "Normalization version is missing or unpinned.",
        ),
        _check(
            "seeds",
            len(evidence.seeds) >= (3 if evidence.trained_components else 1),
            "Required unique experiment seeds are recorded.",
            "Trained experiments require at least three unique seeds.",
        ),
        _check(
            "hardware-runtime",
            all(
                _is_pinned(value)
                for value in (
                    evidence.hardware.operating_system,
                    evidence.hardware.processor,
                    evidence.hardware.accelerator,
                    evidence.hardware.runtime,
                    evidence.hardware.precision,
                )
            ),
            "Reference hardware and runtime are recorded.",
            "Reference hardware, accelerator, runtime, or precision is missing.",
        ),
        _check(
            "command-configuration",
            _command_safe(evidence.command_configuration),
            "Content-free command configuration is recorded.",
            "Command configuration is absent, duplicated, placeholder, or content-bearing.",
        ),
        _check(
            "scientific-artifacts",
            _artifacts_complete(evidence.evidence_artifacts),
            "Privacy-reviewed aggregate and per-example scientific artifacts are pinned.",
            "Complete privacy-reviewed scientific results and per-example outputs are absent.",
        ),
        _check(
            "statistical-evidence",
            _metrics_complete(evidence.metrics),
            "Metrics have denominators and comparisons have confidence intervals.",
            "Metrics are absent, lack denominators, or omit comparison confidence intervals.",
        ),
        _check(
            "failure-accounting",
            evidence.outcome_counts.total > 0,
            "All terminal outcomes have an explicit non-zero accounting denominator.",
            "No experiment outcome denominator is recorded.",
        ),
        _check(
            "claims",
            _claims_valid(evidence.claims, evidence.evidence_artifacts),
            "Claims have valid status, evidence links, and limitations.",
            "A claim is missing limitations or cites incomplete/non-scientific evidence.",
        ),
        _check(
            "limitations",
            bool(evidence.limitations) and all(_is_pinned(item) for item in evidence.limitations),
            "Generalization limitations are explicit.",
            "At least one concrete limitation is required.",
        ),
        _check(
            "preregistered-comparison",
            _is_pinned(evidence.primary_comparison) and _is_pinned(evidence.primary_metric),
            "Primary comparison and metric are recorded.",
            "Primary comparison or metric is missing.",
        ),
    )
    decision = evaluate_release_gates(
        PHASE1_RELEASE_GATES, {metric.name: metric.estimate for metric in evidence.metrics}
    )
    publication_ready = all(check.status is CheckStatus.PASS for check in checks)
    return PublicationAssessment(
        checks=checks,
        release_decision=decision,
        publication_ready=publication_ready,
        release_ready=publication_ready and decision.ready,
    )


def build_bundle(evidence: PublicationEvidence) -> PublicationBundle:
    return PublicationBundle(evidence=evidence, assessment=assess_publication(evidence))


def _status_label(value: bool) -> str:
    return "READY" if value else "BLOCKED"


def render_report(bundle: PublicationBundle) -> str:
    evidence = bundle.evidence
    assessment = bundle.assessment
    lines = [
        f"# SwitchSure research report: {evidence.artifact_id}",
        "",
        f"- Publication evidence: **{_status_label(assessment.publication_ready)}**",
        f"- Product release gates: **{_status_label(assessment.release_ready)}**",
        "- Passing these gates does not authorize autonomous high-stakes use.",
        "",
        "## Reproducibility identity",
        "",
        f"- Git commit: `{evidence.git_commit}`",
        f"- Environment lock: `{evidence.environment_lock_hash}`",
        f"- Normalization: `{evidence.normalization_version}`",
        f"- Seeds: `{', '.join(str(seed) for seed in evidence.seeds) or 'none'}`",
        f"- Primary comparison: {evidence.primary_comparison}",
        f"- Primary metric: `{evidence.primary_metric}`",
        "",
        "## Evidence completeness",
        "",
        "| Requirement | Status | Detail |",
        "|---|---|---|",
    ]
    lines.extend(
        f"| `{check.check_id}` | {check.status.value} | {check.detail} |"
        for check in assessment.checks
    )
    lines.extend(
        [
            "",
            "## Release gates",
            "",
            "| Gate | Status |",
            "|---|---|",
        ]
    )
    lines.extend(
        f"| `{result.gate_id}` | {result.status.value} |"
        for result in assessment.release_decision.gate_results
    )
    lines.extend(["", "## Scientific claims", ""])
    for claim in evidence.claims:
        lines.extend(
            [
                f"### {claim.claim_id}: {claim.status.value}",
                "",
                claim.statement,
                "",
                f"Limitation: {claim.limitation}",
                "",
            ]
        )
    lines.extend(["## Outcome accounting", ""])
    lines.extend(
        f"- {name}: {count}" for name, count in evidence.outcome_counts.as_mapping().items()
    )
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {item}" for item in evidence.limitations)
    return "\n".join(lines).rstrip() + "\n"


def render_model_card(bundle: PublicationBundle) -> str:
    evidence = bundle.evidence
    models = "\n".join(f"- `{item.name}` @ `{item.revision}`" for item in evidence.models)
    claims = "\n".join(
        f"- **{claim.status.value}** — {claim.statement}" for claim in evidence.claims
    )
    return (
        "# SwitchSure model card\n\n"
        f"Publication status: **{_status_label(bundle.assessment.publication_ready)}**. "
        "A blocked card is a template and must not be read as validated performance.\n\n"
        "## Model details\n\n"
        f"{models or '- No model revision supplied.'}\n\n"
        f"- Calibrator: `{evidence.calibrator.name}` @ `{evidence.calibrator.revision}`\n"
        f"- Policy: `{evidence.policy.name}` @ `{evidence.policy.revision}`\n"
        f"- Git commit: `{evidence.git_commit}`\n\n"
        "## Intended use\n\n"
        "Research and accessibility-assistance evaluation with explicit user review. "
        "Not authorized for autonomous high-stakes decisions.\n\n"
        "## Evaluation claims\n\n"
        f"{claims or '- No scientific claims declared.'}\n\n"
        "## Safety behavior\n\n"
        "Critical-entity surfaces must remain immutable, ambiguity must be shown to the user, "
        "and missing evidence must route to review or deferral.\n\n"
        "## Limitations\n\n" + "\n".join(f"- {item}" for item in evidence.limitations) + "\n"
    )


def render_data_card(bundle: PublicationBundle) -> str:
    lines = [
        "# SwitchSure data card",
        "",
        f"Publication status: **{_status_label(bundle.assessment.publication_ready)}**.",
        "",
    ]
    if not bundle.evidence.datasets:
        lines.extend(
            [
                "No approved scientific dataset is recorded. This card is an unfilled template,",
                "not evidence that Tamil-English validation has occurred.",
                "",
            ]
        )
    for dataset in bundle.evidence.datasets:
        lines.extend(
            [
                f"## {dataset.dataset_id} @ {dataset.version}",
                "",
                f"- Approval: **{dataset.approval_status.value}**",
                f"- Intended use: {dataset.intended_use}",
                f"- License: {dataset.license_id}",
                f"- Consent: {dataset.consent_status}",
                f"- Manifest: `{dataset.manifest_hash}`",
                "",
                "| Split | Digest | Examples | Speakers |",
                "|---|---|---:|---:|",
            ]
        )
        lines.extend(
            f"| {split.name} | `{split.digest}` | {split.example_count} | {split.speaker_count} |"
            for split in dataset.splits
        )
        lines.extend(["", "### Exclusions", ""])
        lines.extend(f"- {item}" for item in dataset.exclusions or ("None recorded.",))
        lines.extend(["", "### Known blind spots", ""])
        lines.extend(f"- {item}" for item in dataset.known_blind_spots or ("None recorded.",))
        lines.append("")
    lines.extend(
        [
            "## Privacy",
            "",
            "The publication bundle may contain counts, hashes, and opaque record keys only. It",
            "must not contain audio, transcripts, hypotheses, or critical-entity surface text.",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def _atomic_write(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8", newline="\n")
    temporary.replace(path)


def write_publication_bundle(output_directory: Path, bundle: PublicationBundle) -> None:
    """Write JSON authority, human report, cards, and content checksums atomically."""

    output_directory.mkdir(parents=True, exist_ok=True)
    rendered = {
        "publication.json": bundle.to_json(),
        "REPORT.md": render_report(bundle),
        "MODEL_CARD.md": render_model_card(bundle),
        "DATA_CARD.md": render_data_card(bundle),
    }
    for name, content in rendered.items():
        _atomic_write(output_directory / name, content)
    checksums = "".join(
        f"{hashlib.sha256(content.encode('utf-8')).hexdigest()}  {name}\n"
        for name, content in sorted(rendered.items())
    )
    _atomic_write(output_directory / "SHA256SUMS", checksums)


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _tuple_of(value: object, label: str) -> tuple[object, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    return tuple(value)


def publication_evidence_from_mapping(payload: Mapping[str, Any]) -> PublicationEvidence:
    """Parse a strict JSON-compatible publication manifest without accepting extra claims."""

    def revision(value: object) -> RevisionRecord:
        item = _mapping(value, "revision")
        return RevisionRecord(str(item.get("name", "")), str(item.get("revision", "")))

    datasets: list[DatasetRecord] = []
    for raw_dataset in _tuple_of(payload.get("datasets", []), "datasets"):
        item = _mapping(raw_dataset, "dataset")
        splits = tuple(
            SplitRecord(
                name=str(split.get("name", "")),
                digest=str(split.get("digest", "")),
                example_count=int(split.get("example_count", 0)),
                speaker_count=int(split.get("speaker_count", 0)),
            )
            for split in (
                _mapping(raw_split, "split")
                for raw_split in _tuple_of(item.get("splits", []), "splits")
            )
        )
        datasets.append(
            DatasetRecord(
                dataset_id=str(item.get("dataset_id", "")),
                version=str(item.get("version", "")),
                manifest_hash=str(item.get("manifest_hash", "")),
                approval_status=ApprovalStatus(str(item.get("approval_status", "unknown"))),
                license_id=str(item.get("license_id", "")),
                consent_status=str(item.get("consent_status", "")),
                intended_use=str(item.get("intended_use", "")),
                splits=splits,
                exclusions=tuple(str(value) for value in item.get("exclusions", [])),
                known_blind_spots=tuple(str(value) for value in item.get("known_blind_spots", [])),
            )
        )
    hardware = _mapping(payload.get("hardware", {}), "hardware")
    outcomes = _mapping(payload.get("outcome_counts", {}), "outcome_counts")
    metrics: list[NamedMetric] = []
    for raw_metric in _tuple_of(payload.get("metrics", []), "metrics"):
        item = _mapping(raw_metric, "metric")
        estimate = _mapping(item.get("estimate", {}), "metric estimate")
        metrics.append(
            NamedMetric(
                str(item.get("name", "")),
                MetricEstimate(
                    value=float(estimate["value"]),
                    lower=float(estimate["lower"]) if estimate.get("lower") is not None else None,
                    upper=float(estimate["upper"]) if estimate.get("upper") is not None else None,
                    denominator=int(estimate["denominator"])
                    if estimate.get("denominator") is not None
                    else None,
                ),
            )
        )
    return PublicationEvidence(
        artifact_id=str(payload.get("artifact_id", "")),
        generated_at_utc=str(payload.get("generated_at_utc", "")),
        git_commit=str(payload.get("git_commit", "")),
        repository_clean=bool(payload.get("repository_clean", False)),
        environment_lock_hash=str(payload.get("environment_lock_hash", "")),
        normalization_version=str(payload.get("normalization_version", "")),
        models=tuple(revision(value) for value in _tuple_of(payload.get("models", []), "models")),
        calibrator=revision(payload.get("calibrator", {})),
        policy=revision(payload.get("policy", {})),
        datasets=tuple(datasets),
        seeds=tuple(int(value) for value in payload.get("seeds", [])),
        trained_components=bool(payload.get("trained_components", False)),
        hardware=HardwareRecord(
            operating_system=str(hardware.get("operating_system", "")),
            processor=str(hardware.get("processor", "")),
            accelerator=str(hardware.get("accelerator", "")),
            runtime=str(hardware.get("runtime", "")),
            precision=str(hardware.get("precision", "")),
        ),
        command_configuration=tuple(
            CommandParameter(str(item.get("name", "")), str(item.get("value", "")))
            for item in (
                _mapping(value, "command parameter")
                for value in _tuple_of(
                    payload.get("command_configuration", []), "command_configuration"
                )
            )
        ),
        evidence_artifacts=tuple(
            EvidenceArtifact(
                artifact_id=str(item.get("artifact_id", "")),
                kind=str(item.get("kind", "")),
                digest=str(item.get("digest", "")),
                status=ArtifactStatus(str(item.get("status", "unrun"))),
                scientific=bool(item.get("scientific", False)),
                privacy_reviewed=bool(item.get("privacy_reviewed", False)),
            )
            for item in (
                _mapping(value, "evidence artifact")
                for value in _tuple_of(payload.get("evidence_artifacts", []), "evidence_artifacts")
            )
        ),
        metrics=tuple(metrics),
        outcome_counts=OutcomeCounts(
            success=int(outcomes.get("success", 0)),
            missing=int(outcomes.get("missing", 0)),
            timeout=int(outcomes.get("timeout", 0)),
            invalid_audio=int(outcomes.get("invalid_audio", 0)),
            decoder_failure=int(outcomes.get("decoder_failure", 0)),
            abstention=int(outcomes.get("abstention", 0)),
        ),
        claims=tuple(
            ScientificClaim(
                claim_id=str(item.get("claim_id", "")),
                statement=str(item.get("statement", "")),
                status=ClaimStatus(str(item.get("status", "unrun"))),
                evidence_artifact_ids=tuple(
                    str(value) for value in item.get("evidence_artifact_ids", [])
                ),
                limitation=str(item.get("limitation", "")),
            )
            for item in (
                _mapping(value, "claim") for value in _tuple_of(payload.get("claims", []), "claims")
            )
        ),
        limitations=tuple(str(value) for value in payload.get("limitations", [])),
        primary_comparison=str(payload.get("primary_comparison", "")),
        primary_metric=str(payload.get("primary_metric", "")),
    )


def load_publication_evidence(path: Path) -> PublicationEvidence:
    return publication_evidence_from_mapping(_mapping(json.loads(path.read_text("utf-8")), "root"))
