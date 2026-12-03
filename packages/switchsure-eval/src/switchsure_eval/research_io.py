"""Strict, surface-text-free input loaders for scientific runners."""

from __future__ import annotations

import json
import tomllib
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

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


def _mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def _optional_text(value: object, name: str) -> str | None:
    if value is None:
        return None
    return _text(value, name)


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _optional_boolean(value: object, name: str) -> bool | None:
    if value is None:
        return None
    return _boolean(value, name)


def load_dataset_manifest(path: Path) -> DatasetManifest:
    """Load the canonical JSON manifest without weakening domain validation."""

    root = _mapping(json.loads(path.read_text(encoding="utf-8")), "manifest")
    raw_sources = root.get("sources")
    if not isinstance(raw_sources, list):
        raise ValueError("manifest sources must be a list")
    sources: list[DatasetSource] = []
    for raw in raw_sources:
        item = _mapping(raw, "dataset source")
        sources.append(
            DatasetSource(
                dataset_id=_text(item.get("dataset_id"), "dataset_id"),
                title=_text(item.get("title"), "title"),
                version=_text(item.get("version"), "version"),
                source_uri=_text(item.get("source_uri"), "source_uri"),
                provenance=_text(item.get("provenance"), "provenance"),
                license_status=EvidenceStatus(_text(item.get("license_status"), "license_status")),
                consent_status=EvidenceStatus(_text(item.get("consent_status"), "consent_status")),
                license_expression=_optional_text(
                    item.get("license_expression"), "license_expression"
                ),
                consent_statement=_optional_text(
                    item.get("consent_statement"), "consent_statement"
                ),
            )
        )

    raw_records = root.get("records")
    if not isinstance(raw_records, list):
        raise ValueError("manifest records must be a list")
    records: list[DataRecord] = []
    for raw in raw_records:
        item = _mapping(raw, "data record")
        languages = item.get("languages")
        metadata = _mapping(item.get("metadata", {}), "record metadata")
        if not isinstance(languages, list) or not all(
            isinstance(value, str) for value in languages
        ):
            raise ValueError("record languages must be a list of strings")
        records.append(
            DataRecord(
                record_id=_text(item.get("record_id"), "record_id"),
                dataset_id=_text(item.get("dataset_id"), "dataset_id"),
                audio_path=_text(item.get("audio_path"), "audio_path"),
                audio_sha256=_text(item.get("audio_sha256"), "audio_sha256"),
                split=DataSplit(_text(item.get("split"), "split")),
                speaker_id=_text(item.get("speaker_id"), "speaker_id"),
                session_id=_text(item.get("session_id"), "session_id"),
                duration_ms=int(item.get("duration_ms", 0)),
                languages=tuple(languages),
                transcript_path=_optional_text(item.get("transcript_path"), "transcript_path"),
                metadata=tuple(
                    sorted(
                        (
                            _text(key, "metadata key"),
                            _text(value, "metadata value"),
                        )
                        for key, value in metadata.items()
                    )
                ),
            )
        )
    return DatasetManifest(
        manifest_id=_text(root.get("manifest_id"), "manifest_id"),
        schema_version=_text(root.get("schema_version"), "schema_version"),
        normalization_version=_text(root.get("normalization_version"), "normalization_version"),
        sources=tuple(sources),
        records=tuple(records),
    )


def load_dataset_approvals(path: Path) -> tuple[DatasetApproval, ...]:
    """Load exact-version, use-scoped approvals from the TOML registry."""

    root = _mapping(tomllib.loads(path.read_text(encoding="utf-8")), "approval registry")
    raw_datasets = root.get("dataset")
    if not isinstance(raw_datasets, list):
        raise ValueError("approval registry dataset must be a list")
    approvals: list[DatasetApproval] = []
    for raw in raw_datasets:
        item = _mapping(raw, "dataset approval")
        evidence = item.get("evidence")
        permitted_uses = item.get("permitted_uses")
        conditions = item.get("conditions", [])
        if not isinstance(evidence, list) or not all(isinstance(value, str) for value in evidence):
            raise ValueError("dataset approval evidence must be a list of strings")
        if not isinstance(permitted_uses, list) or not all(
            isinstance(value, str) for value in permitted_uses
        ):
            raise ValueError("dataset approval permitted_uses must be a list of strings")
        if not isinstance(conditions, list) or not all(
            isinstance(value, str) for value in conditions
        ):
            raise ValueError("dataset approval conditions must be a list of strings")
        reviewed_on = item.get("reviewed_on", root.get("reviewed_on"))
        approvals.append(
            DatasetApproval(
                dataset_id=_text(item.get("id"), "dataset approval id"),
                version=_text(item.get("version"), "dataset approval version"),
                reviewed_on=date.fromisoformat(_text(reviewed_on, "reviewed_on")),
                evidence_uris=tuple(evidence),
                decision=ApprovalDecision(_text(item.get("decision"), "decision")),
                permitted_uses=frozenset(DatasetUse(value) for value in permitted_uses),
                conditions=tuple(conditions),
                rationale=_text(item.get("rationale"), "rationale"),
            )
        )
    return tuple(approvals)


def load_boundary_observations(path: Path) -> tuple[BoundaryObservation, ...]:
    """Load JSONL token evidence while rejecting transcript-like surface fields.

    Each line is one observation. Keeping this format separate from the dataset
    manifest prevents reference or hypothesis text from entering Phase 2's
    numeric evidence artifact.
    """

    observations: list[BoundaryObservation] = []
    forbidden = {"text", "transcript", "reference", "hypothesis", "surface", "token"}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            raise ValueError(f"boundary observations line {line_number} cannot be blank")
        item = _mapping(json.loads(line), f"boundary observations line {line_number}")
        present_forbidden = sorted(forbidden & set(item))
        if present_forbidden:
            raise ValueError(
                "boundary observations cannot contain surface-text fields: "
                + ", ".join(present_forbidden)
            )
        observations.append(
            BoundaryObservation(
                example_id=_text(item.get("example_id"), "example_id"),
                record_id=_text(item.get("record_id"), "record_id"),
                speaker_id=_text(item.get("speaker_id"), "speaker_id"),
                session_id=_text(item.get("session_id"), "session_id"),
                split=DataSplit(_text(item.get("split"), "split")),
                token_index=int(item.get("token_index", -1)),
                language=_text(item.get("language"), "language"),
                acoustic_band=_text(item.get("acoustic_band"), "acoustic_band"),
                token_length=int(item.get("token_length", 0)),
                is_entity=_boolean(item.get("is_entity"), "is_entity"),
                monolingual_control_eligible=_boolean(
                    item.get("monolingual_control_eligible"),
                    "monolingual_control_eligible",
                ),
                nearest_boundary_distance_tokens=int(
                    item.get("nearest_boundary_distance_tokens", -1)
                ),
                decoder_error_evidence=float(item.get("decoder_error_evidence", float("nan"))),
                lid_entropy=float(item.get("lid_entropy", float("nan"))),
                language_transition_evidence=float(
                    item.get("language_transition_evidence", float("nan"))
                ),
                timestamp_gap_ms=float(item.get("timestamp_gap_ms", float("nan"))),
                hypothesis_disagreement=float(item.get("hypothesis_disagreement", float("nan"))),
                target_is_boundary=_optional_boolean(
                    item.get("target_is_boundary"), "target_is_boundary"
                ),
                target_is_error=_optional_boolean(item.get("target_is_error"), "target_is_error"),
            )
        )
    if not observations:
        raise ValueError("boundary observations cannot be empty")
    return tuple(observations)
