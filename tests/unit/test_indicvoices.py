from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest
from switchsure_eval.indicvoices import (
    IndicVoicesAuditError,
    SplitRatios,
    build_fidelity_review_pack,
    build_indicvoices_artifact,
    derive_session_id,
    lexical_english_annotations,
    materialize_indicvoices_dataset,
)
from switchsure_eval.indicvoices_cli import main
from switchsure_eval.research_io import load_dataset_manifest
from switchsure_ml.dataset_manifest import DataSplit


def _row(
    session: str,
    chunk: int,
    speaker: str,
    *,
    audio: bytes | None = None,
    duration: float = 1.25,
    normalized: str = "தமிழ் [hello]",
    text: str = "தமிழ் hello",
) -> dict[str, object]:
    return {
        "audio": audio if audio is not None else f"audio-{session}-{chunk}".encode(),
        "duration": duration,
        "language": "ta",
        "path": f"{session}_chunk_{chunk}.flac",
        "scenario": "Conversation",
        "speaker": speaker,
        "normalized": normalized,
        "text": text,
    }


def _write_shard(path: Path, rows: list[dict[str, object]]) -> Path:
    audio = pa.StructArray.from_arrays(
        [
            pa.array([row["audio"] for row in rows], type=pa.binary()),
            pa.array([row["path"] for row in rows], type=pa.string()),
        ],
        names=["bytes", "path"],
    )
    table = pa.table(
        {
            "audio_filepath": audio,
            "duration": pa.array([row["duration"] for row in rows], type=pa.float64()),
            "lang": pa.array([row["language"] for row in rows], type=pa.string()),
            "scenario": pa.array([row["scenario"] for row in rows], type=pa.string()),
            "speaker_id": pa.array([row["speaker"] for row in rows], type=pa.string()),
            "unsanitized_normalized": pa.array(
                [row["normalized"] for row in rows], type=pa.string()
            ),
            "text": pa.array([row["text"] for row in rows], type=pa.string()),
        }
    )
    pq.write_table(table, path)
    return path


def _eligible_rows() -> list[dict[str, object]]:
    return [
        _row("private-session-a", 1, "private-speaker-a"),
        _row("private-session-a", 2, "private-speaker-b"),
        _row("private-session-b", 1, "private-speaker-c"),
        _row("private-session-c", 1, "private-speaker-d"),
        _row("private-session-d", 1, "private-speaker-e"),
        _row("private-session-e", 1, "private-speaker-f"),
    ]


@pytest.mark.parametrize(
    "path",
    [
        "session.flac",
        "session_chunk_0.flac",
        "session_chunk_x.flac",
        "../session_chunk_1.flac",
        "/session_chunk_1.flac",
        "folder\\session_chunk_1.flac",
    ],
)
def test_derive_session_id_fails_closed_for_malformed_paths(path: str) -> None:
    with pytest.raises(IndicVoicesAuditError):
        derive_session_id(path)


def test_derive_session_id_preserves_relative_base() -> None:
    assert derive_session_id("folder/session-42_chunk_17.flac") == "folder/session-42"


def test_artifact_is_deterministic_private_and_leakage_safe(tmp_path: Path) -> None:
    shard = _write_shard(tmp_path / "valid-00000.parquet", _eligible_rows())

    first = build_indicvoices_artifact([shard], dataset_revision="revision-abc", seed=41)
    second = build_indicvoices_artifact([shard], dataset_revision="revision-abc", seed=41)

    assert first == second
    assert first["audit"] == {
        "component_count": 5,
        "duration_ms": 7500,
        "language_counts": {"ta": 6},
        "record_count": 6,
        "scenario_counts": {"Conversation": 6},
        "session_count": 5,
        "speaker_count": 6,
        "status": "passed",
    }
    partitions = cast(dict[str, dict[str, Any]], first["partitions"])
    assert all(partitions[name]["record_count"] > 0 for name in partitions)

    records = cast(list[dict[str, Any]], first["records"])
    by_row = {record["source_row_index"]: record for record in records}
    assert by_row[0]["split"] == by_row[1]["split"]
    assert by_row[0]["session_key"] == by_row[1]["session_key"]

    for identity in ("speaker_key", "session_key"):
        memberships: dict[str, set[str]] = {}
        for record in records:
            memberships.setdefault(record[identity], set()).add(record["split"])
        assert all(len(splits) == 1 for splits in memberships.values())

    serialized = json.dumps(first)
    assert "private-speaker" not in serialized
    assert "private-session" not in serialized
    assert "audio-private" not in serialized
    assert first["privacy"] == {
        "contains_audio_bytes": False,
        "contains_audio_paths": False,
        "contains_raw_speaker_or_session_ids": False,
        "contains_transcripts": False,
        "identifier_scheme": "salted-sha256",
    }
    artifact_sha256 = first["artifact_sha256"]
    assert isinstance(artifact_sha256, str)
    assert len(artifact_sha256) == 64


def test_audio_change_updates_evidence_hashes(tmp_path: Path) -> None:
    first_shard = _write_shard(tmp_path / "first.parquet", _eligible_rows())
    first = build_indicvoices_artifact([first_shard], dataset_revision="revision-abc")
    rows = _eligible_rows()
    rows[0] = _row("private-session-a", 1, "private-speaker-a", audio=b"changed")
    second_shard = _write_shard(tmp_path / "second.parquet", rows)
    second = build_indicvoices_artifact([second_shard], dataset_revision="revision-abc")

    assert first["artifact_sha256"] != second["artifact_sha256"]
    first_shards = cast(list[dict[str, Any]], first["shards"])
    second_shards = cast(list[dict[str, Any]], second["shards"])
    assert first_shards[0]["sha256"] != second_shards[0]["sha256"]


def test_lexical_filter_uses_exact_official_noise_ontology(tmp_path: Path) -> None:
    assert lexical_english_annotations("[TV] [talking] [hello] [Sniffle]") == ("hello",)
    # Upstream matching is case-sensitive: this is not the official ``TV`` tag.
    assert lexical_english_annotations("[tv]") == ("tv",)
    rows = _eligible_rows()
    rows[0]["normalized"] = "தமிழ் [noise] [music]"
    shard = _write_shard(tmp_path / "filtered.parquet", rows)

    artifact = build_indicvoices_artifact(
        [shard],
        dataset_revision="revision-abc",
        lexical_english_only=True,
    )

    audit = cast(dict[str, Any], artifact["audit"])
    selection = cast(dict[str, Any], artifact["selection"])
    artifact_records = cast(list[dict[str, Any]], artifact["records"])
    assert audit["record_count"] == 5
    assert selection["lexical_english_only"] is True
    assert all(record["source_row_index"] != 0 for record in artifact_records)


def test_materialization_writes_private_references_and_canonical_manifest(
    tmp_path: Path,
) -> None:
    rows = _eligible_rows()
    rows[0]["normalized"] = "தமிழ் [noise]"
    rows[1]["normalized"] = "தமிழ் [hello] [music] [order]"
    rows[1]["text"] = "தூய உரை"
    shard = _write_shard(tmp_path / "source.parquet", rows)
    data_root = tmp_path / "materialized"

    artifact, payload = materialize_indicvoices_dataset(
        [shard],
        dataset_revision="c96f9088f138cf89d419da7e8e643e1f05c00a87",
        output_root=data_root,
        lexical_english_only=True,
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    manifest = load_dataset_manifest(manifest_path)
    manifest.validate(require_governance_approval=True)

    assert manifest.sources[0].dataset_id == "ai4bharat-indicvoices-tamil"
    assert manifest.sources[0].version == "c96f9088f138cf89d419da7e8e643e1f05c00a87"
    materialized_audit = cast(dict[str, Any], artifact["audit"])
    assert len(manifest.records) == materialized_audit["record_count"] == 5
    assert {record.split.value for record in manifest.records} == {
        "train",
        "calibration",
        "validation",
        "test",
    }
    for record in manifest.records:
        assert record.audio_path.startswith("audio/")
        transcript_path = record.transcript_path
        assert transcript_path is not None
        assert (data_root / record.audio_path).read_bytes()
        reference = json.loads((data_root / transcript_path).read_text(encoding="utf-8"))
        assert isinstance(reference["transcript"], str)
    selected = next(
        record
        for record in manifest.records
        if record.transcript_path is not None
        and json.loads((data_root / record.transcript_path).read_text(encoding="utf-8"))[
            "transcript"
        ]
        == "தூய உரை"
    )
    selected_transcript_path = selected.transcript_path
    assert selected_transcript_path is not None
    private_reference = json.loads(
        (data_root / selected_transcript_path).read_text(encoding="utf-8")
    )
    assert private_reference["english_annotations"] == ["hello", "order"]
    public_json = json.dumps(payload, ensure_ascii=False)
    assert "தூய உரை" not in public_json
    assert "hello" not in public_json
    assert "order" not in public_json


def test_fidelity_review_pack_is_local_hash_checked_and_not_locked_test(tmp_path: Path) -> None:
    shard = _write_shard(tmp_path / "source.parquet", _eligible_rows())
    data_root = tmp_path / "materialized"
    _, payload = materialize_indicvoices_dataset(
        [shard],
        dataset_revision="c96f9088f138cf89d419da7e8e643e1f05c00a87",
        output_root=data_root,
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    manifest = load_dataset_manifest(manifest_path)

    pack = build_fidelity_review_pack(manifest, data_root, sample_size=1, seed=11)
    items = cast(list[dict[str, Any]], pack["items"])
    assert len(items) == 1
    assert pack["privacy"] == {
        "contains_audio_bytes": False,
        "contains_transcripts": False,
        "contains_unsanitized_fields": False,
    }
    assert all('"transcript":' not in json.dumps(item) for item in items)

    with pytest.raises(IndicVoicesAuditError, match="locked test"):
        build_fidelity_review_pack(manifest, data_root, split=DataSplit.TEST)


@pytest.mark.parametrize(
    ("row_change", "message"),
    [
        ({"path": "bad.flac"}, "does not match"),
        ({"speaker": ""}, "speaker_id"),
        ({"audio": b""}, "audio bytes"),
        ({"duration": 0.0}, "greater than zero"),
    ],
)
def test_invalid_rows_block_the_entire_audit(
    tmp_path: Path, row_change: dict[str, object], message: str
) -> None:
    rows = _eligible_rows()
    rows[0].update(row_change)
    shard = _write_shard(tmp_path / "invalid.parquet", rows)

    with pytest.raises(IndicVoicesAuditError, match=message):
        build_indicvoices_artifact([shard], dataset_revision="revision-abc")


def test_four_way_split_requires_four_disconnected_components(tmp_path: Path) -> None:
    shard = _write_shard(
        tmp_path / "small.parquet",
        [_row("a", 1, "speaker-a"), _row("b", 1, "speaker-b")],
    )
    with pytest.raises(IndicVoicesAuditError, match="at least four disconnected"):
        build_indicvoices_artifact([shard], dataset_revision="revision-abc")


@pytest.mark.parametrize(
    "ratios",
    [
        (0.7, 0.1, 0.1, 0.2),
        (0.7, 0.1, 0.2, 0.0),
        (float("nan"), 0.1, 0.1, 0.1),
    ],
)
def test_split_ratios_are_strict(ratios: tuple[float, float, float, float]) -> None:
    with pytest.raises(ValueError):
        SplitRatios(*ratios)


def test_cli_writes_only_after_a_successful_audit(tmp_path: Path, capsys: Any) -> None:
    output = tmp_path / "artifact.json"
    invalid = _write_shard(tmp_path / "invalid.parquet", [_row("bad", 1, "speaker")])
    assert (
        main(
            [
                "--shard",
                str(invalid),
                "--dataset-revision",
                "revision-abc",
                "--output",
                str(output),
            ]
        )
        == 2
    )
    assert not output.exists()
    assert "audit blocked" in capsys.readouterr().err

    valid = _write_shard(tmp_path / "valid.parquet", _eligible_rows())
    assert (
        main(
            [
                "--shard",
                str(valid),
                "--dataset-revision",
                "revision-abc",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert json.loads(output.read_text(encoding="utf-8"))["audit"]["status"] == "passed"


def test_cli_materialization_writes_loadable_manifest(tmp_path: Path) -> None:
    shard = _write_shard(tmp_path / "valid.parquet", _eligible_rows())
    audit = tmp_path / "audit.json"
    manifest = tmp_path / "manifest.json"
    data_root = tmp_path / "data"

    assert (
        main(
            [
                "--shard",
                str(shard),
                "--dataset-revision",
                "c96f9088f138cf89d419da7e8e643e1f05c00a87",
                "--output",
                str(audit),
                "--lexical-english-only",
                "--materialize-root",
                str(data_root),
                "--manifest-output",
                str(manifest),
            ]
        )
        == 0
    )
    loaded = load_dataset_manifest(manifest)
    loaded.validate(require_governance_approval=True)
    assert len(loaded.records) == 6
    selection = json.loads(audit.read_text(encoding="utf-8"))["selection"]
    assert selection["lexical_english_only"] is True
    assert len(selection["noise_tag_ontology_sha256"]) == 64
    assert selection["noise_tag_ontology_source"].endswith("utils_dataset_clean.py")
    assert selection["rule"] == (
        "unsanitized_normalized contains at least one bracket annotation not in the "
        "case-sensitive noise_tags ontology from utils_dataset_clean.py"
    )
