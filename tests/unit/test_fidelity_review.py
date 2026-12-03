"""Tests for fail-closed human fidelity-review scoring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from switchsure_eval.fidelity_review import (
    FidelityReviewError,
    score_fidelity_review,
)


def _pack(path: Path, count: int = 20) -> Path:
    payload = {
        "dataset_manifest_hash": "sha256:" + "a" * 64,
        "generator": "test",
        "items": [
            {
                "record_id": f"record-{index}",
                "review": {
                    "audio_usable": None,
                    "english_acoustic_realized": None,
                    "notes": None,
                    "reviewer_id": None,
                    "switch_topology": None,
                    "transcript_faithful": None,
                },
            }
            for index in range(count)
        ],
        "privacy": {
            "contains_audio_bytes": False,
            "contains_transcripts": False,
            "contains_unsanitized_fields": False,
        },
        "review_schema_version": "1.0.0",
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _sheet(path: Path, *, reviewer: str, audio_no_at: int | None = None) -> Path:
    rows = []
    for index in range(20):
        rows.append(
            {
                "record_id": f"record-{index}",
                "reviewer_id": reviewer,
                "audio_usable": "no" if index == audio_no_at else "yes",
                "transcript_faithful": "yes",
                "english_acoustic_realized": "yes",
                "switch_topology": "intra_sentential",
                "notes": None,
            }
        )
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_fidelity_score_passes_declared_thresholds(tmp_path: Path) -> None:
    pack = _pack(tmp_path / "pack.json")
    reviewer_a = _sheet(tmp_path / "a.jsonl", reviewer="a")
    reviewer_b = _sheet(tmp_path / "b.jsonl", reviewer="b")

    score = score_fidelity_review(
        pack,
        reviewer_a,
        reviewer_b,
        privacy_consent_clear=True,
    )

    assert score.status == "pass"
    assert score.sample_size == 20
    assert score.audio_usable_rate == 1.0
    assert score.kappa_audio_usable == 1.0
    assert score.kappa_english_acoustic_realized == 1.0


def test_fidelity_score_requires_adjudication_for_disagreement(tmp_path: Path) -> None:
    pack = _pack(tmp_path / "pack.json")
    reviewer_a = _sheet(tmp_path / "a.jsonl", reviewer="a")
    reviewer_b = _sheet(tmp_path / "b.jsonl", reviewer="b", audio_no_at=0)

    with pytest.raises(FidelityReviewError, match="adjudication"):
        score_fidelity_review(pack, reviewer_a, reviewer_b, privacy_consent_clear=True)


def test_fidelity_score_rejects_surface_fields(tmp_path: Path) -> None:
    pack = _pack(tmp_path / "pack.json")
    reviewer_a = _sheet(tmp_path / "a.jsonl", reviewer="a")
    reviewer_b = _sheet(tmp_path / "b.jsonl", reviewer="b")
    payload = json.loads(reviewer_a.read_text(encoding="utf-8").splitlines()[0])
    payload["transcript"] = "must not be present"
    reviewer_a.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    with pytest.raises(FidelityReviewError, match="forbidden fields"):
        score_fidelity_review(pack, reviewer_a, reviewer_b, privacy_consent_clear=True)


def test_fidelity_score_is_blocked_without_privacy_clearance(tmp_path: Path) -> None:
    pack = _pack(tmp_path / "pack.json")
    reviewer_a = _sheet(tmp_path / "a.jsonl", reviewer="a")
    reviewer_b = _sheet(tmp_path / "b.jsonl", reviewer="b")

    score = score_fidelity_review(
        pack,
        reviewer_a,
        reviewer_b,
        privacy_consent_clear=False,
    )

    assert score.status == "blocked"
    assert "privacy_or_consent_review_not_cleared" in score.issues
