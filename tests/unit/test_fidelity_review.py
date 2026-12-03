"""Tests for fail-closed human fidelity-review scoring."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pytest
from switchsure_eval.fidelity_review import (
    FidelityReviewError,
    score_fidelity_review,
)
from switchsure_eval.fidelity_score_cli import main


def _pack(path: Path, count: int = 48, *, split: str = "validation") -> Path:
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
        "sample": {"seed": 20261203, "split": split},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _sheet(
    path: Path,
    *,
    reviewer: str,
    audio_no_at: int | None = None,
    english: str = "yes",
    topology: str | None = None,
    indices: range = range(48),
) -> Path:
    if topology is None:
        topology = "intra_sentential" if english == "yes" else "none"
    rows = []
    for index in indices:
        rows.append(
            {
                "record_id": f"record-{index}",
                "reviewer_id": reviewer,
                "audio_usable": "no" if index == audio_no_at else "yes",
                "transcript_faithful": "yes",
                "english_acoustic_realized": english,
                "switch_topology": topology,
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
    assert score.sample_size == 48
    assert score.confirmed_switch_count == 48
    assert score.audio_usable_rate == 1.0
    assert score.kappa_audio_usable is None
    assert score.kappa_english_acoustic_realized is None
    assert set(score.input_hashes) == {"pack", "reviewer_a", "reviewer_b"}


@pytest.mark.parametrize(("english", "topology"), [("no", "none"), ("yes", "ambiguous")])
def test_fidelity_score_requires_confirmed_switch(
    tmp_path: Path, english: str, topology: str
) -> None:
    pack = _pack(tmp_path / "pack.json")
    reviewer_a = _sheet(tmp_path / "a.jsonl", reviewer="a", english=english, topology=topology)
    reviewer_b = _sheet(tmp_path / "b.jsonl", reviewer="b", english=english, topology=topology)

    score = score_fidelity_review(pack, reviewer_a, reviewer_b, privacy_consent_clear=True)

    assert score.status == "blocked"
    assert score.confirmed_switch_count == 0
    assert "no_confirmed_switch_in_usable_faithful_audio" in score.issues
    if english == "no":
        assert "kappa_english_acoustic_realized_undefined_without_unanimous_yes" in score.issues


@pytest.mark.parametrize(("count", "split"), [(47, "validation"), (48, "test")])
def test_fidelity_score_requires_registered_pack(tmp_path: Path, count: int, split: str) -> None:
    pack = _pack(tmp_path / "pack.json", count, split=split)
    reviewer_a = _sheet(tmp_path / "a.jsonl", reviewer="a")
    reviewer_b = _sheet(tmp_path / "b.jsonl", reviewer="b")

    with pytest.raises(FidelityReviewError, match="registered 48-item validation"):
        score_fidelity_review(pack, reviewer_a, reviewer_b, privacy_consent_clear=True)


def test_fidelity_score_rejects_adjudication_by_either_reviewer(tmp_path: Path) -> None:
    pack = _pack(tmp_path / "pack.json")
    reviewer_a = _sheet(tmp_path / "a.jsonl", reviewer="a")
    reviewer_b = _sheet(tmp_path / "b.jsonl", reviewer="b", audio_no_at=0)
    path = tmp_path / "pack-adjudication.jsonl"
    _sheet(path, reviewer=" A ", indices=range(1))

    with pytest.raises(FidelityReviewError, match="independent third reviewer"):
        score_fidelity_review(pack, reviewer_a, reviewer_b, privacy_consent_clear=True)

    _sheet(path, reviewer="c", indices=range(1))
    score = score_fidelity_review(pack, reviewer_a, reviewer_b, privacy_consent_clear=True)

    assert score.confirmed_switch_count == 48
    assert score.disagreement_count == 1
    assert score.kappa_audio_usable == 0.0
    assert score.status == "blocked"
    assert "adjudication" in score.input_hashes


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


def test_fidelity_cli_writes_auditable_blocked_score(tmp_path: Path) -> None:
    pack = _pack(tmp_path / "pack.json")
    reviewer_a = _sheet(tmp_path / "a.jsonl", reviewer="a", english="no")
    reviewer_b = _sheet(tmp_path / "b.jsonl", reviewer="b", english="no")
    output = tmp_path / "private" / "score.json"
    args = [
        "--pack",
        str(pack),
        "--reviewer-a",
        str(reviewer_a),
        "--reviewer-b",
        str(reviewer_b),
        "--output",
        str(output),
        "--privacy-consent-clear",
    ]

    assert main(args) == 3
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["status"] == "blocked"
    assert result["confirmed_switch_count"] == 0
    assert result["input_hashes"]["pack"] == "sha256:" + sha256(pack.read_bytes()).hexdigest()
    assert "record-0" not in output.read_text(encoding="utf-8")


def test_fidelity_cli_handles_malformed_sheet(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pack = _pack(tmp_path / "pack.json")
    reviewer_a = _sheet(tmp_path / "a.jsonl", reviewer="a", english="no", topology="tag")
    reviewer_b = _sheet(tmp_path / "b.jsonl", reviewer="b")
    output = tmp_path / "score.json"
    args = [
        "--pack",
        str(pack),
        "--reviewer-a",
        str(reviewer_a),
        "--reviewer-b",
        str(reviewer_b),
        "--output",
        str(output),
    ]

    assert main(args) == 2
    assert "without confirmed spoken English" in capsys.readouterr().err
    assert not output.exists()
