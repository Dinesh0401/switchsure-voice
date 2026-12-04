"""Score two completed fidelity-review sheets without exposing transcript content."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .fidelity_review import (
    FidelityReviewError,
    FidelityReviewScore,
    score_fidelity_review,
    write_fidelity_review_score,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--reviewer-a", required=True, type=Path)
    parser.add_argument("--reviewer-b", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--privacy-consent-clear",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="set only after a human reviewer confirms no privacy/consent concern",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        pack = args.pack.resolve()
        reviewer_a = args.reviewer_a.resolve()
        reviewer_b = args.reviewer_b.resolve()
        output = args.output.resolve()
        if output in {
            pack,
            reviewer_a,
            reviewer_b,
            pack.with_name(f"{pack.stem}-adjudication.jsonl"),
        }:
            print("the score output must be distinct from the review inputs", file=sys.stderr)
            return 2
        try:
            score = score_fidelity_review(
                pack, reviewer_a, reviewer_b, privacy_consent_clear=args.privacy_consent_clear
            )
        except FidelityReviewError as error:
            score = FidelityReviewScore(status="blocked", issues=error.issues)
            print(f"fidelity review blocked: {error}", file=sys.stderr)
        write_fidelity_review_score(output, score)
    except (OSError, RuntimeError):
        print("fidelity score output unavailable", file=sys.stderr)
        return 2
    if score.sample_size is None:
        return 2
    return 0 if score.status == "pass" else 3


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
