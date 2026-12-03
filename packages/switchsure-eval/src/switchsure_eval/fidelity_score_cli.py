"""Score two completed fidelity-review sheets without exposing transcript content."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .fidelity_review import FidelityReviewError, score_fidelity_review, write_fidelity_review_score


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
        score = score_fidelity_review(
            args.pack.resolve(),
            args.reviewer_a.resolve(),
            args.reviewer_b.resolve(),
            privacy_consent_clear=args.privacy_consent_clear,
        )
        write_fidelity_review_score(args.output.resolve(), score)
    except (FidelityReviewError, OSError) as error:
        print(f"fidelity review blocked: {error}", file=sys.stderr)
        return 2
    return 0 if score.status == "pass" else 3


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
