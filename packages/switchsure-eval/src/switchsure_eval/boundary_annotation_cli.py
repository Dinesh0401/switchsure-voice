"""Validate a human acoustic Tamil-English annotation handoff."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .boundary_annotation import (
    validate_boundary_annotation_files,
    write_boundary_annotation_summary,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--observations", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reviewer-a", type=Path, help="primary review of every token")
    parser.add_argument("--reviewer-b", type=Path, help="independent agreement review")
    parser.add_argument("--adjudication", type=Path, help="third review of every disagreement")
    parser.add_argument("--agreement-sample", type=Path, help="frozen double-coded token subset")
    parser.add_argument("--schema-only", action="store_true", help="validate input structure only")
    parser.add_argument(
        "--allow-locked-test",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="only use after the preregistered final test annotation authorization",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    sheets = (args.reviewer_a, args.reviewer_b, args.adjudication, args.agreement_sample)
    if args.schema_only and any(sheets):
        print("choose either schema validation or review scoring", file=sys.stderr)
        return 2
    input_paths = (args.manifest, args.observations, *sheets)
    if any(path is not None and path.resolve() == args.output.resolve() for path in input_paths):
        print("the output path must be distinct from every input", file=sys.stderr)
        return 2
    try:
        summary = validate_boundary_annotation_files(
            args.manifest.resolve(),
            args.observations.resolve(),
            allow_locked_test=args.allow_locked_test,
            reviewer_a_path=args.reviewer_a,
            reviewer_b_path=args.reviewer_b,
            adjudication_path=args.adjudication,
            agreement_sample_path=args.agreement_sample,
            require_review=not args.schema_only,
        )
        write_boundary_annotation_summary(args.output.resolve(), summary)
    except OSError:
        print("unable to write boundary annotation evidence", file=sys.stderr)
        return 2
    print(summary.to_json(), end="")
    return 0 if summary.status in ("ready", "schema_valid") else 3


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
