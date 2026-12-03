"""Validate a human acoustic Tamil-English annotation handoff."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .boundary_annotation import (
    BoundaryAnnotationError,
    validate_boundary_annotation_files,
    write_boundary_annotation_summary,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--observations", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--allow-locked-test",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="only use after the preregistered final test annotation authorization",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        summary = validate_boundary_annotation_files(
            args.manifest.resolve(),
            args.observations.resolve(),
            allow_locked_test=args.allow_locked_test,
        )
        write_boundary_annotation_summary(args.output.resolve(), summary)
    except (BoundaryAnnotationError, OSError) as error:
        print(f"boundary annotation handoff blocked: {error}", file=sys.stderr)
        return 2
    print(summary.to_json(), end="")
    return 0 if summary.status == "ready" else 3


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
