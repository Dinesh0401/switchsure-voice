"""Command-line entry point for fail-closed SwitchSure publication bundles."""

from __future__ import annotations

import argparse
from pathlib import Path

from .publication import build_bundle, load_publication_evidence, write_publication_bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--require-ready",
        action="store_true",
        help="return a non-zero status unless publication and release gates are ready",
    )
    args = parser.parse_args(argv)
    bundle = build_bundle(load_publication_evidence(args.manifest.resolve()))
    write_publication_bundle(args.output.resolve(), bundle)
    if args.require_ready and not bundle.assessment.release_ready:
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
