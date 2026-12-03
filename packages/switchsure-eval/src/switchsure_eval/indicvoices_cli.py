"""Audit pinned IndicVoices Tamil Parquet and create leakage-safe experiment splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .indicvoices import (
    IndicVoicesAuditError,
    SplitRatios,
    build_indicvoices_artifact,
    materialize_indicvoices_dataset,
    write_indicvoices_artifact,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", action="append", required=True, type=Path)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--calibration-ratio", type=float, default=0.1)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--lexical-english-only", action="store_true")
    parser.add_argument("--materialize-root", type=Path)
    parser.add_argument("--manifest-output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        ratios = SplitRatios(
            args.train_ratio,
            args.calibration_ratio,
            args.validation_ratio,
            args.test_ratio,
        )
        if (args.materialize_root is None) != (args.manifest_output is None):
            raise ValueError("--materialize-root and --manifest-output must be provided together")
        if args.materialize_root is None:
            artifact = build_indicvoices_artifact(
                args.shard,
                dataset_revision=args.dataset_revision,
                ratios=ratios,
                seed=args.seed,
                lexical_english_only=args.lexical_english_only,
            )
        else:
            artifact, manifest = materialize_indicvoices_dataset(
                args.shard,
                dataset_revision=args.dataset_revision,
                output_root=args.materialize_root,
                ratios=ratios,
                seed=args.seed,
                lexical_english_only=args.lexical_english_only,
            )
            write_indicvoices_artifact(args.manifest_output.resolve(), manifest)
        write_indicvoices_artifact(args.output.resolve(), artifact)
    except (IndicVoicesAuditError, ValueError) as error:
        print(f"audit blocked: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
