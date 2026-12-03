"""Create a deterministic local human transcript/audio fidelity review pack."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from switchsure_ml.dataset_manifest import DataSplit

from .indicvoices import (
    IndicVoicesAuditError,
    build_fidelity_review_pack,
    write_fidelity_review_pack,
)
from .research_io import load_dataset_manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sample-size", type=int, default=48)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument(
        "--split",
        choices=(DataSplit.CALIBRATION.value, DataSplit.VALIDATION.value),
        default=DataSplit.VALIDATION.value,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        pack = build_fidelity_review_pack(
            load_dataset_manifest(args.manifest.resolve()),
            args.data_root.resolve(),
            sample_size=args.sample_size,
            seed=args.seed,
            split=DataSplit(args.split),
        )
        write_fidelity_review_pack(args.output.resolve(), pack)
    except (IndicVoicesAuditError, ValueError) as error:
        print(f"review pack blocked: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
