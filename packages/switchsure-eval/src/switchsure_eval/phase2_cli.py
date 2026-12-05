"""Run the registered Phase 2 development comparison with the test partition sealed."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Sequence
from pathlib import Path

from .phase2_cuda import CudaSeedTrainer
from .scientific_runs import (
    REGISTERED_SEEDS,
    AcceleratorBackend,
    Phase2RunConfig,
    ScientificRunStatus,
    orchestrate_phase2_files,
)
from .whisper_benchmark_cli import _git_commit, _repo_root, _sha256_file


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/experiments/phase2-boundary-aware.toml")
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--approvals", type=Path, default=Path("configs/data/dataset-approvals.toml")
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--phase1-evidence", type=Path, required=True)
    parser.add_argument(
        "--phase1-sha256",
        required=True,
        help="previously recorded SHA-256 of the exact Phase 1 artifact bytes",
    )
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--reviewer-a", type=Path, required=True)
    parser.add_argument("--reviewer-b", type=Path, required=True)
    parser.add_argument("--adjudication", type=Path)
    parser.add_argument("--agreement-sample", type=Path)
    parser.add_argument(
        "--reference-accelerator", required=True, help="registered full GPU model name"
    )
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument(
        "--run", action="store_true", help="execute three seeds after a successful preflight"
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _blocked_output(path: Path, codes: list[str]) -> int:
    report = {
        "schema_version": "2.0",
        "status": "blocked",
        "evaluation_split": "validation",
        "issues": [{"code": code} for code in codes],
        "seeds": [
            {"seed": seed, "status": "blocked", "metrics": None} for seed in REGISTERED_SEEDS
        ],
    }
    _write(path, json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "blocked", "blockers": codes}), file=sys.stderr)
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    sources = {
        "phase2_config": args.config,
        "dataset_manifest": args.manifest,
        "approval_registry": args.approvals,
        "phase1_artifact": args.phase1_evidence,
        "gold_observations": args.observations,
        "reviewer_a": args.reviewer_a,
        "reviewer_b": args.reviewer_b,
        "adjudication": args.adjudication,
        "agreement_sample": args.agreement_sample,
    }
    if any(
        path is not None and path.resolve() == args.output.resolve() for path in sources.values()
    ):
        print("output must be separate from input files", file=sys.stderr)
        return 2
    missing = [
        f"missing_{name}"
        for name, path in sources.items()
        if path is not None and not path.is_file()
    ]
    if missing:
        return _blocked_output(args.output, missing)
    try:
        raw = tomllib.loads(args.config.read_text(encoding="utf-8"))
        root = _repo_root(args.config.resolve())
        if raw["reporting"]["seeds"] != list(REGISTERED_SEEDS):
            raise ValueError("unregistered seeds")
        for section in ("boundary_head", "error_head"):
            if (raw[section]["iterations"], raw[section]["learning_rate"], raw[section]["l2"]) != (
                500,
                0.08,
                0.01,
            ):
                raise ValueError("unregistered optimization")
        if (
            raw["error_head"]["speaker_grouped_oof_folds"] != 5
            or raw["calibration"]["fit_split"] != "calibration"
            or raw["calibration"]["selection_split"] != "validation"
            or raw["reporting"]["bootstrap_resamples"] != 10_000
            or raw["calibration"]["method"] != "temperature_scaling"
            or raw["primary_metric"] != "aurc"
        ):
            raise ValueError("unregistered protocol")
        config = Phase2RunConfig(
            raw["experiment_id"],
            _git_commit(root),
            _sha256_file(root / "uv.lock"),
            args.phase1_sha256,
            raw["backbone"]["model_id"],
            raw["backbone"]["model_revision"],
            args.reference_accelerator,
            AcceleratorBackend.CUDA,
            REGISTERED_SEEDS,
            phase1_evidence_path=args.phase1_evidence,
        )
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError):
        return _blocked_output(args.output, ["invalid_registered_configuration"])

    def invoke(executor: CudaSeedTrainer | None = None) -> str:
        artifact = orchestrate_phase2_files(
            args.manifest,
            args.approvals,
            args.observations,
            args.data_root,
            config,
            reviewer_a_path=args.reviewer_a,
            reviewer_b_path=args.reviewer_b,
            agreement_sample_path=args.agreement_sample,
            adjudication_path=args.adjudication,
            executor=executor,
        )
        _write(args.output, artifact.to_json())
        return artifact.status.value

    try:
        status = invoke()
        if status == ScientificRunStatus.READY and args.run:
            try:
                trainer = CudaSeedTrainer(
                    args.reference_accelerator, device_index=args.device_index
                )
            except (ImportError, OSError, RuntimeError, ValueError):
                return _blocked_output(args.output, ["registered_cuda_runtime_unavailable"])
            status = invoke(trainer)
    except (ValueError, OSError, RecursionError):
        return _blocked_output(args.output, ["invalid_manifest_approvals_or_observations"])
    print(json.dumps({"status": status}))
    return 0 if status in (ScientificRunStatus.COMPLETE, ScientificRunStatus.READY) else 2


if __name__ == "__main__":
    raise SystemExit(main())
