"""Registered CUDA training for the out-of-fold boundary head and its matched ablation."""

from __future__ import annotations

import importlib
import json
from dataclasses import asdict
from types import ModuleType

from switchsure_ml.boundary_uncertainty import BoundaryAwareUncertaintyModel, BoundaryFeatureMode

from .phase2_metrics import TokenPrediction
from .scientific_runs import AcceleratorBackend, SeedPartitions, SeedRunOutput


def fit_seed(
    seed: int, data: SeedPartitions, array_module: ModuleType
) -> tuple[TokenPrediction, ...]:
    """Fit fixed heads on train, fit temperatures on calibration, score blinded validation."""
    predictions = []
    for mode in (BoundaryFeatureMode.BASELINE, BoundaryFeatureMode.BOUNDARY_AWARE):
        model = BoundaryAwareUncertaintyModel.fit(
            data.train,
            feature_mode=mode,
            fold_seed=seed,
            array_module=array_module,
        )
        model.calibrate(data.calibration)
        predictions.append(model.predict_many(data.predict))
    result = []
    for baseline, aware in zip(*predictions, strict=True):
        if (
            baseline.calibrated_error_probability is None
            or aware.calibrated_error_probability is None
        ):
            raise RuntimeError("held-out calibration is required")
        result.append(
            TokenPrediction(
                aware.example_id,
                baseline.calibrated_error_probability,
                aware.calibrated_error_probability,
                aware.boundary_probability,
            )
        )
    return tuple(result)


class CudaSeedTrainer:
    """Select a real CUDA device after preflight and report runtime-observed provenance."""

    def __init__(self, reference_accelerator: str, *, device_index: int = 0) -> None:
        xp = importlib.import_module("cupy")
        if device_index < 0 or device_index >= xp.cuda.runtime.getDeviceCount():
            raise RuntimeError("registered CUDA device is unavailable")
        self.device_index = device_index
        self.xp = xp
        actual_name = xp.cuda.runtime.getDeviceProperties(device_index)["name"]
        self.name = (
            actual_name.decode("utf-8") if isinstance(actual_name, bytes) else str(actual_name)
        )
        if self.name != reference_accelerator:
            raise RuntimeError("observed accelerator differs from registration")
        self.version = f"CuPy {xp.__version__} / CUDA {xp.cuda.runtime.runtimeGetVersion()}"

    def __call__(self, seed: int, data: SeedPartitions) -> SeedRunOutput:
        with self.xp.cuda.Device(self.device_index):
            predictions = fit_seed(seed, data, self.xp)
            self.xp.cuda.get_current_stream().synchronize()
        content = json.dumps([asdict(row) for row in predictions], sort_keys=True).encode()
        return SeedRunOutput(
            content,
            self.name,
            AcceleratorBackend.CUDA,
            self.version,
            self.device_index,
            predictions,
        )
