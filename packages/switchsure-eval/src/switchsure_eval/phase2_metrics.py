"""Private token predictions and aggregate metrics for the registered matched ablation."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby

from switchsure_ml.boundary_uncertainty import BoundaryObservation

from .experiments import BootstrapInterval, SpeakerMetricPair, paired_speaker_bootstrap


@dataclass(frozen=True, slots=True)
class TokenPrediction:
    example_id: str
    baseline_risk: float
    boundary_aware_risk: float
    boundary_probability: float

    def __post_init__(self) -> None:
        for value in (self.baseline_risk, self.boundary_aware_risk, self.boundary_probability):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("token predictions must be finite probabilities")


@dataclass(frozen=True, slots=True)
class ErrorMetrics:
    aurc: float
    nll: float
    brier: float
    adaptive_ece: float
    maximum_calibration_error: float
    risk_coverage: tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class Phase2SeedMetrics:
    token_count: int
    speaker_count: int
    baseline: ErrorMetrics
    boundary_aware: ErrorMetrics
    boundary_true_positives: int
    boundary_false_positives: int
    boundary_false_negatives: int
    boundary_precision: float | None
    boundary_recall: float | None
    boundary_f1: float | None
    boundary_f1_within_one_token: float | None
    speaker_macro_aurc_difference: BootstrapInterval


def _risks(rows: Sequence[tuple[float, bool]]) -> list[float]:
    """Expected prefix risk under random ordering inside equal-score ties."""

    cumulative = 0.0
    risks: list[float] = []
    for _, group in groupby(sorted(rows), key=lambda item: item[0]):
        losses = [loss for _, loss in group]
        mean = sum(losses) / len(losses)
        previous_count = len(risks)
        risks.extend(
            (cumulative + k * mean) / (previous_count + k) for k in range(1, len(losses) + 1)
        )
        cumulative += sum(losses)
    return risks


def _error_metrics(rows: Sequence[tuple[float, bool]]) -> ErrorMetrics:
    risks = _risks(rows)
    count = len(risks)
    nll = 0.0
    brier = 0.0
    # Equal-frequency bins keep equal scores together. A small split can yield fewer than ten.
    bins: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    position = 0
    for probability, group in groupby(sorted(rows), key=lambda item: item[0]):
        tied = list(group)
        bins[min(9, 10 * position // count)].extend(tied)
        position += len(tied)
        for _, error in tied:
            nll -= math.log(max(1e-15, probability if error else 1.0 - probability))
            brier += (probability - error) ** 2
    gaps = [
        (len(group), abs(sum(prob - error for prob, error in group) / len(group)))
        for group in bins.values()
    ]
    indexes = sorted({math.ceil(count * fraction) for fraction in (0.5, 0.75, 0.9, 0.95, 1.0)})
    return ErrorMetrics(
        sum(risks) / count,
        nll / count,
        brier / count,
        sum(n * gap for n, gap in gaps) / count,
        max(gap for _, gap in gaps),
        tuple((k / count, risks[k - 1]) for k in indexes),
    )


def _window_matches(targets: list[int], predictions: list[int]) -> int:
    """Maximum one-to-one matches within one token of a gold boundary in one recording."""

    ordered_targets = sorted(targets)
    index = 0
    matches = 0
    for token in sorted(predictions):
        while index < len(ordered_targets) and ordered_targets[index] < token - 1:
            index += 1
        if index < len(ordered_targets) and ordered_targets[index] <= token + 1:
            matches += 1
            index += 1
    return matches


def paired_seed_metrics(
    evaluation: Sequence[BoundaryObservation],
    predictions: Sequence[TokenPrediction],
    *,
    seed: int,
    resamples: int = 10_000,
) -> Phase2SeedMetrics:
    by_id = {row.example_id: row for row in predictions}
    if (
        not evaluation
        or len(by_id) != len(predictions)
        or set(by_id) != {row.example_id for row in evaluation}
    ):
        raise ValueError("predictions must cover every evaluation token exactly once")
    baseline: list[tuple[float, bool]] = []
    aware: list[tuple[float, bool]] = []
    speakers: dict[str, list[int]] = defaultdict(list)
    targets: dict[str, list[int]] = defaultdict(list)
    detected: dict[str, list[int]] = defaultdict(list)
    tp = fp = fn = 0
    for index, row in enumerate(evaluation):
        if row.target_is_boundary is None or row.target_is_error is None:
            raise ValueError("evaluation metrics require gold boundary and error labels")
        prediction = by_id[row.example_id]
        speakers[row.speaker_id].append(index)
        baseline.append((prediction.baseline_risk, row.target_is_error))
        aware.append((prediction.boundary_aware_risk, row.target_is_error))
        positive = prediction.boundary_probability >= 0.5
        if positive:
            detected[row.record_id].append(row.token_index)
        if row.target_is_boundary:
            targets[row.record_id].append(row.token_index)
        tp += int(positive and row.target_is_boundary)
        fp += int(positive and not row.target_is_boundary)
        fn += int(not positive and row.target_is_boundary)
    pairs = [
        SpeakerMetricPair(
            speaker,
            sum(_risks([baseline[i] for i in indexes])) / len(indexes),
            1,
            sum(_risks([aware[i] for i in indexes])) / len(indexes),
            1,
        )
        for speaker, indexes in sorted(speakers.items())
    ]
    denominator = 2 * tp + fp + fn
    window_tp = sum(_window_matches(gold, detected[record]) for record, gold in targets.items())
    return Phase2SeedMetrics(
        len(evaluation),
        len(pairs),
        _error_metrics(baseline),
        _error_metrics(aware),
        tp,
        fp,
        fn,
        tp / (tp + fp) if tp + fp else None,
        tp / (tp + fn) if tp + fn else None,
        2 * tp / denominator if denominator else None,
        2 * window_tp / denominator if denominator else None,
        paired_speaker_bootstrap(pairs, resamples=resamples, seed=seed),
    )
