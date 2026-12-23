"""Confidence threshold curves with percentile intervals from whole-room resamples."""

from dataclasses import dataclass
from itertools import groupby
from math import ceil

import numpy as np
from numpy.typing import NDArray

from spatialmem.eval.metrics import Outcome, check_tolerance, correct_answer

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]
Interval = tuple[float, float]


@dataclass(frozen=True)
class Scored:
    room_id: str
    kind: str
    confidence: float
    outcome: Outcome


@dataclass(frozen=True)
class Estimate:
    value: float | None
    ci95: Interval | None


@dataclass(frozen=True)
class CurvePoint:
    min_confidence: float | None
    answered: int
    coverage: Estimate
    risk: Estimate


@dataclass(frozen=True)
class Results:
    queries: int
    accuracy: Estimate
    coverage: Estimate
    correct_abstentions: int
    unanswerable: int
    abstention_on_unanswerable: Estimate
    at_80: CurvePoint | None
    curve: tuple[CurvePoint, ...]


def _ratio(num: IntArray, den: IntArray) -> FloatArray:
    out = np.full(num.shape, np.nan, dtype=np.float64)
    np.divide(num, den, out=out, where=den != 0)
    return out


def _estimate(num: int, den: int, resampled: FloatArray) -> Estimate:
    finite = resampled[np.isfinite(resampled)]
    ci = None
    if finite.size:
        low, high = np.quantile(finite, [0.025, 0.975])
        ci = float(low), float(high)
    return Estimate(num / den if den else None, ci)


def room_weights(size: int, replicates: int, seed: int) -> IntArray:
    if size < 1 or replicates < 1:
        raise ValueError("room count and bootstrap replicates must be positive")
    rng = np.random.default_rng(seed)
    weights = np.zeros((replicates, size), dtype=np.int64)
    sample = rng.integers(0, size, size=(replicates, size))
    np.add.at(weights, (np.arange(replicates)[:, None], sample), 1)
    return weights


def evaluate(
    rows: list[Scored], rooms: tuple[str, ...], weights: IntArray, tolerance: float
) -> Results:
    check_tolerance(tolerance)
    index = {room: i for i, room in enumerate(rooms)}
    totals = np.zeros(len(rooms), dtype=np.int64)
    unanswerable = totals.copy()
    abstained = totals.copy()
    answered_rows = []
    for row in rows:
        room = index[row.room_id]
        totals[room] += 1
        if not row.outcome.answerable:
            unanswerable[room] += 1
            abstained[room] += row.outcome.prediction == "unknown"
        if row.outcome.prediction != "unknown":
            answered_rows.append(row)
    ordered = sorted(answered_rows, key=lambda row: row.confidence, reverse=True)
    thresholds: list[float | None] = [None]
    accepted = [totals * 0]
    errors = [totals * 0]
    for confidence, tie in groupby(ordered, key=lambda row: row.confidence):
        n, wrong = accepted[-1].copy(), errors[-1].copy()
        for row in tie:
            room = index[row.room_id]
            n[room] += 1
            wrong[room] += not correct_answer(row.outcome, tolerance)
        thresholds.append(confidence)
        accepted.append(n)
        errors.append(wrong)

    denominator = weights @ totals
    boot_accepted = weights @ np.asarray(accepted).T
    boot_errors = weights @ np.asarray(errors).T
    n_total = int(totals.sum())
    points = tuple(
        CurvePoint(
            thresholds[i],
            int(n.sum()),
            _estimate(int(n.sum()), n_total, _ratio(boot_accepted[:, i], denominator)),
            _estimate(
                int(wrong.sum()),
                int(n.sum()),
                _ratio(boot_errors[:, i], boot_accepted[:, i]),
            ),
        )
        for i, (n, wrong) in enumerate(zip(accepted, errors, strict=True))
    )
    at_80 = next(
        (
            point
            for point in points
            if n_total and point.answered >= ceil(0.8 * n_total)
        ),
        None,
    )
    final = points[-1]
    correct = final.answered - int(errors[-1].sum())
    misses, abstentions = int(unanswerable.sum()), int(abstained.sum())
    return Results(
        n_total,
        _estimate(
            correct,
            final.answered,
            _ratio(boot_accepted[:, -1] - boot_errors[:, -1], boot_accepted[:, -1]),
        ),
        final.coverage,
        abstentions,
        misses,
        _estimate(
            abstentions, misses, _ratio(weights @ abstained, weights @ unanswerable)
        ),
        at_80,
        points,
    )
