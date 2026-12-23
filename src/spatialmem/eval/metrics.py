"""Report correctness and abstention as separate quantities."""

from dataclasses import dataclass
from math import dist, isfinite
from typing import Literal

from spatialmem.query.records import LastSeen

Truth = bool | Literal["left", "right"] | LastSeen | None
Prediction = bool | Literal["left", "right", "unknown"] | LastSeen


@dataclass(frozen=True)
class Outcome:
    true_answer: Truth
    answerable: bool
    prediction: Prediction


@dataclass(frozen=True)
class Metrics:
    accuracy: float | None
    coverage: float | None
    correct_abstentions: int
    unanswerable: int
    abstention_rate_on_unanswerable: float | None


def summarize(outcomes: list[Outcome], *, position_tolerance_m: float) -> Metrics:
    if not isfinite(position_tolerance_m) or position_tolerance_m < 0:
        raise ValueError("position tolerance must be finite and nonnegative")
    answered = [row for row in outcomes if row.prediction != "unknown"]
    correct = 0
    for row in answered:
        predicted, true = row.prediction, row.true_answer
        if isinstance(predicted, LastSeen) and isinstance(true, LastSeen):
            correct += (
                predicted.timestamp == true.timestamp
                and dist(predicted.position, true.position) <= position_tolerance_m
            )
        else:
            correct += predicted == true
    unanswerable = sum(not row.answerable for row in outcomes)
    abstentions = sum(
        not row.answerable and row.prediction == "unknown" for row in outcomes
    )
    return Metrics(
        correct / len(answered) if answered else None,
        len(answered) / len(outcomes) if outcomes else None,
        abstentions,
        unanswerable,
        abstentions / unanswerable if unanswerable else None,
    )
