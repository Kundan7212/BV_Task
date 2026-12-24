"""Matched-coverage comparisons and answer thresholds for saved predictions."""

from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from math import ceil

import numpy as np

from spatialmem.eval.metrics import correct_answer, strictly_correct, summarize
from spatialmem.eval.risk import Scored, room_weights
from spatialmem.eval.scorer import KINDS

TOLERANCE = 0.33


def operating(rows: list[Scored], threshold: float) -> list[Scored]:
    return [
        replace(row, outcome=replace(row.outcome, prediction="unknown"))
        if row.confidence < threshold
        else row
        for row in rows
    ]


def utility(rows: list[Scored]) -> float:
    per_type = {}
    for kind in KINDS:
        items = [row.outcome for row in rows if row.kind == kind]
        per_type[kind] = sum(
            (r.prediction != "unknown" and correct_answer(r, TOLERANCE))
            if r.answerable
            else r.prediction == "unknown"
            for r in items
        ) / len(items)
    return sum(per_type.values()) / len(KINDS)


def rank(rows: list[Scored], kind: str) -> tuple[int, list[tuple[int, Scored]]]:
    group = [(i, r) for i, r in enumerate(rows) if kind == "all" or r.kind == kind]
    answerable = [(i, r) for i, r in group if r.outcome.prediction != "unknown"]
    answerable.sort(
        key=lambda item: (
            -item[1].confidence,
            sha256(f"{item[1].room_id}:{item[0]}".encode()).digest(),
        )
    )
    return len(group), answerable


def report(
    rows: list[Scored], threshold: float, layouts: tuple[str, ...]
) -> dict[str, object]:
    weights = room_weights(len(layouts), 1000, 70291)
    selected = operating(rows, threshold)
    results: dict[str, object] = {}
    for kind in ("all", *KINDS):
        n, ranked = rank(rows, kind)
        group = [r.outcome for r in selected if kind == "all" or r.kind == kind]
        op = summarize(group, position_tolerance_m=TOLERANCE)
        answered = [row for row in group if row.prediction != "unknown"]
        matched: dict[str, dict[str, object] | None] = {}
        for target in (0.60, 0.80):
            k = ceil(target * n)
            if not n or len(ranked) < k:
                matched[str(target)] = None
                continue
            chosen = [r for _, r in ranked[:k]]
            den = Counter(r.room_id for r in chosen)
            correct = Counter(
                r.room_id for r in chosen if correct_answer(r.outcome, TOLERANCE)
            )
            strict = Counter(
                r.room_id for r in chosen if strictly_correct(r.outcome, TOLERANCE)
            )
            trial_n = weights @ np.array([den[name] for name in layouts])
            trial_right = weights @ np.array([correct[name] for name in layouts])
            trial_strict = weights @ np.array([strict[name] for name in layouts])
            valid = trial_n > 0
            matched[str(target)] = {
                "coverage": k / n,
                "answered": k,
                "strict_accuracy": sum(strict.values()) / k,
                "strict_ci95": np.quantile(
                    trial_strict[valid] / trial_n[valid], [0.025, 0.975]
                ).tolist(),
                "accuracy": sum(correct.values()) / k,
                "ci95": np.quantile(
                    trial_right[valid] / trial_n[valid], [0.025, 0.975]
                ).tolist(),
            }
        results[kind] = {
            "queries": n,
            "raw_answered": len(ranked),
            "operating": {
                "strict_accuracy": sum(
                    strictly_correct(row, TOLERANCE) for row in answered
                )
                / len(answered)
                if answered
                else None,
                **asdict(op),
            },
            "matched": matched,
        }
    return results
