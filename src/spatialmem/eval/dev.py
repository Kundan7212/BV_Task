"""Regenerate the baseline predictions, risk curves, and benchmark v2 dev table."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Annotated

from pydantic import Field, FiniteFloat

from spatialmem.baselines.predict import BASELINES, Baseline, BaselineRunner
from spatialmem.baselines.records import PredictionRecord
from spatialmem.data.inputs import load_binary_inputs
from spatialmem.data.synthetic.v2.generate import generate, read_manifest
from spatialmem.eval.risk import CurvePoint, Estimate, Results, evaluate, room_weights
from spatialmem.eval.scorer import KINDS, score_saved
from spatialmem.schema import Record


class Settings(Record):
    position_tolerance_m: Annotated[FiniteFloat, Field(ge=0)]
    bootstrap_replicates: Annotated[int, Field(gt=0)]
    bootstrap_seed: Annotated[int, Field(ge=0)]


def _predict(
    method: Baseline, inputs: Path, rooms: tuple[str, ...], path: Path
) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for room in rooms:
            store, queries = load_binary_inputs(inputs / room)
            runner = BaselineRunner(store, method)
            # Respect committed query indices even when requests are shuffled in time.
            for index, query in enumerate(queries):
                prediction = PredictionRecord(
                    room_id=room, query_index=index, prediction=runner.predict(query)
                )
                stream.write(prediction.model_dump_json() + "\n")


def _estimate(estimate: Estimate) -> str:
    if estimate.value is None:
        return "—"
    if estimate.ci95 is None:
        return f"{estimate.value:.1%}"
    lo, hi = estimate.ci95
    return f"{estimate.value:.1%} [{lo:.1%}, {hi:.1%}]"


def results_table(results: dict[str, dict[str, Results]]) -> str:
    lines = [
        "| Baseline | Query type | Accuracy [95% CI] | Coverage [95% CI] | Correct abstentions | "
        "Correct abstention rate [95% CI] | Coverage at 80% target | Accuracy at target [95% CI] |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, types in results.items():
        for kind, result in types.items():
            point = result.at_80
            coverage = _estimate(point.coverage) if point else "Unattainable"
            lines.append(
                f"| {method} | {kind} | {_estimate(result.accuracy)} | "
                f"{_estimate(result.coverage)} | {result.correct_abstentions}/{result.unanswerable} | "
                f"{_estimate(result.abstention_on_unanswerable)} | {coverage} | "
                f"{_estimate(_complement(point.risk)) if point else '—'} |"
            )
    return "\n".join(lines) + "\n"


def _curve_row(method: str, kind: str, point: CurvePoint) -> list[object]:
    coverage = point.coverage.ci95 or (None, None)
    risk = point.risk.ci95 or (None, None)
    return [
        method,
        kind,
        point.min_confidence,
        point.answered,
        point.coverage.value,
        *coverage,
        point.risk.value,
        *risk,
    ]


def _complement(estimate: Estimate) -> Estimate:
    interval = estimate.ci95
    return Estimate(
        None if estimate.value is None else 1 - estimate.value,
        None if interval is None else (1 - interval[1], 1 - interval[0]),
    )


def run(dataset: Path, output: Path, config: Path = Path("configs")) -> str:
    manifest = read_manifest(config / "benchmark_v2", "dev")
    rooms = tuple(room.room_id for room in manifest.rooms)
    settings = Settings.model_validate_json(
        (config / "baseline_eval_dev.json").read_bytes()
    )
    if not dataset.exists():
        generate(manifest, dataset)
    weights = room_weights(
        len(rooms), settings.bootstrap_replicates, settings.bootstrap_seed
    )
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".scoring-", dir=output) as temporary:
        stage = Path(temporary)
        results: dict[str, dict[str, Results]] = {}
        runtime = {}
        reasons: dict[str, int] = {}
        for method in BASELINES:
            path = stage / f"{method}.jsonl"
            start = perf_counter()
            _predict(method, dataset / "inputs", rooms, path)
            predicted = perf_counter()
            rows, audit = score_saved(path, dataset, rooms, audit=not reasons)
            if audit:
                reasons = dict(sorted(audit.items()))
            results[method] = {
                kind: evaluate(
                    rows
                    if kind == "all"
                    else [row for row in rows if row.kind == kind],
                    rooms,
                    weights,
                    settings.position_tolerance_m,
                )
                for kind in ("all", *KINDS)
            }
            runtime[method] = {
                "prediction_s": round(predicted - start, 3),
                "scoring_s": round(perf_counter() - predicted, 3),
            }
        with (stage / "risk-coverage.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(
                [
                    "baseline",
                    "kind",
                    "min_confidence",
                    "answered",
                    "coverage",
                    "coverage_lo95",
                    "coverage_hi95",
                    "risk",
                    "risk_lo95",
                    "risk_hi95",
                ]
            )
            for model_name, per_kind in results.items():
                for kind, result in per_kind.items():
                    writer.writerows(
                        _curve_row(model_name, kind, point) for point in result.curve
                    )
        summary = {
            "split": "dev",
            "settings": settings.model_dump(),
            "runtime": runtime,
            "device": "cpu",
            "peak_gpu_memory_mib": 0,
            "left_right_reasons": reasons,
            "results": {
                method: {
                    kind: {
                        key: value
                        for key, value in asdict(result).items()
                        if key != "curve"
                    }
                    for kind, result in per_kind.items()
                }
                for method, per_kind in results.items()
            },
        }
        (stage / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        table = results_table(results)
        table += "\n| Left/right oracle decision | Queries |\n| --- | ---: |\n"
        table += "".join(
            f"| {reason.replace('_', ' ')} | {n} |\n" for reason, n in reasons.items()
        )
        (stage / "results.md").write_text(table, encoding="utf-8")
        for path in stage.iterdir():
            path.replace(output / path.name)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/benchmark-v2"))
    parser.add_argument("--output", type=Path, default=Path("results/baselines-dev"))
    args = parser.parse_args()
    print(run(args.dataset, args.output), end="")


if __name__ == "__main__":
    main()
