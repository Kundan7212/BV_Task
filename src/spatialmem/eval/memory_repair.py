"""Calibration search and one committed-settings evaluation on previously seen dev."""

import argparse
import csv
import json
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np

from spatialmem.baselines.observations import Sighting, SizePrior
from spatialmem.baselines.predict import BaselineRunner, Gates
from spatialmem.baselines.records import PredictionRecord
from spatialmem.data.inputs import load_binary_inputs
from spatialmem.eval.metadata import dev_rooms, layout_split, sequences
from spatialmem.eval.metrics import correct_answer
from spatialmem.eval.repair_examples import citation_counts, disagreements
from spatialmem.eval.repair_scores import TOLERANCE, operating, rank, report, utility
from spatialmem.eval.risk import Scored
from spatialmem.eval.scorer import KINDS, score_saved
from spatialmem.eval.swaps import Predictor
from spatialmem.matching.likelihood import Likelihoods
from spatialmem.memory.appearance import Observation
from spatialmem.memory.model import MemoryRunner, Settings
from spatialmem.schema import Record

Method = Literal["memory", "greedy", "latest-view", "last-sighting"]
METHODS: tuple[Method, ...] = ("memory", "greedy", "latest-view", "last-sighting")
BUDGET = 100


class Candidate(Record):
    name: str
    method: Method
    structural: Settings | Gates


class Operating(Record):
    candidate: Candidate
    threshold: float


class Selection(Record):
    methods: tuple[Operating, ...]


def _write(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _grid() -> tuple[Candidate, ...]:
    out = []
    for method in METHODS:
        for i in range(12):
            settings: Settings | Gates
            if method in ("memory", "greedy"):
                settings = Settings(
                    within_distance=(0.45, 0.62, 0.85)[i % 3],
                    gap_distance=(1.55, 2.1, 2.8, 3.4)[i // 3],
                    birth_cost=(0.55, 0.85, 1.1, 1.4)[i // 3],
                    miss_cost=(0.35, 0.55, 0.85)[i % 3],
                    current_window_ms=(110, 160, 220)[i % 3],
                    left_right_margin=(0.05, 0.10, 0.18, 0.28)[i // 3],
                    empty_clearance=(0.07, 0.10, 0.15)[i % 3],
                    k=(8, 12, 18, 24)[i // 3],
                )
            elif method == "latest-view":
                settings = Gates(
                    quality=(0.0, 0.65, 0.79)[i % 3],
                    margin=(0.04, 0.42, 0.9, 1.42)[i // 3],
                )
            else:
                settings = Gates(
                    distance=(0.55, 0.85, 1.25, 1.8)[i // 3],
                    appearance=(0.11, 0.20, 0.29)[i % 3],
                    quality=(0.0, 0.54, 0.69)[i % 3],
                    margin=(0.04, 0.12, 0.23, 0.40)[i // 3],
                )
            out.append(
                Candidate(name=f"{method}-{i:02d}", method=method, structural=settings)
            )
    return tuple(out)


def predict(
    dataset: Path,
    layouts: tuple[str, ...],
    candidates: tuple[Candidate, ...],
    prior: SizePrior,
    likelihoods: Likelihoods,
    output: Path,
) -> dict[str, float]:
    elapsed = dict.fromkeys((item.name for item in candidates), 0.0)
    with ExitStack() as stack:
        files = {
            item.name: stack.enter_context(
                (output / f"{item.name}.jsonl").open(
                    "w", encoding="utf-8", newline="\n"
                )
            )
            for item in candidates
        }
        for _, public, _ in sequences(dataset, layouts):
            store, queries = load_binary_inputs(public)
            obs: dict[str, tuple[Observation, ...]] = {}
            baselines: dict[str, dict[str, Sighting]] = {}
            for item in candidates:
                started = perf_counter()
                runner: Predictor
                if isinstance(item.structural, Settings):
                    runner = MemoryRunner(
                        store,
                        prior,
                        item.structural,
                        measurements=obs,
                        greedy=item.method == "greedy",
                        likelihoods=likelihoods,
                    )
                else:
                    baseline: Literal["latest-view", "last-sighting"] = (
                        "latest-view"
                        if item.method == "latest-view"
                        else "last-sighting"
                    )
                    runner = BaselineRunner(
                        store, baseline, prior, item.structural, baselines
                    )
                for index, query in enumerate(queries):
                    answer = (
                        runner.predict(query, unthresholded=True)
                        if isinstance(runner, MemoryRunner)
                        else runner.predict(query)
                    )
                    files[item.name].write(
                        PredictionRecord(
                            room_id=public.name,
                            query_index=index,
                            prediction=answer,
                        ).model_dump_json()
                        + "\n"
                    )
                elapsed[item.name] += perf_counter() - started
    return {key: round(value, 3) for key, value in elapsed.items()}


def _score(path: Path, dataset: Path, layouts: tuple[str, ...]) -> list[Scored]:
    return score_saved(path, dataset, layouts, sources=sequences(dataset, layouts))[0]


def _thresholds(rows: list[Scored], low: float) -> tuple[float, ...]:
    # Choose attainable masks by stepping through the entire range of
    # distinct raw confidence scores. Include the default lower endpoint.
    unique = sorted(
        {
            row.confidence
            for row in rows
            if row.outcome.prediction != "unknown" and row.confidence >= low
        }
    )
    if not unique:
        return (low,)
    # Round robin interleaves broad settings before their near neighbours.
    indices = np.linspace(0, len(unique) - 1, 24, dtype=int)
    return tuple(dict.fromkeys((low, *(unique[i] for i in indices), 1.0000001)))


def search(
    dataset: Path,
    layouts: tuple[str, ...],
    prior: SizePrior,
    likelihoods: Likelihoods,
    output: Path,
    selected: Path,
) -> None:
    candidates = _grid()
    timing = predict(dataset, layouts, candidates, prior, likelihoods, output)
    choices = []
    logs: dict[str, object] = {}
    budget_used = {}
    for method in METHODS:
        grid = [c for c in candidates if c.method == method]
        groups = [_score(output / f"{c.name}.jsonl", dataset, layouts) for c in grid]
        low = 0.500000000001 if method == "memory" else 0.0
        cuts = [_thresholds(rows, low) for rows in groups]
        unique = set()
        tried = []
        best: tuple[float, Operating] | None = None
        for depth in range(max(map(len, cuts))):
            for c, rows, thresholds in zip(grid, groups, cuts, strict=True):
                if depth >= len(thresholds):
                    continue
                threshold = thresholds[depth]
                answers = operating(rows, threshold)
                signature = sha256(
                    repr([row.outcome.prediction for row in answers]).encode()
                ).digest()
                if signature in unique:
                    continue
                unique.add(signature)
                value = utility(answers)
                item = Operating(candidate=c, threshold=threshold)
                tried.append(
                    {"candidate": c.name, "threshold": threshold, "utility": value}
                )
                if best is None or value > best[0]:
                    best = value, item
                if len(tried) == BUDGET:
                    break
            if len(tried) == BUDGET:
                break
        if best is None:
            raise ValueError("no meaningful search setting")
        choices.append(best[1])
        budget_used[method] = len(tried)
        logs[method] = {
            "structural": [
                {**c.model_dump(), "raw_prediction_s": timing[c.name]} for c in grid
            ],
            "tried": tried,
            "distinct_tried": len(tried),
            "selected": best[1].model_dump(),
        }
    selection = Selection(methods=tuple(choices))
    selected.write_text(selection.model_dump_json(indent=2) + "\n", encoding="utf-8")
    _write(
        output / "search.json",
        {
            "layouts": layouts,
            "budget": BUDGET,
            "objective": "macro supported correct or correct abstention",
            "methods": logs,
        },
    )
    print(
        json.dumps(
            {
                "layouts": len(layouts),
                "tried": budget_used,
                "selected": selection.model_dump(),
            },
            indent=2,
        )
    )
    evaluate(
        dataset,
        layouts,
        prior,
        likelihoods,
        selection,
        output / "selected",
        "calibration",
    )


def _table(results: dict[str, dict[str, object]], label: str) -> str:
    def percent(value: float | None) -> str:
        return "—" if value is None else f"{value:.2%}"

    lines = [
        f"# Memory repair on {label}",
        "",
        "Strict accuracy counts every answered unanswerable query as wrong. Both metrics divide by answered queries.",
        "",
        "| Method | Type | Operating strict / label accuracy | Raw coverage | Operating coverage | Correct abstentions "
        "| At 60% strict / label | At 80% strict / label |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, kinds in results.items():
        for kind, data in kinds.items():
            if not isinstance(data, dict):
                raise TypeError("invalid result row")
            op, matched = data["operating"], data["matched"]
            a = matched["0.6"]
            b = matched["0.8"]
            lines.append(
                f"| {method} | {kind} | {percent(op['strict_accuracy'])} / {percent(op['accuracy'])} | "
                f"{percent(data['raw_answered'] / data['queries'])} | {percent(op['coverage'])} | "
                f"{op['correct_abstentions']}/{op['unanswerable']} | "
                f"{percent(a['strict_accuracy']) + ' / ' + percent(a['accuracy']) if a else 'Unattainable'} | "
                f"{percent(b['strict_accuracy']) + ' / ' + percent(b['accuracy']) if b else 'Unattainable'} |"
            )
    return "\n".join(lines) + "\n"


def evaluate(
    dataset: Path,
    layouts: tuple[str, ...],
    prior: SizePrior,
    likelihoods: Likelihoods,
    selection: Selection,
    output: Path,
    label: str,
) -> None:
    # For the previously seen evaluation, the directory itself is the
    # run marker. A crash leaves it in place and requires explicit review.
    output.mkdir(parents=True, exist_ok=False)
    candidates = tuple(
        item.candidate.model_copy(update={"name": item.candidate.method})
        for item in selection.methods
    )
    timing = predict(dataset, layouts, candidates, prior, likelihoods, output)
    results: dict[str, dict[str, object]] = {}
    with (output / "risk-coverage.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ("method", "kind", "answered", "coverage", "risk", "rank_cutoff")
        )
        for method, item in zip(METHODS, selection.methods, strict=True):
            if method != item.candidate.method:
                raise ValueError("unexpected method ordering")
            rows = _score(output / f"{method}.jsonl", dataset, layouts)
            results[method] = report(rows, item.threshold, layouts)
            for kind in ("all", *KINDS):
                n, ordered = rank(rows, kind)
                writer.writerow((method, kind, 0, 0.0, "", ""))
                wrong = 0
                for j, (_, row) in enumerate(ordered, start=1):
                    wrong += not correct_answer(row.outcome, TOLERANCE)
                    writer.writerow((method, kind, j, j / n, wrong / j, row.confidence))
    by_method = {item.candidate.method: item.threshold for item in selection.methods}
    differ = disagreements(
        dataset, layouts, output, by_method["memory"], by_method["greedy"]
    )
    citations = citation_counts(
        dataset, layouts, output / "memory.jsonl", by_method["memory"]
    )
    _write(
        output / "summary.json",
        {
            "split": label,
            "layouts": layouts,
            "results": results,
            "prediction_s": timing,
            "position_tolerance_m": TOLERANCE,
            "disagreements": differ,
            "memory_citations": citations,
        },
    )
    table = _table(results, label)
    (output / "results.md").write_text(table, encoding="utf-8")
    print(table, end="")
    print(f"Memory/greedy disagreements: {differ}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "previously-seen"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = Path("configs/benchmark_v3")
    calibration, previous = layout_split(dev_rooms(config / "dev.json"))
    prior = SizePrior.model_validate_json((config / "size_prior.json").read_bytes())
    likelihoods = Likelihoods.model_validate_json(
        Path("configs/memory_association.json").read_bytes()
    )
    selection_path = Path("configs/memory_repair_selected.json")
    if args.phase == "calibrate":
        args.output.mkdir(parents=True, exist_ok=True)
        search(
            args.dataset, calibration, prior, likelihoods, args.output, selection_path
        )
    else:
        selection = Selection.model_validate_json(selection_path.read_bytes())
        evaluate(
            args.dataset,
            previous,
            prior,
            likelihoods,
            selection,
            args.output,
            "previously seen dev",
        )


if __name__ == "__main__":
    main()
