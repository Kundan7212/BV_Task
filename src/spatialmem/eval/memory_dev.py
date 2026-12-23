"""Calibrate on designated layouts or score committed settings on held-back dev."""

import argparse
import json
import sys
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Literal

from spatialmem.baselines.observations import Sighting, SizePrior
from spatialmem.baselines.predict import BaselineRunner, Gates
from spatialmem.baselines.records import PredictionRecord
from spatialmem.data.inputs import load_binary_inputs
from spatialmem.eval.dev import results_table
from spatialmem.eval.metadata import dev_rooms, layout_split, sequences
from spatialmem.eval.metrics import correct_answer
from spatialmem.eval.risk import Results, Scored, evaluate, room_weights
from spatialmem.eval.scorer import KINDS, score_saved
from spatialmem.eval.swaps import Predictor, proposals, score_swaps
from spatialmem.memory.appearance import Observation
from spatialmem.memory.model import MemoryRunner, Settings
from spatialmem.schema import Record

Method = Literal["memory", "greedy", "latest-view", "last-sighting"]
TOLERANCE = 0.33


class Selected(Record):
    memory: Settings
    latest_view: Gates
    last_sighting: Gates


class Candidate(Record):
    name: str
    method: Method
    settings: Settings | Gates
    permute: bool = False


def _json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _predict(
    dataset: Path,
    layouts: tuple[str, ...],
    prior: SizePrior,
    output: Path,
    candidates: tuple[Candidate, ...],
    diagnostics: bool,
) -> dict[str, float]:
    output.mkdir(parents=True, exist_ok=True)
    runtime = dict.fromkeys((c.name for c in candidates), 0.0)
    with ExitStack() as stack:
        files = {
            c.name: stack.enter_context(
                (output / f"{c.name}.jsonl").open("w", encoding="utf-8", newline="\n")
            )
            for c in candidates
        }
        swap_files = (
            {
                c.name: stack.enter_context(
                    (output / f"{c.name}-links.jsonl").open(
                        "w", encoding="utf-8", newline="\n"
                    )
                )
                for c in candidates
            }
            if diagnostics
            else {}
        )
        logs = (
            stack.enter_context(
                (output / "revisions.jsonl").open("w", encoding="utf-8", newline="\n")
            )
            if diagnostics
            else None
        )
        for layout, public, _ in sequences(dataset, layouts):
            store, queries = load_binary_inputs(public)
            features: dict[str, tuple[Observation, ...]] = {}
            permuted: dict[str, tuple[Observation, ...]] = {}
            baseline_features: dict[str, dict[str, Sighting]] = {}
            for candidate in candidates:
                start = perf_counter()
                active_store = load_binary_inputs(public)[0] if diagnostics else store
                runner: Predictor
                if candidate.method in ("memory", "greedy") and isinstance(
                    candidate.settings, Settings
                ):
                    runner = MemoryRunner(
                        active_store,
                        prior,
                        candidate.settings,
                        greedy=candidate.method == "greedy",
                        permute_rgb=candidate.permute,
                        measurements=None
                        if diagnostics
                        else permuted
                        if candidate.permute
                        else features,
                    )
                elif candidate.method in (
                    "latest-view",
                    "last-sighting",
                ) and isinstance(candidate.settings, Gates):
                    baseline: Literal["latest-view", "last-sighting"] = (
                        "latest-view"
                        if candidate.method == "latest-view"
                        else "last-sighting"
                    )
                    runner = BaselineRunner(
                        active_store,
                        baseline,
                        prior,
                        candidate.settings,
                        None if diagnostics else baseline_features,
                    )
                else:
                    raise ValueError("method and settings do not agree")
                for i, request in enumerate(queries):
                    record = PredictionRecord(
                        room_id=public.name,
                        query_index=i,
                        prediction=runner.predict(request),
                    )
                    files[candidate.name].write(record.model_dump_json() + "\n")
                if diagnostics:
                    swap_files[candidate.name].write(
                        json.dumps(proposals(public, runner)) + "\n"
                    )
                    if logs is not None and isinstance(runner, MemoryRunner):
                        state = max(
                            runner.snapshots.values(),
                            key=lambda item: (item.latest_time, item.latest_id),
                        )
                        logs.write(
                            json.dumps(
                                {
                                    "method": candidate.name,
                                    "layout": layout,
                                    "episode": public.name,
                                    "revisions": [
                                        asdict(revision) for revision in state.revisions
                                    ],
                                    "pruned_frames": state.pruned_frames,
                                },
                                default=lambda item: item.model_dump(),
                            )
                            + "\n"
                        )
                runtime[candidate.name] += perf_counter() - start
    return {name: round(seconds, 3) for name, seconds in runtime.items()}


def _score(path: Path, dataset: Path, layouts: tuple[str, ...]) -> list[Scored]:
    return score_saved(path, dataset, layouts, sources=sequences(dataset, layouts))[0]


def _utility(rows: list[Scored]) -> float:
    # Equal weight to each type, rewarding supported correct answers and
    # abstention on unanswerable requests.
    total = 0.0
    for kind in KINDS:
        same = [row.outcome for row in rows if row.kind == kind]
        total += sum(
            (item.prediction != "unknown" and correct_answer(item, TOLERANCE))
            if item.answerable
            else item.prediction == "unknown"
            for item in same
        ) / len(same)
    return total / len(KINDS)


def calibrate(
    dataset: Path,
    layouts: tuple[str, ...],
    prior: SizePrior,
    output: Path,
    selected: Path,
) -> None:
    candidates = (
        Candidate(name="memory-default", method="memory", settings=Settings()),
        Candidate(
            name="memory-wide",
            method="memory",
            settings=Settings(
                within_distance=0.8,
                gap_appearance=0.33,
                current_window_ms=220,
                left_right_margin=0.10,
                minimum_confidence=0.47,
                appearance_weight=3.5,
            ),
        ),
        Candidate(
            name="memory-strict",
            method="memory",
            settings=Settings(
                within_distance=0.46,
                gap_appearance=0.17,
                current_window_ms=120,
                left_right_margin=0.18,
                minimum_confidence=0.68,
                appearance_weight=5.0,
                position_weight=0.22,
            ),
        ),
        *(
            Candidate(
                name=f"latest-{i}",
                method="latest-view",
                settings=Gates(quality=q, margin=m),
            )
            for i, (q, m) in enumerate(((0.0, 0.04), (0.45, 0.12), (0.62, 0.20)))
        ),
        *(
            Candidate(
                name=f"sighting-{i}",
                method="last-sighting",
                settings=Gates(
                    distance=d,
                    appearance=a,
                    quality=q,
                    margin=m,
                ),
            )
            for i, (d, a, q, m) in enumerate(
                (
                    (0.85, 0.2, 0.0, 0.04),
                    (0.55, 0.14, 0.45, 0.12),
                    (1.25, 0.26, 0.58, 0.20),
                )
            )
        ),
    )
    runtime = _predict(dataset, layouts, prior, output, candidates, diagnostics=False)
    values = {
        candidate.name: _utility(
            _score(output / f"{candidate.name}.jsonl", dataset, layouts)
        )
        for candidate in candidates
    }
    memory, latest, sight = (
        max((c for c in candidates if c.method == method), key=lambda c: values[c.name])
        for method in ("memory", "latest-view", "last-sighting")
    )
    if not (
        isinstance(memory.settings, Settings)
        and isinstance(latest.settings, Gates)
        and isinstance(sight.settings, Gates)
    ):
        raise ValueError("calibration selected incompatible settings")
    choice = Selected(
        memory=memory.settings,
        latest_view=latest.settings,
        last_sighting=sight.settings,
    )
    # Keep the settings shared with the greedy comparison.
    selected.write_text(choice.model_dump_json(indent=2) + "\n", encoding="utf-8")
    perm = Candidate(
        name="memory-rgb-permuted",
        method="memory",
        settings=choice.memory,
        permute=True,
    )
    _predict(dataset, layouts, prior, output, (perm,), diagnostics=False)
    original = _score(output / f"{memory.name}.jsonl", dataset, layouts)
    reordered = _score(output / f"{perm.name}.jsonl", dataset, layouts)
    changed = sum(
        a.outcome.prediction != b.outcome.prediction
        for a, b in zip(original, reordered, strict=True)
    )
    changed_answers = sum(
        a.outcome.prediction != b.outcome.prediction
        and (
            str(a.outcome.prediction) in ("True", "False", "left", "right", "unknown")
            or str(b.outcome.prediction)
            in ("True", "False", "left", "right", "unknown")
        )
        for a, b in zip(original, reordered, strict=True)
    )
    report = {
        "layouts": layouts,
        "objective": "macro supported correct or correct abstention",
        "trials": [
            {
                **c.model_dump(),
                "utility": values[c.name],
                "prediction_s": runtime[c.name],
            }
            for c in candidates
        ],
        "selected": [memory.name, latest.name, sight.name],
        "rgb_permutation": {
            "channels": [2, 0, 1],
            "queries": len(original),
            "different_exact_answers": changed,
            "different_discrete_or_abstention_answers": changed_answers,
            "normal_utility": _utility(original),
            "permuted_utility": _utility(reordered),
        },
    }
    _json(output / "calibration.json", report)
    print(json.dumps(report, indent=2))


def _reliability(rows: list[Scored]) -> list[dict[str, object]]:
    table = []
    for kind in ("all", *KINDS):
        for i in range(5):
            low, high = i / 5, (i + 1) / 5
            bucket = [
                r
                for r in rows
                if (kind == "all" or r.kind == kind)
                and r.outcome.prediction != "unknown"
                and low <= r.confidence
                and (r.confidence < high or i == 4)
            ]
            table.append(
                {
                    "kind": kind,
                    "low": low,
                    "high": high,
                    "answered": len(bucket),
                    "mean_confidence": sum(r.confidence for r in bucket) / len(bucket)
                    if bucket
                    else None,
                    "empirical_accuracy": sum(
                        correct_answer(r.outcome, TOLERANCE) for r in bucket
                    )
                    / len(bucket)
                    if bucket
                    else None,
                }
            )
    return table


def held_back(
    dataset: Path,
    layouts: tuple[str, ...],
    prior: SizePrior,
    output: Path,
    selected: Selected,
) -> None:
    candidates = (
        Candidate(name="memory", method="memory", settings=selected.memory),
        Candidate(name="greedy", method="greedy", settings=selected.memory),
        Candidate(
            name="latest-view", method="latest-view", settings=selected.latest_view
        ),
        Candidate(
            name="last-sighting",
            method="last-sighting",
            settings=selected.last_sighting,
        ),
    )
    runtime = _predict(dataset, layouts, prior, output, candidates, diagnostics=True)
    weights = room_weights(len(layouts), 1000, 70291)
    results: dict[str, dict[str, Results]] = {}
    reliability = {}
    for candidate in candidates:
        rows = _score(output / f"{candidate.name}.jsonl", dataset, layouts)
        results[candidate.name] = {
            kind: evaluate(
                rows if kind == "all" else [row for row in rows if row.kind == kind],
                layouts,
                weights,
                TOLERANCE,
            )
            for kind in ("all", *KINDS)
        }
        reliability[candidate.name] = _reliability(rows)
    swaps = score_swaps(
        {
            candidate.name: output / f"{candidate.name}-links.jsonl"
            for candidate in candidates
        },
        sequences(dataset, layouts),
        layouts,
        weights,
    )
    peak = None
    if sys.platform == "linux":
        import resource

        peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)
    summary = {
        "layouts": layouts,
        "prediction_s": runtime,
        "cpu_peak_rss_mib": peak,
        "peak_gpu_memory_mib": 0,
        "position_tolerance_m": TOLERANCE,
        "results": {
            method: {
                kind: {
                    key: value for key, value in asdict(item).items() if key != "curve"
                }
                for kind, item in kinds.items()
            }
            for method, kinds in results.items()
        },
    }
    _json(output / "summary.json", summary)
    _json(output / "reliability.json", reliability)
    _json(output / "identity-swaps.json", swaps)
    table = results_table(results)
    (output / "results.md").write_text(table, encoding="utf-8")
    print(table, end="")
    print(
        json.dumps(
            {"prediction_s": runtime, "cpu_peak_rss_mib": peak, "swaps": swaps},
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "held-back"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark_v3"))
    parser.add_argument(
        "--selected", type=Path, default=Path("configs/memory_dev_selected.json")
    )
    args = parser.parse_args()
    fits, held = layout_split(dev_rooms(args.config / "dev.json"))
    prior = SizePrior.model_validate_json(
        (args.config / "size_prior.json").read_bytes()
    )
    if args.phase == "calibrate":
        calibrate(args.dataset, fits, prior, args.output, args.selected)
    else:
        held_back(
            args.dataset,
            held,
            prior,
            args.output,
            Selected.model_validate_json(args.selected.read_bytes()),
        )


if __name__ == "__main__":
    main()
