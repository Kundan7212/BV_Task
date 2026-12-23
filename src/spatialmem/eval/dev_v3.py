"""Score v3 dev baselines at the task tolerance and its sensitivity values."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from spatialmem.baselines.observations import SizePrior
from spatialmem.baselines.predict import BASELINES, BaselineRunner
from spatialmem.baselines.records import PredictionRecord
from spatialmem.data.inputs import load_binary_inputs
from spatialmem.data.synthetic.v3.generate import Manifest, generate
from spatialmem.data.synthetic.v3.scene import read_palettes
from spatialmem.eval.dev import Settings, results_table
from spatialmem.eval.metadata import dev_rooms, sequences
from spatialmem.eval.risk import Results, evaluate, room_weights
from spatialmem.eval.scorer import KINDS, score_saved


class V3Settings(Settings):
    sensitivity_tolerances_m: tuple[float, ...]


def run(dataset: Path, config: Path, output: Path) -> str:
    manifest_path = config / "dev.json"
    layouts = dev_rooms(manifest_path)
    settings = V3Settings.model_validate_json((config / "scoring.json").read_bytes())
    prior = SizePrior.model_validate_json((config / "size_prior.json").read_bytes())
    if not dataset.exists():
        manifest = Manifest.model_validate_json(manifest_path.read_bytes())
        generate(manifest, read_palettes(config / "appearance.json").dev, dataset)
    locations = tuple(sequences(dataset, layouts))
    weights = room_weights(
        len(layouts), settings.bootstrap_replicates, settings.bootstrap_seed
    )
    all_results: dict[float, dict[str, dict[str, Results]]] = {
        tolerance: {} for tolerance in settings.sensitivity_tolerances_m
    }
    runtime = {}
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dev-v3-", dir=output) as directory:
        staged = Path(directory)
        for method in BASELINES:
            predictions = staged / f"{method}.jsonl"
            started = perf_counter()
            with predictions.open("w", encoding="utf-8", newline="\n") as stream:
                for _, public, _ in locations:
                    store, queries = load_binary_inputs(public)
                    runner = BaselineRunner(store, method, prior)
                    for i, query in enumerate(queries):
                        row = PredictionRecord(
                            room_id=public.name,
                            query_index=i,
                            prediction=runner.predict(query),
                        )
                        stream.write(row.model_dump_json() + "\n")
            predicted = perf_counter()
            scored, _ = score_saved(predictions, dataset, layouts, sources=locations)
            for tolerance, results in all_results.items():
                results[method] = {
                    kind: evaluate(
                        scored
                        if kind == "all"
                        else [row for row in scored if row.kind == kind],
                        layouts,
                        weights,
                        tolerance,
                    )
                    for kind in ("all", *KINDS)
                }
            runtime[method] = {
                "prediction_s": round(predicted - started, 3),
                "scoring_s": round(perf_counter() - predicted, 3),
            }

        table = "# Benchmark v3 dev baseline results\n"
        for tolerance, results in all_results.items():
            table += f"\n## Position tolerance {tolerance:.2f} m\n\n" + results_table(
                results
            )
        (staged / "results.md").write_text(table, encoding="utf-8")
        with (staged / "risk-coverage.csv").open(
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
            for model_name, by_kind in all_results[settings.position_tolerance_m].items():
                for kind, result in by_kind.items():
                    for point in result.curve:
                        writer.writerow(
                            [
                                model_name,
                                kind,
                                point.min_confidence,
                                point.answered,
                                point.coverage.value,
                                *(point.coverage.ci95 or (None, None)),
                                point.risk.value,
                                *(point.risk.ci95 or (None, None)),
                            ]
                        )
        summary = {
            "settings": settings.model_dump(),
            "size_prior": prior.model_dump(),
            "device": "cpu",
            "peak_gpu_memory_mib": 0,
            "runtime": runtime,
            "layouts": len(layouts),
            "episodes": len(locations),
            "results": {
                str(tolerance): {
                    method: {
                        kind: {
                            key: value
                            for key, value in asdict(result).items()
                            if key != "curve"
                        }
                        for kind, result in kinds.items()
                    }
                    for method, kinds in per_method.items()
                }
                for tolerance, per_method in all_results.items()
            },
        }
        (staged / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        for file in staged.iterdir():
            file.replace(output / file.name)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path("datasets/benchmark-v3-dev")
    )
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark_v3"))
    parser.add_argument("--output", type=Path, default=Path("results/benchmark-v3"))
    args = parser.parse_args()
    print(run(args.dataset, args.config, args.output), end="")


if __name__ == "__main__":
    main()
