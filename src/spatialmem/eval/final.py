"""Evaluate all four frozen methods on an already materialized v3 split."""

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

from spatialmem.baselines.records import PredictionRecord
from spatialmem.data.arrays import ArrayFrame
from spatialmem.data.inputs import load_binary_inputs
from spatialmem.data.store import CausalStore
from spatialmem.eval.frozen import CONFIG, FREEZE, HASHES, FrozenPredictor, load_frozen
from spatialmem.eval.future_audit import check_episode
from spatialmem.eval.memory_repair import METHODS, Method, _table
from spatialmem.eval.metadata import dev_rooms, layout_split, sequences
from spatialmem.eval.metrics import correct_answer, strictly_correct
from spatialmem.eval.repair_scores import TOLERANCE, rank, report
from spatialmem.eval.risk import room_weights
from spatialmem.eval.scorer import KINDS, score_saved
from spatialmem.eval.swaps import proposals, score_swaps


def _write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _layouts(split: str) -> tuple[str, ...]:
    if split == "previously-seen":
        return layout_split(dev_rooms(CONFIG / "dev.json"))[1]
    manifest = json.loads((CONFIG / "test.json").read_text(encoding="utf-8"))
    if manifest["split"] != "test" or manifest["version"] != 3:
        raise ValueError("invalid v3 test manifest")
    return tuple(str(row["room_id"]) for row in manifest["rooms"])


def _peak_rss() -> float | None:
    if sys.platform in ("linux", "darwin"):
        import resource

        divisor = 1024 if sys.platform == "linux" else 1024**2
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor, 2)
    if sys.platform == "win32":
        try:
            output = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    f"(Get-Process -Id {os.getpid()}).PeakWorkingSet64",
                ],
                text=True,
            )
            return round(int(output.strip()) / 1024**2, 2)
        except (OSError, ValueError, subprocess.CalledProcessError):
            return None
    return None


def _worker(
    dataset: Path, layouts: tuple[str, ...], output: Path, method: Method
) -> None:
    selected, prior, likelihoods = load_frozen()
    setting = next(row for row in selected.methods if row.candidate.method == method)

    def make(store: CausalStore[ArrayFrame]) -> FrozenPredictor:
        return FrozenPredictor(store, setting, prior, likelihoods)

    start = perf_counter()
    with (
        (output / f"{method}-raw.jsonl").open("w", encoding="utf-8") as raw_file,
        (output / f"{method}.jsonl").open("w", encoding="utf-8") as op_file,
        (output / f"{method}-links.jsonl").open("w", encoding="utf-8") as links,
    ):
        for _, public, _ in sequences(dataset, layouts):
            store, queries = load_binary_inputs(public)
            runner = make(store)
            for i, query in enumerate(queries):
                raw = runner.predict(query)
                op = runner.operating(query, raw)
                expected = (
                    raw.answer if raw.confidence >= setting.threshold else "unknown"
                )
                if op.answer != expected:
                    raise ValueError(
                        f"{method} operating answer changed for {public.name}:{i}"
                    )
                for stream, answer in ((raw_file, raw), (op_file, op)):
                    stream.write(
                        PredictionRecord(
                            room_id=public.name, query_index=i, prediction=answer
                        ).model_dump_json()
                        + "\n"
                    )
            links.write(json.dumps(proposals(public, runner)) + "\n")
    prediction_s = round(perf_counter() - start, 3)
    peak = _peak_rss()
    start = perf_counter()
    audit: Counter[str] = Counter()
    for _, public, _ in sequences(dataset, layouts):
        store, queries = load_binary_inputs(public)
        audit.update(check_episode(store, queries, make))
    _write(
        output / f"{method}-run.json",
        {
            "prediction_and_swap_proposals_s": prediction_s,
            "prediction_peak_cpu_rss_mib": peak,
            "future_audit_s": round(perf_counter() - start, 3),
            "future_queries_checked": dict(audit),
            "future_mutations_per_query": ["add", "modify", "delete"],
            "future_changed_answers": 0,
            "future_payload_reads": 0,
            "peak_gpu_memory_mib": 0,
        },
    )


def _score(dataset: Path, layouts: tuple[str, ...], output: Path, split: str) -> None:
    selected, _, _ = load_frozen()
    results: dict[str, dict[str, object]] = {}
    with (output / "risk-coverage.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            (
                "method",
                "kind",
                "answered",
                "coverage",
                "strict_risk",
                "risk",
                "rank_cutoff",
            )
        )
        for item in selected.methods:
            method = item.candidate.method
            rows, _ = score_saved(
                output / f"{method}-raw.jsonl",
                dataset,
                layouts,
                sources=sequences(dataset, layouts),
            )
            results[method] = report(rows, item.threshold, layouts)
            for kind in ("all", *KINDS):
                n, ordered = rank(rows, kind)
                writer.writerow((method, kind, 0, 0.0, "", "", ""))
                wrong = strict_wrong = 0
                for j, (_, row) in enumerate(ordered, start=1):
                    wrong += not correct_answer(row.outcome, TOLERANCE)
                    strict_wrong += not strictly_correct(row.outcome, TOLERANCE)
                    writer.writerow(
                        (
                            method,
                            kind,
                            j,
                            j / n,
                            strict_wrong / j,
                            wrong / j,
                            row.confidence,
                        )
                    )
    swaps = score_swaps(
        {method: output / f"{method}-links.jsonl" for method in METHODS},
        sequences(dataset, layouts),
        layouts,
        room_weights(len(layouts), 1000, 70291),
    )
    runtime = {
        method: json.loads((output / f"{method}-run.json").read_text(encoding="utf-8"))
        for method in METHODS
    }
    summary = {
        "split": split,
        "freeze": FREEZE,
        "layouts": layouts,
        "frozen_config_sha256": {
            path.as_posix(): digest for path, digest in HASHES.items()
        },
        "position_tolerance_m": TOLERANCE,
        "last_seen_timestamp_tolerance_ms": 0,
        "strict_accuracy_added": "after review of e0bdd19 and before test evaluation",
        "results": results,
        "identity_swaps": swaps,
        "runtime_and_future_audit": runtime,
    }
    _write(output / "summary.json", summary)
    _write(output / "identity-swaps.json", swaps)
    table = _table(
        results, "previously seen dev" if split == "previously-seen" else "test"
    )
    table = table.replace("# Memory repair", "# Frozen evaluation", 1)
    (output / "results.md").write_text(table, encoding="utf-8")
    print(table, end="")
    print(
        json.dumps(
            {"identity_swaps": swaps, "runtime_and_future_audit": runtime}, indent=2
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("previously-seen", "test"), required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--worker", choices=METHODS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    layouts = _layouts(args.split)
    if (
        not (args.dataset / "inputs").is_dir()
        or not (args.dataset / "private").is_dir()
    ):
        parser.error("expected an existing v3 dataset with inputs/ and private/")
    if args.worker:
        _worker(args.dataset, layouts, args.output, args.worker)
        return
    if args.score_only:
        saved = json.loads((args.output / "run.json").read_text(encoding="utf-8"))
        if saved != {"freeze": FREEZE, "split": args.split, "layouts": list(layouts)}:
            parser.error("saved predictions belong to a different freeze or split")
    else:
        load_frozen()
        args.output.mkdir(parents=True, exist_ok=False)
        _write(
            args.output / "run.json",
            {"freeze": FREEZE, "split": args.split, "layouts": layouts},
        )
        for method in METHODS:
            print(
                f"Evaluating {method} on {len(layouts)} {args.split} layouts",
                flush=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "spatialmem.eval.final",
                    "--split",
                    args.split,
                    "--dataset",
                    str(args.dataset),
                    "--output",
                    str(args.output),
                    "--worker",
                    method,
                ],
                check=True,
            )
    _score(args.dataset, layouts, args.output, args.split)


if __name__ == "__main__":
    main()
