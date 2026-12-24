"""Reproduce the c86f0a9 memory review from calibration layouts only."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from math import exp
from pathlib import Path
from unittest.mock import patch

import numpy as np

from spatialmem.baselines.observations import SizePrior
from spatialmem.baselines.records import PredictionRecord
from spatialmem.data.inputs import load_binary_inputs
from spatialmem.eval.memory_dev import Selected
from spatialmem.eval.metadata import dev_rooms, layout_split, sequences
from spatialmem.eval.metrics import summarize
from spatialmem.eval.scorer import score_saved
from spatialmem.memory.appearance import appearance_distance
from spatialmem.memory.model import MemoryRunner, Snapshot, World


def run(dataset: Path, output: Path) -> dict[str, object]:
    config = Path("configs/benchmark_v3")
    layouts, _ = layout_split(dev_rooms(config / "dev.json"))
    prior = SizePrior.model_validate_json((config / "size_prior.json").read_bytes())
    settings = Selected.model_validate_json(
        Path("configs/memory_dev_selected.json").read_bytes()
    )
    output.mkdir(parents=True, exist_ok=True)
    distances: dict[str, list[float]] = defaultdict(list)
    sizes: Counter[str] = Counter()
    original = Snapshot.weighted

    def sharpen(snapshot: Snapshot) -> tuple[tuple[World, float], ...]:
        weights = [
            exp((snapshot.worlds[0].cost - world.cost) / 0.1)
            for world in snapshot.worlds
        ]
        total = sum(weights)
        return tuple(
            (world, weight / total)
            for world, weight in zip(snapshot.worlds, weights, strict=True)
        )

    methods = ("reference", "temperature-0.1", "greedy")
    for method in methods:
        with (
            (output / f"{method}.jsonl").open(
                "w", encoding="utf-8", newline="\n"
            ) as stream,
            patch.object(
                Snapshot,
                "weighted",
                sharpen if method == "temperature-0.1" else original,
            ),
        ):
            for _, public, private in sequences(dataset, layouts):
                store, queries = load_binary_inputs(public)
                runner = MemoryRunner(
                    store, prior, settings.memory, greedy=method == "greedy"
                )
                for i, query in enumerate(queries):
                    answer = runner.predict(query)
                    stream.write(
                        PredictionRecord(
                            room_id=public.name, query_index=i, prediction=answer
                        ).model_dump_json()
                        + "\n"
                    )
                    if method == "reference" and answer.answer != "unknown":
                        sizes["answered"] += 1
                        prefix = store.for_query(query).frame_ids()
                        sizes["all_frames_cited"] += set(prefix) == set(
                            answer.supporting_frame_ids
                        )
                        sizes["available_frames"] += len(prefix)
                        sizes["cited_frames"] += len(answer.supporting_frame_ids)
                if method != "reference":
                    continue
                # Scorer-only identity lookup. The runner receives public inputs.
                identity = {}
                with (private / "oracle_boxes.jsonl").open(encoding="utf-8") as truth:
                    for row in map(json.loads, truth):
                        for obj in row["objects"]:
                            identity[row["frame_id"], obj["det_id"]] = obj["instance"]
                snapshots = sorted(
                    runner.snapshots.values(), key=lambda s: s.latest_time
                )
                initial_visit = (
                    snapshots[0].tracks[0].visit if snapshots[0].tracks else None
                )
                if initial_visit is None:
                    continue
                paired = [
                    s
                    for s in snapshots
                    if any(t.visit != initial_visit for t in s.tracks)
                ]
                if not paired:
                    continue
                for stage, state in (("first", paired[0]), ("last", paired[-1])):
                    for a in state.tracks:
                        if a.visit != initial_visit:
                            continue
                        for b in state.tracks:
                            if b.visit == initial_visit:
                                continue
                            ra, rb = a.observations[0].ref, b.observations[0].ref
                            x, y = (
                                identity.get((ra.frame_id, ra.det_id)),
                                identity.get((rb.frame_id, rb.det_id)),
                            )
                            if {x, y} <= {"a", "b"}:
                                distances[
                                    f"{stage}/{'same' if x == y else 'lookalike'}"
                                ].append(
                                    appearance_distance(a.appearance, b.appearance)
                                )
    scores = {}
    for method in methods:
        rows, _ = score_saved(
            output / f"{method}.jsonl",
            dataset,
            layouts,
            sources=sequences(dataset, layouts),
        )
        scores[method] = asdict(
            summarize(
                [r.outcome for r in rows if r.kind == "same_object"],
                position_tolerance_m=0.33,
            )
        )
    report: dict[str, object] = {
        "source_commit": "c86f0a9",
        "layouts": layouts,
        "citation_counts": dict(sizes),
        "descriptor_distances": {
            key: {
                "pairs": len(values),
                "median": float(np.median(values)),
                "appearance_gate_passed": sum(
                    v <= settings.memory.gap_appearance for v in values
                ),
            }
            for key, values in sorted(distances.items())
        },
        "same_object": scores,
    }
    (output / "review.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.dataset, args.output), indent=2))


if __name__ == "__main__":
    main()
