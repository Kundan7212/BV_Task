"""Run the single scoring ablation and cite-only replay audit on calibration."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from spatialmem.baselines.observations import SizePrior
from spatialmem.baselines.records import PredictionRecord
from spatialmem.data.inputs import load_binary_inputs
from spatialmem.data.store import CausalStore
from spatialmem.eval.memory_repair import Selection
from spatialmem.eval.metadata import dev_rooms, layout_split, sequences
from spatialmem.eval.repair_scores import report
from spatialmem.eval.scorer import score_saved
from spatialmem.matching.likelihood import Likelihoods
from spatialmem.memory.model import MemoryRunner, Settings
from spatialmem.query.records import LastSeenQuery


def _write(path: Path, value: object) -> None:
    result = json.dumps(value, indent=2) + "\n"
    path.write_text(result, encoding="utf-8")
    print(result, end="")


def experiment(
    dataset: Path,
    layouts: tuple[str, ...],
    prior: SizePrior,
    settings: Settings,
    likelihoods: Likelihoods,
    output: Path,
) -> None:
    paths = {name: output / f"{name}.jsonl" for name in ("world_mass", "direct_pair")}
    with (
        paths["world_mass"].open("w", encoding="utf-8") as reference,
        paths["direct_pair"].open("w", encoding="utf-8") as trial,
    ):
        for _, public, _ in sequences(dataset, layouts):
            store, queries = load_binary_inputs(public)
            runner = MemoryRunner(
                store,
                prior,
                settings.model_copy(update={"same_object_score": "world_mass"}),
                likelihoods=likelihoods,
            )
            direct = MemoryRunner(
                store,
                prior,
                settings.model_copy(update={"same_object_score": "direct_pair"}),
                likelihoods=likelihoods,
                measurements=runner.measurements,
            )
            for i, query in enumerate(queries):
                a = runner.predict(query, unthresholded=True, compact_citations=False)
                b = direct.predict(query, unthresholded=True, compact_citations=False)
                if a.answer != b.answer or (query.kind != "same_object" and a != b):
                    raise ValueError(
                        "pair-score ablation changed the raw answer or other types"
                    )
                for stream, answer in ((reference, a), (trial, b)):
                    stream.write(
                        PredictionRecord(
                            room_id=public.name, query_index=i, prediction=answer
                        ).model_dump_json()
                        + "\n"
                    )
    results = {}
    for name, path in paths.items():
        rows, _ = score_saved(
            path, dataset, layouts, sources=sequences(dataset, layouts)
        )
        row = report(rows, settings.minimum_confidence, layouts)["same_object"]
        if not isinstance(row, dict):
            raise TypeError("expected same-object report")
        results[name] = row
    old, new = results["world_mass"], results["direct_pair"]
    old80, new80 = old["matched"]["0.8"], new["matched"]["0.8"]
    keep = (
        old80 is not None
        and new80 is not None
        and new80["accuracy"] > old80["accuracy"]
        and new["operating"]["correct_abstentions"]
        >= old["operating"]["correct_abstentions"]
    )
    _write(
        output / "experiment.json",
        {
            "layouts": layouts,
            "operating_threshold": settings.minimum_confidence,
            "same_object": results,
            "selected": "direct_pair" if keep else "world_mass",
        },
    )


def audit(
    dataset: Path,
    layouts: tuple[str, ...],
    prior: SizePrior,
    settings: Settings,
    likelihoods: Likelihoods,
    output: Path,
) -> None:
    groups: dict[str, list[tuple[int, int, bool]]] = defaultdict(list)
    with (output / "citation-replays.jsonl").open("w", encoding="utf-8") as stream:
        for _, public, _ in sequences(dataset, layouts):
            store, queries = load_binary_inputs(public)
            runner = MemoryRunner(store, prior, settings, likelihoods=likelihoods)
            for i, query in enumerate(queries):
                answer = runner.predict(query)
                if answer.answer == "unknown":
                    continue
                view = store.for_query(query)
                keep = set(answer.supporting_frame_ids) | {query.a.frame_id}
                if not isinstance(query, LastSeenQuery):
                    keep.add(query.b.frame_id)
                restricted = view.restrict(keep)
                replay = MemoryRunner(
                    CausalStore(restricted.frames(), restricted.frame),
                    prior,
                    settings,
                    likelihoods=likelihoods,
                ).predict(query, compact_citations=False)
                same = answer.answer == replay.answer
                row = len(answer.supporting_frame_ids), len(view.frame_ids()), same
                groups["all"].append(row)
                groups[query.kind].append(row)
                stream.write(
                    json.dumps(
                        {
                            "episode": public.name,
                            "query_index": i,
                            "prediction": answer.model_dump(),
                            "replay": replay.model_dump(),
                            "available": row[1],
                            "matches": same,
                        }
                    )
                    + "\n"
                )
    _write(
        output / "citations.json",
        {
            "layouts": layouts,
            "same_object_score": settings.same_object_score,
            "answered": {
                kind: {
                    "queries": len(rows),
                    "same_answer_on_replay": sum(same for _, _, same in rows),
                    "median_cited": median(n for n, _, _ in rows),
                    "median_available": median(total for _, total, _ in rows),
                    "all_frames_cited": sum(n == total for n, total, _ in rows),
                }
                for kind, rows in groups.items()
            },
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("experiment", "citations"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = Path("configs/benchmark_v3")
    layouts, _ = layout_split(dev_rooms(config / "dev.json"))
    prior = SizePrior.model_validate_json((config / "size_prior.json").read_bytes())
    likelihoods = Likelihoods.model_validate_json(
        Path("configs/memory_association.json").read_bytes()
    )
    selection = Selection.model_validate_json(
        Path("configs/memory_repair_selected.json").read_bytes()
    )
    selected = next(
        item for item in selection.methods if item.candidate.method == "memory"
    )
    settings = Settings.model_validate(selected.candidate.structural).model_copy(
        update={"minimum_confidence": selected.threshold}
    )
    run = experiment if args.phase == "experiment" else audit
    run(args.dataset, layouts, prior, settings, likelihoods, args.output)


if __name__ == "__main__":
    main()
