"""Extract public frames for failures and an overturn on previously seen dev."""

import argparse
import json
from dataclasses import asdict
from math import dist
from pathlib import Path

import numpy as np

from spatialmem.baselines.records import PredictionRecord
from spatialmem.data.arrays import ArrayFrame
from spatialmem.data.inputs import load_binary_inputs
from spatialmem.data.store import QueryFrames
from spatialmem.eval.frozen import CONFIG, FREEZE, FrozenPredictor, load_frozen
from spatialmem.eval.metadata import dev_rooms, layout_split, sequences
from spatialmem.eval.metrics import Outcome, correct_answer
from spatialmem.eval.repair_examples import _png
from spatialmem.eval.repair_scores import TOLERANCE
from spatialmem.eval.scorer import score_saved
from spatialmem.memory.model import MemoryRunner
from spatialmem.query.records import Answer, LastSeen, LastSeenQuery, Query


def _write(path: Path, data: object) -> None:
    path.write_text(
        json.dumps(data, indent=2, default=lambda record: record.model_dump()) + "\n",
        encoding="utf-8",
    )


def _records(path: Path) -> list[PredictionRecord]:
    with path.open(encoding="utf-8") as stream:
        return [PredictionRecord.model_validate_json(line) for line in stream]


def _anchors(query: Query) -> set[str]:
    return (
        {query.a.frame_id}
        if isinstance(query, LastSeenQuery)
        else {query.a.frame_id, query.b.frame_id}
    )


def _images(
    dest: Path, stem: str, view: QueryFrames[ArrayFrame], frames: set[str]
) -> list[dict[str, str | int]]:
    output: list[dict[str, str | int]] = []
    for frame_id in view.frame_ids():
        if frame_id in frames:
            frame = view.frame(frame_id)
            name = f"{stem}-{len(output) + 1}.png"
            (dest / name).write_bytes(_png(frame.rgb))
            output.append(
                {"frame_id": frame_id, "timestamp": frame.timestamp, "image": name}
            )
    return output


def _category(kind: str, row: Outcome) -> str | None:
    if row.prediction == "unknown" or correct_answer(row, TOLERANCE):
        return None
    if kind == "same_object" and row.true_answer is False and row.prediction is True:
        return "identity-false-merge"
    if kind == "same_object" and row.true_answer is True and row.prediction is False:
        return "identity-false-split"
    if kind == "left_right":
        return "left-right"
    if (
        kind == "last_seen"
        and isinstance(row.true_answer, LastSeen)
        and isinstance(row.prediction, LastSeen)
        and row.true_answer.timestamp == row.prediction.timestamp
    ):
        return "last-seen-position"
    return None


def failures(
    dataset: Path, results: Path, dest: Path, layouts: tuple[str, ...]
) -> None:
    memory, greedy = (
        _records(results / f"{method}.jsonl") for method in ("memory", "greedy")
    )
    sources = tuple(sequences(dataset, layouts))
    paths = {public.name: public for _, public, _ in sources}
    scored, _ = score_saved(results / "memory.jsonl", dataset, layouts, sources=sources)
    alternatives, _ = score_saved(
        results / "greedy.jsonl", dataset, layouts, sources=sources
    )
    candidates: dict[str, list[tuple[bool, float, int]]] = {}
    for i, (a, b, raw) in enumerate(zip(scored, alternatives, memory, strict=True)):
        category = _category(a.kind, a.outcome)
        if category:
            candidates.setdefault(category, []).append(
                (correct_answer(b.outcome, TOLERANCE), raw.prediction.confidence, i)
            )
    used = set()
    for category in (
        "identity-false-merge",
        "identity-false-split",
        "left-right",
        "last-seen-position",
    ):
        pool = candidates.get(category, [])
        if not pool:
            raise ValueError(f"no real failure found for {category}")
        _, _, i = max(
            pool, key=lambda r: (memory[r[2]].room_id not in used, r[0], r[1], -r[2])
        )
        m, g = memory[i], greedy[i]
        if (m.room_id, m.query_index) != (g.room_id, g.query_index):
            raise ValueError("predictions are not paired")
        used.add(m.room_id)
        store, queries = load_binary_inputs(paths[m.room_id])
        query = queries[m.query_index]
        view = store.for_query(query)
        row = scored[i].outcome
        error = (
            dist(row.prediction.position, row.true_answer.position)
            if isinstance(row.prediction, LastSeen)
            and isinstance(row.true_answer, LastSeen)
            else None
        )
        truth = (
            row.true_answer.model_dump()
            if isinstance(row.true_answer, LastSeen)
            else row.true_answer
        )
        keys = _anchors(query) | set(m.prediction.supporting_frame_ids)
        if query.kind == "left_right":
            keys.add(view.latest_info().frame_id)
        _write(
            dest / f"{category}.json",
            {
                "layout": scored[i].room_id,
                "episode": m.room_id,
                "query_index": m.query_index,
                "query": query.model_dump(),
                "true_answer": truth,
                "answerable": row.answerable,
                "position_error_m": error,
                "memory": m.prediction.model_dump(),
                "greedy": g.prediction.model_dump(),
                "frames": _images(dest, category, view, keys),
            },
        )
        print(f"{category}: {m.room_id}:{m.query_index}")


def _sample(
    sample: Path,
    episode: str,
    view: QueryFrames[ArrayFrame],
    queries: tuple[Query, ...],
) -> None:
    arrays = sample / "arrays"
    arrays.mkdir(parents=True, exist_ok=False)
    with (sample / "frames.jsonl").open("w", encoding="utf-8") as metadata:
        for frame in view.frames():
            metadata.write(frame.model_dump_json(exclude={"rgb", "depth"}) + "\n")
            np.savez_compressed(
                arrays / f"{frame.frame_id}.npz", rgb=frame.rgb, depth=frame.depth
            )
    (sample / "queries.jsonl").write_text(
        "".join(query.model_dump_json() + "\n" for query in queries), encoding="utf-8"
    )
    _write(sample / "source.json", {"split": "previously seen dev", "episode": episode})


def overturn(
    dataset: Path, results: Path, dest: Path, sample: Path, layouts: tuple[str, ...]
) -> None:
    selected, prior, likelihoods = load_frozen()
    config = next(
        item for item in selected.methods if item.candidate.method == "memory"
    )
    sources = tuple(sequences(dataset, layouts))
    read = score_saved(results / "memory.jsonl", dataset, layouts, sources=sources)[0]
    operating = _records(results / "memory.jsonl")
    correct = {
        (p.room_id, p.query_index): row.outcome.true_answer
        for row, p in zip(read, operating, strict=True)
        if row.kind == "same_object"
        and isinstance(row.outcome.prediction, bool)
        and correct_answer(row.outcome, TOLERANCE)
    }
    for _, public, _ in sources:
        store, queries = load_binary_inputs(public)
        runner = FrozenPredictor(store, config, prior, likelihoods)
        assert isinstance(runner.runner, MemoryRunner)
        for index, later in enumerate(queries):
            truth = correct.get((public.name, index))
            if not isinstance(truth, bool) or later.kind != "same_object":
                continue
            view = store.for_query(later)
            after_anchors = max(view.frame(key).timestamp for key in _anchors(later))
            for t in sorted(
                {
                    frame.timestamp
                    for frame in view.frames()
                    if after_anchors <= frame.timestamp < later.t
                }
            ):
                earlier = later.model_copy(update={"t": t})
                first = runner.predict(earlier)
                if first.answer is not (not truth):
                    continue
                final = runner.operating(later)
                refs = {later.a, later.b}
                state = runner.runner.inspect(later)
                starts = {
                    state.tracks[state.refs[ref]].observations[0].ref
                    for ref in refs
                    if ref in state.refs
                }
                revisions = [
                    r
                    for r in state.revisions
                    if t < view.frame(r.frame_id).timestamp <= later.t
                    and (
                        r.tracklet in starts
                        or r.previous in starts
                        or r.current in starts
                    )
                ]
                if final.answer is not truth or not revisions:
                    continue
                _save_overturn(
                    dest,
                    sample,
                    public.name,
                    index,
                    earlier,
                    later,
                    runner.runner.predict(earlier, unthresholded=True),
                    runner.operating(earlier),
                    final,
                    truth,
                    view,
                    [asdict(r) for r in revisions],
                    queries,
                )
                return
    raise ValueError(
        "no earlier raw identity overturned by a correct operating answer was found"
    )


def _save_overturn(
    dest: Path,
    sample: Path,
    episode: str,
    index: int,
    earlier: Query,
    later: Query,
    first: Answer,
    first_operating: Answer,
    final: Answer,
    truth: bool,
    view: QueryFrames[ArrayFrame],
    revisions: list[dict[str, object]],
    queries: tuple[Query, ...],
) -> None:
    ids = (
        _anchors(later)
        | set(first.supporting_frame_ids)
        | set(final.supporting_frame_ids)
    )
    ids.update(str(r["frame_id"]) for r in revisions)
    _write(
        dest / "overturn.json",
        {
            "episode": episode,
            "query_index": index,
            "true_answer": truth,
            "earlier_query": earlier.model_dump(),
            "later_query": later.model_dump(),
            "earlier_raw": first.model_dump(),
            "earlier_operating": first_operating.model_dump(),
            "later": final.model_dump(),
            "revisions": revisions,
            "frames": _images(dest, "overturn", view, ids),
        },
    )
    extras = tuple(
        query
        for kind in ("left_right", "last_seen")
        for query in [
            next((q for q in queries if q.kind == kind and q.t <= later.t), None)
        ]
        if query is not None
    )
    _sample(sample, episode, view, (earlier, later, *extras))
    print(f"overturn: {episode}:{index}, {earlier.t} ms → {later.t} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    args = parser.parse_args()
    marker = json.loads((args.results / "run.json").read_text(encoding="utf-8"))
    layouts = layout_split(dev_rooms(CONFIG / "dev.json"))[1]
    if marker != {
        "freeze": FREEZE,
        "split": "previously-seen",
        "layouts": list(layouts),
    }:
        parser.error("examples require the frozen previously seen dev evaluation")
    args.output.mkdir(parents=True, exist_ok=True)
    failures(args.dataset, args.results, args.output, layouts)
    overturn(args.dataset, args.results, args.output, args.sample, layouts)


if __name__ == "__main__":
    main()
