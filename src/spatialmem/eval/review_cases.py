"""Export a frozen raw disagreement and look for answered identity reversals on dev."""

import argparse
from dataclasses import asdict
from pathlib import Path

from spatialmem.data.inputs import load_binary_inputs
from spatialmem.eval.final_examples import _anchors, _images, _records, _sample, _write
from spatialmem.eval.frozen import CONFIG, FrozenPredictor, load_frozen
from spatialmem.eval.metadata import dev_rooms, layout_split, sequences
from spatialmem.eval.scorer import score_saved
from spatialmem.memory.model import MemoryRunner
from spatialmem.query.records import SameObjectQuery


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    layouts = layout_split(dev_rooms(CONFIG / "dev.json"))[1]
    sources = tuple(sequences(args.dataset, layouts))
    records = _records(args.results / "memory-raw.jsonl")
    alternatives = _records(args.results / "greedy-raw.jsonl")
    scored = score_saved(
        args.results / "memory-raw.jsonl", args.dataset, layouts, sources=sources
    )[0]
    labels = {
        (row.room_id, row.query_index): item.outcome
        for row, item in zip(records, scored, strict=True)
    }
    paths = {public.name: public for _, public, _ in sources}
    selected, prior, likelihoods = load_frozen()
    config = next(row for row in selected.methods if row.candidate.method == "memory")
    greedy_config = next(
        row for row in selected.methods if row.candidate.method == "greedy"
    )
    disagreements = []
    for m, g in zip(records, alternatives, strict=True):
        key = m.room_id, m.query_index
        if key != (g.room_id, g.query_index):
            raise ValueError("raw prediction keys differ")
        if (
            isinstance(m.prediction.answer, bool)
            and isinstance(g.prediction.answer, bool)
            and m.prediction.answer != g.prediction.answer
        ):
            disagreements.append((m, g, labels[key]))
    m, g, truth = max(
        disagreements,
        key=lambda item: (
            item[2].answerable,
            min(item[0].prediction.confidence, item[1].prediction.confidence),
        ),
    )
    store, queries = load_binary_inputs(paths[m.room_id])
    query = queries[m.query_index]
    assert isinstance(query, SameObjectQuery)
    view = store.for_query(query)
    runners = [
        FrozenPredictor(store, item, prior, likelihoods).runner
        for item in (config, greedy_config)
    ]
    diagnostics = []
    for model in runners:
        assert isinstance(model, MemoryRunner)
        state = model._scope(query, model.inspect(query))
        a, b = state.refs[query.a], state.refs[query.b]
        diagnostics.append(
            [
                {
                    "same_root": world.roots[a] == world.roots[b],
                    "cost": world.cost,
                    "weight": weight,
                }
                for world, weight in state.weighted()
            ]
        )
    _write(
        args.output / "raw-disagreement.json",
        {
            "raw_boolean_disagreements": len(disagreements),
            "episode": m.room_id,
            "query_index": m.query_index,
            "query": query.model_dump(),
            "true_answer": truth.true_answer,
            "answerable": truth.answerable,
            "memory": m.prediction.model_dump(),
            "greedy": g.prediction.model_dump(),
            "memory_worlds": diagnostics[0],
            "greedy_worlds": diagnostics[1],
            "frames": _images(
                args.output,
                "raw-disagreement",
                view,
                _anchors(query) | {view.latest_info().frame_id},
            ),
        },
    )

    pairs = prefixes = wrong_prefixes = corrected = 0
    witness = None
    for _, public, _ in sources:
        store, queries = load_binary_inputs(public)
        runner = FrozenPredictor(store, config, prior, likelihoods)
        assert isinstance(runner.runner, MemoryRunner)
        complete = store.for_query(queries[0].model_copy(update={"t": 2**63 - 1}))
        times = {frame.frame_id: frame.timestamp for frame in complete.frames()}
        seen = set()
        for i, example in enumerate(queries):
            if (
                not isinstance(example, SameObjectQuery)
                or (example.a, example.b) in seen
            ):
                continue
            seen.add((example.a, example.b))
            pairs += 1
            expected = labels[public.name, i].true_answer
            wrong = None
            pair_corrected = False
            for t in sorted(
                {
                    t
                    for t in times.values()
                    if t >= max(times[example.a.frame_id], times[example.b.frame_id])
                }
            ):
                q = example.model_copy(update={"t": t})
                raw = runner.predict(q)
                prefixes += 1
                if (
                    not isinstance(raw.answer, bool)
                    or raw.confidence < config.threshold
                ):
                    continue
                if raw.answer != expected:
                    wrong_prefixes += 1
                    wrong = q
                elif wrong is not None and not pair_corrected:
                    corrected += 1
                    pair_corrected = True
                    if witness is None:
                        first, later = runner.operating(wrong), runner.operating(q)
                        view = store.for_query(q)
                        revisions = [
                            asdict(r)
                            for r in runner.runner.inspect(q).revisions
                            if times[r.frame_id] > wrong.t
                        ]
                        frame_ids = (
                            _anchors(q)
                            | set(first.supporting_frame_ids)
                            | set(later.supporting_frame_ids)
                        )
                        frame_ids.update(str(r["frame_id"]) for r in revisions)
                        witness = {
                            "episode": public.name,
                            "source_query_index": i,
                            "true_answer": expected,
                            "early_query": wrong.model_dump(),
                            "later_query": q.model_dump(),
                            "early_answer": first.model_dump(),
                            "later_answer": later.model_dump(),
                            "revisions": revisions,
                            "frames": _images(
                                args.output, "answered-overturn", view, frame_ids
                            ),
                        }
                        if args.sample is not None:
                            _sample(args.sample, public.name, view, (wrong, q))
    _write(
        args.output / "answered-overturn.json",
        {
            "unique_query_pairs": pairs,
            "causal_frame_prefixes": prefixes,
            "wrong_answered_prefixes": wrong_prefixes,
            "pairs_with_wrong_answer_then_correct_answer": corrected,
            "witness": witness,
        },
    )


if __name__ == "__main__":
    main()
