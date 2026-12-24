"""Diagnose v3 dev label agreement without changing the oracle or inference."""

import argparse
import json
from collections import Counter, defaultdict
from math import dist
from pathlib import Path

from spatialmem.baselines.observations import Sighting, SizePrior, measure
from spatialmem.data.frames import FrameInfo
from spatialmem.data.inputs import load_binary_inputs
from spatialmem.eval.final_examples import _records
from spatialmem.eval.frozen import CONFIG, load_frozen
from spatialmem.eval.memory_repair import METHODS
from spatialmem.eval.metadata import dev_rooms, layout_split, sequences
from spatialmem.eval.metrics import Outcome, correct_answer
from spatialmem.eval.repair_scores import TOLERANCE
from spatialmem.eval.scorer import Label
from spatialmem.eval.swaps import _detections
from spatialmem.query.records import LastSeen, LeftRightQuery, SameObjectQuery


def _record(
    bins: dict[str, Counter[str]], key: str, row: Outcome, control: bool | None
) -> None:
    counts = bins[key]
    counts["unanswerable"] += 1
    counts[
        "truth_"
        + str(
            row.true_answer
            if not isinstance(row.true_answer, LastSeen)
            else "last_seen"
        )
    ] += 1
    if row.prediction == "unknown":
        return
    counts["answered"] += 1
    counts["label_matches"] += correct_answer(row, TOLERANCE)
    if isinstance(row.true_answer, (bool, str)):
        counts["answered_truth_" + str(row.true_answer)] += 1
    if control is not None:
        counts["control_available_on_answered"] += 1
        counts["control_label_matches"] += control


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    layouts = layout_split(dev_rooms(CONFIG / "dev.json"))[1]
    prior: SizePrior = load_frozen()[1]
    predictions = {
        method: {
            (r.room_id, r.query_index): r.prediction.answer
            for r in _records(args.results / f"{method}.jsonl")
        }
        for method in METHODS
    }
    groups: dict[str, dict[str, Counter[str]]] = {
        m: defaultdict(Counter) for m in METHODS
    }
    for _, public, private in sequences(args.dataset, layouts):
        store, queries = load_binary_inputs(public)
        labels = [
            Label.model_validate_json(line)
            for line in (private / "labels.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        frames = [
            FrameInfo.model_validate_json(line)
            for line in (public / "frames.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        times = {row.frame_id: row.timestamp for row in frames}
        truth = _detections(private, set(times))
        event = json.loads((private / "event.json").read_text(encoding="utf-8"))[
            "event"
        ]
        measured: dict[str, dict[str, Sighting]] = {}
        for i, (query, label) in enumerate(zip(queries, labels, strict=True)):
            if label.query_index != i or label.kind != query.kind:
                raise ValueError("labels and query rows are out of order")
            if label.answerable:
                continue
            view = store.for_query(query)
            latest = view.latest_info()
            kind = query.kind
            keys = ["all", kind, f"template/{label.case}", f"event/{kind}/{event}"]
            control = None
            if isinstance(query, SameObjectQuery):
                for ref in (query.a, query.b):
                    if ref.frame_id not in measured:
                        measured[ref.frame_id] = measure(
                            view.frame(ref.frame_id), prior
                        )
                a = measured[query.a.frame_id].get(query.a.det_id)
                b = measured[query.b.frame_id].get(query.b.det_id)
                if a is not None and b is not None:
                    control = (
                        dist(a.location.position, b.location.position) <= 0.55
                    ) == label.true_answer
            elif isinstance(query, LeftRightQuery):
                reason = "other_defined"
                if label.true_answer is None:
                    reason = "undefined"
                elif latest.frame_id == query.a.frame_id == query.b.frame_id:
                    reason = (
                        "both_boxes_latest_stale"
                        if query.t - latest.timestamp > 150
                        else "both_boxes_latest_fresh"
                    )
                keys.append(f"left_right/{reason}")
            elif isinstance(label.true_answer, LastSeen):
                frame_id = next(
                    key
                    for key in view.frame_ids()
                    if times[key] == label.true_answer.timestamp
                )
                anchor = next(
                    k for k, v in truth[query.a.frame_id].items() if v == query.a.det_id
                )
                reason = (
                    "label_sighting_detected"
                    if anchor in truth[frame_id]
                    else "label_sighting_missed"
                )
                keys.append(f"last_seen/{reason}")
                if frame_id == query.a.frame_id:
                    keys.append("last_seen/label_is_query_frame")
            for method in METHODS:
                answer = predictions[method][public.name, i]
                for key in keys:
                    _record(
                        groups[method],
                        key,
                        Outcome(label.true_answer, False, answer),
                        control,
                    )
    data = {
        "split": "previously seen dev",
        "layouts": layouts,
        "identity_control": "same iff public box centres within 0.55 m",
        "methods": groups,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
