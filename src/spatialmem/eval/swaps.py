"""Score independently proposed identity links on paired dev gaps."""

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from typing import Protocol

import numpy as np

from spatialmem.data.frames import FrameInfo
from spatialmem.eval.risk import IntArray
from spatialmem.query.records import Answer, BoxRef, Query, SameObjectQuery


class Predictor(Protocol):
    def predict(self, query: Query) -> Answer: ...


def proposals(public: Path, predictor: Predictor) -> dict[str, object]:
    frames = sorted(
        (
            FrameInfo.model_validate_json(line)
            for line in (public / "frames.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ),
        key=lambda frame: (frame.timestamp, frame.frame_id),
    )
    last = frames[-1]
    before = [frame for frame in frames if frame.visit_id != last.visit_id]
    if not before:
        return {"episode": public.name, "links": {}}
    first = before[-1]
    links: dict[str, tuple[bool | str, float]] = {}
    for a in first.boxes:
        for b in last.boxes:
            answer = predictor.predict(
                SameObjectQuery(
                    t=last.timestamp,
                    a=BoxRef(frame_id=first.frame_id, det_id=a.det_id),
                    b=BoxRef(frame_id=last.frame_id, det_id=b.det_id),
                )
            )
            if isinstance(answer.answer, (bool, str)):
                links[f"{a.det_id}:{b.det_id}"] = answer.answer, answer.confidence
    return {
        "episode": public.name,
        "before": first.frame_id,
        "after": last.frame_id,
        "links": links,
    }


def _detections(private: Path, wanted: set[str]) -> dict[str, dict[str, str]]:
    result = {}
    with (private / "oracle_boxes.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            frame = json.loads(line)
            if frame["frame_id"] in wanted:
                result[frame["frame_id"]] = {
                    obj["instance"]: obj["det_id"]
                    for obj in frame["objects"]
                    if obj["det_id"] is not None
                }
    return result


def score_swaps(
    files: dict[str, Path],
    sources: Iterable[tuple[str, Path, Path]],
    layouts: tuple[str, ...],
    weights: IntArray,
) -> dict[str, object]:
    candidates = {
        method: {
            row["episode"]: row
            for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())
        }
        for method, path in files.items()
    }
    first_method = next(iter(files))
    eligible: dict[tuple[str, str], set[str]] = defaultdict(set)
    decisions: dict[tuple[str, str], list[tuple[float, str, str, bool]]] = defaultdict(
        list
    )
    raw = []
    for layout, public, private in sources:
        proposed = candidates[first_method][public.name]
        if "before" not in proposed:
            continue
        ids = proposed["before"], proposed["after"]
        truth = _detections(private, set(ids))
        if any(not {"a", "b"} <= truth.get(frame_id, {}).keys() for frame_id in ids):
            continue
        event = json.loads((private / "event.json").read_text(encoding="utf-8"))
        group, gap = event["event"], event["gap"]
        eligible[layout, group].add(gap)
        old, new = (truth[frame_id] for frame_id in ids)
        for method, table in candidates.items():
            values = table[public.name]["links"]
            diagonal = [values[f"{old[k]}:{new[k]}"] for k in ("a", "b")]
            crossed = [
                values[f"{old[k]}:{new['b' if k == 'a' else 'a']}"] for k in ("a", "b")
            ]
            d = all(v[0] is True for v in diagonal)
            c = all(v[0] is True for v in crossed)
            if d != c:
                confidence = float(min(v[1] for v in (diagonal if d else crossed)))
                raw.append((method, gap, confidence, layout, group, c))
    paired = {key for key, gaps in eligible.items() if gaps == {"short", "long"}}
    for method, gap, confidence, layout, group, swapped in raw:
        if (layout, group) in paired:
            decisions[method, gap].append((confidence, layout, group, swapped))
    gaps = ("short", "long")
    comparable = [m for m in files if all(decisions[m, gap] for gap in gaps)]
    selected_n = min(
        (len(decisions[m, gap]) for m in comparable for gap in gaps), default=0
    )
    results: dict[str, object] = {}
    layout_index = {name: i for i, name in enumerate(layouts)}
    for method in files:
        per_gap = {}
        for gap in gaps:
            possible = decisions[method, gap]
            chosen = (
                sorted(
                    possible,
                    key=lambda row: (
                        -row[0],
                        sha256(f"{row[1]}:{row[2]}".encode()).hexdigest(),
                    ),
                )[:selected_n]
                if method in comparable
                else []
            )
            swaps = sum(entry[3] for entry in chosen)
            n = len(chosen)
            ok = Counter(name for _, name, _, _ in chosen)
            bad = Counter(name for _, name, _, swap in chosen if swap)
            den, num = (
                np.zeros(len(layouts), dtype=np.int64),
                np.zeros(len(layouts), dtype=np.int64),
            )
            for name, count in ok.items():
                den[layout_index[name]] = count
                num[layout_index[name]] = bad[name]
            bootstrap_den, bootstrap_num = weights @ den, weights @ num
            valid = bootstrap_den > 0
            ci = (
                np.quantile(
                    bootstrap_num[valid] / bootstrap_den[valid], [0.025, 0.975]
                ).tolist()
                if valid.any()
                else None
            )
            per_gap[gap] = {
                "eligible": len(paired),
                "available": len(possible),
                "answered": n,
                "coverage": n / len(paired) if paired else None,
                "swaps": swaps,
                "rate": swaps / n if n else None,
                "ci95": ci,
            }
        results[method] = per_gap
    return {
        "common_selection_per_gap": selected_n,
        "comparable_methods": comparable,
        "methods": results,
    }
