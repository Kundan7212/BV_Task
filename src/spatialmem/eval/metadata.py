"""Fixed metadata-only leakage probe. Image payloads are never opened."""

from __future__ import annotations

import argparse
import json
import re
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from hashlib import blake2b
from pathlib import Path
from random import Random

import numpy as np
from numpy.typing import NDArray
from pydantic import TypeAdapter

from spatialmem.data.frames import FrameInfo
from spatialmem.eval.scorer import Label
from spatialmem.query.records import BoxRef, LastSeenQuery, Query

SPLIT_SEED = 27801
FOREST_SEED = 89303
TREES = 24
MAX_DEPTH = 9
MIN_LEAF = 5
TARGET_ADVANTAGE = 0.05
_QUERY: TypeAdapter[Query] = TypeAdapter(Query)


def dev_rooms(manifest: Path) -> tuple[str, ...]:
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data["split"] != "dev":
        raise ValueError("metadata evaluation requires the dev manifest")
    return tuple(str(row["room_id"]) for row in data["rooms"])


def layout_split(rooms: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    layouts = sorted(set(rooms))
    if len(layouts) < 2 or len(layouts) != len(rooms) or len(layouts) % 2:
        raise ValueError("metadata audit requires an even number of distinct layouts")
    Random(SPLIT_SEED).shuffle(layouts)
    half = len(layouts) // 2
    return tuple(layouts[:half]), tuple(layouts[half:])


def sequences(
    dataset: Path, layouts: tuple[str, ...]
) -> Iterator[tuple[str, Path, Path]]:
    for layout in layouts:
        public, private = dataset / "inputs" / layout, dataset / "private" / layout
        if (public / "frames.jsonl").is_file():
            yield layout, public, private
        else:
            for episode in sorted(public.iterdir()):
                if episode.is_dir():
                    yield layout, episode, private / episode.name


def _id(value: str) -> list[float]:
    numbers = [min(int(part), 1_000_000_000) for part in re.findall(r"\d+", value)[:4]]
    shape = re.sub(r"\d+", "#", value)
    raw = int.from_bytes(blake2b(value.encode(), digest_size=4).digest(), "little")
    pattern = int.from_bytes(blake2b(shape.encode(), digest_size=4).digest(), "little")
    return [
        float(raw),
        float(pattern),
        len(value),
        *numbers,
        *([-1] * (4 - len(numbers))),
    ]


def features(
    query: Query, frames: tuple[FrameInfo, ...], index: int, queries: int
) -> list[float]:
    now = frames[-1]
    by_id = {frame.frame_id: (i, frame) for i, frame in enumerate(frames)}
    deltas = [
        b.timestamp - a.timestamp for a, b in zip(frames, frames[1:], strict=False)
    ]
    boxes = [len(frame.boxes) for frame in frames]
    result = [
        float(("same_object", "left_right", "last_seen").index(query.kind)),
        query.t,
        index,
        queries,
        len(frames),
        len({frame.visit_id for frame in frames}),
        query.t - now.timestamp,
        now.timestamp - frames[0].timestamp,
        max(deltas, default=0),
        min(deltas, default=0),
        sum(boxes),
        min(boxes),
        max(boxes),
        boxes[-1],
        sum(d > 500 for d in deltas),
        *(_id(now.frame_id)),
        *(_id(now.visit_id)),
    ]

    def describe(ref: BoxRef) -> list[float]:
        order, frame = by_id[ref.frame_id]
        det = next(box for box in frame.boxes if box.det_id == ref.det_id)
        return [
            order,
            len(frames) - order - 1,
            order / len(frames),
            frame.timestamp,
            query.t - frame.timestamp,
            now.timestamp - frame.timestamp,
            len(frame.boxes),
            frame.boxes.index(det),
            sum(f.visit_id == frame.visit_id for f in frames),
            *(_id(ref.frame_id)),
            *(_id(ref.det_id)),
            *(_id(frame.visit_id)),
        ]

    a = describe(query.a)
    if isinstance(query, LastSeenQuery):
        return [*result, *a, *([-1.0] * len(a)), *([-1.0] * 7)]
    ai, af = by_id[query.a.frame_id]
    bi, bf = by_id[query.b.frame_id]
    return [
        *result,
        *a,
        *describe(query.b),
        bi - ai,
        abs(bi - ai),
        bf.timestamp - af.timestamp,
        abs(bf.timestamp - af.timestamp),
        float(af.visit_id == bf.visit_id),
        float(query.a.det_id == query.b.det_id),
        float(query.a.frame_id == query.b.frame_id),
    ]


@dataclass(frozen=True)
class Row:
    room: str
    x: list[float]
    kind: str
    answerable: bool
    truth: bool | str | None
    both_latest: bool


def rows(dataset: Path, layouts: tuple[str, ...]) -> list[Row]:
    result = []
    for layout, public, private in sequences(dataset, layouts):
        frames = tuple(
            sorted(
                (
                    FrameInfo.model_validate_json(line)
                    for line in (public / "frames.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()
                ),
                key=lambda frame: (frame.timestamp, frame.frame_id),
            )
        )
        times = tuple(frame.timestamp for frame in frames)
        queries = (public / "queries.jsonl").read_text(encoding="utf-8").splitlines()
        labels = (private / "labels.jsonl").read_text(encoding="utf-8").splitlines()
        for index, (request, target) in enumerate(zip(queries, labels, strict=True)):
            query = _QUERY.validate_json(request)
            label = Label.model_validate_json(target)
            if label.query_index != index or label.kind != query.kind:
                raise ValueError("metadata audit query and label differ")
            truth = label.true_answer
            prefix = frames[: bisect_right(times, query.t)]
            latest = prefix[-1].frame_id
            result.append(
                Row(
                    layout,
                    features(
                        query,
                        prefix,
                        index,
                        len(queries),
                    ),
                    query.kind,
                    label.answerable,
                    truth if isinstance(truth, (str, bool)) else None,
                    not isinstance(query, LastSeenQuery)
                    and query.a.frame_id == query.b.frame_id == latest,
                )
            )
    return result


@dataclass(frozen=True)
class Tree:
    probability: float
    column: int = -1
    cutoff: float = 0
    low: Tree | None = None
    high: Tree | None = None

    def predict(self, x: NDArray[np.float64]) -> float:
        if self.low is None or self.high is None:
            return self.probability
        branch = self.low if x[self.column] <= self.cutoff else self.high
        return branch.predict(x)


def _tree(
    x: NDArray[np.float64], y: NDArray[np.bool_], rng: np.random.Generator, depth: int
) -> Tree:
    n, total = len(y), int(y.sum())
    probability = total / n
    if depth == MAX_DEPTH or n < 2 * MIN_LEAF or total in (0, n):
        return Tree(probability)
    best: tuple[float, int, float, NDArray[np.bool_]] | None = None
    for candidate in rng.choice(x.shape[1], size=min(36, x.shape[1]), replace=False):
        c = int(candidate)
        order = x[:, c].argsort(kind="stable")
        values = x[order, c]
        cut = np.flatnonzero(values[:-1] < values[1:]) + 1
        cut = cut[(cut >= MIN_LEAF) & (cut <= n - MIN_LEAF)]
        if not cut.size:
            continue
        positives = y[order].cumsum()[cut - 1]
        score = positives**2 / cut + (total - positives) ** 2 / (n - cut) - total**2 / n
        at = int(score.argmax())
        gain = float(score[at])
        if gain > 1e-9 and (best is None or gain > best[0]):
            cutoff = float(values[cut[at] - 1])
            best = gain, c, cutoff, x[:, c] <= cutoff
    if best is None:
        return Tree(probability)
    _, column, cutoff, mask = best
    return Tree(
        probability,
        column,
        cutoff,
        _tree(x[mask], y[mask], rng, depth + 1),
        _tree(x[~mask], y[~mask], rng, depth + 1),
    )


@dataclass(frozen=True)
class Check:
    fit: int
    held_back: int
    accuracy: float
    majority_accuracy: float
    excess_points: float
    passed: bool


def _check(
    fit: list[tuple[list[float], bool]], test: list[tuple[list[float], bool]]
) -> Check:
    rng = np.random.default_rng(FOREST_SEED)
    x = np.asarray([features for features, _ in fit], dtype=np.float64)
    y = np.asarray([target for _, target in fit], dtype=np.bool_)
    trees = []
    for _ in range(TREES):
        sample = rng.integers(0, len(y), size=len(y))
        trees.append(_tree(x[sample], y[sample], rng, 0))
    majority = bool(y.mean() >= 0.5)
    actual = reference = 0
    for feature, desired in test:
        vector = np.asarray(feature, dtype=np.float64)
        actual += (
            sum(tree.predict(vector) for tree in trees) >= len(trees) / 2
        ) == desired
        reference += majority == desired
    excess = (actual - reference) / len(test)
    return Check(
        len(fit),
        len(test),
        actual / len(test),
        reference / len(test),
        excess * 100,
        excess <= TARGET_ADVANTAGE + 1e-12,
    )


def audit(dataset: Path, manifest: Path) -> dict[str, object]:
    calibration, held_back = layout_split(dev_rooms(manifest))
    fit, test = rows(dataset, calibration), rows(dataset, held_back)

    def targets(items: list[Row]) -> dict[str, list[tuple[list[float], bool]]]:
        return {
            "answerability": [(r.x, r.answerable) for r in items],
            **{
                f"{kind}_answerability": [
                    (r.x, r.answerable) for r in items if r.kind == kind
                ]
                for kind in ("same_object", "left_right", "last_seen")
            },
            "left_right_answerability_both_latest": [
                (r.x, r.answerable)
                for r in items
                if r.kind == "left_right" and r.both_latest
            ],
            "left_right_answerability_other": [
                (r.x, r.answerable)
                for r in items
                if r.kind == "left_right" and not r.both_latest
            ],
            "same_object_truth_answerable": [
                (r.x, r.truth is True)
                for r in items
                if r.kind == "same_object" and r.answerable
            ],
            "left_right_truth_defined": [
                (r.x, r.truth == "left")
                for r in items
                if r.kind == "left_right" and r.truth in ("left", "right")
            ],
            "left_right_truth_answerable": [
                (r.x, r.truth == "left")
                for r in items
                if r.kind == "left_right" and r.answerable
            ],
        }

    train, holdout = targets(fit), targets(test)
    return {
        "calibration_layouts": calibration,
        "held_back_layouts": held_back,
        "checks": {
            key: asdict(_check(group, holdout[key])) for key, group in train.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(audit(args.dataset, args.manifest), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
