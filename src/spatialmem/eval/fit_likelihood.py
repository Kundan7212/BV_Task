"""Fit association likelihood ratios with scorer-only identities on calibration."""

import argparse
import json
from math import dist, log
from pathlib import Path

import numpy as np

from spatialmem.baselines.observations import SizePrior
from spatialmem.data.frames import FrameInfo
from spatialmem.data.inputs import load_binary_inputs
from spatialmem.eval.memory_dev import Selected
from spatialmem.eval.metadata import dev_rooms, layout_split, sequences
from spatialmem.matching.likelihood import Likelihoods, Ratio, Regime, compare
from spatialmem.memory.appearance import Appearance
from spatialmem.memory.model import MemoryRunner, Tracklet
from spatialmem.query.records import BoxRef, LastSeenQuery

Sample = tuple[float, float, float | None, bool]


def _fit(same: list[float], different: list[float]) -> Ratio:
    if not same or not different:
        raise ValueError("likelihood fitting needs both classes")
    edges = tuple(
        float(edge)
        for edge in np.unique(np.quantile(same + different, np.arange(1, 16) / 16))
    )
    bounds = (-np.inf, *edges, np.inf)
    positive, _ = np.histogram(same, bins=bounds)
    negative, _ = np.histogram(different, bins=bounds)
    n = len(positive)
    log_ratios = tuple(
        log(((a + 2) / (len(same) + 2 * n)) / ((b + 2) / (len(different) + 2 * n)))
        for a, b in zip(positive, negative, strict=True)
    )
    return Ratio(
        edges=edges,
        log_ratios=log_ratios,
        same=tuple(int(x) for x in positive),
        different=tuple(int(x) for x in negative),
    )


def _regime(samples: list[Sample]) -> Regime:
    same = [row for row in samples if row[-1]]
    different = [row for row in samples if not row[-1]]
    body_tail = [r[1] for r in same if r[2] is None] or [r[1] for r in same]
    return Regime(
        position=_fit([r[0] for r in same], [r[0] for r in different]),
        body=_fit([r[1] for r in same], [r[1] for r in different]),
        face=_fit(
            [r[2] for r in same if r[2] is not None],
            [r[2] for r in different if r[2] is not None],
        ),
        clear_body_distance=max(0.045, float(np.quantile(body_tail, 0.95))),
    )


def collect(
    dataset: Path, layouts: tuple[str, ...], prior: SizePrior, settings: Selected
) -> dict[str, dict[str, list[Sample]]]:
    result: dict[str, dict[str, list[Sample]]] = {
        layout: {"within": [], "gap": []} for layout in layouts
    }
    for layout, public, private in sequences(dataset, layouts):
        store, _ = load_binary_inputs(public)
        metadata = sorted(
            (
                FrameInfo.model_validate_json(line)
                for line in (public / "frames.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ),
            key=lambda frame: (frame.timestamp, frame.frame_id),
        )
        last = next(frame for frame in reversed(metadata) if frame.boxes)
        runner = MemoryRunner(store, prior, settings.memory)
        runner.inspect(
            LastSeenQuery(
                t=last.timestamp,
                a=BoxRef(
                    frame_id=last.frame_id,
                    det_id=last.boxes[0].det_id,
                ),
            )
        )
        identity: dict[BoxRef, str] = {}
        with (private / "oracle_boxes.jsonl").open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                for obj in row["objects"]:
                    if obj["det_id"] is not None:
                        identity[
                            BoxRef(frame_id=row["frame_id"], det_id=obj["det_id"])
                        ] = obj["instance"]

        def label(track: Tracklet, association: dict[BoxRef, str] = identity) -> str | None:
            labels = {association.get(obs.ref) for obs in track.observations}
            return next(iter(labels)) if len(labels) == 1 else None

        def sample(
            regime: str, a: Tracklet, b: Appearance, other: str | None, move: float,
            room_id: str = layout,
        ) -> None:
            first = label(a)
            if first is not None and other is not None:
                body, face = compare(a.appearance, b)
                result[room_id][regime].append((move, body, face, first == other))

        snapshots = sorted(
            runner.snapshots.values(), key=lambda s: (s.latest_time, s.latest_id)
        )
        visits = {frame.frame_id: frame.visit_id for frame in metadata}
        for prev, current in zip(snapshots, snapshots[1:], strict=False):
            visit = visits[current.latest_id]
            for a in prev.tracks:
                if a.visit != visit:
                    continue
                for obs in runner.measurements[current.latest_id]:
                    sample(
                        "within",
                        a,
                        obs.appearance,
                        identity.get(obs.ref),
                        dist(a.latest.position, obs.position),
                    )
        for state in snapshots:
            # One summary pair per tracklet and prefix. All evidence was
            # observed at this prefix, including partial views before reveal.
            for i, a in enumerate(state.tracks):
                for b in state.tracks[i + 1 :]:
                    if a.visit != b.visit and b.visit == visits[state.latest_id]:
                        sample(
                            "gap",
                            a,
                            b.appearance,
                            label(b),
                            dist(a.latest.position, b.observations[0].position),
                        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    config = Path("configs/benchmark_v3")
    layouts, _ = layout_split(dev_rooms(config / "dev.json"))
    prior = SizePrior.model_validate_json((config / "size_prior.json").read_bytes())
    settings = Selected.model_validate_json(
        Path("configs/memory_dev_selected.json").read_bytes()
    )
    clustered = collect(args.dataset, layouts, prior, settings)
    samples = {
        kind: [row for layout in layouts for row in clustered[layout][kind]]
        for kind in ("within", "gap")
    }
    model = Likelihoods(within=_regime(samples["within"]), gap=_regime(samples["gap"]))
    args.out.write_text(model.model_dump_json(indent=2) + "\n", encoding="utf-8")
    checks = []
    for fold in range(4):
        validation = layouts[fold::4]
        training = tuple(layout for layout in layouts if layout not in validation)
        for kind in ("within", "gap"):
            fit = _regime(
                [row for layout in training for row in clustered[layout][kind]]
            )
            rows = [row for layout in validation for row in clustered[layout][kind]]
            predicted = [
                (fit.cost(move, body, face) < 0, truth)
                for move, body, face, truth in rows
            ]
            positive = [guess for guess, truth in predicted if truth]
            negative = [guess for guess, truth in predicted if not truth]
            checks.append(
                {
                    "fold": fold,
                    "validation_layouts": validation,
                    "regime": kind,
                    "same_recall": sum(positive) / len(positive),
                    "different_recall": sum(not guess for guess in negative)
                    / len(negative),
                }
            )
    report = {
        "layouts": layouts,
        "layout_grouped_checks": checks,
        "fit": {
            kind: {
                "pairs": len(rows),
                "same": sum(r[-1] for r in rows),
                "different": sum(not r[-1] for r in rows),
                "shared_face": sum(r[2] is not None for r in rows),
            }
            for kind, rows in samples.items()
        },
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
