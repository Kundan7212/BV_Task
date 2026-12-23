"""Calibrate the shared size prior and measure position error on dev layouts."""

import argparse
import json
from collections import defaultdict
from math import dist
from pathlib import Path

import numpy as np

from spatialmem.baselines.observations import Point, SizePrior, measure
from spatialmem.data.frames import Detection, FrameInfo
from spatialmem.data.inputs import load_binary_inputs
from spatialmem.eval.metadata import dev_rooms, layout_split, sequences
from spatialmem.query.records import BoxRef, LastSeenQuery
from spatialmem.schema import Record

TOLERANCES = (0.20, 0.33, 0.50)


class ObjectBox(Record):
    instance: str
    det_id: str | None
    box: tuple[int, int, int, int]
    size: Point
    centre: Point
    visible_pixels: int


class OracleFrame(Record):
    frame_id: str
    objects: tuple[ObjectBox, ...]


def _oracle(path: Path) -> list[OracleFrame]:
    return [
        OracleFrame.model_validate_json(line)
        for line in (path / "oracle_boxes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]


def calibrate(dataset: Path, layouts: tuple[str, ...]) -> tuple[SizePrior, int]:
    sizes: dict[tuple[str, str], Point] = {}
    for _, public, private in sequences(dataset, layouts):
        for frame in _oracle(private):
            for obj in frame.objects:
                sizes[public.name, obj.instance] = obj.size
    w, h, d = np.median(np.asarray(list(sizes.values())), axis=0)
    return SizePrior(width_m=float(w), height_m=float(h), depth_m=float(d)), len(sizes)


def _distribution(errors: list[float], total: int) -> dict[str, object]:
    summary: dict[str, object] = {
        "eligible": total,
        "estimated": len(errors),
        "missing_estimates": total - len(errors),
    }
    if errors:
        summary["distance_m"] = {
            f"p{p}": float(np.percentile(errors, p)) for p in (10, 50, 90, 95)
        }
        summary["fraction_within_tolerance_of_eligible"] = {
            f"{t:.2f}": sum(error <= t for error in errors) / total for t in TOLERANCES
        }
    return summary


def measure_errors(
    dataset: Path, layouts: tuple[str, ...], prior: SizePrior
) -> dict[str, object]:
    errors: dict[str, list[float]] = defaultdict(list)
    total = 0
    for _, public, private in sequences(dataset, layouts):
        store, _ = load_binary_inputs(public)
        metadata = {
            frame.frame_id: frame
            for frame in (
                FrameInfo.model_validate_json(line)
                for line in (public / "frames.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            )
        }
        for truth in _oracle(private):
            targets = {
                obj.det_id: obj for obj in truth.objects if obj.det_id is not None
            }
            if not targets:
                continue
            total += len(targets)
            frame = store.for_query(
                LastSeenQuery(
                    t=metadata[truth.frame_id].timestamp,
                    a=BoxRef(frame_id=truth.frame_id, det_id=next(iter(targets))),
                )
            ).frame(truth.frame_id)
            oracle = frame.model_copy(
                update={
                    "boxes": tuple(
                        Detection(det_id=key, xyxy=obj.box)
                        for key, obj in targets.items()
                    )
                }
            )
            for name, observed in (("oracle_boxes", oracle), ("jittered_boxes", frame)):
                for method, setting in (("near_surface", None), ("bin_centre", prior)):
                    key = f"{method}/{name}"
                    errors[key].extend(
                        dist(sighting.location.position, targets[det].centre)
                        for det, sighting in measure(observed, setting).items()
                    )
    return {
        name: _distribution(values, total) for name, values in sorted(errors.items())
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fit, held = layout_split(dev_rooms(args.manifest))
    prior, count = calibrate(args.dataset, fit)
    if (
        args.prior.exists()
        and SizePrior.model_validate_json(args.prior.read_bytes()) != prior
    ):
        raise ValueError("recomputed prior differs from the frozen prior")
    args.prior.write_text(prior.model_dump_json(indent=2) + "\n", encoding="utf-8")
    result = {
        "prior": prior.model_dump(),
        "prior_objects": count,
        "calibration_layouts": fit,
        "held_back_layouts": held,
        "fixed_primary_tolerance_m": 0.33,
        "calibration": measure_errors(args.dataset, fit, prior),
        "held_back": measure_errors(args.dataset, held, prior),
    }
    report = json.dumps(result, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
