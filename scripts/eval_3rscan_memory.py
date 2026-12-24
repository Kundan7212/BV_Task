"""Optional 3RScan check using frozen memory with depth-median positions."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from eval_3rscan import TOLERANCE, candidates
from three_rscan_observations import (
    boxes,
    depth_mask,
    native_frames,
    rectangle,
    transform,
)

from spatialmem.baselines.observations import measure
from spatialmem.data.arrays import ArrayFrame
from spatialmem.data.frames import Detection, Intrinsics
from spatialmem.data.store import CausalStore
from spatialmem.eval.frozen import load_frozen
from spatialmem.eval.metrics import Outcome, correct_answer
from spatialmem.memory.model import MemoryRunner, Settings
from spatialmem.query.records import BoxRef, LastSeen, LastSeenQuery, SameObjectQuery


def reference_basis(scan: Path) -> np.ndarray:
    # Use only the first reference view for the common floor estimate.
    _, pose, k, _, depth, _ = next(native_frames(scan))
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
    z = depth[v, u]
    points = np.column_stack(
        ((u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z)
    )
    floor = np.quantile(transform(points, pose)[:, 2], 0.01)
    return np.array(
        [[1, 0, 0, 0], [0, 0, 1, -floor], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float
    )


def stream(scan: Path, annotations: dict, align: np.ndarray, visit: int):
    frames = []
    links = defaultdict(list)
    for frame, pose, k, rgb, depth, _ in native_frames(scan):
        timestamp = visit * 1_000_000 + round(int(frame.split("-")[-1]) * 1000 / 30)
        key = f"v{visit}-{frame}"
        inverse = np.linalg.inv(pose)
        detections = []
        for i, box in sorted(annotations.items()):
            coords = rectangle(box.corners, inverse, k, rgb.shape)
            if coords is None:
                continue
            x0, y0, x1, y1 = coords
            if depth_mask(depth[y0:y1, x0:x1]).sum() < 64:
                continue
            # IDs carry neither the annotation ID nor the category.
            opaque = hashlib.sha256(f"{key}:{i}".encode()).hexdigest()[:16]
            detections.append(Detection(det_id=opaque, xyxy=coords))
            links[i].append((BoxRef(frame_id=key, det_id=opaque), timestamp))
        detections.sort(key=lambda d: d.det_id)
        matrix = align @ pose
        matrix[3] = [0, 0, 0, 1]
        rgb.flags.writeable = False
        z = depth.astype(np.float32)
        z.flags.writeable = False
        frames.append(
            ArrayFrame(
                frame_id=key,
                visit_id=f"v{visit}",
                timestamp=timestamp,
                intrinsics=Intrinsics(fx=k[0, 0], fy=k[1, 1], cx=k[0, 2], cy=k[1, 2]),
                camera_to_world=matrix.tolist(),
                boxes=tuple(detections),
                rgb=rgb,
                depth=z,
            )
        )
    if not frames:
        raise ValueError(f"no valid frames for {scan.name}")
    return frames, links


def assess(counter: Counter, answer, expected) -> None:
    counter["queries"] += 1
    if answer.answer != "unknown":
        counter["answered"] += 1
        counter["correct"] += correct_answer(
            Outcome(expected, True, answer.answer), TOLERANCE
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/3rscan"))
    parser.add_argument(
        "--selection", type=Path, default=Path("docs/3rscan-selection.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_bytes())
    data = (args.root / "3RScan.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != selection["metadata_sha256"]:
        raise ValueError("metadata differs from the frozen selection")
    rooms = {room["reference"]: room for room in json.loads(data)}
    frozen, prior, likelihoods = load_frozen()
    choice = next(item for item in frozen.methods if item.candidate.method == "memory")
    settings = Settings.model_validate(choice.candidate.structural).model_copy(
        update={"minimum_confidence": choice.threshold}
    )
    counts = defaultdict(Counter)
    for pair in selection["environments"]:
        room = rooms[pair["reference"]]
        visit = next(
            scan for scan in room["scans"] if scan["reference"] == pair["rescan"]
        )
        align = np.asarray(visit["transform"], dtype=float).reshape(4, 4).T
        before, after = args.root / pair["reference"], args.root / pair["rescan"]
        old_boxes, new_boxes = boxes(before), boxes(after)
        stayed, moved, removed, excluded = candidates(room, visit, old_boxes, new_boxes)
        basis = reference_basis(before)
        first, old = stream(before, old_boxes, basis, 0)
        second, new = stream(after, new_boxes, basis @ align, 1)
        frames = [*first, *second]
        payload = {frame.frame_id: frame for frame in frames}
        runner = MemoryRunner(
            CausalStore(frames, payload.__getitem__),
            prior,
            settings,
            likelihoods=likelihoods,
        )
        time = second[-1].timestamp
        # Keep the frozen appearance pooling and visibility geometry. Its
        # measurement entry point already supports a no-prior depth median.
        with patch(
            "spatialmem.memory.appearance.measure", lambda frame, _prior: measure(frame)
        ):
            for name, mapping in (("stayed", stayed), ("moved", moved)):
                for a, b in mapping.items():
                    if not old[a] or not new[b]:
                        continue
                    anchor = old[a][-1][0]
                    target, time_seen = new[b][-1]
                    negative = next(
                        (
                            i
                            for i in sorted(new)
                            if i != b
                            and i not in excluded
                            and new[i]
                            and new_boxes[i].category == old_boxes[a].category
                        ),
                        None,
                    )
                    if negative is not None:
                        for ref, same in (
                            (target, True),
                            (new[negative][-1][0], False),
                        ):
                            answer = runner.predict(
                                SameObjectQuery(t=time, a=anchor, b=ref)
                            )
                            assess(counts["same_object", name], answer, same)
                    xyz = transform(new_boxes[b].center, basis @ align)
                    expected = LastSeen(position=tuple(xyz), timestamp=time_seen)
                    answer = runner.predict(LastSeenQuery(t=time, a=anchor))
                    assess(counts["last_seen", name], answer, expected)
            for a in sorted(removed - excluded):
                if not old[a]:
                    continue
                anchor, prior_time = old[a][-1]
                expected = LastSeen(
                    position=tuple(transform(old_boxes[a].center, basis)),
                    timestamp=prior_time,
                )
                assess(
                    counts["last_seen", "removed"],
                    runner.predict(LastSeenQuery(t=time, a=anchor)),
                    expected,
                )
        print(f"Finished frozen memory for {before.name}", flush=True)
    report = defaultdict(dict)
    for (kind, event), rows in sorted(counts.items()):
        report[kind][event] = {
            "queries": rows["queries"],
            "answered": rows["answered"],
            "correct": rows["correct"],
            "coverage": rows["answered"] / rows["queries"],
            "label_accuracy": rows["correct"] / rows["answered"]
            if rows["answered"]
            else None,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = json.dumps(report, indent=2) + "\n"
    args.output.write_text(result, encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
