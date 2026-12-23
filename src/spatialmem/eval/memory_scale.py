"""Measure memory association scaling with public RGB-D and fixed observations."""

import argparse
import json
import subprocess
import sys
import tracemalloc
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from spatialmem.baselines.observations import Sighting, SizePrior
from spatialmem.data.arrays import ArrayFrameStore
from spatialmem.data.frames import Detection, FrameInfo, Intrinsics
from spatialmem.memory.appearance import Appearance, Observation
from spatialmem.memory.model import MemoryRunner, Settings
from spatialmem.query.records import BoxRef, LastSeen, SameObjectQuery


def worker(n: int, frames: int, settings: Settings) -> dict[str, object]:
    pose = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    k = Intrinsics(fx=30, fy=30, cx=20, cy=20)
    prior = SizePrior(width_m=0.71, height_m=0.62, depth_m=0.66)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        metadata = []
        measurements = {}
        box = tuple(
            Detection(det_id=f"d{obj:02d}", xyxy=(0, 0, 5, 5)) for obj in range(n)
        )
        for index in range(frames):
            frame_id = f"f{index:03d}"
            t = index * 100 + (2200 if index >= frames // 2 else 0)
            metadata.append(
                FrameInfo(
                    frame_id=frame_id,
                    timestamp=t,
                    visit_id="v0" if index < frames // 2 else "v1",
                    intrinsics=k,
                    camera_to_world=pose,
                    boxes=box,
                )
            )
            np.savez(
                root / f"{frame_id}.npz",
                rgb=np.zeros((40, 40, 3), dtype=np.uint8),
                depth=np.full((40, 40), 2, dtype=np.float32),
            )
            observations = []
            for obj in range(n):
                color = (0.4 + 0.01 * obj, 0.24, 0.36 - 0.01 * obj)
                observation = Sighting(
                    BoxRef(frame_id=frame_id, det_id=box[obj].det_id),
                    LastSeen(position=((obj - n / 2) * 0.68, 0.31, 2.0), timestamp=t),
                    color,
                    1.0,
                )
                appearance = Appearance(
                    np.array(color), np.zeros((6, 9, 3)), np.zeros((6, 9))
                )
                observations.append(Observation(observation, appearance))
            measurements[frame_id] = tuple(observations)
        store = ArrayFrameStore(root, metadata)
        runner = MemoryRunner(store, prior, settings, measurements=measurements)
        query = SameObjectQuery(
            t=metadata[-1].timestamp,
            a=BoxRef(frame_id=metadata[0].frame_id, det_id=box[0].det_id),
            b=BoxRef(frame_id=metadata[-1].frame_id, det_id=box[0].det_id),
        )
        tracemalloc.start()
        started = perf_counter()
        snapshot = runner.inspect(query)
        answer = runner.predict(query)
        elapsed = perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rss = None
        if sys.platform == "linux":
            import resource

            rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)
        return {
            "objects_per_frame": n,
            "frames": frames,
            "seconds_with_tracing": round(elapsed, 4),
            "traced_peak_mib": round(peak / (1024 * 1024), 3),
            "process_peak_rss_mib": rss,
            "retained_assignments": len(snapshot.worlds),
            "frames_with_pruning": len(snapshot.pruned_frames),
            "answer": answer.answer,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selected", type=Path, default=Path("configs/memory_dev_selected.json")
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", nargs=2, type=int)
    args = parser.parse_args()
    if args.worker:
        settings = Settings.model_validate(
            json.loads(args.selected.read_text(encoding="utf-8"))["memory"]
        )
        objects, frames = args.worker
        print(json.dumps(worker(objects, frames, settings)))
        return
    rows = [
        json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-m",
                    "spatialmem.eval.memory_scale",
                    "--selected",
                    str(args.selected),
                    "--worker",
                    str(objects),
                    str(frames),
                ]
            )
        )
        for objects, frames in ((2, 12), (2, 36), (4, 12), (4, 36), (8, 12), (8, 36))
    ]
    report = (
        json.dumps(
            {
                "scope": "association and querying with precomputed observations",
                "cases": rows,
            },
            indent=2,
        )
        + "\n"
    )
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
