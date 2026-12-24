"""Run the predeclared assignment and sensor-noise analysis on dev only."""

import argparse
import json
from collections.abc import Callable
from contextlib import ExitStack
from functools import lru_cache, partial
from hashlib import blake2b
from pathlib import Path
from typing import cast

import numpy as np

from spatialmem.baselines.records import PredictionRecord
from spatialmem.data.arrays import ArrayFrame
from spatialmem.data.frames import FrameInfo, Pose
from spatialmem.data.inputs import load_binary_inputs
from spatialmem.data.store import CausalStore
from spatialmem.eval.frozen import CONFIG, FREEZE, FrozenPredictor, load_frozen
from spatialmem.eval.memory_repair import _table
from spatialmem.eval.metadata import dev_rooms, layout_split, sequences
from spatialmem.eval.repair_scores import report
from spatialmem.eval.scorer import score_saved
from spatialmem.memory.model import MemoryRunner
from spatialmem.query.records import Answer, Query

SEED = 48263
# Standard deviations: depth (m), translation per axis (m), rotation vector
# per axis (degrees). All levels within a sensor family share the same draws.
LEVELS = {
    "clean": (0.0, 0.0, 0.0),
    "depth-1cm": (0.01, 0.0, 0.0),
    "depth-3cm": (0.03, 0.0, 0.0),
    "pose-1cm-1deg": (0.0, 0.01, 1.0),
    "pose-3cm-3deg": (0.0, 0.03, 3.0),
}
METHODS = ("memory", "one-assignment", "frozen-greedy")
ARCHIVE = Path("benchmarks/final-previously-seen")


def rng(frame_id: str, channel: str) -> np.random.Generator:
    key = blake2b(f"{SEED}:{channel}:{frame_id}".encode(), digest_size=16)
    return np.random.default_rng(int.from_bytes(key.digest(), "little"))


def perturb(
    frame: ArrayFrame, depth_sd: float, translation_sd: float, rotation_sd: float
) -> ArrayFrame:
    if depth_sd:
        depth = frame.depth.copy()
        valid = np.isfinite(depth) & (depth > 0)
        offsets = rng(frame.frame_id, "depth").standard_normal(depth.shape)
        depth[valid] = np.maximum(1e-6, depth[valid] + depth_sd * offsets[valid])
        depth = np.frombuffer(depth.tobytes(), dtype=depth.dtype).reshape(depth.shape)
        return frame.model_copy(update={"depth": depth})
    if translation_sd or rotation_sd:
        pose = np.array(frame.camera_to_world)
        translation, angles = rng(frame.frame_id, "pose").standard_normal((2, 3))
        x, y, z = angles * np.deg2rad(rotation_sd)
        angle = np.linalg.norm((x, y, z))
        skew = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
        rotation = (
            np.eye(3)
            + np.sinc(angle / np.pi) * skew
            + 0.5 * np.sinc(angle / (2 * np.pi)) ** 2 * (skew @ skew)
        )
        pose[:3, :3] = rotation @ pose[:3, :3]
        pose[:3, 3] += translation_sd * translation
        return frame.model_copy(
            update={"camera_to_world": cast(Pose, tuple(map(tuple, pose.tolist())))}
        )
    return frame


def noisy_store(
    public: Path,
    source: CausalStore[ArrayFrame],
    query: Query,
    noise: tuple[float, float, float],
) -> CausalStore[ArrayFrame]:
    with (public / "frames.jsonl").open(encoding="utf-8") as stream:
        frames = tuple(FrameInfo.model_validate_json(line) for line in stream)
    # This harness view supplies only the payload reader. The new store checks
    # each real query's cutoff before it can call that reader.
    whole = source.for_query(
        query.model_copy(update={"t": max(frame.timestamp for frame in frames)})
    )

    @lru_cache(maxsize=24)
    def read(frame_id: str) -> ArrayFrame:
        return perturb(whole.frame(frame_id), *noise)

    return CausalStore(frames, read)


def compare(
    dataset: Path, output: Path, layouts: tuple[str, ...], level: str
) -> dict[str, dict[str, object]]:
    selected, prior, likelihoods = load_frozen()
    settings = {item.candidate.method: item for item in selected.methods}
    paths = {method: output / f"{method}.jsonl" for method in METHODS}
    with ExitStack() as stack:
        files = {
            method: stack.enter_context(path.open("w", encoding="utf-8", newline="\n"))
            for method, path in paths.items()
        }
        for _, public, _ in sequences(dataset, layouts):
            source, queries = load_binary_inputs(public)
            noise = LEVELS[level]
            store = (
                noisy_store(public, source, queries[0], noise) if any(noise) else source
            )
            memory = FrozenPredictor(store, settings["memory"], prior, likelihoods)
            if (
                not isinstance(memory.runner, MemoryRunner)
                or memory.runner.settings.k != 12
            ):
                raise ValueError("expected the frozen width-12 memory runner")
            one = MemoryRunner(
                store,
                prior,
                memory.runner.settings.model_copy(update={"k": 1}),
                likelihoods=likelihoods,
                measurements=memory.runner.measurements,
            )
            greedy = FrozenPredictor(store, settings["greedy"], prior, likelihoods)
            predictors: dict[str, Callable[[Query], Answer]] = {
                "memory": memory.predict,
                "one-assignment": partial(
                    one.predict, unthresholded=True, compact_citations=False
                ),
                "frozen-greedy": greedy.predict,
            }
            for index, query in enumerate(queries):
                for method, predict in predictors.items():
                    files[method].write(
                        PredictionRecord(
                            room_id=public.name,
                            query_index=index,
                            prediction=predict(query),
                        ).model_dump_json()
                        + "\n"
                    )
    if level == "clean":
        for name, original in (("memory", "memory"), ("frozen-greedy", "greedy")):
            actual = paths[name].read_text(encoding="utf-8")
            expected = (ARCHIVE / f"{original}-raw.jsonl").read_text(encoding="utf-8")
            if actual != expected:
                raise ValueError(
                    f"{name} clean predictions differ from the frozen dev archive"
                )
        print(
            "Clean memory and frozen greedy raw predictions match the archived dev bytes.",
            flush=True,
        )
    results = {}
    for method, path in paths.items():
        rows, _ = score_saved(
            path, dataset, layouts, sources=sequences(dataset, layouts)
        )
        threshold = settings[
            "greedy" if method == "frozen-greedy" else "memory"
        ].threshold
        results[method] = report(rows, threshold, layouts)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.dataset.resolve().name != "dev":
        parser.error("this analysis requires the dev dataset")
    layouts = layout_split(dev_rooms(CONFIG / "dev.json"))[1]
    args.output.mkdir(parents=True, exist_ok=False)
    tables = ["# Assignment and sensor-noise analysis on previously seen dev\n"]
    results = {}
    for level in LEVELS:
        print(
            f"Running {level} on {len(layouts)} previously seen dev layouts.",
            flush=True,
        )
        directory = args.output / level
        directory.mkdir()
        results[level] = compare(args.dataset, directory, layouts, level)
        table = _table(results[level], level).replace("# Memory repair on ", "## ", 1)
        tables.append(table)
        print(table, flush=True)
    (args.output / "summary.json").write_text(
        json.dumps(
            {
                "freeze": FREEZE,
                "split": "previously seen dev",
                "layouts": layouts,
                "seed": SEED,
                "levels": LEVELS,
                "results": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.output / "results.md").write_text("\n".join(tables), encoding="utf-8")


if __name__ == "__main__":
    main()
