"""Generate released benchmark v2 data and profile the dev split."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Annotated, Literal, TextIO

import numpy as np
from pydantic import Field, FiniteFloat, StringConstraints

from spatialmem.data.inputs import load_binary_inputs
from spatialmem.data.synthetic.v2.oracle import MIN_VISIBLE_PIXELS
from spatialmem.data.synthetic.v2.queries import examples
from spatialmem.data.synthetic.v2.scene import GAPS, Shot, Trial, episode, room, trials
from spatialmem.query.records import LastSeen
from spatialmem.schema import Record

Commit = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]


class RoomSeed(Record):
    room_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+$")]
    seed: int


class Manifest(Record):
    version: Literal[2]
    split: Literal["dev", "test"]
    generator_commit: Commit
    rooms: tuple[RoomSeed, ...]


class ThresholdFreeze(Record):
    generator_commit: Commit
    dev_selection_commit: Commit
    confidence_threshold: Annotated[FiniteFloat, Field(ge=0, le=1)]
    position_tolerance_m: Annotated[FiniteFloat, Field(gt=0)]


def read_manifest(
    directory: Path,
    split: Literal["dev", "test"],
    freeze: ThresholdFreeze | None = None,
) -> Manifest:
    if split == "test" and freeze is None:
        raise ValueError(
            "benchmark v2 test is sealed until thresholds and tolerance are frozen"
        )
    manifest = Manifest.model_validate_json((directory / f"{split}.json").read_bytes())
    if manifest.split != split:
        raise ValueError("manifest split does not match the requested split")
    _check_release(manifest, freeze)
    return manifest


def _check_release(manifest: Manifest, freeze: ThresholdFreeze | None) -> None:
    if manifest.split == "test" and (
        freeze is None or freeze.generator_commit != manifest.generator_commit
    ):
        raise ValueError(
            "benchmark v2 test is sealed until thresholds and tolerance are frozen"
        )


def _line(stream: TextIO, value: object) -> None:
    stream.write(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")


def observed_gaps(shots: tuple[Shot, ...], trial: Trial) -> dict[str, int]:
    result = {}
    for key in ("a", "b"):
        times = [
            shot.frame.timestamp
            for shot in shots
            if any(
                r.instance == key and r.pixels >= MIN_VISIBLE_PIXELS
                for r in shot.image.regions
            )
        ]
        cutoff = shots[3].frame.timestamp
        observed = min(t for t in times if t >= cutoff) - max(
            t for t in times if t < cutoff
        )
        low, high = GAPS[trial.gap]
        if observed != trial.gap_ms or not low <= observed <= high:
            raise ValueError("measured object gap differs from the trial's planned gap")
        result[key] = observed
    return result


def _write_room(public: Path, private: Path, seed: RoomSeed, export: TextIO) -> None:
    arrays = public / "arrays"
    arrays.mkdir(parents=True)
    private.mkdir(parents=True)
    layout = room(seed.seed)
    queries = []
    with (
        (public / "frames.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as frame_file,
        (private / "frame_truth.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as truth_file,
        (private / "trials.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as trial_file,
    ):
        for trial in trials(seed.seed):
            shots = episode(seed.room_id, layout, trial, trial.index * 120_000)
            _line(
                trial_file,
                {
                    "trial": trial.index,
                    "pair": trial.pair,
                    "gap": trial.gap,
                    "gap_ms": observed_gaps(shots, trial),
                    "swapped": trial.swapped,
                    "aux_event": trial.event,
                },
            )
            queries.extend(examples(shots, trial))
            for shot in shots:
                frame_file.write(shot.frame.model_dump_json() + "\n")
                np.savez(
                    arrays / f"{shot.frame.frame_id}.npz",
                    rgb=shot.image.rgb,
                    depth=shot.image.depth,
                )
                _line(
                    truth_file,
                    {
                        "frame_id": shot.frame.frame_id,
                        "trial": trial.index,
                        "positions": shot.positions,
                        "detections": shot.detections,
                        "visible_pixels": {
                            r.instance: r.pixels for r in shot.image.regions
                        },
                        "mark_pixels": {
                            r.instance: r.mark_pixels for r in shot.image.regions
                        },
                    },
                )
    Random(seed.seed ^ 451924).shuffle(queries)
    with (
        (public / "queries.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as query_file,
        (private / "labels.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as label_file,
    ):
        for index, case in enumerate(queries):
            query_file.write(case.query.model_dump_json() + "\n")
            _line(
                export,
                {
                    "room_id": seed.room_id,
                    "query_index": index,
                    "query": case.query.model_dump(),
                },
            )
            truth = case.true_answer
            _line(
                label_file,
                {
                    "query_index": index,
                    "trial": case.trial,
                    "case": case.case,
                    "kind": case.query.kind,
                    "answerable": case.answerable,
                    "true_answer": truth.model_dump()
                    if isinstance(truth, LastSeen)
                    else truth,
                },
            )


def generate(
    manifest: Manifest, output: Path, *, freeze: ThresholdFreeze | None = None
) -> None:
    _check_release(manifest, freeze)
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    if (
        not manifest.rooms
        or len({r.room_id for r in manifest.rooms}) != len(manifest.rooms)
        or len({r.seed for r in manifest.rooms}) != len(manifest.rooms)
    ):
        raise ValueError("room IDs and seeds must be nonempty and unique")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".benchmark-v2-", dir=output.parent) as temporary:
        staged = Path(temporary) / "dataset"
        staged.mkdir()
        with (staged / f"{manifest.split}_queries.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as export:
            for seed in manifest.rooms:
                _write_room(
                    staged / "inputs" / seed.room_id,
                    staged / "private" / seed.room_id,
                    seed,
                    export,
                )
        staged.rename(output)


def profile(output: Path, generation_s: float) -> dict[str, object]:
    events: Counter[str] = Counter()
    gaps: Counter[str] = Counter()
    queries: Counter[str] = Counter()
    paired_reveals: Counter[str] = Counter()
    frames = 0
    metadata_s = first_frame_s = 0.0
    rooms = sorted((output / "inputs").iterdir())
    for path in rooms:
        start = perf_counter()
        store, requests = load_binary_inputs(path)
        view = store.for_query(requests[0])
        loaded = perf_counter()
        view.frame(requests[0].a.frame_id)
        metadata_s += loaded - start
        first_frame_s += perf_counter() - loaded
        frames += sum(1 for _ in (path / "arrays").glob("*.npz"))
        private = output / "private" / path.name
        by_trial: dict[int, str] = {}
        for line in (private / "trials.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            status = "swap" if row["swapped"] else "no_change"
            events[f"pair/{status}"] += 1
            events[f"aux/{row['aux_event']}"] += 1
            gaps[f"{row['gap']}/{status}"] += 1
            by_trial[row["trial"]] = row["gap"]
        for line in (private / "labels.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            status = "answerable" if row["answerable"] else "unanswerable"
            queries[f"{row['kind']}/{status}"] += 1
            if row["case"] == "location_match_post_reveal":
                paired_reveals[f"{by_trial[row['trial']]}/{status}"] += 1
    peak_mib = None
    if sys.platform == "linux":
        import resource

        peak_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)
    return {
        "rooms": len(rooms),
        "frames": frames,
        "queries": sum(queries.values()),
        "by_event": dict(events),
        "by_gap": dict(gaps),
        "post_reveal_trials_by_gap_and_answerability": dict(paired_reveals),
        "by_query_and_answerability": dict(queries),
        "generation_s": round(generation_s, 3),
        "manifest_and_query_load_s_all_rooms": round(metadata_s, 3),
        "first_payload_load_s_all_rooms": round(first_frame_s, 3),
        "cpu_peak_rss_mib": peak_mib,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--manifest-dir", type=Path, default=Path("configs/benchmark_v2")
    )
    parser.add_argument("--output", type=Path, default=Path("datasets/benchmark-v2"))
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    freeze = None
    if args.split == "test":
        freeze_path = args.manifest_dir / "threshold_freeze.json"
        if not freeze_path.is_file():
            parser.error(
                "benchmark v2 test is sealed until thresholds and tolerance are frozen"
            )
        freeze = ThresholdFreeze.model_validate_json(freeze_path.read_bytes())
    manifest = read_manifest(args.manifest_dir, args.split, freeze)
    start = perf_counter()
    generate(manifest, args.output, freeze=freeze)
    elapsed = perf_counter() - start
    print(f"Generated benchmark v2 {args.split} at {args.output}")
    if args.profile:
        print(json.dumps(profile(args.output, elapsed), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
