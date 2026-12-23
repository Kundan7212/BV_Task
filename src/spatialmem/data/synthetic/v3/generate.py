"""Materialize benchmark v3 dev as one store per independent episode."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, TextIO

import numpy as np

from spatialmem.data.synthetic.v2.generate import Commit, RoomSeed, ThresholdFreeze
from spatialmem.data.synthetic.v2.scene import GAPS
from spatialmem.data.synthetic.v3.queries import examples
from spatialmem.data.synthetic.v3.scene import (
    Appearance,
    Episode,
    layout,
    make_episode,
    plans,
    read_palettes,
)
from spatialmem.query.records import LastSeen
from spatialmem.schema import Record


class Manifest(Record):
    version: Literal[3]
    split: Literal["dev", "test"]
    generator_commit: Commit
    metadata_probe_commit: Commit
    rooms: tuple[RoomSeed, ...]


def _release(manifest: Manifest, freeze: ThresholdFreeze | None) -> None:
    if manifest.split == "test" and (
        freeze is None
        or freeze.generator_commit != manifest.generator_commit
        or freeze.position_tolerance_m != 0.33
    ):
        raise ValueError(
            "benchmark v3 test is sealed until matching thresholds are frozen"
        )


def _line(stream: TextIO, data: object) -> None:
    stream.write(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


def _episode(root: Path, room_id: str, episode: Episode, counts: Counter[str]) -> None:
    public = root / "inputs" / room_id / episode.id
    private = root / "private" / room_id / episode.id
    arrays = public / "arrays"
    arrays.mkdir(parents=True)
    private.mkdir(parents=True)
    plan = episode.plan
    counts[f"episode/{plan.gap}/{plan.event}"] += 1
    counts[f"frames/{len(episode.shots)}"] += 1
    gap_low, gap_high = GAPS[plan.gap]
    actual_gaps = {}
    for key in ("a", "b"):
        visits = [
            [
                shot.frame.timestamp
                for shot in shots
                if any(
                    region.instance == key and region.pixels >= 12
                    for region in shot.image.regions
                )
            ]
            for shots in (
                episode.shots[: episode.arrival],
                episode.shots[episode.arrival :],
            )
        ]
        if all(visits):
            elapsed = min(visits[1]) - max(visits[0])
            if not gap_low <= elapsed <= gap_high:
                raise ValueError(
                    f"observed {plan.gap} gap {elapsed} ms outside bounds in {episode.id}"
                )
            actual_gaps[key] = elapsed
    if not actual_gaps:
        raise ValueError(
            f"no look-alike observed on both sides of the gap in {episode.id}"
        )
    (private / "event.json").write_text(
        json.dumps(
            {
                "event": plan.event,
                "gap": plan.gap,
                "observed_gaps_ms": actual_gaps,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with (
        (public / "frames.jsonl").open("w", encoding="utf-8", newline="\n") as metadata,
        (private / "oracle_boxes.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as boxes,
    ):
        for shot in episode.shots:
            frame_id = shot.frame.frame_id
            metadata.write(shot.frame.model_dump_json() + "\n")
            np.savez(
                arrays / f"{frame_id}.npz", rgb=shot.image.rgb, depth=shot.image.depth
            )
            _line(
                boxes,
                {
                    "frame_id": frame_id,
                    "objects": [
                        {
                            "instance": region.instance,
                            "det_id": shot.detections.get(region.instance),
                            "box": region.box,
                            "size": episode.sizes[region.instance],
                            "centre": shot.positions[region.instance],
                            "visible_pixels": region.pixels,
                        }
                        for region in shot.image.regions
                    ],
                },
            )
    with (
        (public / "queries.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as query_file,
        (private / "labels.jsonl").open("w", encoding="utf-8", newline="\n") as labels,
    ):
        for i, row in enumerate(examples(episode)):
            query_file.write(row.query.model_dump_json() + "\n")
            truth = row.true_answer
            counts[f"query/{row.query.kind}/{row.answerable}"] += 1
            if isinstance(truth, (bool, str)) or truth is None:
                counts[f"truth/{plan.gap}/{row.case}/{truth}"] += 1
            _line(
                labels,
                {
                    "query_index": i,
                    "kind": row.query.kind,
                    "answerable": row.answerable,
                    "case": row.case,
                    "trial": row.trial,
                    "true_answer": truth.model_dump()
                    if isinstance(truth, LastSeen)
                    else truth,
                },
            )


def generate(
    manifest: Manifest,
    appearance: Appearance,
    output: Path,
    *,
    freeze: ThresholdFreeze | None = None,
) -> dict[str, int]:
    _release(manifest, freeze)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    with TemporaryDirectory(prefix=".v3-", dir=output.parent) as directory:
        staged = Path(directory) / "dataset"
        for seed in manifest.rooms:
            geometry = layout(seed.seed)
            for plan in plans(seed.seed):
                _episode(
                    staged,
                    seed.room_id,
                    make_episode(seed.room_id, geometry, plan, appearance),
                    counts,
                )
        (staged / "counts.json").write_text(
            json.dumps(dict(sorted(counts.items())), indent=2) + "\n", encoding="utf-8"
        )
        staged.rename(output)
    return dict(sorted(counts.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark_v3"))
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    freeze = None
    if args.split == "test":
        gate = args.config / "threshold_freeze.json"
        if not gate.is_file():
            parser.error(
                "benchmark v3 test is sealed until matching thresholds are frozen"
            )
        freeze = ThresholdFreeze.model_validate_json(gate.read_bytes())
    manifest = Manifest.model_validate_json(
        (args.config / f"{args.split}.json").read_bytes()
    )
    if manifest.split != args.split:
        parser.error("manifest split does not match requested split")
    palettes = read_palettes(args.config / "appearance.json")
    appearance = palettes.dev if manifest.split == "dev" else palettes.test
    counts = generate(
        manifest,
        appearance,
        args.output or Path(f"datasets/benchmark-v3-{args.split}"),
        freeze=freeze,
    )
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
