"""Command-line entry point for generating public inputs and private labels."""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

from spatialmem.data.synthetic.benchmark import examples
from spatialmem.data.synthetic.room import make_observations, read_config
from spatialmem.query.records import LastSeen

SPLITS = ("dev", "test")


def _write_lines(path: Path, lines: Iterable[str]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for line in lines:
            stream.write(line + "\n")


def _write_room(config_path: Path, public: Path, private: Path) -> None:
    observations = make_observations(read_config(config_path))
    cases = examples(observations)
    public.mkdir(parents=True)
    private.mkdir(parents=True)
    _write_lines(
        public / "frames.jsonl", (obs.frame.model_dump_json() for obs in observations)
    )
    _write_lines(
        public / "queries.jsonl", (case.query.model_dump_json() for case in cases)
    )
    _write_lines(
        private / "frame_truth.jsonl",
        (
            json.dumps(
                {
                    "frame_id": obs.frame.frame_id,
                    "positions": obs.positions,
                    "visible_boxes": obs.bounds,
                    "visible_tags": sorted(obs.tagged),
                    "detection_objects": {
                        det_id: instance for instance, det_id in obs.detections.items()
                    },
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            for obs in observations
        ),
    )
    _write_lines(
        private / "labels.jsonl",
        (
            json.dumps(
                {
                    "query_index": index,
                    "case": case.case,
                    "label": case.label.model_dump()
                    if isinstance(case.label, LastSeen)
                    else case.label,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            for index, case in enumerate(cases)
        ),
    )


def generate(config_dir: Path, output: Path, splits: tuple[str, ...] = SPLITS) -> None:
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if not splits or not set(splits) <= set(SPLITS) or len(set(splits)) != len(splits):
        raise ValueError("Select dev, test, or both, without duplicates")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".synthetic-", dir=output.parent) as temporary:
        staged = Path(temporary) / "dataset"
        for split in splits:
            _write_room(
                config_dir / f"{split}.json",
                staged / "inputs" / split,
                staged / "private" / split,
            )
        staged.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=Path("configs/synthetic"))
    parser.add_argument("--output", type=Path, default=Path("datasets/synthetic"))
    parser.add_argument("--split", choices=(*SPLITS, "both"), default="both")
    args = parser.parse_args()
    generate(
        args.config_dir, args.output, SPLITS if args.split == "both" else (args.split,)
    )
    print(f"Generated {args.split} RGB-D data at {args.output}")


if __name__ == "__main__":
    main()
