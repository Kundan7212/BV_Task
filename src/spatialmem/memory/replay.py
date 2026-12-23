"""Replay a public episode query with evidence, status, and revisions."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from spatialmem.baselines.observations import SizePrior
from spatialmem.data.inputs import load_binary_inputs
from spatialmem.memory.model import MemoryRunner, Settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="public episode input directory")
    parser.add_argument("index", type=int)
    parser.add_argument(
        "--settings", type=Path, default=Path("configs/memory_dev_selected.json")
    )
    parser.add_argument(
        "--prior", type=Path, default=Path("configs/benchmark_v3/size_prior.json")
    )
    parser.add_argument("--greedy", action="store_true")
    args = parser.parse_args()
    store, queries = load_binary_inputs(args.episode)
    if not 0 <= args.index < len(queries):
        parser.error("query index is outside the episode")
    settings = Settings.model_validate(
        json.loads(args.settings.read_text(encoding="utf-8"))["memory"]
    )
    prior = SizePrior.model_validate_json(args.prior.read_bytes())
    runner = MemoryRunner(store, prior, settings, greedy=args.greedy)
    query = queries[args.index]
    prediction = runner.predict(query)
    snapshot = runner.inspect(query)
    print(
        json.dumps(
            {
                "query": query.model_dump(),
                "prediction": prediction.model_dump(),
                "positions": [
                    {
                        "tracklet": track.observations[0].ref.model_dump(),
                        "last_sighting": track.latest.sighting.location.model_dump(),
                        "status": status,
                    }
                    for track, status in zip(
                        snapshot.tracks, snapshot.statuses, strict=True
                    )
                ],
                "revisions": [asdict(item) for item in snapshot.revisions],
                "pruned_frames": snapshot.pruned_frames,
            },
            default=lambda item: item.model_dump(),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
