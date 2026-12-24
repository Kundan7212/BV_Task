"""Replay both times of the packaged RGB-D example on CPU."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from spatialmem.baselines.observations import SizePrior
from spatialmem.data.inputs import load_binary_inputs
from spatialmem.matching.likelihood import Likelihoods
from spatialmem.memory.model import MemoryRunner, Settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, default=Path("samples/v3-episode"))
    args = parser.parse_args()
    config = Path("configs")
    saved = json.loads((config / "memory_repair_selected.json").read_bytes())
    memory = next(
        row for row in saved["methods"] if row["candidate"]["method"] == "memory"
    )
    settings = Settings.model_validate(memory["candidate"]["structural"]).model_copy(
        update={"minimum_confidence": memory["threshold"]}
    )
    prior = SizePrior.model_validate_json(
        (config / "benchmark_v3/size_prior.json").read_bytes()
    )
    likelihoods = Likelihoods.model_validate_json(
        (config / "memory_association.json").read_bytes()
    )
    store, queries = load_binary_inputs(args.episode)
    runner = MemoryRunner(store, prior, settings, likelihoods=likelihoods)
    early, late = queries[:2]
    first = runner.inspect(early)
    final = runner.inspect(late)
    print(
        json.dumps(
            {
                "earlier_ms": early.t,
                "earlier_raw": runner.predict(early, unthresholded=True).model_dump(),
                "earlier_operating": runner.predict(early).model_dump(),
                "later_ms": late.t,
                "later_operating": runner.predict(late).model_dump(),
                "revisions": [
                    asdict(row) for row in final.revisions[len(first.revisions) :]
                ],
            },
            indent=2,
            default=lambda record: record.model_dump(),
        )
    )


if __name__ == "__main__":
    main()
