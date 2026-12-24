"""Load and verify the scoring inputs frozen at e0bdd19."""

from hashlib import sha256
from pathlib import Path
from typing import cast

from spatialmem.baselines.observations import SizePrior
from spatialmem.baselines.predict import BaselineRunner, Gates
from spatialmem.data.arrays import ArrayFrame, ArrayFrameStore
from spatialmem.data.store import CausalStore
from spatialmem.eval.memory_repair import Operating, Selection
from spatialmem.matching.likelihood import Likelihoods
from spatialmem.memory.model import MemoryRunner, Settings
from spatialmem.query.records import Answer, Query

FREEZE = "e0bdd19"
CONFIG = Path("configs/benchmark_v3")
SELECTED = Path("configs/memory_repair_selected.json")
ASSOCIATION = Path("configs/memory_association.json")
HASHES = {
    SELECTED: "d90fd48c1a994d46b49c01dab5bff8bc8a0381abd7dd64dac9c7924ca049ad7a",
    ASSOCIATION: "28bc8b160e53365ae1e1116b8f9d848f9bc9b51761484b13114d5b1d31e320c9",
    CONFIG
    / "size_prior.json": "992813ae5f554c16f57f3a32fbe5df391d89ef4d49fce097c49caaf30e1453bd",
    CONFIG
    / "scoring.json": "e3f36a05b754da766d1324a2e759cc034da3bc220cb471ede2ab1719c1c73ded",
}


def load_frozen() -> tuple[Selection, SizePrior, Likelihoods]:
    for path, expected in HASHES.items():
        actual = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if actual != expected:
            raise ValueError(f"{path} differs from the {FREEZE} freeze")
    return (
        Selection.model_validate_json(SELECTED.read_bytes()),
        SizePrior.model_validate_json((CONFIG / "size_prior.json").read_bytes()),
        Likelihoods.model_validate_json(ASSOCIATION.read_bytes()),
    )


class FrozenPredictor:
    def __init__(
        self,
        store: CausalStore[ArrayFrame],
        selection: Operating,
        prior: SizePrior,
        likelihoods: Likelihoods,
    ) -> None:
        method = selection.candidate.method
        self.threshold = selection.threshold
        self.runner: MemoryRunner | BaselineRunner
        if method == "memory" or method == "greedy":
            settings = Settings.model_validate(
                selection.candidate.structural
            ).model_copy(update={"minimum_confidence": self.threshold})
            self.runner = MemoryRunner(
                store,
                prior,
                settings,
                likelihoods=likelihoods,
                greedy=method == "greedy",
            )
        else:
            # The baseline uses the causal view API. The audit supplies the
            # same API with an instrumented payload reader.
            self.runner = BaselineRunner(
                cast(ArrayFrameStore, store),
                method,
                prior,
                Gates.model_validate(selection.candidate.structural),
            )

    def predict(self, query: Query) -> Answer:
        """Raw scores for risk-coverage and swap proposals."""
        if isinstance(self.runner, MemoryRunner):
            return self.runner.predict(
                query, unthresholded=True, compact_citations=False
            )
        return self.runner.predict(query)

    def operating(self, query: Query, raw: Answer | None = None) -> Answer:
        if isinstance(self.runner, MemoryRunner):
            return self.runner.predict(query)
        result = raw if raw is not None else self.runner.predict(query)
        if result.confidence < self.threshold:
            return result.model_copy(
                update={
                    "answer": "unknown",
                    "confidence": 0.0,
                    "supporting_frame_ids": (),
                }
            )
        return result
