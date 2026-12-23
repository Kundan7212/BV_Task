"""Load only the observation stream and query requests for one room."""

from pathlib import Path

from pydantic import TypeAdapter

from spatialmem.data.arrays import ArrayFrameStore
from spatialmem.data.frames import Frame, FrameInfo
from spatialmem.data.store import FrameStore
from spatialmem.query.records import Query

_QUERY: TypeAdapter[Query] = TypeAdapter(Query)


def load_inputs(directory: Path) -> tuple[FrameStore, tuple[Query, ...]]:
    with (directory / "frames.jsonl").open(encoding="utf-8") as frames:
        store = FrameStore(Frame.model_validate_json(line) for line in frames)
    with (directory / "queries.jsonl").open(encoding="utf-8") as queries:
        return store, tuple(_QUERY.validate_json(line) for line in queries)


def load_binary_inputs(directory: Path) -> tuple[ArrayFrameStore, tuple[Query, ...]]:
    with (directory / "frames.jsonl").open(encoding="utf-8") as frames:
        store = ArrayFrameStore(
            directory / "arrays", (FrameInfo.model_validate_json(line) for line in frames)
        )
    with (directory / "queries.jsonl").open(encoding="utf-8") as queries:
        return store, tuple(_QUERY.validate_json(line) for line in queries)
