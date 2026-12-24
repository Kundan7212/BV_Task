"""Check full serialized answers under changes to future observations."""

from collections.abc import Callable

from spatialmem.data.arrays import ArrayFrame
from spatialmem.data.store import CausalStore
from spatialmem.eval.frozen import FrozenPredictor
from spatialmem.query.records import Query


def check_episode(
    store: CausalStore[ArrayFrame],
    queries: tuple[Query, ...],
    factory: Callable[[CausalStore[ArrayFrame]], FrozenPredictor],
) -> dict[str, int]:
    # Only the harness reads the original complete episode. Each predictor
    # sees a fresh store that checks its time boundary before the reader.
    late_query = max(queries, key=lambda q: q.t)
    # The maximum query time can precede the last frame.
    full = store.for_query(late_query.model_copy(update={"t": 2**63 - 1}))
    frames = full.frames()
    cases: dict[str, tuple[Query, list[ArrayFrame]]] = {}
    for query in sorted(queries, key=lambda item: item.t):
        future = [frame for frame in frames if frame.timestamp > query.t]
        if len(future) >= 2:
            cases.setdefault(query.kind, (query, future))

    for query, future in cases.values():
        modified = future[0].model_copy(
            update={"rgb": 255 - future[0].rgb, "depth": future[0].depth * 0}
        )
        added = future[-1].model_copy(
            update={
                "frame_id": "audit-added-future",
                "timestamp": future[-1].timestamp + 1,
            }
        )
        variants = (
            ("original", frames),
            ("add", (*frames, added)),
            (
                "modify",
                tuple(
                    modified if f.frame_id == modified.frame_id else f for f in frames
                ),
            ),
            ("delete", tuple(f for f in frames if f.frame_id != future[-1].frame_id)),
        )
        original = None
        for name, variant in variants:
            payload = {frame.frame_id: frame for frame in variant}

            def read(
                frame_id: str, data: dict[str, ArrayFrame] = payload, t: int = query.t
            ) -> ArrayFrame:
                frame = data[frame_id]
                if frame.timestamp > t:
                    raise AssertionError(f"predictor read future payload {frame_id}")
                return frame

            predictor = factory(CausalStore(variant, read))
            answer = predictor.operating(query).model_dump_json()
            if name == "original":
                original = answer
            elif answer != original:
                raise AssertionError(f"{query.kind} answer changed after future {name}")
    return {kind: 1 for kind in cases}
