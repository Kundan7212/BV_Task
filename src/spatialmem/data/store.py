"""Give query code access to only its available frames."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Iterable
from typing import Generic, TypeVar

from spatialmem.data.frames import Frame, FrameInfo
from spatialmem.query.records import Answer, BoxRef, LastSeen, LastSeenQuery, Query

T = TypeVar("T")


class CausalStore(Generic[T]):
    """Index observation metadata separately from the payload reader."""

    def __init__(self, frames: Iterable[FrameInfo], read: Callable[[str], T]) -> None:
        self._read = read
        self._frames = tuple(
            sorted(frames, key=lambda frame: (frame.timestamp, frame.frame_id))
        )
        if len({frame.frame_id for frame in self._frames}) != len(self._frames):
            raise ValueError("frame IDs must be unique across visits")
        self._timestamps = tuple(frame.timestamp for frame in self._frames)

    def for_query(self, query: Query) -> QueryFrames[T]:
        """Check the query's box references before exposing any frame data."""
        if type(query.t) is not int:
            raise ValueError("query time must be an integer in milliseconds")
        end = bisect_right(self._timestamps, query.t)
        return QueryFrames(query, self._frames[:end], self._read)


class FrameStore(CausalStore[Frame]):
    """In-memory frame store for legacy fixtures."""

    def __init__(self, frames: Iterable[Frame]) -> None:
        snapshots = tuple(frame.model_copy(deep=True) for frame in frames)
        by_id = {frame.frame_id: frame for frame in snapshots}
        super().__init__(
            snapshots, lambda frame_id: by_id[frame_id].model_copy(deep=True)
        )


class QueryFrames(Generic[T]):
    """A fixed view whose frame data ends at the query time."""

    def __init__(
        self, query: Query, frames: tuple[FrameInfo, ...], read: Callable[[str], T]
    ) -> None:
        self._query = query
        self._kind = query.kind
        self._time = query.t
        self._frames = {
            frame.frame_id: frame for frame in frames if frame.timestamp <= self._time
        }

        def read_visible(frame_id: str) -> T:
            self._find(frame_id)
            return read(frame_id)

        self._read = read_visible
        self._validate_box(query.a)
        if not isinstance(query, LastSeenQuery):
            self._validate_box(query.b)

    def _find(self, frame_id: str) -> FrameInfo:
        if frame_id not in self._frames:
            raise KeyError(f"frame {frame_id!r} is unavailable at t={self._time}")
        return self._frames[frame_id]

    def _validate_box(self, ref: BoxRef) -> None:
        frame = self._find(ref.frame_id)
        if all(box.det_id != ref.det_id for box in frame.boxes):
            raise KeyError(
                f"detection {ref.det_id!r} is absent in frame {ref.frame_id!r}"
            )

    def frame(self, frame_id: str) -> T:
        return self._read(frame_id)

    def frame_ids(self) -> tuple[str, ...]:
        return tuple(self._frames)

    def latest_info(self) -> FrameInfo:
        return self._frames[next(reversed(self._frames))].model_copy(deep=True)

    def frames(self) -> tuple[T, ...]:
        return tuple(self._read(frame_id) for frame_id in self._frames)

    def restrict(self, frame_ids: Iterable[str]) -> QueryFrames[T]:
        """Create a narrower causal view, still requiring the query boxes."""
        keep = set(frame_ids)
        for frame_id in keep:
            self._find(frame_id)
        return QueryFrames(
            self._query,
            tuple(frame for key, frame in self._frames.items() if key in keep),
            self.frame,
        )

    def validate_answer(self, answer: Answer) -> None:
        """Reject evidence unavailable to the query."""
        if answer.kind != self._kind:
            raise ValueError("answer kind must match the query")
        for frame_id in answer.supporting_frame_ids:
            self._find(frame_id)
        if isinstance(answer.answer, LastSeen) and answer.answer.timestamp > self._time:
            raise ValueError("last-seen time is later than the query")
