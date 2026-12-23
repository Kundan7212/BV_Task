"""Give query code access to only its available frames."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable

from spatialmem.data.frames import Frame
from spatialmem.query.records import Answer, BoxRef, LastSeen, LastSeenQuery, Query


class FrameStore:
    """Snapshot an observed sequence and issue query-scoped views."""

    def __init__(self, frames: Iterable[Frame]) -> None:
        self._frames = tuple(
            sorted(
                (frame.model_copy(deep=True) for frame in frames),
                key=lambda frame: (frame.timestamp, frame.frame_id),
            )
        )
        if len({frame.frame_id for frame in self._frames}) != len(self._frames):
            raise ValueError("frame IDs must be unique across visits")
        self._timestamps = tuple(frame.timestamp for frame in self._frames)

    def for_query(self, query: Query) -> QueryFrames:
        """Check the query's box references before exposing any frame data."""
        if type(query.t) is not int:
            raise ValueError("query time must be an integer in milliseconds")
        end = bisect_right(self._timestamps, query.t)
        return QueryFrames(query, self._frames[:end])


class QueryFrames:
    """A fixed view whose frame data ends at the query time."""

    def __init__(self, query: Query, frames: tuple[Frame, ...]) -> None:
        self._kind = query.kind
        self._time = query.t
        self._frames = {frame.frame_id: frame for frame in frames if frame.timestamp <= self._time}
        self._validate_box(query.a)
        if not isinstance(query, LastSeenQuery):
            self._validate_box(query.b)

    def _find(self, frame_id: str) -> Frame:
        if frame_id not in self._frames:
            raise KeyError(f"frame {frame_id!r} is unavailable at t={self._time}")
        return self._frames[frame_id]

    def _validate_box(self, ref: BoxRef) -> None:
        frame = self._find(ref.frame_id)
        if all(box.det_id != ref.det_id for box in frame.boxes):
            raise KeyError(f"detection {ref.det_id!r} is absent in frame {ref.frame_id!r}")

    def frame(self, frame_id: str) -> Frame:
        return self._find(frame_id).model_copy(deep=True)

    def frames(self) -> tuple[Frame, ...]:
        return tuple(frame.model_copy(deep=True) for frame in self._frames.values())

    def validate_answer(self, answer: Answer) -> None:
        """Reject evidence unavailable to the query."""
        if answer.kind != self._kind:
            raise ValueError("answer kind must match the query")
        for frame_id in answer.supporting_frame_ids:
            self._find(frame_id)
        if isinstance(answer.answer, LastSeen) and answer.answer.timestamp > self._time:
            raise ValueError("last-seen time is later than the query")
