"""Latest-view and last-sighting CPU baselines."""

from dataclasses import dataclass
from math import dist
from typing import Literal

from spatialmem.baselines.observations import Sighting, SizePrior, measure
from spatialmem.data.arrays import ArrayFrame, ArrayFrameStore
from spatialmem.data.store import QueryFrames
from spatialmem.query.records import (
    Answer,
    BoxRef,
    LastSeenAnswer,
    LastSeenQuery,
    LeftRightAnswer,
    LeftRightQuery,
    Query,
    SameObjectAnswer,
)
from spatialmem.schema import Record

Baseline = Literal["latest-view", "last-sighting"]
BASELINES: tuple[Baseline, ...] = ("latest-view", "last-sighting")


class Gates(Record):
    distance: float = 0.85
    appearance: float = 0.20
    quality: float = 0.0
    margin: float = 0.04


def _unknown(query: Query) -> Answer:
    match query.kind:
        case "same_object":
            return SameObjectAnswer(
                answer="unknown", confidence=0, supporting_frame_ids=()
            )
        case "left_right":
            return LeftRightAnswer(
                answer="unknown", confidence=0, supporting_frame_ids=()
            )
        case "last_seen":
            return LastSeenAnswer(
                answer="unknown", confidence=0, supporting_frame_ids=()
            )


def _order(
    query: LeftRightQuery,
    a: Sighting,
    b: Sighting,
    confidence: float,
    support: tuple[str, ...],
    margin: float,
) -> Answer:
    delta = a.location.position[0] - b.location.position[0]
    if abs(delta) < margin:
        return _unknown(query)
    return LeftRightAnswer(
        answer="left" if delta < 0 else "right",
        confidence=confidence * min(1.0, abs(delta) / 0.5),
        supporting_frame_ids=support,
    )


@dataclass
class Track:
    last: Sighting
    confidence: float
    frames: list[str]


class BaselineRunner:
    """A room-scoped cache of measurements from frames already permitted by the store."""

    def __init__(
        self,
        store: ArrayFrameStore,
        method: Baseline,
        prior: SizePrior | None = None,
        gates: Gates | None = None,
        measurements: dict[str, dict[str, Sighting]] | None = None,
    ) -> None:
        self._store, self._method = store, method
        self._prior = prior
        self._gates = gates or Gates()
        self._measurements = measurements if measurements is not None else {}

    def predict(self, query: Query) -> Answer:
        view = self._store.for_query(query)
        answer = (
            self._latest(view, query)
            if self._method == "latest-view"
            else self._last_sighting(view, query)
        )
        view.validate_answer(answer)
        return answer

    def _measure(
        self, view: QueryFrames[ArrayFrame], frame_id: str
    ) -> dict[str, Sighting]:
        if frame_id not in self._measurements:
            self._measurements[frame_id] = measure(view.frame(frame_id), self._prior)
        return {
            key: item
            for key, item in self._measurements[frame_id].items()
            if item.quality >= self._gates.quality
        }

    def _latest(self, view: QueryFrames[ArrayFrame], query: Query) -> Answer:
        frame_id = view.latest_info().frame_id
        if query.a.frame_id != frame_id or (
            not isinstance(query, LastSeenQuery) and query.b.frame_id != frame_id
        ):
            return _unknown(query)
        if query.kind == "same_object":
            return SameObjectAnswer(
                answer=query.a.det_id == query.b.det_id,
                confidence=1.0,
                supporting_frame_ids=(frame_id,),
            )
        measured = self._measure(view, frame_id)
        a = measured.get(query.a.det_id)
        if a is None:
            return _unknown(query)
        if isinstance(query, LastSeenQuery):
            return LastSeenAnswer(
                answer=a.location,
                confidence=a.quality,
                supporting_frame_ids=(frame_id,),
            )
        b = measured.get(query.b.det_id)
        if b is None:
            return _unknown(query)
        return _order(
            query, a, b, min(a.quality, b.quality), (frame_id,), self._gates.margin
        )

    def _last_sighting(self, view: QueryFrames[ArrayFrame], query: Query) -> Answer:
        tracks: list[Track] = []
        assignments: dict[BoxRef, int] = {}
        frame_ids = view.frame_ids()
        for frame_id in frame_ids:
            seen = tuple(self._measure(view, frame_id).values())
            edges = []
            for track_id, track in enumerate(tracks):
                for index, item in enumerate(seen):
                    distance = dist(
                        track.last.location.position, item.location.position
                    )
                    color = dist(track.last.chroma, item.chroma)
                    if (
                        distance <= self._gates.distance
                        and color <= self._gates.appearance
                    ):
                        cost = (
                            0.65 * distance / self._gates.distance
                            + 0.35 * color / self._gates.appearance
                        )
                        edges.append((cost, track_id, index))
            used_tracks: set[int] = set()
            used_detections: set[int] = set()
            for cost, track_id, index in sorted(edges):
                if track_id in used_tracks or index in used_detections:
                    continue
                item = seen[index]
                track = tracks[track_id]
                track.last = item
                track.confidence = min(track.confidence, 1 - 0.8 * cost)
                track.frames.append(frame_id)
                assignments[item.ref] = track_id
                used_tracks.add(track_id)
                used_detections.add(index)
            for index, item in enumerate(seen):
                if index not in used_detections:
                    assignments[item.ref] = len(tracks)
                    tracks.append(Track(item, 1.0, [frame_id]))

        a_id = assignments.get(query.a)
        if a_id is None:
            return _unknown(query)
        a = tracks[a_id]
        if isinstance(query, LastSeenQuery):
            return LastSeenAnswer(
                answer=a.last.location,
                confidence=min(a.confidence, a.last.quality),
                supporting_frame_ids=tuple(a.frames),
            )
        b_id = assignments.get(query.b)
        if b_id is None:
            return _unknown(query)
        b = tracks[b_id]
        used = set(a.frames) | set(b.frames)
        support = tuple(frame_id for frame_id in frame_ids if frame_id in used)
        confidence = min(a.confidence, b.confidence)
        if query.kind == "same_object":
            if a_id != b_id:
                confidence = min(confidence, 0.65)
            return SameObjectAnswer(
                answer=a_id == b_id,
                confidence=confidence,
                supporting_frame_ids=support,
            )
        oldest = min(a.last.location.timestamp, b.last.location.timestamp)
        confidence = min(confidence, a.last.quality, b.last.quality) / (
            1 + (query.t - oldest) / 3000
        )
        return _order(query, a.last, b.last, confidence, support, self._gates.margin)
