"""Decide answerability from visible evidence with a strict time cutoff."""

from dataclasses import dataclass
from itertools import pairwise
from math import dist

from spatialmem.data.frames import RGBPixel
from spatialmem.data.synthetic.geometry import Vec3
from spatialmem.query.records import BoxRef, LastSeenQuery, LeftRightQuery, Query

MIN_VISIBLE_PIXELS = 12
MIN_MARK_PIXELS = 12
CONTINUITY_MS = 150
CURRENT_MS = 150
REACH_M = 0.55


@dataclass(frozen=True)
class Signal:
    signature: str
    pixels: int
    position: Vec3
    x_extent: tuple[float, float]
    mark: RGBPixel | None = None
    mark_pixels: int = 0
    detection: str | None = None
    protected_appearance: bool = False


@dataclass(frozen=True)
class Evidence:
    frame_id: str
    time: int
    signals: tuple[Signal, ...]


def answerable(query: Query, observations: tuple[Evidence, ...]) -> bool:
    frames = tuple(frame for frame in observations if frame.time <= query.t)
    if not frames:
        return False
    signals: list[Signal] = []
    sightings: list[list[int]] = []
    references: dict[tuple[str, str], int] = {}
    for frame in frames:
        row = []
        for signal in frame.signals:
            if signal.pixels < MIN_VISIBLE_PIXELS:
                continue
            index = len(signals)
            row.append(index)
            signals.append(signal)
            if signal.detection is not None:
                references[frame.frame_id, signal.detection] = index
        sightings.append(row)

    roots = list(range(len(signals)))
    for (before, after), (old, new) in zip(
        pairwise(frames), pairwise(sightings), strict=True
    ):
        if not 0 < after.time - before.time <= CONTINUITY_MS:
            continue
        links = [
            (a, b)
            for a in old
            for b in new
            if signals[a].signature == signals[b].signature
            and dist(signals[a].position, signals[b].position) <= REACH_M
        ]
        for a, b in links:
            if (
                sum(x == a for x, _ in links) == 1
                and sum(y == b for _, y in links) == 1
            ):
                roots[b] = roots[a]

    marks: dict[int, set[RGBPixel]] = {}
    for index, signal in enumerate(signals):
        if signal.mark is not None and signal.mark_pixels >= MIN_MARK_PIXELS:
            marks.setdefault(roots[index], set()).add(signal.mark)

    def relation(a: int, b: int) -> bool | None:
        if roots[a] == roots[b]:
            return True
        if signals[a].signature != signals[b].signature:
            return False
        if signals[a].protected_appearance and signals[b].protected_appearance:
            return True
        mark_a, mark_b = marks.get(roots[a], set()), marks.get(roots[b], set())
        if len(mark_a) == len(mark_b) == 1:
            return mark_a == mark_b
        # Different observed surfaces in the same frame are distinct bins.
        if any(a in row and b in row for row in sightings):
            return False
        return None

    def resolve(ref: BoxRef) -> int | None:
        return references.get((ref.frame_id, ref.det_id))

    anchor = resolve(query.a)
    if anchor is None:
        return False
    if isinstance(query, LastSeenQuery):
        for row in reversed(sightings):
            outcomes = [relation(anchor, node) for node in row]
            if outcomes.count(True) == 1:
                return True
            if True in outcomes or None in outcomes:
                return False
        return False
    other = resolve(query.b)
    if other is None:
        return False
    if isinstance(query, LeftRightQuery):
        if query.t - frames[-1].time > CURRENT_MS:
            return False
        lhs = [
            signals[node] for node in sightings[-1] if relation(anchor, node) is True
        ]
        rhs = [signals[node] for node in sightings[-1] if relation(other, node) is True]
        if len(lhs) != 1 or len(rhs) != 1:
            return False
        ax, bx = lhs[0].x_extent, rhs[0].x_extent
        return ax[1] < bx[0] or bx[1] < ax[0]
    return relation(anchor, other) is not None
