"""Causal tracklets, competing identities, and query answers."""

from __future__ import annotations

from dataclasses import dataclass
from math import dist, exp
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat

from spatialmem.baselines.observations import SizePrior
from spatialmem.data.arrays import ArrayFrame, ArrayFrameStore
from spatialmem.data.store import QueryFrames
from spatialmem.matching.assign import k_best
from spatialmem.memory.appearance import (
    Appearance,
    Observation,
    appearance_distance,
    observe,
)
from spatialmem.memory.visibility import Status, location_status
from spatialmem.query.records import (
    Answer,
    BoxRef,
    LastSeen,
    LastSeenAnswer,
    LastSeenQuery,
    LeftRightAnswer,
    LeftRightQuery,
    Query,
    SameObjectAnswer,
)
from spatialmem.schema import Record

Positive = Annotated[FiniteFloat, Field(gt=0)]


class Settings(Record):
    within_distance: Positive = 0.60
    within_appearance: Positive = 0.25
    gap_distance: Positive = 3.0
    gap_appearance: Positive = 0.25
    appearance_weight: Positive = 2.6
    position_weight: Positive = 0.38
    birth_cost: Positive = 0.9
    miss_cost: Positive = 0.55
    empty_clearance: Positive = 0.09
    current_window_ms: Annotated[int, Field(gt=0)] = 160
    left_right_margin: Positive = 0.12
    minimum_confidence: Annotated[FiniteFloat, Field(ge=0, le=1)] = 0.57
    k: Annotated[int, Field(ge=1, le=128)] = 12


@dataclass(frozen=True)
class Tracklet:
    visit: str
    observations: tuple[Observation, ...]
    appearance: Appearance

    @property
    def latest(self) -> Observation:
        return self.observations[-1]

    def append(self, observation: Observation) -> Tracklet:
        a, b = self.appearance, observation.appearance
        n = len(self.observations)
        return Tracklet(
            self.visit,
            (*self.observations, observation),
            Appearance(
                (a.chroma * n + b.chroma) / (n + 1),
                a.cells + b.cells,
                a.counts + b.counts,
            ),
        )


@dataclass(frozen=True)
class World:
    cost: float
    roots: tuple[int, ...]


@dataclass(frozen=True)
class Revision:
    frame_id: str
    tracklet: BoxRef
    previous: BoxRef
    current: BoxRef
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class Snapshot:
    tracks: tuple[Tracklet, ...]
    refs: dict[BoxRef, int]
    worlds: tuple[World, ...]
    statuses: tuple[Status, ...]
    evidence: tuple[str, ...]
    revisions: tuple[Revision, ...]
    pruned_frames: tuple[str, ...]
    latest_id: str
    latest_time: int

    def weighted(self) -> tuple[tuple[World, float], ...]:
        weights = [exp(self.worlds[0].cost - w.cost) for w in self.worlds]
        total = sum(weights)
        return tuple(
            (world, weight / total)
            for world, weight in zip(self.worlds, weights, strict=True)
        )


def _within(
    tracks: list[Tracklet],
    observations: tuple[Observation, ...],
    visit: str,
    settings: Settings,
) -> None:
    group = [i for i, track in enumerate(tracks) if track.visit == visit]
    costs = []
    for obs in observations:
        row = []
        for i in group:
            track = tracks[i]
            move = dist(track.latest.position, obs.position)
            appearance = appearance_distance(track.appearance, obs.appearance)
            row.append(
                move / settings.within_distance
                + appearance / settings.within_appearance
                if move <= settings.within_distance
                and appearance <= settings.within_appearance
                else None
            )
        costs.append(tuple(row))
    assignment = k_best(tuple(costs), (0.55,) * len(group), 0.95, 1, greedy=True)[0][0]
    for obs, link in zip(observations, assignment.links, strict=True):
        if link < 0:
            tracks.append(Tracklet(visit, (obs,), obs.appearance))
        else:
            i = group[link]
            tracks[i] = tracks[i].append(obs)


def _worlds(
    tracks: list[Tracklet],
    settings: Settings,
    statuses: tuple[Status, ...],
    greedy: bool,
) -> tuple[tuple[World, ...], bool]:
    groups: dict[str, list[int]] = {}
    for i, track in enumerate(tracks):
        groups.setdefault(track.visit, []).append(i)
    worlds: tuple[World, ...] = (World(0, (-1,) * len(tracks)),)
    pruned = False
    visited: list[int] = []
    keep = 1 if greedy else settings.k
    for group in groups.values():
        candidates = []
        for world in worlds:
            latest_by_root = {world.roots[i]: i for i in visited}
            roots = tuple(latest_by_root)
            old = tuple(latest_by_root.values())
            costs = []
            for i in group:
                new = tracks[i]
                row = []
                for j in old:
                    earlier = tracks[j]
                    move = dist(earlier.latest.position, new.observations[0].position)
                    appearance = appearance_distance(earlier.appearance, new.appearance)
                    row.append(
                        settings.position_weight * move
                        + settings.appearance_weight * appearance
                        if move <= settings.gap_distance
                        and appearance <= settings.gap_appearance
                        else None
                    )
                costs.append(tuple(row))
            # A vacated location favours an unmatched past track. The state
            # can still be re-identified elsewhere on a subsequent visit.
            missing = tuple(
                settings.miss_cost * (0.30 if statuses[j] == "contradicted" else 1.0)
                for j in old
            )
            assignments, cut = k_best(
                tuple(costs), missing, settings.birth_cost, keep, greedy
            )
            pruned |= cut
            for assignment in assignments:
                linked = list(world.roots)
                for i, link in zip(group, assignment.links, strict=True):
                    linked[i] = i if link < 0 else roots[link]
                candidates.append(World(world.cost + assignment.cost, tuple(linked)))
        candidates.sort(key=lambda w: (w.cost, w.roots))
        pruned |= len(candidates) > keep
        worlds = tuple(candidates[:keep])
        visited.extend(group)
    return worlds, pruned


class MemoryRunner:
    """Cache immutable prefix snapshots. No query modifies the association state."""

    def __init__(
        self,
        store: ArrayFrameStore,
        prior: SizePrior,
        settings: Settings,
        *,
        greedy: bool = False,
        permute_rgb: bool = False,
        measurements: dict[str, tuple[Observation, ...]] | None = None,
    ) -> None:
        self.store, self.prior, self.settings = store, prior, settings
        self.greedy, self.permute_rgb = greedy, permute_rgb
        self.measurements = measurements if measurements is not None else {}
        self.snapshots: dict[str, Snapshot] = {}

    def _observation(self, frame: ArrayFrame) -> tuple[Observation, ...]:
        if frame.frame_id not in self.measurements:
            image = (
                frame.model_copy(update={"rgb": frame.rgb[..., [2, 0, 1]]})
                if self.permute_rgb
                else frame
            )
            self.measurements[frame.frame_id] = observe(image, self.prior)
        return self.measurements[frame.frame_id]

    def _snapshot(self, view: QueryFrames[ArrayFrame]) -> Snapshot:
        last: Snapshot | None = None
        for frame_id in view.frame_ids():
            cached = self.snapshots.get(frame_id)
            if cached is not None:
                last = cached
                continue
            frame = view.frame(frame_id)
            tracks = list(last.tracks) if last else []
            _within(tracks, self._observation(frame), frame.visit_id, self.settings)
            statuses: tuple[Status, ...] = tuple(
                "observed"
                if track.latest.ref.frame_id == frame_id
                else location_status(
                    frame,
                    track.latest.position,
                    self.prior,
                    self.settings.empty_clearance,
                )
                for track in tracks
            )
            worlds, cut = _worlds(tracks, self.settings, statuses, self.greedy)
            evidence = {
                obs.ref.frame_id for track in tracks for obs in track.observations
            }
            if any(
                track.visit != frame.visit_id and status == "contradicted"
                for track, status in zip(tracks, statuses, strict=True)
            ):
                evidence.add(frame_id)
            # The previous prefix's track order is preserved by _within.
            revisions = list(last.revisions if last else ())
            if last is not None:
                for i, previous in enumerate(last.worlds[0].roots):
                    current = worlds[0].roots[i]
                    if previous != current:
                        revisions.append(
                            Revision(
                                frame_id,
                                tracks[i].observations[0].ref,
                                tracks[previous].observations[0].ref,
                                tracks[current].observations[0].ref,
                                tuple(sorted(evidence)),
                            )
                        )
            last = Snapshot(
                tuple(tracks),
                {
                    obs.ref: i
                    for i, track in enumerate(tracks)
                    for obs in track.observations
                },
                worlds,
                statuses,
                tuple(sorted(evidence)),
                tuple(revisions),
                (*(last.pruned_frames if last else ()), *((frame_id,) if cut else ())),
                frame_id,
                frame.timestamp,
            )
            self.snapshots[frame_id] = last
        if last is None:
            raise ValueError("a query requires a visible frame reference")
        return last

    def inspect(self, query: Query) -> Snapshot:
        return self._snapshot(self.store.for_query(query))

    def predict(self, query: Query) -> Answer:
        view = self.store.for_query(query)
        if query.kind == "same_object" and query.a.frame_id == query.b.frame_id:
            answer: Answer = SameObjectAnswer(
                answer=query.a == query.b,
                confidence=1.0,
                supporting_frame_ids=(query.a.frame_id,),
            )
        else:
            answer = self._answer(query, self._snapshot(view))
        view.validate_answer(answer)
        return answer

    def _answer(self, query: Query, state: Snapshot) -> Answer:
        a = state.refs.get(query.a)
        b = None if isinstance(query, LastSeenQuery) else state.refs.get(query.b)
        votes: dict[bool | str | int, float] = {}
        if a is not None and (b is not None or isinstance(query, LastSeenQuery)):
            for world, weight in state.weighted():
                key: bool | str | int
                by_root = {root: i for i, root in enumerate(world.roots)}
                lhs = by_root[world.roots[a]]
                if isinstance(query, LastSeenQuery):
                    key = lhs
                elif b is not None:
                    if isinstance(query, LeftRightQuery):
                        rhs = by_root[world.roots[b]]
                        if (
                            query.t - state.latest_time
                            > self.settings.current_window_ms
                            or state.statuses[lhs] != "observed"
                            or state.statuses[rhs] != "observed"
                        ):
                            continue
                        delta = (
                            state.tracks[lhs].latest.position[0]
                            - state.tracks[rhs].latest.position[0]
                        )
                        if abs(delta) <= self.settings.left_right_margin:
                            continue
                        key = "left" if delta < 0 else "right"
                    else:
                        key = world.roots[a] == world.roots[b]
                else:
                    continue
                votes[key] = votes.get(key, 0.0) + weight
        winner, strength = max(
            votes.items(),
            key=lambda row: (row[1], str(row[0])),
            default=("unknown", 0.0),
        )
        if strength < self.settings.minimum_confidence:
            winner, strength = "unknown", 0.0
        strength = min(1.0, strength)
        cited = state.evidence if strength else ()
        if isinstance(query, LastSeenQuery):
            location: LastSeen | Literal["unknown"] = (
                state.tracks[winner].latest.sighting.location
                if type(winner) is int
                else "unknown"
            )
            return LastSeenAnswer(
                answer=location, confidence=strength, supporting_frame_ids=cited
            )
        if isinstance(query, LeftRightQuery):
            answer: Literal["left", "right", "unknown"] = (
                "left"
                if winner == "left"
                else "right"
                if winner == "right"
                else "unknown"
            )
            return LeftRightAnswer(
                answer=answer,
                confidence=strength,
                supporting_frame_ids=cited,
            )
        return SameObjectAnswer(
            answer=winner if isinstance(winner, bool) else "unknown",
            confidence=strength,
            supporting_frame_ids=cited,
        )
