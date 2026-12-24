"""Causal tracklets, competing identities, and query answers."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import dist, exp
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat

from spatialmem.baselines.observations import SizePrior
from spatialmem.data.arrays import ArrayFrame
from spatialmem.data.store import CausalStore, QueryFrames
from spatialmem.matching.assign import k_best
from spatialmem.matching.likelihood import Likelihoods, compare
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
    same_object_score: Literal["world_mass", "direct_pair"] = "world_mass"
    k: Annotated[int, Field(ge=1, le=128)] = 12


@dataclass(frozen=True)
class Tracklet:
    visit: str
    observations: tuple[Observation, ...]
    appearance: Appearance
    provenance: frozenset[str] = frozenset()

    @property
    def latest(self) -> Observation:
        return self.observations[-1]

    def append(self, observation: Observation, evidence: frozenset[str]) -> Tracklet:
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
            self.provenance | evidence,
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
    likelihoods: Likelihoods | None = None,
) -> None:
    group = [i for i, track in enumerate(tracks) if track.visit == visit]
    costs = []
    for obs in observations:
        row: list[float | None] = []
        for i in group:
            track = tracks[i]
            move = dist(track.latest.position, obs.position)
            if move > settings.within_distance:
                row.append(None)
            elif likelihoods is not None:
                body, face = compare(track.appearance, obs.appearance)
                row.append(likelihoods.within.cost(move, body, face))
            else:
                appearance = appearance_distance(track.appearance, obs.appearance)
                row.append(
                    move / settings.within_distance
                    + appearance / settings.within_appearance
                    if appearance <= settings.within_appearance
                    else None
                )
        costs.append(tuple(row))
    assignment = k_best(tuple(costs), (0.55,) * len(group), 0.95, 1, greedy=True)[0][0]
    evidence_sets = []
    for index, obs in enumerate(observations):
        pending = {index}
        used: set[int] = set()
        seen: set[int] = set()
        evidence = {obs.ref.frame_id}
        while pending:
            det = pending.pop()
            seen.add(det)
            for j, cost in enumerate(costs[det]):
                if cost is None or cost >= 1.50 or j in used:
                    continue
                used.add(j)
                track = tracks[group[j]]
                evidence.update(track.provenance)
                pending.update(
                    i
                    for i, row in enumerate(costs)
                    if i not in seen and (edge := row[j]) is not None and edge < 1.50
                )
        evidence_sets.append(frozenset(evidence))
    for obs, link, evidence_frozen in zip(
        observations, assignment.links, evidence_sets, strict=True
    ):
        if link < 0:
            tracks.append(Tracklet(visit, (obs,), obs.appearance, evidence_frozen))
        else:
            i = group[link]
            tracks[i] = tracks[i].append(obs, evidence_frozen)


def _gap_cost(
    earlier: Tracklet,
    new: Tracklet,
    settings: Settings,
    likelihoods: Likelihoods | None,
) -> float | None:
    move = dist(earlier.latest.position, new.observations[0].position)
    if move > settings.gap_distance:
        return None
    if likelihoods is not None:
        body, face = compare(earlier.appearance, new.appearance)
        return likelihoods.gap.cost(move, body, face)
    appearance = appearance_distance(earlier.appearance, new.appearance)
    if appearance > settings.gap_appearance:
        return None
    return settings.position_weight * move + settings.appearance_weight * appearance


def _worlds(
    tracks: list[Tracklet] | tuple[Tracklet, ...],
    settings: Settings,
    statuses: tuple[Status, ...],
    greedy: bool,
    likelihoods: Likelihoods | None = None,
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
                    row.append(_gap_cost(tracks[j], new, settings, likelihoods))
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
        store: CausalStore[ArrayFrame],
        prior: SizePrior,
        settings: Settings,
        *,
        greedy: bool = False,
        permute_rgb: bool = False,
        measurements: dict[str, tuple[Observation, ...]] | None = None,
        likelihoods: Likelihoods | None = None,
    ) -> None:
        self.store, self.prior, self.settings = store, prior, settings
        self.greedy, self.permute_rgb = greedy, permute_rgb
        self.measurements = measurements if measurements is not None else {}
        self.likelihoods = likelihoods
        self.snapshots: dict[str, Snapshot] = {}
        self.scopes: dict[tuple[str, tuple[int, ...]], Snapshot] = {}

    def _observation(self, frame: ArrayFrame) -> tuple[Observation, ...]:
        if frame.frame_id not in self.measurements:
            image = (
                frame.model_copy(update={"rgb": frame.rgb[..., [2, 0, 1]]})
                if self.permute_rgb
                else frame
            )
            self.measurements[frame.frame_id] = observe(image, self.prior)
        return self.measurements[frame.frame_id]

    def _track_frame(
        self, frame: ArrayFrame, prior: tuple[Tracklet, ...]
    ) -> list[Tracklet]:
        tracks = list(prior)
        _within(
            tracks,
            self._observation(frame),
            frame.visit_id,
            self.settings,
            self.likelihoods,
        )
        return tracks

    def _statuses(
        self, frame: ArrayFrame, tracks: list[Tracklet] | tuple[Tracklet, ...]
    ) -> tuple[Status, ...]:
        return tuple(
            "observed"
            if track.latest.ref.frame_id == frame.frame_id
            else location_status(
                frame,
                track.latest.position,
                self.prior,
                self.settings.empty_clearance,
            )
            for track in tracks
        )

    def _snapshot(self, view: QueryFrames[ArrayFrame]) -> Snapshot:
        last: Snapshot | None = None
        for frame_id in view.frame_ids():
            cached = self.snapshots.get(frame_id)
            if cached is not None:
                last = cached
                continue
            frame = view.frame(frame_id)
            tracks = self._track_frame(frame, last.tracks if last else ())
            statuses = self._statuses(frame, tracks)
            worlds, cut = _worlds(
                tracks, self.settings, statuses, self.greedy, self.likelihoods
            )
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

    def predict(
        self,
        query: Query,
        *,
        unthresholded: bool = False,
        compact_citations: bool = True,
    ) -> Answer:
        view = self.store.for_query(query)
        if query.kind == "same_object" and query.a.frame_id == query.b.frame_id:
            answer: Answer = SameObjectAnswer(
                answer=query.a == query.b,
                confidence=1.0,
                supporting_frame_ids=(query.a.frame_id,),
            )
        else:
            state = self._snapshot(view)
            if self.likelihoods is not None:
                state = self._scope(query, state)
            answer = self._answer(query, state, unthresholded)
            if (
                compact_citations
                and self.likelihoods is not None
                and not self.greedy
                and answer.answer != "unknown"
            ):
                ids = self._citation_frames(query, view, state, answer, unthresholded)
                answer = answer.model_copy(update={"supporting_frame_ids": ids})
        view.validate_answer(answer)
        return answer

    def replay(
        self, query: Query, frame_ids: Iterable[str], *, unthresholded: bool = False
    ) -> Answer:
        """Rebuild the answer on only the supplied causal frames."""
        view = self.store.for_query(query).restrict(frame_ids)
        return self._replay(query, view, unthresholded, {})

    def _replay(
        self,
        query: Query,
        view: QueryFrames[ArrayFrame],
        unthresholded: bool,
        prefixes: dict[tuple[str, ...], tuple[Tracklet, ...]],
    ) -> Answer:
        if query.kind == "same_object" and query.a.frame_id == query.b.frame_id:
            return SameObjectAnswer(
                answer=query.a == query.b,
                confidence=1.0,
                supporting_frame_ids=(query.a.frame_id,),
            )
        ids = view.frame_ids()
        tracks: tuple[Tracklet, ...] = ()
        for index, frame_id in enumerate(ids, start=1):
            key = ids[:index]
            if key not in prefixes:
                prefixes[key] = tuple(self._track_frame(view.frame(frame_id), tracks))
            tracks = prefixes[key]
        latest = view.frame(ids[-1])
        statuses = self._statuses(latest, tracks)
        state = Snapshot(
            tracks,
            {
                obs.ref: i
                for i, track in enumerate(tracks)
                for obs in track.observations
            },
            _worlds(tracks, self.settings, statuses, self.greedy)[0]
            if self.likelihoods is None
            else (),
            statuses,
            ids,
            (),
            (),
            latest.frame_id,
            latest.timestamp,
        )
        if self.likelihoods is not None:
            state = self._scope(query, state, cache=False)
        answer = self._answer(query, state, unthresholded)
        view.validate_answer(answer)
        return answer

    def _citation_frames(
        self,
        query: Query,
        view: QueryFrames[ArrayFrame],
        state: Snapshot,
        answer: Answer,
        unthresholded: bool,
    ) -> tuple[str, ...]:
        required = {query.a.frame_id}
        if not isinstance(query, LastSeenQuery):
            required.add(query.b.frame_id)
        if isinstance(answer.answer, LastSeen):
            required.update(
                track.latest.ref.frame_id
                for track in state.tracks
                if track.latest.sighting.location == answer.answer
            )
        if query.kind == "left_right" or (
            len({track.visit for track in state.tracks}) > 1
            and "contradicted" in state.statuses
        ):
            required.add(state.latest_id)
        prefixes: dict[tuple[str, ...], tuple[Tracklet, ...]] = {}

        def sufficient(ids: Iterable[str]) -> bool:
            return (
                self._replay(query, view.restrict(ids), unthresholded, prefixes).answer
                == answer.answer
            )

        order = view.frame_ids()
        if sufficient(required):
            return tuple(key for key in order if key in required)
        keep = set(order)
        scoped = required.union(state.evidence)
        if scoped != keep and sufficient(scoped):
            keep = scoped
        for key in order:
            if key in keep and key not in required:
                trial = keep - {key}
                if sufficient(trial):
                    keep = trial
        return tuple(key for key in order if key in keep)

    def _scope(self, query: Query, state: Snapshot, *, cache: bool = True) -> Snapshot:
        """Recompute independent query components with their own k budget."""
        anchors = [query.a] if isinstance(query, LastSeenQuery) else [query.a, query.b]
        pending = {state.refs[ref] for ref in anchors if ref in state.refs}
        included: set[int] = set()
        while pending:
            i = pending.pop()
            included.add(i)
            a = state.tracks[i]
            for j, b in enumerate(state.tracks):
                if j in included or a.visit == b.visit:
                    continue
                old, new = (a, b) if i < j else (b, a)
                if (
                    dist(old.latest.position, new.observations[0].position)
                    <= self.settings.gap_distance
                ):
                    pending.add(j)
        scope = tuple(sorted(included))
        key = state.latest_id, scope
        if cache and key in self.scopes:
            return self.scopes[key]
        tracks = tuple(state.tracks[i] for i in scope)
        statuses = tuple(state.statuses[i] for i in scope)
        worlds = (
            state.worlds
            if state.worlds and len(scope) == len(state.tracks)
            else _worlds(
                tracks, self.settings, statuses, self.greedy, self.likelihoods
            )[0]
        )
        evidence = {frame for track in tracks for frame in track.provenance}
        if len({track.visit for track in tracks}) > 1 and "contradicted" in statuses:
            evidence.add(state.latest_id)
        scoped = Snapshot(
            tracks,
            {
                obs.ref: i
                for i, track in enumerate(tracks)
                for obs in track.observations
            },
            worlds,
            statuses,
            tuple(sorted(evidence)),
            state.revisions,
            state.pruned_frames,
            state.latest_id,
            state.latest_time,
        )
        if cache:
            self.scopes[key] = scoped
        return scoped

    def _answer(
        self, query: Query, state: Snapshot, unthresholded: bool = False
    ) -> Answer:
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
        if self.likelihoods is not None and strength and a is not None:
            if (
                (self.greedy or self.settings.same_object_score == "direct_pair")
                and query.kind == "same_object"
                and b is not None
                and state.tracks[a].visit != state.tracks[b].visit
            ):
                old, new = sorted((a, b))
                cost = _gap_cost(
                    state.tracks[old],
                    state.tracks[new],
                    self.settings,
                    self.likelihoods,
                )
                logit = -cost if cost is not None else -12.0
                strength = 1 / (
                    1 + exp(-max(-30.0, min(30.0, logit if winner is True else -logit)))
                )
            elif self.greedy:
                roots = state.worlds[0].roots
                resolved = {root: i for i, root in enumerate(roots)}
                indices = (a,) if b is None else (a, b)
                strength *= min(
                    state.tracks[resolved[roots[i]]].latest.sighting.quality
                    for i in indices
                )
        if not unthresholded and strength < self.settings.minimum_confidence:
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
