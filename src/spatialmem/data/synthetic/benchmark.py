"""Author causal query requests and keep their oracle labels private."""

from dataclasses import dataclass
from math import dist

from spatialmem.data.synthetic.room import LOOKALIKES, Observation
from spatialmem.query.records import (
    LastSeen,
    LastSeenQuery,
    LeftRightQuery,
    Query,
    SameObjectQuery,
)

Label = bool | str | LastSeen


@dataclass(frozen=True)
class Example:
    case: str
    query: Query
    label: Label


def examples(observations: tuple[Observation, ...]) -> tuple[Example, ...]:
    anchor, _, short, short_reveal, long, reveal = observations
    by_frame = {obs.frame.frame_id: obs for obs in observations}

    def known(instance: str, source: Observation, target: Observation, t: int) -> bool:
        if source.frame.visit_id == target.frame.visit_id or instance not in LOOKALIKES:
            return True
        # Continuity is available within a visit. Across unobserved gaps the
        # two otherwise identical bins need visible tags in both visits.
        return all(
            any(
                obs.frame.visit_id == visit
                and obs.frame.timestamp <= t
                and instance in obs.tagged
                for obs in observations
            )
            for visit in (source.frame.visit_id, target.frame.visit_id)
        )

    def label(query: Query, a: str, b: str | None = None) -> Label:
        source = by_frame[query.a.frame_id]
        current = next(obs for obs in observations if obs.frame.timestamp == query.t)
        if isinstance(query, LastSeenQuery):
            sighting = next(
                obs
                for obs in reversed(observations)
                if obs.frame.timestamp <= query.t and a in obs.bounds
            )
            if known(a, source, sighting, query.t):
                return LastSeen(
                    position=sighting.positions[a], timestamp=sighting.frame.timestamp
                )
            return "unknown"
        if b is None:
            raise ValueError("a pair query needs two object references")
        other = by_frame[query.b.frame_id]
        if isinstance(query, SameObjectQuery):
            if a in LOOKALIKES and b in LOOKALIKES:
                if not (
                    known(a, source, other, query.t)
                    and known(b, other, source, query.t)
                ):
                    return "unknown"
            return a == b
        if (
            a not in current.bounds
            or b not in current.bounds
            or not known(a, source, current, query.t)
            or not known(b, other, current, query.t)
        ):
            return "unknown"
        ax, bx = current.positions[a][0], current.positions[b][0]
        if ax == bx:
            return "unknown"
        return "left" if ax < bx else "right"

    nearest_at_long_gap = min(
        sorted(LOOKALIKES),
        key=lambda key: dist(long.positions[key], anchor.positions["a"]),
    )
    cases = []
    for name, observed, now, candidate in (
        ("short_gap_before_tag", short, short, "a"),
        ("short_gap_after_tag", short, short_reveal, "a"),
        ("long_gap_location_match_before_tag", long, long, nearest_at_long_gap),
        ("long_gap_location_match_after_tag", long, reveal, nearest_at_long_gap),
        ("long_gap_identity_after_tag", long, reveal, "a"),
    ):
        pair = SameObjectQuery(
            t=now.frame.timestamp, a=anchor.ref("a"), b=observed.ref(candidate)
        )
        cases.append(Example(name, pair, label(pair, "a", candidate)))
    for name, now in (("anchor", anchor), ("long_gap", long), ("reveal", reveal)):
        relation = LeftRightQuery(
            t=now.frame.timestamp, a=anchor.ref("a"), b=anchor.ref("b")
        )
        sighting = LastSeenQuery(t=now.frame.timestamp, a=anchor.ref("a"))
        cases.append(Example(f"{name}_relation", relation, label(relation, "a", "b")))
        cases.append(Example(f"{name}_sighting", sighting, label(sighting, "a")))
    removed = LastSeenQuery(t=reveal.frame.timestamp, a=anchor.ref("removed"))
    cases.append(
        Example("removed_bin_last_sighting", removed, label(removed, "removed"))
    )
    return tuple(cases)
