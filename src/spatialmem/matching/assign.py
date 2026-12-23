"""Deterministic k-best partial one-to-one assignments with births and misses."""

from dataclasses import dataclass
from heapq import heappop, heappush


@dataclass(frozen=True)
class Assignment:
    cost: float
    links: tuple[int, ...]  # -1 is a new track


def k_best(
    costs: tuple[tuple[float | None, ...], ...],
    missing: tuple[float, ...],
    birth: float,
    limit: int,
    greedy: bool = False,
) -> tuple[tuple[Assignment, ...], bool]:
    if limit < 1 or any(len(row) != len(missing) for row in costs):
        raise ValueError("invalid assignment dimensions or limit")
    # Subtract the corresponding miss cost on each matched edge. The sum of
    # all miss costs is now a constant, and births leave it unchanged.
    edges = tuple(
        tuple((c - missing[i], i) for i, c in enumerate(row) if c is not None)
        for row in costs
    )
    base = sum(missing)
    if greedy:
        links = [-1] * len(costs)
        used: set[int] = set()
        total = base + birth * len(costs)
        for cost, det, track in sorted(
            (c, d, j) for d, row in enumerate(edges) for c, j in row
        ):
            if cost >= birth:
                break
            if links[det] == -1 and track not in used:
                links[det] = track
                used.add(track)
                total += cost - birth
        return (Assignment(total, tuple(links)),), False

    # Best-first enumeration with a lower bound that relaxes future
    # one-to-one conflicts. Completed assignments emerge in exact cost order.
    suffix = [0.0] * (len(costs) + 1)
    for i in reversed(range(len(costs))):
        suffix[i] = suffix[i + 1] + min(
            birth, min((c for c, _ in edges[i]), default=birth)
        )
    frontier: list[tuple[float, float, tuple[int, ...], int]] = [
        (base + suffix[0], base, (), 0)
    ]
    winners: list[Assignment] = []
    while frontier and len(winners) < limit:
        _, cost, links_tuple, mask = heappop(frontier)
        row = len(links_tuple)
        if row == len(costs):
            winners.append(Assignment(cost, links_tuple))
            continue
        for extra, track in (*edges[row], (birth, -1)):
            bit = 0 if track < 0 else 1 << track
            if mask & bit:
                continue
            new = cost + extra
            heappush(
                frontier,
                (new + suffix[row + 1], new, (*links_tuple, track), mask | bit),
            )
    return tuple(winners), bool(frontier)
