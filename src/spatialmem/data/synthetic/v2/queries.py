"""Sample requests and calculate private truth and observable answerability."""

from dataclasses import dataclass
from random import Random

from spatialmem.data.synthetic.v2.oracle import (
    MIN_VISIBLE_PIXELS,
    Evidence,
    Signal,
    answerable,
)
from spatialmem.data.synthetic.v2.scene import Shot, Trial
from spatialmem.eval.metrics import Truth
from spatialmem.query.records import (
    LastSeen,
    LastSeenQuery,
    LeftRightQuery,
    Query,
    SameObjectQuery,
)


@dataclass(frozen=True)
class Example:
    query: Query
    true_answer: Truth
    answerable: bool
    case: str
    trial: int


def evidence(shots: tuple[Shot, ...]) -> tuple[Evidence, ...]:
    return tuple(
        Evidence(
            shot.frame.frame_id,
            shot.frame.timestamp,
            tuple(
                Signal(
                    r.signature,
                    r.pixels,
                    r.position,
                    r.x_extent,
                    r.mark_color,
                    r.mark_pixels,
                    shot.detections.get(r.instance),
                )
                for r in shot.image.regions
            ),
        )
        for shot in shots
    )


def examples(shots: tuple[Shot, ...], trial: Trial) -> list[Example]:
    anchor, _, pre, arrival, ongoing, _, reveal = shots
    observed = evidence(shots)
    rng = Random(trial.seed ^ 86231)
    a, b = ("a", "b") if rng.getrandbits(1) else ("b", "a")
    returned = b if trial.swapped else a
    output: list[Example] = []

    def request(query: Query, truth: Truth, case: str) -> None:
        can_answer = answerable(query, observed)
        if can_answer and truth is None:
            raise ValueError("oracle supported a physically undefined answer")
        output.append(Example(query, truth, can_answer, case, trial.index))

    def last(now: Shot, key: str, source: Shot, case: str) -> None:
        sighting = next(
            shot
            for shot in reversed(shots)
            if shot.frame.timestamp <= now.frame.timestamp
            and any(
                region.instance == key and region.pixels >= MIN_VISIBLE_PIXELS
                for region in shot.image.regions
            )
        )
        request(
            LastSeenQuery(t=now.frame.timestamp, a=source.ref(key)),
            LastSeen(
                position=sighting.positions[key], timestamp=sighting.frame.timestamp
            ),
            case,
        )

    def order(
        now: Shot, x: str, y: str, source: Shot, case: str, *, delay: int = 0
    ) -> None:
        truth: Truth = None
        if x in now.positions and y in now.positions:
            ax, bx = now.positions[x][0], now.positions[y][0]
            if ax != bx:
                truth = "left" if ax < bx else "right"
        request(
            LeftRightQuery(
                t=now.frame.timestamp + delay, a=source.ref(x), b=source.ref(y)
            ),
            truth,
            case,
        )

    for now, case in ((arrival, "pre_reveal"), (reveal, "post_reveal")):
        request(
            SameObjectQuery(
                t=now.frame.timestamp, a=anchor.ref(a), b=arrival.ref(returned)
            ),
            a == returned,
            f"location_match_{case}",
        )
        order(now, a, b, anchor, f"relation_{case}")
        last(now, a, anchor, f"sighting_{case}")
    request(
        SameObjectQuery(t=ongoing.frame.timestamp, a=arrival.ref(a), b=ongoing.ref(a)),
        True,
        "continuity",
    )
    request(
        SameObjectQuery(t=pre.frame.timestamp, a=pre.ref(a), b=pre.ref(b)),
        False,
        "distinct_in_frame",
    )
    order(pre, a, b, pre, "stale_relation", delay=300)
    if "aux" in anchor.detections:
        last(reveal, "aux", anchor, "aux_sighting")
        order(arrival, "aux", a, anchor, "aux_relation")
    elif "aux" in reveal.detections:
        last(reveal, "aux", reveal, "new_aux_sighting")
    return output
