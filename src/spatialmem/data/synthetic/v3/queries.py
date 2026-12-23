"""Sample balanced public requests and compute causal, private labels."""

from random import Random

from spatialmem.data.synthetic.v2.oracle import (
    MIN_VISIBLE_PIXELS,
    Evidence,
    Signal,
    answerable,
)
from spatialmem.data.synthetic.v2.queries import Example
from spatialmem.data.synthetic.v2.scene import Shot
from spatialmem.data.synthetic.v3.scene import Episode
from spatialmem.eval.metrics import Truth
from spatialmem.query.records import (
    LastSeen,
    LastSeenQuery,
    LeftRightQuery,
    Query,
    SameObjectQuery,
)


def evidence(shots: tuple[Shot, ...]) -> tuple[Evidence, ...]:
    return tuple(
        Evidence(
            shot.frame.frame_id,
            shot.frame.timestamp,
            tuple(
                Signal(
                    region.signature,
                    region.pixels,
                    region.position,
                    region.x_extent,
                    region.mark_color,
                    region.mark_pixels,
                    shot.detections.get(region.instance),
                    region.signature == "protected_finish",
                )
                for region in shot.image.regions
            ),
        )
        for shot in shots
    )


def examples(episode: Episode) -> list[Example]:
    rng = Random(episode.plan.seed ^ 193729)
    before, after = episode.shots[: episode.arrival], episode.shots[episode.arrival :]
    observed = evidence(episode.shots)
    rows: list[Example] = []

    def add(query: Query, truth: Truth, case: str) -> None:
        known = truth is not None and answerable(query, observed)
        rows.append(Example(query, truth, known, case, episode.plan.index))

    pre = [shot for shot in before if {"a", "b"} <= shot.detections.keys()]
    if not pre:
        raise ValueError(f"both reference bins were never detected in {episode.id}")
    arrival_positions = after[0].positions
    survivors = sorted({"a", "b"} & arrival_positions.keys())
    start = rng.choice(pre)
    for cutoff in sorted(rng.sample(range(len(after)), 2)):
        current = after[cutoff]
        t = current.frame.timestamp + rng.randint(0, 160)
        later = [shot for shot in after if shot.frame.timestamp <= t]
        viable = [
            (shot, key) for shot in later for key in survivors if key in shot.detections
        ]
        if viable:
            endpoint, key = rng.choice(viable)
            other = "b" if key == "a" else "a"
            source = rng.choice(pre)
            negative_ref = (
                endpoint.ref("c") if "c" in endpoint.detections else endpoint.ref(key)
            )
            negative_source = source.ref(key if "c" in endpoint.detections else other)
            add(
                SameObjectQuery(t=t, a=source.ref(key), b=endpoint.ref(key)),
                True,
                "cross_visit_identity",
            )
            add(
                SameObjectQuery(t=t, a=negative_source, b=negative_ref),
                False,
                "cross_visit_identity",
            )

        for first, second, template in (
            ("a", "b", "pair_order"),
            ("u", rng.choice(survivors), "aux_order"),
        ):
            references = [
                shot for shot in before if {first, second} <= shot.detections.keys()
            ]
            if not references:
                continue
            source = rng.choice(references)
            for a, b in ((first, second), (second, first)):
                truth: Truth = None
                if a in current.positions and b in current.positions:
                    x, y = current.positions[a][0], current.positions[b][0]
                    truth = ("left" if x < y else "right") if x != y else None
                add(
                    LeftRightQuery(t=t, a=source.ref(a), b=source.ref(b)),
                    truth,
                    template,
                )

        latest = later[-1]
        visible = sorted(latest.detections)
        if len(visible) >= 2:
            recent_a, recent_b = rng.sample(visible, 2)
            for a, b in ((recent_a, recent_b), (recent_b, recent_a)):
                x, y = latest.positions[a][0], latest.positions[b][0]
                truth = ("left" if x < y else "right") if x != y else None
                add(
                    LeftRightQuery(t=t, a=latest.ref(a), b=latest.ref(b)),
                    truth,
                    "observed_order",
                )

        for key in (rng.choice(("a", "b")), "u"):
            refs = [shot for shot in before if key in shot.detections]
            if not refs:
                continue
            source = rng.choice(refs) if key == "u" else start
            if key in latest.detections and rng.random() < .45:
                source = latest
            last = next(
                shot
                for shot in reversed(episode.shots)
                if shot.frame.timestamp <= t
                and any(
                    r.instance == key and r.pixels >= MIN_VISIBLE_PIXELS
                    for r in shot.image.regions
                )
            )
            add(
                LastSeenQuery(t=t, a=source.ref(key)),
                LastSeen(position=last.positions[key], timestamp=last.frame.timestamp),
                "last_sighting",
            )
    rng.shuffle(rows)
    return rows
