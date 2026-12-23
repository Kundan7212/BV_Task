"""Procedural two-visit scenes with independent identities per episode."""

from dataclasses import dataclass, replace
from pathlib import Path
from random import Random
from typing import Literal

from spatialmem.data.frames import Detection, FrameInfo, Intrinsics, RGBPixel
from spatialmem.data.synthetic.geometry import Vec3, look_at
from spatialmem.data.synthetic.v2.render import Surface, render
from spatialmem.data.synthetic.v2.scene import (
    GAPS,
    HEIGHT,
    WIDTH,
    Gap,
    Room,
    Shot,
    room,
)
from spatialmem.schema import Record

Event = Literal["stay", "swap", "move", "add", "remove", "occlude", "miss", "replace"]
EVENTS: tuple[Event, ...] = (
    "stay",
    "swap",
    "move",
    "add",
    "remove",
    "occlude",
    "miss",
    "replace",
)


class Appearance(Record):
    red: tuple[int, int]
    texture: Literal["weave", "stipple"]
    protected_texture: Literal["woven_serial", "stipple_serial"]
    mark_style: Literal["split_stripe", "diamond"]


class Palettes(Record):
    dev: Appearance
    test: Appearance


def read_palettes(path: Path) -> Palettes:
    return Palettes.model_validate_json(path.read_bytes())


@dataclass(frozen=True)
class Plan:
    index: int
    event: Event
    gap: Gap
    gap_ms: int
    seed: int
    protected: bool


def plans(seed: int) -> tuple[Plan, ...]:
    rng = Random(seed)
    gaps: tuple[Gap, ...] = ("short", "long")
    rows = []
    for event in EVENTS:
        protected = event != "replace" and bool(rng.getrandbits(1))
        for gap in gaps:
            low, high = GAPS[gap]
            rows.append(
                (
                    event,
                    gap,
                    rng.randint(low, high - 600),
                    rng.getrandbits(32),
                    protected,
                )
            )
    rng.shuffle(rows)
    return tuple(Plan(i, *row) for i, row in enumerate(rows))


@dataclass(frozen=True)
class Episode:
    id: str
    plan: Plan
    shots: tuple[Shot, ...]
    arrival: int
    sizes: dict[str, Vec3]


def _id(rng: Random) -> str:
    return f"{rng.getrandbits(64):016x}"


def _color(
    rng: Random, appearance: Appearance, green: tuple[int, int], blue: tuple[int, int]
) -> RGBPixel:
    return rng.randint(*appearance.red), rng.randint(*green), rng.randint(*blue)


def _cuboid(
    x: float,
    z: float,
    size: Vec3,
    color: RGBPixel,
    texture: int,
    instance: str,
    signature: str,
    appearance: Appearance,
    mark: RGBPixel | None = None,
    positive: bool = True,
) -> Surface:
    w, h, d = size
    return Surface(
        (x - w / 2, 0, z - d / 2),
        (x + w / 2, h, z + d / 2),
        color,
        texture,
        instance,
        signature,
        mark,
        appearance.protected_texture
        if signature == "protected_finish"
        else appearance.texture,
        appearance.mark_style,
        positive,
    )


def _relocate(block: Surface, x: float, z: float) -> Surface:
    lo, hi = block.low, block.high
    w, d = (hi[0] - lo[0]) / 2, (hi[2] - lo[2]) / 2
    return replace(block, low=(x - w, lo[1], z - d), high=(x + w, hi[1], z + d))


def _path(rng: Random) -> list[float]:
    length = rng.randint(5, 8)
    start, end = rng.uniform(0.83, 1), rng.uniform(0.82, 1)
    sign = rng.choice((-1.0, 1.0))
    values = [sign * (start - (start + end) * i / (length - 1)) for i in range(length)]
    # Optional reversal or dwell changes when each face becomes visible.
    if rng.random() < 0.35:
        values.extend(reversed(values[-3:-1]))
    return [value + rng.uniform(-0.05, 0.05) for value in values]


def make_episode(
    layout: str, geometry: Room, plan: Plan, appearance: Appearance
) -> Episode:
    rng = Random(plan.seed)
    episode_id = f"{layout}-{_id(rng)}"
    centre, back, _ = geometry.rack
    z = geometry.sites[0][2] - 0.15
    pair_size: Vec3 = (
        rng.uniform(0.66, 0.78),
        rng.uniform(0.58, 0.68),
        rng.uniform(0.60, 0.74),
    )
    aux_size: Vec3 = (
        rng.uniform(0.66, 0.76),
        rng.uniform(0.56, 0.67),
        rng.uniform(0.60, 0.70),
    )
    size = {
        "a": pair_size,
        "b": pair_size,
        "c": pair_size,
        "u": aux_size,
        "u2": aux_size,
    }
    pair_color = _color(rng, appearance, (133, 199), (138, 210))
    aux_color = _color(rng, appearance, (110, 168), (35, 76))
    marks = (
        _color(rng, appearance, (210, 245), (40, 78)),
        _color(rng, appearance, (39, 78), (203, 239)),
        _color(rng, appearance, (200, 230), (202, 244)),
    )
    face = bool(rng.getrandbits(1))
    phase = rng.getrandbits(24)
    left, right = centre - rng.uniform(0.78, 0.90), centre + rng.uniform(0.78, 0.90)
    a = _cuboid(
        left, z, pair_size, pair_color, phase, "a", "pair", appearance, marks[0], face
    )
    b = _cuboid(
        right,
        z + 0.08,
        pair_size,
        pair_color,
        phase,
        "b",
        "pair",
        appearance,
        marks[1],
        face,
    )
    u = _cuboid(
        centre + rng.choice((-1, 1)) * 1.88,
        z + 0.38,
        aux_size,
        aux_color,
        phase + 81,
        "u",
        "protected_finish" if plan.protected else "open_finish",
        appearance,
    )
    before = (a, b, u)
    after: tuple[Surface, ...] = before
    changed = rng.choice(("a", "b"))
    if plan.event == "swap":
        after = (_relocate(a, right, z + 0.08), _relocate(b, left, z), u)
    elif plan.event == "move":
        after = tuple(
            _relocate(obj, left if changed == "a" else right, z - 0.78)
            if obj.instance == changed
            else obj
            for obj in before
        )
    elif plan.event == "add":
        after += (
            _cuboid(
                centre + 0.10,
                z - 0.85,
                pair_size,
                pair_color,
                phase,
                "c",
                "pair",
                appearance,
                marks[2],
                face,
            ),
        )
    elif plan.event == "remove":
        after = tuple(obj for obj in before if obj.instance != changed)
    elif plan.event == "replace":
        after = (a, b, replace(u, instance="u2"))

    span = rng.uniform(2.15, 2.45)
    height = rng.uniform(1.58, 1.79)
    k = Intrinsics(fx=78, fy=78, cx=(WIDTH - 1) / 2, cy=(HEIGHT - 1) / 2)
    frames: list[Shot] = []
    now = rng.randint(0, 5000)
    arrival = 0
    for visit, objects in enumerate((before, after)):
        path = _path(rng)
        if visit:
            arrival = len(frames)
            now += plan.gap_ms
        visit_id = _id(rng)
        feature = rng.randrange(len(path))
        for index, side in enumerate(path):
            if index:
                now += rng.randint(74, 130)
            eye: Vec3 = (
                centre + span * side,
                height + rng.uniform(-0.06, 0.06),
                rng.uniform(0.62, 0.91),
            )
            pose = look_at(
                eye, (centre + rng.uniform(-0.16, 0.16), 0.72, (z + back) / 2 - 0.32)
            )
            fixtures = geometry.fixtures
            if visit and plan.event == "occlude" and index == feature:
                # Panel close to the auxiliary bin, on the camera-facing side.
                fraction = (u.low[2] - 0.23 - eye[2]) / (
                    (u.low[2] + u.high[2]) / 2 - eye[2]
                )
                x = eye[0] + fraction * ((u.low[0] + u.high[0]) / 2 - eye[0])
                pz = u.low[2] - 0.23
                fixtures += (
                    Surface(
                        (x - 0.56, 0, pz),
                        (x + 0.56, 1.12, pz + 0.07),
                        (115, 109, 113),
                        phase,
                    ),
                )
            image = render(fixtures + objects, pose, k, WIDTH, HEIGHT)
            regions = [
                r
                for r in image.regions
                if r.pixels >= 12
                and not (
                    visit
                    and plan.event == "miss"
                    and index == feature
                    and r.instance == "u"
                )
            ]
            rng.shuffle(regions)
            detections = {}
            boxes = []
            for region in regions:
                key = _id(rng)
                x0, y0, x1, y1 = (edge + rng.randint(-2, 2) for edge in region.box)
                x0, y0 = min(WIDTH - 1, max(0, x0)), min(HEIGHT - 1, max(0, y0))
                box = (
                    x0,
                    y0,
                    min(WIDTH, max(x0 + 1, x1)),
                    min(HEIGHT, max(y0 + 1, y1)),
                )
                detections[region.instance] = key
                boxes.append(Detection(det_id=key, xyxy=box))
            positions: dict[str, Vec3] = {}
            for obj in objects:
                if obj.instance is not None:
                    lo, hi = obj.low, obj.high
                    positions[obj.instance] = (
                        (lo[0] + hi[0]) / 2,
                        (lo[1] + hi[1]) / 2,
                        (lo[2] + hi[2]) / 2,
                    )
            info = FrameInfo(
                frame_id=f"{episode_id}-{_id(rng)}",
                visit_id=visit_id,
                timestamp=now,
                intrinsics=k,
                camera_to_world=pose,
                boxes=tuple(boxes),
            )
            frames.append(Shot(info, image, positions, detections))
    return Episode(episode_id, plan, tuple(frames), arrival, size)


def layout(seed: int) -> Room:
    return room(seed)
