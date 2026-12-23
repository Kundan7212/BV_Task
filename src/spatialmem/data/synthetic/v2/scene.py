"""Seeded room layouts, balanced gap trials, and observed camera paths."""

from dataclasses import dataclass
from random import Random
from typing import Literal

from spatialmem.data.frames import Detection, FrameInfo, Intrinsics, RGBPixel
from spatialmem.data.synthetic.geometry import Vec3, look_at
from spatialmem.data.synthetic.v2.render import Image, Surface, render
from spatialmem.query.records import BoxRef

Event = Literal[
    "no_change", "move", "swap", "add", "remove", "occlude", "missed_detection"
]
Gap = Literal["short", "long"]
WIDTH, HEIGHT = 112, 80
STEP_MS = 120
GAPS = {"short": (1000, 3000), "long": (30_000, 90_000)}


@dataclass(frozen=True)
class Trial:
    index: int
    pair: int
    gap: Gap
    gap_ms: int
    swapped: bool
    event: Event
    seed: int


@dataclass(frozen=True)
class Shot:
    frame: FrameInfo
    image: Image
    positions: dict[str, Vec3]
    detections: dict[str, str]

    def ref(self, instance: str) -> BoxRef:
        return BoxRef(frame_id=self.frame.frame_id, det_id=self.detections[instance])


def trials(seed: int) -> tuple[Trial, ...]:
    rng = Random(seed)
    swapped = set(rng.sample(range(4), 2))
    gaps: tuple[Gap, ...] = ("short", "long")
    pairs = [(pair, gap) for pair in range(4) for gap in gaps]
    rng.shuffle(pairs)
    events: list[Event] = [
        "move",
        "add",
        "remove",
        "occlude",
        "missed_detection",
        "no_change",
        "no_change",
        "no_change",
    ]
    rng.shuffle(events)
    return tuple(
        Trial(
            index,
            pair,
            gap,
            rng.randint(*GAPS[gap]),
            pair in swapped,
            event,
            rng.getrandbits(32),
        )
        for index, ((pair, gap), event) in enumerate(zip(pairs, events, strict=True))
    )


@dataclass(frozen=True)
class Room:
    size: Vec3
    rack: tuple[float, float, float]
    sites: tuple[Vec3, Vec3, Vec3]
    fixtures: tuple[Surface, ...]


def room(seed: int) -> Room:
    rng = Random(seed)
    w, h, length = rng.uniform(6.5, 8.3), rng.uniform(2.7, 3.6), rng.uniform(5.5, 7.0)
    centre = w / 2 + rng.uniform(-0.22, 0.22)
    z = rng.uniform(3.25, 3.65)
    back = z + rng.uniform(0.9, 1.4)
    span = rng.uniform(3.2, 4.4)
    floor: RGBPixel = (
        rng.randrange(122, 168),
        rng.randrange(109, 161),
        rng.randrange(92, 145),
    )
    wall: RGBPixel = (
        rng.randrange(195, 232),
        rng.randrange(195, 232),
        rng.randrange(195, 232),
    )
    metal: RGBPixel = (
        rng.randrange(60, 145),
        rng.randrange(60, 145),
        rng.randrange(60, 145),
    )
    shell = (
        ((0, -0.08, 0), (w, 0, length), floor),
        ((0, h, 0), (w, h + 0.08, length), wall),
        ((-0.08, 0, 0), (0, h, length), wall),
        ((w, 0, 0), (w + 0.08, h, length), wall),
        ((0, 0, length), (w, h, length + 0.08), wall),
        ((0, 0, -0.08), (w, h, 0), wall),
    )
    blocks = [Surface(lo, hi, color, rng.getrandbits(32)) for lo, hi, color in shell]
    x0, x1 = centre - span / 2, centre + span / 2
    front = back - rng.uniform(0.38, 0.55)
    for x in (x0, centre, x1):
        for zz in (front, back):
            blocks.append(
                Surface(
                    (x - 0.035, 0, zz - 0.035), (x + 0.035, 2.12, zz + 0.035), metal, 50
                )
            )
    for y in (0.89, 1.45, 2.01):
        blocks.append(Surface((x0, y, front), (x1, y + 0.075, back), metal, 73))
    sites = (
        (centre - rng.uniform(0.70, 0.88), 0, z),
        (centre + rng.uniform(0.70, 0.88), 0, z + rng.uniform(-0.09, 0.09)),
        (centre + rng.choice((-1, 1)) * rng.uniform(1.85, 2.04), 0, z + 0.63),
    )
    return Room((w, h, length), (centre, back, span), sites, tuple(blocks))


def _box(
    point: Vec3,
    size: Vec3,
    color: RGBPixel,
    texture: int,
    key: str,
    signature: str,
    mark: RGBPixel | None = None,
) -> Surface:
    x, _, z = point
    w, h, d = size
    return Surface(
        (x - w / 2, 0, z - d / 2),
        (x + w / 2, h, z + d / 2),
        color,
        texture,
        key,
        signature,
        mark,
    )


def _occluder(target: Surface, eye: Vec3, texture: int) -> Surface:
    z = target.low[2] - 0.21
    # Cover the projected cuboid silhouette at the panel's front plane.
    projected = [
        (eye[0] + (x - eye[0]) * factor, eye[1] + (y - eye[1]) * factor)
        for far in (target.low[2], target.high[2])
        for factor in ((z - eye[2]) / (far - eye[2]),)
        for x in (target.low[0], target.high[0])
        for y in (target.low[1], target.high[1])
    ]
    x, y = zip(*projected, strict=True)
    return Surface(
        (min(x) - 0.038, 0, z),
        (max(x) + 0.038, max(y) + 0.038, z + 0.06),
        (120, 103, 104),
        texture + 61,
    )


def episode(room_id: str, layout: Room, trial: Trial, begin: int) -> tuple[Shot, ...]:
    rng = Random(trial.seed)
    left, right, aux = layout.sites
    centre, back, _ = layout.rack
    z = left[2]
    surface: RGBPixel = (
        rng.randrange(40, 201),
        rng.randrange(63, 179),
        rng.randrange(80, 221),
    )
    aux_color: RGBPixel = (
        rng.randrange(160, 226),
        rng.randrange(112, 175),
        rng.randrange(29, 89),
    )
    mark_a: RGBPixel = (
        rng.randrange(225, 252),
        rng.randrange(180, 224),
        rng.randrange(32, 79),
    )
    mark_b: RGBPixel = (
        rng.randrange(182, 213),
        rng.randrange(47, 90),
        rng.randrange(135, 195),
    )
    size: Vec3 = (
        rng.uniform(0.66, 0.77),
        rng.uniform(0.57, 0.69),
        rng.uniform(0.58, 0.72),
    )
    texture = rng.getrandbits(32)
    prefix = f"{room_id}-e{trial.index:02d}"
    eye_y = rng.uniform(1.47, 1.69)
    eye_z = rng.uniform(0.61, 0.80)
    reach = rng.uniform(2.19, 2.43)
    path = (1.0, 0.25, -0.83, -1.0, -0.76, 0.28, 1.0)
    k = Intrinsics(fx=85, fy=85, cx=(WIDTH - 1) / 2, cy=(HEIGHT - 1) / 2)
    returning = begin + 2 * STEP_MS + trial.gap_ms
    output = []
    for index, side in enumerate(path):
        after = index >= 3
        now = returning + (index - 3) * STEP_MS if after else begin + index * STEP_MS
        a, b = (right, left) if after and trial.swapped else (left, right)
        objects = [
            _box(a, size, surface, texture, "a", "pair", mark_a),
            _box(b, size, surface, texture, "b", "pair", mark_b),
        ]
        if (trial.event != "add" or after) and (trial.event != "remove" or not after):
            point = (
                (aux[0], 0, aux[2] - 0.72) if after and trial.event == "move" else aux
            )
            objects.append(
                _box(point, (0.58, 0.53, 0.60), aux_color, texture + 13, "aux", "aux")
            )
        eye: Vec3 = (centre + side * reach, eye_y + 0.018 * index, eye_z)
        scene = layout.fixtures + tuple(objects)
        if trial.event == "occlude" and after:
            arrival_eye = (centre - reach, eye_y + 0.018 * 3, eye_z)
            scene += (_occluder(objects[-1], arrival_eye, texture),)
        pose = look_at(eye, (centre, 0.80, (z + back) / 2 - 0.21))
        image = render(scene, pose, k, WIDTH, HEIGHT)
        skipped = "aux" if trial.event == "missed_detection" and index == 3 else None
        visible = [r for r in image.regions if r.instance != skipped]
        rng.shuffle(visible)
        detections, boxes = {}, []
        for number, region in enumerate(visible):
            det_id = f"d{number:02d}"
            x0, y0, x1, y1 = (edge + rng.randint(-1, 1) for edge in region.box)
            x0, y0 = max(0, min(x0, WIDTH - 1)), max(0, min(y0, HEIGHT - 1))
            xyxy = (x0, y0, min(WIDTH, max(x0 + 1, x1)), min(HEIGHT, max(y0 + 1, y1)))
            boxes.append(Detection(det_id=det_id, xyxy=xyxy))
            detections[region.instance] = det_id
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
            frame_id=f"{prefix}-f{index}",
            visit_id=f"{prefix}-v{int(after)}",
            timestamp=now,
            intrinsics=k,
            camera_to_world=pose,
            boxes=tuple(boxes),
        )
        output.append(Shot(info, image, positions, detections))
    return tuple(output)
