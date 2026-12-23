"""Configure room geometry, scripted visits, and noisy box observations."""

from dataclasses import dataclass
from pathlib import Path
from random import Random

from spatialmem.data.frames import Detection, Frame, Intrinsics, RGBPixel
from spatialmem.data.synthetic.geometry import Block, PixelBox, Vec3, look_at, render
from spatialmem.query.records import BoxRef
from spatialmem.schema import Record

FloorPoint = tuple[float, float]
WIDTH, HEIGHT = 144, 96
BOX_JITTER = 2
LOOKALIKES = frozenset({"a", "b"})


class RoomConfig(Record):
    room_id: str
    seed: int
    size: Vec3
    rack: tuple[float, float, float]  # centre x, back z, width
    left: FloorPoint
    right: FloorPoint
    removed: FloorPoint
    added: FloorPoint
    bin_size: Vec3
    wall: RGBPixel
    floor: RGBPixel
    rack_color: RGBPixel
    pair: RGBPixel
    tags: tuple[RGBPixel, RGBPixel]
    removed_color: RGBPixel
    added_color: RGBPixel


def read_config(path: Path) -> RoomConfig:
    return RoomConfig.model_validate_json(path.read_bytes())


@dataclass(frozen=True)
class Shot:
    visit: int
    time: int
    right_side: bool
    missed: str | None = None


SHOTS = (
    Shot(0, 0, True),
    Shot(0, 600, False),
    Shot(1, 2600, False, missed="removed"),
    Shot(1, 3200, True),
    Shot(2, 63_200, False),
    Shot(2, 63_800, True),
)


@dataclass(frozen=True)
class Observation:
    frame: Frame
    positions: dict[str, Vec3]
    bounds: dict[str, PixelBox]
    tagged: frozenset[str]
    detections: dict[str, str]

    def ref(self, instance: str) -> BoxRef:
        return BoxRef(frame_id=self.frame.frame_id, det_id=self.detections[instance])


def fixtures(config: RoomConfig) -> tuple[Block, ...]:
    width, height, length = config.size
    thickness = 0.08
    blocks = [
        Block((0, -thickness, 0), (width, 0, length), config.floor),
        Block((-thickness, 0, 0), (0, height, length), config.wall),
        Block((width, 0, 0), (width + thickness, height, length), config.wall),
        Block((0, 0, length), (width, height, length + thickness), config.wall),
        Block((0, 0, -thickness), (width, height, 0), config.wall),
        Block((0, height, 0), (width, height + thickness, length), config.wall),
    ]
    centre, back, rack_width = config.rack
    left, right = centre - rack_width / 2, centre + rack_width / 2
    front = back - 0.46
    for x in (left, centre, right):
        for z in (front, back):
            blocks.append(
                Block(
                    (x - 0.04, 0, z - 0.04),
                    (x + 0.04, 2.15, z + 0.04),
                    config.rack_color,
                )
            )
    for y in (0.88, 1.46, 2.04):
        blocks.append(
            Block((left, y, front), (right, y + 0.09, back), config.rack_color)
        )
    return tuple(blocks)


def _bin(
    instance: str,
    point: FloorPoint,
    size: Vec3,
    color: RGBPixel,
    tag: RGBPixel | None = None,
) -> Block:
    x, z = point
    w, h, d = size
    return Block(
        (x - w / 2, 0, z - d / 2), (x + w / 2, h, z + d / 2), color, instance, tag
    )


def bins(config: RoomConfig, visit: int) -> tuple[Block, ...]:
    swapped = visit == 2
    a, b = (config.right, config.left) if swapped else (config.left, config.right)
    return (
        _bin("a", a, config.bin_size, config.pair, config.tags[0]),
        _bin("b", b, config.bin_size, config.pair, config.tags[1]),
        _bin("added", config.added, config.bin_size, config.added_color)
        if swapped
        else _bin("removed", config.removed, config.bin_size, config.removed_color),
    )


def _jitter(box: PixelBox, rng: Random) -> PixelBox:
    x0, y0, x1, y1 = (edge + rng.randint(-BOX_JITTER, BOX_JITTER) for edge in box)
    x0, y0 = min(WIDTH - 1, max(0, x0)), min(HEIGHT - 1, max(0, y0))
    return x0, y0, min(WIDTH, max(x0 + 1, x1)), min(HEIGHT, max(y0 + 1, y1))


def make_observations(config: RoomConfig) -> tuple[Observation, ...]:
    rng = Random(config.seed)
    intrinsics = Intrinsics(fx=111, fy=111, cx=(WIDTH - 1) / 2, cy=(HEIGHT - 1) / 2)
    width, _, length = config.size
    room = fixtures(config)
    observations = []
    for index, shot in enumerate(SHOTS):
        eye: Vec3 = (
            width - 0.67 if shot.right_side else 0.67,
            1.55 + 0.11 * shot.visit,
            0.10 * length + (0.25 if shot.right_side else 0.0),
        )
        pose = look_at(eye, (config.rack[0], 0.88, config.rack[1] - 0.42))
        objects = bins(config, shot.visit)
        image = render(room + objects, pose, intrinsics, WIDTH, HEIGHT)
        detectable = sorted(
            instance for instance in image.bounds if instance != shot.missed
        )
        rng.shuffle(detectable)
        detections = {
            instance: f"d{number:02d}" for number, instance in enumerate(detectable)
        }
        boxes = tuple(
            Detection(det_id=det_id, xyxy=_jitter(image.bounds[instance], rng))
            for instance, det_id in detections.items()
        )
        frame = Frame(
            frame_id=f"{config.room_id}-f{index:03d}",
            visit_id=f"{config.room_id}-v{shot.visit:02d}",
            timestamp=shot.time,
            rgb=image.rgb,
            depth=image.depth,
            intrinsics=intrinsics,
            camera_to_world=pose,
            boxes=boxes,
        )
        positions: dict[str, Vec3] = {
            block.instance: (
                (block.low[0] + block.high[0]) / 2,
                (block.low[1] + block.high[1]) / 2,
                (block.low[2] + block.high[2]) / 2,
            )
            for block in objects
            if block.instance is not None
        }
        observations.append(
            Observation(frame, positions, image.bounds, image.tagged, detections)
        )
    return tuple(observations)
