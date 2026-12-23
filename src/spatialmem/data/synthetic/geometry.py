"""Render opaque cuboids with a pinhole camera and a nearest-hit depth buffer."""

from dataclasses import dataclass
from math import hypot, inf

from spatialmem.data.frames import Intrinsics, Pose, RGBPixel

Vec3 = tuple[float, float, float]
PixelBox = tuple[int, int, int, int]


@dataclass(frozen=True)
class Block:
    low: Vec3
    high: Vec3
    color: RGBPixel
    instance: str | None = None
    tag: RGBPixel | None = None


@dataclass(frozen=True)
class Hit:
    depth: float
    axis: int
    positive: bool


@dataclass(frozen=True)
class Render:
    rgb: tuple[tuple[RGBPixel, ...], ...]
    depth: tuple[tuple[float, ...], ...]
    bounds: dict[str, PixelBox]
    tagged: frozenset[str]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _unit(vector: Vec3) -> Vec3:
    size = hypot(*vector)
    return vector[0] / size, vector[1] / size, vector[2] / size


def look_at(eye: Vec3, target: Vec3) -> Pose:
    forward = _unit((target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]))
    right = _unit(_cross(forward, (0, 1, 0)))
    down = _cross(forward, right)
    return (
        (right[0], down[0], forward[0], eye[0]),
        (right[1], down[1], forward[1], eye[1]),
        (right[2], down[2], forward[2], eye[2]),
        (0, 0, 0, 1),
    )


def _intersect(origin: Vec3, direction: Vec3, block: Block) -> Hit | None:
    entry = Hit(-inf, 0, False)
    exit = Hit(inf, 0, False)
    for axis, (o, d, low, high) in enumerate(
        zip(origin, direction, block.low, block.high, strict=True)
    ):
        if abs(d) < 1e-12:
            if not low <= o <= high:
                return None
            continue
        a, b = (low - o) / d, (high - o) / d
        if min(a, b) > entry.depth:
            entry = Hit(min(a, b), axis, d < 0)
        if max(a, b) < exit.depth:
            exit = Hit(max(a, b), axis, d > 0)
        if entry.depth > exit.depth:
            return None
    if exit.depth <= 0:
        return None
    return entry if entry.depth > 0 else exit


def _sample(block: Block, hit: Hit, origin: Vec3, ray: Vec3) -> tuple[RGBPixel, bool]:
    color = block.color
    y = origin[1] + hit.depth * ray[1]
    z = origin[2] + hit.depth * ray[2]
    is_tag = False
    if hit.axis == 0 and hit.positive and block.tag is not None:
        across = (z - block.low[2]) / (block.high[2] - block.low[2])
        up = (y - block.low[1]) / (block.high[1] - block.low[1])
        is_tag = 0.15 <= across <= 0.80 and 0.33 <= up <= 0.78
        if is_tag:
            color = block.tag
    shade = (0.76, 1.0 if hit.positive else 0.66, 0.88)[hit.axis]
    if block.instance and hit.axis != 1 and not is_tag:
        up = (y - block.low[1]) / (block.high[1] - block.low[1])
        if up < 0.10 or up > 0.86:
            shade *= 0.72
    return (
        round(color[0] * shade),
        round(color[1] * shade),
        round(color[2] * shade),
    ), is_tag


def render(
    blocks: tuple[Block, ...],
    pose: Pose,
    intrinsics: Intrinsics,
    width: int,
    height: int,
) -> Render:
    origin = pose[0][3], pose[1][3], pose[2][3]
    rgb: list[tuple[RGBPixel, ...]] = []
    depth: list[tuple[float, ...]] = []
    bounds: dict[str, PixelBox] = {}
    tagged: set[str] = set()
    for v in range(height):
        colors: list[RGBPixel] = []
        depths: list[float] = []
        y = (v - intrinsics.cy) / intrinsics.fy
        for u in range(width):
            x = (u - intrinsics.cx) / intrinsics.fx
            ray = (
                pose[0][0] * x + pose[0][1] * y + pose[0][2],
                pose[1][0] * x + pose[1][1] * y + pose[1][2],
                pose[2][0] * x + pose[2][1] * y + pose[2][2],
            )
            nearest = inf
            color: RGBPixel = (0, 0, 0)
            instance = None
            is_tag = False
            for block in blocks:
                hit = _intersect(origin, ray, block)
                if hit is not None and hit.depth < nearest:
                    nearest = hit.depth
                    color, is_tag = _sample(block, hit, origin, ray)
                    instance = block.instance
            if instance is not None:
                left, top, right, bottom = bounds.get(instance, (u, v, u + 1, v + 1))
                bounds[instance] = min(left, u), min(top, v), max(right, u + 1), v + 1
                if is_tag:
                    tagged.add(instance)
            colors.append(color)
            depths.append(0.0 if nearest == inf else nearest)
        rgb.append(tuple(colors))
        depth.append(tuple(depths))
    return Render(tuple(rgb), tuple(depth), bounds, frozenset(tagged))
