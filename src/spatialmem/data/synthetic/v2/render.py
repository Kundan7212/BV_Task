"""Vectorized pinhole rays and deterministic materials for opaque boxes."""

from dataclasses import dataclass

import numpy as np

from spatialmem.data.arrays import RGB, Depth
from spatialmem.data.frames import Intrinsics, Pose, RGBPixel
from spatialmem.data.synthetic.geometry import PixelBox, Vec3


@dataclass(frozen=True)
class Surface:
    low: Vec3
    high: Vec3
    color: RGBPixel
    texture: int
    instance: str | None = None
    signature: str = ""
    mark: RGBPixel | None = None
    texture_style: str = "legacy"
    mark_style: str = "legacy"
    mark_on_positive_x: bool = True


@dataclass(frozen=True)
class Region:
    instance: str
    signature: str
    box: PixelBox
    pixels: int
    position: Vec3
    x_extent: tuple[float, float]
    mark_color: RGBPixel | None
    mark_pixels: int


@dataclass(frozen=True)
class Image:
    rgb: RGB
    depth: Depth
    regions: tuple[Region, ...]


def render(
    scene: tuple[Surface, ...], pose: Pose, k: Intrinsics, width: int, height: int
) -> Image:
    v, u = np.indices((height, width), dtype=np.float64)
    v, u = v.ravel(), u.ravel()
    transform = np.asarray(pose)
    eye = transform[:3, 3]
    local = np.stack(((u - k.cx) / k.fx, (v - k.cy) / k.fy, np.ones_like(u)), axis=1)
    rays = local @ transform[:3, :3].T
    parallel = np.abs(rays) < 1e-12
    inverse = np.divide(1, rays, out=np.zeros_like(rays), where=~parallel)
    nearest = np.full(u.size, np.inf)
    owner = np.full(u.size, -1)
    face = np.zeros(u.size, dtype=np.int8)
    positive = np.zeros(u.size, dtype=np.bool_)
    for index, block in enumerate(scene):
        low, high = np.asarray(block.low), np.asarray(block.high)
        a, b = (low - eye) * inverse, (high - eye) * inverse
        entries = np.where(parallel, -np.inf, np.minimum(a, b))
        exits = np.where(parallel, np.inf, np.maximum(a, b))
        entry, leave = entries.max(axis=1), exits.min(axis=1)
        outside = entry > 0
        depth = np.where(outside, entry, leave)
        hit = (
            (entry <= leave)
            & (depth > 0)
            & (depth < nearest)
            & ~np.any(parallel & ((eye < low) | (eye > high)), axis=1)
        )
        axis = np.where(outside, entries.argmax(axis=1), exits.argmin(axis=1))
        nearest[hit], owner[hit], face[hit] = depth[hit], index, axis[hit]
        positive[hit] = (rays[hit, axis[hit]] < 0) == outside[hit]

    rgb = np.zeros((u.size, 3), dtype=np.uint8)
    regions = []
    for index, block in enumerate(scene):
        visible = owner == index
        if not np.any(visible):
            continue
        xyz = eye + rays[visible] * nearest[visible, None]
        point = (xyz - block.low) / (np.asarray(block.high) - block.low)
        axes = face[visible]
        phase = (block.texture % 1009) / 1009
        pattern = (
            11 * np.sin(12 * point[:, 0] + 17 * point[:, 2] + 6 * phase)
            + 6 * np.cos(21 * point[:, 1] - 5 * point[:, 0] + 9 * phase)
            + 5 * ((np.floor(9 * point[:, 0] + 7 * point[:, 2] + phase) % 2) * 2 - 1)
        )
        if block.texture_style in ("weave", "woven_serial"):
            pattern = 10 * np.sin(19 * point[:, 1] + 9 * point[:, 2] + 6 * phase)
            pattern += 6 * np.cos(25 * point[:, 0] - 11 * point[:, 1])
            if block.texture_style == "woven_serial":
                pattern += 5 * np.sin(36 * point[:, 1])
        elif block.texture_style in ("stipple", "stipple_serial"):
            cells = np.floor(point * 16)
            pattern = (
                19 * ((cells @ np.array([17, 29, 47]) + block.texture) % 13 < 4) - 6
            ).astype(np.float64)
            if block.texture_style == "stipple_serial":
                pattern += 4 * np.cos(26 * point[:, 1])
        shade = np.choose(axes, (0.78, 1.0, 0.90))
        if block.instance is not None:
            shade *= np.where(
                (axes != 1) & ((point[:, 1] < 0.12) | (point[:, 1] > 0.86)), 0.76, 1
            )
        colors = (np.asarray(block.color) + pattern[:, None]) * shade[:, None]
        tag = (
            (axes == 0)
            & (positive[visible] == block.mark_on_positive_x)
            & (point[:, 2] >= 0.18)
            & (point[:, 2] <= 0.78)
            & (point[:, 1] >= 0.28)
            & (point[:, 1] <= 0.76)
        )
        if block.mark_style == "split_stripe":
            tag &= (point[:, 2] < 0.40) | (point[:, 2] > 0.48)
        elif block.mark_style == "diamond":
            tag &= np.abs(point[:, 2] - 0.48) + np.abs(point[:, 1] - 0.50) <= 0.28
        if block.mark is not None:
            colors[tag] = block.mark
        rgb[visible] = np.clip(np.rint(colors), 0, 255).astype(np.uint8)
        if block.instance is not None:
            x, y = u[visible], v[visible]
            middle = np.median(xyz, axis=0)
            regions.append(
                Region(
                    block.instance,
                    block.signature,
                    (int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1),
                    int(x.size),
                    (float(middle[0]), float(middle[1]), float(middle[2])),
                    (float(xyz[:, 0].min()), float(xyz[:, 0].max())),
                    block.mark,
                    int(tag.sum()) if block.mark is not None else 0,
                )
            )
    depth = np.where(owner >= 0, nearest, 0).astype(np.float32).reshape(height, width)
    return Image(rgb.reshape(height, width, 3), depth, tuple(regions))
