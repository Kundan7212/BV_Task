"""Projected annotation boxes and shared depth-only 3RScan crops."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from spatialmem.memory.appearance import Appearance

Float = NDArray[np.float64]
PIXELS = 64


@dataclass(frozen=True)
class Box:
    category: str
    center: Float
    corners: Float
    axes: Float
    half_lengths: Float


@dataclass(frozen=True)
class Crop:
    rgb: NDArray[np.uint8]
    mask: NDArray[np.bool_]
    points: Float
    eye: Float
    native_pixels: int
    frame: str


def transform(points: Float, matrix: Float) -> Float:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def boxes(scan: Path) -> dict[int, Box]:
    data = json.loads((scan / "semseg.v2.json").read_bytes())
    signs = np.array(tuple(product((-0.5, 0.5), repeat=3)))
    out = {}
    for group in data["segGroups"]:
        obb = group.get("obb")
        if not obb:
            continue
        center = np.asarray(obb["centroid"], dtype=np.float64)
        lengths = np.asarray(obb["axesLengths"], dtype=np.float64)
        axes = np.asarray(obb["normalizedAxes"], dtype=np.float64).reshape(3, 3)
        if (
            np.all(np.isfinite(center))
            and np.all(np.isfinite(lengths))
            and np.all(lengths > 0)
        ):
            out[int(group["objectId"])] = Box(
                group["label"].strip().casefold(),
                center,
                center + (signs * lengths) @ axes,
                axes,
                lengths / 2,
            )
    return out


def rectangle(
    corners: Float, inverse_pose: Float, intrinsics: Float, shape: tuple[int, ...]
) -> tuple[int, int, int, int] | None:
    p = transform(corners, inverse_pose)
    if np.any(p[:, 2] <= 0):
        return None
    hom = p @ intrinsics.T
    uv = hom[:, :2] / hom[:, 2:]
    x0, y0 = np.floor(uv.min(axis=0)).astype(int)
    x1, y1 = np.ceil(uv.max(axis=0)).astype(int) + 1
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(shape[1], x1), min(shape[0], y1)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    return x0, y0, x1, y1


def depth_mask(depth: Float) -> NDArray[np.bool_]:
    h, w = depth.shape
    middle = depth[h // 4 : h - h // 4, w // 4 : w - w // 4]
    valid = middle[np.isfinite(middle) & (middle > 0)]
    if not valid.size:
        return np.zeros(depth.shape, dtype=bool)
    median = np.median(valid)
    return (
        np.isfinite(depth)
        & (depth > 0)
        & (np.abs(depth - median) <= max(0.06, 0.10 * median))
    )


def enough_points_inside(points: Float, box: Box) -> bool:
    """Check support in native scan coordinates without altering the mask."""
    if not len(points):
        return False
    local = np.linalg.solve(box.axes.T, (points - box.center).T).T
    inside = np.all(np.abs(local) <= box.half_lengths, axis=1)
    return bool(2 * np.count_nonzero(inside) >= len(points))


def masked_crop(
    rgb: NDArray[np.uint8],
    depth: Float,
    coords: tuple[int, int, int, int],
    pose: Float,
    k: Float,
    align: Float,
    frame: str,
    box: Box,
    support: Counter[str] | None,
) -> Crop | None:
    x0, y0, x1, y1 = coords
    patch = depth[y0:y1, x0:x1]
    mask = depth_mask(patch)
    native_pixels = int(mask.sum())
    if native_pixels < PIXELS:
        return None
    if support is not None:
        support["depth_eligible"] += 1
        rows, cols = np.nonzero(mask)
        z = patch[rows, cols]
        camera = np.column_stack(
            (
                (cols + x0 - k[0, 2]) * z / k[0, 0],
                (rows + y0 - k[1, 2]) * z / k[1, 1],
                z,
            )
        )
        if not enough_points_inside(transform(camera, pose), box):
            support["rejected_3d_support"] += 1
            return None
        support["accepted_3d_support"] += 1
    w, h = x1 - x0, y1 - y0
    scale = 160 / max(w, h)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(
        np.where(mask[..., None], rgb[y0:y1, x0:x1], 0),
        size,
        interpolation=cv2.INTER_LINEAR,
    )
    rmask = cv2.resize(
        mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    resized[~rmask] = 0
    z = cv2.resize(patch, size, interpolation=cv2.INTER_NEAREST)[rmask]
    v, u = np.nonzero(rmask)
    native_u = x0 + np.floor(u * w / size[0])
    native_v = y0 + np.floor(v * h / size[1])
    points = np.column_stack(
        ((native_u - k[0, 2]) * z / k[0, 0], (native_v - k[1, 2]) * z / k[1, 1], z)
    )
    return Crop(
        resized,
        rmask,
        transform(points, align @ pose),
        (align @ pose)[:3, 3],
        native_pixels,
        frame,
    )


def colour(crop: Crop) -> Appearance:
    from spatialmem.memory.appearance import Appearance

    rgb = crop.rgb[crop.mask].astype(np.float64)
    chroma = rgb / np.maximum(1, rgb.sum(axis=1, keepdims=True))
    center = np.median(crop.points, axis=0)
    ends = np.quantile(crop.points, (0.05, 0.95), axis=0)
    local = (crop.points - center) / np.maximum(ends[1] - ends[0], 1e-6)
    signs = np.where(crop.eye > center, 1, -1)
    axes = np.argmin(np.abs(local - signs * 0.5), axis=1)
    cells = np.zeros((6, 9, 3))
    counts = np.zeros((6, 9))
    for axis in range(3):
        on_face = axes == axis
        plane = [j for j in range(3) if j != axis]
        uv = np.clip(((local[on_face][:, plane] + 0.5) * 3).astype(int), 0, 2)
        indices = uv[:, 0] * 3 + uv[:, 1]
        face = 2 * axis + int(signs[axis] > 0)
        np.add.at(cells[face], indices, chroma[on_face])
        np.add.at(counts[face], indices, 1)
    return Appearance(np.median(chroma, axis=0), cells, counts)


def native_frames(scan: Path):
    frames = scan / "sequence"
    config = dict(
        line.split(" = ", 1)
        for line in (frames / "_info.txt").read_text().splitlines()
        if " = " in line
    )
    k = np.fromstring(config["m_calibrationColorIntrinsic"], sep=" ").reshape(4, 4)[
        :3, :3
    ]
    for pose_file in sorted(frames.glob("*.pose.txt")):
        frame = pose_file.name.removesuffix(".pose.txt")
        pose = np.loadtxt(pose_file)
        if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
            continue
        image = cv2.imread(str(frames / f"{frame}.color.jpg"))
        raw_depth = cv2.imread(str(frames / f"{frame}.depth.pgm"), cv2.IMREAD_UNCHANGED)
        if image is None or raw_depth is None or raw_depth.dtype != np.uint16:
            raise ValueError(f"missing calibrated RGB-D image: {pose_file}")
        depth = (
            cv2.resize(
                raw_depth, image.shape[:2][::-1], interpolation=cv2.INTER_NEAREST
            ).astype(np.float64)
            * 0.001
        )
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        yield frame, pose, k, rgb, depth, image


def observations(
    scan: Path,
    align: Float,
    overlays: Path | None = None,
    *,
    support: Counter[str] | None = None,
) -> dict[int, list[Crop]]:
    annotations = boxes(scan)
    sightings: dict[int, list[Crop]] = {}
    wrote_overlay = False
    for frame, pose, k, rgb, depth, image in native_frames(scan):
        inverse_pose = np.linalg.inv(pose)
        drawn = []
        for index, box in sorted(annotations.items()):
            coords = rectangle(box.corners, inverse_pose, k, image.shape)
            if coords is None:
                continue
            crop = masked_crop(rgb, depth, coords, pose, k, align, frame, box, support)
            if crop is None:
                continue
            sightings.setdefault(index, []).append(crop)
            drawn.append((index, coords))
        if overlays is not None and drawn and not wrote_overlay:
            for index, (x0, y0, x1, y1) in drawn:
                cv2.rectangle(image, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 197), 1)
                cv2.putText(
                    image,
                    f"{index} {annotations[index].category}",
                    (x0, max(y0 + 12, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.36,
                    (0, 255, 197),
                    1,
                )
            overlays.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(overlays / f"{scan.name}-{frame}.png"), image):
                raise OSError("failed to save a local projection overlay")
            wrote_overlay = True
    if not sightings and support is None:
        raise ValueError(f"no eligible projected observations for {scan.name}")
    for crops in sightings.values():
        crops.sort(key=lambda crop: (-crop.native_pixels, crop.frame))
    return sightings
