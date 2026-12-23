"""Small CPU measurements from approximate RGB-D detections."""

from dataclasses import dataclass
from math import ceil, floor
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, FiniteFloat

from spatialmem.data.arrays import ArrayFrame
from spatialmem.query.records import BoxRef, LastSeen
from spatialmem.schema import Record

Point = tuple[float, float, float]


class SizePrior(Record):
    width_m: Annotated[FiniteFloat, Field(gt=0)]
    height_m: Annotated[FiniteFloat, Field(gt=0)]
    depth_m: Annotated[FiniteFloat, Field(gt=0)]


@dataclass(frozen=True)
class Sighting:
    ref: BoxRef
    location: LastSeen
    chroma: Point
    quality: float


def _axis_centre(values: NDArray[np.float64], eye: float, size: float) -> float:
    low, high = np.quantile(values, [0.04, 0.96])
    side = 1.0 if eye > (low + high) / 2 else -1.0
    edge = high if side > 0 else low
    face = values[np.abs(values - edge) <= 0.023]
    if face.size >= max(6, 0.23 * values.size):
        return float(np.median(face) - side * size / 2)
    return float((low + high) / 2)


def _centre(
    frame: ArrayFrame,
    bounds: tuple[int, int, int, int],
    near: float,
    color: NDArray[np.float64],
    transform: NDArray[np.float64],
    prior: SizePrior,
) -> Point | None:
    left, top, right, bottom = bounds
    patch = frame.depth[top:bottom, left:right]
    rgb = frame.rgb[top:bottom, left:right].astype(np.float64)
    chroma = rgb / np.maximum(1, rgb.sum(axis=2, keepdims=True))
    target = color / max(1.0, float(color.sum()))
    foreground = (
        np.isfinite(patch)
        & (patch > 0)
        & (patch >= near - 0.24)
        & (patch <= near + 0.78)
        & (np.linalg.norm(chroma - target, axis=2) < 0.085)
    )
    rows, columns = np.nonzero(foreground)
    if rows.size < 10:
        return None
    k = frame.intrinsics
    z = patch[rows, columns]
    camera = np.column_stack(
        ((columns + left - k.cx) * z / k.fx, (rows + top - k.cy) * z / k.fy, z)
    )
    world = camera @ transform[:3, :3].T + transform[:3, 3]
    # The v3 objects sit on the room floor. Exclude the floor and shelves.
    supported = world[(world[:, 1] > 0.035) & (world[:, 1] < prior.height_m + 0.15)]
    if len(supported) < 10:
        return None
    return (
        _axis_centre(supported[:, 0], float(transform[0, 3]), prior.width_m),
        prior.height_m / 2,
        _axis_centre(supported[:, 2], float(transform[2, 3]), prior.depth_m),
    )


def measure(frame: ArrayFrame, prior: SizePrior | None = None) -> dict[str, Sighting]:
    height, width = frame.depth.shape
    sightings = {}
    k = frame.intrinsics
    transform = np.asarray(frame.camera_to_world)
    for box in frame.boxes:
        x0, y0, x1, y1 = box.xyxy
        xpad, ypad = (x1 - x0) * 0.15, (y1 - y0) * 0.15
        left, right = max(0, floor(x0 + xpad)), min(width, ceil(x1 - xpad))
        top, bottom = max(0, floor(y0 + ypad)), min(height, ceil(y1 - ypad))
        if left >= right or top >= bottom:
            continue
        patch = frame.depth[top:bottom, left:right]
        valid = np.isfinite(patch) & (patch > 0)
        if valid.sum() < 6:
            continue
        near = np.quantile(patch[valid], 0.30)
        foreground = valid & (np.abs(patch - near) <= 0.24)
        rows, columns = np.nonzero(foreground)
        if rows.size < 6:
            continue
        z = patch[rows, columns]
        camera = np.column_stack(
            ((columns + left - k.cx) * z / k.fx, (rows + top - k.cy) * z / k.fy, z)
        )
        xyz = np.median(camera @ transform[:3, :3].T + transform[:3, 3], axis=0)
        color = np.median(frame.rgb[rows + top, columns + left], axis=0)
        chroma = color / max(1.0, color.sum())
        position = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
        if prior is not None:
            bounds = (
                max(0, floor(x0)),
                max(0, floor(y0)),
                min(width, ceil(x1)),
                min(height, ceil(y1)),
            )
            centre = _centre(frame, bounds, float(near), color, transform, prior)
            if centre is None:
                continue
            position = centre
        sightings[box.det_id] = Sighting(
            BoxRef(frame_id=frame.frame_id, det_id=box.det_id),
            LastSeen(
                position=position,
                timestamp=frame.timestamp,
            ),
            (float(chroma[0]), float(chroma[1]), float(chroma[2])),
            min(1.0, rows.size / 24) * (0.5 + 0.5 * rows.size / patch.size),
        )
    return sightings
