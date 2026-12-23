"""Small CPU measurements from approximate RGB-D detections."""

from dataclasses import dataclass
from math import ceil, floor

import numpy as np

from spatialmem.data.arrays import ArrayFrame
from spatialmem.query.records import BoxRef, LastSeen

Point = tuple[float, float, float]


@dataclass(frozen=True)
class Sighting:
    ref: BoxRef
    location: LastSeen
    chroma: Point
    quality: float


def measure(frame: ArrayFrame) -> dict[str, Sighting]:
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
        sightings[box.det_id] = Sighting(
            BoxRef(frame_id=frame.frame_id, det_id=box.det_id),
            LastSeen(
                position=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
                timestamp=frame.timestamp,
            ),
            (float(chroma[0]), float(chroma[1]), float(chroma[2])),
            min(1.0, rows.size / 24) * (0.5 + 0.5 * rows.size / patch.size),
        )
    return sightings
