"""Depth evidence about whether a remembered location is empty."""

from typing import Literal

import numpy as np

from spatialmem.baselines.observations import Point, SizePrior
from spatialmem.data.arrays import ArrayFrame

Status = Literal["observed", "remembered", "contradicted", "unknown"]


def location_status(
    frame: ArrayFrame, position: Point | None, size: SizePrior, clearance: float
) -> Status:
    if position is None:
        return "unknown"
    pose = np.asarray(frame.camera_to_world)
    scale = np.asarray((size.width_m, size.height_m, size.depth_m))
    xyz = np.asarray(position) + scale * np.array(
        [
            (0, 0, 0),
            (-0.23, 0, 0),
            (0.23, 0, 0),
            (0, -0.23, 0),
            (0, 0.23, 0),
            (0, 0, -0.23),
            (0, 0, 0.23),
        ]
    )
    camera = (xyz - pose[:3, 3]) @ pose[:3, :3]
    depth = camera[:, 2]
    if np.any(depth <= 0):
        return "remembered"
    k = frame.intrinsics
    u = np.rint(k.fx * camera[:, 0] / depth + k.cx).astype(int)
    v = np.rint(k.fy * camera[:, 1] / depth + k.cy).astype(int)
    h, w = frame.depth.shape
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    pixels = sorted(set(zip(v[inside].tolist(), u[inside].tolist(), strict=True)))
    if len(pixels) < 4:
        return "remembered"
    far = float(camera[0, 2] + np.sum(np.abs(pose[:3, 2]) * scale) / 2)
    samples = np.array([frame.depth[row, col] for row, col in pixels])
    valid = np.isfinite(samples) & (samples > 0)
    if valid.sum() >= 4 and np.count_nonzero(
        valid & (samples > far + clearance)
    ) >= 0.75 * len(pixels):
        return "contradicted"
    return "remembered"
