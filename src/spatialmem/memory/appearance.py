"""Weight-free colour and spatial appearance on visible cuboid faces."""

from dataclasses import dataclass
from math import ceil, floor

import numpy as np
from numpy.typing import NDArray

from spatialmem.baselines.observations import Point, Sighting, SizePrior, measure
from spatialmem.data.arrays import ArrayFrame
from spatialmem.query.records import BoxRef

Vector = NDArray[np.float64]


@dataclass(frozen=True)
class Appearance:
    chroma: Vector
    cells: Vector
    counts: Vector


@dataclass(frozen=True)
class Observation:
    sighting: Sighting
    appearance: Appearance

    @property
    def ref(self) -> BoxRef:
        return self.sighting.ref

    @property
    def position(self) -> Point:
        return self.sighting.location.position


def observe(frame: ArrayFrame, prior: SizePrior) -> tuple[Observation, ...]:
    observations = []
    sizes = np.array([prior.width_m, prior.height_m, prior.depth_m])
    pose = np.asarray(frame.camera_to_world)
    eye = pose[:3, 3]
    height, width = frame.depth.shape
    k = frame.intrinsics
    boxes = {box.det_id: box for box in frame.boxes}
    for key, sight in measure(frame, prior).items():
        x0, y0, x1, y1 = boxes[key].xyxy
        left, top = max(0, floor(x0)), max(0, floor(y0))
        right, bottom = min(width, ceil(x1)), min(height, ceil(y1))
        patch = frame.depth[top:bottom, left:right]
        rows, cols = np.nonzero(np.isfinite(patch) & (patch > 0))
        z = patch[rows, cols]
        world = (
            np.column_stack(
                ((cols + left - k.cx) * z / k.fx, (rows + top - k.cy) * z / k.fy, z)
            )
            @ pose[:3, :3].T
            + eye
        )
        local = (world - sight.location.position) / sizes
        rgb = frame.rgb[rows + top, cols + left].astype(np.float64)
        chroma = rgb / np.maximum(1, rgb.sum(axis=1, keepdims=True))
        valid = (np.max(np.abs(local), axis=1) <= 0.70) & (world[:, 1] > 0.045)
        if np.count_nonzero(valid) < 6:
            continue
        local, chroma = local[valid], chroma[valid]
        # Assign pixels to the nearest camera-facing plane, then pool a 3x3
        # grid in world-aligned face coordinates.
        signs = np.where(eye > sight.location.position, 1, -1)
        axes = np.argmin(np.abs(local - signs * 0.5), axis=1)
        cells = np.zeros((6, 9, 3), dtype=np.float64)
        counts = np.zeros((6, 9), dtype=np.float64)
        for axis in range(3):
            on_face = axes == axis
            axes_in_plane = [i for i in range(3) if i != axis]
            uv = np.clip(
                ((local[on_face][:, axes_in_plane] + 0.5) * 3).astype(int), 0, 2
            )
            indices = uv[:, 0] * 3 + uv[:, 1]
            face = 2 * axis + int(signs[axis] > 0)
            np.add.at(counts[face], indices, 1)
            np.add.at(cells[face], indices, chroma[on_face])
        observations.append(
            Observation(sight, Appearance(np.median(chroma, axis=0), cells, counts))
        )
    return tuple(observations)


def appearance_distance(a: Appearance, b: Appearance) -> float:
    global_distance = float(np.linalg.norm(a.chroma - b.chroma))
    shared = (a.counts >= 3) & (b.counts >= 3)
    if np.count_nonzero(shared) < 2:
        return global_distance
    left = a.cells[shared] / a.counts[shared, None]
    right = b.cells[shared] / b.counts[shared, None]
    spatial = np.linalg.norm(left - right, axis=1)
    # A local difference can distinguish look-alikes with a small marking.
    return 0.55 * global_distance + 0.45 * float(np.quantile(spatial, 0.80))
