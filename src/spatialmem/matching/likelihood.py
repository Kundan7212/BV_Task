"""Frozen calibration likelihood ratios and observation-only comparison."""

from math import dist

import numpy as np

from spatialmem.memory.appearance import Appearance
from spatialmem.schema import Record

FACE_CONTRAST = 0.035


class Ratio(Record):
    edges: tuple[float, ...]
    log_ratios: tuple[float, ...]
    same: tuple[int, ...]
    different: tuple[int, ...]

    def at(self, distance: float) -> float:
        from bisect import bisect_right

        return self.log_ratios[bisect_right(self.edges, distance)]


class Regime(Record):
    position: Ratio
    body: Ratio
    face: Ratio
    clear_body_distance: float

    def appearance(self, body: float, face: float | None) -> float:
        if face is None:
            # Similar ordinary body colour is insufficient on its own.
            return (
                min(0.0, self.body.at(body))
                if body >= self.clear_body_distance
                else 0.0
            )
        return self.body.at(body) + self.face.at(face)

    def cost(self, move: float, body: float, face: float | None) -> float:
        return -self.position.at(move) - self.appearance(body, face)


class Likelihoods(Record):
    within: Regime
    gap: Regime


def compare(a: Appearance, b: Appearance) -> tuple[float, float | None]:
    """Use shared cells with local contrast and preserve clear body differences."""
    body = dist(a.chroma, b.chroma)
    comparable = (a.counts >= 4) & (b.counts >= 4)
    if not np.any(comparable):
        return body, None
    left = a.cells / np.maximum(a.counts[..., None], 1)
    right = b.cells / np.maximum(b.counts[..., None], 1)
    contrasted = (np.linalg.norm(left - a.chroma, axis=2) >= FACE_CONTRAST) | (
        np.linalg.norm(right - b.chroma, axis=2) >= FACE_CONTRAST
    )
    # One spatially aligned cell may contain a small distinctive patch,
    # but the face needs additional common cells to establish alignment.
    faces = (comparable.sum(axis=1) >= 3) & ((comparable & contrasted).sum(axis=1) >= 1)
    use = comparable & contrasted & faces[:, None]
    if not np.any(use):
        return body, None
    relative = (left[use] - a.chroma) - (right[use] - b.chroma)
    return body, float(np.quantile(np.linalg.norm(relative, axis=1), 0.80))
