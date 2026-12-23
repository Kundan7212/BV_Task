"""Read per-frame NPZ payloads only after the causal store permits access."""

import re
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import ConfigDict

from spatialmem.data.frames import FrameInfo
from spatialmem.data.store import CausalStore

RGB = NDArray[np.uint8]
Depth = NDArray[np.float32]


class ArrayFrame(FrameInfo):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    rgb: RGB
    depth: Depth


class ArrayFrameStore(CausalStore[ArrayFrame]):
    def __init__(self, directory: Path, frames: Iterable[FrameInfo]) -> None:
        snapshots = tuple(frame.model_copy(deep=True) for frame in frames)
        by_id = {frame.frame_id: frame for frame in snapshots}
        if any(re.fullmatch(r"[A-Za-z0-9_-]+", key) is None for key in by_id):
            raise ValueError("frame ID is not safe as a payload filename")

        @lru_cache(maxsize=8)
        def payload(frame_id: str) -> tuple[bytes, bytes, tuple[int, int]]:
            with np.load(directory / f"{frame_id}.npz", allow_pickle=False) as archive:
                if set(archive.files) != {"rgb", "depth"}:
                    raise ValueError("NPZ must contain only rgb and depth")
                rgb, depth = archive["rgb"], archive["depth"]
                if rgb.dtype != np.uint8 or depth.dtype != np.float32:
                    raise ValueError("expected uint8 RGB and float32 depth")
                if depth.ndim != 2 or not depth.size or rgb.shape != (*depth.shape, 3):
                    raise ValueError(
                        "RGB and depth must have the same nonempty image shape"
                    )
                if np.any(np.isinf(depth) | (depth < 0)):
                    raise ValueError("depth must be nonnegative metres or NaN")
                return rgb.tobytes(), depth.tobytes(), (depth.shape[0], depth.shape[1])

        def read(frame_id: str) -> ArrayFrame:
            color, depth, shape = payload(frame_id)
            return ArrayFrame(
                **by_id[frame_id].model_dump(),
                rgb=np.frombuffer(color, dtype=np.uint8).reshape(*shape, 3),
                depth=np.frombuffer(depth, dtype=np.float32).reshape(shape),
            )

        super().__init__(snapshots, read)
