"""Observed data on a shared room timeline."""

import math
from typing import Annotated, Self

from pydantic import ConfigDict, Field, FiniteFloat, model_validator

from spatialmem.schema import Identifier, Record

Channel = Annotated[int, Field(ge=0, le=255)]
RGBPixel = tuple[Channel, Channel, Channel]
Vector4 = tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
Pose = tuple[Vector4, Vector4, Vector4, Vector4]


class Intrinsics(Record):
    """Pinhole calibration in pixels."""

    fx: Annotated[FiniteFloat, Field(gt=0)]
    fy: Annotated[FiniteFloat, Field(gt=0)]
    cx: FiniteFloat
    cy: FiniteFloat


class Detection(Record):
    """An approximate pixel box with an ID local to its frame."""

    det_id: Identifier
    xyxy: Vector4

    @model_validator(mode="after")
    def check_area(self) -> Self:
        x_min, y_min, x_max, y_max = self.xyxy
        if x_min >= x_max or y_min >= y_max:
            raise ValueError("xyxy must describe a positive-area box")
        return self


class FrameInfo(Record):
    """Observation metadata available without opening any image payload."""

    frame_id: Identifier
    visit_id: Identifier
    timestamp: int
    intrinsics: Intrinsics
    camera_to_world: Pose
    boxes: tuple[Detection, ...]

    @model_validator(mode="after")
    def check_geometry(self) -> Self:
        if self.camera_to_world[-1] != (0.0, 0.0, 0.0, 1.0):
            raise ValueError("camera_to_world must be a homogeneous transform")
        if len({box.det_id for box in self.boxes}) != len(self.boxes):
            raise ValueError("detection IDs must be unique within a frame")
        return self


class Frame(FrameInfo):
    """Legacy in-memory RGB-D records used by v1 fixtures."""

    model_config = ConfigDict(ser_json_inf_nan="constants")
    rgb: tuple[tuple[RGBPixel, ...], ...]
    depth: tuple[tuple[float, ...], ...]

    @model_validator(mode="after")
    def check_observations(self) -> Self:
        if not self.rgb or not self.rgb[0] or len(self.rgb) != len(self.depth):
            raise ValueError("RGB and depth must have the same nonempty image shape")
        width = len(self.rgb[0])
        if any(len(row) != width for row in (*self.rgb, *self.depth)):
            raise ValueError("RGB and depth must have the same rectangular image shape")
        if any(
            not (math.isnan(value) or (math.isfinite(value) and value >= 0))
            for row in self.depth
            for value in row
        ):
            raise ValueError("depth must be nonnegative metres or NaN")
        return self
