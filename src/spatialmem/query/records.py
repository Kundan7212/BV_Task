"""Typed requests and prediction records for the three query kinds."""

from typing import Annotated, Generic, Literal, Self, TypeVar

from pydantic import Field, FiniteFloat, model_validator

from spatialmem.schema import Identifier, Record


class BoxRef(Record):
    frame_id: Identifier
    det_id: Identifier


class _Query(Record):
    t: int
    a: BoxRef


class SameObjectQuery(_Query):
    kind: Literal["same_object"] = "same_object"
    b: BoxRef


class LeftRightQuery(_Query):
    kind: Literal["left_right"] = "left_right"
    b: BoxRef


class LastSeenQuery(_Query):
    kind: Literal["last_seen"] = "last_seen"


Query = Annotated[SameObjectQuery | LeftRightQuery | LastSeenQuery, Field(discriminator="kind")]


class LastSeen(Record):
    """A position in room metres and the time of its observation."""

    position: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    timestamp: int


T = TypeVar("T")


class _Answer(Record, Generic[T]):
    answer: T | Literal["unknown"]
    confidence: Annotated[float, Field(ge=0, le=1)]
    supporting_frame_ids: tuple[Identifier, ...]

    @model_validator(mode="after")
    def require_support_for_known_answer(self) -> Self:
        if self.answer != "unknown" and not self.supporting_frame_ids:
            raise ValueError("a known answer requires a supporting frame")
        return self


class SameObjectAnswer(_Answer[bool]):
    kind: Literal["same_object"] = "same_object"


class LeftRightAnswer(_Answer[Literal["left", "right"]]):
    kind: Literal["left_right"] = "left_right"


class LastSeenAnswer(_Answer[LastSeen]):
    kind: Literal["last_seen"] = "last_seen"


Answer = Annotated[SameObjectAnswer | LeftRightAnswer | LastSeenAnswer, Field(discriminator="kind")]
