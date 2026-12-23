"""Saved public-input predictions keyed by the original query index."""

from typing import Annotated

from pydantic import Field

from spatialmem.query.records import Answer
from spatialmem.schema import Identifier, Record


class PredictionRecord(Record):
    room_id: Identifier
    query_index: Annotated[int, Field(ge=0)]
    prediction: Answer
