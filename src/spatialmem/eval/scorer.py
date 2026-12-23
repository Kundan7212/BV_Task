"""Join saved predictions with private dev truth and audit left/right labels."""

from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from spatialmem.baselines.records import PredictionRecord
from spatialmem.data.inputs import load_binary_inputs
from spatialmem.data.synthetic.v2.oracle import (
    CURRENT_MS,
    MIN_MARK_PIXELS,
    MIN_VISIBLE_PIXELS,
)
from spatialmem.eval.metrics import Outcome, Truth
from spatialmem.eval.risk import Scored
from spatialmem.query.records import LastSeen, LeftRightQuery, Query
from spatialmem.schema import Record

KINDS = ("same_object", "left_right", "last_seen")
Kind = Literal["same_object", "left_right", "last_seen"]


class Label(Record):
    query_index: int
    kind: Kind
    true_answer: Truth
    answerable: bool
    case: str
    trial: int


class FrameTruth(Record):
    frame_id: str
    trial: int
    positions: dict[str, tuple[float, float, float]]
    detections: dict[str, str]
    visible_pixels: dict[str, int]
    mark_pixels: dict[str, int]


def _reason(
    query: LeftRightQuery,
    label: Label,
    latest_id: str,
    latest_time: int,
    truth: dict[str, FrameTruth],
) -> str:
    current = truth[latest_id]
    identities = tuple(
        next(
            key
            for key, det in truth[ref.frame_id].detections.items()
            if det == ref.det_id
        )
        for ref in (query.a, query.b)
    )
    if label.true_answer is None:
        if any(key not in current.positions for key in identities):
            return "object_absent"
        return "undefined_room_x_order"
    if query.t - latest_time > CURRENT_MS:
        return "latest_frame_stale"
    if any(current.visible_pixels.get(key, 0) == 0 for key in identities):
        return "object_occluded_or_out_of_view"
    if any(
        current.visible_pixels.get(key, 0) < MIN_VISIBLE_PIXELS for key in identities
    ):
        return "insufficient_visible_depth"
    if label.case == "relation_pre_reveal" and any(
        current.mark_pixels.get(key, 0) < MIN_MARK_PIXELS for key in identities
    ):
        return "lookalike_marks_hidden"
    if label.case == "aux_relation":
        return "cross_gap_auxiliary_identity_unresolved"
    return "other_unresolved_identity_or_extent"


def _validate_label(label: Label, query: Query) -> None:
    if label.kind != query.kind:
        raise ValueError("private label kind does not match public query")
    if label.true_answer is None:
        if label.answerable or label.kind != "left_right":
            raise ValueError("null physical truth requires an unanswerable relation")
    elif (
        (label.kind == "same_object" and not isinstance(label.true_answer, bool))
        or (label.kind == "left_right" and label.true_answer not in ("left", "right"))
        or (label.kind == "last_seen" and not isinstance(label.true_answer, LastSeen))
    ):
        raise ValueError("private truth has the wrong type")


def score_saved(
    predictions: Path,
    dataset: Path,
    rooms: tuple[str, ...],
    *,
    audit: bool = False,
    sources: Iterable[tuple[str, Path, Path]] | None = None,
) -> tuple[list[Scored], Counter[str]]:
    pending: dict[tuple[str, int], PredictionRecord] = {}
    with predictions.open(encoding="utf-8") as stream:
        for line in stream:
            row = PredictionRecord.model_validate_json(line)
            key = row.room_id, row.query_index
            if key in pending:
                raise ValueError(f"duplicate prediction for {key}")
            pending[key] = row
    scored = []
    reasons: Counter[str] = Counter()
    locations = (
        sources
        if sources is not None
        else (
            (room, dataset / "inputs" / room, dataset / "private" / room)
            for room in rooms
        )
    )
    for layout, public, private in locations:
        room = public.name
        store, queries = load_binary_inputs(public)
        truth = {}
        if audit:
            with (private / "frame_truth.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    frame = FrameTruth.model_validate_json(line)
                    truth[frame.frame_id] = frame
        with (private / "labels.jsonl").open(encoding="utf-8") as labels:
            for index, (query, line) in enumerate(zip(queries, labels, strict=True)):
                label = Label.model_validate_json(line)
                if label.query_index != index:
                    raise ValueError(f"private label index out of order in {room}")
                _validate_label(label, query)
                prediction_row = pending.pop((room, index), None)
                if prediction_row is None:
                    raise ValueError(f"missing prediction for {(room, index)}")
                view = store.for_query(query)
                prediction = prediction_row.prediction
                view.validate_answer(prediction)
                scored.append(
                    Scored(
                        layout,
                        query.kind,
                        prediction.confidence,
                        Outcome(label.true_answer, label.answerable, prediction.answer),
                    )
                )
                if audit and isinstance(query, LeftRightQuery):
                    if label.answerable:
                        reasons["answerable"] += 1
                    else:
                        now = view.latest_info()
                        reasons[
                            _reason(query, label, now.frame_id, now.timestamp, truth)
                        ] += 1
    if pending:
        raise ValueError("predictions contain unexpected rooms or query indices")
    return scored, reasons
