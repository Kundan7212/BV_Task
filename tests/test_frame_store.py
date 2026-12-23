import math
from collections.abc import Iterable

import pytest
from pydantic import TypeAdapter, ValidationError

from spatialmem.data.frames import Detection, Frame, Intrinsics
from spatialmem.data.store import FrameStore
from spatialmem.query.records import (
    BoxRef,
    LastSeen,
    LastSeenAnswer,
    LastSeenQuery,
    Query,
    SameObjectAnswer,
    SameObjectQuery,
)


def make_frame(frame_id: str, timestamp: int, visit_id: str = "visit-1", red: int = 0) -> Frame:
    return Frame(
        frame_id=frame_id,
        visit_id=visit_id,
        timestamp=timestamp,
        rgb=(((red, 0, 0), (0, 0, 0), (0, 0, 0)),),
        depth=((1.0, 0.0, float("nan")),),
        intrinsics=Intrinsics(fx=100, fy=100, cx=1, cy=0),
        camera_to_world=(
            (1, 0, 0, 0),
            (0, 1, 0, 0),
            (0, 0, 1, 0),
            (0, 0, 0, 1),
        ),
        boxes=(Detection(det_id="box", xyxy=(0, 0, 1, 1)),),
    )


def ref(frame_id: str) -> BoxRef:
    return BoxRef(frame_id=frame_id, det_id="box")


def test_reads_stop_at_query_time_and_break_ties_by_frame_id() -> None:
    store = FrameStore(
        [
            make_frame("z", 20, "visit-2"),
            make_frame("future", 21, "visit-2"),
            make_frame("old", 10),
            make_frame("a", 20),
        ]
    )
    view = store.for_query(LastSeenQuery(t=20, a=ref("z")))

    assert [(frame.timestamp, frame.frame_id) for frame in view.frames()] == [
        (10, "old"),
        (20, "a"),
        (20, "z"),
    ]
    assert view.frame("z").timestamp == 20
    with pytest.raises(KeyError, match="unavailable at t=20"):
        view.frame("future")
    with pytest.raises(KeyError, match="unavailable at t=20"):
        store.for_query(LastSeenQuery(t=20, a=ref("future")))
    with pytest.raises(KeyError, match="unavailable at t=20"):
        store.for_query(SameObjectQuery(t=20, a=ref("old"), b=ref("future")))
    with pytest.raises(KeyError, match="is absent"):
        store.for_query(LastSeenQuery(t=20, a=BoxRef(frame_id="old", det_id="missing")))


def test_adding_modifying_and_deleting_future_frames_keeps_bytes_identical() -> None:
    present = make_frame("present", 20)
    future = make_frame("future", 30, "visit-2", red=4)
    changed = make_frame("future", 25, "visit-3", red=255)
    added = make_frame("added", 21, "visit-2")
    query = LastSeenQuery(t=20, a=ref("present"))

    def snapshot(frames: Iterable[Frame]) -> tuple[bytes, bytes]:
        view = FrameStore(frames).for_query(query)
        listed = b"\n".join(frame.model_dump_json().encode() for frame in view.frames())
        return listed, view.frame("present").model_dump_json().encode()

    expected = snapshot((present, future))
    assert expected == snapshot((added, future, present))
    assert expected == snapshot((changed, present))
    assert expected == snapshot((present,))


def test_inputs_and_reads_cannot_mutate_the_store_snapshot() -> None:
    source = make_frame("seen", 5, red=42)
    store = FrameStore([source])
    query = LastSeenQuery(t=5, a=ref("seen"))
    view = store.for_query(query)
    returned = view.frame("seen")
    with pytest.raises(ValidationError, match="frozen"):
        returned.depth = ((5.0,),)

    # Even bypassing the public frozen model must only change the detached copies.
    source.boxes[0].__dict__["det_id"] = "edited"
    returned.intrinsics.__dict__["fx"] = 1.0
    view.frames()[0].__dict__["rgb"] = (((0, 0, 0),),)

    stored = store.for_query(query).frame("seen")
    assert stored.boxes[0].det_id == "box"
    assert stored.intrinsics.fx == 100
    assert stored.rgb[0][0] == (42, 0, 0)
    assert stored.depth[0][1] == 0.0
    assert math.isnan(stored.depth[0][2])


def test_answer_support_must_exist_by_the_query_time() -> None:
    view = FrameStore([make_frame("now", 20), make_frame("future", 21)]).for_query(
        LastSeenQuery(t=20, a=ref("now"))
    )
    seen = LastSeen(position=(0, 0, 1), timestamp=20)
    view.validate_answer(LastSeenAnswer(answer=seen, confidence=0.8, supporting_frame_ids=("now",)))
    view.validate_answer(LastSeenAnswer(answer="unknown", confidence=0, supporting_frame_ids=()))

    for invalid in ("future", "missing"):
        with pytest.raises(KeyError, match="unavailable at t=20"):
            view.validate_answer(
                LastSeenAnswer(answer="unknown", confidence=0, supporting_frame_ids=("now", invalid))
            )

    with pytest.raises(ValueError, match="kind must match"):
        view.validate_answer(
            SameObjectAnswer(answer=False, confidence=1, supporting_frame_ids=("now",))
        )
    with pytest.raises(ValueError, match="last-seen time"):
        view.validate_answer(
            LastSeenAnswer(
                answer=LastSeen(position=(0, 0, 1), timestamp=21),
                confidence=1,
                supporting_frame_ids=("now",),
            )
        )


def test_duplicate_frame_ids_across_visits_are_rejected() -> None:
    with pytest.raises(ValueError, match="unique across visits"):
        FrameStore([make_frame("duplicate", 1), make_frame("duplicate", 2, "visit-2")])


@pytest.mark.parametrize("field", ["object_id", "true_position"])
def test_detection_rejects_ground_truth_fields(field: str) -> None:
    frame_data = make_frame("now", 20).model_dump()
    frame_data["boxes"][0][field] = "unexpected"
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Frame.model_validate(frame_data)


@pytest.mark.parametrize("invalid_depth", [-1.0, float("inf")])
def test_depth_rejects_negative_or_infinite_measurements(invalid_depth: float) -> None:
    frame_data = make_frame("now", 20).model_dump()
    frame_data["depth"] = ((invalid_depth, 0.0, float("nan")),)
    with pytest.raises(ValidationError, match="depth must be nonnegative metres or NaN"):
        Frame.model_validate(frame_data)


@pytest.mark.parametrize("time", [20.0, "20", True])
def test_query_requires_integer_milliseconds(time: object) -> None:
    adapter: TypeAdapter[Query] = TypeAdapter(Query)
    with pytest.raises(ValidationError, match="valid integer"):
        adapter.validate_python({"kind": "last_seen", "t": time, "a": ref("now")})


def test_answer_schema_requires_bounded_confidence_and_evidence_for_known_answers() -> None:
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        LastSeenAnswer(answer="unknown", confidence=1.1, supporting_frame_ids=())
    with pytest.raises(ValidationError, match="requires a supporting frame"):
        SameObjectAnswer(answer=False, confidence=1, supporting_frame_ids=())
