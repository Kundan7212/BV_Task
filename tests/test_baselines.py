import json
from pathlib import Path

import numpy as np
import pytest

from spatialmem.baselines.predict import BASELINES, Baseline, BaselineRunner
from spatialmem.baselines.records import PredictionRecord
from spatialmem.data.arrays import ArrayFrameStore
from spatialmem.data.frames import Detection, FrameInfo, Intrinsics
from spatialmem.eval.dev import run
from spatialmem.eval.metrics import Outcome
from spatialmem.eval.risk import Scored, evaluate, room_weights
from spatialmem.eval.scorer import score_saved
from spatialmem.query.records import (
    BoxRef,
    LastSeen,
    LastSeenAnswer,
    LastSeenQuery,
    LeftRightQuery,
    SameObjectQuery,
)

POSE = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))


def ref(frame_id: str, key: str = "a") -> BoxRef:
    return BoxRef(frame_id=frame_id, det_id=key)


def frame(path: Path, name: str, timestamp: int, objects: tuple[str, ...]) -> FrameInfo:
    rgba = np.zeros((12, 22, 3), dtype=np.uint8)
    depth = np.zeros((12, 22), dtype=np.float32)
    boxes = []
    for key in objects:
        left, color = (
            (1, (230, 35, 42)) if key in ("a", "renamed") else (13, (31, 35, 235))
        )
        rgba[2:9, left : left + 7] = color
        depth[2:9, left : left + 7] = 2
        boxes.append(Detection(det_id=key, xyxy=(left, 2, left + 7, 9)))
    np.savez(path / f"{name}.npz", rgb=rgba, depth=depth)
    return FrameInfo(
        frame_id=name,
        visit_id="visit",
        timestamp=timestamp,
        camera_to_world=POSE,
        intrinsics=Intrinsics(fx=20, fy=20, cx=10, cy=6),
        boxes=tuple(boxes),
    )


def test_latest_view_opens_only_latest_payload(tmp_path: Path) -> None:
    old = frame(tmp_path, "old", 0, ("a",))
    latest = frame(tmp_path, "latest", 10, ("a", "b"))
    (tmp_path / "old.npz").unlink()
    runner = BaselineRunner(ArrayFrameStore(tmp_path, (old, latest)), "latest-view")
    assert runner.predict(LastSeenQuery(t=10, a=ref("old"))).answer == "unknown"
    left = LeftRightQuery(t=11, a=ref("latest"), b=ref("latest", "b"))
    assert runner.predict(left).answer == "left"
    assert runner.predict(left).supporting_frame_ids == ("latest",)
    assert runner.predict(SameObjectQuery(t=11, a=left.a, b=left.b)).answer is False


def test_last_sighting_matches_renamed_box_and_keeps_missing_position(
    tmp_path: Path,
) -> None:
    old = frame(tmp_path, "old", 0, ("a", "b"))
    recent = frame(tmp_path, "recent", 10, ("renamed",))
    runner = BaselineRunner(ArrayFrameStore(tmp_path, (old, recent)), "last-sighting")
    assert (
        runner.predict(
            SameObjectQuery(t=10, a=ref("old"), b=ref("recent", "renamed"))
        ).answer
        is True
    )
    result = runner.predict(LastSeenQuery(t=10, a=ref("old")))
    assert isinstance(result.answer, LastSeen) and result.answer.timestamp == 10
    assert result.supporting_frame_ids == ("old", "recent")
    relation = runner.predict(LeftRightQuery(t=300, a=ref("old"), b=ref("old", "b")))
    assert relation.answer == "left" and relation.supporting_frame_ids == (
        "old",
        "recent",
    )
    assert relation.confidence < 1


@pytest.mark.parametrize("method", BASELINES)
def test_future_payload_mutation_keeps_serialized_prediction_identical(
    tmp_path: Path, method: Baseline
) -> None:
    old = frame(tmp_path, "old", 0, ("a", "b"))
    future = frame(tmp_path, "future", 11, ("a",))
    query = LastSeenQuery(t=10, a=ref("old"))
    first = BaselineRunner(ArrayFrameStore(tmp_path, (old, future)), method).predict(
        query
    )
    (tmp_path / "future.npz").write_bytes(b"corrupt future")
    second = BaselineRunner(ArrayFrameStore(tmp_path, (old, future)), method).predict(
        query
    )
    (tmp_path / "future.npz").unlink()
    third = BaselineRunner(ArrayFrameStore(tmp_path, (old,)), method).predict(query)
    assert (
        first.model_dump_json() == second.model_dump_json() == third.model_dump_json()
    )


def test_risk_curve_keeps_confidence_ties_and_uses_room_level_counts() -> None:
    rooms = ("a", "b")
    weights = np.array([[2, 0], [0, 2]], dtype=np.int64)
    rows = [
        Scored("a", "same_object", 0.9, Outcome(True, True, True)),
        Scored("a", "same_object", 0.9, Outcome(True, True, True)),
        Scored("b", "same_object", 0.9, Outcome(False, False, True)),
        Scored("b", "same_object", 0, Outcome(False, False, "unknown")),
    ]
    result = evaluate(rows, rooms, weights, 0.4)
    assert result.accuracy.value == 2 / 3
    assert result.coverage.value == 0.75
    assert result.accuracy.ci95 == pytest.approx((0.025, 0.975))
    assert result.correct_abstentions == 1 and result.unanswerable == 2
    assert result.at_80 is None
    assert [point.answered for point in result.curve] == [0, 3]
    rows[-1] = Scored("b", "same_object", 0.2, Outcome(False, False, False))
    point = evaluate(rows, rooms, weights, 0.4).at_80
    assert point is not None and point.coverage.value == 1 and point.risk.value == 0.25
    actual = room_weights(3, 25, 12)
    np.testing.assert_array_equal(actual.sum(axis=1), np.full(25, 3))
    np.testing.assert_array_equal(actual, room_weights(3, 25, 12))


def test_dev_pipeline_scores_saved_predictions_and_rejects_future_citations(
    tmp_path: Path,
) -> None:
    config = tmp_path / "config"
    (config / "benchmark_v2").mkdir(parents=True)
    (config / "benchmark_v2/dev.json").write_text(
        json.dumps(
            {
                "version": 2,
                "split": "dev",
                "generator_commit": "0" * 40,
                "rooms": [{"room_id": "dev-fixture", "seed": 101}],
            }
        )
    )
    (config / "baseline_eval_dev.json").write_text(
        json.dumps(
            {
                "position_tolerance_m": 0.4,
                "bootstrap_replicates": 10,
                "bootstrap_seed": 3,
            }
        )
    )
    dataset = tmp_path / "data"
    public = dataset / "inputs/dev-fixture"
    arrays = public / "arrays"
    arrays.mkdir(parents=True)
    private = dataset / "private/dev-fixture"
    private.mkdir(parents=True)
    frames = (frame(arrays, "one", 0, ("a", "b")), frame(arrays, "later", 10, ("a",)))
    (public / "frames.jsonl").write_text(
        "".join(row.model_dump_json() + "\n" for row in frames)
    )
    query = LastSeenQuery(t=0, a=ref("one"))
    (public / "queries.jsonl").write_text(query.model_dump_json() + "\n")
    (private / "labels.jsonl").write_text(
        json.dumps(
            {
                "query_index": 0,
                "kind": "last_seen",
                "answerable": True,
                "case": "fixture",
                "trial": 0,
                "true_answer": {"position": [-0.6, -0.1, 2], "timestamp": 0},
            }
        )
        + "\n"
    )
    (private / "frame_truth.jsonl").touch()
    output = tmp_path / "reports"
    run(dataset, output, config)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["results"]["latest-view"]["last_seen"]["accuracy"]["value"] == 1
    assert (output / "risk-coverage.csv").exists()
    path = output / "latest-view.jsonl"
    row = PredictionRecord(
        room_id="dev-fixture",
        query_index=0,
        prediction=LastSeenAnswer(
            answer="unknown", confidence=0, supporting_frame_ids=("later",)
        ),
    )
    path.write_text(row.model_dump_json() + "\n")
    with pytest.raises(KeyError, match="unavailable"):
        score_saved(path, dataset, ("dev-fixture",))
    path.write_text((row.model_dump_json() + "\n") * 2)
    with pytest.raises(ValueError, match="duplicate prediction"):
        score_saved(path, dataset, ("dev-fixture",))
