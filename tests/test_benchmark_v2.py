from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from spatialmem.data.arrays import ArrayFrameStore
from spatialmem.data.frames import Detection, FrameInfo, Intrinsics
from spatialmem.data.inputs import load_binary_inputs
from spatialmem.data.synthetic.v2.generate import (
    Manifest,
    RoomSeed,
    generate,
    observed_gaps,
    read_manifest,
)
from spatialmem.data.synthetic.v2.oracle import (
    MIN_MARK_PIXELS,
    Evidence,
    Signal,
    answerable,
)
from spatialmem.data.synthetic.v2.queries import examples
from spatialmem.data.synthetic.v2.render import Surface, render
from spatialmem.data.synthetic.v2.scene import episode, room, trials
from spatialmem.eval.metrics import Outcome, summarize
from spatialmem.query.records import (
    BoxRef,
    LastSeenAnswer,
    LastSeenQuery,
    LeftRightQuery,
    SameObjectQuery,
)

POSE = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
DEV_SEED = 71001


def ref(frame_id: str, det_id: str = "d") -> BoxRef:
    return BoxRef(frame_id=frame_id, det_id=det_id)


def test_array_store_changes_to_future_payloads_do_not_change_earlier_results(
    tmp_path: Path,
) -> None:
    def info(name: str, time: int) -> FrameInfo:
        return FrameInfo(
            frame_id=name,
            visit_id="visit",
            timestamp=time,
            camera_to_world=POSE,
            intrinsics=Intrinsics(fx=2, fy=2, cx=0, cy=0),
            boxes=(Detection(det_id="d", xyxy=(0, 0, 1, 1)),),
        )

    def write(name: str, level: int) -> None:
        np.savez(
            tmp_path / f"{name}.npz",
            rgb=np.full((1, 2, 3), level, dtype=np.uint8),
            depth=np.array([[1, 0]], dtype=np.float32),
        )

    def hashes(names: tuple[FrameInfo, ...]) -> list[tuple[str, str, str]]:
        view = ArrayFrameStore(tmp_path, names).for_query(
            LastSeenQuery(t=2, a=ref("z"))
        )
        return [
            (
                f.frame_id,
                sha256(f.rgb.tobytes()).hexdigest(),
                sha256(f.depth.tobytes()).hexdigest(),
            )
            for f in view.frames()
        ]

    write("z", 1)
    write("a", 2)
    visible = info("z", 2), info("a", 2)
    future = info("future", 3)
    baseline = hashes(visible)
    assert [item[0] for item in baseline] == ["a", "z"]
    write("future", 3)
    assert hashes((*visible, future)) == baseline
    (tmp_path / "future.npz").write_bytes(b"not a readable NPZ")
    (tmp_path / "later.npz").write_bytes(b"also not readable")
    assert hashes((*visible, future, info("later", 4))) == baseline
    (tmp_path / "future.npz").unlink()
    assert hashes((*visible, future)) == baseline
    store = ArrayFrameStore(tmp_path, (*visible, future))
    with pytest.raises(KeyError, match="unavailable"):
        store.for_query(LastSeenQuery(t=2, a=ref("future")))
    view = store.for_query(LastSeenQuery(t=2, a=ref("z")))
    with pytest.raises(KeyError, match="unavailable"):
        view.frame("future")
    with pytest.raises(KeyError, match="unavailable"):
        view.validate_answer(
            LastSeenAnswer(
                answer="unknown", confidence=0, supporting_frame_ids=("future",)
            )
        )
    first, second = view.frame("z"), view.frame("z")
    assert np.shares_memory(first.rgb, second.rgb)
    for array in (first.rgb, first.depth):
        with pytest.raises(ValueError):
            array.setflags(write=True)
    first.rgb.shape = (6,)
    assert view.frame("z").rgb.shape == (1, 2, 3)


def test_vector_depth_and_occlusion() -> None:
    front = Surface((-1, -1, 1), (1, 1, 1.5), (255, 100, 0), 1, "front")
    back = Surface((-2, -2, 2), (2, 2, 3), (0, 100, 255), 2, "back")
    k = Intrinsics(fx=2, fy=2, cx=1, cy=0)
    img = render((back, front), POSE, k, 3, 1)
    np.testing.assert_array_equal(img.depth, [[1, 1, 1]])
    assert len(img.regions) == 1 and img.regions[0].box == (0, 0, 3, 1)
    assert img.regions[0].position == (0.0, 0.0, 1.0)
    assert img.regions[0].x_extent == (-0.5, 0.5)
    assert np.any(img.rgb[0, 0] != img.rgb[0, 2])


def test_realized_events_gap_balance_and_overturn_from_dev() -> None:
    seen = set()
    totals: Counter[tuple[str, bool]] = Counter()
    for trial in trials(DEV_SEED):
        shots = episode("dev-fixture", room(DEV_SEED), trial, 0)
        old, new = shots[0], shots[3]
        seen.add(trial.event)
        totals[trial.gap, trial.swapped] += 1
        assert observed_gaps(shots, trial) == {"a": trial.gap_ms, "b": trial.gap_ms}
        if trial.swapped:
            assert old.positions["a"] == new.positions["b"]
            assert old.positions["b"] == new.positions["a"]
        else:
            assert all(old.positions[key] == new.positions[key] for key in ("a", "b"))
        if trial.event == "add":
            assert "aux" not in old.positions and "aux" in new.positions
        elif trial.event == "remove":
            assert "aux" in old.positions and "aux" not in new.positions
        elif trial.event == "move":
            assert old.positions["aux"] != new.positions["aux"]
        elif trial.event == "occlude":
            assert "aux" in old.detections and "aux" not in new.detections
            assert old.positions["aux"] == new.positions["aux"]
        elif trial.event == "missed_detection":
            assert "aux" not in new.detections
            assert any(region.instance == "aux" for region in new.image.regions)
        cases = {case.case: case for case in examples(shots, trial)}
        early, late = (
            cases["location_match_pre_reveal"],
            cases["location_match_post_reveal"],
        )
        assert not early.answerable and late.answerable
        assert early.true_answer is late.true_answer is (not trial.swapped)
        assert early.query.model_dump(exclude={"t"}) == late.query.model_dump(
            exclude={"t"}
        )
        assert cases["continuity"].answerable
        assert not cases["stale_relation"].answerable
    assert seen == {"no_change", "move", "add", "remove", "occlude", "missed_detection"}
    assert totals == {
        (gap, swap): 2 for gap in ("short", "long") for swap in (True, False)
    }


def test_observation_cutoff_mark_pixel_boundary_and_last_seen() -> None:
    mark = (245, 181, 63)
    first = Signal("pair", 50, (0, 0, 2), (-0.2, 0.2), mark, MIN_MARK_PIXELS, "d")
    faint = replace(first, mark_pixels=MIN_MARK_PIXELS - 1)
    second = Evidence("b", 1100, (faint,))
    before = Evidence("a", 0, (first,))
    reveal = Evidence("c", 1220, (first,))
    query = SameObjectQuery(t=1100, a=ref("a"), b=ref("b"))
    assert not answerable(query, (before, second))
    assert not answerable(query, (before, second, reveal))
    assert answerable(query.model_copy(update={"t": 1220}), (before, second, reveal))
    assert answerable(query, (before, replace(second, signals=(first,))))
    assert not answerable(LastSeenQuery(t=1100, a=ref("a")), (before, second))
    assert answerable(LastSeenQuery(t=1220, a=ref("a")), (before, second, reveal))


def test_continuity_requires_a_unique_link_and_fresh_depth_supports_left_right() -> (
    None
):
    left = Signal("pair", 50, (0, 0, 2), (-0.2, 0.2), detection="d")
    right = Signal("pair", 50, (1, 0, 2), (0.8, 1.2), detection="other")
    before = Evidence("a", 0, (left, right))
    current = Evidence("b", 120, (left, right))
    query = LeftRightQuery(t=270, a=ref("a"), b=ref("a", "other"))
    assert answerable(query, (before, current))
    assert not answerable(query.model_copy(update={"t": 271}), (before, current))
    assert not answerable(query, (before, replace(current, signals=(left,))))
    assert not answerable(
        query, (before, replace(current, signals=(left, replace(right, pixels=0))))
    )
    ambiguous = replace(current, signals=(left, replace(right, position=(0.2, 0, 2))))
    same = SameObjectQuery(t=120, a=ref("a"), b=ref("b"))
    assert answerable(same, (before, current))
    assert not answerable(same, (before, ambiguous))


def test_dev_generation_is_deterministic_by_array_hash_and_private_files_are_separate(
    tmp_path: Path,
) -> None:
    manifest = Manifest(
        version=2,
        split="dev",
        generator_commit="0" * 40,
        rooms=(RoomSeed(room_id="dev-fixture", seed=DEV_SEED),),
    )
    first, repeat = tmp_path / "one", tmp_path / "two"
    generate(manifest, first)
    generate(manifest, repeat)

    def hashes(path: Path) -> dict[Path, tuple[str, ...]]:
        result = {}
        for file in path.rglob("*.npz"):
            with np.load(file, allow_pickle=False) as payload:
                result[file.relative_to(path)] = tuple(
                    sha256(payload[key].tobytes()).hexdigest()
                    for key in ("depth", "rgb")
                )
        return result

    assert hashes(first) == hashes(repeat)
    assert len(hashes(first)) == 56
    assert (first / "dev_queries.jsonl").read_bytes() == (
        repeat / "dev_queries.jsonl"
    ).read_bytes()
    public = first / "inputs/dev-fixture"
    assert {path.name for path in public.iterdir()} == {
        "frames.jsonl",
        "queries.jsonl",
        "arrays",
    }
    store, requests = load_binary_inputs(public)
    for query in requests:
        store.for_query(query)
    with pytest.raises(FileNotFoundError):
        load_binary_inputs(first / "private/dev-fixture")
    with pytest.raises(ValueError, match="sealed"):
        read_manifest(tmp_path, "test")
    with pytest.raises(ValueError, match="sealed"):
        generate(manifest.model_copy(update={"split": "test"}), tmp_path / "sealed")
    assert not (tmp_path / "sealed").exists()


def test_accuracy_coverage_and_abstentions_have_independent_denominators() -> None:
    metrics = summarize(
        [
            Outcome(True, True, True),
            Outcome(False, False, True),
            Outcome("left", False, "unknown"),
            Outcome("right", True, "unknown"),
        ],
        position_tolerance_m=0.1,
    )
    assert metrics.accuracy == 0.5 and metrics.coverage == 0.5
    assert metrics.correct_abstentions == 1 and metrics.unanswerable == 2
    assert metrics.abstention_rate_on_unanswerable == 0.5
