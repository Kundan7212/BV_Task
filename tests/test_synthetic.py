import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from spatialmem.data.frames import Frame, Intrinsics
from spatialmem.data.inputs import load_inputs
from spatialmem.data.synthetic.generate import generate
from spatialmem.data.synthetic.geometry import Block, render
from spatialmem.data.synthetic.room import (
    BOX_JITTER,
    SHOTS,
    bins,
    fixtures,
    read_config,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "synthetic"


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("rgbd") / "dataset"
    generate(CONFIGS, output, ("dev",))
    return output


def _frames(dataset: Path) -> tuple[Frame, ...]:
    path = dataset / "inputs/dev/frames.jsonl"
    return tuple(
        Frame.model_validate_json(line) for line in path.read_text().splitlines()
    )


def _truth(dataset: Path, filename: str) -> list[dict[str, Any]]:
    path = dataset / "private/dev" / filename
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_same_seed_produces_identical_public_and_private_files(
    dataset: Path, tmp_path: Path
) -> None:
    second = tmp_path / "repeat"
    generate(CONFIGS, second, ("dev",))

    def snapshot(root: Path) -> dict[Path, bytes]:
        return {
            path.relative_to(root): path.read_bytes() for path in root.rglob("*.jsonl")
        }

    assert snapshot(dataset) == snapshot(second)
    original = read_config(CONFIGS / "dev.json")
    changed_config = tmp_path / "config"
    changed_config.mkdir()
    (changed_config / "dev.json").write_text(
        original.model_copy(update={"seed": original.seed + 1}).model_dump_json(),
        encoding="utf-8",
    )
    third = tmp_path / "different-seed"
    generate(changed_config, third, ("dev",))
    old = _frames(dataset)
    new = _frames(third)
    assert all(
        before.rgb == after.rgb and before.depth == after.depth
        for before, after in zip(old, new, strict=True)
    )
    assert any(
        before.boxes != after.boxes for before, after in zip(old, new, strict=True)
    )


def test_pose_backprojects_rendered_depth_onto_room_surfaces(dataset: Path) -> None:
    config = read_config(CONFIGS / "dev.json")
    for frame, shot in zip(_frames(dataset), SHOTS, strict=True):
        room = fixtures(config) + bins(config, shot.visit)
        k = frame.intrinsics
        for v, row in enumerate(frame.depth[::9]):
            for u, depth in enumerate(row[::9]):
                assert depth > 0
                camera = (
                    (u * 9 - k.cx) * depth / k.fx,
                    (v * 9 - k.cy) * depth / k.fy,
                    depth,
                    1,
                )
                world = tuple(
                    sum(coef * xyz for coef, xyz in zip(axis, camera, strict=True))
                    for axis in frame.camera_to_world[:3]
                )
                assert any(
                    all(
                        low - 1e-8 <= p <= high + 1e-8
                        for p, low, high in zip(
                            world, block.low, block.high, strict=True
                        )
                    )
                    and any(
                        min(abs(p - low), abs(p - high)) < 1e-8
                        for p, low, high in zip(
                            world, block.low, block.high, strict=True
                        )
                    )
                    for block in room
                )
    assert len({frame.camera_to_world for frame in _frames(dataset)}) > 1


def test_depth_is_camera_z_and_nearest_object_occludes_the_far_object() -> None:
    pose = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    k = Intrinsics(fx=2, fy=2, cx=1, cy=0)
    front = Block((-1, -1, 1), (1, 1, 1.5), (255, 100, 0), "front")
    back = Block((-2, -2, 2), (2, 2, 3), (0, 100, 255), "back")
    image = render((back, front), pose, k, 3, 1)
    assert image.depth == ((1.0, 1.0, 1.0),)
    assert image.bounds == {"front": (0, 0, 3, 1)}
    assert render((back,), pose, k, 3, 1).depth == ((2.0, 2.0, 2.0),)
    assert render((), pose, k, 3, 1).depth == ((0.0, 0.0, 0.0),)


def test_boxes_track_visible_pixels_despite_jitter_and_a_missed_detection(
    dataset: Path,
) -> None:
    config = read_config(CONFIGS / "dev.json")
    jitters = []
    frames = _frames(dataset)
    for shot, frame, truth in zip(
        SHOTS, frames, _truth(dataset, "frame_truth.jsonl"), strict=True
    ):
        view = render(
            fixtures(config) + bins(config, shot.visit),
            frame.camera_to_world,
            frame.intrinsics,
            len(frame.rgb[0]),
            len(frame.rgb),
        )
        expected = {instance for instance in view.bounds if instance != shot.missed}
        assert set(truth["detection_objects"].values()) == expected
        assert {box.det_id for box in frame.boxes} == set(truth["detection_objects"])
        for box in frame.boxes:
            actual = view.bounds[truth["detection_objects"][box.det_id]]
            offsets = [abs(a - b) for a, b in zip(box.xyxy, actual, strict=True)]
            assert max(offsets) <= BOX_JITTER
            jitters.extend(offsets)
    assert any(jitters)
    short_truth = _truth(dataset, "frame_truth.jsonl")[2]
    assert "removed" in short_truth["visible_boxes"]
    assert "removed" not in short_truth["detection_objects"].values()


def test_tag_reveal_breaks_ambiguity_between_identical_bins(dataset: Path) -> None:
    config = read_config(CONFIGS / "dev.json")
    a, b, added = bins(config, 2)
    scene = fixtures(config)
    swapped_tags = (replace(a, tag=b.tag), replace(b, tag=a.tag), added)
    hidden, reveal = _frames(dataset)[-2:]

    def alternative(frame: Frame) -> tuple[tuple[tuple[int, int, int], ...], ...]:
        return render(
            scene + swapped_tags,
            frame.camera_to_world,
            frame.intrinsics,
            len(frame.rgb[0]),
            len(frame.rgb),
        ).rgb

    assert alternative(hidden) == hidden.rgb
    assert alternative(reveal) != reveal.rgb
    initial, *_, final = _truth(dataset, "frame_truth.jsonl")
    assert set(initial["positions"]) - set(final["positions"]) == {"removed"}
    assert set(final["positions"]) - set(initial["positions"]) == {"added"}
    assert initial["positions"]["a"] == final["positions"]["b"]
    assert initial["positions"]["b"] == final["positions"]["a"]


def test_queries_are_causal_and_each_kind_includes_known_and_unknown_labels(
    dataset: Path,
) -> None:
    store, queries = load_inputs(dataset / "inputs/dev")
    labels = _truth(dataset, "labels.jsonl")
    coverage: dict[str, set[bool]] = {}
    for index, (query, record) in enumerate(zip(queries, labels, strict=True)):
        store.for_query(query)
        assert record["query_index"] == index
        coverage.setdefault(query.kind, set()).add(record["label"] == "unknown")
    assert coverage == {
        kind: {True, False} for kind in ("same_object", "left_right", "last_seen")
    }
    cases = {
        record["case"]: (queries[record["query_index"]], record["label"])
        for record in labels
    }
    early, early_label = cases["long_gap_location_match_before_tag"]
    later, later_label = cases["long_gap_location_match_after_tag"]
    assert later.model_dump(exclude={"t"}) == early.model_dump(exclude={"t"})
    assert early_label == "unknown" and later_label is False and early.t < later.t
    short, _ = cases["short_gap_before_tag"]
    frames = _frames(dataset)
    assert 0 < short.t - frames[1].timestamp < early.t - frames[3].timestamp


def test_system_loader_opens_only_public_files(
    dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    public = dataset / "inputs/dev"
    private = dataset / "private/dev"
    assert {path.name for path in public.iterdir()} == {"frames.jsonl", "queries.jsonl"}
    assert {path.name for path in private.iterdir()} == {
        "frame_truth.jsonl",
        "labels.jsonl",
    }
    with pytest.raises(FileNotFoundError):
        load_inputs(private)
    seen: set[Path] = set()
    real_open: Callable[..., Any] = Path.open

    def public_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        assert path.parent == public
        seen.add(path)
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", public_open)
        store, queries = load_inputs(public)
        store.for_query(queries[0])
    assert seen == {public / "frames.jsonl", public / "queries.jsonl"}
    for line in (private / "frame_truth.jsonl").read_text().splitlines():
        with pytest.raises(ValidationError):
            Frame.model_validate_json(line)


def test_split_configs_change_layout_and_object_appearances() -> None:
    dev = read_config(CONFIGS / "dev.json")
    test = read_config(CONFIGS / "test.json")
    assert dev.room_id != test.room_id and dev.seed != test.seed
    assert dev.size != test.size and dev.rack != test.rack
    assert (dev.left, dev.right, dev.removed, dev.added) != (
        test.left,
        test.right,
        test.removed,
        test.added,
    )
    assert dev.bin_size != test.bin_size
    assert set((*dev.tags, dev.pair, dev.removed_color, dev.added_color)).isdisjoint(
        (*test.tags, test.pair, test.removed_color, test.added_color)
    )
