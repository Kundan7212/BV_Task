from collections import Counter
from math import dist
from pathlib import Path

import pytest

from spatialmem.baselines.observations import SizePrior, measure
from spatialmem.data.arrays import ArrayFrame
from spatialmem.data.frames import Intrinsics
from spatialmem.data.synthetic.geometry import look_at
from spatialmem.data.synthetic.v2.generate import RoomSeed
from spatialmem.data.synthetic.v2.oracle import Evidence, Signal, answerable
from spatialmem.data.synthetic.v2.render import Surface, render
from spatialmem.data.synthetic.v3.generate import Manifest, generate
from spatialmem.data.synthetic.v3.queries import examples
from spatialmem.data.synthetic.v3.scene import (
    EVENTS,
    layout,
    make_episode,
    plans,
    read_palettes,
)
from spatialmem.eval.metadata import features, layout_split
from spatialmem.query.records import BoxRef, SameObjectQuery

CONFIG = Path(__file__).resolve().parents[1] / "configs/benchmark_v3/appearance.json"


def test_v3_held_out_material_families_are_disjoint_without_rendering() -> None:
    palettes = read_palettes(CONFIG)
    assert palettes.dev.red[1] < palettes.test.red[0]
    assert {palettes.dev.texture, palettes.dev.protected_texture}.isdisjoint(
        (palettes.test.texture, palettes.test.protected_texture)
    )
    assert palettes.dev.mark_style != palettes.test.mark_style


@pytest.mark.parametrize("split", ("dev", "test"))
def test_v3_palette_materials_render_on_fixture(split: str) -> None:
    palettes = read_palettes(CONFIG)
    palette = palettes.dev if split == "dev" else palettes.test
    pose = look_at((3.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    intrinsics = Intrinsics(fx=64.0, fy=64.0, cx=32.0, cy=32.0)
    for texture in (palette.texture, palette.protected_texture):
        box = Surface(
            low=(-0.5, -0.5, -0.5),
            high=(0.5, 0.5, 0.5),
            color=(palette.red[0], 100, 100),
            texture=37,
            instance="fixture",
            mark=(240, 220, 30),
            texture_style=texture,
            mark_style=palette.mark_style,
        )
        image = render((box,), pose, intrinsics, 64, 64)
        assert image.rgb.shape == (64, 64, 3)
        assert image.depth[32, 32] == 2.5
        assert len(image.regions) == 1 and image.regions[0].mark_pixels > 0


def test_v3_test_generation_is_sealed_before_materialization(tmp_path: Path) -> None:
    example = Manifest(
        version=3,
        split="test",
        generator_commit="0" * 40,
        metadata_probe_commit="1" * 40,
        rooms=(RoomSeed(room_id="guard-only", seed=81101),),
    )
    with pytest.raises(ValueError, match="sealed"):
        generate(example, read_palettes(CONFIG).dev, tmp_path / "sealed")
    assert not (tmp_path / "sealed").exists()


def test_gap_balance_and_lookalike_events_on_dev() -> None:
    seed = 81101
    schedule = plans(seed)
    assert Counter((p.gap, p.event) for p in schedule) == {
        (gap, event): 1 for gap in ("short", "long") for event in EVENTS
    }
    geometry, style = layout(seed), read_palettes(CONFIG).dev
    ids: set[str] = set()
    for plan in schedule:
        if plan.event not in ("move", "add", "remove", "replace"):
            continue
        episode = make_episode("fixture", geometry, plan, style)
        a, b = episode.shots[0].positions, episode.shots[-1].positions
        assert len({shot.frame.visit_id for shot in episode.shots}) == 2
        assert not ids.intersection(shot.frame.frame_id for shot in episode.shots)
        ids.update(shot.frame.frame_id for shot in episode.shots)
        if plan.event == "move":
            assert sum(a[k] != b[k] for k in ("a", "b")) == 1
        elif plan.event == "add":
            assert set(b) - set(a) == {"c"}
        elif plan.event == "remove":
            removed = set(a) - set(b)
            assert len(removed) == 1 and removed <= {"a", "b"}
        elif plan.event == "replace":
            assert "u" in a and "u" not in b and b["u2"] == a["u"]
        labels = Counter(
            (row.case, row.true_answer)
            for row in examples(episode)
            if isinstance(row.true_answer, (str, bool))
        )
        assert (
            labels["cross_visit_identity", True]
            == labels["cross_visit_identity", False]
            > 0
        )
        for case in ("pair_order", "aux_order", "observed_order"):
            assert labels[case, "left"] == labels[case, "right"]


def test_cross_gap_appearance_requires_an_observable_injective_finish() -> None:
    a = BoxRef(frame_id="a", det_id="box")
    b = BoxRef(frame_id="b", det_id="box")
    query = SameObjectQuery(t=1200, a=a, b=b)
    open_signal = Signal("ordinary", 24, (0, 0, 1), (0, 1), detection="box")
    protected = Signal(
        "serial", 24, (0, 0, 1), (0, 1), detection="box", protected_appearance=True
    )
    assert not answerable(
        query, (Evidence("a", 0, (open_signal,)), Evidence("b", 1200, (open_signal,)))
    )
    assert answerable(
        query, (Evidence("a", 0, (protected,)), Evidence("b", 1200, (protected,)))
    )


def test_centre_fit_and_metadata_probe_have_separate_inputs() -> None:
    seed = 81101
    p = next(plan for plan in plans(seed) if plan.event == "stay")
    episode = make_episode("fixture", layout(seed), p, read_palettes(CONFIG).dev)
    shot = episode.shots[0]
    frame = ArrayFrame(
        **shot.frame.model_dump(), rgb=shot.image.rgb, depth=shot.image.depth
    )
    first, second = shot.ref("a"), shot.ref("b")
    query = SameObjectQuery(t=shot.frame.timestamp, a=first, b=second)
    metadata = features(query, (shot.frame,), 0, 3)
    assert metadata != features(
        query.model_copy(update={"a": second}), (shot.frame,), 0, 3
    )
    assert set(layout_split(("a", "b", "c", "d"))[0]).isdisjoint(
        layout_split(("a", "b", "c", "d"))[1]
    )
    surface = measure(frame)[first.det_id]
    centre = measure(frame, SizePrior(width_m=0.71, height_m=0.62, depth_m=0.66))[
        first.det_id
    ]
    expected = shot.positions["a"]
    assert dist(centre.location.position, expected) < dist(
        surface.location.position, expected
    )
