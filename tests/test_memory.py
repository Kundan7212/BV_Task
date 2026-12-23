import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np

from spatialmem.baselines.observations import Sighting, SizePrior
from spatialmem.data.arrays import ArrayFrame, ArrayFrameStore
from spatialmem.data.frames import Detection, FrameInfo, Intrinsics
from spatialmem.matching.assign import k_best
from spatialmem.memory.appearance import Appearance, Observation, appearance_distance
from spatialmem.memory.model import MemoryRunner, Settings
from spatialmem.memory.visibility import location_status
from spatialmem.query.records import BoxRef, LastSeen, LeftRightQuery, SameObjectQuery

POSE = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
SIZE = SizePrior(width_m=0.7, height_m=0.6, depth_m=0.65)


def ref(frame: str, key: str = "a") -> BoxRef:
    return BoxRef(frame_id=frame, det_id=key)


def info(frame: str, visit: str, t: int) -> FrameInfo:
    return FrameInfo(
        frame_id=frame,
        visit_id=visit,
        timestamp=t,
        camera_to_world=POSE,
        intrinsics=Intrinsics(fx=60, fy=60, cx=20, cy=20),
        boxes=(
            Detection(det_id="a", xyxy=(1, 1, 13, 13)),
            Detection(det_id="b", xyxy=(15, 1, 28, 13)),
        ),
    )


def test_k_best_matches_exhaustive_small_oracle() -> None:
    edges = ((0.18, 0.4, None), (0.31, None, 0.45), (0.37, 0.22, 0.33))
    misses = (0.3, 0.4, 0.5)
    expected = []
    for links in product(range(-1, 3), repeat=3):
        seen = [link for link in links if link >= 0]
        if len(set(seen)) != len(seen):
            continue
        cost = sum(misses[j] for j in range(3) if j not in seen)
        for row, link in enumerate(links):
            edge = 0.7 if link < 0 else edges[row][link]
            if edge is None:
                break
            cost += edge
        else:
            expected.append(cost)
    actual, cut = k_best(edges, misses, 0.7, 5)
    np.testing.assert_allclose([v.cost for v in actual], sorted(expected)[:5])
    assert cut and len({v.links for v in actual}) == 5


def test_depth_distinguishes_empty_occluded_and_invalid() -> None:
    meta = info("frame", "visit", 0)
    rgb = np.zeros((40, 40, 3), dtype=np.uint8)
    for value, status in ((4, "contradicted"), (1, "remembered"), (0, "remembered")):
        frame = ArrayFrame(
            **meta.model_dump(),
            rgb=rgb,
            depth=np.full((40, 40), value, dtype=np.float32),
        )
        assert location_status(frame, (0, 0, 2), SIZE, 0.08) == status
        assert location_status(frame, (8, 0, 2), SIZE, 0.08) == "remembered"
        assert location_status(frame, None, SIZE, 0.08) == "unknown"


def _obs(frame: FrameInfo, key: str, x: float, red: float) -> Observation:
    color = (red, 0.12, 0.88 - red)
    arr = np.array(color)
    pixels = np.full((6, 9), 10.0, dtype=np.float64)
    cells = pixels[..., None] * arr
    return Observation(
        Sighting(
            ref(frame.frame_id, key),
            LastSeen(position=(x, 0.3, 2), timestamp=frame.timestamp),
            color,
            1.0,
        ),
        Appearance(arr, cells, pixels),
    )


def test_later_colour_revises_match_and_shuffled_requests_match(tmp_path: Path) -> None:
    old, first, later = (
        info("old", "pre", 0),
        info("arrival", "post", 1000),
        info("reveal", "post", 1100),
    )
    for frame in (old, first, later):
        np.savez(
            tmp_path / f"{frame.frame_id}.npz",
            rgb=np.zeros((40, 40, 3), dtype=np.uint8),
            depth=np.zeros((40, 40), dtype=np.float32),
        )
    features: dict[str, tuple[Observation, ...]] = {
        "old": (_obs(old, "a", -0.6, 0.82), _obs(old, "b", 0.6, 0.06)),
        "arrival": (_obs(first, "a", -0.6, 0.44), _obs(first, "b", 0.6, 0.44)),
        "reveal": (_obs(later, "a", -0.6, 0.06), _obs(later, "b", 0.6, 0.82)),
    }
    settings = Settings(
        within_appearance=0.75,
        gap_appearance=0.8,
        appearance_weight=12.0,
        position_weight=0.15,
        birth_cost=12.0,
        miss_cost=4.0,
        minimum_confidence=0.5,
        k=12,
    )
    store = ArrayFrameStore(tmp_path, (old, first, later))
    earlier = SameObjectQuery(t=1000, a=ref("old"), b=ref("arrival"))
    final = earlier.model_copy(update={"t": 1100})
    stale = LeftRightQuery(t=1400, a=ref("old"), b=ref("old", "b"))
    runner = MemoryRunner(store, SIZE, settings, measurements=features)
    expected = [runner.predict(q).model_dump_json() for q in (earlier, final, stale)]
    assert runner.predict(earlier).answer is True
    assert runner.predict(final).answer is False
    assert runner.predict(stale).answer == "unknown"
    assert any(
        row.frame_id == "reveal" and row.previous != row.current
        for row in runner.inspect(final).revisions
    )
    shuffled = MemoryRunner(store, SIZE, settings, measurements=features)
    actual = {
        i: shuffled.predict(q).model_dump_json()
        for i, q in ((2, stale), (1, final), (0, earlier))
    }
    assert expected == [actual[i] for i in range(3)]
    (tmp_path / "reveal.npz").write_bytes(b"corrupted future")
    fresh = MemoryRunner(
        ArrayFrameStore(tmp_path, (old, first, later)),
        SIZE,
        settings,
        measurements=features,
    )
    assert fresh.predict(earlier).model_dump_json() == expected[0]
    assert "reveal" not in fresh.predict(earlier).supporting_frame_ids


def test_descriptor_distance_is_channel_permutation_invariant() -> None:
    before = info("a", "visit", 1)
    a, b = _obs(before, "a", 0, 0.7).appearance, _obs(before, "b", 0, 0.4).appearance
    p = [2, 0, 1]
    aa = Appearance(a.chroma[p], a.cells[..., p], a.counts)
    bb = Appearance(b.chroma[p], b.cells[..., p], b.counts)
    np.testing.assert_allclose(appearance_distance(a, b), appearance_distance(aa, bb))


def test_inference_works_with_only_public_files_and_blocks_private_imports(
    tmp_path: Path,
) -> None:
    arrays = tmp_path / "arrays"
    arrays.mkdir()
    meta = info("frame", "visit", 0)
    np.savez(
        arrays / "frame.npz",
        rgb=np.zeros((40, 40, 3), dtype=np.uint8),
        depth=np.zeros((40, 40), dtype=np.float32),
    )
    (tmp_path / "frames.jsonl").write_text(
        meta.model_dump_json() + "\n", encoding="utf-8"
    )
    request = SameObjectQuery(t=0, a=ref("frame"), b=ref("frame", "b"))
    (tmp_path / "queries.jsonl").write_text(
        request.model_dump_json() + "\n", encoding="utf-8"
    )
    code = """
import sys
from pathlib import Path
class Deny:
    def find_spec(self, name, *_):
        if name.startswith(('spatialmem.data.synthetic', 'spatialmem.eval')):
            raise AssertionError(name)
sys.meta_path.insert(0, Deny())
from spatialmem.baselines.observations import SizePrior
from spatialmem.data.inputs import load_binary_inputs
from spatialmem.memory.model import MemoryRunner, Settings
root = Path(sys.argv[1])
original = Path.open
def checked(path, *args, **kwargs):
    assert 'private' not in path.parts, path
    return original(path, *args, **kwargs)
Path.open = checked
store, queries = load_binary_inputs(root)
runner = MemoryRunner(store, SizePrior(width_m=.7, height_m=.6, depth_m=.65), Settings())
assert runner.predict(queries[0]).answer is False
assert runner.inspect(queries[0]).latest_id == 'frame'
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True)
