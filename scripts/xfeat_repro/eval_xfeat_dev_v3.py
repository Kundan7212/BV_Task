"""Evaluate XFeat (CPU) vs repo colour descriptor on v3 DEV bin crops across the gap.

Read-only access to E:\\BV_Task (dev split only, never test).
All outputs stay strictly inside E:\\BV_Task\\outputs\\xfeat_repro.
"""

from __future__ import annotations

import json
import math
import pathlib
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from math import ceil, floor

import cv2
import numpy as np
import torch

# Paths (read-only repo, write-only repro dir)
REPO = pathlib.Path(r"E:\BV_Task")
OUT_ROOT = REPO / "outputs" / "xfeat_repro"
DEV_ROOT = REPO / "datasets" / "benchmark-v3-dev"
DEV_MANIFEST = REPO / "configs" / "benchmark_v3" / "dev.json"
SIZE_PRIOR_PATH = REPO / "configs" / "benchmark_v3" / "size_prior.json"
XFEAT_DIR = OUT_ROOT / "accelerated_features"
LOGS_DIR = OUT_ROOT / "logs"
EXAMPLES_DIR = OUT_ROOT / "examples"

sys.path.insert(0, str(XFEAT_DIR))

from modules.xfeat import XFeat  # noqa: E402

# Constants matching src/spatialmem/eval/metadata.py & v2/oracle.py
LAYOUT_SPLIT_SEED = 27801
MIN_VISIBLE_PIXELS = 12
MIN_MARK_PIXELS = 12
SAMPLE_SEED = 20261224
BOOTSTRAP_REPS = 1000
BOOTSTRAP_SEED = 918273
UPSCALE_LONG_SIDE = 160  # Fixed a priori (not tuned on held-back rooms)


# --- Exact pure-NumPy port of spatialmem.baselines.observations & spatialmem.memory.appearance ---
@dataclass(frozen=True)
class SizePrior:
    width_m: float
    height_m: float
    depth_m: float


@dataclass(frozen=True)
class Appearance:
    chroma: np.ndarray
    cells: np.ndarray
    counts: np.ndarray


def _axis_centre(values: np.ndarray, eye: float, size: float) -> float:
    low, high = np.quantile(values, [0.04, 0.96])
    side = 1.0 if eye > (low + high) / 2 else -1.0
    edge = high if side > 0 else low
    face = values[np.abs(values - edge) <= 0.023]
    if face.size >= max(6, 0.23 * values.size):
        return float(np.median(face) - side * size / 2)
    return float((low + high) / 2)


def _centre(
    rgb: np.ndarray,
    depth: np.ndarray,
    k: dict[str, float],
    bounds: tuple[int, int, int, int],
    near: float,
    color: np.ndarray,
    transform: np.ndarray,
    prior: SizePrior,
) -> tuple[float, float, float] | None:
    left, top, right, bottom = bounds
    patch = depth[top:bottom, left:right]
    rgb_p = rgb[top:bottom, left:right].astype(np.float64)
    chroma = rgb_p / np.maximum(1, rgb_p.sum(axis=2, keepdims=True))
    target = color / max(1.0, float(color.sum()))
    foreground = (
        np.isfinite(patch)
        & (patch > 0)
        & (patch >= near - 0.24)
        & (patch <= near + 0.78)
        & (np.linalg.norm(chroma - target, axis=2) < 0.085)
    )
    rows, columns = np.nonzero(foreground)
    if rows.size < 10:
        return None
    z = patch[rows, columns]
    camera = np.column_stack(
        ((columns + left - k["cx"]) * z / k["fx"], (rows + top - k["cy"]) * z / k["fy"], z)
    )
    world = camera @ transform[:3, :3].T + transform[:3, 3]
    supported = world[(world[:, 1] > 0.035) & (world[:, 1] < prior.height_m + 0.15)]
    if len(supported) < 10:
        return None
    return (
        _axis_centre(supported[:, 0], float(transform[0, 3]), prior.width_m),
        prior.height_m / 2,
        _axis_centre(supported[:, 2], float(transform[2, 3]), prior.depth_m),
    )


def observe_box_appearance(
    rgb: np.ndarray,
    depth: np.ndarray,
    k: dict[str, float],
    pose: np.ndarray,
    xyxy: list[float],
    prior: SizePrior,
) -> Appearance | None:
    height, width = depth.shape
    x0, y0, x1, y1 = xyxy
    xpad, ypad = (x1 - x0) * 0.15, (y1 - y0) * 0.15
    left, right = max(0, floor(x0 + xpad)), min(width, ceil(x1 - xpad))
    top, bottom = max(0, floor(y0 + ypad)), min(height, ceil(y1 - ypad))
    if left >= right or top >= bottom:
        return None
    patch = depth[top:bottom, left:right]
    valid = np.isfinite(patch) & (patch > 0)
    if valid.sum() < 6:
        return None
    near = np.quantile(patch[valid], 0.30)
    foreground = valid & (np.abs(patch - near) <= 0.24)
    rows, columns = np.nonzero(foreground)
    if rows.size < 6:
        return None
    color = np.median(rgb[rows + top, columns + left], axis=0)
    bounds = (max(0, floor(x0)), max(0, floor(y0)), min(width, ceil(x1)), min(height, ceil(y1)))
    position = _centre(rgb, depth, k, bounds, float(near), color, pose, prior)
    if position is None:
        return None

    sizes = np.array([prior.width_m, prior.height_m, prior.depth_m])
    eye = pose[:3, 3]
    left, top, right, bottom = bounds
    patch = depth[top:bottom, left:right]
    rows, cols = np.nonzero(np.isfinite(patch) & (patch > 0))
    z = patch[rows, cols]
    world = (
        np.column_stack(((cols + left - k["cx"]) * z / k["fx"], (rows + top - k["cy"]) * z / k["fy"], z))
        @ pose[:3, :3].T
        + eye
    )
    local = (world - np.array(position)) / sizes
    rgb_px = rgb[rows + top, cols + left].astype(np.float64)
    chroma = rgb_px / np.maximum(1, rgb_px.sum(axis=1, keepdims=True))
    valid_px = (np.max(np.abs(local), axis=1) <= 0.70) & (world[:, 1] > 0.045)
    if np.count_nonzero(valid_px) < 6:
        return None
    local, chroma = local[valid_px], chroma[valid_px]
    signs = np.where(eye > np.array(position), 1, -1)
    axes = np.argmin(np.abs(local - signs * 0.5), axis=1)
    cells = np.zeros((6, 9, 3), dtype=np.float64)
    counts = np.zeros((6, 9), dtype=np.float64)
    for axis in range(3):
        on_face = axes == axis
        axes_in_plane = [i for i in range(3) if i != axis]
        uv = np.clip(((local[on_face][:, axes_in_plane] + 0.5) * 3).astype(int), 0, 2)
        indices = uv[:, 0] * 3 + uv[:, 1]
        face = 2 * axis + int(signs[axis] > 0)
        np.add.at(counts[face], indices, 1)
        np.add.at(cells[face], indices, chroma[on_face])
    return Appearance(np.median(chroma, axis=0), cells, counts)


def appearance_distance(a: Appearance, b: Appearance) -> tuple[float, float]:
    global_distance = float(np.linalg.norm(a.chroma - b.chroma))
    shared = (a.counts >= 3) & (b.counts >= 3)
    if np.count_nonzero(shared) < 2:
        return global_distance, global_distance
    left = a.cells[shared] / a.counts[shared, None]
    right = b.cells[shared] / b.counts[shared, None]
    spatial = np.linalg.norm(left - right, axis=1)
    combined = 0.55 * global_distance + 0.45 * float(np.quantile(spatial, 0.80))
    return combined, global_distance


# --- Mark visibility helper (pure dev RGB-D + oracle box/centre/size) ---
def face_mark_stats(
    rgb: np.ndarray,
    depth: np.ndarray,
    k: dict[str, float],
    pose: np.ndarray,
    obj: dict,
) -> tuple[int, int, int]:
    """Return (on_x_sign, on_x_pixels, mark_like_pixels_on_x_face)."""
    x0, y0, x1, y1 = obj["box"]
    patch_d = depth[y0:y1, x0:x1]
    patch_r = rgb[y0:y1, x0:x1].astype(np.float64)
    rr, cc = np.nonzero(np.isfinite(patch_d) & (patch_d > 0))
    if rr.size == 0:
        return 0, 0, 0
    z = patch_d[rr, cc]
    cam = np.column_stack(((cc + x0 - k["cx"]) * z / k["fx"], (rr + y0 - k["cy"]) * z / k["fy"], z))
    world = cam @ pose[:3, :3].T + pose[:3, 3]
    centre = np.array(obj["centre"])
    size = np.array(obj["size"])
    local = (world - centre) / size
    on_bin = np.max(np.abs(local), axis=1) <= 0.52
    if on_bin.sum() < 12:
        return 0, 0, 0
    bin_rgb = patch_r[rr[on_bin], cc[on_bin]]
    chroma = bin_rgb / np.maximum(1.0, bin_rgb.sum(axis=1, keepdims=True))
    med_c = np.median(chroma, axis=0)
    loc_b = local[on_bin]
    # Shift from [-0.5, 0.5] to [0, 1] to match v2/render.py mark bounds!
    pt_b = loc_b + 0.5
    sign = 1 if float(pose[0, 3]) > float(centre[0]) else -1
    on_x = (
        (np.abs(loc_b[:, 0] - sign * 0.5) < 0.04)
        & (pt_b[:, 1] >= 0.20)
        & (pt_b[:, 1] <= 0.82)
        & (pt_b[:, 2] >= 0.12)
        & (pt_b[:, 2] <= 0.84)
    )
    if on_x.sum() == 0:
        return sign, 0, 0
    # Compare against the bin's unmarked body chroma (median of all bin pixels)
    cdist = np.linalg.norm(chroma[on_x] - med_c, axis=1)
    # Mark is painted flat in a contrasting colour (yellow-green for a, blue for b).
    return sign, int(on_x.sum()), int((cdist > 0.12).sum())


# --- Metrics ---
def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Exact Mann-Whitney U with 0.5 credit for ties (vectorized via chunking if large)
    # Using sorted searchsorted for O((P+N) log N)
    neg_sorted = np.sort(neg)
    lt = np.searchsorted(neg_sorted, pos, side="left")
    le = np.searchsorted(neg_sorted, pos, side="right")
    wins = lt + 0.5 * (le - lt)
    return float(wins.sum() / (len(pos) * len(neg)))


def bootstrap_auc(
    rows: list[dict], score_key: str, reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED
) -> dict:
    if not rows:
        return {"auc": None, "ci95": None, "n_pos": 0, "n_neg": 0, "n_layouts": 0}
    labels = np.array([r["same"] for r in rows], dtype=np.int8)
    scores = np.array([r[score_key] for r in rows], dtype=np.float64)
    point = roc_auc(labels, scores)
    by_layout: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["layout"]].append(r)
    layouts = sorted(grouped.keys())
    for ly in layouts:
        gr = grouped[ly]
        by_layout[ly] = (
            np.array([r["same"] for r in gr], dtype=np.int8),
            np.array([r[score_key] for r in gr], dtype=np.float64),
        )
    rng = np.random.default_rng(seed)
    vals = []
    if len(layouts) >= 2 and point is not None:
        for _ in range(reps):
            picked = rng.integers(0, len(layouts), size=len(layouts))
            ls = np.concatenate([by_layout[layouts[i]][0] for i in picked])
            ss = np.concatenate([by_layout[layouts[i]][1] for i in picked])
            a = roc_auc(ls, ss)
            if a is not None:
                vals.append(a)
    ci = [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))] if vals else None
    return {
        "auc": None if point is None else round(point, 4),
        "ci95": None if ci is None else [round(ci[0], 4), round(ci[1], 4)],
        "n_pos": int((labels == 1).sum()),
        "n_neg": int((labels == 0).sum()),
        "n_layouts": len(layouts),
    }


def summarize_counts(vals: list[float | int]) -> dict:
    if not vals:
        return {}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(a)),
        "mean": round(float(a.mean()), 3),
        "std": round(float(a.std()), 3),
        "median": round(float(np.median(a)), 3),
        "p25": round(float(np.quantile(a, 0.25)), 3),
        "p75": round(float(np.quantile(a, 0.75)), 3),
        "p90": round(float(np.quantile(a, 0.90)), 3),
        "min": round(float(a.min()), 3),
        "max": round(float(a.max()), 3),
        "frac_zero": round(float((a == 0).mean()), 4),
    }


# --- Crop prep for XFeat ---
def crop_bgr_from_rgb(rgb: np.ndarray, xyxy: list[float]) -> np.ndarray:
    h, w, _ = rgb.shape
    x0, y0, x1, y1 = xyxy
    left, top = max(0, floor(x0)), max(0, floor(y0))
    right, bottom = min(w, ceil(x1)), min(h, ceil(y1))
    crop_rgb = rgb[top:bottom, left:right]
    return cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)


def pad_to_mult32(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    th = max(32, int(math.ceil(h / 32) * 32))
    tw = max(32, int(math.ceil(w / 32) * 32))
    if th == h and tw == w:
        return img
    top = (th - h) // 2
    bottom = th - h - top
    left = (tw - w) // 2
    right = tw - w - left
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_REPLICATE)


def upscale_crop(img: np.ndarray, long_side: int = UPSCALE_LONG_SIDE) -> np.ndarray:
    h, w = img.shape[:2]
    scale = long_side / max(h, w)
    nh = max(32, int(round(h * scale / 32) * 32))
    nw = max(32, int(round(w * scale / 32) * 32))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC)


def save_example_image(
    out_path: pathlib.Path,
    title: str,
    meta_line: str,
    frame0_rgb: np.ndarray,
    box0: list[float],
    frame1_rgb: np.ndarray,
    box1: list[float],
    crop0_up_bgr: np.ndarray,
    crop1_up_bgr: np.ndarray,
    mkpts0: np.ndarray,
    mkpts1: np.ndarray,
    score_line: str,
) -> None:
    # Draw full context frames (112x80 -> 336x240 nearest) with highlighted box
    def draw_ctx(rgb: np.ndarray, box: list[float], label: str) -> np.ndarray:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        up = cv2.resize(bgr, (336, 240), interpolation=cv2.INTER_NEAREST)
        x0, y0, x1, y1 = [int(round(v * 3)) for v in box]
        cv2.rectangle(up, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cv2.putText(up, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(up, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        return up

    ctx0 = draw_ctx(frame0_rgb, box0, "Visit 0 frame")
    ctx1 = draw_ctx(frame1_rgb, box1, "Visit 1 frame")

    # Side-by-side upscaled crops with XFeat match lines
    gap = 40
    # Display at 1.75x for crisp visibility
    disp_scale = 1.75
    d0 = cv2.resize(crop0_up_bgr, (0, 0), fx=disp_scale, fy=disp_scale, interpolation=cv2.INTER_NEAREST)
    d1 = cv2.resize(crop1_up_bgr, (0, 0), fx=disp_scale, fy=disp_scale, interpolation=cv2.INTER_NEAREST)
    dh = max(d0.shape[0], d1.shape[0])
    panel_w = ctx0.shape[1] + gap + ctx1.shape[1]
    canvas = np.full((72 + 240 + 24 + dh + 52, panel_w, 3), 24, dtype=np.uint8)

    # Header
    cv2.putText(canvas, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, meta_line, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (200, 210, 220), 1, cv2.LINE_AA)

    # Context frames
    y_ctx = 72
    canvas[y_ctx : y_ctx + 240, 0:336] = ctx0
    canvas[y_ctx : y_ctx + 240, 336 + gap : 336 + gap + 336] = ctx1

    # Crops centered in their half
    y_crop = y_ctx + 240 + 24
    x0_off = (336 - d0.shape[1]) // 2
    x1_off = 336 + gap + (336 - d1.shape[1]) // 2
    canvas[y_crop : y_crop + d0.shape[0], x0_off : x0_off + d0.shape[1]] = d0
    canvas[y_crop : y_crop + d1.shape[0], x1_off : x1_off + d1.shape[1]] = d1
    cv2.rectangle(canvas, (x0_off - 1, y_crop - 1), (x0_off + d0.shape[1], y_crop + d0.shape[0]), (140, 140, 140), 1)
    cv2.rectangle(canvas, (x1_off - 1, y_crop - 1), (x1_off + d1.shape[1], y_crop + d1.shape[0]), (140, 140, 140), 1)

    # Draw up to 40 matches cleanly
    n_m = len(mkpts0)
    step = max(1, n_m // 40) if n_m > 0 else 1
    rng_col = random.Random(7)
    for idx in range(0, n_m, step):
        p0 = (int(round(x0_off + mkpts0[idx, 0] * disp_scale)), int(round(y_crop + mkpts0[idx, 1] * disp_scale)))
        p1 = (int(round(x1_off + mkpts1[idx, 0] * disp_scale)), int(round(y_crop + mkpts1[idx, 1] * disp_scale)))
        col = (rng_col.randint(80, 255), rng_col.randint(150, 255), rng_col.randint(80, 255))
        cv2.line(canvas, p0, p1, col, 1, cv2.LINE_AA)
        cv2.circle(canvas, p0, 2, col, -1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 2, col, -1, cv2.LINE_AA)

    # Footer
    y_foot = y_crop + dh + 32
    cv2.putText(canvas, score_line, (12, y_foot), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (120, 240, 180), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def layout_split(rooms: list[str]) -> tuple[set[str], set[str]]:
    layouts = sorted(set(rooms))
    random.Random(LAYOUT_SPLIT_SEED).shuffle(layouts)
    half = len(layouts) // 2
    return set(layouts[:half]), set(layouts[half:])


def main() -> None:
    t_total0 = time.perf_counter()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load DEV manifest ONLY (never test!)
    manifest = json.loads(DEV_MANIFEST.read_text(encoding="utf-8"))
    assert manifest["split"] == "dev", "Refusing non-dev manifest!"
    rooms = [str(r["room_id"]) for r in manifest["rooms"]]
    cal_layouts, held_layouts = layout_split(rooms)
    prior_d = json.loads(SIZE_PRIOR_PATH.read_text(encoding="utf-8"))
    prior = SizePrior(prior_d["width_m"], prior_d["height_m"], prior_d["depth_m"])
    print(f"Loaded DEV manifest: {len(rooms)} layouts ({len(cal_layouts)} calibration, {len(held_layouts)} held-back)")
    print(f"Size prior: {prior}")

    # 2. Sample cross-gap pairs per episode across mark regimes
    rng = random.Random(SAMPLE_SEED)
    t_load0 = time.perf_counter()
    t_color_extract = 0.0

    pair_specs: list[dict] = []
    # Cache per-sighting data only for selected pairs
    ep_mark_margins = []
    crop_sizes = []
    n_under32 = 0
    n_total_sightings = 0
    n_episodes = 0

    for room in rooms:
        split_name = "calibration" if room in cal_layouts else "held-back"
        for ep_dir in sorted((DEV_ROOT / "inputs" / room).iterdir()):
            if not ep_dir.is_dir():
                continue
            n_episodes += 1
            priv_dir = DEV_ROOT / "private" / room / ep_dir.name
            event = json.loads((priv_dir / "event.json").read_text(encoding="utf-8"))
            frames = sorted(
                (json.loads(line) for line in (ep_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()),
                key=lambda f: (f["timestamp"], f["frame_id"]),
            )
            oracles = {
                json.loads(line)["frame_id"]: {o["instance"]: o for o in json.loads(line)["objects"]}
                for line in (priv_dir / "oracle_boxes.jsonl").read_text(encoding="utf-8").splitlines()
            }
            visit_order = []
            for f in frames:
                if f["visit_id"] not in visit_order:
                    visit_order.append(f["visit_id"])
            if len(visit_order) < 2:
                continue

            # Gather sightings of a & b in both visits
            ep_sightings: list[dict] = []
            side_rates = {1: [], -1: []}
            frame_arrays = {}

            for f in frames:
                fid = f["frame_id"]
                vidx = visit_order.index(f["visit_id"])
                if vidx > 1:
                    continue
                objs = oracles[fid]
                det_map = {b["det_id"]: b for b in f["boxes"]}
                has_ab = any(k in objs and objs[k]["det_id"] in det_map and objs[k]["visible_pixels"] >= MIN_VISIBLE_PIXELS for k in ("a", "b"))
                if not has_ab:
                    continue
                npz = np.load(ep_dir / "arrays" / f"{fid}.npz")
                rgb, depth = npz["rgb"], npz["depth"]
                pose = np.asarray(f["camera_to_world"], dtype=np.float64)
                k = f["intrinsics"]
                frame_arrays[fid] = (rgb, depth, pose, k, f["timestamp"])
                for key in ("a", "b"):
                    if key not in objs:
                        continue
                    o = objs[key]
                    did = o["det_id"]
                    if did not in det_map or o["visible_pixels"] < MIN_VISIBLE_PIXELS:
                        continue
                    xyxy = det_map[did]["xyxy"]
                    sign, on_x_px, mark_px = face_mark_stats(rgb, depth, k, pose, o)
                    if sign in (1, -1) and on_x_px >= 10:
                        side_rates[sign].append(mark_px / on_x_px)
                    tc0 = time.perf_counter()
                    app = observe_box_appearance(rgb, depth, k, pose, xyxy, prior)
                    t_color_extract += time.perf_counter() - tc0
                    if app is None:
                        continue
                    cw = ceil(xyxy[2]) - floor(xyxy[0])
                    ch = ceil(xyxy[3]) - floor(xyxy[1])
                    crop_sizes.append((cw, ch))
                    n_total_sightings += 1
                    if cw < 32 or ch < 32:
                        n_under32 += 1
                    ep_sightings.append(
                        {
                            "visit": vidx,
                            "fid": fid,
                            "t": f["timestamp"],
                            "instance": key,
                            "det_id": did,
                            "xyxy": xyxy,
                            "sign": sign,
                            "on_x_px": on_x_px,
                            "mark_px": mark_px,
                            "app": app,
                        }
                    )

            # Determine episode's shared mark_on_positive_x from mean outlier rate on +x vs -x face
            r_pos = float(np.mean(side_rates[1])) if side_rates[1] else 0.0
            r_neg = float(np.mean(side_rates[-1])) if side_rates[-1] else 0.0
            if abs(r_pos - r_neg) < 0.05:
                continue  # skip ambiguous mark-side episode
            mark_on_pos = r_pos > r_neg
            ep_mark_margins.append(abs(r_pos - r_neg))

            # Tag each sighting as visible (on mark side & >=12 mark-like px), hidden (opposite side), or skip grazing
            by_visit_frame: dict[tuple[int, str], dict[str, dict]] = defaultdict(dict)
            for s in ep_sightings:
                on_mark_side = (s["sign"] == 1) == mark_on_pos
                if on_mark_side and s["mark_px"] >= MIN_MARK_PIXELS:
                    s["mark_state"] = "visible"
                elif not on_mark_side:
                    s["mark_state"] = "hidden"
                else:
                    s["mark_state"] = "grazing"
                if s["mark_state"] in ("visible", "hidden"):
                    by_visit_frame[(s["visit"], s["fid"])][s["instance"]] = s

            # Keep frames where both a & b are present with the same mark state
            v0_vis, v0_hid, v1_vis, v1_hid = [], [], [], []
            for (vidx, fid), d_ab in by_visit_frame.items():
                if not ("a" in d_ab and "b" in d_ab):
                    continue
                st_a, st_b = d_ab["a"]["mark_state"], d_ab["b"]["mark_state"]
                if st_a == st_b == "visible":
                    (v0_vis if vidx == 0 else v1_vis).append((fid, d_ab))
                elif st_a == st_b == "hidden":
                    (v0_hid if vidx == 0 else v1_hid).append((fid, d_ab))

            # Sample 1 (f0, f1) pair per regime (both_visible, one_hidden, both_hidden)
            regimes = [
                ("both_visible", v0_vis, v1_vis),
                ("both_hidden", v0_hid, v1_hid),
                ("one_hidden", v0_vis, v1_hid),
                ("one_hidden_rev", v0_hid, v1_vis),
            ]
            one_hidden_candidates = []
            for reg_name, list0, list1 in regimes:
                if not list0 or not list1:
                    continue
                pick = (rng.choice(list0), rng.choice(list1))
                if reg_name in ("one_hidden", "one_hidden_rev"):
                    one_hidden_candidates.append(pick)
                else:
                    (fid0, d0), (fid1, d1) = pick
                    for i0, i1 in (("a", "a"), ("b", "b"), ("a", "b"), ("b", "a")):
                        pair_specs.append(
                            {
                                "layout": room,
                                "split": split_name,
                                "episode": ep_dir.name,
                                "event": event["event"],
                                "gap": event["gap"],
                                "regime": reg_name,
                                "same": int(i0 == i1),
                                "i0": i0,
                                "i1": i1,
                                "fid0": fid0,
                                "fid1": fid1,
                                "t0": frame_arrays[fid0][4],
                                "t1": frame_arrays[fid1][4],
                                "s0": d0[i0],
                                "s1": d1[i1],
                                "array_path0": str(ep_dir / "arrays" / f"{fid0}.npz"),
                                "array_path1": str(ep_dir / "arrays" / f"{fid1}.npz"),
                            }
                        )
            if one_hidden_candidates:
                (fid0, d0), (fid1, d1) = rng.choice(one_hidden_candidates)
                for i0, i1 in (("a", "a"), ("b", "b"), ("a", "b"), ("b", "a")):
                    pair_specs.append(
                        {
                            "layout": room,
                            "split": split_name,
                            "episode": ep_dir.name,
                            "event": event["event"],
                            "gap": event["gap"],
                            "regime": "one_hidden",
                            "same": int(i0 == i1),
                            "i0": i0,
                            "i1": i1,
                            "fid0": fid0,
                            "fid1": fid1,
                            "t0": frame_arrays[fid0][4],
                            "t1": frame_arrays[fid1][4],
                            "s0": d0[i0],
                            "s1": d1[i1],
                            "array_path0": str(ep_dir / "arrays" / f"{fid0}.npz"),
                            "array_path1": str(ep_dir / "arrays" / f"{fid1}.npz"),
                        }
                    )

    t_load_s = time.perf_counter() - t_load0
    print(
        f"Episodes scanned: {n_episodes} | Valid a/b sightings: {n_total_sightings} "
        f"| Crops <32px on >=1 side: {n_under32} ({100*n_under32/max(1,n_total_sightings):.1f}%)"
    )
    cs_arr = np.array(crop_sizes)
    print(f"Crop WxH median: {np.median(cs_arr[:,0]):.1f}x{np.median(cs_arr[:,1]):.1f}, min: {cs_arr[:,0].min()}x{cs_arr[:,1].min()}, max: {cs_arr[:,0].max()}x{cs_arr[:,1].max()}")
    print(f"Episode mark-side margin median: {np.median(ep_mark_margins):.3f}, min: {np.min(ep_mark_margins):.3f} (n={len(ep_mark_margins)})")
    print(f"Total cross-gap pairs sampled: {len(pair_specs)} (load + mark check + colour extract: {t_load_s:.2f}s; colour extract alone: {t_color_extract:.2f}s)")

    # 3. Evaluate Colour Descriptor AND XFeat (native pad-to-32 + upscaled 160px) on EXACT same pairs
    print("\nLoading XFeat (CPU)...")
    torch.set_num_threads(4)
    xfeat = XFeat()
    print(f"XFeat device: {xfeat.dev}")

    # Cache loaded RGB frames briefly for speed
    rgb_cache: dict[str, np.ndarray] = {}

    def get_rgb(path: str) -> np.ndarray:
        if path not in rgb_cache:
            rgb_cache[path] = np.load(path)["rgb"]
        return rgb_cache[path]

    t_color_match = 0.0
    t_xfeat_pad = 0.0
    t_xfeat_up = 0.0
    # Cache per (fid, det_id) crops to avoid double-computing? No — time match_xfeat fairly per pair!
    results_rows: list[dict] = []
    # Also remember candidate examples from CALIBRATION split only
    ex_candidates: dict[str, list[tuple]] = defaultdict(list)

    t_eval0 = time.perf_counter()
    for idx, spec in enumerate(pair_specs):
        s0, s1 = spec["s0"], spec["s1"]
        # Colour descriptor (exact repo formula)
        tc0 = time.perf_counter()
        cdist_comb, cdist_glob = appearance_distance(s0["app"], s1["app"])
        t_color_match += time.perf_counter() - tc0

        rgb0 = get_rgb(spec["array_path0"])
        rgb1 = get_rgb(spec["array_path1"])
        raw0 = crop_bgr_from_rgb(rgb0, s0["xyxy"])
        raw1 = crop_bgr_from_rgb(rgb1, s1["xyxy"])
        native_too_small = min(raw0.shape[:2]) < 32 or min(raw1.shape[:2]) < 32

        # XFeat native padded to mult of 32 (so unmodified preprocess_tensor won't raise ZeroDivisionError)
        pad0 = pad_to_mult32(raw0)
        pad1 = pad_to_mult32(raw1)
        tp0 = time.perf_counter()
        mk0_p, mk1_p = xfeat.match_xfeat(pad0, pad1, top_k=4096)
        t_xfeat_pad += time.perf_counter() - tp0

        # XFeat upscaled to long_side=160 (aspect-preserving, mult of 32)
        up0 = upscale_crop(raw0, UPSCALE_LONG_SIDE)
        up1 = upscale_crop(raw1, UPSCALE_LONG_SIDE)
        tu0 = time.perf_counter()
        mk0_u, mk1_u = xfeat.match_xfeat(up0, up1, top_k=4096)
        t_xfeat_up += time.perf_counter() - tu0

        row = {
            "layout": spec["layout"],
            "split": spec["split"],
            "episode": spec["episode"],
            "event": spec["event"],
            "gap": spec["gap"],
            "regime": spec["regime"],
            "same": spec["same"],
            "i0": spec["i0"],
            "i1": spec["i1"],
            "fid0": spec["fid0"],
            "fid1": spec["fid1"],
            "t0": spec["t0"],
            "t1": spec["t1"],
            "gap_ms": spec["t1"] - spec["t0"],
            "mark_px0": s0["mark_px"],
            "mark_px1": s1["mark_px"],
            "raw0_hw": [int(raw0.shape[0]), int(raw0.shape[1])],
            "raw1_hw": [int(raw1.shape[0]), int(raw1.shape[1])],
            "up0_hw": [int(up0.shape[0]), int(up0.shape[1])],
            "up1_hw": [int(up1.shape[0]), int(up1.shape[1])],
            "native_under32": native_too_small,
            "xfeat_pad_matches": int(len(mk0_p)),
            "xfeat_up_matches": int(len(mk0_u)),
            "color_dist": round(cdist_comb, 6),
            "color_global_dist": round(cdist_glob, 6),
            "color_sim": round(-cdist_comb, 6),
            "color_global_sim": round(-cdist_glob, 6),
        }
        results_rows.append(row)

        # Save candidate example refs strictly from calibration split
        if spec["split"] == "calibration":
            key = None
            if spec["regime"] == "both_visible" and spec["same"] == 1:
                key = "ex1_same_mark_visible"
            elif spec["regime"] == "both_visible" and spec["same"] == 0:
                key = "ex2_lookalike_mark_visible"
            elif spec["regime"] == "both_hidden" and spec["same"] == 1:
                key = "ex3_same_mark_hidden"
            elif spec["regime"] == "both_hidden" and spec["same"] == 0:
                key = "ex4_lookalike_mark_hidden"
            if key is not None:
                ex_candidates[key].append((row, spec["array_path0"], spec["array_path1"], s0["xyxy"], s1["xyxy"], up0, up1, mk0_u, mk1_u))

        if (idx + 1) % 400 == 0 or (idx + 1) == len(pair_specs):
            el = time.perf_counter() - t_eval0
            print(f"  [{idx+1}/{len(pair_specs)}] elapsed={el:.1f}s (pad={t_xfeat_pad:.1f}s, up={t_xfeat_up:.1f}s, color_dist={t_color_match:.3f}s)")

    # 4. Save 4 median-representative example images (from calibration split ONLY)
    chosen_examples = {}
    for key in (
        "ex1_same_mark_visible",
        "ex2_lookalike_mark_visible",
        "ex3_same_mark_hidden",
        "ex4_lookalike_mark_hidden",
    ):
        cands = ex_candidates[key]
        if not cands:
            print(f"WARNING: no candidates for {key}")
            continue
        cands_sorted = sorted(cands, key=lambda c: c[0]["xfeat_up_matches"])
        row, p0, p1, box0, box1, up0, up1, mk0_u, mk1_u = cands_sorted[len(cands_sorted) // 2]
        label_txt = "SAME BIN" if row["same"] == 1 else "LOOK-ALIKE"
        reg_txt = "Mark VISIBLE (both)" if "visible" in key else "Mark HIDDEN (both)"
        title = f"{label_txt}  |  {reg_txt}  (calibration split)"
        meta = f"{row['episode']}  event={row['event']}  gap={row['gap']} ({row['gap_ms']} ms)  {row['i0']}->{row['i1']}  mark_px=({row['mark_px0']},{row['mark_px1']})  crop=({row['raw0_hw'][1]}x{row['raw0_hw'][0]}, {row['raw1_hw'][1]}x{row['raw1_hw'][0]})"
        score = f"XFeat@160 matches: {row['xfeat_up_matches']}  |  XFeat-pad32: {row['xfeat_pad_matches']}  |  colour_dist: {row['color_dist']:.4f}  (global: {row['color_global_dist']:.4f})"
        out_png = EXAMPLES_DIR / f"{key}.png"
        save_example_image(out_png, title, meta, get_rgb(p0), box0, get_rgb(p1), box1, up0, up1, mk0_u, mk1_u, score)
        chosen_examples[key] = row
        print(f"Saved example: {out_png.name} (up_matches={row['xfeat_up_matches']}, pad={row['xfeat_pad_matches']}, cdist={row['color_dist']:.4f})")

    # 5. Aggregate match counts & AUCs across regimes, gaps, and cal vs held-back
    def subset_report(sub: list[dict]) -> dict:
        same_r = [r for r in sub if r["same"] == 1]
        diff_r = [r for r in sub if r["same"] == 0]
        return {
            "n_pairs": len(sub),
            "n_same": len(same_r),
            "n_lookalike": len(diff_r),
            "xfeat_pad_auc": bootstrap_auc(sub, "xfeat_pad_matches"),
            "xfeat_up_auc": bootstrap_auc(sub, "xfeat_up_matches"),
            "color_combined_auc": bootstrap_auc(sub, "color_sim"),
            "color_global_auc": bootstrap_auc(sub, "color_global_sim"),
            "xfeat_pad_counts": {
                "same": summarize_counts([r["xfeat_pad_matches"] for r in same_r]),
                "lookalike": summarize_counts([r["xfeat_pad_matches"] for r in diff_r]),
            },
            "xfeat_up_counts": {
                "same": summarize_counts([r["xfeat_up_matches"] for r in same_r]),
                "lookalike": summarize_counts([r["xfeat_up_matches"] for r in diff_r]),
            },
            "color_dist_stats": {
                "same": summarize_counts([r["color_dist"] for r in same_r]),
                "lookalike": summarize_counts([r["color_dist"] for r in diff_r]),
            },
            "color_global_dist_stats": {
                "same": summarize_counts([r["color_global_dist"] for r in same_r]),
                "lookalike": summarize_counts([r["color_global_dist"] for r in diff_r]),
            },
        }

    subsets = {
        "all_dev": results_rows,
        "mark_both_visible": [r for r in results_rows if r["regime"] == "both_visible"],
        "mark_one_hidden": [r for r in results_rows if r["regime"] == "one_hidden"],
        "mark_both_hidden": [r for r in results_rows if r["regime"] == "both_hidden"],
        "mark_any_hidden": [r for r in results_rows if r["regime"] != "both_visible"],
        "gap_short_both_visible": [r for r in results_rows if r["gap"] == "short" and r["regime"] == "both_visible"],
        "gap_long_both_visible": [r for r in results_rows if r["gap"] == "long" and r["regime"] == "both_visible"],
        "gap_short_both_hidden": [r for r in results_rows if r["gap"] == "short" and r["regime"] == "both_hidden"],
        "gap_long_both_hidden": [r for r in results_rows if r["gap"] == "long" and r["regime"] == "both_hidden"],
        "calibration_all": [r for r in results_rows if r["split"] == "calibration"],
        "calibration_both_visible": [r for r in results_rows if r["split"] == "calibration" and r["regime"] == "both_visible"],
        "calibration_both_hidden": [r for r in results_rows if r["split"] == "calibration" and r["regime"] == "both_hidden"],
        "held_back_all": [r for r in results_rows if r["split"] == "held-back"],
        "held_back_both_visible": [r for r in results_rows if r["split"] == "held-back" and r["regime"] == "both_visible"],
        "held_back_both_hidden": [r for r in results_rows if r["split"] == "held-back" and r["regime"] == "both_hidden"],
    }

    summary = {
        "dataset": str(DEV_ROOT),
        "split": "dev_only_never_test",
        "xfeat_commit": "e92685f57f8318b18725c5c8c0bd28c7fe188d9a",
        "device": str(xfeat.dev),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "opencv_version": cv2.__version__,
        "upscale_long_side": UPSCALE_LONG_SIDE,
        "sample_seed": SAMPLE_SEED,
        "n_episodes_scanned": n_episodes,
        "n_valid_sightings": n_total_sightings,
        "n_crops_under_32px": n_under32,
        "frac_crops_under_32px": round(n_under32 / max(1, n_total_sightings), 4),
        "crop_size_median_wh": [float(np.median(cs_arr[:, 0])), float(np.median(cs_arr[:, 1]))],
        "crop_size_min_wh": [int(cs_arr[:, 0].min()), int(cs_arr[:, 1].min())],
        "crop_size_max_wh": [int(cs_arr[:, 0].max()), int(cs_arr[:, 1].max())],
        "ep_mark_side_margin_median": round(float(np.median(ep_mark_margins)), 4),
        "ep_mark_side_margin_min": round(float(np.min(ep_mark_margins)), 4),
        "timing_sec": {
            "total_script_s": round(time.perf_counter() - t_total0, 3),
            "load_and_color_extract_s": round(t_load_s, 3),
            "color_extract_only_s": round(t_color_extract, 3),
            "color_distance_pairs_s": round(t_color_match, 4),
            "xfeat_pad32_pairs_s": round(t_xfeat_pad, 3),
            "xfeat_upscaled160_pairs_s": round(t_xfeat_up, 3),
            "xfeat_pad32_ms_per_pair": round(1000 * t_xfeat_pad / max(1, len(results_rows)), 2),
            "xfeat_upscaled160_ms_per_pair": round(1000 * t_xfeat_up / max(1, len(results_rows)), 2),
            "color_extract_ms_per_sighting": round(1000 * t_color_extract / max(1, n_total_sightings), 3),
            "color_distance_ms_per_pair": round(1000 * t_color_match / max(1, len(results_rows)), 4),
        },
        "subsets": {name: subset_report(sub) for name, sub in subsets.items()},
        "chosen_examples": chosen_examples,
    }

    (LOGS_DIR / "dev_v3_xfeat_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (LOGS_DIR / "dev_v3_xfeat_pairs.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in results_rows:
            f.write(json.dumps(r) + "\n")

    print("\n=== SUMMARY TABLE (ROC AUC: same bin vs look-alike) ===")
    for name in (
        "all_dev",
        "mark_both_visible",
        "mark_one_hidden",
        "mark_both_hidden",
        "mark_any_hidden",
        "calibration_both_visible",
        "held_back_both_visible",
        "calibration_both_hidden",
        "held_back_both_hidden",
    ):
        s = summary["subsets"][name]
        print(
            f"{name:26s} n={s['n_pairs']:4d} | "
            f"XFeat-pad={s['xfeat_pad_auc']['auc']} | "
            f"XFeat@160={s['xfeat_up_auc']['auc']} | "
            f"Colour(3x3)={s['color_combined_auc']['auc']} | "
            f"Colour(glob)={s['color_global_auc']['auc']}"
        )

    print("\n=== TIMING ===")
    print(json.dumps(summary["timing_sec"], indent=2))
    print(f"\nSaved results to {LOGS_DIR / 'dev_v3_xfeat_results.json'}")


if __name__ == "__main__":
    main()
