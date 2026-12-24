"""Read-only probe of v3 dev episode structure, crop sizes, and mark visibility."""

import json
import pathlib
import sys

import numpy as np

# Check whether repo's BV_Task venv or .venv311 has pydantic
REPO = pathlib.Path(r"E:\BV_Task")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(pathlib.Path(r"E:\BV_Task\outputs\xfeat_repro\accelerated_features")))

DEV_ROOT = REPO / "datasets" / "benchmark-v3-dev"
DEV_MANIFEST = REPO / "configs" / "benchmark_v3" / "dev.json"
# NOTE: Never open test.json or any test dataset!

manifest = json.loads(DEV_MANIFEST.read_text(encoding="utf-8"))
assert manifest["split"] == "dev"
rooms = [r["room_id"] for r in manifest["rooms"]]
print(f"Dev rooms: {len(rooms)} ({rooms[0]}..{rooms[-1]})")

# Check XFeat preprocess behavior on tiny crops
from modules.xfeat import XFeat  # noqa: E402

xfeat = XFeat()
for sz in (16, 20, 24, 32, 64, 160, 224):
    import torch
    t = torch.rand(1, 3, sz, sz)
    try:
        p, rh, rw = xfeat.preprocess_tensor(t)
        print(f"  XFeat preprocess {sz}x{sz} -> {tuple(p.shape)} (rh={rh:.3f}, rw={rw:.3f})")
    except Exception as e:
        print(f"  XFeat preprocess {sz}x{sz} -> ERROR: {type(e).__name__}: {e}")

# Inspect first episode frames & mark detection heuristic on RGB/depth
ep_dir = sorted((DEV_ROOT / "inputs" / "v3dev-00").iterdir())[0]
priv_dir = DEV_ROOT / "private" / "v3dev-00" / ep_dir.name
frames = [json.loads(line) for line in (ep_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
oracles = {json.loads(line)["frame_id"]: json.loads(line)["objects"] for line in (priv_dir / "oracle_boxes.jsonl").read_text(encoding="utf-8").splitlines()}
event = json.loads((priv_dir / "event.json").read_text(encoding="utf-8"))
print(f"\nSample episode: {ep_dir.name} event={event}")
visits = []
for f in frames:
    if f["visit_id"] not in visits:
        visits.append(f["visit_id"])

# Compute RGB mark signature per object using local pixel chroma vs bin body
for i, f in enumerate(frames):
    npz = np.load(ep_dir / "arrays" / f"{f['frame_id']}.npz")
    rgb, depth = npz["rgb"], npz["depth"]
    eye_x = f["camera_to_world"][0][3]
    objs = {o["instance"]: o for o in oracles[f["frame_id"]]}
    parts = []
    for k in ("a", "b"):
        if k not in objs:
            continue
        o = objs[k]
        x0, y0, x1, y1 = o["box"]
        cx, cy, cz = o["centre"]
        sx, sy, sz_m = o["size"]
        # Use depth-reprojected pixels inside box that lie on the bin
        fx, fy, px, py = f["intrinsics"]["fx"], f["intrinsics"]["fy"], f["intrinsics"]["cx"], f["intrinsics"]["cy"]
        patch_d = depth[y0:y1, x0:x1]
        patch_r = rgb[y0:y1, x0:x1].astype(np.float64)
        rr, cc = np.nonzero(np.isfinite(patch_d) & (patch_d > 0))
        z = patch_d[rr, cc]
        pose = np.asarray(f["camera_to_world"])
        cam = np.column_stack(((cc + x0 - px) * z / fx, (rr + y0 - py) * z / fy, z))
        world = cam @ pose[:3, :3].T + pose[:3, 3]
        local = (world - np.array([cx, cy, cz])) / np.array([sx, sy, sz_m])
        on_bin = np.max(np.abs(local), axis=1) <= 0.52
        on_x = on_bin & (np.abs(np.abs(local[:, 0]) - 0.5) < 0.04)
        bin_rgb = patch_r[rr[on_bin], cc[on_bin]]
        med = np.median(bin_rgb, axis=0) if len(bin_rgb) else np.zeros(3)
        chroma = bin_rgb / np.maximum(1.0, bin_rgb.sum(axis=1, keepdims=True))
        med_c = np.median(chroma, axis=0) if len(chroma) else np.zeros(3)
        cdist = np.linalg.norm(chroma - med_c, axis=1) if len(chroma) else np.zeros(0)
        mark_px = int((cdist > 0.12).sum())
        parts.append(f"{k}: {x1-x0}x{y1-y0} vis={o['visible_pixels']} onx={int(on_x.sum())} markpx={mark_px} dx={eye_x-cx:+.2f}")
    print(f"  f{i:02d} v{visits.index(f['visit_id'])} t={f['timestamp']:5d} | " + " || ".join(parts))

# Test pure-geometry check across all 512 dev episodes: check mark_px distribution!
all_markpx = []
for room in rooms[:4]:
    for ep in sorted((DEV_ROOT / "inputs" / room).iterdir()):
        pr = DEV_ROOT / "private" / room / ep.name
        frs = [json.loads(line) for line in (ep / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
        ors = {json.loads(line)["frame_id"]: json.loads(line)["objects"] for line in (pr / "oracle_boxes.jsonl").read_text(encoding="utf-8").splitlines()}
        for f in frs:
            npz = np.load(ep / "arrays" / f"{f['frame_id']}.npz")
            rgb, depth = npz["rgb"], npz["depth"]
            pose = np.asarray(f["camera_to_world"])
            fx, fy, px, py = f["intrinsics"]["fx"], f["intrinsics"]["fy"], f["intrinsics"]["cx"], f["intrinsics"]["cy"]
            for o in ors[f["frame_id"]]:
                if o["instance"] not in ("a", "b"):
                    continue
                x0, y0, x1, y1 = o["box"]
                patch_d = depth[y0:y1, x0:x1]
                patch_r = rgb[y0:y1, x0:x1].astype(np.float64)
                rr, cc = np.nonzero(np.isfinite(patch_d) & (patch_d > 0))
                z = patch_d[rr, cc]
                cam = np.column_stack(((cc + x0 - px) * z / fx, (rr + y0 - py) * z / fy, z))
                world = cam @ pose[:3, :3].T + pose[:3, 3]
                local = (world - np.array(o["centre"])) / np.array(o["size"])
                on_bin = np.max(np.abs(local), axis=1) <= 0.52
                if on_bin.sum() < 12:
                    continue
                bin_rgb = patch_r[rr[on_bin], cc[on_bin]]
                chroma = bin_rgb / np.maximum(1.0, bin_rgb.sum(axis=1, keepdims=True))
                med_c = np.median(chroma, axis=0)
                cdist = np.linalg.norm(chroma - med_c, axis=1)
                mark_px = int((cdist > 0.12).sum())
                all_markpx.append(mark_px)

arr = np.array(all_markpx)
print("\nChroma-outlier pixel counts across 4 dev rooms (a,b):")
for lo, hi in [(0, 0), (1, 3), (4, 8), (9, 11), (12, 19), (20, 39), (40, 200)]:
    print(f"  [{lo:3d}..{hi:3d}]: {int(((arr >= lo) & (arr <= hi)).sum())}")
print(f"Total sightings: {len(arr)}")

# Test importing appearance.py dependencies
try:
    import pydantic
    print("\npydantic available:", pydantic.__version__)
except ImportError as e:
    print("\npydantic NOT in .venv311:", e)
