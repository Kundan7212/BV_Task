"""Re-render the 4 saved calibration example PNGs with unclipped text."""

import json
import sys

import numpy as np

sys.path.insert(0, r"E:\BV_Task\outputs\xfeat_repro\accelerated_features")
import eval_xfeat_dev_v3 as m  # noqa: E402

res = json.loads((m.LOGS_DIR / "dev_v3_xfeat_results.json").read_text(encoding="utf-8"))
xfeat = m.XFeat()
for key, row in res["chosen_examples"].items():
    ep = m.DEV_ROOT / "inputs" / row["layout"] / row["episode"]
    priv = m.DEV_ROOT / "private" / row["layout"] / row["episode"]
    ors = {
        json.loads(line)["frame_id"]: {o["instance"]: o for o in json.loads(line)["objects"]}
        for line in (priv / "oracle_boxes.jsonl").read_text(encoding="utf-8").splitlines()
    }
    frs = {
        json.loads(line)["frame_id"]: json.loads(line)
        for line in (ep / "frames.jsonl").read_text(encoding="utf-8").splitlines()
    }
    f0, f1 = frs[row["fid0"]], frs[row["fid1"]]
    d0 = {b["det_id"]: b["xyxy"] for b in f0["boxes"]}
    d1 = {b["det_id"]: b["xyxy"] for b in f1["boxes"]}
    box0 = d0[ors[row["fid0"]][row["i0"]]["det_id"]]
    box1 = d1[ors[row["fid1"]][row["i1"]]["det_id"]]
    rgb0 = np.load(ep / "arrays" / f"{row['fid0']}.npz")["rgb"]
    rgb1 = np.load(ep / "arrays" / f"{row['fid1']}.npz")["rgb"]
    up0 = m.upscale_crop(m.crop_bgr_from_rgb(rgb0, box0), m.UPSCALE_LONG_SIDE)
    up1 = m.upscale_crop(m.crop_bgr_from_rgb(rgb1, box1), m.UPSCALE_LONG_SIDE)
    mk0, mk1 = xfeat.match_xfeat(up0, up1, top_k=4096)
    label_txt = "SAME BIN" if row["same"] == 1 else "LOOK-ALIKE"
    reg_txt = "Mark VISIBLE (both)" if "visible" in key else "Mark HIDDEN (both)"
    title = f"{label_txt}  |  {reg_txt}  (calibration split)"
    meta = (
        f"{row['episode']}  ev={row['event']}  {row['gap']}({row['gap_ms']}ms)  "
        f"{row['i0']}->{row['i1']}  mark_px=({row['mark_px0']},{row['mark_px1']})  "
        f"crop=({row['raw0_hw'][1]}x{row['raw0_hw'][0]},{row['raw1_hw'][1]}x{row['raw1_hw'][0]})"
    )
    score = (
        f"XFeat@160: {len(mk0)} matches  |  XFeat-pad32: {row['xfeat_pad_matches']}  |  "
        f"colour_dist: {row['color_dist']:.4f}  (glob: {row['color_global_dist']:.4f})"
    )
    m.save_example_image(
        m.EXAMPLES_DIR / f"{key}.png",
        title,
        meta,
        rgb0,
        box0,
        rgb1,
        box1,
        up0,
        up1,
        mk0,
        mk1,
        score,
    )
    print(f"OK {key}.png: up_matches={len(mk0)}")
