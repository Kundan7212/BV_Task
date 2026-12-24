"""Detailed breakdown of saved dev_v3_xfeat_results.json and dev_v3_xfeat_pairs.jsonl."""

import json
import pathlib

import numpy as np

LOGS = pathlib.Path(r"E:\BV_Task\outputs\xfeat_repro\logs")
res = json.loads((LOGS / "dev_v3_xfeat_results.json").read_text(encoding="utf-8"))
rows = [json.loads(line) for line in (LOGS / "dev_v3_xfeat_pairs.jsonl").read_text(encoding="utf-8").splitlines()]


def auc(sub, k):
    pos = np.array([r[k] for r in sub if r["same"] == 1], dtype=np.float64)
    neg = np.array([r[k] for r in sub if r["same"] == 0], dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return None
    ns = np.sort(neg)
    lt = np.searchsorted(ns, pos, side="left")
    le = np.searchsorted(ns, pos, side="right")
    return float((lt + 0.5 * (le - lt)).sum() / (len(pos) * len(neg)))


print("=== CROP & MARK DIAGNOSTICS ===")
print("episodes_scanned:", res["n_episodes_scanned"])
print("valid_sightings:", res["n_valid_sightings"])
print("crops_under_32px:", res["n_crops_under_32px"], f"({res['frac_crops_under_32px']*100:.2f}%)")
print("crop_size_median_wh:", res["crop_size_median_wh"])
print("crop_size_min_wh:", res["crop_size_min_wh"], "max_wh:", res["crop_size_max_wh"])
print("ep_mark_side_margin median/min:", res["ep_mark_side_margin_median"], "/", res["ep_mark_side_margin_min"])
print("timing_sec:", json.dumps(res["timing_sec"], indent=2))

print("\n=== MAIN SUBSETS (AUC + 95% layout-bootstrap CI) ===")
for name, s in res["subsets"].items():
    print(f"\n[{name}] n={s['n_pairs']} (same={s['n_same']}, look={s['n_lookalike']})")
    for label, key in [
        ("XFeat-pad32", "xfeat_pad_auc"),
        ("XFeat@160  ", "xfeat_up_auc"),
        ("Colour(3x3)", "color_combined_auc"),
        ("Colour(glb)", "color_global_auc"),
    ]:
        a = s[key]
        print(f"  {label}: AUC={a['auc']}  95% CI={a['ci95']}")
    for label, key in [
        ("XFeat-pad32 cnt", "xfeat_pad_counts"),
        ("XFeat@160   cnt", "xfeat_up_counts"),
        ("Colour(3x3) dst", "color_dist_stats"),
        ("Colour(glb) dst", "color_global_dist_stats"),
    ]:
        sm, lk = s[key]["same"], s[key]["lookalike"]
        print(
            f"  {label}: same mean={sm['mean']} med={sm['median']} [p25={sm['p25']}, p75={sm['p75']}, p90={sm['p90']}, max={sm['max']}, zero={sm['frac_zero']}]"
            f" | look mean={lk['mean']} med={lk['median']} [p25={lk['p25']}, p75={lk['p75']}, p90={lk['p90']}, max={lk['max']}, zero={lk['frac_zero']}]"
        )

print("\n=== CRITICAL CONFOUND CHECK: EVENT BREAKDOWN (stay vs swap vs move) ===")
for reg in ("both_visible", "one_hidden", "both_hidden"):
    print(f"\n--- regime={reg} ---")
    for ev in ("stay", "swap", "move", "add", "occlude", "miss", "replace"):
        sub = [r for r in rows if r["regime"] == reg and r["event"] == ev]
        if not sub:
            continue
        print(
            f"  {ev:8s} n={len(sub):4d} | "
            f"XFeat-pad={auc(sub, 'xfeat_pad_matches'):.4f} | "
            f"XFeat@160={auc(sub, 'xfeat_up_matches'):.4f} | "
            f"Col(3x3)={auc(sub, 'color_sim'):.4f} | "
            f"Col(glb)={auc(sub, 'color_global_sim'):.4f}"
        )

print("\n=== SAME-SIDE vs OPPOSITE-SIDE VIEW CHECK (mark_both_hidden) ===")
# Check if XFeat@160 correlates with matching spatial position/perspective (swap=opposite, stay=same)
for reg in ("both_hidden", "both_visible"):
    st = [r for r in rows if r["regime"] == reg and r["event"] == "stay"]
    sw = [r for r in rows if r["regime"] == reg and r["event"] == "swap"]
    st_s = np.mean([r["xfeat_up_matches"] for r in st if r["same"] == 1])
    st_l = np.mean([r["xfeat_up_matches"] for r in st if r["same"] == 0])
    sw_s = np.mean([r["xfeat_up_matches"] for r in sw if r["same"] == 1])
    sw_l = np.mean([r["xfeat_up_matches"] for r in sw if r["same"] == 0])
    print(f"  {reg:12s}: stay mean matches (same={st_s:.1f}, look={st_l:.1f}) | swap mean matches (same={sw_s:.1f}, look={sw_l:.1f})")
    st_sc = np.mean([r["color_dist"] for r in st if r["same"] == 1])
    st_lc = np.mean([r["color_dist"] for r in st if r["same"] == 0])
    sw_sc = np.mean([r["color_dist"] for r in sw if r["same"] == 1])
    sw_lc = np.mean([r["color_dist"] for r in sw if r["same"] == 0])
    print(f"  {reg:12s}: stay mean cdist   (same={st_sc:.4f}, look={st_lc:.4f}) | swap mean cdist   (same={sw_sc:.4f}, look={sw_lc:.4f})")

print("\n=== CHOSEN EXAMPLES ===")
for k, v in res["chosen_examples"].items():
    print(f"  {k}: {v['episode']} event={v['event']} gap={v['gap']} ({v['gap_ms']}ms) {v['i0']}->{v['i1']} mark_px=({v['mark_px0']},{v['mark_px1']}) raw={v['raw0_hw']}/{v['raw1_hw']} pad={v['xfeat_pad_matches']} up={v['xfeat_up_matches']} cdist={v['color_dist']} cglob={v['color_global_dist']}")
