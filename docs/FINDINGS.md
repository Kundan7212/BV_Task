# Findings: XFeat vs. Repo Colour Descriptor on Benchmark v3 Dev

**Scope:** Strictly `E:\BV_Task\datasets\benchmark-v3-dev` (read-only, **dev split only** — 32 layouts, 512 episodes; **no test config, frame, or label was ever read**). All scripts, logs, and images stay inside `E:\BV_Task\outputs\xfeat_repro`. **Nothing was tuned on held-back (or calibration) layouts.**

---

## Crop comparison caveat

This compares pair-ranking scores on small, noisy detector crops. XFeat
received padded or upscaled RGB crops that can include rack or background
pixels. The colour descriptor used depth-derived face pooling and the shared
bin-size prior. These inputs give the methods different geometric information.
Upscaling the crops adds no native image detail, and match count can reward
similar viewpoints or backgrounds. The measured AUC applies to these crop
pipelines on synthetic v3 dev. It does not establish how full-frame XFeat,
depth-masked XFeat, or an end-to-end XFeat tracker would perform. The
MegaDepth result is a separate pose-estimation reproduction.

## Verdict: Does This Change Our Design Choice?

**No — it strongly reinforces keeping the weight-free 3×3 face-aware colour descriptor (`spatialmem/memory/appearance.py`) with causal multi-hypothesis memory and abstention.**

Even though our reproduced **XFeat** (`e92685f57f8318b18725c5c8c0bd28c7fe188d9a`, **Apache-2.0**) matched published **MegaDepth-1500 Table 1** accuracy on CPU (`42.6 / 56.3 / 67.3` vs `42.6 / 56.4 / 67.7`), applying it to `v3` dev look-alike bin crops across visits exposes **four severe limitations**:

1. **Hard crash on native crop sizes:** `14,407 / 14,506` (**99.32%**) of valid `a`/`b` dev bin crops are `< 32 px` on at least one side (median `25 × 24 px`, min `13 × 6 px`, max `45 × 38 px`). Unmodified `XFeat.preprocess_tensor` floors dimensions to multiples of 32 and **crashes with `ZeroDivisionError`** whenever `H < 32` or `W < 32`.
2. **Poor mark discrimination vs. `Colour (3×3)`:** When **both** distinctive marks are visible (`n = 1,680`), **`Colour (3×3)` achieves `0.9877` AUC** (`cal: 0.9866`, `held-back: 0.9890`) versus **`0.7389`** for `XFeat@160` (`cal: 0.7372`, `held-back: 0.7404`) and **`0.6856`** for `XFeat-pad32` — a **+0.249 AUC** gap (with non-overlapping 95% layout-cluster bootstrap CIs).
3. **Catastrophic inversion under `swap`:** Because XFeat matches local geometry, shading, edges, and noisy-box background slivers rather than the colour of a small decal, it **actively locks onto the wrong bin when bins swap positions across visits**:
   - On `both_visible / swap` (`n = 256`): **`XFeat@160` AUC collapses to `0.1593`** (`87.3` mean matches same vs **`122.2` look-alike**!), and `XFeat-pad32` collapses to `0.2117`.
   - Meanwhile, **`Colour (3×3)` stays completely swap-invariant:** **`0.9913` on `stay`** vs **`0.9911` on `swap`** (same mean dist `0.0113` / `0.0118` vs look-alike `0.0480` / `0.0451`).
4. **~110× slower pair scoring on CPU (plus weights):** `XFeat@160` takes **`46.74 ms/pair`** (`16.39 ms/pair` for `XFeat-pad32`), whereas `appearance_distance` takes **`0.4236 ms/pair`** (`1.897 ms/sighting` to extract the descriptor once) with **no neural weights**.

*When would XFeat be useful?* On **higher-resolution real RGB-D scenes** (e.g., VGA+ `3RScan` frames with rich surface texture and illumination/white-balance shifts where raw chromaticity drifts). Even there, XFeat should **never** be used as a standalone match-count identity rule without colour sensitivity, depth visibility checks, multi-hypothesis tracking, and abstention.

---

## Experimental Setup

- **Script:** `scripts/eval_xfeat_dev_v3.py` (seed `20261224`, CPU `torch==2.16.0+cpu`, `numpy==1.26.4`, `opencv-contrib-python-headless==4.10.0.84`, `torch.set_num_threads(4)`).
- **Split hygiene:** Evaluated across all **32 dev layouts** (`512` episodes), reporting **All dev**, **Calibration (16 layouts)**, and **Held-back (16 layouts)** using `metadata.py`'s exact split (`LAYOUT_SPLIT_SEED = 27801`). **No parameters, thresholds, or crop scales were tuned on either split.**
- **Mark-visibility definition:** Using `[0, 1]` box-local coordinates matching `v2/render.py` (`local + 0.5`), each episode's shared mark face (`+x` or `-x`) was identified from the outlier-chroma rate (`cdist > 0.12`) across all `a`/`b` sightings (`median` margin `0.557`, `min` margin `0.4646` — zero ambiguous episodes). A sighting was tagged **`visible`** if the camera faced the mark side with `≥ 12` mark-like pixels (`MIN_MARK_PIXELS = 12`), **`hidden`** if the camera viewed the opposite face, and grazing cases were excluded.
- **Pairs:** For each episode and each mark regime (`both_visible`, `one_hidden`, `both_hidden`), sampled 1 cross-gap frame pair `(f0, f1)` containing both `a` and `b` with valid `Colour (3×3)` observations, forming all 4 balanced pairs: 2 same-bin (`a→a`, `b→b`) + 2 look-alike (`a→b`, `b→a`). Total: **`5,264` pairs** (`2,632` same, `2,632` look-alike).
- **Exact methods compared on identical pairs:**
  - `XFeat-pad32`: Public noisy `xyxy` crop border-replicate-padded to `max(32, ceil(dim/32)*32)`; score = `len(mkpts0)`.
  - `XFeat@160`: Public noisy `xyxy` crop bicubic-upscaled (fixed a priori, aspect-preserving) to `long_side = 160` (rounded to multiple of 32); score = `len(mkpts0)`.
  - `Colour (3×3)`: Exact pure-NumPy port of `spatialmem/memory/appearance.py` (`0.55 * global_chroma + 0.45 * q80_face_cell`), using `configs/benchmark_v3/size_prior.json`; score = `-distance`.
  - `Colour (glob)`: Global median chromaticity distance alone (diagnostic showing the value of the 3×3 face grid); score = `-global_distance`.
- **AUC:** Exact Mann-Whitney U (tie = 0.5) with 95% **whole-layout cluster bootstrap** CIs (`1,000` replicates, seed `918273`).

---

## Results: AUC (Same Bin vs. Look-Alike)

From `logs/dev_v3_xfeat_results.json` & `logs/dev_v3_xfeat_breakdown.txt`:

| Subset | Pairs | `XFeat-pad32` AUC (95% CI) | `XFeat@160` AUC (95% CI) | `Colour (3×3)` AUC (95% CI) | `Colour (glob)` AUC (95% CI) |
|---|---:|---|---|---|---|
| **All dev** | 5,264 | 0.6026 [0.5908, 0.6137] | 0.6118 [0.6029, 0.6204] | 0.5696 [0.5647, 0.5743] | 0.6474 [0.6393, 0.6550] |
| **Mark both visible** | **1,680** | **0.6856** [0.6651, 0.7079] | **0.7389** [0.7222, 0.7552] | **0.9877** [0.9840, 0.9911] | **0.9459** [0.9380, 0.9541] |
| Mark one hidden | 1,792 | 0.4705 [0.4506, 0.4907] | 0.4659 [0.4538, 0.4766] | 0.4715 [0.4591, 0.4829] | 0.4899 [0.4774, 0.5029] |
| Mark both hidden | 1,792 | 0.6553 [0.6348, 0.6758] | 0.6776 [0.6602, 0.6958] | 0.5749 [0.5567, 0.5938] | 0.5268 [0.5050, 0.5467] |
| Mark any hidden | 3,584 | 0.5653 [0.5524, 0.5777] | 0.5661 [0.5565, 0.5756] | 0.5160 [0.5071, 0.5242] | 0.5058 [0.4948, 0.5153] |
| Short gap (both vis.) | 832 | 0.6788 [0.6416, 0.7164] | 0.7315 [0.7110, 0.7528] | 0.9837 [0.9787, 0.9891] | 0.9404 [0.9257, 0.9550] |
| Long gap (both vis.) | 848 | 0.6918 [0.6639, 0.7192] | 0.7459 [0.7268, 0.7649] | 0.9911 [0.9851, 0.9959] | 0.9523 [0.9397, 0.9629] |
| Short gap (both hid.) | 896 | 0.6658 [0.6362, 0.6944] | 0.6787 [0.6596, 0.6976] | 0.5865 [0.5610, 0.6132] | 0.5357 [0.5022, 0.5680] |
| Long gap (both hid.) | 896 | 0.6458 [0.6201, 0.6714] | 0.6768 [0.6529, 0.7013] | 0.5638 [0.5392, 0.5883] | 0.5172 [0.4914, 0.5428] |
| Calibration (both vis.) | 856 | 0.6929 [0.6648, 0.7234] | 0.7372 [0.7199, 0.7574] | 0.9866 [0.9812, 0.9914] | 0.9463 [0.9356, 0.9565] |
| Held-back (both vis.) | 824 | 0.6770 [0.6415, 0.7124] | 0.7404 [0.7133, 0.7699] | 0.9890 [0.9844, 0.9933] | 0.9462 [0.9355, 0.9575] |
| Calibration (both hid.) | 896 | 0.6642 [0.6348, 0.6911] | 0.6857 [0.6636, 0.7104] | 0.5779 [0.5496, 0.6097] | 0.5100 [0.4817, 0.5380] |
| Held-back (both hid.) | 896 | 0.6461 [0.6174, 0.6755] | 0.6695 [0.6474, 0.6936] | 0.5720 [0.5507, 0.5933] | 0.5428 [0.5169, 0.5705] |

*(Note why `all_dev` `Colour (3×3)` AUC appears lower than `Colour (glob)` when pooling visible + hidden: `both_visible` **same-bin** pairs have mean `Colour (3×3)` distance `0.011` due to slight mark-edge shift in 3×3 pooling, which is larger than `both_hidden` **look-alike** distance `0.003`. Conditioning on visibility — or using an appropriate threshold/multi-hypothesis margin — is essential!)*

---

## Critical Confound Check: `stay` vs. `swap` (Why `both_hidden` AUC > 0.50!)

In `v3`, look-alike bins `a` and `b` share identical `pair_size`, `pair_color`, and `phase` texture. Breaking down AUCs by event reveals that **XFeat's apparent signal when marks are hidden (and most of its signal even when marks are visible!) comes from matching the bin's room position, viewing angle, and background slivers — NOT its identity:**

| Regime | Event (`n`) | `XFeat-pad32` AUC | `XFeat@160` AUC | `Colour (3×3)` AUC | `Colour (glob)` AUC |
|---|---|---:|---:|---:|---:|
| **`both_visible`** | `stay` (256) | 0.7955 | 0.8504 | **0.9913** | 0.9849 |
| **`both_visible`** | **`swap` (256)** | **0.2117** | **0.1593** | **0.9911** | 0.7536 |
| `both_visible` | `move` (256) | 0.6612 | 0.8089 | 0.9960 | 0.9948 |
| `both_visible` | `add` (148) | 0.7978 | 0.6991 | 0.9202 | 0.8680 |
| `both_visible` | `occlude` (252) | 0.8197 | 0.8823 | 0.9863 | 0.9659 |
| `both_visible` | `miss` (256) | 0.7773 | 0.8644 | 0.9982 | 0.9766 |
| `both_visible` | `replace` (256) | 0.7790 | 0.8609 | 0.9998 | 0.9884 |
| `both_hidden` | `stay` (256) | 0.7571 | 0.8667 | 0.6150 | 0.5875 |
| **`both_hidden`** | **`swap` (256)** | **0.2239** | **0.1985** | **0.3601** | 0.4573 |
| `one_hidden` | `stay` (256) | 0.5030 | 0.4539 | 0.4699 | 0.4867 |
| `one_hidden` | `swap` (256) | 0.5244 | 0.5544 | 0.5424 | 0.5225 |

Mean match counts / distances on `stay` vs. `swap`:
- **`both_visible` `XFeat@160`:** `stay` same `122.6` vs look `85.2` | **`swap` same `87.3` vs look `122.2` (inverted!)**
- **`both_hidden` `XFeat@160`:** `stay` same `117.2` vs look `80.0` | **`swap` same `81.7` vs look `114.4` (inverted!)**
- **`both_visible` `Colour (3×3)`:** `stay` same `0.0113` vs look `0.0480` | **`swap` same `0.0118` vs look `0.0451` (invariant!)**
- **`both_hidden` `Colour (3×3)`:** `stay` same `0.0019` vs look `0.0023` | `swap` same `0.0025` vs look `0.0021` (mild slot/shading leakage, tiny magnitude)

*Design takeaway:* Even `Colour (3×3)` exhibits mild position/shading leakage on `both_hidden` (`0.615` `stay` vs `0.360` `swap`), confirming that when no distinctive mark is visible, **no matcher should commit confidently to identity** — it must keep competing hypotheses and abstain (`"unknown"`).

---

## Match Count & Distance Distributions

| Subset | Metric | Same: mean / med [p25, p75, p90, max] | Look-alike: mean / med [p25, p75, p90, max] | % Zero |
|---|---|---|---|---:|
| `mark_both_visible` | `XFeat-pad32` cnt | 9.91 / 10.0 [7.75, 12.0, 15.0, 22.0] | 7.79 / 7.0 [6.0, 9.0, 11.0, 18.0] | 0.0 / 0.0 |
| `mark_both_visible` | `XFeat@160` cnt | 113.44 / 111.0 [90.75, 137.0, 159.0, 213.0] | 86.64 / 83.0 [70.0, 101.0, 118.0, 188.0] | 0.0 / 0.0 |
| `mark_both_visible` | `Colour (3×3)` dist | 0.011 / 0.010 [0.006, 0.014, 0.019, 0.058] | 0.047 / 0.045 [0.038, 0.055, 0.065, 0.116] | 0.0 / 0.0 |
| `mark_one_hidden` | `XFeat-pad32` cnt | 6.92 / 7.0 [5.0, 8.0, 10.0, 14.0] | 7.15 / 7.0 [6.0, 8.0, 10.0, 15.0] | 0.0 / 0.0 |
| `mark_one_hidden` | `XFeat@160` cnt | 62.56 / 63.0 [53.0, 72.0, 81.0, 108.0] | 64.49 / 64.0 [54.0, 75.0, 84.0, 110.0] | 0.0 / 0.0 |
| `mark_one_hidden` | `Colour (3×3)` dist | 0.004 / 0.003 [0.003, 0.004, 0.006, 0.029] | 0.004 / 0.003 [0.002, 0.004, 0.006, 0.028] | 0.0 / 0.0 |
| `mark_both_hidden` | `XFeat-pad32` cnt | 9.61 / 9.0 [7.0, 12.0, 14.0, 21.0] | 7.92 / 8.0 [6.0, 10.0, 12.0, 25.0] | 0.0 / 0.0 |
| `mark_both_hidden` | `XFeat@160` cnt | 102.52 / 103.0 [82.0, 124.0, 143.0, 205.0] | 83.51 / 81.0 [63.0, 102.0, 121.0, 202.0] | 0.0 / 0.0 |
| `mark_both_hidden` | `Colour (3×3)` dist | 0.002 / 0.002 [0.002, 0.003, 0.004, 0.020] | 0.003 / 0.002 [0.002, 0.003, 0.004, 0.021] | 0.0 / 0.0 |

---

## CPU Timing (`logs/dev_v3_xfeat_results.json`)

| Step | Total Time (s) | Per-Unit Time |
|---|---:|---:|
| Colour descriptor extraction (`14,506` sightings) | 27.515 | `1.897 ms / sighting` |
| Colour distance (`5,264` pairs) | 2.230 | **`0.4236 ms / pair`** |
| `XFeat-pad32` match (`5,264` pairs) | 86.276 | `16.39 ms / pair` (~39× slower) |
| `XFeat@160` match (`5,264` pairs) | 246.044 | **`46.74 ms / pair` (~110× slower)** |
| End-to-end script wall-clock | 389.343 | — |

---

## 4 Example Images (Median-Representative, Calibration Split Only)

- `examples/ex1_same_mark_visible.png` — `v3dev-17-47057c5a402143c6` (`move`, long `45,253 ms`, `a→a`, `mark_px=(39,34)`): **`XFeat@160 = 111`**, `XFeat-pad32 = 9`, `colour_dist = 0.0062` (`glob = 0.0011`).
- `examples/ex2_lookalike_mark_visible.png` — `v3dev-16-c86cb090a3a24c9e` (`move`, long `79,913 ms`, `b→a`, `mark_px=(23,25)`): **`XFeat@160 = 83`**, `XFeat-pad32 = 9`, `colour_dist = 0.0568` (`glob = 0.0038`) — XFeat draws 83 matches straight across a **blue** mark vs. a **bright green** mark, while `Colour (3×3)` jumps **9.2×** in distance.
- `examples/ex3_same_mark_hidden.png` — `v3dev-27-8d47a9e5d3916cfa` (`add`, short `2,021 ms`, `b→b`, `mark_px=(0,0)`): **`XFeat@160 = 105`**, `XFeat-pad32 = 9`, `colour_dist = 0.0023` (`glob = 0.0010`).
- `examples/ex4_lookalike_mark_hidden.png` — `v3dev-26-e3035bb139bb7ee4` (`occlude`, short `2,404 ms`, `b→a`, `mark_px=(0,0)`): **`XFeat@160 = 81`**, `XFeat-pad32 = 8`, `colour_dist = 0.0028` (`glob = 0.0006`) — indistinguishable to `Colour (3×3)` and XFeat alike without mark visibility; matches reflect box edges/perspective rather than bin identity.

---

## Saved Artifacts (`E:\BV_Task\outputs\xfeat_repro\`)

- `FINDINGS.md` — this analysis
- `scripts/eval_xfeat_dev_v3.py`, `scripts/analyze_results.py`, `scripts/rerender_examples.py`
- `logs/dev_v3_xfeat_results.json`, `logs/dev_v3_xfeat_pairs.jsonl`, `logs/dev_v3_xfeat_run.log`, `logs/dev_v3_xfeat_breakdown.txt`
- `examples/ex1_same_mark_visible.png` .. `examples/ex4_lookalike_mark_hidden.png`
