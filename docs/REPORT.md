# XFeat (`verlab/accelerated_features`) MegaDepth-1500 Reproduction Report

**Date:** 2026-12-23 / 2026-12-24\
**Workspace (isolated):** `E:\BV_Task\outputs\xfeat_repro` (nothing outside this folder was created, modified, or deleted; no `git` command was run on the parent `BV_Task` repository).

## Executive Status

| Task | Status | Summary |
|---|---|---|
| Skip ScanNet-1500 | **Done** | **Not downloaded** (`data\ScanNet1500` does not exist). Stopped earlier after verifying `ScanNet_TOS.pdf` requires signature/acceptance and non-commercial research use only. |
| Check MegaDepth terms | **Done (with SSL caveat)** | No signature or access-request form required. Derived assets (depth maps, SfM models) are **CC BY 4.0**; original internet/Flickr images retain their own upstream creator licenses. Direct HTTPS fetch of `cs.cornell.edu` failed with `SSL: CERTIFICATE_VERIFY_FAILED`, so verified via Cornell search index (`cs.cornell.edu/projects/megadepth`). |
| Clone `verlab/accelerated_features` & record commit | **Done (blobless sparse clone)** | Commit **`e92685f57f8318b18725c5c8c0bd28c7fe188d9a`** (`2025-01-15T16:22:03Z`, `"Update README.md"`, **Apache-2.0**). Code files checked out via sparse-checkout; `weights/xfeat.pt` and `assets/megadepth_1500.json` fetched verbatim at the same commit SHA. |
| Python 3.11 environment via `uv` | **Done** | Portable `uv 0.14.0` installed inside `.tools\uv\`; `cpython-3.11.18` installed inside `.python\`; `.venv311\` created with `UV_HTTP_TIMEOUT=300`, `UV_HTTP_RETRIES=5`, `UV_CACHE_DIR` inside `.uv_cache\`. CPU PyTorch + `requirements.txt` + `numpy==1.26.4` installed cleanly (`EXIT1=0 EXIT2=0`). |
| Code changes / diff | **None (0 bytes)** | `git -C accelerated_features diff -- modules third_party hubconf.py minimal_example.py realtime_demo.py requirements.txt LICENSE README.md` returned `EXIT=0`, **0 bytes** (`logs/accelerated_features.diff`). Pinning `numpy==1.26.4` avoided modifying `np.trapz` in `megadepth1500.py`. |
| Download MegaDepth-1500 | **Done** | Initial `python -m modules.dataset.download --megadepth-1500` reached `486,014,976` B (78%) before cancellation; resumed via `gdown.download(..., resume=True)` to **`626,411,520` B**, verified `tarfile.is_tarfile == True`, extracted to `data\Mega1500\megadepth_test_1500\Undistorted_SfM\{0015,0022}`, and removed tar. |
| Run XFeat MegaDepth-1500 eval (`--ransac-thr 2.5`) | **Done (CPU, unmodified)** | **`EXIT=0`**, **`729.80 s`** (`12m 09.8s` wall-clock; tqdm loop `12:05` at `2.07 it/s`). **`AUC@5° = 42.6`**, **`AUC@10° = 56.3`**, **`AUC@20° = 67.3`**, **`mAcc@5 = 63.1`**, **`mAcc@10 = 74.2`**, **`mAcc@20 = 81.2`**. |
| Update `survey.md` (3RScan data licence) | **Done** | Updated 3RScan data licence to **`CC BY-NC-SA 4.0`** + requires accepting the 3RScan Terms of Use via the official download script. Zero markdown `file:///` links. |

---

## MegaDepth Terms Check

- **Derived assets (depth maps, SfM models, poses):** Licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)** — attribution required; sharing and commercial use permitted under CC BY 4.0.
- **Original source photographs (Flickr / internet collections):** Retain their **own original creator licenses** and copyright constraints.
- **Acceptance / access gate:** **None required** to download (no signature PDF or request form like ScanNet/3RScan).
- **Verification caveat:** Direct HTTPS fetch of `https://www.cs.cornell.edu/projects/megadepth/` failed on this machine with `ssl.SSLCertVerificationError: [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1028)` (HTTP redirected to HTTPS with the same error). Terms were verified via search index entries referencing `cs.cornell.edu/projects/megadepth`. Review that page directly in a browser if you plan to redistribute any images.

---

## Hardware & Environment

| Item | Observed Value | Note |
|---|---|---|
| OS / Shell | Windows, Windows PowerShell 5.1 | `Get-CimInstance` blocked by sandbox CIM access error |
| CPU | `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel`, **12** logical processors | Marketing name & RAM unavailable (CIM access denied) |
| GPU (not used for eval) | `NVIDIA GeForce RTX 3050 6GB Laptop GPU, 6144 MiB` | From `nvidia-smi`; eval ran on **CPU** (`torch.cuda.is_available() == False`) |
| `uv` | `0.14.0 (5fa93ac02 2026-12-17 x86_64-pc-windows-msvc)` | Portable binary in `.tools\uv\uv.exe` |
| Python (active repro env) | `CPython 3.11.18` | In `.python\` / `.venv311\` |
| Git | `2.55.0.windows.2` | Used only on `outputs\xfeat_repro\accelerated_features` |

*(Earlier `.venv` created with host `Python 3.13.5` failed `pip install` on network timeouts — see `logs/pip_install.log`, `logs/pip_freeze.txt` — and was superseded by `.venv311`.)*

### Exact Installed Package Versions (`logs/pip_freeze_311.txt`)

```
beautifulsoup4==4.15.0
certifi==2026.11.20
charset-normalizer==3.5.3
colorama==0.4.6
filelock==4.6.1
fsspec==2026.9.0
gdown==7.0.1
idna==3.22
jinja2==3.1.6
kornia==0.7.2
kornia-rs==0.2.0
markupsafe==3.0.3
mpmath==1.3.0
networkx==3.6.1
numpy==1.26.4
opencv-contrib-python-headless==4.10.0.84
packaging==26.4
poselib==2.0.5
pysocks==1.7.1
requests==2.34.2
setuptools==78.1.0
soupsieve==4.1.6
sympy==1.14.0
torch==2.16.0+cpu
tqdm==4.70.2
typing-extensions==4.16.0
urllib3==2.8.1
```

---

## Repository, Commit, Checksums & Code Diff

- **Repo:** `https://github.com/verlab/accelerated_features.git`
- **Commit (HEAD):** `e92685f57f8318b18725c5c8c0bd28c7fe188d9a` (`2025-01-15T16:22:03Z`, `"Update README.md"`, **Apache-2.0**)
- **Tracked code diff (`logs/accelerated_features.diff`):** **0 bytes** (`DIFF_EXIT=0`). No source files were edited.
- **Separately fetched commit artifacts (exact SHA-256 recorded):**
  - `accelerated_features\weights\xfeat.pt` — `6,247,949` B — `SHA256: 0F5187FD7BEDD26C7FE6ACC9685444493A165A35ECC087B33C2DB3627F3EA10B` (matches GitHub API size byte-for-byte)
  - `accelerated_features\assets\megadepth_1500.json` — `4,024,939` B — `SHA256: 6AA01108AA26B1D5F5F1AAD58A35514A173FEBD525F71CDAB312EF72EDBCCA19`

*(Note: Running bare `git status` offline inside the blobless clone attempts to fetch un-checked-out blobs from the promisor remote and fails without network; scoping `git diff -- <checked-out paths>` ran cleanly offline with `EXIT=0`.)*

---

## Exact Commands Run

### 1. Environment setup (`logs/uv_setup.log`, `logs/uv_pip_install.log`)
```powershell
$env:UV_PYTHON_INSTALL_DIR = 'E:\BV_Task\outputs\xfeat_repro\.python'
$env:UV_CACHE_DIR = 'E:\BV_Task\outputs\xfeat_repro\.uv_cache'
$env:UV_HTTP_TIMEOUT = '300'
$env:UV_HTTP_RETRIES = '5'
$uv = 'E:\BV_Task\outputs\xfeat_repro\.tools\uv\uv.exe'
$py = 'E:\BV_Task\outputs\xfeat_repro\.venv311\Scripts\python.exe'

& $uv python install 3.11
& $uv venv --python 3.11 E:\BV_Task\outputs\xfeat_repro\.venv311
& $uv pip install --python $py --index-url https://download.pytorch.org/whl/cpu torch
& $uv pip install --python $py "numpy==1.26.4" -r E:\BV_Task\outputs\xfeat_repro\accelerated_features\requirements.txt
& $uv pip freeze --python $py > E:\BV_Task\outputs\xfeat_repro\logs\pip_freeze_311.txt
```
- Python `3.11.18` install + venv: `1m 27s`, `EXIT=0`.
- Package install: `12m 17s`, `EXIT1=0 EXIT2=0`.
- CPU smoke test (`480×640` random tensor, `detectAndCompute(top_k=4096)`): `0.37 s`, `keypoints: [4096, 2]`, `descriptors: [4096, 64]`.

### 2. MegaDepth-1500 download (`logs/download_megadepth1500.log`, `logs/download_megadepth1500_resume.log`)
```powershell
Set-Location E:\BV_Task\outputs\xfeat_repro\accelerated_features
# Initial run (reached 486,014,976 / 626,411,520 B before cancellation):
E:\BV_Task\outputs\xfeat_repro\.venv311\Scripts\python.exe -m modules.dataset.download --megadepth-1500 --download_dir E:\BV_Task\outputs\xfeat_repro\data

# Resumed from existing .gdown.part (same URL from modules/dataset/download.py, 2m 04s, EXIT=0):
E:\BV_Task\outputs\xfeat_repro\.venv311\Scripts\python.exe -c "import gdown, tarfile, os; out_dir=r'E:\BV_Task\outputs\xfeat_repro\data\Mega1500'; out=os.path.join(out_dir,'test_images.tar'); res=gdown.download('https://drive.google.com/uc?id=12yKniNWebDHRTCwhBNJmxYMPgqYX3Nhv', out, quiet=False, resume=True); print('DOWNLOADED:', res, os.path.getsize(out)); print('IS_TAR:', tarfile.is_tarfile(out)); tarfile.open(out,'r:tar').extractall(path=out_dir); print('EXTRACTED OK'); os.remove(out); print('REMOVED TAR OK')"
```
Extracted layout: `E:\BV_Task\outputs\xfeat_repro\data\Mega1500\megadepth_test_1500\Undistorted_SfM\{0015,0022}`.

### 3. Evaluation (`logs/eval_megadepth1500_xfeat_thr2.5.log`, `logs/eval_megadepth1500_xfeat_thr2.5_timing.txt`)
```powershell
Set-Location E:\BV_Task\outputs\xfeat_repro\accelerated_features
E:\BV_Task\outputs\xfeat_repro\.venv311\Scripts\python.exe -m modules.eval.megadepth1500 --dataset-dir E:\BV_Task\outputs\xfeat_repro\data\Mega1500 --matcher xfeat --ransac-thr 2.5
```
- `START`: `2026-12-24T00:38:56.9761975+05:30`
- `END`: `2026-12-24T00:51:06.7158217+05:30`
- `ELAPSED_SEC`: `729.7985509` (`12m 09.8s` total wall-clock; tqdm loop `12:05`, `2.07 it/s`, `1500/1500` pairs)
- `EXIT`: `0`
- Raw stdout metrics:
  ```
  auc / mAcc on 1500 pairs
  auc@5 :  42.6
  auc@10 :  56.3
  auc@20 :  67.3
  mAcc@5: 63.1
  mAcc@10: 74.2
  mAcc@20: 81.2
  ```
  *(Only warning logged: `FutureWarning: torch.cuda.amp.custom_fwd(args...) is deprecated` from `kornia/feature/lightglue.py:44`.)*

---

## Published vs. Reproduced Comparison (MegaDepth-1500)

### Source of Published Numbers
- **Paper:** Potje, Cadar, Araujo, Martins, Nascimento, *"XFeat: Accelerated Features for Lightweight Image Matching"*, CVPR 2024.
- **Exact source read:** `arXiv:2404.19174v1` [cs.CV], 30 Apr 2024, **Section 4.1, Table 1** (*"Megadepth-1500 relative camera pose estimation"*), saved verbatim in `logs/xfeat_arxiv.html`.
- **Published protocol:** `max_dim = 1200`, LO-RANSAC (PoseLib) Essential matrix estimation, optimal threshold searched per method.

| Metric | Published (`arXiv:2404.19174v1`, **Table 1**, `XFeat`) | Reproduced (CPU, `--ransac-thr 2.5`) | Delta (Repro − Pub) |
|---|---:|---:|---:|
| **AUC@5°** | **42.6** | **42.6** | **0.0** |
| **AUC@10°** | **56.4** | **56.3** | **−0.1** |
| **AUC@20°** | **67.7** | **67.3** | **−0.4** |
| **Acc@10° (`mAcc@10`)** | **74.9** | **74.2** | **−0.7** |
| `mAcc@5` | *not reported in Table 1* | `63.1` | — |
| `mAcc@20` | *not reported in Table 1* | `81.2` | — |

*(For context from the same Table 1: `XFeat*` semi-dense 10k = `50.2 / 65.4 / 77.1`, `Acc@10° = 85.1`; `ALIKE` = `49.4 / 61.8 / 71.4`; `SuperPoint` = `37.3 / 50.1 / 61.5`; `ORB` = `17.9 / 27.6 / 39.0`. Those baselines were not run here.)*

### Explanation of Small Differences (`0.0 / −0.1 / −0.4` AUC, `−0.7` `mAcc@10`)
1. **RANSAC stochasticity:** `poselib.estimate_relative_pose` runs unseeded randomized LO-RANSAC (`max_iterations=1_000`, `success_prob=0.99999`). The XFeat README explicitly notes slight AUC variance from RANSAC randomness and code refactoring.
2. **Library & CPU stack versions:** Reproduced with `torch==2.16.0+cpu`, `poselib==2.0.5`, `numpy==1.26.4`, `opencv-contrib-python-headless==4.10.0.84` on Windows CPU rather than the paper's original GPU/Linux software stack and earlier `poselib` release.
3. **Threshold:** Fixed `--ransac-thr 2.5` as specified; Table 1 notes searching for the optimal threshold per method.

No numbers were edited, rounded differently, or invented.

---

## Log & Artifact Inventory (`E:\BV_Task\outputs\xfeat_repro\`)

- `REPORT.md` — this report
- `survey.md` — re-verified 19-method survey, zero `file:///` links, 3RScan code licence (`MIT`) and data licence (`CC BY-NC-SA 4.0` + Terms acceptance via official download script) listed separately
- `accelerated_features\` — blobless sparse clone at `e92685f57f8318b18725c5c8c0bd28c7fe188d9a`, unmodified (`weights\xfeat.pt`, `assets\megadepth_1500.json`)
- `data\Mega1500\megadepth_test_1500\` — extracted MegaDepth-1500 test images (no `ScanNet1500` present)
- `.tools\uv\`, `.python\`, `.uv_cache\`, `.venv311\` — isolated Python `3.11.18` environment
- `.venv\` — superseded empty Python `3.13.5` venv from earlier timed-out pip attempt
- `logs\`:
  - `eval_megadepth1500_xfeat_thr2.5.log` (`158,876` B) & `eval_megadepth1500_xfeat_thr2.5_timing.txt` (`222` B)
  - `download_megadepth1500.log` (`96,708` B) & `download_megadepth1500_resume.log` (`29,802` B)
  - `uv_setup.log` (`2,642` B), `uv_pip_install.log` (`4,026` B), `pip_freeze_311.txt` (`1,008` B)
  - `accelerated_features.diff` (`0` B) & `accelerated_features_status.txt` (`0` B)
  - `xfeat_arxiv.html` (`271,370` B) — source for Table 1 & Table 2 published numbers
  - `xfeat_cvpr2024.pdf` (`95,950` B, truncated earlier download)
  - `ScanNet_TOS.pdf` (`17,893` B) — recorded why ScanNet-1500 was skipped
  - `README.md`, `modules_dataset_download.py`, `modules_eval_scannet1500.py`, `verify_survey.py`, `survey_and_terms_check.json`
  - `pip_install.log` (`10,484` B) & `pip_freeze.txt` (`0` B) — earlier Python 3.13 attempt
