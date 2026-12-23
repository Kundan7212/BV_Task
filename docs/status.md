# Status
- [x] Repo skeleton, CI, data contract, causal frame store
- [ ] Survey + one reproduced result (released code)
- [x] Synthetic RGB-D room generator, dev/test splits
- [x] Benchmark v2, lazy frame storage and sealed split manifests
- [ ] Real RGB-D check (3RScan, access pending)
- [x] Baselines, scorer
- [x] Benchmark v3 generation, position calibration, and dev evaluation
- [ ] Benchmark v3 metadata leakage margin met
- [ ] Memory, matching, three queries, abstention
- [ ] Alternative design, threshold selection, freeze
- [ ] Final test, 4 failures, 2 bonuses
- [ ] Report PDF, clean-clone check, reviewer access

## Foundation verification

- `uv lock` resolved 17 packages with Python 3.11.18.
- `docker build --progress=plain --build-context wheelhouse=.tooling/wheelhouse --build-arg PIP_NO_INDEX=1 -t spatialmem .`
  completed with `naming to docker.io/library/spatialmem:latest done`. The
  initial registry-backed build hit `net/http: TLS handshake timeout`.
  The completed build installed locally cached wheels verified against the
  lock file. The default network-backed path was checked with
  `docker build --check .` and returned `Check complete, no warnings found.`
  A full default network-backed build and a hosted GitHub Actions run are
  unverified.
- `docker run --rm spatialmem ruff check .` returned `All checks passed!`
- `docker run --rm spatialmem mypy` returned
  `Success: no issues found in 12 source files`.
- `docker run --rm spatialmem` ran pytest on Python 3.11.18 and returned
  `13 passed in 0.13s`.

The store tests compare the bytes returned for an earlier query after future
frames are added, changed and deleted. The end-to-end check on serialized
answers remains pending until query execution exists. Matching is pending.

## Synthetic generator verification

- `docker run --rm spatialmem-synthetic` ran the full pytest suite under
  Python 3.11.18 and returned `21 passed in 20.24s`.
- `docker run --rm spatialmem-synthetic sh -ec 'ruff check . && mypy'`
  returned `All checks passed!` and `Success: no issues found in 19 source files`.
- Generated both frozen splits with
  `python -m spatialmem.data.synthetic.generate --output /datasets/synthetic`
  in the CPU container. It returned `Generated both RGB-D data at /datasets/synthetic`.
  Tests rendered the dev config only. Held-out frames and labels were left for final evaluation.
- A read-only container with only the dev input directory mounted reported
  `Resolved 12 dev queries with only /inputs mounted`.
- The dev preview uses the same frame bytes as the final generated dev set.
  The data and preview are local ignored outputs.

See [Synthetic RGB-D rooms](synthetic.md) for generation and file access.

## Benchmark v2 verification

The [dev and held-out seed manifests](../configs/benchmark_v2) point to
generator commit `0031e3c67cccbe0f2ea9e528dad6292839a65721`. The
[public dev records](../benchmarks/v2/dev_queries.jsonl) are committed.
Private truth, labels, and image arrays are ignored. The v1 test split is
retired. The v2 test split has no generated observations or labels. The CLI
returned exit 2 with `benchmark v2 test is sealed until thresholds and tolerance
are frozen` before reading the manifest.

Run `python -m spatialmem.data.synthetic.v2.generate --profile` in the pinned
CPU environment. The measured dev run produced 32 rooms, 1,792 frames and
2,784 queries. The sampled frame NPZ occupied 63,222 bytes.

| Dev event | Count |
| --- | ---: |
| Pair swap | 128 |
| Pair no change | 128 |
| Auxiliary no change | 96 |
| Auxiliary move | 32 |
| Auxiliary add | 32 |
| Auxiliary remove | 32 |
| Auxiliary occlude | 32 |
| Auxiliary missed detection | 32 |

| Gap | Swaps | No-swap controls | Answerable post-reveal trials |
| --- | ---: | ---: | ---: |
| Short | 64 | 64 | 128 |
| Long | 64 | 64 | 128 |

| Query type | Answerable | Unanswerable |
| --- | ---: | ---: |
| Same object | 768 | 256 |
| Left or right | 256 | 736 |
| Last seen | 320 | 448 |

The dev sweep verified all auxiliary events against generated truth and
visible pixels. Occlusion was checked against any earlier view in the
episode. It found 32 distinct query orders and 32 distinct non-position
truth sequences. No swap-rate or accuracy values have been computed.

- Generation `71.397 s`, public metadata and first-query checks across rooms
  `1.383 s`, first payload per room `1.546 s`, and CPU peak RSS `49.22 MiB`.
- `ruff check .` returned `All checks passed!`. `mypy` returned
  `Success: no issues found in 28 source files`.
- `pytest` returned `28 passed in 30.31s` on Python 3.11.18.

See [Benchmark v2](benchmark-v2.md) for access and profiling details.

## CPU baseline dev evaluation

`python -m spatialmem.eval.dev` regenerated predictions and a results table
for 2,784 queries from 32 dev rooms. The scorer read the saved predictions
and the existing labels. The held-out split remains sealed.

| Baseline | Accuracy [95% CI] | Coverage | Correct abstentions |
| --- | ---: | ---: | ---: |
| Latest-view | 97.1% [96.1%, 98.0%] | 19.5% | 1,184 / 1,440 |
| Last-sighting | 60.6% [58.7%, 62.6%] | 99.8% | 6 / 1,440 |

Last-sighting reached 80.0% overall coverage with 58.6% accuracy
[56.4%, 60.7%]. Latest-view could not reach the 80% target. The generated
table and risk-coverage CSV are under `results/baselines-dev`.

| Left/right oracle decision | Count |
| --- | ---: |
| Answerable | 256 |
| Latest frame stale | 256 |
| Look-alike marks hidden | 256 |
| Cross-gap auxiliary identity unresolved | 160 |
| Object absent | 32 |
| Object occluded or out of view | 32 |

The 256 stale cases were all answered correctly against physical truth by
latest-view. The oracle marks these cases unanswerable because the latest
frame is outside the current-position window.

Prediction time was 8.081 s for latest-view and 42.144 s for last-sighting.
Scoring, including the left/right audit for the first method, took 1.799 s
and 0.880 s respectively. The run used CPU only.

`ruff check .` returned `All checks passed!`. `mypy` returned
`Success: no issues found in 35 source files`. `pytest` returned
`34 passed in 28.12s` on Python 3.11.18. The memory method and final
threshold selection are pending.

See [Baseline evaluation](baselines.md) for reproduction and scoring rules.

## Benchmark v3 verification

Dev generation produced 32 layouts, 512 independent episode stores, 7,481
frames and 10,240 queries. Each of the eight events had 32 short and 32 long
episodes. The dev render checked observed gap lengths on bins seen across the
gap. The held-out CLI exited with code 2 before reading the test manifest.

The metadata probe was committed as `99d68bd` before generating v3.
The unchanged probe fit on 16 dev layouts and evaluated the other 16.

| Held-back v3 task | Probe | Fit-majority | Excess |
| --- | ---: | ---: | ---: |
| Answerability | 73.40% | 64.47% | 8.93 pp |
| Same-object truth on answerable queries | 66.12% | 50.41% | 15.71 pp |
| Left/right defined truth | 95.31% | 50.00% | 45.31 pp |
| Left/right truth on answerable queries | 95.46% | 50.00% | 45.46 pp |
| Last-seen answerability | 76.37% | 72.17% | 4.20 pp |

Only last-seen answerability met the five-point margin. The v3 benchmark
still exposes substantial left/right truth through public metadata.

The size prior pooled 832 visible instances from the calibration layouts.
Held-back position errors use the same 11,025 eligible box pairs. The primary
tolerance is the task's 0.33 m.

| Held-back estimator and boxes | Median error | P90 | P95 | Within 0.33 m |
| --- | ---: | ---: | ---: | ---: |
| Near surface, oracle | 0.381 m | 0.457 m | 1.122 m | 5.0% |
| Near surface, jittered | 0.381 m | 0.465 m | 1.116 m | 6.0% |
| Bin centre, oracle | 0.031 m | 0.128 m | 0.980 m | 92.2% |
| Bin centre, jittered | 0.033 m | 0.131 m | 0.973 m | 92.3% |

At 0.33 m on v3 dev, latest-view achieved 97.0% accuracy at 28.0%
coverage. Last-sighting achieved 83.2% at 99.2% coverage. At 80.0% coverage
last-sighting achieved 84.3% accuracy [83.6%, 85.0%]. Last-seen accuracy
at 0.20, 0.33 and 0.50 m was 89.7%, 90.0% and 90.1% for latest-view,
and 73.2%, 73.5% and 73.7% for last-sighting.

Local checks returned `All checks passed!`, `Success: no issues found in
43 source files`, and `39 passed in 29.87s`. See [Benchmark v3](benchmark-v3.md)
for commands and [dev artifacts](../benchmarks/v3) for the saved outputs.
