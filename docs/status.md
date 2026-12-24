# Status
- [x] Repo skeleton, CI, data contract, causal frame store
- [x] Survey + one reproduced result (released code)
- [x] Synthetic RGB-D room generator, dev/test splits
- [x] Benchmark v2, lazy frame storage and sealed split manifests
- [ ] Real RGB-D check (3RScan, access pending)
- [x] Baselines, scorer
- [x] Benchmark v3 generation, position calibration, and dev evaluation
- [x] Benchmark v3 metadata leakage probe reported
- [x] Memory, matching, three queries, abstention
- [x] Alternative design, threshold selection, freeze
- [x] Four dev failures, matched swap rates, and an answered overturn
- [x] Final test evaluation
- [ ] Report PDF
- [x] Clean-clone dev reproduction
- [x] Hosted CI confirmed for the reviewed code
- [ ] Reviewer access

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

## Corrected probe and memory on held-back v3 dev

The corrected structural probe excludes box coordinates, camera pose and
intrinsics. It scored 50.46% on defined left/right truth and 51.09% on
answerable same-object truth. The per-type and latest-frame answerability
breakdown is in [the corrected probe output](../benchmarks/v3/metadata-no-geometry.json).
The prior geometry-inclusive results remain recorded in decisions.

`python -m spatialmem.eval.memory_dev calibrate` logged nine gate
configurations. The selected settings were committed in `1d11759`
before `python -m spatialmem.eval.memory_dev held-back` ran. On calibration,
the B, R, G rerun changed zero of 5,120 answers. The held-back results use
5,120 queries from the other 16 layouts. The v3 generator, labels and
manifests were unchanged and the test split stayed sealed.

| Method | Overall accuracy | Coverage | Correct abstentions | Accuracy at 80% target |
| --- | ---: | ---: | ---: | ---: |
| K-best memory | 86.1% | 58.1% | 1,164 / 1,819 | Unattainable |
| Hard greedy | 86.0% | 84.7% | 496 / 1,819 | 86.0% at 84.7% |
| Latest-view | 96.8% | 28.0% | 1,811 / 1,819 | Unattainable |
| Last-sighting | 83.2% | 96.0% | 113 / 1,819 | 85.6% at 80.1% |

Memory same-object coverage is 819/1,024, just below 80% before rounding.
The full table reports per-type accuracy, coverage, abstention and
whole-layout intervals. The logged memory run revised 207 earlier
links and recorded pruning on 1,729 frame events.

| Memory score band | Answered | Mean score | Empirical accuracy |
| --- | ---: | ---: | ---: |
| 0.4–0.6 | 134 | 58.5% | 47.0% |
| 0.6–0.8 | 688 | 68.7% | 77.6% |
| 0.8–1.0 | 2,154 | 96.1% | 91.2% |

The reliability bins show that the reported score is imperfectly calibrated.
All 4,338 answered greedy predictions scored 1.0 and had 86.0% empirical
accuracy. The full reliability artifact includes all methods and query types.

On 112 paired eligible episodes per gap group, greedy and last-sighting
were comparable at 70/112 coverage. Greedy swapped 9/70 after both gaps.
Last-sighting swapped 14/70 short and 11/70 long. Memory formed one eligible
bijection after a short gap and zero after a long gap. Latest-view formed
zero after either gap. Their equal-coverage swap rates are undefined.

Prediction and diagnostic time was 19.108 s for memory, 13.395 s for greedy,
1.700 s for latest-view and 7.605 s for last-sighting. Peak CPU RSS for the
evaluation process was 114.49 MiB. In the controlled scaling run, traced
allocation peaked at 0.256 MiB for 2 objects and 12 frames and 1.183 MiB
for 8 objects and 36 frames. The retained assignment count stayed within 12.

Local `pytest` returned `44 passed in 31.96s`. Ruff passed and mypy
returned `Success: no issues found in 52 source files` on the committed
implementation. See [memory commands](memory.md) and
[held-back results](../benchmarks/memory/held-back/results.md).

## Memory repair

The calibration-only reproduction at `c86f0a9` found median across-gap
descriptor distances of 0.00419 for the same bin and 0.02383 for its
look-alike, using the last sighting. All 502 look-alike pairs passed the 0.25
gate. All 2,989 answered queries cited every available frame. On
same-object queries, the original memory run was 73.53% accurate at 81.15%
coverage. The temperature diagnostic reached 87.19% at 86.91% and correctly
abstained on 41/267 unanswerable queries, down from 61/267. Original greedy
was 83.59% accurate at 100% coverage.

The replacement fit used 33,502 within-visit pairs and 24,578 cross-visit
pairs on the 16 calibration layouts. The search logged 100 distinct settings
for each of the four methods. At 80% same-object coverage, repaired memory
scored 94.51% and greedy scored 95.98% on calibration. The complete
[calibration table](../benchmarks/memory-repair/calibration/results.md)
includes both baselines and all query types. The v3 data and split definitions
were unchanged. The benchmark test split remains sealed.

```text
ruff check .
All checks passed!
mypy
Success: no issues found in 59 source files
pytest -q
47 passed in 28.56s
```

### Previously seen dev

The four methods ran once on the other 16 dev layouts after the fitted
parameters and selected settings were committed in `760305a`. These layouts
had already been evaluated in `c86f0a9`. The run completed without a rerun.

```text
python -m spatialmem.eval.memory_repair previously-seen --dataset /benchmark/dev --output results/memory-repair/previously-seen
Memory/greedy disagreements: 1305
```

At 60% overall coverage memory scored 94.08% and greedy scored 92.77%.
At 80% overall coverage greedy scored 90.50% and memory scored 89.67%.
Greedy led on identity at both targets. Memory reached 94.06% left/right
accuracy at 80% coverage. Greedy's raw left/right coverage was 74.80%.
The [results table](../benchmarks/memory-repair/previously-seen/results.md)
includes both baselines, every query type and both targets. Measured
prediction times were 18.409 s for memory, 5.710 s for greedy, 1.340 s for
latest-view and 6.821 s for last-sighting.

**Open citation issue.** The unrelated-track regression passes, but memory
still cited all 40,394 available frame references across all 3,452 answered
queries at its operating threshold. The repair excludes disconnected tracks.
It still cites the full provenance of connected competitors and did not
reduce the citation count on these layouts. The committed method and settings
were kept fixed after the run.

The [disagreement file](../benchmarks/memory-repair/previously-seen/disagreements.jsonl)
lists 629 queries where only memory answered and 676 where only greedy
answered. In the four saved examples, both raw candidates agree and the
operating cutoffs produce the disagreement. The [example index](../benchmarks/memory-repair/previously-seen/examples/README.md)
links the query inputs, raw candidates and corresponding RGB frames.

### Calibration-only freeze

The single identity score experiment ran at the existing operating cutoff
on the 16 calibration layouts. Both variants made the same raw identity
decisions. The direct pair score improved accuracy at 80% coverage from
94.51% to 95.85% and correct abstentions from 64/267 to 127/267. Operating
identity coverage moved from 84.86% to 76.95%. The direct score passed the
two selection criteria and is frozen in `configs/memory_repair_selected.json`.

| Calibration answers | Same answer on cite-only replay | Median cited | Median available |
| --- | ---: | ---: | ---: |
| All | 3,412/3,412 | 2 | 12 |
| Same object | 788/788 | 2 | 12 |
| Left/right | 1,792/1,792 | 1 | 12 |
| Last seen | 832/832 | 1 | 12 |

Each audit replay rebuilt from a fresh store restricted to the cited frames
and query frames. See the [experiment](../benchmarks/memory-freeze/experiment.json),
[citation summary](../benchmarks/memory-freeze/citations.json), and
[scoring differences](memory.md#frozen-memory-and-greedy-scoring).

Archived Antigravity's [survey](survey.md), [report](REPORT.md),
[findings and crop caveat](FINDINGS.md), and
[diagnostic scripts](../scripts/xfeat_repro/). The scripts preserve the
original study's dev paths and use external dependencies from that study.
This round did not re-execute the XFeat workflows. The benchmark test split
remains sealed.

```text
ruff check .
All checks passed!
mypy
Success: no issues found in 60 source files
pytest -q
48 passed in 29.15s
```

## Frozen final evaluator on previously seen dev

The final command runs the four methods from `e0bdd19`. The dry run used
the 16 previously seen dev layouts and 5,120 queries per method.

```sh
python -m spatialmem.eval.final --split previously-seen --dataset /benchmark/dev --output results/final-previously-seen
```

| Method | Operating accuracy | Coverage | Correct abstentions | Accuracy at 80% | Prediction and swap proposals (s) | Peak CPU RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Memory | 93.74% | 65.55% | 1,126/1,819 | 90.41% | 36.101 | 58.51 |
| Greedy | 92.63% | 68.34% | 865/1,819 | 90.50% | 15.369 | 57.42 |
| Latest-view | 96.79% | 27.97% | 1,811/1,819 | Unattainable | 1.623 | 49.71 |
| Last-sighting | 84.89% | 88.69% | 390/1,819 | 84.52% | 7.001 | 54.76 |

Each method passed 705 early-query audits, 235 per query type. The audits
added, modified and deleted future frames separately. They found zero
changed serialized answers and zero future payload reads. All runs used CPU.

At matched swap coverage of 71/112 paired episodes per gap, memory and
greedy recorded 0/71 swaps after each gap. Last-sighting recorded 14/71
after short gaps and 11/71 after long gaps. Latest-view formed no complete
cross-visit bijections. See the [per-type results](../benchmarks/final-previously-seen/results.md),
[run summary](../benchmarks/final-previously-seen/summary.json), and
[failure analysis and replay](final-cases.md). The settings and inference
implementation match `e0bdd19`. The test split remains sealed.

Scoring the saved predictions reproduced `summary.json` byte for byte. The
packaged sample has 14 RGB-D frames and four queries. Its overturn replay
runs from the checked-in public files alone. See the
[CPU replay output](../benchmarks/final-cases/replay-output.json).

```text
ruff check .
All checks passed!
mypy
Success: no issues found in 64 source files
pytest -q
48 passed in 32.02s
```

## Independent review follow-up

Strict accuracy was added after reviewing `e0bdd19` and before test
evaluation. The [updated dev table](../benchmarks/final-previously-seen/results.md)
reports strict and label accuracy side by side for every method and type.
At 80% overall coverage, memory scored 68.51% strict and 90.41% label
accuracy. Its unanswerable guesses matched labels on 558/693 answers.
The audit found a strong position prior, nearly balanced identity labels,
and a small subset affected by the oracle's current-position requirements.
The model, settings, thresholds and labels remain frozen.

The [review follow-up](review-e0bdd19.md) records the evidence, the
exact-timestamp rule for `last_seen`, the limits of citation replay, an
opposing raw memory/greedy answer, and an accepted identity answer that
was later corrected. The test split remains sealed.

Local verification on `03f756d` returned the following.

```text
ruff check .
All checks passed!
mypy
Success: no issues found in 66 source files
pytest -q
49 passed in 34.02s
```

### Clean-clone check

Cloned `03f756d` into `outputs/fresh-readme-reviewed` and ran the README
with Python 3.11 and the hash-checked wheelhouse. The clone regenerated
10,240 dev queries. Ruff and mypy passed, and pytest reported
`49 passed in 35.89s`. The documented verifier printed
`Dev counts, 14 prediction/report files, and summary metrics match.`
The comparison covered raw and operating predictions, the risk curves,
swap rates and the future-frame audit. Timing and peak memory are measured
again on each run.

### CI status

`docker build -t spatialmem-review .` succeeded locally, as did the offline
Docker build. The hosted workflow passed on the reviewed code commit
`03f756d`. [GitHub Actions run 6](https://github.com/Kundan7212/BV_Task/actions/runs/51535781514)

## Sealed test evaluation

Release gate `10bf641` was pushed before test generation. The initial
generation stopped at a NumPy cast error before publishing a dataset or
producing predictions. Renderer correction `b4c1aff` passed
[GitHub Actions run 10](https://github.com/Kundan7212/BV_Task/actions/runs/51558720051)
before the authorized retry. The complete dev regeneration matched every
array, query and label. [Renderer decision](decisions.md#renderer-correction-before-the-first-test-evaluation)

Test generation completed for 32 layouts and 512 episodes. The evaluator
ran once with the test volume read-only, scoring 10,240 queries per method.
The model, settings, thresholds, labeler and scorer were unchanged. At 80%
overall coverage, memory scored 62.12% strict and 91.05% label accuracy.
Each method checked 1,404 query prefixes under future-frame insertion,
modification and deletion, with zero changed answers or future payload reads.
The output files are preserved as written by the evaluator.
[Per-type results](../benchmarks/final-test/results.md) ·
[Risk–coverage curves](../benchmarks/final-test/risk-coverage.csv) ·
[Swap rates, timing and audit summary](../benchmarks/final-test/summary.json)

## Dev assignment ablation and sensor-noise analysis

Ran all five predeclared conditions on the 16 previously seen dev layouts.
The clean width-12 memory and frozen greedy predictions matched the archived
raw predictions exactly. The new tables include the width-1 ablation plus
both frozen methods. The test split, frozen code and frozen results were
unchanged.

`ruff check --no-cache .` reported `All checks passed!`.
`mypy src tests scripts/eval_dev_ablation.py` found no issues in 67 files.
`pytest -q` reported `51 passed in 29.73s`. A made-up frame also verified
deterministic noise, preserved invalid depth and valid perturbed poses.

[Protocol and command](dev-ablation-protocol.md) ·
[Per-type tables](../benchmarks/dev-ablation/results.md) ·
[Metrics and intervals](../benchmarks/dev-ablation/summary.json)
