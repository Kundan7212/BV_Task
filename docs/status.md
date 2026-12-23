# Status
- [x] Repo skeleton, CI, data contract, causal frame store
- [ ] Survey + one reproduced result (released code)
- [x] Synthetic RGB-D room generator, dev/test splits
- [x] Benchmark v2, lazy frame storage and sealed split manifests
- [ ] Real RGB-D check (3RScan, access pending)
- [ ] Baselines, scorer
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
