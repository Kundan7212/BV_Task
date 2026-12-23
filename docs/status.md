# Status
- [x] Repo skeleton, CI, data contract, causal frame store
- [ ] Survey + one reproduced result (released code)
- [x] Synthetic RGB-D room generator, dev/test splits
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
