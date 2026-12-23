# Status
- [x] Repo skeleton, CI, data contract, causal frame store
- [ ] Survey + one reproduced result (released code)
- [ ] Synthetic RGB-D room generator, dev/test splits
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
