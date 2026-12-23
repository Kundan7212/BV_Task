# Memory method on v3 dev

The memory runner takes a public episode store, the shared calibrated size
prior, and explicit settings. It tracks position and colour within a visit
and compares complete one-to-one assignments across gap boundaries. A frame
can change the best assignment for an existing tracklet. Revisions include
the changed tracklet, old and new roots, and support frames. Incoming queries
never update earlier prefix snapshots.

The checked-in settings were selected on calibration layouts. Reproduce the
search into a scratch settings file, then evaluate the committed settings
separately.

```sh
uv run --locked python -m spatialmem.eval.memory_dev calibrate --dataset datasets/benchmark-v3-dev --output results/memory-calibration --selected results/memory-calibration-selection.json
uv run --locked python -m spatialmem.eval.memory_dev held-back --dataset datasets/benchmark-v3-dev --output results/memory-held-back
uv run --locked python -m spatialmem.eval.memory_scale
```

Replay a single query with `uv run --locked python -m spatialmem.memory.replay
PUBLIC_EPISODE QUERY_INDEX`.

The held-back output contains saved predictions, per-type results, reliability
bins, swap counts, and a log of revisions and pruning. All four methods use
the same public queries on the same held-back layouts. The fixed scorer
position tolerance is 0.33 m. The risk-coverage table keeps ties together
and shows the actual coverage obtained at the 80% target.

The scaling diagnostic uses precomputed, controlled observations in public
RGB-D frame stores. Each object/frame count runs in a fresh process and
reports assignment and query time under allocation tracing, traced peak
memory, process peak RSS, retained assignments, and pruning. The held-back
runtime includes decoding, feature extraction, replay, and prediction
serialization.
