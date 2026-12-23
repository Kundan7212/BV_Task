# Benchmark v3

The v3 manifests define separate episode stores grouped by layout. Each
episode contains at least two visits. Public inputs and private scorer
files are kept in separate directory trees. Use each episode's public
directory as the store root. The layout identifier is the bootstrap unit.

## Dev reproduction

```sh
uv run --locked python -m spatialmem.data.synthetic.v3.generate
uv run --locked python -m spatialmem.eval.metadata --dataset datasets/benchmark-v3-dev --manifest configs/benchmark_v3/dev.json --output results/benchmark-v3/metadata-v3.json
uv run --locked python -m spatialmem.eval.position --dataset datasets/benchmark-v3-dev --manifest configs/benchmark_v3/dev.json --prior configs/benchmark_v3/size_prior.json --output results/benchmark-v3/position.json
uv run --locked python -m spatialmem.eval.dev_v3
```

The position command verifies that the recomputed prior matches the checked-in
calibration. It measures the same rendered objects with their exact visible
detection boxes and the generated jittered boxes. The comparison uses objects
with both boxes so detector misses do not get mixed with localization errors.
The fraction within tolerance uses all eligible boxes as its denominator,
including boxes for which the estimator returns no position.

The evaluator saves per-query predictions keyed by episode ID and query
index, interval estimates from whole-layout bootstrap samples, the primary
risk-coverage curve, and the three tolerance tables. The committed artifacts
are in `benchmarks/v3`. Test generation requires a matching threshold freeze
for the recorded generator commit with the fixed task tolerance.
