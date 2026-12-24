# Persistent spatial understanding across views

Answer identity, current left/right and last-seen queries over an RGB-D
episode. The causal frame store limits each query to frames at or before its
timestamp. The memory method uses colour and depth features on CPU, keeps
competing identities over time, and cites a small set of frames that can
reproduce its answer. The comparison includes greedy assignment, latest-view
and last-sighting. All four methods run without model weights.

## Setup

Use Python 3.11 and `uv`. Run from the repository root.

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked mypy
uv run --locked pytest -q
```

## CPU replay

Replay the two times of the packaged previously seen dev episode. The output
includes the two answers, supporting frame IDs and revisions.

```sh
uv run --locked python scripts/replay_sample.py
```

For any public episode, pass its directory and the zero-based query index.
The sample contains only public RGB-D frames, metadata and query inputs.

```sh
uv run --locked python -m spatialmem.memory.replay samples/v3-episode 0
```

## Evaluation and scoring

Generate v3 dev data locally and run the frozen evaluation on the 16
previously seen layouts. The output directory must be new.

```sh
uv run --locked python -m spatialmem.data.synthetic.v3.generate --split dev --output datasets/benchmark-v3-dev
uv run --locked python -m spatialmem.eval.final --split previously-seen --dataset datasets/benchmark-v3-dev --output results/final-previously-seen
```

Regenerate scores and tables from saved predictions and the matching dataset.

```sh
uv run --locked python -m spatialmem.eval.final --split previously-seen --dataset datasets/benchmark-v3-dev --output results/final-previously-seen --score-only
```

Use this command once a v3 test dataset is authorized and materialized. The
test split is currently sealed.

```sh
uv run --locked python -m spatialmem.eval.final --split test --dataset datasets/benchmark-v3-test --output results/final-test
```

The evaluator checks the `e0bdd19` configuration hashes before prediction.
It saves raw and operating predictions, per-type accuracy and abstentions,
risk–coverage curves, 80%-coverage accuracy with layout bootstrap intervals,
and paired short/long-gap swap rates at common coverage. It also checks
byte-identical answers after adding, modifying and deleting future frames.
Each method runs in a fresh process for wall time and peak CPU RSS. Scoring
joins predictions with the private labels after the predictions are saved.

[Previously seen dev results](benchmarks/final-previously-seen/results.md) ·
[Failure and overturn examples](docs/final-cases.md) ·
[Scoring and design details](docs/memory.md)
