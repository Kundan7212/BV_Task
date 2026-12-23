# Benchmark v2

Generate the dev split and print its observed counts and a CPU profile.

```sh
uv run --locked python -m spatialmem.data.synthetic.v2.generate --profile
```

The default output is `datasets/benchmark-v2`. Use `--output` for a fresh
directory. The generator stages the output before publishing it and rejects
an existing destination. The reported load time sums metadata, query parsing,
and validation of the first query in each room. First-payload time sums one
NPZ read per room. Both run immediately after generation, with the operating
system's cache available. CPU peak RSS covers generation and profiling.

| Location | Contents |
| --- | --- |
| `inputs/<room>/frames.jsonl` | Frame metadata, calibration, poses and detections |
| `inputs/<room>/arrays/<frame_id>.npz` | Aligned RGB and camera-axis depth |
| `inputs/<room>/queries.jsonl` | Public requests for that room |
| `private/<room>/frame_truth.jsonl` | Object positions and rendered visibility |
| `private/<room>/trials.jsonl` | Paired trial IDs, object gaps and events |
| `private/<room>/labels.jsonl` | Physical truth and answerability by query index |

Mount a room's public input directory read-only for the system and use
`spatialmem.data.inputs.load_binary_inputs`. Private files belong to the
generator and scorer. `dev_queries.jsonl` exports the public requests with
room IDs and zero-based per-room indices.

The held-out manifest records the seed list and generator commit only.
The generator rejects `--split test` before reading that manifest unless
`configs/benchmark_v2/threshold_freeze.json` exists with a valid freeze for
the recorded generator. That file is pending dev threshold selection.
