# Memory method on v3 dev

## Frozen memory and greedy scoring

Both methods build the same RGB-D observations and within-visit greedy
tracklets. They use the same size prior, calibrated position and appearance
likelihood ratios, within-visit distance gate (0.62 m), miss cost (0.55),
depth clearance (0.10 m), and current-position window (160 ms). Both reduce
the miss cost to 30% when depth contradicts an old position. A same-frame
identity query compares detection IDs directly and scores 1.0 in both.

| Scoring step | Memory | Greedy |
| --- | --- | --- |
| Across-visit association | Enumerates one-to-one assignments with births and misses, keeping up to 12 worlds by total cost. Uses a 2.10 m gap gate and a 0.85 birth cost. | Sorts available edges by link cost minus miss cost, takes unused pairs below the birth cost, and keeps a single world. Uses a 3.40 m gap gate and a 1.40 birth cost. |
| Raw answer selection | Weights retained worlds by normalized `exp(best cost - world cost)` and adds weight by answer. The largest vote wins, with ties broken by the string form of the answer key. | Uses the one chosen world's answer if its evidence supports one. |
| Cross-visit identity confidence | Uses the direct score for the answer chosen by the worlds. | Uses the same direct score for the answer chosen by the greedy world. |
| Within-visit identity confidence for boxes from different frames | Uses the vote mass for the selected Boolean. | Uses the smaller of the two resolved sightings' quality scores. |
| Left/right | Each world needs both positions observed in the latest frame and x separation above 0.10 m. Its vote contributes to the direction's confidence. Unsupported worlds contribute zero. | Requires the same latest-frame observations with x separation above 0.28 m. Confidence is the smaller of the two resolved sightings' quality scores. |
| Last seen | Selects the newest tracklet for the queried identity in each world. Sums votes for each proposed tracklet and returns the winner's position and timestamp. | Uses the newest tracklet in the single assignment and scores it by the sighting quality. |
| Operating cutoff | 0.8395364315766685 | 0.85 |

For cross-visit identity, the direct score uses the calibrated link
log-likelihood ratio for the two query tracklets. The direct score uses
−12 when the gap gate rules out the link. Negate the logit if the proposed
answer is `false`, clamp it to [−30, 30], then apply the sigmoid. It sets
the confidence only. The association still decides which Boolean to propose.
The 80% comparison ranks the raw predictions with the shared scorer and
its fixed tie break. Operating abstentions use the method's own cutoff.

Memory also checks citation sufficiency. It keeps the query frames, the
winning last sighting for last-seen, the latest observation for left/right,
and the latest contradiction frame when a cross-visit component has one.
It then tries removing the other frames while replaying at the same cutoff.
Supporting views that remain can include those showing a distinguishing
face or establishing a continuous track. Replay must recover the same
answer, including the exact position and time for last-seen. The replay
score can differ from the score on the complete causal history.

Reproduce the selection check and independent cite-only audit on calibration.

```sh
python -m spatialmem.eval.memory_freeze experiment --dataset datasets/benchmark-v3-dev --output results/memory-freeze
python -m spatialmem.eval.memory_freeze citations --dataset datasets/benchmark-v3-dev --output results/memory-freeze
```

## Calibrated association repair

The current replay command uses calibrated position and appearance evidence.
It compares relative colour on shared visible faces and can distinguish bins
with clearly different body colours even when they share no visible face.
The comparison tables rank raw answers before applying the operating cutoffs.
Saved reports and the full calibration search are in
[memory-repair](../benchmarks/memory-repair/).

Run a calibration reproduction in a scratch checkout. `calibrate` writes
`configs/memory_repair_selected.json`.

```sh
python -m spatialmem.eval.memory_review --dataset datasets/benchmark-v3-dev --output results/memory-repair/reproduction
python -m spatialmem.eval.fit_likelihood --dataset datasets/benchmark-v3-dev --out configs/memory_association.json --report results/memory-repair/likelihood-fit.json
python -m spatialmem.eval.memory_repair calibrate --dataset datasets/benchmark-v3-dev --output results/memory-repair/calibration
```

The agreed follow-up used `memory_repair previously-seen` with the committed
settings. Its outputs include saved raw predictions, a risk-coverage CSV,
and the list of memory/greedy disagreements with public RGB examples.

## Original v3 run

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
