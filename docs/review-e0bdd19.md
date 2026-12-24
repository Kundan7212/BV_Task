# Scoring and dev audit after review of e0bdd19

Strict accuracy was added after the independent review of `e0bdd19` and
before evaluating the test split. The strict and label accuracy columns use
the same answered queries as their denominator. Strict scores any answer to
an unanswerable query as wrong, even when it matches the physical label.
Correct abstention remains a separate measure. Matched coverage ranks the
same raw answers for both metrics using the existing deterministic tie rule.
Its intervals resample layouts from that fixed selected set.

For `last_seen`, both metrics require the exact timestamp (0 ms tolerance)
and position error at most 0.33 m. Citation replay preserves the answer at
the operating cutoff, including the position and timestamp for `last_seen`.
The confidence may change when only the cited frames are available. In the
saved calibration audit, all 3,412 answers reproduced and 1,901 confidence
values changed by more than 0.000001. The largest absolute change was 0.1595.
[Calibration replay records](../benchmarks/memory-freeze/citation-replays.jsonl)

## Why unanswerable answers often match the label

The frozen previously seen dev run has 1,819 queries marked unanswerable.
These figures divide labels matched by unanswerable queries that each method
actually answered. [Audit counts by event and template](../benchmarks/review-e0bdd19/labels.json)

```sh
uv run --locked python -m spatialmem.eval.review_labels --dataset datasets/benchmark-v3-dev --results benchmarks/final-previously-seen --output results/review-labels.json
uv run --locked python -m spatialmem.eval.review_cases --dataset datasets/benchmark-v3-dev --results benchmarks/final-previously-seen --output results/review-cases
```

| Method | All | Identity | Left/right | Last seen |
| --- | ---: | ---: | ---: | ---: |
| Memory | 558/693 (80.5%) | 129/151 | 330/374 | 99/168 |
| Greedy | 757/954 (79.4%) | 121/138 | 514/608 | 122/208 |
| Latest-view | 8/8 (100%) | — | 8/8 | — |
| Last-sighting | 1,067/1,429 (74.7%) | 227/279 | 702/868 | 138/282 |

- **Class imbalance explains little.** Unanswerable identity labels split
  149 `same` to 143 `different`. Memory's answered subset splits 83 to 68,
  below its 129 matches. Defined unanswerable left/right labels split 493
  to 493, and memory answered 169 of each. There are also 256 undefined
  left/right labels. None of memory's 36 answers on those matched.
- **Position across visits predicts the usual event.** A control that calls
  boxes the same when their measured centres are within 0.55 m matched
  127/151 identity labels on memory's answered subset. Memory matched
  129/151. Both matched all 19 `stay` answers and neither matched any of the
  22 `swap` answers. The oracle requires a continuity path, distinguishing
  appearance, or explicit evidence of difference. Location can predict a
  label without identifying the object when moves and swaps are possible.
- **Some thresholds are conservative.** Among 10 unanswerable left/right
  queries with both boxes already in the latest frame and a defined order,
  four exceeded the 150 ms freshness limit and six were inside it. In the
  fresh subset, the oracle also requires disjoint room-x extents. Memory
  answered all four stale cases correctly and two of the six fresh cases
  correctly. The freshness cutoff and extent criterion can exclude cases
  where centre order remains predictable. These 10 cases account for only
  six of memory's 330 left/right matches. On other defined orders, memory
  matched 324 of 332 answers. Those queries used historical references
  where a plausible identity can predict the present order.
- **Last seen can rely on a renderer sighting without a detector box.** Nine
  unanswerable labels target such a sighting, and memory matched none of the
  five it answered. A further 16 unanswerable queries target the query
  timestamp itself. This can occur where a newer candidate is ambiguous and
  the oracle will not certify the older sighting as the last. The counts
  support reviewing the rules by case, without changing labels here.

## Raw disagreement

In episode `v3dev-02-c30b43a7699db599`, query 18 is answerable. Its two boxes
are different objects. Memory's raw answer is **different** (0.626).
Greedy's is **same** (0.374). The scoped memory alternatives with distinct
roots have 58.3% of retained weight, while the single greedy assignment
links the roots. The two methods also have different frozen cross-visit
gates and birth costs. Both scores fall below their operating cutoffs.
[Query and assignment weights](../benchmarks/review-e0bdd19/raw-disagreement.json) ·
[First query frame](../benchmarks/review-e0bdd19/raw-disagreement-1.png) ·
[Second query frame](../benchmarks/review-e0bdd19/raw-disagreement-2.png) ·
[Latest causal frame](../benchmarks/review-e0bdd19/raw-disagreement-3.png)

## Answered match overturned

Across 1,020 distinct identity query pairs, scanning 5,650 causal frame
prefixes found one pair with a wrong operating answer followed by a correct
one. For the same two boxes, memory reported **same** at 8,293 ms (0.915)
and correctly reported **different** at 8,506 ms (0.860). The latter frame
also triggered a logged tracklet revision. This was a short-gap swap. The
unchanged oracle, reapplied to the same dev episode, judged the early query
unanswerable and the later query answerable. The pair's physical truth
stays fixed as the clock advances.
[Search and witness](../benchmarks/review-e0bdd19/answered-overturn.json) ·
[First box](../benchmarks/review-e0bdd19/answered-overturn-5.png) ·
[Second box](../benchmarks/review-e0bdd19/answered-overturn-6.png) ·
[Revision frame](../benchmarks/review-e0bdd19/answered-overturn-7.png)

```sh
uv run --locked python scripts/replay_sample.py --episode samples/answered-overturn
```
