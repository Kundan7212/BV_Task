# Previously seen dev failures and replay

These examples come from the `e0bdd19` frozen evaluation. The case records
include the public query, scorer label, both operating answers, and frame IDs.
The frame links show the public RGB observations. The model received RGB-D.

## Identity false merge

At 8,278 ms, memory answered **same** with a score of 0.972. The two boxes
belong to different bins. The scorer also marks the query unanswerable from
the available evidence. Greedy made the same merge. The two cited frames
suffice to reproduce this confident error, so citation sufficiency alone
does not establish correctness. [Case and box IDs](../benchmarks/final-cases/identity-false-merge.json) ·
[First view](../benchmarks/final-cases/identity-false-merge-1.png) ·
[Second view](../benchmarks/final-cases/identity-false-merge-2.png)

## Identity false split

At 3,318 ms, both memory and greedy answered **different** for two views of
the same bin. The scorer marks the query answerable. Memory scored its
incorrect answer 0.945 and cited three frames across the gap. Retaining
competing assignments did not prevent the wrong link from winning here.
[Case and box IDs](../benchmarks/final-cases/identity-false-split.json) ·
[First view](../benchmarks/final-cases/identity-false-split-1.png) ·
[Intermediate view](../benchmarks/final-cases/identity-false-split-2.png) ·
[Second visit](../benchmarks/final-cases/identity-false-split-3.png)

## Left/right overclaim

At 4,406 ms, both methods said **left**. The scorer records no defined
current left/right answer for the queried objects. Memory scored its
answer 0.992, so the current-observation rule and cutoff let this case
through. [Case and box IDs](../benchmarks/final-cases/left-right.json) ·
[Query view](../benchmarks/final-cases/left-right-1.png) ·
[Later view](../benchmarks/final-cases/left-right-2.png) ·
[Latest view](../benchmarks/final-cases/left-right-3.png)

## Last-seen position error

Memory found the correct sighting time, 4,477 ms. Its position was 0.785 m
from the labelled centre, above the 0.33 m tolerance, despite a score of 1.0.
The score supported the choice of sighting and did not bound the geometric
error in the position taken from that sighting. Greedy abstained.
[Case and position values](../benchmarks/final-cases/last-seen-position.json) ·
[Sighting frame](../benchmarks/final-cases/last-seen-position-1.png)

## Overturn replay

The sample uses the same two boxes at both query times. At 4,477 ms the
raw identity hypothesis was **different** with score 0.152. The operating
rule abstained. At 4,936 ms the answer was correctly **same** with score
0.941. A revision at 4,795 ms records the later tracklet changing its
earlier link. The replay prints the raw early hypothesis, both operating
answers and the revision log.

```sh
uv run --locked python scripts/replay_sample.py
```

[Case and revisions](../benchmarks/final-cases/overturn.json) ·
[First query box](../benchmarks/final-cases/overturn-2.png) ·
[Second query box](../benchmarks/final-cases/overturn-5.png) ·
[Revision frame](../benchmarks/final-cases/overturn-6.png)
