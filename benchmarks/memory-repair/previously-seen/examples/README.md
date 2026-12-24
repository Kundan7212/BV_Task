# Memory and greedy disagreements on previously seen dev

The four queries below come from the saved operating disagreements. Memory
answered each query. Greedy returned `unknown` because its raw score fell
below its committed 0.85 cutoff. The JSON records contain the public query,
raw scores and answer values, cited frame IDs, and exported frame IDs.

| Query index | Memory answer and score | Greedy raw score | Query and RGB evidence |
| ---: | --- | ---: | --- |
| 1 | Left, 0.945 | 0.816 | [Query](01-left_right.json), [box frame](01-left_right-1.png), [latest cited frame](01-left_right-2.png) |
| 2 | Right, 1.000 | 0.816 | [Query](02-left_right.json), [box and latest cited frame](02-left_right-1.png) |
| 5 | Position (4.39, 0.31, 3.51) m at 1,630 ms, 0.929 | 0.666 | [Query](03-last_seen.json), [box frame](03-last_seen-1.png), [latest cited frame](03-last_seen-2.png) |
| 7 | Same object, 0.903 | 0.818 | [Query](04-same_object.json), [first box frame](04-same_object-1.png), [second box frame](04-same_object-2.png) |

The first two queries ask for current left/right at the same time. The first
uses boxes from an earlier frame and the second uses boxes from the latest
frame. In both cases the methods agreed on the proposed direction. The
last-seen query retrieved the same timestamp and position under both
assignments. In the identity query both methods proposed the same match
across two input frames. These examples show how the two scoring rules affect
which raw answers reach the operating threshold.

The [full disagreement list](../disagreements.jsonl) also includes queries
where greedy answered and memory abstained.
