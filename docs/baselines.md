# Baseline evaluation on benchmark v2 dev

Run from the repository root with the pinned Python 3.11 environment.

```sh
uv run --locked python -m spatialmem.eval.dev
```

The command uses the rooms in the committed dev manifest. It generates the
dev dataset if the default dataset directory is missing. Use `--dataset`
or `--output` to select another location. Generated outputs go into
`results/baselines-dev` by default.

| File | Contents |
| --- | --- |
| `latest-view.jsonl`, `last-sighting.jsonl` | Saved predictions keyed by room and public query index |
| `results.md` | Aggregate and per-type results, 80% target, and the left/right label audit |
| `risk-coverage.csv` | Each confidence cutoff with coverage, risk, and their 95% intervals |
| `summary.json` | Metrics, settings, and runtime |

The predictor gets only public inputs. The scorer joins the saved predictions
with private labels, verifies query and prediction kinds and causal citations,
and rejects missing or duplicate predictions. It does not regenerate labels.

## Baseline rules

- **Latest-view** considers only the latest available frame. All query
  references must come from that frame. It treats visible detections as
  distinct within the frame and uses room-x order or a depth-based sighting
  when required. It treats the latest frame's position as current.
- **Last-sighting** greedily associates detections one-to-one in chronological
  order with a room-space distance gate of 0.85 m and a chromaticity distance
  gate of 0.20. It retains the last matched position across missed
  detections and gaps. Left/right confidence decays with the age of the
  older sighting. Identity links stay fixed once assigned.
- Both use the median back-projected near surface in an inset box. The
  last-seen dev score uses a provisional 0.40 m position tolerance and
  requires the exact observation timestamp. This is a dev scoring setting.

## Scoring

Accuracy uses answered queries and physical truth, including guesses on
unanswerable queries. Coverage uses all queries. Correct abstention uses
the subset marked unanswerable. Risk is one minus accuracy after confidence
filtering. Curves keep tied scores together and exclude explicit baseline
abstentions at every cutoff. The 80% target uses the smallest attainable
coverage at or above 80% and reports the actual coverage. If the unfiltered
baseline answers fewer than 80%, the target is unattainable.

95% percentile intervals use 1,000 fixed-seed whole-room resamples. Each
sample pools queries from sampled rooms with replacement. At a curve point
the confidence cutoff stays fixed during resampling.

The left/right diagnostic counts one reason per saved unanswerable label.
The audit uses private frame truth and checks physical absence, freshness,
current depth visibility, hidden marks, and unresolved auxiliary identities
in that order. The oracle and label files remain as generated.
