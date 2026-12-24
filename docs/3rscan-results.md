# Supplementary 3RScan results

The [preregistered protocol](3rscan-protocol.md) used three train and three
validation environments, with one reference and one annotated rescan per
environment. The selection was committed as `4c16147` before image review.
The resume completed 12 scans and 96 sampled RGB-D triplets. Only the allowed
metadata, semseg annotations and selected `sequence.zip` ranges were fetched.
No 3RScan data, frames or crops are in Git.

Before scoring, projected boxes were checked on sampled reference and rescan
views from both splits. Across the six environments, median stationary box
centre discrepancy after alignment ranged from 0.075 to 0.171 m. The overlays
show projected geometry consistent with camera poses, with some overlapping
boxes and image-edge clipping. The common depth-only mask can still admit
foreground from another object in an overlapping box.

## A. Cross-visit identity discrimination

| Annotation stratum | Same / different pairs | Colour AUC (95% environment interval) | XFeat AUC (95% environment interval) |
| --- | ---: | ---: | ---: |
| Stayed | 51 / 51 | 0.519 (0.470–0.612) | 0.541 (0.334–0.655) |
| Moved | 12 / 12 | 0.514 (0.400–0.794) | 0.507 (0.385–0.711) |

Both methods saw identical depth-masked crops. The intervals use 1,000
whole-environment resamples. All intervals include 0.5, and the results do
not resolve a difference between methods. The sampling rule yielded no
matched crops for 228 stayed and 31 moved correspondences. A further 23
stayed and 15 moved lacked an eligible same-category negative. The AUCs
therefore describe the evaluable pairs.

## B. Position persistence

| Annotation stratum | Within 0.33 m | Rate |
| --- | ---: | ---: |
| Stayed | 280/302 | 92.7% |
| Moved | 34/58 | 58.6% |
| Removed | 0/13 | 0.0% |

Stayed and moved compare reference and aligned rescan annotated centres.
Removed counts explicit absences. An annotated move can remain within
0.33 m if it is small or mostly rotational. This table measures whether the
position persisted, independently of any estimator's localization error.

[Aggregate A and B output](../benchmarks/3rscan/aggregate-ab.json)
