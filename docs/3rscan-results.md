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

### Original scores (invalid)

The original projected rectangles and depth masks could retain another
object or the background, including when the annotated object was occluded.
They did not verify that the retained depth belonged within the target's 3D
box. The following scores are kept as a record of the invalid first analysis.

| Annotation stratum | Same / different pairs | Colour AUC (95% environment interval) | XFeat AUC (95% environment interval) |
| --- | ---: | ---: | ---: |
| Stayed | 51 / 51 | 0.519 (0.470–0.612) | 0.541 (0.334–0.655) |
| Moved | 12 / 12 | 0.514 (0.400–0.794) | 0.507 (0.385–0.711) |

The original sampling yielded no matched crops for 228 stayed and 31 moved
correspondences. A further 23 stayed and 15 moved lacked a same-category
negative under the original rule.

### Correction specified after seeing the original results

Before resizing, backproject every pixel kept by the existing depth mask
into the native scan coordinates. Accept a crop only when at least 50% of
those points lie inside its annotated oriented 3D box. This is a crop-level
eligibility check. The box does not remove individual pixels from the mask.
Colour and XFeat use the same accepted crops. Scan selection, the mask,
descriptor settings, cross-visit pair selection, and the whole-environment
bootstrap stay as specified in the original protocol. We rerun Part A once.

The positive control uses the two eligible views with most retained native
pixels for the same instance within one scan. Ties go to the earlier
frame. Its negative is the lowest-ID eligible other instance of the same
category in the second view's frame. This puts the positive and negative in
the same target frame. Controls from both scans remain clustered by
environment for the confidence intervals.

### Corrected Part A results

The single rerun rejected 362 of 580 depth-eligible crops and retained 218.
Both descriptors scored the same surviving pairs.

| Stratum | Same / different pairs | Colour AUC (95% environment interval) | XFeat AUC (95% environment interval) | Valid resamples |
| --- | ---: | ---: | ---: | ---: |
| Stayed, cross-visit | 10 / 10 | 0.720 (0.628–1.000) | 0.505 (0.340–0.612) | 999/1,000 |
| Moved, cross-visit | 2 / 2 | 0.750 (0.750–1.000) | 0.500 (0.000–1.000) | 897/1,000 |
| Same-scan control | 2 / 2 | 0.250 (0.000–0.250) | 1.000 (1.000–1.000) | 897/1,000 |

The moved and same-scan sets are too small for a reliable method comparison.
The point interval for XFeat in the control reflects repeated resampling of
the surviving pairs. Only ten cross-visit stayed pairs per class survived,
so the higher colour AUC in that group is descriptive. Part C was not run.

[Corrected Part A aggregate](../benchmarks/3rscan/aggregate-a-corrected.json)

## B. Position persistence

| Annotation stratum | Within 0.33 m | Rate |
| --- | ---: | ---: |
| Stayed | 280/302 | 92.7% |
| Moved | 34/58 | 58.6% |
| Removed | 0/13 | 0.0% |

Stayed and moved compare reference and aligned rescan annotated centres.
The 0/13 result for removed objects is true by definition. These are
explicit absences and have no rescan position. An annotated move can remain within
0.33 m if it is small or mostly rotational. This table measures whether the
position persisted, independently of any estimator's localization error.

[Original aggregate with invalid Part A and unchanged Part B](../benchmarks/3rscan/aggregate-ab.json)
