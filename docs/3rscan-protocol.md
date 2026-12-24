# Supplementary 3RScan protocol

This protocol was fixed before opening the selected scan frames or computing
scores. No model, threshold, mask rule or sampling parameter is tuned on
3RScan. The synthetic benchmark code, settings and results are frozen.

## Environments and acquisition

Use the official `3RScan.json`. Within train and validation separately,
require a reference with a rescan that has a scene transform, rigid-instance
annotations and at least one annotated removal. Rank pairs by decreasing
number of rigid annotations, then lexicographically by reference and rescan
ID. Take the first three distinct references in each split, one rescan per
reference. The [locked selection](3rscan-selection.json) records all 12 scan
IDs and the metadata hash. The rule uses metadata only.

Use the supplied downloader with both `--id` and `--type`. The wrapper
restricts downloads to the 12 IDs and uses HTTP range access to `sequence.zip`
to retrieve calibration and eight evenly spaced RGB, depth and pose triplets
per scan. It also fetches `semseg.v2.json`. Its box annotations suffice for
this protocol, so no labelled PLY is needed. Reserve at most 180 MB for ZIP
requests and 2 MB for semseg per scan, including failed requests, with up to
25 MB for metadata. The combined ceiling is below 2.5 GB in decimal bytes.
Dataset bytes and all visualizations stay under gitignored `datasets/`.
The only committed 3RScan outputs are code, scan IDs and aggregate numbers.

The resumed acquisition retains the same scan IDs and frame indices. It
verifies previously extracted members against the ZIP size and CRC. The cap
conservatively reserves all eight original 180 MB sequence allocations,
both sets of 2 MB semseg allocations for all 12 scans, 25 MB for metadata,
and at most 70 MB per resumed sequence. The combined ceiling is 2.353 GB.

## Projection and common crop

Project the eight corners of each `semseg.v2.json` oriented box using the
inverse native scan camera pose and RGB intrinsics. Use an enclosing pixel
rectangle clipped to the image. Skip boxes with corners behind the camera
or a clipped extent under 16 pixels on either axis. Check RGB overlays on
the first eligible reference and rescan view in each environment before
scoring. Check the publisher's rescan-to-reference transform using aligned
centres of stationary objects. An alignment failure stops the run.

Resize the calibrated depth map to the RGB grid by nearest neighbor and
convert millimetres to metres. Inside each projected box, compute the median
of positive finite depths in the central half of the box in both axes.
Keep valid pixels within `max(0.06 m, 0.10 × median)` of that value. Require
at least 64 retained pixels. The mask uses measured depth only and never uses
a ground-truth instance mask. Scale the long side of the common crop to 160
pixels, with nearest-neighbor depth and mask resizing. Both methods use that
same crop and mask. Pick the eligible view with the most retained native
pixels per instance, breaking ties by frame index.

## A. Identity discrimination

Exclude ambiguous identity annotations and nonrigid instances. Use the
explicit rigid mapping for moved instances. For stayed instances use shared
instance IDs with unchanged category, excluding rigid, removed, nonrigid
and ambiguous IDs. For each usable reference instance, compare its matching
rescan crop with one different rescan instance of the same category, taking
the lowest eligible rescan instance ID as the negative. Use the same pairs
for both descriptors. Report matched and missing counts for stayed and moved
separately.

The colour score is the negative of the repository's `appearance_distance`.
Use its median chromaticity and six-face 3×3 pooling with the masked RGB-D
crop's depth-median position and robust coordinate span (5th to 95th
percentile) in place of cuboid dimensions. XFeat uses the locally reproduced
weights at upstream commit `e92685f` and scores the number of matches with
both endpoints inside the shared depth mask. Use ROC AUC with equal scores
counted as half ties. Report 95% percentile intervals from 1,000 bootstrap
resamples of whole environments with seed `70291`. Report undefined AUC for
any stratum with no positive and negative pair set and count valid replicates.

## B. Position persistence

Use the annotated box centre in the reference scan as the earlier position
and compare with the corresponding rescan box centre after scene alignment.
Keep the frozen 0.33 m tolerance. Compare stayed and moved instances with
matching annotations in both visits. Count explicit removals as absent, with
zero retained positions, and distinguish missing annotations from confirmed
removals. This measures persistence of positions with annotated boxes.

## C. Conditional frozen memory check

Attempt only if A and B finish by 27 Dec. Use the same projected observations,
the existing frozen memory and confidence cutoffs, and a depth-median
position in place of the synthetic size-prior position. Document each
adaptation and any inability to preserve the frozen logic before scoring.

The adapter projects the same annotation boxes and applies the same
depth-only eligibility rule. It exposes anonymous, frame-local box IDs
and orders the sampled frames within two visits using nominal 30 Hz frame
indices. Its common coordinate system converts scanner Z-up to Y-up, and
sets the floor origin to the first percentile of backprojected height in
the first reference frame. The frozen observation function uses its own
no-size-prior measurement mode for position. Appearance pooling and the
size argument used for frozen depth visibility checks are retained. Use
the last available qualifying reference box as the query anchor. Score
identity with the same matched and negative-category rule as A. Score
last seen against the aligned annotated centre and exact time of the last
qualifying frame. For explicit removals use the last qualifying reference
frame. Report coverage and label accuracy among answered queries per group.

[3RScan format and alignment](https://github.com/WaldJohannaU/3RScan/blob/master/FAQ.md)
