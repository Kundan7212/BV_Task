# Decisions

## Repository foundation

- **Time and IDs.** Frame timestamps, query time and last-seen time are integer
  milliseconds on one timeline across visits. Frame IDs are globally unique.
  Frames sort by timestamp and then by lexicographic frame ID, including across
  visits. Detection IDs are local to a frame, so a query box references both IDs.
- **Coordinates.** Every visit's camera-to-world pose maps into the same room
  frame. The camera axes follow OpenCV (x right, y down, z forward). Room positions
  are in metres. A smaller room x means left. Boxes use pixel-space
  `(x_min, y_min, x_max, y_max)`.
- **Depth.** RGB and depth have the same rectangular shape. Depth is in metres.
  Zero and NaN mean invalid depth. Neither provides evidence of empty space.
- **Observation boundary.** Input models reject unknown fields at every level.
  A detection carries a detection ID and a box. Ground-truth identity and
  position belong in separate data for the generator and scorer.
- **Causal access.** Query code gets RGB and depth through a frame view created
  by the store. The view includes timestamps at or before the query time.
  Creating it rejects either query reference if its frame is missing or later
  than the query, or if the referenced detection is missing. The store takes
  its own copy of the input and returns detached copies for each read.
- **Replay check.** The regression test adds, modifies and deletes future
  frames and compares the serialized bytes from both view read methods.
- **Answers.** Every cited frame ID must resolve in the query's view.
  An `unknown` answer may cite zero frames. A known answer requires at least
  one supporting frame. The view also rejects a last-seen timestamp after the
  query time.
- **Local files.** The Git and Docker ignore rules exclude datasets and
  generated outputs. The supplied assignment PDF is marked confidential and
  stays local.

## Synthetic benchmark

- **Rendering.** Axis-aligned surfaces, a shared room coordinate frame and a
  moving pinhole camera provide reproducible occlusion without a GPU. Camera
  depth measures the forward coordinate in metres.
- **Detection noise.** Boxes come from the visible pixels of each instance.
  The configured seed controls jitter and detection order. A scripted miss
  leaves its RGB and depth unchanged.
- **Labels and splits.** Public observations and requests share no files with
  the oracle. Query indices join to labels on the scoring side. The held-out
  config changes the room dimensions, rack, bin placements, bin geometry and
  bin palette. Development checks render dev only.
- **Ambiguity.** A bin's distinctive tag occupies only one face. For the
  look-alikes, hidden tags after an unobserved gap leave identity-dependent
  answers unknown. Once tags can be linked across visits, labels resolve from
  the rendered scene and the query cutoff.

## Benchmark v2

- **Store.** Public JSONL holds frame metadata and queries. Per-frame NPZ files
  hold aligned uint8 RGB and float32 camera-axis depth in metres. The store
  checks query time and references before opening payloads. It uses
  `allow_pickle=False` and caches at most eight immutable byte buffers.
  Reads create independent read-only array views. Determinism checks hash array
  contents. The legacy tuple store is retained for v1 dev regression fixtures.
- **Trial design.** Each of the 32 rooms per split has four paired look-alike
  trials, with one short and one long trial per pair. Two pairs swap and two are
  no-swap controls. Order, auxiliary events, layout, textures, and camera path
  parameters come from room and trial seeds. Short gaps are 1–3 s and long
  gaps are 30–90 s. The gap is measured separately for both bins from their
  last visible RGB-D sighting to their next sighting. Both gap groups have the
  same swap rate by construction. Pair membership and outcomes are private.
- **Oracle.** A usable sighting has at least 12 valid RGB-D surface pixels.
  A distinctive mark counts at 12 or more visible pixels on its face. The
  oracle receives only visible regions, their observable appearance class,
  room-space points, marks, and associated detection references. It uses
  frames through the query cutoff. Within a camera path, continuity alone
  supports identity when adjacent sightings are at most 150 ms apart and
  each is the other's unique appearance-compatible candidate within 0.55 m
  of their rendered surface centroids. An ambiguous or missing link breaks
  the chain. Across such a break, corresponding visible marks can restore
  identity. Gap duration alone reveals no identity. These are annotation rules
  for this synthetic benchmark. They are independent of future matching code
  and its thresholds.
- **Current position.** For `left_right`, use the most recent frame through
  query time, at most 150 ms old. Both reference objects must be identifiable
  in that same frame and have non-overlapping x extents from valid depth.
  Physical truth uses their room x coordinates at query time. Missing objects
  and exact ties have null truth and are unanswerable. For `last_seen`, a
  visible RGB-D sighting can count even if the detector missed it. Abstain if
  a more recent plausible sighting cannot be tied to the reference object.
- **Scoring.** Private labels store `true_answer` and `answerable` separately.
  Accuracy compares every answered prediction with physical truth, including
  guesses on unanswerable queries. Coverage is the fraction answered.
  Correct abstention is counted among unanswerable queries. Last-seen scoring
  takes the eventual frozen position tolerance explicitly and checks the
  timestamp. Swap rates will compare accepted paired trials at equal coverage,
  with uncertainty estimated by resampling rooms to keep their trials together.
- **Release.** V1 test is retired. V2 manifests reference the earlier generator
  commit. The v2 test manifest stays sealed until a recorded freeze ties that
  generator commit to a dev selection commit, confidence threshold, and
  position tolerance. Only public dev query records and split metadata go into
  Git. Frame arrays and private labels stay outside the checkout history.

## CPU baselines and dev evaluation

- **Latest-view.** A box can identify an object for this baseline only if
  it comes from the latest available frame. Its depth is used as that
  frame's position estimate. This baseline treats the snapshot as current.
- **Last-sighting.** Greedy one-to-one distance and chromaticity association
  updates the last sighting. A missing detection leaves the last sighting
  in place. Its coordinates are used as the current position with declining
  confidence as the sighting ages.
- **Scoring.** The scorer reads saved predictions and independent private
  labels. The 0.40 m position tolerance is provisional for dev. Risk curves
  keep confidence ties intact and report the actual coverage reached at the
  80% target. Percentile confidence intervals sample whole rooms with
  replacement while holding each curve cutoff fixed.

## Benchmark v3

- **Metadata probe.** Freeze the feature extraction, split seed, forest, and
  five-point acceptance margin before rendering v3. The probe reads only
  causal public metadata and private dev labels. Features include query
  type and order, query and frame times, gaps, IDs and their numeric
  components, frame and box counts, box coordinates, calibration, and poses.
  Fit on 16 dev layouts and check the other 16 against a majority classifier
  fitted on the same rooms. Report answerability, answerable same-object
  truth, defined and answerable left/right truth, and last-seen answerability.
  Keep the measured result even if the margin is missed.
- **Episode isolation.** A layout contributes separate two-visit stores.
  Each event has one short and one long episode per layout. Actual gaps are
  measured between usable sightings of each look-alike that persists across
  the gap. Camera path length, visits, marked side, query references and
  query times vary. Binary identity requests are balanced within each
  template. Defined left/right requests occur in mirrored pairs. The paired
  gap design and whole-layout bootstrap keep all related episodes together.
- **Appearance.** Palette ranges, texture families, and mark styles are
  disjoint across splits. An ordinary colour or texture that is unique so
  far can still belong to an unseen or newly added replacement. It does
  not resolve a broken identity chain. A visible protected finish uses a
  recognizably distinct material family reserved for one item per episode.
  That documented scene constraint permits re-identification by appearance.
  Look-alike marks and continuous sightings remain separate evidence.
- **Position calibration.** Score against the bin center. The primary
  tolerance is 0.33 m, half the smallest 0.66 m bin width. The 0.20 m and
  0.50 m values are sensitivity checks. These values do not depend on the
  estimator's residuals or baseline scores. Fit the shared width, height,
  and depth prior by per-instance medians on calibration layouts only.
  Compare near-surface and centre estimates with oracle visible boxes and
  the corresponding jittered boxes. Report errors and missed estimates on
  both dev halves. The centre estimate assumes floor-supported,
  room-axis-aligned bins, using the observed faces and the frozen size prior.
- **Release.** Both v3 manifests record the generator and metadata probe
  commits. Test stays sealed pending matching threshold selection. Only
  dev evaluation artifacts go into Git. The generator and answerability
  oracle remain independent of matching and use no matcher thresholds.

## Corrected metadata probe

We changed the probe after seeing its original v3 results. Box coordinates,
camera pose, and intrinsics are observations available to the system.
They can legitimately reveal spatial order and support identity tracking.
The corrected probe excludes those fields and keeps the existing dev split,
forest settings, and seed.

| Original v3 check with geometry | Probe | Fit-majority |
| --- | ---: | ---: |
| Answerability | 73.40% | 64.47% |
| Answerable same-object truth | 66.12% | 50.41% |
| Defined left/right truth | 95.31% | 50.00% |
| Answerable left/right truth | 95.46% | 50.00% |
| Last-seen answerability | 76.37% | 72.17% |

The corrected run measured 50.46% on defined left/right truth and 51.09%
on answerable same-object truth, against 50.00% and 50.41% majority.
The independent review reported 50.0% and 50.7%. Our run reproduced the
near-majority result, with differences of 0.46 and 0.39 percentage points.

| Corrected answerability check | Probe | Fit-majority |
| --- | ---: | ---: |
| Same-object | 71.68% | 71.48% |
| Left/right | 71.78% | 59.57% |
| Last seen | 72.46% | 72.17% |
| Left/right, both boxes from latest frame | 99.02% | 99.02% |
| Left/right, other references | 56.84% | 60.16% |

The aggregate left/right answerability probe still exceeds its majority
reference. Neither latest-frame stratum exceeds its own majority reference.
The full output is in [the corrected audit](../benchmarks/v3/metadata-no-geometry.json).

## Memory method and held-back dev protocol

- **Public input and causal state.** Inference depends on the public RGB-D
  store and frozen size prior. Per-frame descriptors and immutable prefix
  snapshots may be cached. A query reads its own prefix, with identical
  answers regardless of query order. The descriptor pools chromaticity
  and spatial colour patterns in a grid on visible faces. No particular
  palette, texture, or mark determines identity.
- **Association.** Within a visit, use gated position and appearance costs
  to form tracklets. At visit boundaries, score one-to-one matches, new
  tracklets, and unmatched past tracks. Depth that clears the remembered
  volume reduces the cost of leaving that old track unmatched. A vacated
  spot contradicts its position and can still be consistent with moving.
  The best-first search returns the configured k best per parent. The
  cross-visit beam retains at most k worlds and logs frames where it
  prunes. The hard greedy alternative uses the same evidence and costs.
- **Positions and confidence.** Classify positions as observed, remembered,
  contradicted, or unknown. A missed detection, invalid depth, occlusion,
  or out-of-view projection leaves a remembered position unresolved.
  Left/right requires valid estimates of both matched objects in the
  latest frame within the configured current window, with x separation
  greater than the configured margin. Votes sum normalized retained-world
  weights supporting each answer. Unsupported worlds contribute no vote.
  Held-back reliability compares mean reported confidence with empirical
  answered accuracy in fixed-width bins.
- **Selection.** Search on the 16 calibration layouts. Pick each baseline's
  gates and the memory settings by mean per-type utility, which rewards
  correct answers on answerable queries and abstentions on unanswerable
  ones. The greedy method uses the selected memory settings. Commit the
  settings and every trial before evaluating the other 16 layouts. The
  selected memory window is 160 ms, x margin is 0.12 m, and k is 12.
  Repeat the selected descriptor run on calibration only with RGB reordered
  to B, R, G. These are dev settings, with the benchmark test gate still closed.
- **Identity-swap metric.** An eligible episode has both persistent target
  bins detected in the last frame of the first visit and last frame of
  the second visit. Retain layout/event pairs where both short and long
  episodes qualify. Predict every public cross-frame pair before joining
  the private identities. A decision requires exactly one of the two
  complete two-link bijections to be positive. A swap is the wrong
  bijection, with both identities crossed. Rate is swaps divided by
  accepted decisions. Coverage is accepted decisions divided by paired
  eligible episodes in the gap group. Rank decisions by the weaker link
  confidence and break ties with a fixed layout/event hash. Use the same
  accepted count in each group and across methods with decisions in both
  groups. Report zero available coverage separately for methods that
  cannot form a decision. Resample layouts for the reported intervals.

## Memory repair on calibration dev

- Fit same-object versus different-object log-likelihood ratios separately
  for within-visit and cross-visit links. Use the public position estimates,
  body chroma, and relative colour in aligned face cells. The association
  cost is the negative sum of the position and appearance log ratios. The
  fit script uses private labels to group calibration pairs. Prediction and
  replay use the resulting tables in `configs/memory_association.json`.
- Face evidence requires three shared cells on a face, at least four pixels
  in each observation of each cell, and local contrast in one common cell.
  Compare relative colour in the contrasted cells. Without comparable face
  evidence, similar body colours contribute zero. A large body difference
  can still contribute evidence against a match. The cutoff is the 95th
  percentile of same-object body distance among calibration pairs without
  comparable faces. A match can still be supported by position or continuity.
- Score a query on the components connected to its boxes by feasible links.
  Cite the provenance of those tracklets and the latest frame when its depth
  contradiction enters cross-visit costs. The unrelated-frame regression
  test checks that inspecting a frame does not automatically cite it.
- Rank raw feasible answers before applying operating thresholds. Use the
  same fixed hash to break confidence ties across methods and take the first
  `ceil(target × queries)` answers at each coverage target. Report a target
  as unattainable if the method has fewer feasible answers. Resample entire
  layouts for intervals. Retained hypothesis mass serves as a ranking score.
- Search 100 settings with distinct operating predictions per method on the 16
  calibration layouts, drawn from 12 structural settings per method with
  confidence cutoffs interleaved across them. Select each method independently
  by the macro average of correct answers on answerable queries and correct
  abstentions on unanswerable queries. Save every trial and commit the four
  selections and fitted tables before the follow-up dev run.
- The other 16 layouts were previously evaluated in `c86f0a9`. Label the
  commissioned follow-up **previously seen dev** and run all four methods once
  with the committed settings. Document any crash or scoring bug that requires
  a rerun. The benchmark test split remains sealed.

## Calibration-only scoring freeze and citation replay

- Keep the query frames, decisive last sighting or current observations, and
  the latest depth frame when it supplies a contradiction in a cross-visit
  component. Try to remove the remaining frames in time order. Keep a removal
  only if rebuilding the tracks and assignments from the reduced causal
  view gives the same answer under the same operating cutoff. Confidence
  continues to reflect the full causal history.
- Run one scoring comparison on the 16 calibration layouts. The direct
  cross-visit pair score replaces memory's identity vote mass as the
  confidence. The retained hypotheses still choose the Boolean. The trial
  used the existing operating cutoff, gates and likelihood tables. Keep the
  direct score only if accuracy at 80% coverage improves and correct
  abstentions at the operating cutoff are at least as high. Both conditions
  held. Freeze the selection with `same_object_score: direct_pair` in
  `configs/memory_repair_selected.json`.
- Verify the selected method using fresh stores limited to query and cited
  frames. Compare exact answers, including the position and time on
  last-seen. The [scoring notes](memory.md#frozen-memory-and-greedy-scoring)
  document the method differences. The
  [calibration record](../benchmarks/memory-freeze/) covers this round's
  evaluation on the 16 calibration layouts. The benchmark test split remains
  sealed.

## Final evaluation command

The evaluator verifies the selected settings, fitted association tables, size
prior, and scorer config against the hashes from `e0bdd19`. Its dev mode
selects the 16 previously seen layouts. Test mode takes an existing dataset
with the v3 test layout IDs. Test generation remains gated.

For each method, save the raw scored predictions and the operating answers
with their citations. Rank the former for risk–coverage and for the paired
short/long swap score. Use the existing matched-coverage tie rule and resample
whole layouts for intervals. Record prediction and swap-proposal wall time and
peak CPU RSS in a fresh process per method. Measure the future audit separately.
Audit the earliest query of each type in each episode with at least two future
frames. The audited predictions are made in fresh causal stores with a reader
that fails on any later-frame access. Compare the full serialized operating
answer after adding, altering or deleting a future observation.

## Scoring added after the independent review

Before any test evaluation, report strict accuracy first alongside the
original physical-label agreement. Both metrics divide by answered
queries. Strict accuracy requires the query to be answerable. Apply both
metrics to the same ranked answer sets and keep abstention separate.
`last_seen` still requires an exact timestamp and the frozen 0.33 m
position tolerance. Citation-only replay preserves the answer at the
cutoff, with potentially different confidence. The review is a dev audit
and leaves the oracle and frozen inference policies intact.

## Renderer correction before the first test evaluation

The first test generation attempt at release commit `10bf641` crashed in
the `stipple_serial` renderer before it wrote a test dataset. NumPy rejected
adding the floating-point serial pattern in place to the integer stipple
array. The test volume was empty after the failure. The evaluator had not
started and no test predictions existed.

Cast the stipple pattern to `float64` before the in-place add so NumPy
preserves the fractional serial pattern. A made-up cuboid fixture exercises
each palette's regular and protected textures and its mark style. This fix
changes the renderer relative to the recorded generator commit `314a4c9`.
That commit remains the manifest and release-gate reference. The retry
uses the corrected renderer with the same manifest, model, settings,
thresholds, labeler, and scorer.

Regenerated the complete v3 dev dataset before releasing the fix. All 7,481
RGB arrays and 7,481 depth arrays matched the previous dev dataset in shape,
dtype and bytes. The comparison also matched all 10,240 queries, all 10,240
labels and every other metadata file byte for byte. Ruff and mypy passed,
and `pytest -q` reported `51 passed in 27.60s`.

## Dev assignment ablation and sensor noise

Protocol commit `7c04253` fixed the levels and seed before collecting results.
The assignment ablation uses the frozen memory runner with only the retained
assignment limit changed from 12 to 1. The separately configured frozen greedy
runner is included as a reference at each level. Perturbations apply to the
public depth or camera poses on the same 16 previously seen dev layouts.
Use the frozen labels, position tolerance and operating thresholds throughout.
[Protocol and reproduction command](dev-ablation-protocol.md)
