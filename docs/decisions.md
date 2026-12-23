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
