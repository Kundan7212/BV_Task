# Synthetic RGB-D rooms

Benchmark v2 supersedes the v1 dataset below. Use the
[benchmark v2 guide](benchmark-v2.md) for generation. The v1 test split is
retired. The old generator accepts dev only for regression fixtures.

Generate the legacy dev fixture with the pinned Python 3.11 environment.

```sh
uv run --locked python -m spatialmem.data.synthetic.generate
```

The default destination is `datasets/synthetic`. Use `--split dev` to create
dev data for inspection and `--output` to choose a fresh destination. The
generator publishes the dataset directory after generation completes and
refuses to overwrite an existing destination. Room settings and detector seeds
are in `configs/synthetic/dev.json`.

| Files | Contents | Reader |
| --- | --- | --- |
| `inputs/<split>/frames.jsonl` | Observed RGB-D, poses, intrinsics and local detection boxes | System |
| `inputs/<split>/queries.jsonl` | Typed query requests in scoring order | System |
| `private/<split>/frame_truth.jsonl` | Room positions, visible bounds and tags, and detection-to-object mappings | Generator and scorer |
| `private/<split>/labels.jsonl` | Expected answers and case names, keyed by zero-based query index | Generator and scorer |

Pass only `inputs/<split>` to `spatialmem.data.inputs.load_inputs`. To enforce
file isolation in a container, mount only that directory read-only and keep
the private tree outside the container. The loader opens the two public files
by name, validates them against the public schemas and puts frames into the
causal store.

The renderer casts a ray through each pixel and takes the nearest opaque
surface. Depth measures metres along the camera's forward axis. The visible
pixels of each bin determine its tight box, then the detector applies seeded
pixel jitter, shuffles the frame-local IDs and omits a visible bin in a
scripted frame.

Objects stay stationary within each visit. The short gap keeps the original
layout. Across the long gap, the two look-alike bins exchange positions, one
bin disappears and another appears. A view from the opposite side reveals
colored tags that are hidden in the first post-gap view. Both replay queries
reference the same boxes and use different cutoff times. The first answer is
`unknown`. The later evidence makes the location-based identity claim false.
For last-seen labels, a visible RGB-D surface counts as a sighting even when
the detector misses its box. The label is `unknown` when a possible newer
sighting across a gap cannot yet be tied to the reference bin.
