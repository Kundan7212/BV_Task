"""Measure fixed 3RScan box projections, visual identity and position persistence."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from three_rscan_observations import Crop, boxes, colour, observations, transform

TOLERANCE = 0.33


def candidates(room: dict, visit: dict, reference: dict, rescan: dict) -> tuple:
    moving = {e["instance_reference"]: e["instance_rescan"] for e in visit["rigid"]}
    ambiguous = {
        edge[which]
        for group in room["ambiguity"]
        for edge in group
        for which in ("instance_source", "instance_target")
    }
    rejected = ambiguous | set(visit["nonrigid"])
    removed = set(visit["removed"])
    stayed = {
        i: i
        for i in reference.keys() & rescan.keys()
        if i not in moving.keys() | moving.values() | removed | rejected
        and reference[i].category == rescan[i].category
    }
    moved = {
        a: b
        for a, b in moving.items()
        if a not in rejected
        and b not in rejected
        and a in reference
        and b in rescan
        and reference[a].category == rescan[b].category
    }
    return stayed, moved, removed & reference.keys(), rejected


def in_mask(points: np.ndarray, mask: np.ndarray) -> np.ndarray:
    xy = np.rint(points).astype(int)
    x, y = xy[:, 0], xy[:, 1]
    valid = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
    return (
        valid & mask[np.clip(y, 0, mask.shape[0] - 1), np.clip(x, 0, mask.shape[1] - 1)]
    )


def xfeat_score(model: object, a: Crop, b: Crop) -> int:
    def pad(rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        return np.pad(rgb, ((0, max(0, 32 - h)), (0, max(0, 32 - w)), (0, 0)))

    first, second = [
        model.detectAndCompute(pad(crop.rgb), top_k=4096)[0] for crop in (a, b)
    ]
    if not len(first["descriptors"]) or not len(second["descriptors"]):
        return 0
    i, j = model.match(first["descriptors"], second["descriptors"], min_cossim=-1)
    p, q = first["keypoints"][i].cpu().numpy(), second["keypoints"][j].cpu().numpy()
    return int((in_mask(p, a.mask) & in_mask(q, b.mask)).sum())


def aucs(rows: list[tuple[int, bool, float, int]], n: int, field: int) -> dict:
    if not rows:
        return {"auc": None, "ci95": None, "valid_replicates": 0}
    ordered = sorted(rows, key=lambda row: row[field])
    env, positive, _, _ = map(np.array, zip(*ordered, strict=True))
    values = np.array([row[field] for row in ordered])
    edges = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]

    def auc(weights: np.ndarray) -> float | None:
        weights = weights[env]
        p = np.add.reduceat(weights * positive, edges)
        q = np.add.reduceat(weights * ~positive, edges)
        denom = p.sum() * q.sum()
        return float(p @ (np.cumsum(q) - 0.5 * q) / denom) if denom else None

    sampled = np.random.default_rng(70291).multinomial(n, np.full(n, 1 / n), 1000)
    valid = [value for row in sampled if (value := auc(row)) is not None]
    return {
        "auc": auc(np.ones(n)),
        "ci95": np.quantile(valid, (0.025, 0.975)).tolist() if valid else None,
        "valid_replicates": len(valid),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/3rscan"))
    parser.add_argument(
        "--selection", type=Path, default=Path("docs/3rscan-selection.json")
    )
    parser.add_argument(
        "--xfeat", type=Path, default=Path("outputs/xfeat_repro/accelerated_features")
    )
    parser.add_argument("--qa-only", action="store_true")
    parser.add_argument(
        "--limit", type=int, help="make overlays for the first N environments; QA only"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.qa_only and (args.output is None or args.limit is not None):
        parser.error("scoring requires --output and the full selection")
    selection = json.loads(args.selection.read_bytes())
    data = (args.root / "3RScan.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != selection["metadata_sha256"]:
        raise ValueError("metadata differs from the frozen selection")
    rooms = {room["reference"]: room for room in json.loads(data)}
    results = {"stayed": [], "moved": []}
    persistence = {k: Counter() for k in ("stayed", "moved", "removed")}
    missing = {k: Counter() for k in results}
    model = None
    if not args.qa_only:
        sys.path.insert(0, str(args.xfeat.resolve()))
        from modules.xfeat import XFeat

        torch.set_num_threads(4)
        model = XFeat(weights=str(args.xfeat.resolve() / "weights/xfeat.pt"))
    n = len(selection["environments"])
    for env, pair in enumerate(selection["environments"][: args.limit]):
        room = rooms[pair["reference"]]
        visit = next(
            scan for scan in room["scans"] if scan["reference"] == pair["rescan"]
        )
        align = np.asarray(visit["transform"], dtype=np.float64).reshape(4, 4).T
        before, after = args.root / pair["reference"], args.root / pair["rescan"]
        reference, rescan = boxes(before), boxes(after)
        stayed, moved, removed, rejected = candidates(room, visit, reference, rescan)
        distances = np.array(
            [
                np.linalg.norm(reference[a].center - transform(rescan[b].center, align))
                for a, b in stayed.items()
            ]
        )
        if not distances.size or np.median(distances) > TOLERANCE:
            raise ValueError(
                f"stationary centre alignment failed for {pair['reference']}"
            )
        overlays = args.root / "projection-qa" if args.qa_only else None
        old = observations(before, np.eye(4), overlays)
        new = observations(after, align, overlays)
        print(
            f"{before.name}: {len(old)} and {len(new)} projected instances; stationary centre median {np.median(distances):.3f} m",
            flush=True,
        )
        if args.qa_only:
            continue
        from spatialmem.memory.appearance import appearance_distance

        persistence["removed"]["eligible"] += len(removed)
        old_col = {i: colour(crop) for i, crop in old.items()}
        new_col = {i: colour(crop) for i, crop in new.items()}
        for kind, pairs in (("stayed", stayed), ("moved", moved)):
            for a, b in pairs.items():
                error = np.linalg.norm(
                    reference[a].center - transform(rescan[b].center, align)
                )
                persistence[kind]["eligible"] += 1
                persistence[kind]["within_0_33_m"] += bool(error <= TOLERANCE)
                if a not in old or b not in new:
                    missing[kind]["no_matched_crops"] += 1
                    continue
                other = next(
                    (
                        i
                        for i in sorted(new)
                        if i != b
                        and i not in rejected
                        and rescan[i].category == reference[a].category
                    ),
                    None,
                )
                if other is None:
                    missing[kind]["no_same_category_negative"] += 1
                    continue
                assert model is not None
                for target in (b, other):
                    results[kind].append(
                        (
                            env,
                            target == b,
                            -appearance_distance(old_col[a], new_col[target]),
                            xfeat_score(model, old[a], new[target]),
                        )
                    )
    if args.qa_only:
        return
    report = {
        "environments": n,
        "A_identity": {
            name: {
                "positive_pairs": len(rows) // 2,
                "negative_pairs": len(rows) // 2,
                "missing": dict(missing[name]),
                "colour": aucs(rows, n, 2),
                "xfeat": aucs(rows, n, 3),
            }
            for name, rows in results.items()
        },
        "B_position": {
            name: {
                "eligible": c["eligible"],
                "within_0_33_m": c["within_0_33_m"],
                "rate": c["within_0_33_m"] / c["eligible"] if c["eligible"] else None,
            }
            for name, c in persistence.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
