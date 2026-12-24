"""Select annotated reference/rescan pairs from 3RScan metadata alone."""

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    args = parser.parse_args()
    data = args.metadata.read_bytes()
    rooms = json.loads(data)
    chosen = []
    for split in ("train", "validation"):
        candidates = sorted(
            (
                -len(rescan["rigid"]),
                room["reference"],
                rescan["reference"],
            )
            for room in rooms
            if room["type"] == split
            for rescan in room["scans"]
            if len(rescan.get("transform", [])) == 16
            and rescan.get("rigid")
            and all(isinstance(obj, dict) for obj in rescan["rigid"])
            and rescan.get("removed")
        )
        selected: set[str] = set()
        for _, reference, rescan in candidates:
            if reference in selected:
                continue
            chosen.append({"split": split, "reference": reference, "rescan": rescan})
            selected.add(reference)
            if len(selected) == 3:
                break
        if len(selected) != 3:
            raise ValueError(f"too few annotated {split} environments")
    print(
        json.dumps(
            {
                "metadata_sha256": hashlib.sha256(data).hexdigest(),
                "environments": chosen,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
