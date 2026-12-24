"""Export reproducible public RGB frames for disagreements."""

import json
import struct
import zlib
from pathlib import Path

from spatialmem.baselines.records import PredictionRecord
from spatialmem.data.arrays import RGB
from spatialmem.data.inputs import load_binary_inputs
from spatialmem.eval.metadata import sequences
from spatialmem.query.records import LastSeenQuery


def _png(rgb: RGB) -> bytes:
    height, width, _ = rgb.shape

    def chunk(kind: bytes, value: bytes) -> bytes:
        return (
            struct.pack(">I", len(value))
            + kind
            + value
            + struct.pack(">I", zlib.crc32(kind + value))
        )

    pixels = b"".join(b"\0" + row.tobytes() for row in rgb)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(pixels))
        + chunk(b"IEND", b"")
    )


def disagreements(
    dataset: Path,
    layouts: tuple[str, ...],
    directory: Path,
    memory_threshold: float,
    greedy_threshold: float,
) -> int:
    output = directory / "examples"
    output.mkdir(exist_ok=True)
    locations = {public.name: public for _, public, _ in sequences(dataset, layouts)}
    count = 0
    examples = set()
    written = 0
    with (
        (directory / "memory.jsonl").open(encoding="utf-8") as memory,
        (directory / "greedy.jsonl").open(encoding="utf-8") as greedy,
        (directory / "disagreements.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as out,
    ):
        for m, g in zip(memory, greedy, strict=True):
            a, b = (
                PredictionRecord.model_validate_json(m),
                PredictionRecord.model_validate_json(g),
            )
            if (a.room_id, a.query_index) != (b.room_id, b.query_index):
                raise ValueError("disagreement inputs are not paired")
            left = (
                a.prediction.answer
                if a.prediction.confidence >= memory_threshold
                else "unknown"
            )
            right = (
                b.prediction.answer
                if b.prediction.confidence >= greedy_threshold
                else "unknown"
            )
            if left == right:
                continue
            count += 1
            row = {
                "episode": a.room_id,
                "query_index": a.query_index,
                "memory": a.prediction.model_dump(),
                "greedy": b.prediction.model_dump(),
                "operating_memory": left,
                "operating_greedy": right,
            }
            if a.prediction.kind not in examples or written < 3:
                examples.add(a.prediction.kind)
                written += 1
                stem = f"{written:02d}-{a.prediction.kind}"
                store, queries = load_binary_inputs(locations[a.room_id])
                query = queries[a.query_index]
                scope = store.for_query(query)
                # Export key query and decision frames rather than every
                # supporting track observation. The JSON preserves all IDs.
                frames = [query.a.frame_id]
                if not isinstance(query, LastSeenQuery):
                    frames.append(query.b.frame_id)
                support = set(a.prediction.supporting_frame_ids) | set(
                    b.prediction.supporting_frame_ids
                )
                latest = next(
                    (key for key in reversed(scope.frame_ids()) if key in support), None
                )
                if latest:
                    frames.append(latest)
                paths: list[dict[str, str]] = []
                for frame_id in dict.fromkeys(frames):
                    filename = f"{stem}-{len(paths) + 1}.png"
                    (output / filename).write_bytes(_png(scope.frame(frame_id).rgb))
                    paths.append({"frame_id": frame_id, "image": filename})
                row["query"] = query.model_dump()
                row["frames"] = paths
                (output / f"{stem}.json").write_text(
                    json.dumps(row, indent=2, default=lambda item: item.model_dump())
                    + "\n",
                    encoding="utf-8",
                )
            out.write(json.dumps(row, default=lambda item: item.model_dump()) + "\n")
    return count


def citation_counts(
    dataset: Path, layouts: tuple[str, ...], predictions: Path, threshold: float
) -> dict[str, int]:
    answered = all_frames = cited = available = 0
    with predictions.open(encoding="utf-8") as stream:
        for _, public, _ in sequences(dataset, layouts):
            store, queries = load_binary_inputs(public)
            for index, query in enumerate(queries):
                row = PredictionRecord.model_validate_json(next(stream))
                if (row.room_id, row.query_index) != (public.name, index):
                    raise ValueError("citation records are not paired")
                if (
                    row.prediction.answer == "unknown"
                    or row.prediction.confidence < threshold
                ):
                    continue
                scope = store.for_query(query)
                ids = scope.frame_ids()
                answered += 1
                available += len(ids)
                cited += len(row.prediction.supporting_frame_ids)
                all_frames += set(ids) == set(row.prediction.supporting_frame_ids)
    return {
        "answered": answered,
        "all_frames_cited": all_frames,
        "available_frames": available,
        "cited_frames": cited,
    }
