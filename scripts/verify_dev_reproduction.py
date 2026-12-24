"""Compare a fresh README run with the committed v3 dev artifacts."""

import json
from pathlib import Path

REFERENCE = Path("benchmarks/final-previously-seen")
RUN = Path("results/final-previously-seen")


def _json(path: Path) -> object:
    return json.loads(path.read_bytes())


def main() -> None:
    counts = Path("datasets/benchmark-v3-dev/counts.json")
    if _json(counts) != _json(Path("benchmarks/v3/counts.json")):
        raise SystemExit("Generated dev counts differ from the committed v3 benchmark")
    files = sorted(REFERENCE.glob("*.jsonl")) + [
        REFERENCE / "risk-coverage.csv",
        REFERENCE / "results.md",
    ]
    for path in files:
        if path.read_text(encoding="utf-8") != (RUN / path.name).read_text(
            encoding="utf-8"
        ):
            raise SystemExit(f"Reproduction differs in {path.name}")
    saved = json.loads((REFERENCE / "summary.json").read_bytes())
    actual = json.loads((RUN / "summary.json").read_bytes())
    for summary in (saved, actual):
        for record in summary["runtime_and_future_audit"].values():
            for field in (
                "prediction_and_swap_proposals_s",
                "prediction_peak_cpu_rss_mib",
                "future_audit_s",
            ):
                del record[field]
    if actual != saved:
        raise SystemExit("Reproduced summary differs in metrics, swaps or causality")
    print(
        f"Dev counts, {len(files)} prediction/report files, and summary metrics match."
    )


if __name__ == "__main__":
    main()
