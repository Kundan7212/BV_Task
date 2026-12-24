from spatialmem.eval.metrics import Outcome
from spatialmem.eval.repair_scores import report
from spatialmem.eval.risk import Scored


def test_matched_coverage_uses_raw_rank_before_operating_threshold() -> None:
    rows = [
        Scored(
            "one" if i < 3 else "two",
            "same_object",
            0.5,
            Outcome(True, True, True if i != 2 else "unknown"),
        )
        for i in range(5)
    ]
    result = report(rows, 0.9, ("one", "two"))
    row = result["same_object"]
    assert isinstance(row, dict)
    assert row["operating"]["coverage"] == 0.0
    assert row["matched"]["0.6"]["answered"] == 3
    assert row["matched"]["0.8"]["answered"] == 4
    assert row["matched"]["0.8"]["coverage"] == 0.8
