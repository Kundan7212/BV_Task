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


def test_strict_accuracy_charges_answered_unanswerable_queries() -> None:
    rows = [
        Scored("one", "same_object", 0.9, Outcome(True, False, True)),
        Scored("one", "same_object", 0.8, Outcome(False, False, "unknown")),
        Scored("two", "same_object", 0.7, Outcome(False, True, False)),
        Scored("two", "same_object", 0.6, Outcome(True, True, False)),
        Scored("two", "same_object", 0.5, Outcome(True, True, True)),
    ]
    group = report(rows, 0.7, ("one", "two"))["same_object"]
    assert isinstance(group, dict)
    assert group["operating"]["strict_accuracy"] == 0.5
    assert group["operating"]["accuracy"] == 1.0
    assert group["operating"]["correct_abstentions"] == 1
    assert group["matched"]["0.8"]["strict_accuracy"] == 0.5
    assert group["matched"]["0.8"]["accuracy"] == 0.75
