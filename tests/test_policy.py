import numpy as np
import pandas as pd
import pytest

from dq_gate import (
    FAULTS,
    Column,
    InRange,
    OneOf,
    Policy,
    Schema,
    apply_policies,
    check_key,
    check_schema,
    check_values,
    simulate_orders,
)

CURRENCY = OneOf("currency", ["EUR", "GBP", "USD"])
QUANTITY = InRange("quantity", minimum=1)


def numbers_report(n_bad, n_rows):
    """A report on ``n_rows`` numbers, of which the first ``n_bad`` are negative."""
    values = np.ones(n_rows)
    values[:n_bad] = -1
    return check_values(pd.DataFrame({"x": values}), [InRange("x", minimum=0)])


def columns(results):
    return [result.column for result in results]


def test_a_warning_does_not_fail_the_table_and_keeps_its_rows():
    orders = simulate_orders(n=1_000, faults={name: 10 for name in FAULTS}, seed=1)
    report = check_values(orders.frame, [QUANTITY, CURRENCY])
    assert columns(report.failures) == ["quantity", "currency"]

    judged = apply_policies(report, [Policy("currency", severity="warn")])
    assert not judged.passed
    assert columns(judged.failures) == ["quantity"]
    assert columns(judged.warnings) == ["currency"]
    np.testing.assert_array_equal(judged.warnings[0].rows, orders.planted["unknown_currency"])

    both = [Policy("currency", severity="warn"), Policy("quantity", severity="warn")]
    judged = apply_policies(report, both)
    assert judged.passed
    assert columns(judged.warnings) == ["quantity", "currency"]


@pytest.mark.parametrize(("planted", "passes"), [(0, True), (9, True), (10, True), (11, False)])
def test_the_tolerance_is_the_last_share_accepted(planted, passes):
    orders = simulate_orders(n=1_000, faults={"unknown_currency": planted}, seed=2)
    report = check_values(orders.frame, [CURRENCY])
    judged = apply_policies(report, [Policy("currency", tolerance=0.01)])
    assert judged.passed == passes
    assert columns(judged.tolerated) == (["currency"] if passes and planted else [])
    np.testing.assert_array_equal(judged.results[-1].rows, orders.planted["unknown_currency"])


def test_the_limit_is_exact_for_every_whole_percentage():
    assert 0.29 * 100 < 29  # so multiplying would refuse 29 bad rows of 100
    for percent in range(1, 100):
        policy = [Policy("x", tolerance=percent / 100)]
        assert apply_policies(numbers_report(percent, 100), policy).passed
        assert not apply_policies(numbers_report(percent + 1, 100), policy).passed


def test_a_warning_can_have_a_tolerance():
    policy = [Policy("x", severity="warn", tolerance=0.1)]
    within = apply_policies(numbers_report(1, 10), policy)
    beyond = apply_policies(numbers_report(2, 10), policy)
    assert within.passed and beyond.passed
    assert (len(within.warnings), len(within.tolerated)) == (0, 1)
    assert (len(beyond.warnings), len(beyond.tolerated)) == (1, 0)


def test_a_policy_for_one_check_wins_over_one_for_the_column():
    frame = pd.DataFrame({"x": [None, "a", 1, 2]}, dtype=object)
    report = check_schema(frame, Schema([Column("x", "integer")]))
    assert [result.check for result in report.failures] == ["not null", "type is integer"]

    policies = [Policy("x", severity="warn"), Policy("x", "not null", tolerance=0.25)]
    for order in (policies, policies[::-1]):
        judged = apply_policies(report, order)
        assert [result.check for result in judged.tolerated] == ["not null"]
        assert [result.check for result in judged.warnings] == ["type is integer"]


def test_checks_on_the_table_can_warn():
    frame = simulate_orders(n=10, seed=3).frame[["order_id", "currency"]]
    report = check_schema(frame, Schema([Column("order_id", "integer")]))
    assert not report.passed
    judged = apply_policies(report, [Policy(None, "no unexpected columns", severity="warn")])
    assert judged.passed
    assert judged.warnings[0].detail == "unexpected currency"


def test_a_composite_key_is_named_as_in_the_report():
    frame = pd.DataFrame({"a": [1, 1, 2, 3], "b": [1, 1, 1, 1]})
    judged = apply_policies(check_key(frame, ["a", "b"]), [Policy("a + b", tolerance=0.5)])
    assert judged.passed
    assert judged.tolerated[0].rows == (0, 1)


def test_policies_that_match_nothing_are_refused():
    report = numbers_report(0, 10)
    with pytest.raises(ValueError, match="y: every check"):
        apply_policies(report, [Policy("y", severity="warn")])
    with pytest.raises(ValueError, match="x: at least 1"):
        apply_policies(report, [Policy("x", "at least 1", severity="warn")])


def test_a_policy_for_a_missing_column_does_not_hide_that_it_is_missing():
    frame = simulate_orders(n=10, seed=4).frame.drop(columns="currency")
    report = check_values(frame, [QUANTITY, CURRENCY])
    judged = apply_policies(report, [Policy("currency", severity="warn", tolerance=0.5)])
    assert not judged.passed
    assert [result.detail for result in judged.failures] == ["missing currency"]


def test_policies_can_be_applied_again_and_the_first_report_is_unchanged():
    report = numbers_report(2, 10)
    tolerant = apply_policies(report, [Policy("x", tolerance=0.5)])
    assert tolerant.passed and not report.passed
    assert apply_policies(tolerant, [Policy("x")]) == report
    assert apply_policies(tolerant, []) == tolerant


def test_the_report_lists_failures_then_warnings_then_what_was_tolerated():
    frame = pd.DataFrame({"a": [-1, 1, 1, 1], "b": [-1, -1, 1, 1], "c": [1, -1, -1, 1]})
    report = check_values(frame, [InRange(name, minimum=0) for name in "abc"])
    policies = [
        Policy("a", tolerance=0.25),
        Policy("b", severity="warn"),
        Policy("c", tolerance=0.07),
    ]
    assert str(apply_policies(report, policies)) == (
        "FAILED: 3 of 5 checks passed on 4 rows\n"
        "  c: at least 0: 2 of 4 rows break the rule, such as -1 (7% allowed)\n"
        "    at rows 1, 2\n"
        "  warning: b: at least 0: 2 of 4 rows break the rule, such as -1\n"
        "    at rows 0, 1\n"
        "  tolerated: a: at least 0: 1 of 4 rows break the rule, such as -1 (25% allowed)\n"
        "    at rows 0"
    )


def test_an_empty_table_passes():
    report = check_values(simulate_orders(n=0).frame, [CURRENCY])
    assert apply_policies(report, [Policy("currency", tolerance=0.01)]).passed


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Policy("x", severity="error"), "unknown severity"),
        (lambda: Policy("x", tolerance=-0.1), "share of rows"),
        (lambda: Policy("x", tolerance=1), "share of rows"),
        (lambda: Policy("x", tolerance=float("nan")), "share of rows"),
        (lambda: Policy(None, tolerance=0.1), "no rows to tolerate"),
        (lambda: apply_policies(numbers_report(0, 1), [Policy("x")] * 2), "more than one policy"),
    ],
)
def test_bad_policies_are_refused(make, message):
    with pytest.raises(ValueError, match=message):
        make()
