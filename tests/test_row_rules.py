from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from dq_gate import FAULTS, Compare, Product, check_rows, simulate_orders

AMOUNT = Product("amount", ["quantity", "unit_price"])


def broken_rows(columns, rule):
    """Positions the rule flags in a table made from ``columns``."""
    return list(check_rows(pd.DataFrame(columns), [rule]).results[-1].rows)


def objects(*values):
    return pd.Series(values, dtype=object)


def test_clean_orders_add_up():
    report = check_rows(simulate_orders(n=5_000, seed=0).frame, [AMOUNT])
    assert report.passed
    assert len(report.results) == 2 + 1


def test_amounts_that_do_not_add_up_are_exactly_the_planted_rows():
    # Negative quantities are planted too: their amounts still add up.
    orders = simulate_orders(n=1_000, faults={name: 10 for name in FAULTS}, seed=1)
    report = check_rows(orders.frame, [AMOUNT])
    assert [result.column for result in report.failures] == ["amount"]
    np.testing.assert_array_equal(report.failures[0].rows, orders.planted["amount_mismatch"])


def test_a_comparison_finds_exactly_the_planted_rows():
    # A clean order costs at least one unit, so only a negative quantity breaks this.
    orders = simulate_orders(n=1_000, faults={name: 10 for name in FAULTS}, seed=2)
    report = check_rows(orders.frame, [Compare("unit_price", "<=", "amount")])
    np.testing.assert_array_equal(report.failures[0].rows, orders.planted["negative_quantity"])


def test_a_difference_as_large_as_the_tolerance_is_allowed():
    assert 8.005 - 8 > 0.005  # so a plain comparison would refuse the first row
    table = {"p": [8.005, 7.995, 8.006, 7.994], "a": [8] * 4, "b": [1.0] * 4}
    assert broken_rows(table, Product("p", ["a", "b"])) == [2, 3]
    assert broken_rows(table, Product("p", ["a", "b"], tolerance=0)) == [0, 1, 2, 3]
    assert broken_rows(table, Product("p", ["a", "b"], tolerance=0.01)) == []


def test_zero_tolerance_forgives_floating_point_only():
    assert 0.1 * 3 != 0.3
    table = {"p": [0.3, 0.3001], "a": [0.1, 0.1], "b": [3, 3]}
    assert broken_rows(table, Product("p", ["a", "b"], tolerance=0)) == [1]


def test_a_product_can_have_more_than_two_factors_and_repeat_one():
    table = {"p": [24, 25], "a": [2, 2], "b": [3, 3], "c": [4, 4]}
    assert broken_rows(table, Product("p", ["a", "b", "c"])) == [1]
    assert broken_rows({"p": [9, 6], "a": [3, 3]}, Product("p", ["a", "a"])) == [1]


def test_values_that_are_not_numbers_break_a_product():
    table = {
        "p": objects(6, "6", 6, Decimal("6"), Decimal("7")),
        "a": objects(2, 2, "2", 2, 2),
        "b": [3, 3, 3, 3, 3],
    }
    assert broken_rows(table, Product("p", ["a", "b"])) == [1, 2, 4]


@pytest.mark.parametrize(
    ("comparison", "expected"),
    [
        ("<", [1, 2]),
        ("<=", [2]),
        ("==", [0, 2]),
        ("!=", [1]),
        (">=", [0]),
        (">", [0, 1]),
    ],
)
def test_each_comparison(comparison, expected):
    table = {"x": [1, 2, 3], "y": [2, 2, 2]}
    assert broken_rows(table, Compare("x", comparison, "y")) == expected


def test_dates_are_compared_and_text_is_never_read_as_a_date():
    shipped = pd.to_datetime(["2026-01-02", "2026-01-02", "2026-01-02"])
    ordered = objects(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-03"), "2026-01-01")
    table = {"ordered": ordered, "shipped": shipped}
    assert broken_rows(table, Compare("ordered", "<=", "shipped")) == [1, 2]


def test_a_date_with_a_timezone_cannot_be_ordered_against_one_without():
    days = pd.to_datetime(["2026-01-01", "2026-01-02"])
    table = {"x": days, "y": days.tz_localize("UTC")}
    assert broken_rows(table, Compare("x", "<=", "y")) == [0, 1]


def test_categorical_columns_are_compared_by_value():
    table = {"x": pd.Categorical([1, 9]), "y": pd.Categorical([5, 6])}
    assert broken_rows(table, Compare("x", "<", "y")) == [1]
    table = {"p": pd.Categorical([6, 7]), "a": [2, 2], "b": [3, 3]}
    assert broken_rows(table, Product("p", ["a", "b"])) == [1]


@pytest.mark.parametrize("dtype", ["float64", "Float64", "object"])
def test_a_row_with_a_null_in_any_column_used_breaks_no_rule(dtype):
    columns = {"p": [None, 9, 9, 9], "a": [2, None, 2, 2], "b": [3, 3, None, 3]}
    table = {name: pd.Series(values, dtype=dtype) for name, values in columns.items()}
    assert broken_rows(table, Product("p", ["a", "b"])) == [3]
    assert broken_rows(table, Compare("p", "<", "a")) == [2, 3]


def test_the_report_shows_every_value_of_the_first_broken_row():
    frame = pd.DataFrame({"p": [6, 8], "a": [2, 2], "b": [3.0, 3.5]}, index=[4, 4])
    report = check_rows(frame, [Product("p", ["a", "b"]), Compare("p", "<", "a")])
    assert str(report) == (
        "FAILED: 2 of 4 checks passed on 2 rows\n"
        "  p: equals a * b: 1 of 2 rows break the rule, such as p=8, a=2, b=3.5\n"
        "    at rows 1\n"
        "  p: < a: 2 of 2 rows break the rule, such as p=6, a=2\n"
        "    at rows 0, 1"
    )


def test_rules_that_use_missing_or_repeated_columns_are_not_run():
    frame = pd.DataFrame([[1, 0, 0, 0]], columns=["a", "b", "b", "d"])
    rules = [Compare("a", "<", "b"), Product("a", ["c", "d"]), Compare("a", "<", "d")]
    assert [(result.column, result.detail) for result in check_rows(frame, rules).failures] == [
        (None, "missing c"),
        (None, "repeated b"),
        ("a", "1 of 1 rows break the rule, such as a=1, d=0"),
    ]


def test_an_empty_table_passes():
    rules = [AMOUNT, Compare("unit_price", "<=", "amount")]
    assert check_rows(simulate_orders(n=0).frame, rules).passed


def test_the_table_is_not_changed():
    orders = simulate_orders(n=50, faults={"amount_mismatch": 5}, seed=3)
    before = orders.frame.copy()
    check_rows(orders.frame, [AMOUNT])
    pd.testing.assert_frame_equal(orders.frame, before)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Product("p", "ab"), "must be a list"),
        (lambda: Product("p", ["a"]), "at least two factors"),
        (lambda: Product("p", ["a", "b"], tolerance=-1), "zero or more"),
        (lambda: Product("p", ["a", "b"], tolerance=float("nan")), "zero or more"),
        (lambda: Compare("a", "=<", "b"), "unknown comparison"),
        (lambda: Compare("a", "<", "a"), "compared with itself"),
    ],
)
def test_bad_rules_are_refused(make, message):
    with pytest.raises(ValueError, match=message):
        make()
