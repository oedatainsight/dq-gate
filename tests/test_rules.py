from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from dq_gate import CURRENCIES, FAULTS, InRange, Matches, OneOf, check_values, simulate_orders


def broken_rows(values, rule):
    """Positions a rule for column ``x`` flags in a one-column table."""
    return list(check_values(pd.DataFrame({"x": values}), [rule]).results[-1].rows)


def order_rules(orders):
    return {
        "negative_quantity": InRange("quantity", minimum=1),
        "unknown_currency": OneOf("currency", CURRENCIES),
        "future_order_date": InRange("order_date", maximum=orders.loaded_at),
    }


def test_clean_orders_keep_every_rule():
    orders = simulate_orders(n=1_000, seed=0)
    report = check_values(orders.frame, list(order_rules(orders).values()))
    assert report.passed
    assert len(report.results) == 2 + 3


def test_each_rule_finds_exactly_the_rows_planted_for_it():
    # Every fault is planted, so a rule that flagged another fault's rows would show.
    orders = simulate_orders(n=1_000, faults={name: 10 for name in FAULTS}, seed=1)
    for fault, rule in order_rules(orders).items():
        report = check_values(orders.frame, [rule])
        assert [result.column for result in report.failures] == [rule.column]
        np.testing.assert_array_equal(report.failures[0].rows, orders.planted[fault])


def test_a_pattern_finds_exactly_the_planted_rows():
    orders = simulate_orders(n=1_000, faults={"unknown_currency": 10}, seed=2)
    codes = orders.frame["currency"].replace("XXX", "usd").rename("x")
    np.testing.assert_array_equal(
        broken_rows(codes, Matches("x", "[A-Z]{3}")), orders.planted["unknown_currency"]
    )


@pytest.mark.parametrize(
    ("rule", "expected"),
    [
        (InRange("x", minimum=2), [0]),
        (InRange("x", maximum=2), [2, 3]),
        (InRange("x", minimum=2, maximum=3), [0, 3]),
        (InRange("x", minimum=2, maximum=2), [0, 2, 3]),
    ],
)
def test_both_ends_of_a_range_are_included(rule, expected):
    assert broken_rows([1, 2, 3, 4], rule) == expected


@pytest.mark.parametrize(
    "rule",
    [InRange("x", minimum=0), OneOf("x", [1.0]), Matches("x", "a")],
    ids=["range", "list", "pattern"],
)
def test_nulls_break_no_rule(rule):
    assert broken_rows([None, None], rule) == []
    assert broken_rows(pd.array([None, None], dtype="Float64"), rule) == []


def test_nulls_do_not_shift_the_rows_reported():
    assert broken_rows([None, 5.0, None, -5.0], InRange("x", minimum=0)) == [3]


def test_values_that_cannot_be_compared_are_out_of_range():
    values = pd.Series([5, "5", None, Decimal("0.5"), Decimal("5.5")], dtype=object)
    assert broken_rows(values, InRange("x", minimum=1)) == [1, 3]
    assert broken_rows(["1", "2"], InRange("x", minimum=0, maximum=9)) == [0, 1]


def test_listed_values_match_exactly():
    assert broken_rows(["USD", "usd", " USD", "USD "], OneOf("x", ["USD"])) == [1, 2, 3]
    assert broken_rows(pd.Series([1, "1"], dtype=object), OneOf("x", [1])) == [1]


def test_a_pattern_must_match_the_whole_text():
    values = ["AB-12", "AB-123", "xAB-12", "AB-12\n", ""]
    assert broken_rows(values, Matches("x", r"[A-Z]{2}-\d{2}")) == [1, 2, 3, 4]
    # Without care, only one side of an alternative would be tied to the end.
    assert broken_rows(["cat", "dog", "cats", "hotdog"], Matches("x", "cat|dog")) == [2, 3]


def test_values_that_are_not_text_match_no_pattern():
    assert broken_rows(pd.Series(["12", 12, None], dtype=object), Matches("x", r"\d+")) == [1]


def test_categorical_columns_are_checked_by_value():
    values = pd.Categorical([1, 5, 9])
    assert broken_rows(values, InRange("x", maximum=5)) == [2]
    assert broken_rows(values, OneOf("x", [1, 9])) == [1]


def test_several_rules_on_one_column_are_reported_separately():
    frame = pd.DataFrame({"code": ["AB", "ZZ", "abc"]}, index=[4, 4, 4])
    report = check_values(frame, [Matches("code", "[A-Z]{2}"), OneOf("code", ["AB", "abc"])])
    assert [result.rows for result in report.failures] == [(2,), (1,)]
    assert str(report) == (
        "FAILED: 2 of 4 checks passed on 3 rows\n"
        "  code: matches [A-Z]{2}: 1 of 3 rows break the rule, such as 'abc'\n"
        "    at rows 2\n"
        "  code: one of AB, abc: 1 of 3 rows break the rule, such as 'ZZ'\n"
        "    at rows 1"
    )


def test_rules_for_missing_and_repeated_columns_are_not_run():
    frame = pd.DataFrame([[0, 0, 0]], columns=["a", "b", "b"])
    report = check_values(frame, [InRange(name, minimum=1) for name in ["a", "b", "c", "c"]])
    assert [(result.column, result.detail) for result in report.failures] == [
        (None, "missing c"),
        (None, "repeated b"),
        ("a", "1 of 1 rows break the rule, such as 0"),
    ]


def test_an_empty_table_passes():
    orders = simulate_orders(n=0)
    assert check_values(orders.frame, list(order_rules(orders).values())).passed


def test_the_table_is_not_changed():
    orders = simulate_orders(n=50, faults={"negative_quantity": 5}, seed=3)
    before = orders.frame.copy()
    check_values(orders.frame, list(order_rules(orders).values()))
    pd.testing.assert_frame_equal(orders.frame, before)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: InRange("x"), "needs a minimum or a maximum"),
        (lambda: InRange("x", minimum=2, maximum=1), "minimum above its maximum"),
        (lambda: InRange("x", minimum=float("nan")), "null bound"),
        (lambda: OneOf("x", []), "is empty"),
        (lambda: OneOf("x", "USD"), "must be a list"),
        (lambda: Matches("x", "[A-Z"), "not a valid regular expression"),
    ],
)
def test_bad_rules_are_refused(make, message):
    with pytest.raises(ValueError, match=message):
        make()
