import numpy as np
import pandas as pd
import pytest

from dq_gate import (
    CURRENCIES,
    FAULTS,
    REASON_COLUMN,
    Column,
    InRange,
    OneOf,
    Policy,
    Product,
    Schema,
    apply_policies,
    check_freshness,
    check_key,
    check_reference,
    check_rows,
    check_schema,
    check_values,
    check_volume,
    simulate_orders,
    split_rows,
)

SCHEMA = Schema(
    [
        Column("order_id", "integer"),
        Column("customer_id", "integer"),
        Column("order_date", "datetime"),
        Column("quantity", "integer"),
        Column("unit_price", "number"),
        Column("currency", "string"),
        Column("amount", "number"),
    ]
)

REASON_FOR = {
    "null_customer_id": "customer_id: not null",
    "unknown_customer_id": "customer_id: exists in customers",
    "duplicate_order_id": "order_id: key unique",
    "negative_quantity": "quantity: at least 1",
    "unknown_currency": "currency: one of EUR, GBP, USD",
    "future_order_date": "order_date: at most 2026-01-31 00:00:00",
    "amount_mismatch": "amount: equals quantity * unit_price",
}


def all_reports(frame, orders):
    values = [
        InRange("quantity", minimum=1),
        InRange("order_date", maximum=orders.loaded_at),
        OneOf("currency", CURRENCIES),
    ]
    return [
        check_schema(frame, SCHEMA),
        check_key(frame, "order_id"),
        check_reference(frame, "customer_id", orders.customers, parent_name="customers"),
        check_values(frame, values),
        check_rows(frame, [Product("amount", ["quantity", "unit_price"])]),
    ]


def numbers_report(values, **policy):
    report = check_values(pd.DataFrame({"x": values}), [InRange("x", minimum=0)])
    return apply_policies(report, [Policy("x", **policy)]) if policy else report


@pytest.mark.parametrize("seed", range(5))
def test_exactly_the_planted_rows_are_quarantined_with_the_right_reason(seed):
    counts = {name: 3 + position for position, name in enumerate(FAULTS)}
    orders = simulate_orders(n=500, faults=counts, seed=seed)
    split = split_rows(orders.frame, all_reports(orders.frame, orders))

    # Both orders that share a number are held back, the copied one included.
    ids = orders.frame["order_id"]
    copied = np.flatnonzero(ids.duplicated(keep=False))
    planted = np.concatenate(list(orders.planted.values()))
    expected = np.union1d(planted, copied)
    np.testing.assert_array_equal(split.quarantined.index, expected)
    np.testing.assert_array_equal(split.accepted.index, np.setdiff1d(range(500), expected))

    for fault, rows in orders.planted.items():
        assert (split.quarantined.loc[rows, REASON_COLUMN] == REASON_FOR[fault]).all()
    counts["duplicate_order_id"] *= 2
    assert split.reasons == {REASON_FOR[name]: count for name, count in counts.items()}


def test_the_accepted_rows_pass_the_same_checks():
    orders = simulate_orders(n=500, faults={name: 5 for name in FAULTS}, seed=1)
    accepted = split_rows(orders.frame, all_reports(orders.frame, orders)).accepted
    assert all(report.passed for report in all_reports(accepted, orders))


def test_the_two_parts_together_are_the_table():
    orders = simulate_orders(n=200, faults={"negative_quantity": 20}, seed=2)
    frame = orders.frame.set_index(np.repeat(np.arange(100), 2))  # labels that repeat
    before = frame.copy()
    split = split_rows(frame, all_reports(frame, orders))

    bad = np.isin(np.arange(200), orders.planted["negative_quantity"])
    pd.testing.assert_frame_equal(split.accepted, before[~bad])
    pd.testing.assert_frame_equal(split.quarantined.drop(columns=REASON_COLUMN), before[bad])
    pd.testing.assert_frame_equal(frame, before)

    split.accepted["quantity"] = 0
    pd.testing.assert_frame_equal(frame, before)


def test_a_row_with_two_problems_is_quarantined_once_with_both_reasons():
    frame = pd.DataFrame({"a": [1, -1, -1], "b": [1, 1, -1]})
    report = check_values(frame, [InRange("a", minimum=0), InRange("b", minimum=0)])
    split = split_rows(frame, report)
    assert split.quarantined[REASON_COLUMN].tolist() == [
        "a: at least 0",
        "a: at least 0; b: at least 0",
    ]
    assert split.reasons == {"a: at least 0": 2, "b: at least 0": 1}


def test_the_same_reason_from_two_reports_is_given_once():
    values = [1, -1]
    split = split_rows(pd.DataFrame({"x": values}), [numbers_report(values)] * 2)
    assert split.quarantined[REASON_COLUMN].tolist() == ["x: at least 0"]


@pytest.mark.parametrize(
    ("policy", "held"),
    [
        ({"tolerance": 0.5}, [1]),
        ({"tolerance": 0.1}, [1]),
        ({"severity": "warn"}, []),
        ({"severity": "warn", "tolerance": 0.5}, []),
    ],
)
def test_tolerated_rows_are_held_back_and_warned_ones_are_not(policy, held):
    values = [1, -1, 1, 1]
    split = split_rows(pd.DataFrame({"x": values}), numbers_report(values, **policy))
    assert split.quarantined.index.tolist() == held


def test_a_missing_column_holds_back_every_row():
    orders = simulate_orders(n=50, faults={"negative_quantity": 1}, seed=3)
    frame = orders.frame.drop(columns="currency")
    reports = [
        check_schema(frame, SCHEMA),
        check_values(frame, [InRange("quantity", minimum=1)]),
    ]
    split = split_rows(frame, reports)
    assert (len(split.accepted), len(split.quarantined)) == (0, 50)
    assert [result.name for result in split.blockers] == ["table: columns present"]

    missing = "table: columns present: missing currency"
    reasons = split.quarantined[REASON_COLUMN]
    row = orders.planted["negative_quantity"][0]
    assert reasons[row] == f"{missing}; quantity: at least 1"
    assert (reasons.drop(row) == missing).all()


def test_stale_and_short_loads_are_held_back_unless_they_only_warn():
    frame = simulate_orders(n=50, seed=4).frame
    stale = check_freshness(frame, "order_date", as_of="2026-03-01", max_age="1D")
    short = check_volume(frame, [100], max_change=0.2)
    split = split_rows(frame, [stale, short])
    assert split.accepted.empty
    assert [result.column for result in split.blockers] == ["order_date", None]

    stale = apply_policies(stale, [Policy("order_date", severity="warn")])
    short = apply_policies(short, [Policy(None, severity="warn")])
    split = split_rows(frame, [stale, short])
    assert split.quarantined.empty
    assert split.blockers == ()


def test_a_clean_table_goes_through_whole():
    orders = simulate_orders(n=100, seed=5)
    split = split_rows(orders.frame, all_reports(orders.frame, orders))
    pd.testing.assert_frame_equal(split.accepted, orders.frame)
    assert list(split.quarantined.columns) == [*orders.frame.columns, REASON_COLUMN]
    assert str(split) == "100 of 100 rows accepted, 0 quarantined"


def test_an_empty_table_can_still_be_blocked():
    frame = simulate_orders(n=0).frame
    split = split_rows(frame, check_volume(frame, [100], max_change=0.2))
    assert len(split.accepted) == len(split.quarantined) == 0
    assert len(split.blockers) == 1


def test_the_reason_column_can_be_renamed_but_never_overwrites_one():
    values = [1, -1]
    frame = pd.DataFrame({"x": values, REASON_COLUMN: ["old", "old"]})
    with pytest.raises(ValueError, match="already has a column"):
        split_rows(frame, numbers_report(values))
    split = split_rows(frame, numbers_report(values), reason_column="why")
    assert split.quarantined.iloc[0].tolist() == [-1, "old", "x: at least 0"]


def test_reports_that_cannot_belong_to_the_table_are_refused():
    frame = pd.DataFrame({"x": [1, -1]})
    with pytest.raises(ValueError, match="report on 3 rows"):
        split_rows(frame, [numbers_report([1, -1]), numbers_report([1, 1, 1])])
    with pytest.raises(ValueError, match="at least one report"):
        split_rows(frame, [])
