from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from dq_gate import check_reconciliation, simulate_orders, split_rows

GRAIN = ["order_day", "currency"]
COMPARED = {"totals": {"revenue": "amount"}, "count": "orders", "source_name": "silver"}


def silver_table(**kwargs):
    orders = simulate_orders(**kwargs)
    return orders, orders.frame.assign(order_day=orders.frame["order_date"].dt.normalize())


def summarise(silver, by=GRAIN, dropna=False):
    return silver.groupby(by, as_index=False, dropna=dropna).agg(
        revenue=("amount", "sum"), orders=("order_id", "size")
    )


def small(amounts, groups=None):
    return pd.DataFrame({"g": groups or ["a"] * len(amounts), "x": amounts})


def failed(report):
    return {result.name: result.rows for result in report.failures}


@pytest.mark.parametrize("seed", range(5))
def test_a_summary_of_every_row_passes(seed):
    _, silver = silver_table(n=1_000, seed=seed)
    report = check_reconciliation(summarise(silver), silver, GRAIN, **COMPARED)
    assert report.passed
    assert len(report.results) == 10


@pytest.mark.parametrize("seed", range(10))
def test_rows_dropped_by_a_join_are_found_in_exactly_their_groups(seed):
    orders, silver = silver_table(n=2_000, faults={"unknown_customer_id": 8}, seed=seed)
    gold = summarise(silver.merge(orders.customers, on="customer_id"))
    lost = silver.iloc[orders.planted["unknown_customer_id"]]
    lost_groups = set(zip(lost["order_day"], lost["currency"]))
    gold_groups = list(zip(gold["order_day"], gold["currency"]))
    expected = tuple(row for row, group in enumerate(gold_groups) if group in lost_groups)

    report = check_reconciliation(gold, silver, GRAIN, **COMPARED)
    found = failed(report)
    assert found["revenue: equals sum of amount in silver"] == expected
    assert found["orders: equals number of silver rows"] == expected
    assert ("table: every group in silver present" in found) == bool(
        lost_groups - set(gold_groups)
    )


def test_an_amount_in_the_wrong_group_is_found_although_the_grand_total_agrees():
    _, silver = silver_table(n=500, seed=0)
    gold = summarise(silver, "currency")
    gold.loc[0, "revenue"] += 10
    gold.loc[2, "revenue"] -= 10
    assert gold["revenue"].sum() == pytest.approx(silver["amount"].sum())
    report = check_reconciliation(gold, silver, "currency", **COMPARED)
    assert failed(report) == {"revenue: equals sum of amount in silver": (0, 2)}


def test_a_group_without_a_summary_row_fails_the_table_and_blocks_the_gate():
    _, silver = silver_table(n=300, seed=0)
    gold = summarise(silver, "currency")
    n_lost = int((silver["currency"] == "GBP").sum())
    gold = gold[gold["currency"] != "GBP"]
    report = check_reconciliation(gold, silver, "currency", **COMPARED)
    (failure,) = report.failures
    assert failure.rows == ()
    assert failure.detail == (
        f"1 of 3 groups missing, with {n_lost} silver rows, such as currency='GBP'"
    )
    assert split_rows(gold, report).accepted.empty


def test_a_null_group_that_a_groupby_left_out_is_found():
    orders, silver = silver_table(n=400, faults={"null_customer_id": 6}, seed=2)
    report = check_reconciliation(
        summarise(silver, "customer_id", dropna=True), silver, "customer_id", **COMPARED
    )
    (failure,) = report.failures
    assert "1 of " in failure.detail
    assert "with 6 silver rows, such as customer_id=None" in failure.detail
    kept = summarise(silver, "customer_id")
    assert check_reconciliation(kept, silver, "customer_id", **COMPARED).passed


@pytest.mark.parametrize("null", [None, np.nan, pd.NA, pd.NaT])
def test_every_kind_of_null_is_the_same_group(null):
    source = pd.DataFrame({"g": pd.Series([None, np.nan, "a"], dtype=object), "x": [1, 2, 3]})
    summary = pd.DataFrame({"g": pd.Series([null, "a"], dtype=object), "total": [3, 3]})
    assert check_reconciliation(summary, source, "g", totals={"total": "x"}).passed


def test_a_summary_row_with_nothing_behind_it_is_found_once():
    summary = pd.DataFrame({"g": ["a", "b"], "total": [3, 9], "n": [2, 1]})
    report = check_reconciliation(summary, small([1, 2]), "g", totals={"total": "x"}, count="n")
    assert failed(report) == {"g: group exists in source": (1,)}


def test_rows_that_share_a_group_are_reported_once_and_not_compared():
    summary = pd.DataFrame({"g": ["a", "b", "a"], "total": [3, 4, 3]})
    source = small([1, 2, 4], ["a", "a", "b"])
    report = check_reconciliation(summary, source, "g", totals={"total": "x"})
    assert failed(report) == {"g: one row per group": (0, 2)}


def test_the_detail_gives_both_numbers_and_the_group():
    summary = pd.DataFrame({"g": ["a"], "total": [2.5], "n": [1]})
    report = check_reconciliation(summary, small([1, 2]), "g", totals={"total": "x"}, count="n")
    assert [result.detail for result in report.failures] == [
        "1 of 1 rows differ, such as 2.5 instead of 3.0 at g='a'",
        "1 of 1 rows differ, such as 1 instead of 2 at g='a'",
    ]


@pytest.mark.parametrize(
    ("total", "tolerance", "passes"),
    [
        (100.005, 0.005, True),
        (99.995, 0.005, True),
        (100.006, 0.005, False),
        (100.0, 0, True),
        (100.001, 0, False),
        (101, 1, True),
        (float("inf"), 1, False),
        ("100", 1, False),
        (None, 1, False),
        (Decimal("100.00"), 0, True),
    ],
)
def test_a_total_may_differ_by_the_tolerance_and_no_more(total, tolerance, passes):
    summary = pd.DataFrame({"g": ["a"], "total": pd.Series([total], dtype=object)})
    report = check_reconciliation(
        summary, small([60, 40]), "g", totals={"total": "x"}, tolerance=tolerance
    )
    assert report.passed == passes


def test_the_tolerance_does_not_cover_counts():
    summary = pd.DataFrame({"g": ["a"], "n": [3]})
    report = check_reconciliation(summary, small([1, 2]), "g", count="n", tolerance=5)
    assert failed(report) == {"n: equals number of source rows": (0,)}


def test_the_order_of_the_source_does_not_change_the_answer():
    amounts = [1e16, 1.0, -1e16, 1.0]
    summary = pd.DataFrame({"g": ["a"], "total": [2.0]})
    for order in (amounts, amounts[::-1], sorted(amounts)):
        assert check_reconciliation(
            summary, small(order), "g", totals={"total": "x"}, tolerance=0
        ).passed


@pytest.mark.parametrize(("total", "passes"), [(0, True), (None, True), (5, False)])
def test_a_group_with_only_null_amounts_adds_up_to_zero_or_null(total, passes):
    summary = pd.DataFrame({"g": ["a"], "total": pd.Series([total], dtype=object), "n": [2]})
    source = small([None, np.nan])
    report = check_reconciliation(summary, source, "g", totals={"total": "x"}, count="n")
    assert report.passed == passes


@pytest.mark.parametrize("value", ["7", float("inf"), True])
def test_source_values_that_cannot_be_added_are_reported_instead_of_the_total(value):
    source = pd.DataFrame({"g": ["a", "a"], "x": pd.Series([1, value], dtype=object)})
    summary = pd.DataFrame({"g": ["a"], "total": [1], "n": [2]})
    report = check_reconciliation(summary, source, "g", totals={"total": "x"}, count="n")
    (failure,) = report.failures
    assert failure.name == "table: x in source can be added"
    assert failure.detail == f"1 of 2 source rows cannot be added, such as {value!r}"


def test_missing_and_repeated_columns_are_reported_alone():
    summary = pd.DataFrame([["a", 1, 1]], columns=["g", "total", "total"])
    report = check_reconciliation(
        summary, small([1]), "g", totals={"total": "y"}, source_name="silver"
    )
    assert [str(result) for result in report.failures] == [
        "table: summary column names unique: repeated total",
        "table: silver columns present: missing y",
    ]
    assert len(report.results) == 4


def test_empty_tables():
    summary = pd.DataFrame({"g": ["a"], "total": [1]})
    source = small([1])
    totals = {"total": "x"}
    assert check_reconciliation(summary[:0], source[:0], "g", totals=totals).passed
    lost = check_reconciliation(summary[:0], source, "g", totals=totals)
    assert lost.failures[0].detail == "1 of 1 groups missing, with 1 source row, such as g='a'"
    invented = check_reconciliation(summary, source[:0], "g", totals=totals)
    assert failed(invented) == {"g: group exists in source": (0,)}


def test_row_positions_do_not_depend_on_the_index_and_nothing_is_changed():
    summary = pd.DataFrame({"g": ["a", "b"], "total": [3, 9]}, index=[7, 7])
    source = small([1, 2, 4], ["a", "a", "b"]).set_index(pd.Index([5, 5, 5]))
    before = summary.copy(), source.copy()
    report = check_reconciliation(summary, source, "g", totals={"total": "x"})
    assert report.failures[0].rows == (1,)
    pd.testing.assert_frame_equal(summary, before[0])
    pd.testing.assert_frame_equal(source, before[1])


@pytest.mark.parametrize(
    ("by", "options", "message"),
    [
        ([], {"count": "n"}, "at least one grouping column"),
        (["g", "g"], {"count": "n"}, "twice"),
        ("g", {}, "nothing to compare"),
        ("g", {"totals": {"n": "x"}, "count": "n"}, "both a total and the count"),
        ("g", {"count": "g"}, "grouping column cannot be"),
        ("g", {"count": "n", "tolerance": -1}, "tolerance"),
        ("g", {"count": "n", "tolerance": float("nan")}, "tolerance"),
    ],
)
def test_bad_arguments_are_refused(by, options, message):
    summary = pd.DataFrame({"g": ["a"], "n": [1]})
    with pytest.raises(ValueError, match=message):
        check_reconciliation(summary, small([1]), by, **options)
