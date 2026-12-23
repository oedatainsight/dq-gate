import datetime
import re
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dq_gate import TYPES, Column, Schema, check_schema, simulate_orders

ORDERS = Schema(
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


def failed(report):
    return [(result.column, result.check) for result in report.failures]


def wrong_rows(values, type_):
    """Positions the type check flags in a one-column table."""
    report = check_schema(pd.DataFrame({"x": values}), Schema([Column("x", type_, nullable=True)]))
    return list(report.results[-1].rows)


def test_a_clean_table_passes_every_check():
    report = check_schema(simulate_orders(n=1_000, seed=0).frame, ORDERS)
    assert report.passed
    assert report.failures == ()
    assert len(report.results) == 3 + 2 * len(ORDERS.columns)


def test_nulls_are_found_in_exactly_the_planted_rows():
    orders = simulate_orders(n=1_000, faults={"null_customer_id": 12}, seed=1)
    report = check_schema(orders.frame, ORDERS)
    # The nulls make the column float, which must not count as a wrong type.
    assert failed(report) == [("customer_id", "not null")]
    np.testing.assert_array_equal(report.failures[0].rows, orders.planted["null_customer_id"])


def test_faults_that_are_not_about_the_schema_pass_it():
    faults = {"negative_quantity": 5, "unknown_currency": 5, "amount_mismatch": 5}
    assert check_schema(simulate_orders(n=100, faults=faults, seed=2).frame, ORDERS).passed


def test_nullable_columns_may_hold_nulls():
    orders = simulate_orders(n=100, faults={"null_customer_id": 5}, seed=3)
    columns = [
        Column(c.name, c.type, nullable=c.name == "customer_id") for c in ORDERS.columns
    ]
    assert check_schema(orders.frame, Schema(columns)).passed


def test_missing_and_unexpected_columns_are_named():
    frame = simulate_orders(n=50, seed=4).frame.rename(columns={"amount": "total"})
    report = check_schema(frame, ORDERS)
    assert failed(report) == [(None, "columns present"), (None, "no unexpected columns")]
    assert [result.detail for result in report.failures] == ["missing amount", "unexpected total"]


def test_extra_columns_can_be_allowed():
    frame = simulate_orders(n=50, seed=4).frame.assign(source="web")
    assert not check_schema(frame, ORDERS).passed
    assert check_schema(frame, Schema(ORDERS.columns, allow_extra=True)).passed


def test_a_repeated_column_is_reported_and_not_checked_further():
    frame = pd.DataFrame([[1, None]], columns=["x", "x"])
    report = check_schema(frame, Schema([Column("x", "integer")]))
    assert failed(report) == [(None, "column names unique")]


def test_column_order_does_not_matter():
    frame = simulate_orders(n=50, seed=5).frame
    assert check_schema(frame[frame.columns[::-1]], ORDERS).passed


@pytest.mark.parametrize("wrapped", [False, True], ids=["own dtype", "object dtype"])
@pytest.mark.parametrize(
    ("values", "accepted"),
    [
        ([1, 2], {"integer", "number"}),
        ([1.0, 2.0], {"integer", "number"}),
        ([1.5, 2.5], {"number"}),
        ([float("inf"), float("-inf")], {"number"}),
        (["1", "2"], {"string"}),
        ([True, False], {"boolean"}),
        ([pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02")], {"datetime"}),
    ],
)
def test_each_type_accepts_only_its_own_values(values, accepted, wrapped):
    column = pd.Series(values, dtype=object) if wrapped else pd.Series(values)
    for type_ in TYPES:
        assert wrong_rows(column, type_) == ([] if type_ in accepted else [0, 1]), type_


@pytest.mark.parametrize(
    ("values", "type_"),
    [
        (pd.array([1, None], dtype="Int64"), "integer"),
        (pd.array([1.0, None], dtype="Float64"), "integer"),
        (pd.array([True, None], dtype="boolean"), "boolean"),
        (pd.array(["a", None], dtype="string"), "string"),
        (pd.Categorical(["a", None]), "string"),
        (pd.Categorical([1, None]), "integer"),
        (pd.to_datetime(["2026-01-01", None], utc=True), "datetime"),
        ([Decimal("1.10"), None], "number"),
        ([datetime.datetime(3026, 1, 1), None], "datetime"),
        ([None, None], "string"),
    ],
)
def test_other_ways_pandas_stores_a_type_are_accepted(values, type_):
    assert wrong_rows(values, type_) == []


def test_mixed_columns_flag_only_the_wrong_values():
    values = pd.Series([1, "2", None, True, 4.0, 4.5], dtype=object)
    assert wrong_rows(values, "integer") == [1, 3, 5]
    assert wrong_rows(values, "string") == [0, 3, 4, 5]


def test_rows_are_positions_even_when_index_labels_repeat():
    frame = pd.DataFrame({"x": [1.0, None, 2.5]}, index=[7, 7, 7])
    report = check_schema(frame, Schema([Column("x", "integer")]))
    assert [result.rows for result in report.failures] == [(1,), (2,)]


def test_an_empty_table_passes_but_still_needs_its_columns():
    assert check_schema(simulate_orders(n=0).frame, ORDERS).passed
    assert failed(check_schema(pd.DataFrame(), ORDERS)) == [(None, "columns present")]


def test_the_table_is_not_changed():
    frame = simulate_orders(n=50, faults={"null_customer_id": 5}, seed=6).frame
    before = frame.copy()
    check_schema(frame, ORDERS)
    pd.testing.assert_frame_equal(frame, before)


def test_the_printed_report_lists_a_few_rows_and_counts_the_rest():
    values = pd.Series([1] * 3 + ["n/a"] * 8, dtype=object)
    report = check_schema(pd.DataFrame({"x": values}), Schema([Column("x", "integer")]))
    assert str(report) == (
        "FAILED: 4 of 5 checks passed on 11 rows\n"
        "  x: type is integer: 8 of 11 rows not integer, such as 'n/a'\n"
        "    at rows 3, 4, 5, 6, 7 and 3 more"
    )


def test_bad_schemas_are_refused():
    with pytest.raises(ValueError, match="unknown type 'int'"):
        Column("x", "int")
    with pytest.raises(ValueError, match="more than once: \\['x'\\]"):
        Schema([Column("x", "integer"), Column("x", "string")])


def test_readme_example_prints_what_the_readme_shows(capsys):
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Schema check")[1].split("\n## ")[0]
    code, printed = re.search(r"```python\n(.*?)```.*?```text\n(.*?)```", section, re.S).groups()
    exec(code, {})
    assert capsys.readouterr().out == printed
