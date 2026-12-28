import numpy as np
import pandas as pd
import pytest

from dq_gate import FAULTS, Policy, apply_policies, check_reference, simulate_orders


def failed(report):
    return [(result.column, result.check) for result in report.failures]


def test_clean_orders_all_have_a_customer():
    orders = simulate_orders(n=1_000, seed=0)
    report = check_reference(orders.frame, "customer_id", orders.customers)
    assert report.passed
    assert len(report.results) == 5


def test_with_every_fault_planted_only_the_unknown_customers_are_found():
    orders = simulate_orders(n=1_000, faults={name: 10 for name in FAULTS}, seed=1)
    report = check_reference(
        orders.frame, "customer_id", orders.customers, parent_name="customers"
    )
    assert failed(report) == [("customer_id", "exists in customers")]
    assert report.failures[0].rows == tuple(orders.planted["unknown_customer_id"])


def test_deleting_a_parent_row_orphans_exactly_its_children():
    orders = simulate_orders(n=1_000, seed=2)
    gone = orders.frame["customer_id"].iloc[0]
    customers = orders.customers[orders.customers["customer_id"] != gone]
    report = check_reference(orders.frame, "customer_id", customers)
    expected = np.flatnonzero(orders.frame["customer_id"] == gone)
    assert len(expected) > 1
    assert report.failures[0].rows == tuple(expected)
    assert f"(1 unknown key, such as customer_id={gone})" in report.failures[0].detail


def test_unknown_keys_are_counted_once_each():
    frame = pd.DataFrame({"id": [9, 1, 9, 8]})
    report = check_reference(frame, "id", pd.DataFrame({"id": [1, 2]}))
    assert report.failures[0].detail == "3 of 4 rows have no match (2 unknown keys, such as id=9)"


def test_nulls_refer_to_nothing_and_match_nothing():
    frame = pd.DataFrame({"id": [1.0, None, 3.0]})
    parent = pd.DataFrame({"id": [1.0, None]})
    assert check_reference(frame, "id", parent).failures[0].rows == (2,)


def test_a_composite_key_has_to_match_as_a_whole():
    parent = pd.DataFrame({"order_id": [1, 1, 2], "line_number": [1, 2, 1]})
    frame = pd.DataFrame({"order_id": [1, 2, 2, None], "line_number": [2, 2, 1, 9]})
    report = check_reference(frame, ["order_id", "line_number"], parent)
    # Order 2 exists and so does line 2, but order 2 has no line 2.
    assert failed(report) == [("order_id + line_number", "exists in parent")]
    assert report.failures[0].rows == (1,)


def test_a_table_can_refer_to_itself_under_another_name():
    staff = pd.DataFrame({"employee_id": [1, 2, 3], "manager_id": [None, 1, 7]})
    report = check_reference(staff, "manager_id", staff, "employee_id", parent_name="staff")
    assert failed(report) == [("manager_id", "exists in staff")]
    assert report.failures[0].rows == (2,)


@pytest.mark.parametrize("dtype", ["int64", "float64", "Int64", "object", "category"])
def test_whole_numbers_match_however_pandas_stores_them(dtype):
    frame = pd.DataFrame({"id": pd.Series([1, 2, 5]).astype(dtype)})
    assert check_reference(frame, "id", pd.DataFrame({"id": [1, 2]})).failures[0].rows == (2,)


def test_text_is_not_a_number():
    frame = pd.DataFrame({"id": ["1", "2"]})
    assert check_reference(frame, "id", pd.DataFrame({"id": [1, 2]})).failures[0].rows == (0, 1)


def test_large_integers_are_not_rounded_together():
    frame = pd.DataFrame({"id": [2**53 + 1]})
    parent = pd.DataFrame({"id": [float(2**53), None]})
    assert not check_reference(frame, "id", parent).passed


def test_dates_can_be_keys():
    frame = pd.DataFrame({"day": pd.to_datetime(["2026-01-01", "2026-01-03"])})
    calendar = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=2)})
    assert check_reference(frame, "day", calendar).failures[0].rows == (1,)


@pytest.mark.parametrize("seed", range(5))
def test_agrees_with_an_indicator_merge(seed):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"a": rng.integers(8, size=80), "b": rng.integers(8, size=80)})
    parent = pd.DataFrame({"a": rng.integers(8, size=40), "b": rng.integers(8, size=40)})
    merged = frame.merge(parent.drop_duplicates(), how="left", indicator=True)
    expected = tuple(np.flatnonzero(merged["_merge"] == "left_only"))
    assert expected
    assert check_reference(frame, ["a", "b"], parent).failures[0].rows == expected


def test_missing_and_repeated_columns_say_which_table_is_wrong():
    frame = pd.DataFrame([[1, 1]], columns=["a", "a"])
    report = check_reference(frame, "a", pd.DataFrame({"b": [1]}), parent_name="customers")
    assert failed(report) == [
        (None, "reference column names unique"),
        (None, "customers columns present"),
    ]
    assert [result.detail for result in report.failures] == ["repeated a", "missing a"]
    assert len(report.results) == 4


def test_empty_tables():
    orders = simulate_orders(n=20, seed=3)
    nobody = orders.customers.iloc[:0]
    assert check_reference(orders.frame.iloc[:0], "customer_id", nobody).passed
    report = check_reference(orders.frame, "customer_id", nobody)
    assert report.failures[0].rows == tuple(range(20))


def test_a_policy_can_tolerate_orphans():
    orders = simulate_orders(n=1_000, faults={"unknown_customer_id": 5}, seed=4)
    report = check_reference(
        orders.frame, "customer_id", orders.customers, parent_name="customers"
    )
    policy = Policy("customer_id", "exists in customers", tolerance=0.005)
    assert not report.passed
    assert apply_policies(report, [policy]).passed


def test_the_tables_are_not_changed():
    orders = simulate_orders(n=50, faults={"unknown_customer_id": 5}, seed=5)
    frame, customers = orders.frame.copy(), orders.customers.copy()
    check_reference(orders.frame, "customer_id", orders.customers)
    pd.testing.assert_frame_equal(orders.frame, frame)
    pd.testing.assert_frame_equal(orders.customers, customers)


@pytest.mark.parametrize(
    ("key", "parent_key", "message"),
    [
        ([], None, "at least one column"),
        (["a", "a"], None, "column twice"),
        (["a", "b"], "a", "2 columns but the parent key has 1"),
    ],
)
def test_bad_keys_are_refused(key, parent_key, message):
    frame = pd.DataFrame({"a": [1], "b": [1]})
    with pytest.raises(ValueError, match=message):
        check_reference(frame, key, frame, parent_key)
