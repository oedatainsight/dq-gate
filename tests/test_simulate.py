import numpy as np
import pandas as pd
import pytest

from dq_gate import CURRENCIES, FAULTS, simulate_orders


def bad_rows(orders):
    """Find each fault from the table alone, without looking at ``planted``."""
    frame = orders.frame
    masks = {
        "null_customer_id": frame["customer_id"].isna(),
        "unknown_customer_id": frame["customer_id"].notna()
        & ~frame["customer_id"].isin(orders.customers["customer_id"]),
        "duplicate_order_id": frame["order_id"].duplicated(keep=False),
        "negative_quantity": frame["quantity"] < 0,
        "unknown_currency": ~frame["currency"].isin(CURRENCIES),
        "future_order_date": frame["order_date"] > orders.loaded_at,
        "amount_mismatch": (frame["amount"] - frame["quantity"] * frame["unit_price"]).abs() > 0.01,
    }
    return {name: np.flatnonzero(mask) for name, mask in masks.items()}


def test_no_faults_means_every_row_is_clean():
    orders = simulate_orders(n=2_000, seed=0)
    assert len(orders.frame) == 2_000
    assert orders.planted == {}
    assert len(orders.clean_rows) == 2_000
    assert all(len(rows) == 0 for rows in bad_rows(orders).values())


@pytest.mark.parametrize("fault", [name for name in FAULTS if name != "duplicate_order_id"])
def test_a_fault_is_in_exactly_the_planted_rows_and_brings_no_other(fault):
    orders = simulate_orders(n=2_000, faults={fault: 25}, seed=1)
    found = bad_rows(orders)
    assert len(orders.planted[fault]) == 25
    np.testing.assert_array_equal(found.pop(fault), orders.planted[fault])
    assert all(len(rows) == 0 for rows in found.values())


def test_each_duplicate_shares_its_order_id_with_one_clean_row():
    orders = simulate_orders(n=2_000, faults={"duplicate_order_id": 25}, seed=2)
    found = bad_rows(orders)["duplicate_order_id"]
    copies = orders.planted["duplicate_order_id"]
    originals = np.setdiff1d(found, copies)
    assert len(found) == 50
    assert set(copies) <= set(found)
    assert set(originals) <= set(orders.clean_rows)
    order_id = orders.frame["order_id"]
    assert sorted(order_id.iloc[copies]) == sorted(order_id.iloc[originals])


def test_faults_never_share_a_row():
    orders = simulate_orders(n=500, faults={name: 20 for name in FAULTS}, seed=3)
    rows = np.concatenate(list(orders.planted.values()))
    assert len(rows) == len(set(rows)) == 20 * len(FAULTS)
    assert len(orders.clean_rows) == 500 - 20 * len(FAULTS)
    assert not set(rows) & set(orders.clean_rows)


def test_same_seed_same_table():
    first = simulate_orders(n=100, faults={"amount_mismatch": 5}, seed=4)
    second = simulate_orders(n=100, faults={"amount_mismatch": 5}, seed=4)
    pd.testing.assert_frame_equal(first.frame, second.frame)
    other = simulate_orders(n=100, faults={"amount_mismatch": 5}, seed=5)
    assert not first.frame.equals(other.frame)


def test_duplicates_need_a_clean_row_each():
    assert len(simulate_orders(n=10, faults={"duplicate_order_id": 5}, seed=6).frame) == 10
    with pytest.raises(ValueError, match="at least 12 rows"):
        simulate_orders(n=10, faults={"duplicate_order_id": 6})


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"n": -1}, "n must not be negative"),
        ({"faults": {"typo": 1}}, "unknown faults"),
        ({"faults": {"null_customer_id": -1}}, "counts must not be negative"),
        ({"n": 3, "faults": {"null_customer_id": 4}}, "at least 4 rows"),
    ],
)
def test_impossible_requests_are_refused(arguments, message):
    with pytest.raises(ValueError, match=message):
        simulate_orders(**arguments)


def test_an_empty_table_keeps_its_columns():
    frame = simulate_orders(n=0).frame
    assert len(frame) == 0
    assert "order_id" in frame.columns
