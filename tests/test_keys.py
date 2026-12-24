from collections import Counter

import numpy as np
import pandas as pd
import pytest

from dq_gate import check_key, simulate_orders


def failed(report):
    return [(result.column, result.check) for result in report.failures]


def order_lines(n_orders, lines_each, seed):
    """An order-lines table, where only order and line number together are unique."""
    orders = simulate_orders(n=n_orders, seed=seed).frame[["order_id", "currency"]]
    lines = orders.loc[orders.index.repeat(lines_each)].reset_index(drop=True)
    return lines.assign(line_number=np.tile(np.arange(1, lines_each + 1), n_orders))


def test_a_clean_key_passes():
    report = check_key(simulate_orders(n=1_000, seed=0).frame, "order_id")
    assert report.passed
    assert len(report.results) == 4


def test_duplicates_are_the_planted_rows_and_the_rows_they_copied():
    orders = simulate_orders(n=1_000, faults={"duplicate_order_id": 12}, seed=1)
    report = check_key(orders.frame, "order_id")
    assert failed(report) == [("order_id", "key unique")]
    rows = report.failures[0].rows
    copies = orders.planted["duplicate_order_id"]
    originals = np.setdiff1d(rows, copies)
    assert len(rows) == 24
    assert set(copies) <= set(rows)
    # In a clean table the order number is the row position plus one.
    np.testing.assert_array_equal(originals, np.sort(orders.frame["order_id"].iloc[copies] - 1))


def test_null_keys_are_found_in_the_planted_rows_and_are_not_duplicates():
    orders = simulate_orders(n=1_000, faults={"null_customer_id": 12}, seed=2)
    # One order per customer, so that only the nulls are wrong.
    frame = orders.frame.drop_duplicates("customer_id", keep=False)
    frame = pd.concat([frame, orders.frame.iloc[orders.planted["null_customer_id"]]])
    report = check_key(frame, "customer_id")
    assert failed(report) == [("customer_id", "key not null")]
    assert report.failures[0].rows == tuple(range(len(frame) - 12, len(frame)))


def test_a_composite_key_can_be_unique_when_its_columns_are_not():
    lines = order_lines(n_orders=200, lines_each=3, seed=3)
    assert check_key(lines, ["order_id", "line_number"]).passed
    assert len(check_key(lines, "order_id").failures[0].rows) == 600
    assert len(check_key(lines, "line_number").failures[0].rows) == 600


def test_composite_duplicates_are_found_in_the_planted_rows():
    lines = order_lines(n_orders=200, lines_each=3, seed=4)
    second_lines = np.array([1, 31, 301])
    lines.loc[second_lines, "line_number"] = 1  # now the same as the row above
    report = check_key(lines, ["order_id", "line_number"])
    assert failed(report) == [("order_id + line_number", "key unique")]
    assert report.failures[0].rows == (0, 1, 30, 31, 300, 301)
    assert report.failures[0].detail == (
        "6 of 600 rows share a key (3 repeated keys, such as order_id=1, line_number=1)"
    )


def test_a_null_in_any_part_of_a_composite_key_is_reported_by_column():
    frame = pd.DataFrame({"a": [1, 1, None, None], "b": ["x", None, "y", None]})
    report = check_key(frame, ["a", "b"])
    assert failed(report) == [("a", "key not null"), ("b", "key not null")]
    assert [result.rows for result in report.failures] == [(2, 3), (1, 3)]


@pytest.mark.parametrize("seed", range(5))
def test_agrees_with_counting_keys_one_row_at_a_time(seed):
    rng = np.random.default_rng(seed)
    pairs = [
        (None if rng.random() < 0.1 else int(rng.integers(15)), str(rng.choice(["x", "y", "z"])))
        for _ in range(60)
    ]
    counts = Counter(pairs)
    expected_null = tuple(i for i, (a, _) in enumerate(pairs) if a is None)
    expected_shared = tuple(
        i for i, pair in enumerate(pairs) if pair[0] is not None and counts[pair] > 1
    )
    assert expected_null and expected_shared

    results = check_key(pd.DataFrame(pairs, columns=["a", "b"]), ["a", "b"]).results
    rows = {(result.column, result.check): result.rows for result in results}
    assert rows["a", "key not null"] == expected_null
    assert rows["b", "key not null"] == ()
    assert rows["a + b", "key unique"] == expected_shared


def test_repeats_of_one_key_count_as_one_key():
    report = check_key(pd.DataFrame({"id": [7, 8, 7, 7]}), "id")
    assert report.failures[0].detail == "3 of 4 rows share a key (1 repeated key, such as id=7)"


def test_rows_are_positions_even_when_index_labels_repeat():
    frame = pd.DataFrame({"id": [1.0, None, 2.0, 1.0]}, index=[5, 5, 5, 5])
    report = check_key(frame, "id")
    assert [result.rows for result in report.failures] == [(1,), (0, 3)]


def test_missing_and_repeated_key_columns_stop_the_check():
    frame = pd.DataFrame([[1, 1, 1]], columns=["a", "b", "b"])
    report = check_key(frame, ["a", "b", "c"])
    assert failed(report) == [(None, "key columns present"), (None, "key column names unique")]
    assert [result.detail for result in report.failures] == ["missing c", "repeated b"]
    assert len(report.results) == 2


def test_an_empty_table_passes():
    assert check_key(simulate_orders(n=0).frame, ["order_id", "currency"]).passed


def test_the_table_is_not_changed():
    frame = simulate_orders(n=50, faults={"duplicate_order_id": 5}, seed=5).frame
    before = frame.copy()
    check_key(frame, "order_id")
    pd.testing.assert_frame_equal(frame, before)


def test_bad_keys_are_refused():
    frame = simulate_orders(n=5, seed=6).frame
    with pytest.raises(ValueError, match="at least one column"):
        check_key(frame, [])
    with pytest.raises(ValueError, match="column twice"):
        check_key(frame, ["order_id", "order_id"])
