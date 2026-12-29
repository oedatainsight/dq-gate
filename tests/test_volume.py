import numpy as np
import pandas as pd
import pytest

from dq_gate import Policy, apply_policies, check_volume, simulate_orders


def rows(n):
    return pd.DataFrame({"id": range(n)})


def test_a_load_of_the_usual_size_passes():
    orders = simulate_orders(n=1_000, seed=0)
    report = check_volume(orders.frame, [980, 1_010, 1_000], max_change=0.1)
    assert report.passed
    assert [result.check for result in report.results] == ["row count within 10% of recent loads"]


def test_half_a_load_is_found_although_every_row_is_clean():
    orders = simulate_orders(n=1_000, seed=1)
    half = orders.frame.iloc[:500]
    report = check_volume(half, [980, 1_010, 1_000], max_change=0.1)
    assert report.failures[0].column is None
    assert report.failures[0].rows == ()
    assert report.failures[0].detail == (
        "500 rows, 500 fewer than the usual 1,000 (median of 3 loads)"
    )


def test_a_load_that_arrives_twice_is_found():
    report = check_volume(rows(200), [100], max_change=0.5)
    assert report.failures[0].detail == "200 rows, 100 more than the usual 100 (median of 1 load)"


@pytest.mark.parametrize("percent", range(100))
def test_a_change_exactly_at_the_limit_is_accepted(percent):
    limit = percent / 100
    for n in (100 - percent, 100 + percent):
        assert check_volume(rows(n), [100], max_change=limit).passed
    for n in (99 - percent, 101 + percent):
        assert not check_volume(rows(n), [100], max_change=limit).passed


def test_one_odd_load_in_the_history_does_not_move_the_usual_count():
    history = [1_000, 1_010, 5, 990, 1_005]
    assert check_volume(rows(1_000), history, max_change=0.05).passed
    assert not check_volume(rows(800), history, max_change=0.05).passed


def test_the_order_of_the_history_does_not_matter():
    history = [90, 100, 110, 400]
    reports = [
        check_volume(rows(50), order, max_change=0.1) for order in (history, history[::-1])
    ]
    assert reports[0] == reports[1]


def test_a_median_between_two_loads_can_be_a_half():
    report = check_volume(rows(50), [100, 101], max_change=0.1)
    assert report.failures[0].detail == "50 rows, 50.5 fewer than the usual 100.5 (median of 2 loads)"


def test_an_empty_load_only_passes_when_loads_are_usually_empty():
    assert not check_volume(rows(0), [100], max_change=0.99).passed
    assert check_volume(rows(0), [0, 0, 3], max_change=0.1).passed
    assert not check_volume(rows(1), [0, 0, 3], max_change=0.99).passed


@pytest.mark.parametrize("make", [np.array, pd.Series, tuple])
def test_the_history_can_be_any_sequence(make):
    assert check_volume(rows(100), make([99, 100, 101]), max_change=0).passed


def test_an_unusual_count_can_be_a_warning():
    report = check_volume(rows(50), [100], max_change=0.2)
    judged = apply_policies(report, [Policy(None, severity="warn")])
    assert not report.passed
    assert judged.passed
    assert len(judged.warnings) == 1


@pytest.mark.parametrize(
    ("history", "max_change", "message"),
    [
        ([], 0.1, "at least one recent load"),
        ([100, -1], 0.1, "not negative"),
        ([100, 99.5], 0.1, "whole numbers"),
        ([100, None], 0.1, "whole numbers"),
        ([100], -0.1, "max_change"),
        ([100], 1, "max_change"),
        ([100], float("nan"), "max_change"),
    ],
)
def test_bad_arguments_are_refused(history, max_change, message):
    with pytest.raises(ValueError, match=message):
        check_volume(rows(100), history, max_change=max_change)
