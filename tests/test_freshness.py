import datetime

import numpy as np
import pandas as pd
import pytest

from dq_gate import FAULTS, Policy, apply_policies, check_freshness, simulate_orders

NOON = pd.Timestamp("2026-01-10 12:00")


def dated(*dates):
    return pd.DataFrame({"at": list(dates)})


def freshness(frame, max_age="1D", as_of=NOON):
    return check_freshness(frame, "at", as_of=as_of, max_age=max_age)


def test_a_table_just_loaded_is_fresh():
    orders = simulate_orders(n=1_000, seed=0)
    report = check_freshness(orders.frame, "order_date", as_of=orders.loaded_at, max_age="1D")
    assert report.passed
    assert len(report.results) == 3


@pytest.mark.parametrize("seed", range(5))
def test_the_limit_is_the_age_of_the_newest_order_not_in_the_future(seed):
    orders = simulate_orders(n=500, faults={name: 10 for name in FAULTS}, seed=seed)
    as_of = orders.loaded_at
    on_time = np.setdiff1d(np.arange(500), orders.planted["future_order_date"])
    age = as_of - orders.frame["order_date"].iloc[on_time].max()
    second = pd.Timedelta(seconds=1)
    assert check_freshness(orders.frame, "order_date", as_of=as_of, max_age=age).passed
    assert not check_freshness(orders.frame, "order_date", as_of=as_of, max_age=age - second).passed


def test_a_future_date_does_not_hide_a_stale_table():
    report = freshness(dated(pd.Timestamp("2026-01-07 06:00"), pd.Timestamp("2026-02-01")))
    assert [(result.column, result.check) for result in report.failures] == [
        ("at", "newest at most 1 day old")
    ]
    assert report.failures[0].detail == (
        "newest is 2026-01-07 06:00:00, 3 days 06:00:00 before 2026-01-10 12:00:00 "
        "(1 later date left out)"
    )
    assert report.failures[0].rows == ()


def test_a_record_dated_at_the_very_moment_counts():
    assert freshness(dated(NOON), max_age="0D").passed


def test_only_future_dates_are_not_fresh():
    report = freshness(dated(NOON + pd.Timedelta(seconds=1)))
    assert report.failures[0].detail == "every date is after 2026-01-10 12:00:00"


@pytest.mark.parametrize(
    "frame",
    [
        dated(),
        dated(None, None),
        dated(pd.NaT),
        dated("2026-01-10", 5),
        dated(datetime.date(2026, 1, 10)),
        dated(NOON.tz_localize("UTC")),
        dated(NOON.tz_localize("UTC"), "text"),
    ],
)
def test_a_table_without_a_usable_date_is_not_fresh(frame):
    assert freshness(frame).failures[0].detail == "no date to compare with 2026-01-10 12:00:00"


@pytest.mark.parametrize(
    "newest", [NOON, NOON.to_pydatetime(), NOON.to_datetime64()], ids=["pandas", "python", "numpy"]
)
def test_dates_are_found_among_other_values(newest):
    frame = pd.DataFrame({"at": pd.Series(["text", None, newest, 7], dtype=object)})
    assert freshness(frame, max_age="0D").passed


def test_time_zones_are_taken_into_account():
    frame = dated(pd.Timestamp("2026-01-10 12:00", tz="Asia/Tokyo"))  # 03:00 in UTC
    as_of = pd.Timestamp("2026-01-10 12:00", tz="UTC")
    assert freshness(frame, max_age="9h", as_of=as_of).passed
    assert not freshness(frame, max_age="8h", as_of=as_of).passed


@pytest.mark.parametrize(
    ("max_age", "name"),
    [
        ("0D", "00:00:00"),
        ("6h", "06:00:00"),
        ("24h", "1 day"),
        ("36h", "1 day 12:00:00"),
        (datetime.timedelta(days=2), "2 days"),
    ],
)
def test_the_check_is_named_after_its_limit(max_age, name):
    assert freshness(dated(NOON), max_age).results[-1].check == f"newest at most {name} old"


def test_a_stale_table_can_be_a_warning():
    report = freshness(dated(pd.Timestamp("2026-01-01")))
    judged = apply_policies(report, [Policy("at", severity="warn")])
    assert judged.passed
    assert len(judged.warnings) == 1


def test_a_share_of_bad_rows_does_not_excuse_a_stale_table():
    report = freshness(dated(pd.Timestamp("2026-01-01")))
    judged = apply_policies(report, [Policy("at", tolerance=0.5)])
    assert not judged.passed
    assert "allowed" not in str(judged)


def test_missing_and_repeated_columns_are_reported_alone():
    missing = freshness(pd.DataFrame({"b": [1]}))
    repeated = freshness(pd.DataFrame([[NOON, NOON]], columns=["at", "at"]))
    assert [result.detail for result in missing.failures] == ["missing at"]
    assert [result.detail for result in repeated.failures] == ["repeated at"]
    assert len(missing.results) == len(repeated.results) == 2


def test_the_table_is_not_changed():
    orders = simulate_orders(n=50, faults={"future_order_date": 5}, seed=5)
    before = orders.frame.copy()
    check_freshness(orders.frame, "order_date", as_of=orders.loaded_at, max_age="1D")
    pd.testing.assert_frame_equal(orders.frame, before)


@pytest.mark.parametrize(
    ("as_of", "max_age", "message"),
    [(None, "1D", "as_of"), (NOON, "-1D", "max_age"), (NOON, None, "max_age")],
)
def test_bad_limits_are_refused(as_of, max_age, message):
    with pytest.raises(ValueError, match=message):
        freshness(dated(NOON), max_age, as_of)
