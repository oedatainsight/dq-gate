"""Check that a table holds recent data.

A pipeline that silently stops loading leaves a table in which every row is
still correct. Only the age of its newest record shows that something is wrong.
"""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd

from .report import CheckResult, Report, column_result


def check_freshness(
    frame: pd.DataFrame,
    column: str,
    *,
    as_of: str | datetime.datetime,
    max_age: str | datetime.timedelta,
) -> Report:
    """Check that the newest date in a column is recent enough.

    Dates after ``as_of`` are left out. Otherwise a single order dated next
    month by mistake would make a table look fresh long after its loads had
    stopped. Nulls and values that are not dates are left out as well, and so
    are dates with a time zone when ``as_of`` has none, or the reverse, since
    the two cannot be compared. A table with no date left is not fresh.

    When the column is missing from the table, or appears in it more than
    once, only that is reported.

    Args:
        frame: the table.
        column: the column that dates each record.
        as_of: the moment to measure the age from, usually the time of the load.
        max_age: the greatest age allowed, such as ``"1D"`` or ``"6h"``. A
            newest record of exactly this age is accepted.
    """
    as_of = pd.Timestamp(as_of)
    max_age = pd.Timedelta(max_age)
    if pd.isna(as_of):
        raise ValueError("as_of must be a point in time, not null")
    if pd.isna(max_age) or max_age < pd.Timedelta(0):
        raise ValueError("max_age must be a length of time that is not negative")

    count = list(frame.columns).count(column)
    results = [
        column_result("freshness column present", "missing", [column] if count == 0 else []),
        column_result("freshness column name unique", "repeated", [column] if count > 1 else []),
    ]
    if count == 1:
        dates = _comparable_dates(frame[column].dropna(), as_of)
        past = dates[(dates <= as_of).to_numpy(dtype=bool)]
        n_later = len(dates) - len(past)
        fresh = False
        if len(past):
            newest = past.max()
            age = as_of - newest
            fresh = bool(age <= max_age)
            detail = f"newest is {newest}, {_plain(age)} before {as_of}"
            if n_later:
                detail += f" ({n_later:,} later {'date' if n_later == 1 else 'dates'} left out)"
        elif n_later:
            detail = f"every date is after {as_of}"
        else:
            detail = f"no date to compare with {as_of}"
        results.append(
            CheckResult(
                check=f"newest at most {_plain(max_age)} old",
                column=column,
                passed=fresh,
                detail="" if fresh else detail,
            )
        )
    return Report(results=tuple(results), n_rows=len(frame))


def _comparable_dates(values: pd.Series, as_of: pd.Timestamp) -> pd.Series:
    """Keep the dates that can be compared with ``as_of``. ``values`` holds no nulls."""
    if pd.api.types.is_datetime64_any_dtype(values.dtype):
        same_kind = (values.dt.tz is None) == (as_of.tz is None)
        # An empty column keeps its time zone and would still refuse to compare.
        return values if same_kind else pd.Series([], dtype=object)
    dates = [
        pd.Timestamp(value)
        for value in values
        if isinstance(value, (datetime.datetime, np.datetime64))
    ]
    return pd.Series(
        [date for date in dates if (date.tz is None) == (as_of.tz is None)], dtype=object
    )


def _plain(length: pd.Timedelta) -> str:
    """Write a length of time as ``1 day``, ``06:00:00`` or ``2 days 06:00:00``."""
    days, time = str(length).split(" days ")
    parts = [] if days == "0" else [f"{days} day{'' if days == '1' else 's'}"]
    if time != "00:00:00" or not parts:
        parts.append(time)
    return " ".join(parts)
