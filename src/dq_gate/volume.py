"""Check that a load has about as many rows as the loads before it.

Half a file loads as smoothly as a whole one, and every row in it can be
right. The rows that never arrived only show in the count.
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from statistics import median

import pandas as pd

from .report import CheckResult, Report


def check_volume(
    frame: pd.DataFrame, recent_counts: Sequence[int], *, max_change: float
) -> Report:
    """Compare the number of rows with the median of recent loads.

    The median is used and not the mean, so one odd load in the history hardly
    moves what counts as usual.

    Args:
        frame: the load to check.
        recent_counts: the number of rows in each recent load, in any order and
            without the load being checked.
        max_change: how far the count may be from the usual one, up or down, as
            a share of the usual one. A change exactly this large is accepted.
            It has to be below 1, or a load with no rows at all would pass.
    """
    counts = list(recent_counts)
    if not counts:
        raise ValueError("at least one recent load is needed to compare with")
    if not all(isinstance(count, numbers.Integral) and count >= 0 for count in counts):
        raise ValueError("recent row counts must be whole numbers that are not negative")
    if not 0 <= max_change < 1:
        raise ValueError("max_change must be a share of the usual count, from 0 to less than 1")

    n_rows = len(frame)
    usual = median(int(count) for count in counts)
    difference = abs(n_rows - usual)
    # Dividing keeps the limit exact: 29 / 100 equals 0.29, while 0.29 * 100
    # comes out a little below 29.
    passed = difference == 0 or (usual > 0 and difference / usual <= max_change)
    detail = ""
    if not passed:
        direction = "fewer" if n_rows < usual else "more"
        loads = "load" if len(counts) == 1 else "loads"
        detail = (
            f"{n_rows:,} rows, {_plain(difference)} {direction} than the usual "
            f"{_plain(usual)} (median of {len(counts):,} {loads})"
        )
    result = CheckResult(
        check=f"row count within {100 * max_change:g}% of recent loads",
        column=None,
        passed=passed,
        detail=detail,
    )
    return Report(results=(result,), n_rows=n_rows)


def _plain(count: float) -> str:
    """Write a count, which a median can leave at a half: ``1,004`` or ``1,004.5``."""
    return f"{count:,.1f}".removesuffix(".0")
