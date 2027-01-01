"""Check that a summary table agrees with the table it was made from.

A gold table of totals can keep every rule and still be wrong, because the
rows that a join or a filter dropped on the way leave nothing behind. They only
show when the detail is added up again and compared, group by group.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .report import CheckResult, Report, column_result, row_result, show
from .schema import _wrong_type


def check_reconciliation(
    frame: pd.DataFrame,
    source: pd.DataFrame,
    by: str | Sequence[str],
    *,
    totals: Mapping[str, str] | None = None,
    count: str | None = None,
    tolerance: float = 0.005,
    source_name: str = "source",
) -> Report:
    """Compare the totals and counts in a summary with the rows behind them.

    The source is grouped and added up again, and each row of the summary is
    compared with its own group. Comparing groups and not only the grand total
    matters, since an amount booked under the wrong group leaves that total
    unchanged.

    A null in a grouping column forms a group of its own, equal to a null in
    the summary. Many tools drop such rows when they group, and that loss is
    reported like any other.

    A null in a source column that is added up counts for nothing, as in SQL.
    When a group has no value at all, the summary may hold zero or a null. A
    source column with values that cannot be added, such as text or infinity,
    is reported, and the total made from it is not compared.

    Summary rows that share a group are reported as such and compared with
    nothing. A group with no row in the summary is a failure of the table,
    because there is no row to blame.

    Args:
        frame: the summary, with one row per group.
        source: the table the summary was made from.
        by: the grouping column, or columns, with the same names in both tables.
        totals: for each total in the summary, the source column it adds up.
        count: the summary column that holds the number of source rows.
        tolerance: the largest difference allowed in a total. The default,
            half a cent, is for amounts rounded to two decimals. Counts have
            to match exactly.
        source_name: what to call the source table in the report.
    """
    names = [by] if isinstance(by, str) else list(by)
    totals = dict(totals or {})
    compared = [*totals, *([] if count is None else [count])]
    if not names:
        raise ValueError("at least one grouping column is needed")
    if len(set(names)) < len(names):
        raise ValueError(f"a table cannot be grouped by a column twice: {names}")
    if not compared:
        raise ValueError("give totals, a count or both, or there is nothing to compare")
    if len(set(compared)) < len(compared):
        raise ValueError(f"column {count!r} cannot be both a total and the count")
    if set(compared) & set(names):
        raise ValueError(f"a grouping column cannot be a total or the count: {names}")
    if not 0 <= tolerance < float("inf"):
        raise ValueError("the tolerance must be zero or more, and finite")

    results = []
    for label, table, wanted in (
        ("summary", frame, [*names, *compared]),
        (source_name, source, list(dict.fromkeys([*names, *totals.values()]))),
    ):
        present = list(table.columns)
        missing = [name for name in wanted if name not in present]
        repeated = [name for name in wanted if present.count(name) > 1]
        results.append(column_result(f"{label} columns present", "missing", missing))
        results.append(column_result(f"{label} column names unique", "repeated", repeated))
    if not all(result.passed for result in results):
        return Report(results=tuple(results), n_rows=len(frame))

    groups = _groups(frame, names)
    source_groups = _groups(source, names)
    rows_in_group = Counter(groups)
    rows_behind = Counter(source_groups)
    key = " + ".join(map(str, names))

    def name_group(group: tuple) -> str:
        return ", ".join(f"{name}={show(value)}" for name, value in zip(names, group))

    def judge(check: str, column: str, bad: np.ndarray, problem: str) -> None:
        if bad.any():
            problem += f", such as {name_group(groups[int(np.argmax(bad))])}"
        results.append(row_result(check, column, bad, problem))

    absent = [group for group in rows_behind if group not in rows_in_group]
    detail = ""
    if absent:
        behind = sum(rows_behind[group] for group in absent)
        detail = (
            f"{len(absent):,} of {len(rows_behind):,} groups missing, with {behind:,} "
            f"{source_name} {'row' if behind == 1 else 'rows'}, such as {name_group(absent[0])}"
        )
    results.append(
        CheckResult(
            check=f"every group in {source_name} present",
            column=None,
            passed=not absent,
            detail=detail,
        )
    )
    shared = np.array([rows_in_group[group] > 1 for group in groups], dtype=bool)
    unknown = np.array([group not in rows_behind for group in groups], dtype=bool)
    judge("one row per group", key, shared, "share a group")
    judge(f"group exists in {source_name}", key, unknown, "have no rows behind them")
    comparable = ~shared & ~unknown

    def compare(check: str, column: str, expected: Mapping[tuple, object], slack: float) -> None:
        values = frame[column]
        filled = values.notna().to_numpy(dtype=bool)
        numeric = np.zeros(len(frame), dtype=bool)
        numeric[filled] = ~_wrong_type(values[filled], "number")
        bad = np.zeros(len(frame), dtype=bool)
        for row in np.flatnonzero(comparable):
            wanted = expected[groups[row]]
            if not filled[row]:
                bad[row] = wanted is not None
            else:
                bad[row] = not numeric[row] or not _close(values.iloc[row], wanted or 0, slack)
        problem = "differ"
        if bad.any():
            first = int(np.argmax(bad))
            found = show(values.iloc[first]) if filled[first] else "null"
            wanted = expected[groups[first]]
            problem += (
                f", such as {found} instead of {'null' if wanted is None else show(wanted)} "
                f"at {name_group(groups[first])}"
            )
        results.append(row_result(check, column, bad, problem))

    for column, added in totals.items():
        values = source[added]
        filled = values.notna().to_numpy(dtype=bool)
        unusable = np.zeros(len(source), dtype=bool)
        unusable[filled] = ~_can_be_added(values[filled])
        detail = ""
        if unusable.any():
            example = show(values.iloc[int(np.argmax(unusable))])
            detail = (
                f"{int(unusable.sum()):,} of {len(source):,} {source_name} rows "
                f"cannot be added, such as {example}"
            )
        results.append(
            CheckResult(
                check=f"{added} in {source_name} can be added",
                column=None,
                passed=not detail,
                detail=detail,
            )
        )
        if not detail:
            expected = _add_up(source_groups, values, filled)
            compare(f"equals sum of {added} in {source_name}", column, expected, tolerance)
    if count is not None:
        compare(f"equals number of {source_name} rows", count, rows_behind, 0)
    return Report(results=tuple(results), n_rows=len(frame))


def _groups(frame: pd.DataFrame, names: list[str]) -> list[tuple]:
    """List the group of every row, with each kind of null written as ``None``.

    NaN is not equal to itself, so without this every null would be its own group.
    """
    columns = []
    for name in names:
        null = frame[name].isna().tolist()
        columns.append([None if gone else value for value, gone in zip(frame[name].tolist(), null)])
    return list(zip(*columns))


def _can_be_added(values: pd.Series) -> np.ndarray:
    """Mark the finite numbers. ``values`` holds no nulls."""
    usable = ~_wrong_type(values, "number")
    usable[usable] = np.isfinite(values[usable].to_numpy(dtype=float))
    return usable


def _add_up(
    groups: list[tuple], values: pd.Series, filled: np.ndarray
) -> dict[tuple, float | None]:
    """Add up the values of each group, or give ``None`` where there are none.

    ``fsum`` rounds only once, so the order of the rows cannot change a total.
    """
    parts: dict[tuple, list[float]] = {group: [] for group in groups}
    for group, value, present in zip(groups, values.tolist(), filled):
        if present:
            parts[group].append(float(value))
    return {group: math.fsum(part) if part else None for group, part in parts.items()}


def _close(found: object, wanted: float, slack: float) -> bool:
    # The small relative slack is for floating point, whose errors grow with
    # the size of the totals. It is far too small to hide one row in a count.
    return abs(float(found) - wanted) <= slack + 1e-12 * abs(wanted)
