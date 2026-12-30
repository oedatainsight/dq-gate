"""Split a table into the rows that may go on and the rows held back.

A report says what is wrong with a table. The gate acts on it: rows without a
problem continue to the next layer, and the others are set aside together with
the reasons, so that they can be repaired and loaded again.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .report import CheckResult, Report

REASON_COLUMN = "quarantine_reasons"
"""The column that tells why a row is in quarantine."""


@dataclass(frozen=True)
class Split:
    """A table divided in two. Every row is in exactly one of the parts.

    Attributes:
        accepted: the rows that may go on, unchanged and in their old order.
        quarantined: the rows held back, in their old order, with one more
            column that gives the reasons as text, separated by ``"; "``.
        blockers: failed checks that no single row is to blame for, such as a
            missing column. When there are any, every row is held back.
        reasons: for each reason, how many rows it holds back. A row with two
            problems is counted under both.
    """

    accepted: pd.DataFrame
    quarantined: pd.DataFrame
    blockers: tuple[CheckResult, ...]
    reasons: dict[str, int]

    def __str__(self) -> str:
        n_accepted, n_held = len(self.accepted), len(self.quarantined)
        lines = [f"{n_accepted:,} of {n_accepted + n_held:,} rows accepted, {n_held:,} quarantined"]
        lines += [f"  {reason}: {count:,}" for reason, count in self.reasons.items()]
        return "\n".join(lines)


def split_rows(
    frame: pd.DataFrame,
    reports: Report | Sequence[Report],
    *,
    reason_column: str = REASON_COLUMN,
) -> Split:
    """Hold back every row that a check found bad, and let the others through.

    A tolerance decides whether the table passes, not whether a row is good,
    so tolerated rows are held back as well. Rows that a check only warns
    about go through.

    Some failures are not about rows: a missing column, stale data, too few
    rows. The rows that happen to be there cannot be trusted then, so all of
    them are held back.

    Args:
        frame: the table the reports are about, with its rows in the same order.
        reports: one report, or several on the same table.
        reason_column: the name of the column added to the quarantined rows.
    """
    reports = [reports] if isinstance(reports, Report) else list(reports)
    if not reports:
        raise ValueError("at least one report is needed to split a table")
    n_rows = len(frame)
    for report in reports:
        if report.n_rows != n_rows:
            raise ValueError(
                f"a report on {report.n_rows:,} rows cannot split a table of {n_rows:,} rows"
            )
    if reason_column in frame.columns:
        raise ValueError(f"the table already has a column {reason_column!r}")

    blockers: dict[CheckResult, None] = {}  # a dict keeps the order and drops repeats
    held: dict[str, np.ndarray] = {}
    for result in (result for report in reports for result in report.results):
        if result.severity != "fail":
            continue
        if result.rows:
            marked = held.setdefault(result.name, np.zeros(n_rows, dtype=bool))
            marked[list(result.rows)] = True
        elif not result.passed:
            blockers[result] = None
            held[str(result)] = np.ones(n_rows, dtype=bool)

    why: list[list[str]] = [[] for _ in range(n_rows)]
    for reason, marked in held.items():
        for row in np.flatnonzero(marked):
            why[row].append(reason)

    bad = np.array([bool(reasons) for reasons in why], dtype=bool)
    quarantined = frame[bad].copy()
    texts = np.array(["; ".join(reasons) for reasons in why if reasons], dtype=object)
    quarantined.insert(quarantined.shape[1], reason_column, texts)
    return Split(
        accepted=frame[~bad].copy(),
        quarantined=quarantined,
        blockers=tuple(blockers),
        reasons={reason: int(marked.sum()) for reason, marked in held.items()},
    )
