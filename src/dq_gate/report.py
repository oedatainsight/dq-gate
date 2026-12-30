"""What a check found, and a report that lines several checks up."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ROWS_SHOWN = 5
"""How many failing row positions the printed report lists per check."""


@dataclass(frozen=True)
class CheckResult:
    """The outcome of one check.

    Attributes:
        check: what was checked, such as ``"not null"``.
        column: the column it ran on, or ``None`` for the table as a whole.
        passed: whether the check passed. One that found bad rows still passes
            when their share of the table is within ``tolerance``.
        detail: what went wrong, or an empty string.
        rows: positions of every bad row, counted from 0 as ``iloc`` does.
            Empty when the problem is with the table and not with its rows.
        severity: ``"fail"``, or ``"warn"`` when not passing should be
            reported without failing the table.
        tolerance: the largest share of bad rows the check accepts.
    """

    check: str
    column: str | None
    passed: bool
    detail: str = ""
    rows: tuple[int, ...] = ()
    severity: str = "fail"
    tolerance: float = 0.0

    @property
    def name(self) -> str:
        """The column and the check, such as ``"customer_id: not null"``."""
        where = "table" if self.column is None else self.column
        return f"{where}: {self.check}"

    def __str__(self) -> str:
        # Without bad rows there is no share to accept, so none is mentioned.
        tolerant = self.tolerance and self.rows
        allowed = f" ({100 * self.tolerance:g}% allowed)" if tolerant else ""
        return f"{self.name}: {self.detail}{allowed}"


@dataclass(frozen=True)
class Report:
    """The results of the checks run on one table.

    Attributes:
        results: one per check, in the order run.
        n_rows: number of rows in the table.
    """

    results: tuple[CheckResult, ...]
    n_rows: int

    @property
    def passed(self) -> bool:
        """True when no check failed. Warnings do not count as failures."""
        return not self.failures

    @property
    def failures(self) -> tuple[CheckResult, ...]:
        """The checks that failed, in the order run."""
        return self._not_passed("fail")

    @property
    def warnings(self) -> tuple[CheckResult, ...]:
        """The checks that did not pass but only warn, in the order run."""
        return self._not_passed("warn")

    @property
    def tolerated(self) -> tuple[CheckResult, ...]:
        """The checks that passed although they found bad rows, in the order run."""
        return tuple(result for result in self.results if result.passed and result.rows)

    def _not_passed(self, severity: str) -> tuple[CheckResult, ...]:
        return tuple(
            result
            for result in self.results
            if not result.passed and result.severity == severity
        )

    def __str__(self) -> str:
        total = len(self.results)
        n_passed = sum(result.passed for result in self.results)
        verdict = "PASSED" if self.passed else "FAILED"
        lines = [f"{verdict}: {n_passed} of {total} checks passed on {self.n_rows:,} rows"]
        found = [("", result) for result in self.failures]
        found += [("warning: ", result) for result in self.warnings]
        found += [("tolerated: ", result) for result in self.tolerated]
        for label, result in found:
            lines.append(f"  {label}{result}")
            if result.rows:
                shown = ", ".join(str(row) for row in result.rows[:ROWS_SHOWN])
                more = len(result.rows) - ROWS_SHOWN
                lines.append(f"    at rows {shown}" + (f" and {more:,} more" if more > 0 else ""))
        return "\n".join(lines)


def column_result(check: str, problem: str, names: list) -> CheckResult:
    """The result of a check on the table's columns; ``names`` are the bad ones."""
    detail = f"{problem} {', '.join(str(name) for name in names)}" if names else ""
    return CheckResult(check=check, column=None, passed=not names, detail=detail)


def row_result(check: str, column: str, bad: np.ndarray, problem: str) -> CheckResult:
    """The result of a check on every row; ``bad`` marks the rows that failed."""
    rows = tuple(np.flatnonzero(bad).tolist())
    detail = f"{len(rows):,} of {len(bad):,} rows {problem}" if rows else ""
    return CheckResult(check=check, column=column, passed=not rows, detail=detail, rows=rows)


def show(value: object) -> str:
    """Write a value from a table for a report: ``4.5``, not ``np.float64(4.5)``."""
    if isinstance(value, (np.number, np.bool_)):
        value = value.item()
    return repr(value)
