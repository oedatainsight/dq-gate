"""What a check found, and a report that lines several checks up."""

from __future__ import annotations

from dataclasses import dataclass

ROWS_SHOWN = 5
"""How many failing row positions the printed report lists per check."""


@dataclass(frozen=True)
class CheckResult:
    """The outcome of one check.

    Attributes:
        check: what was checked, such as ``"not null"``.
        column: the column it ran on, or ``None`` for the table as a whole.
        passed: whether the check passed.
        detail: what went wrong, or an empty string.
        rows: positions of every failing row, counted from 0 as ``iloc`` does.
            Empty when the problem is with the table and not with its rows.
    """

    check: str
    column: str | None
    passed: bool
    detail: str = ""
    rows: tuple[int, ...] = ()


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
        """True when every check passed."""
        return not self.failures

    @property
    def failures(self) -> tuple[CheckResult, ...]:
        """The checks that failed, in the order run."""
        return tuple(result for result in self.results if not result.passed)

    def __str__(self) -> str:
        total = len(self.results)
        verdict = "PASSED" if self.passed else "FAILED"
        lines = [
            f"{verdict}: {total - len(self.failures)} of {total} checks passed "
            f"on {self.n_rows:,} rows"
        ]
        for result in self.failures:
            where = "table" if result.column is None else result.column
            lines.append(f"  {where}: {result.check}: {result.detail}")
            if result.rows:
                shown = ", ".join(str(row) for row in result.rows[:ROWS_SHOWN])
                more = len(result.rows) - ROWS_SHOWN
                lines.append(f"    at rows {shown}" + (f" and {more:,} more" if more > 0 else ""))
        return "\n".join(lines)
