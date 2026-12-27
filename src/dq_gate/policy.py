"""Decide how much each problem matters: fail or warn, and how many bad rows to accept.

The checks say what is wrong with a table. Whether that should stop a load is
a separate decision, so it is made afterwards, on the finished report. Nothing
is removed on the way: a problem that no longer fails the table is still in
the report, with all its rows.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from .report import CheckResult, Report

SEVERITIES = ("fail", "warn")
"""What a check that does not pass can do to the report."""


@dataclass(frozen=True)
class Policy:
    """How to treat the checks on one column.

    Attributes:
        column: the column as the report names it, such as ``"currency"`` or,
            for a composite key, ``"order_id + line_number"``. ``None`` means
            the checks on the table as a whole.
        check: the check as the report names it, such as ``"not null"``.
            ``None`` means every check on the column.
        severity: ``"fail"``, or ``"warn"`` to report a problem without
            failing the table.
        tolerance: the largest share of the table's rows that may be bad, from
            0 up to but not including 1. A share exactly this large is accepted.
    """

    column: str | None
    check: str | None = None
    severity: str = "fail"
    tolerance: float = 0.0

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(
                f"unknown severity {self.severity!r}; choose from {list(SEVERITIES)}"
            )
        if not 0 <= self.tolerance < 1:
            raise ValueError(
                f"the tolerance for {self} must be a share of rows, from 0 to less than 1"
            )
        if self.column is None and self.tolerance > 0:
            raise ValueError("checks on the table as a whole have no rows to tolerate")

    def __str__(self) -> str:
        where = "table" if self.column is None else self.column
        return f"{where}: {'every check' if self.check is None else self.check}"


def apply_policies(report: Report, policies: Sequence[Policy]) -> Report:
    """Return the report with each check judged by the policy that covers it.

    A policy that names a check takes the place of one for the whole column.
    Checks that no policy covers stay as they are.

    A policy that covers no check is refused, since a misspelled name would
    otherwise go unnoticed. The exception is a report in which a check on the
    table as a whole did not pass: checks on a missing column are never run,
    so a policy for them is left unused instead.
    """
    chosen: dict[tuple[str | None, str | None], Policy] = {}
    for policy in policies:
        if (policy.column, policy.check) in chosen:
            raise ValueError(f"more than one policy for {policy}")
        chosen[policy.column, policy.check] = policy

    covered = {(result.column, result.check) for result in report.results}
    covered |= {(result.column, None) for result in report.results}
    unused = [str(policy) for target, policy in chosen.items() if target not in covered]
    complete = all(result.passed for result in report.results if result.column is None)
    if unused and complete:
        raise ValueError(f"no check in the report matches these policies: {unused}")

    results = []
    for result in report.results:
        policy = chosen.get((result.column, result.check)) or chosen.get((result.column, None))
        results.append(result if policy is None else _judge(result, policy, report.n_rows))
    return replace(report, results=tuple(results))


def _judge(result: CheckResult, policy: Policy, n_rows: int) -> CheckResult:
    passed = result.passed
    if result.rows:
        # Dividing keeps the limit exact: 29 / 100 equals 0.29, while
        # 0.29 * 100 comes out a little below 29.
        passed = len(result.rows) / n_rows <= policy.tolerance
    return replace(result, passed=passed, severity=policy.severity, tolerance=policy.tolerance)
