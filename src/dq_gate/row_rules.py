"""Rules that tie several columns of one row together.

Each column can look right on its own while the row as a whole does not add
up. A row with a null in any column a rule uses cannot be judged, so it does
not break the rule; the schema says whether that null is allowed.
"""

from __future__ import annotations

import operator
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .report import Report, column_result, row_result, show
from .schema import _wrong_type

COMPARISONS = {
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
    ">=": operator.ge,
    ">": operator.gt,
}
"""The comparisons ``Compare`` can make."""


@dataclass(frozen=True)
class Product:
    """A column that equals other columns multiplied together.

    A row breaks the rule when the two sides differ by more than
    ``tolerance``, or when any of the values is not a number.

    Attributes:
        column: the column that holds the product.
        factors: the columns to multiply.
        tolerance: the largest difference allowed. The default, half a cent,
            accepts amounts rounded to two decimals.
    """

    column: str
    factors: tuple[str, ...]
    tolerance: float = 0.005

    def __post_init__(self) -> None:
        if isinstance(self.factors, str):
            raise ValueError(f"the factors of {self.column!r} must be a list, not one text")
        object.__setattr__(self, "factors", tuple(self.factors))
        if len(self.factors) < 2:
            raise ValueError(f"the product {self.column!r} needs at least two factors")
        if not 0 <= self.tolerance < float("inf"):
            raise ValueError(f"the tolerance for {self.column!r} must be zero or more, and finite")

    def __str__(self) -> str:
        return f"equals {' * '.join(self.factors)}"

    @property
    def columns(self) -> tuple[str, ...]:
        """Every column the rule reads, each once."""
        return tuple(dict.fromkeys((self.column, *self.factors)))

    def allows(self, rows: pd.DataFrame) -> np.ndarray:
        """Mark the rows that keep the rule. ``rows`` holds no nulls."""
        numeric = np.ones(len(rows), dtype=bool)
        for name in self.columns:
            numeric &= ~_wrong_type(rows[name], "number")
        numbers = rows[numeric]
        product = np.ones(len(numbers))
        for name in self.factors:
            product *= numbers[name].to_numpy(dtype=float)
        # The small relative slack is for floating point: 8.005 - 8 comes out
        # a little over 0.005, and such errors grow with the size of the values.
        allowed = np.zeros(len(rows), dtype=bool)
        allowed[numeric] = np.isclose(
            numbers[self.column].to_numpy(dtype=float), product, rtol=1e-12, atol=self.tolerance
        )
        return allowed


@dataclass(frozen=True)
class Compare:
    """Two columns in a fixed order, such as ``Compare("ordered", "<=", "shipped")``.

    Values that cannot be ordered, such as text and a date, break the rule.
    """

    column: str
    comparison: str
    other: str

    def __post_init__(self) -> None:
        if self.comparison not in COMPARISONS:
            raise ValueError(
                f"unknown comparison {self.comparison!r}; choose from {list(COMPARISONS)}"
            )
        if self.column == self.other:
            raise ValueError(f"column {self.column!r} is compared with itself")

    def __str__(self) -> str:
        return f"{self.comparison} {self.other}"

    @property
    def columns(self) -> tuple[str, ...]:
        """Every column the rule reads."""
        return (self.column, self.other)

    def allows(self, rows: pd.DataFrame) -> np.ndarray:
        """Mark the rows that keep the rule. ``rows`` holds no nulls."""
        left, right = rows[self.column], rows[self.other]
        try:
            return COMPARISONS[self.comparison](left, right).to_numpy(dtype=bool)
        except TypeError:  # some pair cannot be compared, so find out which
            return np.array([self._holds(*pair) for pair in zip(left, right)], dtype=bool)

    def _holds(self, left: object, right: object) -> bool:
        try:
            return bool(COMPARISONS[self.comparison](left, right))
        except TypeError:
            return False


RowRule = Product | Compare


def check_rows(frame: pd.DataFrame, rules: Sequence[RowRule]) -> Report:
    """Check each row against rules that use several of its columns.

    Each rule is reported separately, under the column it is about. A rule
    that uses a column missing from the table, or one that appears in it more
    than once, is not run; the column is reported instead.
    """
    present = list(frame.columns)
    names = list(dict.fromkeys(name for rule in rules for name in rule.columns))
    missing = [name for name in names if name not in present]
    repeated = [name for name in names if present.count(name) > 1]
    results = [
        column_result("rule columns present", "missing", missing),
        column_result("rule column names unique", "repeated", repeated),
    ]
    for rule in rules:
        if any(name in missing or name in repeated for name in rule.columns):
            continue
        used = frame[list(rule.columns)]
        filled = used.notna().all(axis=1).to_numpy(dtype=bool)
        broken = np.zeros(len(used), dtype=bool)
        broken[filled] = ~rule.allows(used[filled])
        problem = "break the rule"
        if broken.any():
            first = int(np.argmax(broken))
            example = ", ".join(f"{name}={show(used[name].iloc[first])}" for name in rule.columns)
            problem += f", such as {example}"
        results.append(row_result(str(rule), rule.column, broken, problem))
    return Report(results=tuple(results), n_rows=len(frame))
