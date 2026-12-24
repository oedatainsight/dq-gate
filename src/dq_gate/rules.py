"""Rules for the values in one column: a range, a list, or a text pattern.

A null breaks no rule here. Whether a column may hold nulls is for the schema
to say, and reporting the same row twice would make one fault look like two.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .report import Report, column_result, row_result, show


@dataclass(frozen=True)
class InRange:
    """Values from ``minimum`` to ``maximum``, both included.

    Either end can be left out. A value that cannot be compared with the
    bounds, such as text in a column of numbers, breaks the rule.
    """

    column: str
    minimum: object = None
    maximum: object = None

    def __post_init__(self) -> None:
        bounds = [bound for bound in (self.minimum, self.maximum) if bound is not None]
        if not bounds:
            raise ValueError(f"the range for {self.column!r} needs a minimum or a maximum")
        if any(pd.isna(bound) for bound in bounds):
            raise ValueError(f"the range for {self.column!r} has a null bound")
        if len(bounds) == 2 and self.minimum > self.maximum:
            raise ValueError(f"the range for {self.column!r} has its minimum above its maximum")

    def __str__(self) -> str:
        if self.maximum is None:
            return f"at least {self.minimum}"
        if self.minimum is None:
            return f"at most {self.maximum}"
        return f"from {self.minimum} to {self.maximum}"

    def allows(self, values: pd.Series) -> np.ndarray:
        """Mark the values that keep the rule. ``values`` holds no nulls."""
        try:
            return self._within(values)
        except TypeError:  # some value cannot be compared, so find out which
            return np.array([self._holds(value) for value in values], dtype=bool)

    def _within(self, values: pd.Series) -> np.ndarray:
        allowed = np.ones(len(values), dtype=bool)
        if self.minimum is not None:
            allowed &= (values >= self.minimum).to_numpy(dtype=bool)
        if self.maximum is not None:
            allowed &= (values <= self.maximum).to_numpy(dtype=bool)
        return allowed

    def _holds(self, value: object) -> bool:
        try:
            return bool(
                (self.minimum is None or value >= self.minimum)
                and (self.maximum is None or value <= self.maximum)
            )
        except TypeError:
            return False


@dataclass(frozen=True)
class OneOf:
    """Values from a fixed list. Text must match exactly, including its case."""

    column: str
    allowed: tuple

    def __post_init__(self) -> None:
        if isinstance(self.allowed, str):
            raise ValueError(f"the allowed values for {self.column!r} must be a list, not one text")
        object.__setattr__(self, "allowed", tuple(self.allowed))
        if not self.allowed:
            raise ValueError(f"the list of allowed values for {self.column!r} is empty")

    def __str__(self) -> str:
        return f"one of {', '.join(str(value) for value in self.allowed)}"

    def allows(self, values: pd.Series) -> np.ndarray:
        """Mark the values that keep the rule. ``values`` holds no nulls."""
        return values.isin(self.allowed).to_numpy(dtype=bool)


@dataclass(frozen=True)
class Matches:
    """Text that matches a regular expression from its first character to its last.

    A value that is not text breaks the rule.
    """

    column: str
    pattern: str

    def __post_init__(self) -> None:
        try:
            re.compile(self.pattern)
        except re.error as error:
            raise ValueError(
                f"the pattern for {self.column!r} is not a valid regular expression: {error}"
            ) from error

    def __str__(self) -> str:
        return f"matches {self.pattern}"

    def allows(self, values: pd.Series) -> np.ndarray:
        """Mark the values that keep the rule. ``values`` holds no nulls."""
        full_match = re.compile(self.pattern).fullmatch
        return np.array(
            [isinstance(value, str) and full_match(value) is not None for value in values],
            dtype=bool,
        )


Rule = InRange | OneOf | Matches


def check_values(frame: pd.DataFrame, rules: Sequence[Rule]) -> Report:
    """Check columns against rules for their values.

    A column can have several rules, and each is reported separately. Rules
    for a column that is missing from the table, or appears in it more than
    once, are not run; the column is reported instead.
    """
    present = list(frame.columns)
    names = list(dict.fromkeys(rule.column for rule in rules))
    missing = [name for name in names if name not in present]
    repeated = [name for name in names if present.count(name) > 1]
    results = [
        column_result("rule columns present", "missing", missing),
        column_result("rule column names unique", "repeated", repeated),
    ]
    for rule in rules:
        if rule.column in missing or rule.column in repeated:
            continue
        values = frame[rule.column]
        filled = values.notna().to_numpy(dtype=bool)
        broken = np.zeros(len(values), dtype=bool)
        broken[filled] = ~rule.allows(values[filled])
        problem = "break the rule"
        if broken.any():
            problem += f", such as {show(values.iloc[int(np.argmax(broken))])}"
        results.append(row_result(str(rule), rule.column, broken, problem))
    return Report(results=tuple(results), n_rows=len(frame))
