"""Check a table's columns, types and nulls against a declared schema.

Types are judged by the values, not by the pandas dtype, because the dtype
changes for reasons that are not faults: one null turns a whole integer
column into floats, and text is ``object`` or ``str`` depending on the pandas
version. Nothing is converted. The text ``"12"`` is not an integer here, since
silently parsing it would hide the upstream change that turned it into text.
"""

from __future__ import annotations

import datetime
import numbers
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import pandas as pd

from .report import CheckResult, Report

TYPES = ("integer", "number", "string", "datetime", "boolean")
"""The types a column can be declared as."""


@dataclass(frozen=True)
class Column:
    """One column a table should have.

    Attributes:
        name: the column's name.
        type: one of ``TYPES``. An integer is also a valid number.
        nullable: whether missing values are allowed.
    """

    name: str
    type: str
    nullable: bool = False

    def __post_init__(self) -> None:
        if self.type not in TYPES:
            raise ValueError(
                f"column {self.name!r} has unknown type {self.type!r}; choose from {list(TYPES)}"
            )


@dataclass(frozen=True)
class Schema:
    """The columns a table should have.

    Attributes:
        columns: the declared columns. Their order is not checked.
        allow_extra: whether columns that are not declared are accepted.
    """

    columns: tuple[Column, ...]
    allow_extra: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "columns", tuple(self.columns))
        names = [column.name for column in self.columns]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"columns declared more than once: {repeated}")


def check_schema(frame: pd.DataFrame, schema: Schema) -> Report:
    """Compare a table with its schema.

    The table is checked for missing, repeated and (unless allowed)
    unexpected columns. Every declared column that appears exactly once is
    then checked for nulls and for values of the wrong type. A null is only
    ever reported as a null, never as a wrong type as well.
    """
    present = list(frame.columns)
    declared = [column.name for column in schema.columns]
    missing = [name for name in declared if name not in present]
    repeated = [name for name in dict.fromkeys(present) if present.count(name) > 1]

    results = [
        _column_result("columns present", "missing", missing),
        _column_result("column names unique", "repeated", repeated),
    ]
    if not schema.allow_extra:
        extra = [name for name in dict.fromkeys(present) if name not in declared]
        results.append(_column_result("no unexpected columns", "unexpected", extra))

    for column in schema.columns:
        if column.name in missing or column.name in repeated:
            continue
        values = frame[column.name]
        null = values.isna().to_numpy(dtype=bool)
        if not column.nullable:
            results.append(_row_result("not null", column.name, null, "null"))
        wrong = np.zeros(len(values), dtype=bool)
        wrong[~null] = _wrong_type(values[~null], column.type)
        detail = f"not {column.type}"
        if wrong.any():
            detail += f", such as {values.iloc[int(np.argmax(wrong))]!r}"
        results.append(_row_result(f"type is {column.type}", column.name, wrong, detail))
    return Report(results=tuple(results), n_rows=len(frame))


def _column_result(check: str, problem: str, names: list) -> CheckResult:
    detail = f"{problem} {', '.join(str(name) for name in names)}" if names else ""
    return CheckResult(check=check, column=None, passed=not names, detail=detail)


def _row_result(check: str, column: str, bad: np.ndarray, problem: str) -> CheckResult:
    rows = tuple(np.flatnonzero(bad).tolist())
    detail = f"{len(rows):,} of {len(bad):,} rows {problem}" if rows else ""
    return CheckResult(check=check, column=column, passed=not rows, detail=detail, rows=rows)


def _wrong_type(values: pd.Series, type_: str) -> np.ndarray:
    """Mark the values that are not of ``type_``. ``values`` holds no nulls."""
    dtype = values.dtype
    held = None  # the one type every value has, when the dtype settles it
    if pd.api.types.is_bool_dtype(dtype):
        held = "boolean"
    elif pd.api.types.is_integer_dtype(dtype):
        held = "integer"
    elif pd.api.types.is_float_dtype(dtype):
        if type_ == "integer":
            floats = values.to_numpy(dtype=float)
            return ~(np.isfinite(floats) & (floats == np.floor(floats)))
        held = "number"
    elif pd.api.types.is_datetime64_any_dtype(dtype):
        held = "datetime"
    elif isinstance(dtype, pd.StringDtype):
        held = "string"
    if held is not None:
        right = held == type_ or (held == "integer" and type_ == "number")
        return np.full(len(values), not right)
    return np.array([not _is_type(value, type_) for value in values], dtype=bool)


def _is_type(value: object, type_: str) -> bool:
    if isinstance(value, (bool, np.bool_)):  # Python counts True as an integer
        return type_ == "boolean"
    if type_ == "integer":
        if isinstance(value, (float, np.floating)):
            return float(value).is_integer()
        return isinstance(value, numbers.Integral)
    if type_ == "number":
        return isinstance(value, (numbers.Real, Decimal))
    if type_ == "string":
        return isinstance(value, str)
    if type_ == "datetime":
        return isinstance(value, (datetime.datetime, np.datetime64))
    return False
