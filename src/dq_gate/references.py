"""Check that every foreign key points at a row that exists in its parent table.

An order for a customer nobody has heard of looks fine on its own, and only the
customers table shows that something is wrong. It matters later: an inner join
drops such a row without a word.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .report import Report, column_result, row_result, show


def check_reference(
    frame: pd.DataFrame,
    key: str | Sequence[str],
    parent: pd.DataFrame,
    parent_key: str | Sequence[str] | None = None,
    *,
    parent_name: str = "parent",
) -> Report:
    """Check that every key in a table exists in its parent table.

    A row with a null in its key refers to nothing, so it cannot be judged
    and is not reported; the schema says whether that null is allowed. A
    parent row with a null in its key can never be referred to.

    Values are compared as they are. The whole number 7 is the same key as
    7.0, which pandas makes of it when the column has nulls, but the text
    ``"7"`` is not.

    When a key column is missing from either table, or appears in it more
    than once, only that is reported.

    Args:
        frame: the table that holds the foreign key.
        key: its foreign key column, or the columns that form it together.
        parent: the table the key refers to.
        parent_key: the matching columns in ``parent``, in the same order.
            Left out, they have the same names as in ``key``.
        parent_name: what to call the parent table in the report.
    """
    names = _names(key)
    parent_names = names if parent_key is None else _names(parent_key)
    if len(names) != len(parent_names):
        raise ValueError(
            f"the key has {len(names)} columns but the parent key has {len(parent_names)}"
        )

    results = []
    for label, table, wanted in (
        ("reference", frame, names),
        (parent_name, parent, parent_names),
    ):
        present = list(table.columns)
        missing = [name for name in wanted if name not in present]
        repeated = [name for name in wanted if present.count(name) > 1]
        results.append(column_result(f"{label} columns present", "missing", missing))
        results.append(column_result(f"{label} column names unique", "repeated", repeated))
    if not all(result.passed for result in results):
        return Report(results=tuple(results), n_rows=len(frame))

    _, known = _complete_keys(parent, parent_names)
    known = set(known)
    filled, keys = _complete_keys(frame, names)
    orphan = np.zeros(len(frame), dtype=bool)
    orphan[filled] = [value not in known for value in keys]

    problem = "have no match"
    if orphan.any():
        unknown = dict.fromkeys(value for value in keys if value not in known)
        first = next(iter(unknown))
        example = ", ".join(f"{name}={show(value)}" for name, value in zip(names, first))
        noun = "key" if len(unknown) == 1 else "keys"
        problem += f" ({len(unknown):,} unknown {noun}, such as {example})"
    column = " + ".join(map(str, names))
    results.append(row_result(f"exists in {parent_name}", column, orphan, problem))
    return Report(results=tuple(results), n_rows=len(frame))


def _names(key: str | Sequence[str]) -> list[str]:
    names = [key] if isinstance(key, str) else list(key)
    if not names:
        raise ValueError("a key needs at least one column")
    if len(set(names)) < len(names):
        raise ValueError(f"a key cannot use a column twice: {names}")
    return names


def _complete_keys(frame: pd.DataFrame, names: list[str]) -> tuple[np.ndarray, list[tuple]]:
    """Mark the rows whose key has no null, and list those keys in row order.

    The keys are tuples of Python values. A pandas merge would first bring both
    tables to one dtype, and large integers read as floats can become equal.
    """
    columns = frame[names]
    filled = columns.notna().all(axis=1).to_numpy(dtype=bool)
    complete = columns[filled]
    return filled, list(zip(*(complete[name].tolist() for name in names)))
