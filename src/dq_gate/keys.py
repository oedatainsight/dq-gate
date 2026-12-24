"""Check that a key identifies each row of a table.

A key fails in two ways: part of it is missing, or several rows share it. The
two are kept apart. A row with a null in its key has no key, so it is reported
as null and never as a duplicate, even when several such rows look alike.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .report import Report, column_result, row_result, show


def check_key(frame: pd.DataFrame, key: str | Sequence[str]) -> Report:
    """Check that every row has a key and that no two rows share one.

    Every row that shares its key is reported, not only the later ones,
    because the table alone does not say which of them is the right one.

    When a key column is missing from the table, or appears in it more than
    once, only that is reported.

    Args:
        frame: the table.
        key: the key column, or the columns that form the key together.
    """
    names = [key] if isinstance(key, str) else list(key)
    if not names:
        raise ValueError("a key needs at least one column")
    if len(set(names)) < len(names):
        raise ValueError(f"a key cannot use a column twice: {names}")

    present = list(frame.columns)
    missing = [name for name in names if name not in present]
    repeated = [name for name in names if present.count(name) > 1]
    results = [
        column_result("key columns present", "missing", missing),
        column_result("key column names unique", "repeated", repeated),
    ]
    if missing or repeated:
        return Report(results=tuple(results), n_rows=len(frame))

    columns = frame[names]
    null = columns.isna().to_numpy(dtype=bool)
    for position, name in enumerate(names):
        results.append(row_result("key not null", name, null[:, position], "null"))

    complete = ~null.any(axis=1)
    keyed = columns[complete]
    shared = np.zeros(len(frame), dtype=bool)
    shared[complete] = keyed.duplicated(keep=False).to_numpy(dtype=bool)
    problem = "share a key"
    if shared.any():
        extra = int(keyed.duplicated().sum())
        n_keys = int(shared.sum()) - extra
        first = int(np.argmax(shared))
        example = ", ".join(f"{name}={show(columns[name].iloc[first])}" for name in names)
        problem += f" ({n_keys:,} repeated {'key' if n_keys == 1 else 'keys'}, such as {example})"
    results.append(row_result("key unique", " + ".join(map(str, names)), shared, problem))
    return Report(results=tuple(results), n_rows=len(frame))
