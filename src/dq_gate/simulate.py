"""Synthetic tables with faults planted in known rows.

A check can only be tested properly when the bad rows are known, so the
simulator returns the table together with the positions of every fault in it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

CURRENCIES = ("EUR", "GBP", "USD")
"""The currencies a clean order can have."""

FAULTS = (
    "null_customer_id",
    "unknown_customer_id",
    "duplicate_order_id",
    "negative_quantity",
    "unknown_currency",
    "future_order_date",
    "amount_mismatch",
)
"""The faults ``simulate_orders`` can plant."""


@dataclass(frozen=True)
class SimulatedOrders:
    """An orders table, the customers it refers to, and the truth about it.

    Attributes:
        frame: the table, one row per order.
        customers: every customer there is, one per row.
        planted: for each fault requested, the sorted row positions that hold
            it. No row holds more than one fault.
        loaded_at: when the table was loaded. Clean orders are dated before it.
    """

    frame: pd.DataFrame
    customers: pd.DataFrame
    planted: dict[str, np.ndarray]
    loaded_at: pd.Timestamp

    @property
    def clean_rows(self) -> np.ndarray:
        """Positions of the rows with no planted fault."""
        clean = np.ones(len(self.frame), dtype=bool)
        for rows in self.planted.values():
            clean[rows] = False
        return np.flatnonzero(clean)


def simulate_orders(
    n: int = 1_000,
    faults: Mapping[str, int] | None = None,
    *,
    loaded_at: str | pd.Timestamp = "2026-01-31",
    seed: int | None = None,
) -> SimulatedOrders:
    """Simulate an orders table with a chosen number of each fault.

    A duplicated order number is copied from a clean row, and each clean row
    is copied at most once. The planted position is the row that received the
    copy; the row it came from still counts as clean.

    Args:
        n: number of rows.
        faults: how many rows to give each fault, by a name in ``FAULTS``.
        loaded_at: load time. Clean orders fall in the 30 days before it.
        seed: seed for the random generator.
    """
    faults = dict(faults or {})
    if n < 0:
        raise ValueError("n must not be negative")
    unknown = sorted(set(faults) - set(FAULTS))
    if unknown:
        raise ValueError(f"unknown faults {unknown}; choose from {list(FAULTS)}")
    if any(count < 0 for count in faults.values()):
        raise ValueError("fault counts must not be negative")
    duplicates = faults.get("duplicate_order_id", 0)
    needed = sum(faults.values()) + duplicates
    if needed > n:
        raise ValueError(
            f"these faults need at least {needed} rows (a duplicate also needs "
            f"a clean row to copy), but n is {n}"
        )

    rng = np.random.default_rng(seed)
    loaded_at = pd.Timestamp(loaded_at)

    order_id = np.arange(1, n + 1)
    n_customers = max(n // 4, 1)
    # Whole-number floats, because pandas has no plain integer column with nulls.
    customer_id = rng.integers(1, n_customers + 1, size=n).astype(float)
    age_in_seconds = rng.integers(1, 30 * 24 * 3600, size=n)
    quantity = rng.integers(1, 10, size=n)
    unit_price = rng.integers(100, 20_000, size=n) / 100
    currency = rng.choice(np.array(CURRENCIES, dtype=object), size=n)

    shuffled = rng.permutation(n)
    planted: dict[str, np.ndarray] = {}
    start = 0
    for name, count in faults.items():
        planted[name] = np.sort(shuffled[start : start + count])
        start += count
    donors = shuffled[start : start + duplicates]

    def rows(name: str) -> np.ndarray:
        return planted.get(name, np.array([], dtype=int))

    customer_id[rows("null_customer_id")] = np.nan
    customer_id[rows("unknown_customer_id")] += n_customers  # past the last customer
    order_id[rows("duplicate_order_id")] = order_id[donors]
    quantity[rows("negative_quantity")] *= -1
    currency[rows("unknown_currency")] = "XXX"
    age_in_seconds[rows("future_order_date")] *= -1
    amount = np.round(quantity * unit_price, 2)
    amount[rows("amount_mismatch")] += 1.0

    frame = pd.DataFrame(
        {
            "order_id": order_id,
            "customer_id": customer_id,
            "order_date": loaded_at - pd.to_timedelta(age_in_seconds, unit="s"),
            "quantity": quantity,
            "unit_price": unit_price,
            "currency": currency,
            "amount": amount,
        }
    )
    customers = pd.DataFrame({"customer_id": np.arange(1, n_customers + 1)})
    return SimulatedOrders(
        frame=frame, customers=customers, planted=planted, loaded_at=loaded_at
    )
