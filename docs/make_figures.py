"""Draw the README figure from the package itself.

Plants a known number of each fault in a synthetic orders table, runs the
check that is meant to find it, and plots planted rows against flagged rows.

    pip install -e ".[figures]"
    python docs/make_figures.py

The image is written to docs/images/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dq_gate import (
    Column,
    InRange,
    OneOf,
    Product,
    Schema,
    check_key,
    check_reference,
    check_rows,
    check_schema,
    check_values,
    simulate_orders,
)

OUT = Path(__file__).parent / "images"

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

FAULTS = {
    "null_customer_id": 40,
    "unknown_customer_id": 25,
    "duplicate_order_id": 15,
    "negative_quantity": 30,
    "unknown_currency": 20,
    "future_order_date": 35,
    "amount_mismatch": 45,
}
N_ROWS = 10_000


def flagged_rows(report, check_name: str) -> set[int]:
    rows: set[int] = set()
    for result in report.results:
        if not result.passed and result.name == check_name:
            rows.update(result.rows)
    return rows


def measure() -> list[tuple[str, str, int, int, int]]:
    """(fault, check that finds it, planted, planted rows flagged, other rows flagged)."""
    orders = simulate_orders(n=N_ROWS, faults=FAULTS, seed=7)
    frame = orders.frame
    schema = check_schema(frame, Schema([Column("customer_id", "integer")], allow_extra=True))
    reference = check_reference(frame, "customer_id", orders.customers, parent_name="customers")
    key = check_key(frame, "order_id")
    values = check_values(
        frame,
        [
            InRange("quantity", minimum=1),
            OneOf("currency", ["EUR", "GBP", "USD"]),
            InRange("order_date", maximum=orders.loaded_at),
        ],
    )
    rows = check_rows(frame, [Product("amount", ["quantity", "unit_price"])])

    found_by = {
        "null_customer_id": ("Schema check", schema, "customer_id: not null"),
        "unknown_customer_id": ("Referential check", reference, "customer_id: exists in customers"),
        "duplicate_order_id": ("Key check", key, "order_id: key unique"),
        "negative_quantity": ("Value rule", values, "quantity: at least 1"),
        "unknown_currency": ("Value rule", values, "currency: one of EUR, GBP, USD"),
        "future_order_date": ("Value rule", values, None),
        "amount_mismatch": ("Row rule", rows, "amount: equals quantity * unit_price"),
    }
    out = []
    for fault, (label, report, name) in found_by.items():
        if name is None:  # the date rule's name carries the load time
            name = next(r.name for r in report.results if r.column == "order_date")
        flagged = flagged_rows(report, name)
        planted = set(int(i) for i in orders.planted[fault])
        out.append((fault, label, len(planted), len(planted & flagged), len(flagged - planted)))
    return out


def planted_versus_found() -> None:
    results = measure()
    for row in results:
        print(row)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": GRID,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    y = np.arange(len(results))
    height = 0.34
    planted = [r[2] for r in results]
    found = [r[3] for r in results]
    ax.barh(y - height / 2 - 0.02, planted, height=height, color=ORANGE, label="rows planted with the fault")
    ax.barh(y + height / 2 + 0.02, found, height=height, color=BLUE, label="of those, rows the check flagged")
    for i, (fault, label, n_planted, n_found, n_other) in enumerate(results):
        note = f"{n_found} of {n_planted} found"
        if n_other:
            note += f" · plus the {n_other} orders they collide with"
        else:
            note += " · 0 clean rows flagged"
        ax.annotate(note, (max(n_planted, n_found), i), xytext=(8, 0), textcoords="offset points", va="center", color=MUTED, fontsize=9.5)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{fault}\n{label}" for fault, label, *_ in results], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, max(planted) * 1.75)
    ax.set_xlabel("Rows")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title("Every planted fault is found, and nothing else is flagged", loc="left", fontweight="bold", fontsize=13, pad=34)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, fontsize=10, borderaxespad=0.2)
    fig.text(
        0.01,
        -0.07,
        f"Synthetic orders table, {N_ROWS:,} rows, {sum(planted)} faults planted across seven kinds (seed 7). "
        "A duplicate key holds back both orders that share it,\nbecause nothing in the table says which one is right.",
        color=MUTED,
        fontsize=8.5,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "planted_versus_found.png")
    print(f"wrote {OUT / 'planted_versus_found.png'}")


if __name__ == "__main__":
    planted_versus_found()
