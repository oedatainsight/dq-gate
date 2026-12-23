# dq-gate

Schema validation and data-quality checks for bronze, silver and gold pipeline
tables, written in pandas and tested on synthetic tables where the bad rows are
known in advance.

A data-quality check can be wrong in two ways: it can miss a bad row, or flag a
good one. Neither shows up when the check is only run on real data, because
nobody knows which rows are really bad. So this repo starts from a table with
faults planted on purpose, and each check is tested on whether it finds exactly
those rows.

The project is at an early stage. [ROADMAP.md](ROADMAP.md) lists what is done
and what comes next.

## Install

```bash
pip install -e ".[dev]"
pytest -q
```

## A table with known faults

```python
from dq_gate import simulate_orders

orders = simulate_orders(n=1_000, faults={"null_customer_id": 5, "negative_quantity": 3}, seed=1)

print(orders.frame.head())
print(orders.planted["null_customer_id"])  # the five row positions with no customer
print(len(orders.clean_rows))              # 992
```

`simulate_orders` makes an orders table and plants the faults you ask for, each
in its own rows, so no row has two things wrong with it:

| Fault | What is wrong with the row |
| --- | --- |
| `null_customer_id` | The customer is missing |
| `duplicate_order_id` | The order number belongs to another order |
| `negative_quantity` | The quantity is below zero (the amount still matches it) |
| `unknown_currency` | The currency is not one of `CURRENCIES` |
| `future_order_date` | The order is dated after the load |
| `amount_mismatch` | The amount is not quantity times unit price |

With no faults requested, every row is clean.
