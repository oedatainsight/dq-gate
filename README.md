# dq-gate

[![tests](https://github.com/oedatainsight/dq-gate/actions/workflows/tests.yml/badge.svg)](https://github.com/oedatainsight/dq-gate/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![pandas](https://img.shields.io/badge/built%20on-pandas-150458)
![Layers](https://img.shields.io/badge/contracts-bronze%20%C2%B7%20silver%20%C2%B7%20gold-orange)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Schema validation and data-quality checks for bronze, silver and gold pipeline
tables, written in pandas and tested on synthetic tables where the bad rows are
known in advance.

A data-quality check can be wrong in two ways: it can miss a bad row, or flag a
good one. Neither shows up when the check is only run on real data, because
nobody knows which rows are really bad. So this repo starts from a table with
faults planted on purpose, and each check is tested on whether it finds exactly
those rows.

<p align="center">
  <img src="docs/images/planted_versus_found.png" alt="Seven kinds of fault planted in a 10,000-row synthetic orders table. Each check finds every planted row and flags no clean row." width="92%">
</p>

The project is at an early stage. [ROADMAP.md](ROADMAP.md) lists what is done
and what comes next.

## How it fits a pipeline

```mermaid
flowchart LR
    SRC["Source load"] --> B{"Bronze contract<br/>columns and types"}
    B -- accepted --> S{"Silver contract<br/>+ keys, value rules"}
    S -- accepted --> G{"Gold contract<br/>+ references, row rules"}
    G -- accepted --> OUT["Reporting tables"]
    B -. held back .-> Q["Quarantine<br/>each row with its reasons"]
    S -. held back .-> Q
    G -. held back .-> Q
    S --- R["Reconciliation<br/>totals agree between layers"] --- G
```

Each layer's contract is the one before it, tightened. A row that breaks a
rule is held back with the reason attached, and the rest of the table goes on.

| The question | The check | Section |
| --- | --- | --- |
| Are the columns there, with the right types? | `check_schema` | [Schema check](#schema-check) |
| Is each row one thing, once? | `check_key` | [Key check](#key-check) |
| Does every foreign key point at something? | `check_reference` | [Referential check](#referential-check) |
| Is each value allowed? | `check_values` | [Value rules](#value-rules) |
| Do the columns of a row agree with each other? | `check_rows` | [Row rules](#row-rules) |
| Is the data recent, and is there the usual amount? | `check_freshness`, `check_volume` | [Freshness check](#freshness-check), [Volume check](#volume-check) |
| How much does a problem matter? | `Policy`, `apply_policies` | [Severity and tolerance](#severity-and-tolerance) |
| Which rows go on? | `split_rows` | [Gate](#gate) |
| What must hold at each layer? | `Contract`, `check_contract` | [Contracts for each layer](#contracts-for-each-layer) |
| Did anything get lost between layers? | `check_reconciliation` | [Reconciliation](#reconciliation) |

## Install

```bash
pip install -e ".[dev]"
pytest -q
```

## Schema check

```python
from dq_gate import Column, Schema, check_schema, simulate_orders

schema = Schema(
    [
        Column("order_id", "integer"),
        Column("customer_id", "integer"),
        Column("order_date", "datetime"),
        Column("quantity", "integer"),
        Column("unit_price", "number"),
        Column("currency", "string"),
        Column("amount", "number"),
        Column("coupon", "string", nullable=True),
    ]
)

orders = simulate_orders(n=1_000, faults={"null_customer_id": 7}, seed=1)
report = check_schema(orders.frame, schema)

print(report)
```

```text
FAILED: 15 of 17 checks passed on 1,000 rows
  table: columns present: missing coupon
  customer_id: not null: 7 of 1,000 rows null
    at rows 147, 337, 459, 500, 665 and 2 more
```

`report.passed` is the overall answer, and each entry in `report.failures` has
the positions of every failing row, not only the ones printed.

- **Types** are `integer`, `number`, `string`, `datetime` and `boolean`. They
  are judged by the values and not by the pandas dtype, so an integer column
  that pandas stored as floats because of one null is still an integer column.
- **Nothing is converted.** The text `"12"` is not an integer. Parsing it would
  hide the upstream change that turned it into text.
- **A null is reported once**, as a null, and never as a wrong type as well.
- **Undeclared columns** fail the check unless the schema sets
  `allow_extra=True`. Column order is not checked.

## Key check

```python
from dq_gate import check_key, simulate_orders

faults = {"duplicate_order_id": 2, "null_customer_id": 3}
orders = simulate_orders(n=1_000, faults=faults, seed=1)

print(check_key(orders.frame, "order_id"))
print(check_key(orders.frame, ["customer_id", "order_date"]))
```

```text
FAILED: 3 of 4 checks passed on 1,000 rows
  order_id: key unique: 4 of 1,000 rows share a key (2 repeated keys, such as order_id=338)
    at rows 337, 665, 843, 890
FAILED: 4 of 5 checks passed on 1,000 rows
  customer_id: key not null: 3 of 1,000 rows null
    at rows 147, 459, 500
```

- **Every row that shares a key is listed**, not only the later copies. The
  table alone does not say which of them is right, so two duplicated orders
  show up as four rows.
- **A null in any key column** means the row has no key. It is reported as null
  and never as a duplicate as well.
- **A composite key** is a list of columns. Each may repeat on its own; only the
  combination has to be unique.

## Referential check

```python
from dq_gate import check_reference, simulate_orders

faults = {"unknown_customer_id": 4, "null_customer_id": 3}
orders = simulate_orders(n=1_000, faults=faults, seed=1)

print(check_reference(orders.frame, "customer_id", orders.customers, parent_name="customers"))
```

```text
FAILED: 4 of 5 checks passed on 1,000 rows
  customer_id: exists in customers: 4 of 1,000 rows have no match (4 unknown keys, such as customer_id=294.0)
    at rows 459, 500, 665, 890
```

An inner join with the customers table would drop these orders without saying
so.

- **A null refers to nothing**, so the three orders without a customer are not
  listed here. The schema check says whether nulls are allowed.
- **Unknown keys are counted as well as rows**, which tells one missing customer
  with many orders from many missing customers.
- **A composite key** is a list of columns and has to match as a whole. Give
  `parent_key` when the parent table uses other names, as in
  `check_reference(staff, "manager_id", staff, "employee_id")`.
- **Nothing is converted.** The number `7` matches `7.0`, but not the text `"7"`.
- **The parent table is not checked for duplicates.** Use `check_key` on it for
  that.

## Value rules

```python
from dq_gate import InRange, Matches, OneOf, check_values, simulate_orders

faults = {"negative_quantity": 6, "unknown_currency": 2}
orders = simulate_orders(n=1_000, faults=faults, seed=1)

rules = [
    InRange("quantity", minimum=1),
    InRange("order_date", maximum=orders.loaded_at),
    OneOf("currency", ["EUR", "GBP", "USD"]),
    Matches("currency", "[A-Z]{3}"),
]
print(check_values(orders.frame, rules))
```

```text
FAILED: 4 of 6 checks passed on 1,000 rows
  quantity: at least 1: 6 of 1,000 rows break the rule, such as -3
    at rows 147, 459, 500, 665, 843 and 1 more
  currency: one of EUR, GBP, USD: 2 of 1,000 rows break the rule, such as 'XXX'
    at rows 337, 442
```

The unknown currency is `XXX`, which has the right shape and so passes the
pattern. Only the list catches it.

- **`InRange`** includes both ends, and either can be left out. It works on
  anything that can be ordered, such as numbers and dates.
- **`OneOf`** compares exactly, so `usd` is not `USD`.
- **`Matches`** needs the whole text to match the pattern, not just part of it.
- **A null breaks no rule.** The schema check says whether nulls are allowed.
- **A value of the wrong kind breaks the rule**, such as text in a range of
  numbers.

## Row rules

```python
from dq_gate import Compare, Product, check_rows, simulate_orders

faults = {"amount_mismatch": 3, "negative_quantity": 2}
orders = simulate_orders(n=1_000, faults=faults, seed=1)

rules = [
    Product("amount", ["quantity", "unit_price"]),
    Compare("unit_price", "<=", "amount"),
]
print(check_rows(orders.frame, rules))
```

```text
FAILED: 2 of 4 checks passed on 1,000 rows
  amount: equals quantity * unit_price: 3 of 1,000 rows break the rule, such as amount=73.45, quantity=9, unit_price=8.05
    at rows 459, 665, 890
  unit_price: <= amount: 2 of 1,000 rows break the rule, such as unit_price=137.83, amount=-413.49
    at rows 147, 500
```

An order with a negative quantity still multiplies out, so the first rule lets
it through. The second catches it, because the amount is below the price of a
single unit.

- **`Product`** allows a difference of half a cent, so amounts rounded to two
  decimals pass. Set `tolerance` for anything else.
- **`Compare`** takes `<`, `<=`, `==`, `!=`, `>=` or `>`, and works on numbers,
  dates and text.
- **A null in any column the rule uses** means the row cannot be judged, so it
  breaks no rule. The schema check says whether nulls are allowed.
- **Values of the wrong kind break the rule**, such as text in a product or a
  number that should come before a date.

## Freshness check

```python
from dq_gate import check_freshness, simulate_orders

orders = simulate_orders(n=1_000, faults={"future_order_date": 3}, seed=1)

print(check_freshness(orders.frame, "order_date", as_of="2026-02-03", max_age="1D"))
```

```text
FAILED: 2 of 3 checks passed on 1,000 rows
  order_date: newest at most 1 day old: newest is 2026-01-30 23:15:34, 3 days 00:44:26 before 2026-02-03 00:00:00 (3 later dates left out)
```

When a pipeline stops loading, every row already in the table is still correct.
Only the age of the newest one gives it away.

- **Dates after `as_of` are left out.** One order dated next month by mistake
  would otherwise make the table look fresh until next month.
- **`as_of` has to be given.** The current time is never used on its own, so
  the same table and the same `as_of` always give the same answer.
- **A table with no usable date is not fresh**, whether it is empty, all null or
  holds its dates as text.
- **Time zones are respected**, but a date with a time zone cannot be compared
  with an `as_of` that has none, or the reverse.

## Volume check

```python
from dq_gate import check_volume, simulate_orders

orders = simulate_orders(n=430, seed=1)

print(check_volume(orders.frame, [1_012, 987, 1_004, 35, 995], max_change=0.2))
```

```text
FAILED: 0 of 1 checks passed on 430 rows
  table: row count within 20% of recent loads: 430 rows, 565 fewer than the usual 995 (median of 5 loads)
```

Every one of these 430 orders is clean, so no check on the rows would object.

- **The usual count is the median** of the recent loads, so the odd load of 35
  rows hardly moves it. The mean of the same five loads is about 807.
- **`max_change`** is a share of the usual count and works in both directions,
  because a file loaded twice is as wrong as half a file. A change exactly that
  large is accepted.
- **An empty load never passes**, unless recent loads are usually empty too.
- **The history is yours to keep.** The check takes the counts as a list and
  stores nothing.

## Severity and tolerance

```python
from dq_gate import InRange, OneOf, Policy, apply_policies, check_values, simulate_orders

faults = {"unknown_currency": 2, "future_order_date": 7}
orders = simulate_orders(n=1_000, faults=faults, seed=1)

rules = [
    InRange("quantity", minimum=1),
    InRange("order_date", maximum=orders.loaded_at),
    OneOf("currency", ["EUR", "GBP", "USD"]),
]
policies = [
    Policy("order_date", severity="warn"),
    Policy("currency", tolerance=0.005),
]
print(apply_policies(check_values(orders.frame, rules), policies))
```

```text
PASSED: 4 of 5 checks passed on 1,000 rows
  warning: order_date: at most 2026-01-31 00:00:00: 7 of 1,000 rows break the rule, such as Timestamp('2026-02-15 02:52:10')
    at rows 147, 337, 442, 459, 500 and 2 more
  tolerated: currency: one of EUR, GBP, USD: 2 of 1,000 rows break the rule, such as 'XXX' (0.5% allowed)
    at rows 665, 890
```

The checks say what is wrong, and a policy says how much it matters. Without
policies two checks fail here. With them the table passes, and both problems are
still in the report.

- **`severity="warn"`** reports a problem without failing the table. It is
  listed in `report.warnings` and not in `report.failures`.
- **`tolerance`** is the share of the table's rows that may be bad. A share
  exactly that large is accepted, and one row more fails the check. What was
  accepted is listed in `report.tolerated`.
- **A policy covers every check on its column**, or only the one named, as in
  `Policy("customer_id", "not null", tolerance=0.01)`. The one that names a
  check wins. `Policy(None, "no unexpected columns", severity="warn")` is for a
  check on the table as a whole.
- **A policy that matches no check is refused**, so a misspelled name does not
  go unnoticed. If the table's columns are themselves wrong, some checks were
  never run, and policies without a check are then left unused.

## Gate

```python
from dq_gate import OneOf, Policy, apply_policies, check_key, check_values, simulate_orders, split_rows

faults = {"duplicate_order_id": 2, "unknown_currency": 3}
orders = simulate_orders(n=1_000, faults=faults, seed=1)

key = check_key(orders.frame, "order_id")
values = check_values(orders.frame, [OneOf("currency", ["EUR", "GBP", "USD"])])
values = apply_policies(values, [Policy("currency", tolerance=0.01)])

split = split_rows(orders.frame, [key, values])
print(split)
print(split.quarantined[["order_id", "currency", "quarantine_reasons"]])
```

```text
993 of 1,000 rows accepted, 7 quarantined
  order_id: key unique: 4
  currency: one of EUR, GBP, USD: 3
     order_id currency              quarantine_reasons
147       148      XXX  currency: one of EUR, GBP, USD
337       338      EUR            order_id: key unique
459       460      XXX  currency: one of EUR, GBP, USD
500       501      XXX  currency: one of EUR, GBP, USD
665       844      GBP            order_id: key unique
843       844      EUR            order_id: key unique
890       338      USD            order_id: key unique
```

`split.accepted` holds the other rows, unchanged and ready for the next layer.

- **Every row ends up in exactly one part**, in its old order and with its old
  index. A row with several problems is quarantined once, with all its reasons.
- **Tolerated rows are held back too.** A tolerance says that the table may go
  on despite a few bad rows, not that those rows are good.
- **Rows that only get a warning go through.**
- **All rows that share a key are held back**, because nothing in the table says
  which one is right.
- **A failure that is not about rows holds back the whole table**, such as a
  missing column or stale data. `split.blockers` lists those checks.
- **The gate does not judge how many rows it holds back.** To stop a load with
  too many of them, look at `passed` on the reports.

## Contracts for each layer

```python
from dq_gate import (
    Column, Contract, InRange, OneOf, Policy, Product, Reference, Schema,
    check_contract, simulate_orders,
)

bronze = Contract(
    "bronze",
    Schema(
        [
            Column("order_id", "integer", nullable=True),
            Column("customer_id", "integer", nullable=True),
            Column("quantity", "integer", nullable=True),
            Column("unit_price", "number", nullable=True),
            Column("currency", "string", nullable=True),
            Column("amount", "number", nullable=True),
        ],
        allow_extra=True,
    ),
)
silver = bronze.tighten(
    "silver",
    columns=[Column("order_id", "integer"), Column("order_date", "datetime")],
    keys=["order_id"],
    values=[InRange("quantity", minimum=1), OneOf("currency", ["EUR", "GBP", "USD"])],
    policies=[Policy("currency", "one of EUR, GBP, USD", tolerance=0.01)],
)
gold = silver.tighten(
    "gold",
    columns=[Column("customer_id", "integer")],
    allow_extra=False,
    references=[Reference("customer_id", "customers")],
    rows=[Product("amount", ["quantity", "unit_price"])],
    policies=[],
)

faults = {"unknown_currency": 2, "null_customer_id": 3, "amount_mismatch": 4}
orders = simulate_orders(n=1_000, faults=faults, seed=1)

for contract in [bronze, silver, gold]:
    print(contract.name, check_contract(orders.frame, contract, {"customers": orders.customers}))
```

```text
bronze PASSED: 8 of 8 checks passed on 1,000 rows
silver PASSED: 15 of 15 checks passed on 1,000 rows
  tolerated: currency: one of EUR, GBP, USD: 2 of 1,000 rows break the rule, such as 'XXX' (1% allowed)
    at rows 665, 890
gold FAILED: 18 of 21 checks passed on 1,000 rows
  customer_id: not null: 3 of 1,000 rows null
    at rows 147, 459, 500
  currency: one of EUR, GBP, USD: 2 of 1,000 rows break the rule, such as 'XXX'
    at rows 665, 890
  amount: equals quantity * unit_price: 4 of 1,000 rows break the rule, such as amount=1088.24, quantity=7, unit_price=155.32
    at rows 337, 442, 843, 894
```

A contract holds everything a table has to satisfy at one layer. Bronze only
asks for the right types, silver for rows that make sense on their own, and
gold for rows that also fit the customers table and add up. `split_rows` takes
the report of a contract like any other.

- **`tighten` can only ask for more.** It adds keys, references and rules to
  those already there, and refuses a change that would accept what the earlier
  contract fails. So a table that passes gold also passes silver and bronze.
- **That covers policies too.** The one above names its check. A tolerance for
  the whole `currency` column would be refused, because it would also loosen
  the type check that bronze makes in full.
- **`policies` replaces the earlier ones**, so gold's empty list makes every
  check count. Left out, the earlier policies stay.
- **A new column can only be added** when the earlier contract allows extra
  columns, as bronze does here.
- **A missing column is reported once**, however many rules use it.
- **A table with other columns**, such as daily totals, needs a `Contract` of
  its own.
- **Freshness and volume are not part of a contract**, because they depend on
  the time and on earlier loads. Run them beside it.

## Reconciliation

```python
from dq_gate import check_reconciliation, simulate_orders

orders = simulate_orders(n=1_000, faults={"unknown_customer_id": 2}, seed=1)
silver = orders.frame

joined = silver.merge(orders.customers, on="customer_id")
gold = joined.groupby("currency", as_index=False).agg(
    revenue=("amount", "sum"), orders=("order_id", "size")
)
print(
    check_reconciliation(
        gold, silver, "currency", totals={"revenue": "amount"}, count="orders", source_name="silver"
    )
)
```

```text
FAILED: 8 of 10 checks passed on 3 rows
  revenue: equals sum of amount in silver: 2 of 3 rows differ, such as 161861.14 instead of 162115.74 at currency='GBP'
    at rows 1, 2
  orders: equals number of silver rows: 2 of 3 rows differ, such as 325 instead of 326 at currency='GBP'
    at rows 1, 2
```

The join dropped two orders whose customer does not exist. Nothing in the gold
table looks wrong, and the loss only shows when silver is added up again.

- **Each group is compared**, not only the grand total. An amount booked under
  the wrong currency leaves that total unchanged.
- **A group missing from the summary fails the table**, since there is no row to
  blame. A summary row with nothing behind it is reported as a row.
- **Nulls in the grouping column are a group too.** pandas leaves them out of a
  `groupby` unless told otherwise, and that loss is reported.
- **Totals may differ by half a cent**, which `tolerance` changes. Counts have
  to match exactly.
- **Nulls among the amounts count for nothing**, as in SQL. Text or infinity
  cannot be added, so it is reported and that total is not compared.
- **Several grouping columns** are given as a list, such as
  `["order_day", "currency"]`.

## A table with known faults

```python
from dq_gate import simulate_orders

orders = simulate_orders(n=1_000, faults={"null_customer_id": 5, "negative_quantity": 3}, seed=1)

print(orders.frame.head())
print(orders.planted["null_customer_id"])  # the five row positions with no customer
print(len(orders.clean_rows))              # 992
```

`simulate_orders` makes an orders table, along with the customers it refers to,
and plants the faults you ask for, each in its own rows, so no row has two
things wrong with it:

| Fault | What is wrong with the row |
| --- | --- |
| `null_customer_id` | The customer is missing |
| `unknown_customer_id` | The customer is not in `orders.customers` |
| `duplicate_order_id` | The order number belongs to another order |
| `negative_quantity` | The quantity is below zero (the amount still matches it) |
| `unknown_currency` | The currency is not one of `CURRENCIES` |
| `future_order_date` | The order is dated after the load |
| `amount_mismatch` | The amount is not quantity times unit price |

With no faults requested, every row is clean.
