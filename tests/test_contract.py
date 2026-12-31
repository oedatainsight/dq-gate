import numpy as np
import pandas as pd
import pytest

from dq_gate import (
    CURRENCIES,
    FAULTS,
    Column,
    Compare,
    Contract,
    InRange,
    OneOf,
    Policy,
    Product,
    Reference,
    Schema,
    check_contract,
    check_key,
    simulate_orders,
    split_rows,
)

TYPES = {
    "order_id": "integer",
    "customer_id": "integer",
    "order_date": "datetime",
    "quantity": "integer",
    "unit_price": "number",
    "currency": "string",
    "amount": "number",
}

BRONZE = Contract(
    "bronze",
    Schema([Column(name, type_, nullable=True) for name, type_ in TYPES.items()], allow_extra=True),
)
SILVER = BRONZE.tighten(
    "silver",
    columns=[Column(name, type_) for name, type_ in TYPES.items() if name != "customer_id"],
    keys=["order_id"],
    values=[
        InRange("quantity", minimum=1),
        InRange("order_date", maximum=pd.Timestamp("2026-01-31")),
        OneOf("currency", CURRENCIES),
    ],
    policies=[Policy("currency", "one of EUR, GBP, USD", tolerance=0.01)],
)
GOLD = SILVER.tighten(
    "gold",
    columns=[Column("customer_id", "integer")],
    allow_extra=False,
    references=[Reference("customer_id", "customers")],
    rows=[Product("amount", ["quantity", "unit_price"])],
    policies=[],
)

FOUND_BY = {
    "null_customer_id": (GOLD, "customer_id: not null"),
    "unknown_customer_id": (GOLD, "customer_id: exists in customers"),
    "duplicate_order_id": (SILVER, "order_id: key unique"),
    "negative_quantity": (SILVER, "quantity: at least 1"),
    "unknown_currency": (SILVER, "currency: one of EUR, GBP, USD"),
    "future_order_date": (SILVER, "order_date: at most 2026-01-31 00:00:00"),
    "amount_mismatch": (GOLD, "amount: equals quantity * unit_price"),
}


def one_column(name="base", nullable=False, type_="number", allow_extra=False, **parts):
    return Contract(name, Schema([Column("x", type_, nullable)], allow_extra), **parts)


def check_orders(orders, contract):
    return check_contract(orders.frame, contract, {"customers": orders.customers})


@pytest.mark.parametrize("fault", FAULTS)
def test_each_fault_is_caught_from_the_layer_that_asks_about_it(fault):
    orders = simulate_orders(n=200, faults={fault: 5}, seed=1)
    first, name = FOUND_BY[fault]
    layers = [BRONZE, SILVER, GOLD]
    for layer in layers:
        failures = check_orders(orders, layer).failures
        if layers.index(layer) < layers.index(first):
            assert failures == ()
        else:
            assert [result.name for result in failures] == [name]
            assert set(orders.planted[fault]) <= set(failures[0].rows)


@pytest.mark.parametrize("seed", range(40))
def test_a_table_that_passes_a_layer_passes_every_layer_before_it(seed):
    rng = np.random.default_rng(seed)
    faults = {name: int(rng.integers(1, 5)) for name in FAULTS if rng.random() < 0.15}
    orders = simulate_orders(n=200, faults=faults, seed=seed)
    passed = [check_orders(orders, layer).passed for layer in (GOLD, SILVER, BRONZE)]
    assert passed == sorted(passed)


def test_rows_accepted_by_each_layer_pass_it():
    orders = simulate_orders(n=500, faults={name: 5 for name in FAULTS}, seed=2)
    frame, parents = orders.frame, {"customers": orders.customers}
    accepted = []
    for layer in (BRONZE, SILVER, GOLD):
        frame = split_rows(frame, check_contract(frame, layer, parents)).accepted
        report = check_contract(frame, layer, parents)
        assert report.passed and not report.tolerated
        accepted.append(len(frame))
    # Silver holds back 15 rows and both orders of 5 pairs, gold 15 rows more.
    assert accepted == [500, 475, 460]


def test_a_missing_column_is_reported_once():
    orders = simulate_orders(n=50, seed=3)
    frame = orders.frame.drop(columns="quantity")
    report = check_contract(frame, GOLD, {"customers": orders.customers})
    assert [str(result) for result in report.failures] == [
        "table: columns present: missing quantity"
    ]


def test_a_column_missing_from_a_parent_table_is_reported():
    orders = simulate_orders(n=50, seed=3)
    customers = orders.customers.rename(columns={"customer_id": "id"})
    report = check_contract(orders.frame, GOLD, {"customers": customers})
    assert [str(result) for result in report.failures] == [
        "table: customers columns present: missing customer_id"
    ]


def test_a_parent_table_has_to_be_given_and_others_are_ignored():
    orders = simulate_orders(n=50, seed=3)
    with pytest.raises(ValueError, match=r"'gold' needs these parent tables: \['customers'\]"):
        check_contract(orders.frame, GOLD)
    assert check_contract(orders.frame, SILVER, {"products": orders.customers}).passed


def test_a_reference_can_use_other_names_in_the_parent_table():
    staff = pd.DataFrame({"employee_id": [1, 2, 3], "manager_id": [None, 1, 9]})
    contract = Contract(
        "staff",
        Schema([Column("employee_id", "integer"), Column("manager_id", "integer", nullable=True)]),
        references=[Reference("manager_id", "staff", "employee_id")],
    )
    (failure,) = check_contract(staff, contract, {"staff": staff}).failures
    assert failure.rows == (2,)


def test_keys_that_share_a_column_report_its_nulls_once():
    schema = Schema([Column(name, "integer", nullable=True) for name in "abc"])
    contract = Contract("base", schema, keys=[["a", "b"], ["a", "c"]])
    frame = pd.DataFrame({"a": [1, None, 1], "b": [1, 2, 1], "c": [1, 2, 3]})
    names = [result.name for result in check_contract(frame, contract).failures]
    assert names == ["a: key not null", "a + b: key unique"]
    assert check_key(frame, ["a", "c"]).results[-1].passed


def test_tightening_leaves_the_first_contract_as_it_was():
    base = one_column(nullable=True)
    tighter = base.tighten("next", columns=[Column("x", "integer")], values=[InRange("x", 0)])
    frame = pd.DataFrame({"x": [1.5, -1.0, None]})
    assert check_contract(frame, base).passed
    assert [result.rows for result in check_contract(frame, tighter).failures] == [
        (2,),
        (0,),
        (1,),
    ]


def test_policies_stay_unless_new_ones_are_given():
    base = one_column(values=[InRange("x", 0)], policies=[Policy("x", tolerance=0.5)])
    frame = pd.DataFrame({"x": [1, -1]})
    assert check_contract(frame, base.tighten("same")).passed
    assert not check_contract(frame, base.tighten("strict", policies=[])).passed


def test_a_new_check_may_come_with_a_tolerance_of_its_own():
    policy = Policy("x", "at least 0", tolerance=0.5)
    tighter = one_column().tighten("next", values=[InRange("x", 0)], policies=[policy])
    assert check_contract(pd.DataFrame({"x": [1, -1]}), tighter).passed


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ([], [Policy("x", tolerance=0.1)]),
        ([], [Policy("x", "not null", severity="warn")]),
        ([], [Policy(None, "no unexpected columns", severity="warn")]),
        ([Policy("x", tolerance=0.1)], [Policy("x", tolerance=0.2)]),
        ([Policy("x", tolerance=0.1)], [Policy("x", "not null", tolerance=0.2)]),
        # Naming one check more loosely than its column is still a loosening.
        ([Policy("x", tolerance=0.1)], [Policy("x", "type is number", severity="warn")]),
        # Without the policy that names it, the check falls back to its column's.
        (
            [Policy("x", tolerance=0.2), Policy("x", "not null", tolerance=0.1)],
            [Policy("x", tolerance=0.2)],
        ),
    ],
)
def test_a_looser_policy_is_refused(before, after):
    base = one_column(policies=before)
    with pytest.raises(ValueError, match="'next' would be looser than 'base'"):
        base.tighten("next", policies=after)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (Policy("x", tolerance=0.2), Policy("x", tolerance=0.2)),
        (Policy("x", tolerance=0.2), Policy("x", tolerance=0.1)),
        (Policy("x", tolerance=0.2), Policy("x", "not null", tolerance=0.2)),
        # A warning never fails a table, so any check that can fail is stricter.
        (Policy("x", severity="warn"), Policy("x", tolerance=0.9)),
    ],
)
def test_a_policy_that_is_no_looser_is_accepted(before, after):
    assert one_column(policies=[before]).tighten("next", policies=[after]).policies == (after,)


def test_a_tolerance_cannot_hide_behind_a_change_of_type():
    # The check is called "type is integer" now, but text still breaks both.
    base = one_column()
    integer = [Column("x", "integer")]
    with pytest.raises(ValueError, match="'x: type is integer' accepts more"):
        base.tighten("next", columns=integer, policies=[Policy("x", "type is integer", "warn")])
    assert base.tighten("next", columns=integer).schema.columns == tuple(integer)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"columns": [Column("x", "number", nullable=True)]}, "allows nulls in 'x'"),
        ({"columns": [Column("x", "string")]}, "cannot change 'x' from number to string"),
        ({"columns": [Column("y", "number")]}, "adds the column 'y'"),
        ({"columns": [Column("x", "number")] * 2}, "declared more than once"),
        ({"allow_extra": True}, "allows extra columns"),
    ],
)
def test_a_looser_schema_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        one_column().tighten("next", **change)


def test_an_integer_cannot_become_a_number_again():
    with pytest.raises(ValueError, match="from integer to number"):
        one_column(type_="integer").tighten("next", columns=[Column("x", "number")])


def test_a_column_can_be_added_where_extra_ones_are_allowed():
    tighter = one_column(allow_extra=True).tighten("next", columns=[Column("y", "string")])
    assert [column.name for column in tighter.schema.columns] == ["x", "y"]
    assert tighter.schema.allow_extra


@pytest.mark.parametrize(
    "part",
    [
        {"keys": [["x", "y"]]},
        {"references": [Reference("y", "parent")]},
        {"values": [InRange("y", 0)]},
        {"rows": [Compare("x", "<", "y")]},
    ],
)
def test_a_contract_can_only_use_columns_its_schema_declares(part):
    with pytest.raises(ValueError, match=r"does not declare: \['y'\]"):
        one_column(**part)


def test_a_policy_for_a_check_that_is_not_made_is_refused():
    with pytest.raises(ValueError, match="no check in the report matches"):
        one_column(policies=[Policy("x", "not nul", severity="warn")])


def test_keys_given_as_one_text_are_refused():
    with pytest.raises(ValueError, match="must be a list"):
        one_column(keys="x")
