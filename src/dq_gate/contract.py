"""Everything a table has to satisfy at one layer, declared in one place.

Data gets more trusted on its way from bronze to gold, so each layer should ask
for at least as much as the one before. ``Contract.tighten`` builds the next
contract from the last one and refuses any change that would ask for less. A
table that passes the tighter contract therefore passes the earlier one too.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from .keys import check_key
from .policy import Policy, apply_policies
from .references import check_reference
from .report import CheckResult, Report
from .row_rules import RowRule, check_rows
from .rules import Rule, check_values
from .schema import Column, Schema, check_schema


@dataclass(frozen=True)
class Reference:
    """A foreign key and the table it refers to.

    Attributes:
        key: the foreign key column, or the columns that form it together.
        parent: the name of the parent table. The table itself is given when
            the contract is checked.
        parent_key: the matching columns in the parent table, in the same
            order. Left out, they have the same names as in ``key``.
    """

    key: str | tuple[str, ...]
    parent: str
    parent_key: str | tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", _columns(self.key))
        parent_key = self.key if self.parent_key is None else self.parent_key
        object.__setattr__(self, "parent_key", _columns(parent_key))


@dataclass(frozen=True)
class Contract:
    """What a table has to satisfy at one layer.

    A contract that contradicts itself is refused when it is made: one that
    uses a column its schema does not declare, or has a policy for a check it
    does not make.

    Attributes:
        name: what to call the contract, such as ``"silver"``.
        schema: the columns the table should have.
        keys: the keys that identify a row. Each is one column, or a list of
            columns that form a key together.
        references: the foreign keys.
        values: rules for the values in one column.
        rows: rules that tie several columns of a row together.
        policies: how much each check matters. A check without one has to pass.
    """

    name: str
    schema: Schema
    keys: tuple[str | tuple[str, ...], ...] = ()
    references: tuple[Reference, ...] = ()
    values: tuple[Rule, ...] = ()
    rows: tuple[RowRule, ...] = ()
    policies: tuple[Policy, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.keys, str):
            raise ValueError(f"the keys of {self.name!r} must be a list, not one text")
        object.__setattr__(self, "keys", tuple(_columns(key) for key in self.keys))
        for part in ("references", "values", "rows", "policies"):
            object.__setattr__(self, part, tuple(getattr(self, part)))

        used = [name for key in self.keys for name in key]
        used += [name for reference in self.references for name in reference.key]
        used += [rule.column for rule in self.values]
        used += [name for rule in self.rows for name in rule.columns]
        declared = {column.name for column in self.schema.columns}
        undeclared = [name for name in dict.fromkeys(used) if name not in declared]
        if undeclared:
            raise ValueError(
                f"the contract {self.name!r} uses columns its schema does not declare: {undeclared}"
            )
        _checks_made(self)  # refuses a policy that matches no check

    def tighten(
        self,
        name: str,
        *,
        columns: Sequence[Column] = (),
        allow_extra: bool | None = None,
        keys: Sequence[str | Sequence[str]] = (),
        references: Sequence[Reference] = (),
        values: Sequence[Rule] = (),
        rows: Sequence[RowRule] = (),
        policies: Sequence[Policy] | None = None,
    ) -> Contract:
        """Make a contract that asks for everything this one does, and more.

        Keys, references and rules are added to those already there. A change
        that would let through a table this contract fails is refused.

        Args:
            name: what to call the new contract.
            columns: columns to declare again more strictly, or to add. A
                column may stop being nullable, and a number may become an
                integer. Adding one needs a schema that allows extra columns,
                since this contract would otherwise fail every table that has it.
            allow_extra: ``False`` to stop accepting columns that are not
                declared. Left out, it stays as it is.
            keys: keys to add.
            references: foreign keys to add.
            values: rules for the values in one column to add.
            rows: rules across columns to add.
            policies: these take the place of all the present policies, so an
                empty list makes every check count in full. Left out, the
                present ones stay.
        """
        tighter = Contract(
            name=name,
            schema=self._tighter_schema(name, columns, allow_extra),
            keys=(*self.keys, *keys),
            references=(*self.references, *references),
            values=(*self.values, *values),
            rows=(*self.rows, *rows),
            policies=self.policies if policies is None else policies,
        )
        types = {column.name: column.type for column in tighter.schema.columns}
        made = _checks_made(tighter)
        for (column, check), before in _checks_made(self).items():
            # A number that became an integer has its type check under a new name.
            after = made.get((column, check)) or made[column, f"type is {types.get(column)}"]
            if before.severity == "fail" and (
                after.severity == "warn" or after.tolerance > before.tolerance
            ):
                raise ValueError(
                    f"{name!r} would be looser than {self.name!r}: its policy for "
                    f"'{after.name}' accepts more"
                )
        return tighter

    def _tighter_schema(
        self, name: str, columns: Sequence[Column], allow_extra: bool | None
    ) -> Schema:
        looser = f"{name!r} would be looser than {self.name!r}"
        if allow_extra is None:
            allow_extra = self.schema.allow_extra
        if allow_extra and not self.schema.allow_extra:
            raise ValueError(f"{looser}: it allows extra columns")

        changed = Schema(columns).columns  # refuses a column that is given twice
        merged = {column.name: column for column in self.schema.columns}
        for column in changed:
            old = merged.get(column.name)
            if old is None and not self.schema.allow_extra:
                raise ValueError(
                    f"{name!r} adds the column {column.name!r}, which {self.name!r} does not allow"
                )
            if old is not None:
                if column.nullable and not old.nullable:
                    raise ValueError(f"{looser}: it allows nulls in {column.name!r}")
                if column.type != old.type and (old.type, column.type) != ("number", "integer"):
                    raise ValueError(
                        f"{name!r} cannot change {column.name!r} from {old.type} to {column.type}"
                    )
            merged[column.name] = column
        return Schema(tuple(merged.values()), allow_extra=allow_extra)


def check_contract(
    frame: pd.DataFrame,
    contract: Contract,
    parents: Mapping[str, pd.DataFrame] | None = None,
) -> Report:
    """Run every check in a contract and line the results up in one report.

    A column missing from the table is reported once, by the schema check, and
    the other checks that need it are not run.

    Args:
        frame: the table.
        contract: what it has to satisfy.
        parents: the tables that the contract's references name. Tables it
            does not name are ignored.
    """
    parents = dict(parents or {})
    named = dict.fromkeys(reference.parent for reference in contract.references)
    absent = [name for name in named if name not in parents]
    if absent:
        raise ValueError(f"the contract {contract.name!r} needs these parent tables: {absent}")

    results = list(check_schema(frame, contract.schema).results)
    # The other checks look for their columns as well. The schema declares all
    # of those, so repeating it would show one missing column as many problems.
    for key in contract.keys:
        results += _on_columns(check_key(frame, key))
    for reference in contract.references:
        report = check_reference(
            frame,
            reference.key,
            parents[reference.parent],
            reference.parent_key,
            parent_name=reference.parent,
        )
        # The first two are about this table's columns. The next two are about
        # the parent's, which no schema has looked at.
        results += report.results[2:]
    results += _on_columns(check_values(frame, contract.values))
    results += _on_columns(check_rows(frame, contract.rows))

    # Two keys can share a column and would report its nulls twice.
    report = Report(results=tuple(dict.fromkeys(results)), n_rows=len(frame))
    return apply_policies(report, contract.policies)


def _checks_made(contract: Contract) -> dict[tuple[str | None, str], CheckResult]:
    """Every check a contract makes, with its severity and tolerance.

    They are read off the report on an empty table, so they cannot differ from
    the checks that are really run.
    """
    parents: dict[str, list[str]] = {}
    for reference in contract.references:
        parents.setdefault(reference.parent, []).extend(reference.parent_key)
    report = check_contract(
        _empty([column.name for column in contract.schema.columns]),
        contract,
        {name: _empty(columns) for name, columns in parents.items()},
    )
    return {(result.column, result.check): result for result in report.results}


def _empty(columns: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series([], dtype=object) for name in columns})


def _on_columns(report: Report) -> list[CheckResult]:
    return [result for result in report.results if result.column is not None]


def _columns(key: str | Sequence[str]) -> tuple[str, ...]:
    return (key,) if isinstance(key, str) else tuple(key)
