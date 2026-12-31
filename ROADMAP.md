# Roadmap

Each item is one kind of check (or one piece of supporting machinery) with
tests that run it on synthetic tables where the bad rows are known.

- [x] Synthetic orders table with planted faults and a record of which rows hold them
- [x] Schema check: missing and unexpected columns, types, nulls, and a readable report
- [x] Key check: duplicate and null keys, single-column and composite
- [x] Value rules: ranges, allowed values, text patterns
- [x] Row rules across columns (amount equals quantity times unit price)
- [x] Severity and tolerance: warn or fail, and an allowed share of bad rows
- [x] Referential check: every foreign key exists in the parent table
- [x] Freshness check: the age of the newest record
- [x] Volume check: row count against recent loads
- [x] Gate: split a table into rows that pass and quarantined rows with reasons
- [x] Contracts for bronze, silver and gold, each stricter than the last
- [ ] Reconciliation: totals and counts agree between silver and gold
- [ ] Report formats: text, Markdown and JSON
- [ ] Contracts loaded from a JSON file, with errors that name the bad entry
- [ ] `dq-gate` command: check a CSV file against a contract and set the exit code
- [ ] Schema drift: compare two versions of a table and list what changed
- [ ] Distribution drift: compare a column with a reference load
- [ ] Optional DuckDB backend that gives the same answers as pandas
- [ ] Worked example: one faulty load taken from bronze to gold
