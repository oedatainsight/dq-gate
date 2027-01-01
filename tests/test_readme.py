import re
from pathlib import Path

import pytest

README = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "heading",
    [
        "Schema check",
        "Key check",
        "Referential check",
        "Value rules",
        "Row rules",
        "Freshness check",
        "Volume check",
        "Severity and tolerance",
        "Gate",
        "Contracts for each layer",
        "Reconciliation",
    ],
)
def test_readme_example_prints_what_the_readme_shows(heading, capsys):
    section = README.split(f"## {heading}\n")[1].split("\n## ")[0]
    code, printed = re.search(r"```python\n(.*?)```.*?```text\n(.*?)```", section, re.S).groups()
    exec(code, {})
    assert capsys.readouterr().out == printed
