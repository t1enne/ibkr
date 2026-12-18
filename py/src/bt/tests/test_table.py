"""``Col.sign_after`` sign-colours only a cell's tail, post-pad.

Goal: prove the opt-in tail-sign path styles the substring after the LAST
separator occurrence, leaves the prefix and separator uncoloured, leaves a cell
without the separator unstyled, and never shifts column alignment.
Methodology: render one frozen table with PLAIN and COLOR and compare raw lines
and ``strip_ansi`` forms.
"""

from __future__ import annotations

from src.bt.table import Col, Table, render
from src.shared.style import COLOR, PLAIN, strip_ansi

_ROWS: tuple[tuple[str, ...], ...] = (
    ("2024", "5.14 / +9.00%"),
    ("2023", "-9.00 / -6.00%"),
    ("2022", "1.00 / 2.00 / -3.00%"),
    ("2021", "n/a"),
)


def _table() -> Table:
    columns = (
        Col("Year", "<"),
        Col("A", ">", sign=True, sign_after=" / "),
    )
    return Table(columns=columns, rows=_ROWS)


def _row(lines: list[str], prefix: str) -> str:
    matches = [line for line in lines if strip_ansi(line).startswith(prefix)]
    assert len(matches) == 1, f"expected one row starting {prefix!r}, got {matches}"
    return matches[0]


def test_sign_after_colours_only_the_tail_after_the_last_separator() -> None:
    plain = render(_table(), styler=PLAIN)
    colored = render(_table(), styler=COLOR)

    pos = _row(colored, "2024")
    assert pos.endswith("5.14 / \x1b[32m+9.00%\x1b[0m")
    neg = _row(colored, "2023")
    assert neg.endswith("-9.00 / \x1b[31m-6.00%\x1b[0m")
    # Last occurrence wins: everything before " / -3.00%" stays plain.
    multi = _row(colored, "2022")
    assert multi.endswith("1.00 / 2.00 / \x1b[31m-3.00%\x1b[0m")
    # No separator -> no styling at all.
    missing = _row(colored, "2021")
    assert "\x1b" not in missing

    # Post-pad: stripping the codes reproduces the PLAIN line byte-for-byte.
    assert [strip_ansi(line) for line in colored] == plain


def test_sign_without_sign_after_still_colours_the_whole_cell() -> None:
    table = Table(columns=(Col("X", ">", sign=True),), rows=(("-1.00",),))
    colored = render(table, styler=COLOR)
    assert colored[-1] == "\x1b[31m-1.00\x1b[0m"
