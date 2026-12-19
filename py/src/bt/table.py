"""Minimal declarative table formatting. No dependencies. Pure functions."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final

from src.shared.style import PLAIN, Role, Styler

type Align = str  # "<" | ">" | "^"

#: The no-roles default for ``Col.roles`` — immutable, so a frozen Col stays safe.
_NO_ROLES: Final[Mapping[str, Role]] = MappingProxyType({})


@dataclass(frozen=True)
class Col:
    """Single column definition. Label doubles as header text.

    ``role`` names the styling role of every cell in the column; ``roles`` maps a
    cell's own text to a role instead, for a column whose meaning depends on its
    value (a state, an owner marker). ``sign`` colours a numeric cell by its own
    sign; ``sign_after`` narrows that to the cell's TAIL: only the substring
    after the LAST occurrence of that separator is sign-styled (a ``"SR / ret"``
    cell colours the return, not the SR prefix), and ``sign_before`` is its
    mirror for the HEAD: only the substring before the LAST occurrence is
    sign-styled (a ``"ret / dd"`` cell colours the return, not the drawdown
    tail). A cell without the separator stays unstyled. Either separator on a
    column without ``sign=True`` is ignored, so the separator alone never styles
    a cell; setting both ``sign_after`` and ``sign_before`` on one column is a
    contradiction and asserts. All of these are applied AFTER padding, so a code
    can never shift a column.
    """

    label: str
    align: Align = "<"
    fmt: str = ""
    role: Role | None = None
    roles: Mapping[str, Role] = _NO_ROLES
    sign: bool = False
    sign_after: str | None = None
    sign_before: str | None = None


@dataclass(frozen=True)
class Table:
    """Declarative table: columns + rows of strings, render later."""

    columns: tuple[Col, ...]
    rows: tuple[tuple[str, ...], ...] = field(default_factory=tuple)


def _pad(value: str, width: int, align: Align) -> str:
    fill = width - len(value)
    if align == ">":
        return " " * fill + value
    if align == "^":
        left = fill // 2
        return " " * left + value + " " * (fill - left)
    return value + " " * fill  # "<"


def _lines(cell: str) -> list[str]:
    """Physical lines of a cell — embedded newlines expand the row height."""
    return cell.split("\n")


def render(table: Table, *, sep: str = "  ", styler: Styler = PLAIN) -> list[str]:
    """Render a Table into lines. Returns list of str (no trailing newlines).

    Column widths auto-expand to fit the widest physical line (label or cell),
    and a cell containing newlines grows its row to the tallest cell — each
    physical line is padded independently, so short cells are blank-filled.

    Widths are measured on the RAW text and *styler* is applied to each cell only
    after padding, so styling can never change a column's alignment. The default
    ``PLAIN`` writes no escape byte at all.
    """
    cols = table.columns
    widths = [len(c.label) for c in cols]

    for row in table.rows:
        for i, cell in enumerate(row):
            for line in _lines(cell):
                widths[i] = max(widths[i], len(line))

    lines: list[str] = []

    # Header
    header = sep.join(_pad(c.label, widths[i], c.align) for i, c in enumerate(cols))
    lines.append(styler.role(header, "header"))
    lines.append("-" * len(header))

    # Data rows — one physical line per cell line, row height = tallest cell.
    for row in table.rows:
        cell_lines = [_lines(cell) for cell in row]
        height = max((len(cl) for cl in cell_lines), default=1)
        for r in range(height):
            lines.append(
                sep.join(
                    _paint(
                        cols[i],
                        _pad(
                            cell_lines[i][r] if r < len(cell_lines[i]) else "",
                            widths[i],
                            cols[i].align,
                        ),
                        styler,
                    )
                    for i in range(len(cols))
                )
            )

    return lines


def _paint(col: Col, text: str, styler: Styler) -> str:
    """Style ONE already-padded cell (post-pad, so widths cannot drift)."""
    if col.sign:
        return _sign(col, text, styler)
    role = col.roles.get(text.strip(), col.role) if col.roles else col.role
    return styler.role(text, role) if role is not None else text


def _sign(col: Col, text: str, styler: Styler) -> str:
    """Sign-style a padded cell, or only its head/tail around the separator."""
    assert not (col.sign_after is not None and col.sign_before is not None), (
        "Col.sign_after and Col.sign_before are mutually exclusive"
    )
    if col.sign_before is not None:
        cut_at = text.rfind(col.sign_before)
        if cut_at < 0:
            return text
        head = text[:cut_at]
        styled = head.lstrip()  # leave right-align padding uncoloured
        pad = head[: len(head) - len(styled)]
        return pad + styler.signed(styled) + text[cut_at:]
    if col.sign_after is None:
        return styler.signed(text)
    cut_at = text.rfind(col.sign_after)
    if cut_at < 0:
        return text
    cut = cut_at + len(col.sign_after)
    return text[:cut] + styler.signed(text[cut:])


def render_from_dicts(
    headers: Sequence[str],
    rows: Sequence[dict[str, str]],
    *,
    align: Align = "<",
    sep: str = "  ",
) -> list[str]:
    """Convenience: build and render a Table from list-of-dicts.

    All columns share the same alignment. For mixed alignment, use Table + Col directly.
    """
    if not rows:
        return []

    cols = tuple(Col(label=h, align=align) for h in headers)
    str_rows = tuple(tuple(str(row.get(h, "")) for h in headers) for row in rows)
    return render(Table(columns=cols, rows=str_rows), sep=sep)
