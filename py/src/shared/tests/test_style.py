"""``Styler.signed`` parses the formatted numeric cells reports emit.

Goal: prove percent suffixes, a leading ``+`` and thousands commas parse so a
signed return cell is coloured by its real sign; zero stays uncoloured and an
unparseable placeholder stays the dim "unknown" arm.
Methodology: direct calls on ``COLOR`` / ``PLAIN`` with fixed cell strings.
"""

from __future__ import annotations

from src.shared.style import COLOR, PLAIN

_GREEN = "\x1b[32m"
_RED = "\x1b[31m"
_DIM = "\x1b[2m"
_RESET = "\x1b[0m"


def test_signed_colours_percent_cells_by_sign() -> None:
    assert COLOR.signed("+12.34%") == f"{_GREEN}+12.34%{_RESET}"
    assert COLOR.signed("-29.69%") == f"{_RED}-29.69%{_RESET}"


def test_signed_accepts_leading_plus_and_thousands_commas() -> None:
    assert COLOR.signed("+1.25") == f"{_GREEN}+1.25{_RESET}"
    assert COLOR.signed("1,234.50") == f"{_GREEN}1,234.50{_RESET}"
    assert COLOR.signed("-1,234.50") == f"{_RED}-1,234.50{_RESET}"
    assert COLOR.signed("-1,234.50%") == f"{_RED}-1,234.50%{_RESET}"


def test_signed_colours_a_bare_unsigned_float_green() -> None:
    # The shape `live pf` emits for a winning cell: no sign, no percent, no comma.
    assert COLOR.signed("12.34") == f"{_GREEN}12.34{_RESET}"


def test_signed_leaves_zero_uncoloured_and_unknown_dim() -> None:
    assert COLOR.signed("0.00%") == "0.00%"
    assert COLOR.signed("+0.00%") == "+0.00%"
    assert COLOR.signed("-") == f"{_DIM}-{_RESET}"
    assert COLOR.signed("n/a") == f"{_DIM}n/a{_RESET}"


def test_plain_signed_is_a_no_op() -> None:
    for cell in ("+12.34%", "-29.69%", "+1.25", "0.00%", "-", ""):
        assert PLAIN.signed(cell) == cell
