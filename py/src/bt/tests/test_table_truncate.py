"""Shared label truncation and the opt-in ``Col.max_width`` cap.

Goal: pin the pure head/tail rule and prove ``render`` applies a column's cap to
every physical line BEFORE measuring width or padding, while default columns
stay byte-identical and post-pad styling still works.
Methodology: call ``truncate_label`` directly on fitting, boundary and overlong
text, then render small tables with and without ``max_width`` and compare raw
and ``strip_ansi`` forms.
"""

from __future__ import annotations

import pytest

from src.bt.table import Col, Table, render, render_from_dicts, truncate_label
from src.shared.style import COLOR, PLAIN, strip_ansi


def test_truncate_label_keeps_head_and_tail_around_the_separator() -> None:
    long = "momentum_compression_breakout_ae_gate_SPY"
    assert truncate_label(long, max_width=18) == "momentum..gate_SPY"
    assert len(truncate_label(long, max_width=18)) == 18


def test_truncate_label_leaves_text_that_fits_untouched() -> None:
    fits = "abcdefghijklmnopqr"
    assert len(fits) == 18
    assert truncate_label(fits, max_width=18) == fits
    assert truncate_label("SPY", max_width=18) == "SPY"
    assert truncate_label("", max_width=18) == ""


def test_truncate_label_odd_width_splits_evenly_within_the_cap() -> None:
    # Odd cap: head takes the shorter half, tail the extra character.
    assert truncate_label("abcdefghijklmnop", max_width=11) == "abcd..lmnop"
    assert len(truncate_label("abcdefghijklmnop", max_width=11)) == 11


def test_render_caps_lines_before_measuring_column_width() -> None:
    table = Table(
        columns=(Col("name", max_width=10), Col("value", ">")),
        rows=(("abcdefghijklmnop", "1"),),
    )
    lines = render(table)
    assert lines[0] == "name        value"
    assert lines[1] == "-" * len(lines[0])
    # Head 4 + ".." + tail 4, padded to the 10-char cap, not the 16-char input.
    assert lines[2] == "abcd..mnop      1"


def test_render_default_column_leaves_long_cells_untouched() -> None:
    text = "abcdefghijklmnop"
    table = Table(columns=(Col("name"),), rows=((text,),))
    lines = render(table)
    assert lines[2] == text
    assert len(lines[1]) == len(text)


def test_render_caps_each_physical_line_and_keeps_row_height() -> None:
    table = Table(
        columns=(Col("name", max_width=10), Col("n", ">")),
        rows=(("short\nabcdefghijklmnop", "1"),),
    )
    lines = render(table)
    assert lines[2] == "short       1"
    assert lines[3] == "abcd..mnop   "


def test_render_caps_the_header_line_too() -> None:
    table = Table(
        columns=(Col("a_very_long_header", max_width=10),),
        rows=(("x",),),
    )
    lines = render(table)
    assert lines[0] == "a_ve..ader"
    assert lines[1] == "-" * 10
    assert lines[2] == "x         "


def test_render_styles_capped_cell_after_padding() -> None:
    table = Table(
        columns=(Col("name", role="strong", max_width=10),),
        rows=(("abcdefghijklmnop",),),
    )
    plain = render(table, styler=PLAIN)
    colored = render(table, styler=COLOR)
    assert "\x1b" not in "\n".join(plain)
    assert [strip_ansi(line) for line in colored] == plain
    assert colored[-1] == "\x1b[1mabcd..mnop\x1b[0m"


def test_truncate_label_asserts_a_cap_below_the_minimum() -> None:
    with pytest.raises(AssertionError):
        truncate_label("abcdefgh", max_width=3)


def test_max_width_asserts_composition_truncation_would_break() -> None:
    for col in (
        Col("x", max_width=10, roles={"a": "strong"}),
        Col("x", max_width=10, sign_after=" / "),
        Col("x", max_width=10, sign_before=" / "),
    ):
        with pytest.raises(AssertionError):
            render(Table(columns=(col,), rows=(("a / b",),)))


def test_max_width_with_sign_alone_still_renders() -> None:
    table = Table(columns=(Col("x", max_width=10, sign=True),), rows=(("-123.45",),))
    assert render(table) == ["x      ", "-------", "-123.45"]


def test_render_from_dicts_caps_only_the_named_columns() -> None:
    rows = [{"symbol": "SPY", "signals": "a_really_long_reason_string"}]
    lines = render_from_dicts(("symbol", "signals"), rows, caps={"signals": 10})
    assert lines[2] == "SPY     a_re..ring"
    # Unnamed columns stay uncapped.
    uncapped = render_from_dicts(("signals",), rows)
    assert uncapped[2] == "a_really_long_reason_string"
