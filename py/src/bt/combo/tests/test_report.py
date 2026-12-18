"""Rendering tests for ``src.bt.combo.report``: layout, styling, alignment.

Goal: prove the PLAIN report emits zero ANSI and matches the expected table text,
COLOR sign-colours only return figures (Performance Ann/MaxDD/Tot, per-year
return tails, every monthly return column) with the right red/green sign, and
styling never changes column alignment.
Methodology: one synthetic two-leg fixture (two months, positive and negative
rows/returns) fed straight into the section renderers; no DB, subprocess or I/O.
"""

from __future__ import annotations

import re
from datetime import date

import pandas as pd

from src.bt.combo.pure import blend_returns
from src.bt.combo.report import (
    render_corr,
    render_inputs,
    render_monthly,
    render_per_year,
    render_performance,
)
from src.bt.combo.types import Benchmark, Clamp, Leg
from src.shared.style import COLOR, PLAIN, Styler, strip_ansi

_SPAN = re.compile(r"\x1b\[[0-9;]*m([^\x1b]*)\x1b\[0m")

_DATES = pd.date_range("2024-01-30", periods=4, freq="D")
_BASE = _DATES[0] - pd.Timedelta(days=1)


def _fixture() -> tuple[pd.DataFrame, Benchmark, pd.Series]:
    row_idx = pd.DatetimeIndex([_BASE, *_DATES])
    returns = pd.DataFrame(
        {
            "alpha": [0.10, -0.05, 0.06, -0.02],
            "beta": [-0.04, -0.03, -0.01, 0.02],
        },
        index=_DATES,
    )
    market = pd.Series([0.01, 0.02, -0.03, -0.01], index=_DATES)
    closes = pd.Series([1.0, *(1.0 + market).cumprod().to_list()], index=row_idx)
    bench = Benchmark("SPY", closes, closes.pct_change().dropna())
    first_blend = blend_returns(returns, (0.5, 0.5))
    return returns, bench, first_blend


_LABELS: tuple[str, ...] = ("alpha", "beta")
_BLEND_LABELS: tuple[str, ...] = ("blend 50%/50%",)
_WEIGHTS: tuple[tuple[float, ...], ...] = ((0.5, 0.5),)

_PERF_EXPECTED = [
    "",
    "Performance",
    "Strategy          SR        Ann      Vol   MaxDD    Tot  Kurt   Skew   Beta   Corr",
    "----------------------------------------------------------------------------------",
    "alpha 100%      5.14  17513.21%  110.27%  -5.00%   8.6%  -3.6   0.12  -1.24  -0.30",
    "beta 100%      -9.00    -97.93%   42.00%  -3.97%  -6.0%  -0.3   0.86  -0.95  -0.60",
    "blend 50%/50%   1.86    133.04%   50.77%  -4.00%   1.4%   0.3  -1.14  -1.10  -0.57",
    "SPY 100%       -1.79    -49.22%   35.20%  -3.97%  -1.1%  -1.7  -0.48   1.00  +1.00",
]

_CORR_EXPECTED = [
    "",
    "Daily-Return Correlation",
    "strategy  alpha   beta    SPY",
    "-----------------------------",
    "alpha            -0.39  -0.30",
    "beta      -0.39         -0.60",
    "SPY       -0.30  -0.60       ",
]

_PER_YEAR_EXPECTED = [
    "",
    "Per-Year SR and Return (plain sums, not compounded)",
    "Year          alpha            beta          blend",
    "--------------------------------------------------",
    "2024  5.14 / +9.00%  -9.00 / -6.00%  1.86 / +1.50%",
]

_MONTHLY_EXPECTED = [
    "",
    "Monthly Return (plain sums, not compounded)",
    "Month     alpha    beta   blend     SPY",
    "---------------------------------------",
    "2024-01  +5.00%  -7.00%  -1.00%  +3.00%",
    "2024-02  +4.00%  +1.00%  +2.50%  -4.00%",
]


def _matrix(returns: pd.DataFrame, bench: Benchmark) -> pd.DataFrame:
    return pd.concat(
        [returns.set_axis(_LABELS, axis=1), bench.returns.rename("SPY")], axis=1
    ).corr()


def _sections(style: Styler) -> dict[str, list[str]]:
    returns, bench, first_blend = _fixture()
    labels = ("alpha", "beta", "SPY")
    return {
        "performance": render_performance(
            _LABELS, _BLEND_LABELS, _WEIGHTS, returns, bench, style
        ),
        "corr": render_corr(labels, _matrix(returns, bench), style),
        "per_year": render_per_year(returns, _LABELS, first_blend, style),
        "monthly": render_monthly(returns, _LABELS, first_blend, bench, style),
    }


def _row(lines: list[str], prefix: str) -> str:
    matches = [line for line in lines if strip_ansi(line).startswith(prefix)]
    assert len(matches) == 1, f"expected one row starting {prefix!r}, got {matches}"
    return matches[0]


def _colored_cells(line: str) -> list[str]:
    """The stripped text of each styled span in *line*, in order."""
    return [match.group(1).strip() for match in _SPAN.finditer(line)]


def test_plain_output_has_no_escapes_and_matches_expected_tables() -> None:
    plain = _sections(PLAIN)
    for name, lines in plain.items():
        assert all("\x1b[" not in line for line in lines), name
    assert plain["performance"] == _PERF_EXPECTED
    assert plain["corr"] == _CORR_EXPECTED
    assert plain["per_year"] == _PER_YEAR_EXPECTED
    assert plain["monthly"] == _MONTHLY_EXPECTED


def test_color_styles_only_return_figures_with_the_right_sign() -> None:
    colored = _sections(COLOR)

    # Performance: Ann, MaxDD, Tot only; SR/Vol/Kurt/Skew/Beta/Corr stay plain.
    perf = colored["performance"]
    alpha = _row(perf, "alpha 100%")
    assert _colored_cells(alpha) == ["17513.21%", "-5.00%", "8.6%"]
    assert re.search(r"\x1b\[32m\s*17513\.21%\x1b\[0m", alpha)
    assert re.search(r"\x1b\[31m-5\.00%\x1b\[0m", alpha)
    assert re.search(r"\x1b\[32m\s*8\.6%\x1b\[0m", alpha)

    beta = _row(perf, "beta 100%")
    assert _colored_cells(beta) == ["-97.93%", "-3.97%", "-6.0%"]
    assert re.search(r"\x1b\[31m\s*-97\.93%\x1b\[0m", beta)

    spy = _row(perf, "SPY 100%")
    assert _colored_cells(spy) == ["-49.22%", "-3.97%", "-1.1%"]

    # Correlation matrix: no colour anywhere in the table.
    corr_text = "\n".join(colored["corr"])
    assert "\x1b[31m" not in corr_text
    assert "\x1b[32m" not in corr_text
    assert "\x1b[2m" not in corr_text
    for prefix in ("alpha", "beta", "SPY"):
        assert "\x1b" not in _row(colored["corr"], prefix)

    # Per-year: only the return tail after " / " is coloured, SR prefix plain.
    year_row = _row(colored["per_year"], "2024")
    assert _colored_cells(year_row) == ["+9.00%", "-6.00%", "+1.50%"]
    assert "5.14 / \x1b[32m+9.00%\x1b[0m" in year_row
    assert "-9.00 / \x1b[31m-6.00%\x1b[0m" in year_row
    assert "1.86 / \x1b[32m+1.50%\x1b[0m" in year_row

    # Monthly: every return column (legs, blend, benchmark) is sign-coloured.
    jan = _row(colored["monthly"], "2024-01")
    assert _colored_cells(jan) == ["+5.00%", "-7.00%", "-1.00%", "+3.00%"]
    feb = _row(colored["monthly"], "2024-02")
    assert _colored_cells(feb) == ["+4.00%", "+1.00%", "+2.50%", "-4.00%"]
    assert re.search(r"\x1b\[31m\s*-4\.00%\x1b\[0m", feb)


def test_styling_does_not_change_column_alignment() -> None:
    plain = _sections(PLAIN)
    colored = _sections(COLOR)
    for name in plain:
        assert [strip_ansi(line) for line in colored[name]] == plain[name], name


def test_render_inputs_emits_clamp_note_and_clip_caveat() -> None:
    returns, _, _ = _fixture()
    leg = Leg(
        "alpha",
        returns["alpha"],
        "clipped",
        (date(2024, 1, 30), date(2024, 2, 2)),
    )
    clamp = Clamp(date(2024, 1, 31), date(2024, 2, 2), True)
    lines = render_inputs(returns, [leg], clamp)
    assert lines[0] == "common window: 2024-01-30 -> 2024-02-02  (4 bars)"
    assert lines[1] == (
        "clamped window run: 2024-01-31 -> 2024-02-02 (intersection of the "
        "legs' windows; every leg was re-run on it)"
    )
    assert "clipped legs keep positions opened before the window" in lines[2]
