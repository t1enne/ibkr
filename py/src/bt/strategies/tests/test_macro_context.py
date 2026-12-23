from __future__ import annotations

from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from src.bt.engine.candle_store import CandleRows, CandleStore
from src.bt.state import BacktestState, Candle
from src.bt.strategies.dsl import StrategyContext
from src.bt.strategies.macro_context import Macro, is_daily_or_larger
from src.bt.strategies.ta_context import TaContext
from src.bt.strategies.types import DslEnv


def _ts(s: str) -> pd.Timestamp:
    return cast(pd.Timestamp, pd.Timestamp(s))


def _write_series(tmp: Path, stem: str, rows: list[tuple[str, float]]) -> None:
    body = "".join(f"{day},{value}\n" for day, value in rows)
    (tmp / f"{stem}.csv").write_text(body, encoding="utf-8")


def _macro(tmp: Path, clock: dict[str, pd.Timestamp], interval: str = "1h") -> Macro:
    return Macro(source_dir=tmp, cursor=lambda: clock["ts"], interval=interval)


# -- the lookahead rule ------------------------------------------------------


def test_intraday_bar_hides_same_day_print(tmp_path: Path) -> None:
    _write_series(tmp_path, "vix", [("2020-01-02", 17.0), ("2020-01-03", 18.0)])
    clock = {"ts": _ts("2020-01-03 15:00")}
    vix = _macro(tmp_path, clock).vix

    assert len(vix) == 1
    assert vix.last() == 17.0
    assert vix.date == _ts("2020-01-02")


def test_weekend_forward_fill_cannot_leak_monday(tmp_path: Path) -> None:
    _write_series(tmp_path, "vix", [("2020-01-03", 18.0), ("2020-01-06", 19.0)])
    clock = {"ts": _ts("2020-01-06 15:00")}
    vix = _macro(tmp_path, clock).vix

    assert vix.last() == 18.0
    # The date is the FF'd grid row: Sunday, carrying Friday's print. Documented
    # behaviour, pinned so a rename to "release date" cannot pass unnoticed.
    assert vix.date == _ts("2020-01-05")

    clock["ts"] = _ts("2020-01-07 15:00")
    assert vix.last() == 19.0


def test_bound_but_unadvanced_cursor_sees_nothing(tmp_path: Path) -> None:
    _write_series(tmp_path, "vix", [("2020-01-02", 17.0), ("2020-01-03", 18.0)])
    clock: dict[str, pd.Timestamp | None] = {"ts": None}
    macro = Macro(source_dir=tmp_path, cursor=lambda: clock["ts"], interval="1h")
    vix = macro.vix

    assert len(vix) == 0
    with pytest.raises(IndexError):
        vix.last()
    with pytest.raises(IndexError):
        _ = vix.date

    clock["ts"] = _ts("2020-01-03 15:00")
    assert vix.last() == 17.0


def test_unbound_cursor_serves_the_whole_series(tmp_path: Path) -> None:
    _write_series(tmp_path, "vix", [("2020-01-02", 17.0), ("2020-01-03", 18.0)])
    vix = Macro(source_dir=tmp_path).vix

    assert len(vix) == 2
    assert vix.last() == 18.0


@pytest.mark.parametrize(
    ("interval", "expected"),
    [
        ("1d", True),
        ("2d", True),
        ("1 day", True),
        ("1w", True),
        ("1mo", True),
        ("1y", True),
        ("1h", False),
        ("4h", False),
        ("30m", False),
        ("1min", False),
        ("", False),
        (None, False),
        ("daily", False),
    ],
)
def test_interval_grammar_only_widens_the_rule_when_it_must(
    interval: str | None, expected: bool
) -> None:
    assert is_daily_or_larger(interval) is expected


def test_cursor_visibility_is_recomputed_per_read(tmp_path: Path) -> None:
    _write_series(
        tmp_path,
        "vix",
        [("2020-01-02", 17.0), ("2020-01-03", 18.0), ("2020-01-06", 19.0)],
    )
    clock = {"ts": _ts("2020-01-07 15:00")}
    vix = _macro(tmp_path, clock).vix
    assert len(vix) == 5
    clock["ts"] = _ts("2020-01-03 15:00")
    assert len(vix) == 1
    assert vix.last() == 17.0
    clock["ts"] = _ts("2020-01-02 15:00")
    seen = [len(vix)]
    for stamp in ("2020-01-03 15:00", "2020-01-06 15:00", "2020-01-07 15:00"):
        clock["ts"] = _ts(stamp)
        seen.append(len(vix))
    assert seen == sorted(seen)
    assert seen == [0, 1, 4, 5]


@pytest.mark.parametrize("interval", ["1d", "1w"])
def test_daily_or_larger_bucket_sees_same_day_print(
    tmp_path: Path, interval: str
) -> None:
    _write_series(tmp_path, "dgs10", [("2020-01-02", 1.5), ("2020-01-03", 1.6)])
    clock = {"ts": _ts("2020-01-03")}
    series = _macro(tmp_path, clock, interval=interval).dgs10

    assert len(series) == 2
    assert series.last() == 1.6
    assert series.date == _ts("2020-01-03")


def test_memoised_series_rebinds_to_the_current_cursor(tmp_path: Path) -> None:
    _write_series(tmp_path, "vix", [("2020-01-02", 17.0), ("2020-01-03", 18.0)])
    clock = {"ts": _ts("2020-01-03 15:00")}
    macro = _macro(tmp_path, clock)
    vix = macro.vix
    assert (len(vix), vix.last()) == (1, 17.0)

    clock["ts"] = _ts("2020-01-06 15:00")
    assert (len(vix), vix.last()) == (2, 18.0)
    # The store hands out the same series identity-wise per name; the data is
    # memoised, only the cursor is re-read.
    assert macro.vix.last() == 18.0


# -- rank --------------------------------------------------------------------


def test_rank_counts_visible_prints_only(tmp_path: Path) -> None:
    # Full series: 10, 40, 20 on consecutive days (the loader forward-fills onto
    # a DAILY grid, so gaps would duplicate values). At 2020-01-03 intraday only
    # 10 and 40 are known, so the latest visible print is 40, not the file's last
    # (20) — an implementation reading the untruncated tail answers 0.5.
    _write_series(
        tmp_path,
        "vix",
        [("2020-01-01", 10.0), ("2020-01-02", 40.0), ("2020-01-03", 20.0)],
    )
    clock = {"ts": _ts("2020-01-03 15:00")}
    vix = _macro(tmp_path, clock).vix

    assert vix.last() == 40.0
    assert vix.rank(1) == 1.0
    clock["ts"] = _ts("2020-01-04 15:00")
    assert vix.last() == 20.0
    assert vix.rank(2) == 0.5  # 10 and 40 below 20 -> one of two
    assert vix.rank(1) == 0.0  # only the prior print (40) is above 20


def test_rank_needs_a_prior_visible_print(tmp_path: Path) -> None:
    _write_series(tmp_path, "vix", [("2020-01-02", 17.0)])
    clock = {"ts": _ts("2020-01-02 15:00")}
    vix = _macro(tmp_path, clock).vix

    assert len(vix) == 0
    with pytest.raises(IndexError):
        vix.rank(5)
    clock["ts"] = _ts("2020-01-03 15:00")
    with pytest.raises(IndexError):
        vix.rank(5)


def test_store_attachment_binds_cursor_and_base_interval(tmp_path: Path) -> None:
    _write_series(tmp_path, "vix", [("2020-01-02", 17.0), ("2020-01-03", 18.0)])
    macro = Macro(source_dir=tmp_path)
    rows: CandleRows = {}
    store = CandleStore(rows)
    store.attach_macro(macro, "1h")
    store.advance(_ts("2020-01-03 15:00"))

    # 17.0 (not 18.0) pins the interval reaching the series: the intraday arm
    # hides the same-day print, the daily arm would show it.
    assert macro.vix.last() == 17.0


def test_blank_asset_yields_no_prints_without_reloading(tmp_path: Path) -> None:
    (tmp_path / "vix.csv").write_text("2020-01-02,\n2020-01-03,\n", encoding="utf-8")
    macro = Macro(source_dir=tmp_path)

    assert len(macro.vix) == 0
    with pytest.raises(IndexError):
        macro.vix.last()
    assert "vix" in macro._cache


# -- resolution + failure modes ---------------------------------------------


def test_unknown_stem_names_available_stems_and_fetch_script(tmp_path: Path) -> None:
    _write_series(tmp_path, "vix", [("2020-01-02", 17.0)])
    macro = Macro(source_dir=tmp_path)

    with pytest.raises(AttributeError) as exc:
        _ = macro.dgs10
    message = str(exc.value)
    assert "dgs10" in message
    assert "vix" in message
    assert "fetch_macro_fred" in message


def test_missing_asset_file_names_the_fetch_script(tmp_path: Path) -> None:
    _write_series(tmp_path, "vix", [("2020-01-02", 17.0)])
    macro = Macro(source_dir=tmp_path)
    assert macro.stems == ("vix",)  # listing memoised while the file existed
    (tmp_path / "vix.csv").unlink()

    with pytest.raises(FileNotFoundError, match="fetch_macro_fred"):
        _ = macro.vix


def test_ctx_macro_raises_when_store_is_absent() -> None:
    ctx = StrategyContext(
        cast(BacktestState, None),
        cast(Candle, None),
        DslEnv(
            params=None,
            ta=cast(TaContext, None),
            symbols=("SPY",),
            interval="1h",
        ),
    )

    with pytest.raises(RuntimeError, match="ctx.macro"):
        _ = ctx.macro
