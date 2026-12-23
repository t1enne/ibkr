"""Tests for backtest engine — critical paths only."""

from dataclasses import dataclass, replace
from typing import cast

import pandas as pd

from src.bt.engine.backtest import (
    Backtest,
    BacktestInputs,
    candle_generator,
    run,
    run_backtest,
)
from src.bt.exchange import default_exchange
from src.bt.risk.handlers import default_risk_handler
from src.bt.state import (
    ActionType,
    BacktestState,
    Position,
    create_initial_backtest_state,
)
from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.types import CloseSpec, OrderSpec
from src.bt.types import StrategyConfig


@dataclass
class _FixtureMod:
    on_candle: object


def _frame(symbols: list[str], index: pd.DatetimeIndex) -> pd.DataFrame:
    n = len(index)
    data = {
        (sym, field): values
        for sym in symbols
        for field, values in (
            ("open", [100] * n),
            ("high", [105] * n),
            ("low", [95] * n),
            ("close", [102] * n),
            ("volume", [1000] * n),
        )
    }
    frame = pd.DataFrame(data, index=index)
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    return frame


def _daily_df(
    symbols: list[str], n: int = 5, start: str = "2025-01-01"
) -> pd.DataFrame:
    return _frame(symbols, pd.date_range(start, periods=n, freq="D"))


def _cfg(symbols, bars: list[str] | None = None, start: str = "2025-01-01"):
    return StrategyConfig(
        name="test",
        strategy_type="momentum_compression_breakout_dsl",  # registered
        symbols=symbols,
        initial_capital=10000.0,
        commission=0.5,
        warmup="0d",
        trading_start=start,
        trading_end="2025-12-31",
        bars=bars or ["1d"],
        strategy_params={},
    )


def test_run_backtest_rejects_plain_strategy_mod():
    from pytest import raises

    cfg = _cfg(["AAPL"])
    bt = Backtest(cfg)
    gen = candle_generator(_daily_df(["AAPL"]), bt.config)
    cl = type("_Mod", (object,), {"on_candle": lambda self, s, c, p: []})()
    with raises(TypeError):
        run_backtest(
            bt,
            BacktestInputs(
                candle_gen=gen,
                exchange=default_exchange(),
                risk_handler=default_risk_handler(),
                strategy_mod=cl,
            ),
        )


# --- initial_state seeding -------------------------------------------------


@strategy()
def _exit_when_holding(ctx: StrategyContext):
    ctx.close(ctx.candle.symbol, CloseSpec(reason="exit"))


def _seeded_state(qty: float = 10.0) -> BacktestState:
    state = create_initial_backtest_state(
        symbols=["AAPL"],
        initial_capital=10000.0,
        start_timestamp=cast(pd.Timestamp, pd.Timestamp("2025-01-01")),
    )
    lot = Position(
        symbol="AAPL",
        qty=qty,
        entry_price=100.0,
        entry_time=cast(pd.Timestamp, pd.Timestamp("2024-06-03")),
        stop_loss=None,
        take_profit=None,
        last_price=102.0,
        type=ActionType.long,
        position_id="AAPL_old",
    )
    portfolio = replace(state.portfolio, positions={"AAPL": (lot,)})
    return replace(state, portfolio=portfolio)


def test_run_seeded_state_lets_a_held_lot_exit():
    # The regression: without the seed the strategy never sees the lot it holds,
    # so its exit rule never fires and the position is left open forever.
    cfg = _cfg(["AAPL"])
    observed: list = []
    run(
        Backtest(cfg),
        _daily_df(["AAPL"]),
        BacktestInputs(
            strategy_mod=_FixtureMod(_exit_when_holding),
            signal_observer=observed.append,
            initial_state=_seeded_state(),
        ),
    )
    assert [s.action for s in observed] == [ActionType.close]
    assert observed[0].position_id == "AAPL_old"


def test_run_without_a_seed_never_sees_the_held_lot():
    # The shape of the bug: a flat-seeded run over the same feed emits nothing,
    # so nothing downstream can learn the lot must be closed.
    cfg = _cfg(["AAPL"])
    observed: list = []
    run(
        Backtest(cfg),
        _daily_df(["AAPL"]),
        BacktestInputs(
            strategy_mod=_FixtureMod(_exit_when_holding),
            signal_observer=observed.append,
        ),
    )
    assert observed == []


# --- candle_generator bar count correctness --------------------------------


def _hourly_df(symbols: list[str], days: int = 1) -> pd.DataFrame:
    stamps = [
        f"2025-01-{6 + d:02d} {h:02d}:00" for d in range(days) for h in range(14, 22)
    ]
    return _frame(symbols, pd.DatetimeIndex(pd.to_datetime(stamps)))


def _cfg_1h(symbols):
    return _cfg(symbols, ["1h"], "2025-01-06")


def _cfg_1h_4h(symbols):
    return _cfg(symbols, ["1h", "4h"], "2025-01-06")


def test_candle_generator_1h_matches_input_row_count():
    df = _hourly_df(["SPY"], days=3)
    bt = Backtest(_cfg_1h(["SPY"]))
    base = [c for c in candle_generator(df, bt.config) if c.interval == "1h"]
    assert len(base) == len(df)


def test_candle_generator_4h_emits_two_per_full_day():
    n_days = 5
    df = _hourly_df(["SPY"], days=n_days)
    bt = Backtest(_cfg_1h_4h(["SPY"]))
    candles = list(candle_generator(df, bt.config))
    htf = [c for c in candles if c.interval == "4h"]
    assert len(htf) == n_days * 2


def test_htf_offgrid_bucket_label_does_not_crash_run():
    # Session anchored at 14:30, hourly base bars, 4h HTF => 18:30 HTF-only ts.
    stamps = []
    for day in range(1, 6):
        stamps += [f"2025-01-{day:02d} 14:30", f"2025-01-{day:02d} 15:00"]
        stamps += [f"2025-01-{day:02d} {h:02d}:00" for h in range(16, 21)]
    idx = pd.to_datetime(stamps)
    n = len(idx)
    data = {
        ("SPY", "open"): [100.0] * n,
        ("SPY", "high"): [105.0] * n,
        ("SPY", "low"): [95.0] * n,
        ("SPY", "close"): [102.0] * n,
        ("SPY", "volume"): [1000.0] * n,
    }
    df = pd.DataFrame(data, index=idx)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    cfg = _cfg_1h_4h(["SPY"])
    cfg = replace(cfg, trading_start="2025-01-01", trading_end="2025-01-31")
    bt = Backtest(cfg)

    @strategy()
    def _noop(ctx: StrategyContext):
        if ctx.phase == "warmup":
            return
        # Read the HTF door so the off-grid label path is exercised end-to-end.
        _ = ctx.ta.close(ctx.candle.symbol, interval="4h")

    results = run(
        bt,
        df,
        BacktestInputs(
            strategy_mod=type("M", (), {"on_candle": _noop}),
            evaluation_clock_check=False,
        ),
    )
    assert results is not None


def test_candle_generator_prebuilt_feeds_equals_internal():
    from src.bt.engine.utils import build_htf_feeds

    df = _hourly_df(["SPY"], days=3)
    bt = Backtest(_cfg_1h_4h(["SPY"]))
    feeds = build_htf_feeds(df, bt.config.bars[1:])
    prebuilt = list(candle_generator(df, bt.config, htf_feeds=feeds))
    internal = list(candle_generator(df, bt.config))
    assert len(prebuilt) == len(internal)
    for a, b in zip(prebuilt, internal):
        assert (a.timestamp, a.symbol, a.interval) == (
            b.timestamp,
            b.symbol,
            b.interval,
        )
        assert (a.open, a.high, a.low, a.close, a.volume) == (
            b.open,
            b.high,
            b.low,
            b.close,
            b.volume,
        )


def test_cached_htf_feeds_keys_by_sliced_bounds() -> None:
    from src.bt.engine.utils import HtfCache, cached_htf_feeds

    df = _hourly_df(["SPY"], days=3)
    conf = _cfg_1h_4h(["SPY"])
    cache: HtfCache = {}
    early = cached_htf_feeds(cache, df.iloc[:12], conf)
    late = cached_htf_feeds(cache, df.iloc[8:], conf)
    assert early is not late
    assert len(cache) == 2
    assert not early["4h"].equals(late["4h"])


@strategy()
def _macro_visibility_probe(ctx: StrategyContext):
    if len(ctx.macro.vix) == 0:
        ctx.long(ctx.candle.symbol, OrderSpec(size=0.05, reason="macro hidden"))


def _macro_fixture(tmp_path):
    (tmp_path / "vix.csv").write_text("2025-01-06,20.0\n2025-01-07,21.0\n", "utf-8")
    from src.bt.strategies.macro_context import Macro

    return Macro(source_dir=tmp_path)


def _run_macro_probe(cfg, df, macro):
    mod = _FixtureMod(on_candle=_macro_visibility_probe)
    return run(
        Backtest(cfg),
        df,
        BacktestInputs(strategy_mod=mod, macro=macro),
    )


def test_run_binds_the_base_interval_into_the_macro_rule(tmp_path):
    macro = _macro_fixture(tmp_path)

    intraday = _run_macro_probe(_cfg_1h(["SPY"]), _hourly_df(["SPY"]), macro)
    daily = _run_macro_probe(
        _cfg(["SPY"]), _daily_df(["SPY"], n=3, start="2025-01-06"), macro
    )

    assert len(intraday.pf.trades) >= 1
    assert len(daily.pf.trades) == 0
