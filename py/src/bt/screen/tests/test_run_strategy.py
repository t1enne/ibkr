"""Tests for the strategy-as-screen posture projection ("new-computation").

Covers the screen driver's own logic — replaying a symbol's captured signal
feed into an (action, score, signals) row. Signal *capture* itself (the engine
observer firing once per fresh emission, pre-_finalize) is covered by the
engine tests; feeding a stubbed engine is not re-tested here (no new signal).
"""

from types import SimpleNamespace
from typing import cast

import pandas as pd
import pytest

import src.bt.screen.run_strategy as screen_mod
from src.bt.screen.run_strategy import (
    Posture,
    ScreenRequest,
    ScreenRow,
    ScreenRun,
    SignalCollector,
    _filter_recent,
    _held_trades,
    _project,
    _resolve_posture,
    run_screen_from_strategy,
)
from src.bt.state import (
    ActionType,
    BacktestState,
    Trade,
    TradeExitReason,
    TradeSignal,
)
from src.bt.types import StrategyConfig

TS: pd.Timestamp = cast(pd.Timestamp, pd.Timestamp("2025-06-10"))
TS_PRIOR: pd.Timestamp = cast(pd.Timestamp, pd.Timestamp("2025-06-09"))
TS_OLDER: pd.Timestamp = cast(pd.Timestamp, pd.Timestamp("2025-06-05"))
TS_NEWER: pd.Timestamp = cast(pd.Timestamp, pd.Timestamp("2025-06-12"))


def _sig(action: ActionType, sym: str = "AAPL", ts: pd.Timestamp = TS) -> TradeSignal:
    """A strategy signal on ``sym`` at ``ts`` (engine-sized, 100.00 signal price)."""
    return TradeSignal(
        action=action,
        symbol=sym,
        timestamp=ts,
        price=100.0,
        qty=0.0,
        reason=f"{action.value} {sym}",
    )


def test_fresh_open_on_newest_bar_scores_open():
    # long fired on the newest scored bar -> fresh action, 1.0
    rp = _resolve_posture((_sig(ActionType.long),), Posture(), TS)
    assert rp.action == "long"
    assert rp.score == Posture().base_score_open
    assert rp.reasons == ("long AAPL",)
    assert rp.sig_ts == TS  # fresh: signal on newest bar
    assert rp.signal is not None and rp.signal.action == ActionType.long


def test_prior_intent_is_retained_not_fresh():
    # long fired on an earlier bar, nothing newer -> held setup, 0.8
    rp = _resolve_posture((_sig(ActionType.long, ts=TS_PRIOR),), Posture(), TS)
    assert rp.action == "long"
    assert rp.score == Posture().base_score_held
    assert rp.sig_ts == TS_PRIOR  # signal is older than newest data -> stale setup


def test_per_symbol_freshness_not_shared_feed_max():
    # AAPL's own last bar is TS (decided fresh -> 1.0); NVDA's bar ends later.
    # A shared feed-max (NVDA's TS_LATER) must not demote AAPL's same-bar
    # trigger to "held" across the divergent per-symbol calendars.
    TS_LATER = cast(pd.Timestamp, pd.Timestamp("2025-06-11"))
    collector = SignalCollector(("AAPL", "NVDA"))
    collector.on_signal(_sig(ActionType.long, "AAPL", ts=TS))  # own fresh
    rows = _project(collector, Posture(), {"AAPL": TS, "NVDA": TS_LATER})
    by_sym = {r.symbol: r for r in rows}
    assert by_sym["AAPL"].score == Posture().base_score_open  # 1.0, not 0.8
    assert by_sym["AAPL"].ts == TS
    assert by_sym["NVDA"].ts == TS_LATER  # row stamped with its own last bar


def test_projection_orders_by_signal_bar_desc_not_score():
    # ZZZ is fresh on its own older bar (score 1.0); AAA is a retained setup on
    # a newer bar (score 0.8). Recency must win: AAA before ZZZ despite score.
    collector = SignalCollector(("ZZZ", "AAA", "FLAT"))
    collector.on_signal(_sig(ActionType.long, "ZZZ", ts=TS_OLDER))
    collector.on_signal(_sig(ActionType.long, "AAA", ts=TS_PRIOR))
    rows = _project(
        collector,
        Posture(),
        {"ZZZ": TS_OLDER, "AAA": TS, "FLAT": TS_NEWER},
    )
    assert [r.symbol for r in rows] == ["AAA", "ZZZ", "FLAT"]
    assert rows[0].score < rows[1].score  # order is recency, not score
    assert rows[-1].sig_ts is None  # signal-less flat row sorts last


def test_projection_ties_break_on_score_then_symbol():
    # Same signal bar: fresh AAA (1.0) leads retained BBB (0.8); equal-score
    # rows fall back to alphabetical symbol for determinism.
    collector = SignalCollector(("BBB", "AAA", "CCC"))
    collector.on_signal(_sig(ActionType.long, "BBB", ts=TS_PRIOR))
    collector.on_signal(_sig(ActionType.long, "AAA", ts=TS_PRIOR))
    collector.on_signal(_sig(ActionType.long, "CCC", ts=TS_PRIOR))
    rows = _project(
        collector,
        Posture(),
        {"BBB": TS, "AAA": TS_PRIOR, "CCC": TS},
    )
    assert [r.symbol for r in rows] == ["AAA", "BBB", "CCC"]


def _row(sym: str, sig_ts: pd.Timestamp | None, ts: pd.Timestamp = TS) -> ScreenRow:
    return ScreenRow(
        symbol=sym,
        action="long" if sig_ts is not None else "flat",
        score=1.0 if sig_ts is not None else 0.0,
        signals=(),
        ts=ts,
        sig_ts=sig_ts,
    )


def test_filter_recent_drops_stale_and_flat():
    old = cast(pd.Timestamp, pd.Timestamp("2025-05-01"))  # 40d before TS
    rows = (_row("AAPL", TS), _row("MSFT", old), _row("NVDA", None))
    assert [r.symbol for r in _filter_recent(rows, 5)] == ["AAPL"]
    assert _filter_recent(rows, None) == rows


def test_filter_recent_keeps_close_rows():
    # A close is actionable intent, not an inert flat row — it must survive the
    # staleness window and reach a live consumer.
    close_row = ScreenRow(
        symbol="AAPL", action="close", score=1.0, signals=(), ts=TS, sig_ts=TS
    )
    assert _filter_recent((close_row,), 5) == (close_row,)


def _config() -> StrategyConfig:
    return StrategyConfig(
        name="t",
        strategy_type="trend",
        symbols=["AAPL", "MSFT"],
        initial_capital=100_000.0,
        commission=0.0,
        warmup="0d",
        trading_start="2025-01-01",
        trading_end="2025-06-10",
        bars=["1d"],
        strategy_params={},
    )


def _run(rows: tuple[ScreenRow, ...]) -> ScreenRun:
    # render_screen_json never touches state; cast a stand-in to keep the test
    # off the DB/engine path (the driver's engine wiring is tested elsewhere).
    return ScreenRun(rows=rows, state=cast(BacktestState, None), config=_config())


def _trade(
    close_reason: TradeExitReason | None,
    sym: str = "AAPL",
    entry_time: pd.Timestamp = TS,
) -> Trade:
    """A closed Trade fixture; only ``close_reason`` distinguishes held lots."""
    return Trade(
        entry_time=entry_time,
        entry_price=100.0,
        exit_time=TS,
        exit_price=101.0,
        last_price=101.0,
        symbol=sym,
        position=ActionType.long,
        qty=1.0,
        stop_loss=0.0,
        take_profit=0.0,
        close_reason=close_reason,
    )


def test_held_selection_is_end_flatten_only():
    # Regression: a screen's held lots are the ``_finalize`` flatten fills only
    # (``TradeExitReason.end`` has exactly one producer). An sl/signal close is a
    # strategy exit and must NOT be reported as held.
    end = _trade(TradeExitReason.end)
    run = ScreenRun(
        rows=(),
        state=cast(BacktestState, None),
        config=_config(),
        held=_held_trades(
            (end, _trade(TradeExitReason.sl), _trade(TradeExitReason.signal))
        ),
    )
    assert run.held == (end,)


def test_held_trades_order_by_entry_time_desc_not_insertion():
    # Insertion (fill) order is oldest-first and mixed; held ordering must be
    # newest entry_time first, tie-break symbol. No score exists on Trade, so
    # this also proves recency is the sole driver.
    old = _trade(TradeExitReason.end, "MSFT", entry_time=TS_OLDER)
    tie_b = _trade(TradeExitReason.end, "NVDA", entry_time=TS_PRIOR)
    tie_a = _trade(TradeExitReason.end, "AAPL", entry_time=TS_PRIOR)
    new = _trade(TradeExitReason.end, "TSLA", entry_time=TS_NEWER)
    held = _held_trades((old, tie_b, tie_a, new))
    assert [t.symbol for t in held] == ["TSLA", "AAPL", "NVDA", "MSFT"]


def test_screen_runs_on_exec_bars_when_declared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A config declaring ``exec_bars`` must screen on that feed (base = 30m)
    # while its research ``bars`` stay daily: the feed loader is asked for
    # 30m and the resolved run config carries the full exec feed.
    cfg = StrategyConfig(
        name="t",
        strategy_type="trend",
        symbols=["AAPL"],
        initial_capital=100_000.0,
        warmup="300d",
        trading_start="2025-01-01",
        trading_end="2025-06-10",
        bars=["1d"],
        exec_bars=["30m", "1d"],
        strategy_params={},
    )
    requested: list[StrategyConfig] = []

    def _fake_load_feed(
        config: StrategyConfig, max_gap: pd.Timedelta | None = None
    ) -> pd.DataFrame:
        requested.append(config)
        idx = pd.DatetimeIndex([TS], name="timestamp")
        return pd.DataFrame({"close": [100.0]}, index=idx)

    monkeypatch.setattr(screen_mod, "load_strategy", lambda _path: cfg)
    monkeypatch.setattr(screen_mod, "_data_end", lambda _cfg: TS)
    monkeypatch.setattr(screen_mod, "_load_feed", _fake_load_feed)
    monkeypatch.setattr(screen_mod, "init_strat", lambda _t: object())
    monkeypatch.setattr(
        screen_mod,
        "run",
        lambda *_args: SimpleNamespace(
            final_state=SimpleNamespace(candles={}),
            pf=SimpleNamespace(trades=()),
        ),
    )

    run = run_screen_from_strategy(ScreenRequest(config_path="x.json"))

    assert len(requested) == 1
    assert requested[0].bars == ["30m", "1d"]
    assert requested[0].bars[0] == "30m"
    assert run.config.bars == ["30m", "1d"]
