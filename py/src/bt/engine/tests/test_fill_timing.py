"""Fill timing: next-bar-open vs same-signal-bar fills.

Goal: pin the ONE engine decision the ``fill_next_bar`` switch drives. A run
whose fills land on the wrong bar or price is wrong even when every metric
looks plausible, so the assertions are on the executed entry fill itself (its
price AND the bar it landed on), never on a return summary.
Methodology: one crafted feed with a distinct open and close per bar and one
strategy that enters on a fixed bar; the two runs differ ONLY in the switch.
Friction is zeroed so the executed price is exactly the base price the engine
chose — the next bar's open when True, the signal bar's close when False.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.bt.engine.backtest import Backtest, BacktestInputs, run
from src.bt.state.types import Trade
from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.types import OrderSpec
from src.bt.types import StrategyConfig

#: Bar k's open and close. Every number differs from its neighbours, so a fill
#: on the wrong bar can never coincidentally match the right price.
_OPENS = [100.0, 110.0, 120.0, 130.0]
_CLOSES = [105.0, 115.0, 125.0, 135.0]
#: The bar the fixture strategy enters on (and its index+1 fill bar).
_SIGNAL_BAR = pd.Timestamp("2025-01-02")
_NEXT_BAR = pd.Timestamp("2025-01-03")


@dataclass
class _FixtureMod:
    """Mirrors a strategy module's engine-facing surface (``.on_candle``)."""

    on_candle: object


@strategy(stateful=True)
def _enter_on_second_bar(ctx: StrategyContext):
    """Enter once, on the feed's second bar (0-indexed dispatch counter 1)."""
    assert ctx.shared is not None
    n = ctx.shared.setdefault("_n", 0)
    ctx.shared["_n"] = n + 1
    if n == 1:
        ctx.long(ctx.candle.symbol, OrderSpec(size=0.05, reason="entry"))


def _feed() -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=len(_OPENS), freq="D")
    data = {
        ("AAPL", field): values
        for field, values in (
            ("open", _OPENS),
            ("high", [max(o, c) + 5.0 for o, c in zip(_OPENS, _CLOSES, strict=True)]),
            ("low", [min(o, c) - 5.0 for o, c in zip(_OPENS, _CLOSES, strict=True)]),
            ("close", _CLOSES),
            ("volume", [1000.0] * len(_OPENS)),
        )
    }
    df = pd.DataFrame(data, index=idx)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def _cfg(fill_next_bar: bool) -> StrategyConfig:
    """Frictionless 1d config so the executed price is the engine's base price."""
    return StrategyConfig(
        name="test",
        strategy_type="momentum_compression_breakout_dsl",
        symbols=["AAPL"],
        initial_capital=10000.0,
        commission=0.0,
        warmup="0d",
        trading_start="2025-01-01",
        trading_end="2025-12-31",
        bars=["1d"],
        strategy_params={},
        spread_bps=0.0,
        slippage_bps=0.0,
        fill_next_bar=fill_next_bar,
    )


def _entry(fill_next_bar: bool) -> Trade:
    """The single entry trade of a run over the shared feed."""
    results = run(
        Backtest(_cfg(fill_next_bar)),
        _feed(),
        BacktestInputs(strategy_mod=_FixtureMod(_enter_on_second_bar)),
    )
    assert len(results.pf.trades) == 1
    return results.pf.trades[0]


def test_next_bar_fill_lands_on_the_following_bar_open():
    """``fill_next_bar=True``: entry fills at the open of the bar AFTER the signal."""
    entry = _entry(True)
    assert entry.entry_time == _SIGNAL_BAR
    assert entry.entry_fill_time == _NEXT_BAR
    assert entry.entry_price == _OPENS[2]


def test_signal_bar_fill_lands_on_the_signal_bar_close():
    """``fill_next_bar=False``: entry fills on its own bar at the signal price."""
    entry = _entry(False)
    assert entry.entry_time == _SIGNAL_BAR
    assert entry.entry_fill_time == _SIGNAL_BAR
    assert entry.entry_price == _CLOSES[1]


def test_the_switch_moves_the_fill_and_nothing_else():
    """Same strategy, same feed: only the executed entry differs between runs."""
    next_bar, same_bar = _entry(True), _entry(False)
    # The signal itself is identical in both runs — only the fill moved.
    assert next_bar.entry_time == same_bar.entry_time == _SIGNAL_BAR
    assert next_bar.entry_price != same_bar.entry_price
    # Both lots are flattened by the same end-of-run close (unchanged timing).
    assert next_bar.exit_time == same_bar.exit_time
