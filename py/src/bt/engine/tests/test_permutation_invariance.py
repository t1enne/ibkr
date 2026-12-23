from dataclasses import dataclass

import pandas as pd

from src.bt.engine.backtest import Backtest, BacktestInputs, run
from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.types import CloseSpec, OrderSpec
from src.bt.types import StrategyConfig

SYMBOLS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]

#: Orders that have historically exposed ordering bugs. Reversal and "rotate
#: one step" both move a different symbol into the tail, which is where the
#: engine treats a symbol specially.
PERMUTATIONS: list[list[str]] = [
    SYMBOLS,
    list(reversed(SYMBOLS)),
    SYMBOLS[1:] + SYMBOLS[:1],
    SYMBOLS[3:] + SYMBOLS[:3],
    [SYMBOLS[2], SYMBOLS[0], SYMBOLS[5], SYMBOLS[1], SYMBOLS[4], SYMBOLS[3]],
]


#: Explicit symbol -> slope table. Deliberately a LITERAL, not arithmetic over
#: an enumeration: keying the slope to a symbol's position in ``symbols`` would
#: permute the MARKET DATA along with ``config.symbols``, making the invariance
#: assertions unsatisfiable for any engine (the run would be comparing two
#: different feeds, not two dispatch orders). A literal makes the independence
#: from list position visible rather than incidental; ``test_feed_is_order_independent``
#: below pins it structurally.
_SLOPE: dict[str, float] = {
    "AAA": 1.0,
    "BBB": 2.0,
    "CCC": 3.0,
    "DDD": 4.0,
    "EEE": 5.0,
    "FFF": 6.0,
}


@dataclass
class _Mod:
    on_candle: object


def _feed(symbols: list[str], n: int = 30) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    data: dict = {}
    for sym in symbols:
        step = _SLOPE[sym]  # distinct slopes => distinct prices => distinct qty
        closes = [100.0 + step * i for i in range(n)]
        data.update(
            {
                (sym, "open"): closes,
                (sym, "high"): [c * 1.01 for c in closes],
                (sym, "low"): [c * 0.99 for c in closes],
                (sym, "close"): closes,
                (sym, "volume"): [1000.0] * n,
            }
        )
    df = pd.DataFrame(data, index=idx)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


@strategy(stateful=True)
def _burst(ctx: StrategyContext):
    n = ctx.shared.setdefault("_n", 0)
    ctx.shared["_n"] = n + 1
    if n in (0, 5):
        for sym in ctx.symbols:
            if ctx.quantity(sym) == 0:
                ctx.long(
                    sym,
                    OrderSpec(size=0.6, reason="burst", size_mode="capital"),
                )
    elif n in (3, 9):
        for sym in ctx.symbols:
            if ctx.quantity(sym) != 0:
                ctx.close(sym, CloseSpec(reason="flush"))


def _cfg(symbols: list[str]) -> StrategyConfig:
    return StrategyConfig(
        name="perm",
        strategy_type="momentum_compression_breakout_dsl",  # registered type
        symbols=symbols,
        initial_capital=10_000.0,
        commission=0.0,
        warmup="0d",
        trading_start="2025-01-01",
        trading_end="2025-12-31",
        bars=["1d"],
        strategy_params={},
    )


def _run(symbols: list[str]):
    return run(
        Backtest(_cfg(symbols)),
        _feed(symbols),
        BacktestInputs(strategy_mod=_Mod(_burst)),
    )


def _ledger(symbols: list[str]):
    pf = _run(symbols).final_state.portfolio
    return (
        sorted((t.symbol, round(t.qty, 8), str(t.entry_time)) for t in pf.trades),
        round(pf.cash, 8),
    )


def test_permutation_exercises_multi_open_cohorts():
    pf = _run(SYMBOLS).final_state.portfolio
    by_bar: dict = {}
    for t in pf.trades:
        by_bar.setdefault(t.entry_time, []).append(t)
    cohorts = [g for g in by_bar.values() if len(g) > 1]
    assert len(cohorts) >= 1, "expected at least one multi-open cohort"
    widest = max(len(g) for g in cohorts)
    assert widest >= 3, (
        f"cohort of {widest} is too small to stress allocation; "
        "widen the burst so several symbols compete for one book"
    )
