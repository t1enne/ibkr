from dataclasses import dataclass

import pandas as pd
import pytest

from src.bt.engine.backtest import Backtest, BacktestInputs, run
from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.types import CloseSpec, OrderSpec
from src.bt.types import StrategyConfig


@dataclass
class _FixtureMod:
    on_candle: object


def _frame(
    symbols: list[str], closes: dict[str, list[float]], mode: str
) -> pd.DataFrame:
    data: dict = {}
    for sym in symbols:
        c = closes[sym]
        if mode == "line":
            high, low = [x + 1 for x in c], [x - 1 for x in c]
        else:
            high, low = [x * 1.01 for x in c], [x * 0.99 for x in c]
        data.update(
            {
                (sym, "open"): c,
                (sym, "high"): high,
                (sym, "low"): low,
                (sym, "close"): c,
                (sym, "volume"): [1000.0] * len(c),
            }
        )
    frame = pd.DataFrame(
        data, index=pd.date_range("2025-01-01", periods=len(c), freq="D")
    )
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    return frame


def _feed(symbols: list[str], n: int = 12, base: float = 100.0) -> pd.DataFrame:
    closes = {sym: [base + i for i in range(n)] for sym in symbols}
    return _frame(symbols, closes, "line")


#: Explicit symbol -> slope for the "distinct prices" feed below. A LITERAL, not
#: arithmetic over an enumeration: a slope derived from a symbol's position in
#: ``symbols`` would permute the market data along with ``config.symbols`` and
#: make any order-invariance assertion unsatisfiable regardless of the engine.
_SLOPE: dict[str, float] = {
    "AAA": 1.0,
    "BBB": 2.0,
    "CCC": 3.0,
    "DDD": 4.0,
    "EEE": 5.0,
    "FFF": 6.0,
}


def _distinct_feed(
    symbols: list[str], n: int = 24, base: float = 100.0
) -> pd.DataFrame:
    closes = {sym: [base + _SLOPE[sym] * i for i in range(n)] for sym in symbols}
    return _frame(symbols, closes, "scale")


def _cfg(symbols: list[str], capital: float = 10_000.0) -> StrategyConfig:
    return StrategyConfig(
        name="cohort",
        strategy_type="momentum_compression_breakout_dsl",  # registered
        symbols=symbols,
        initial_capital=capital,
        commission=0.0,
        warmup="0d",
        trading_start="2025-01-01",
        trading_end="2025-12-31",
        bars=["1d"],
        strategy_params={},
    )


def _tick(ctx: StrategyContext) -> int:
    n = ctx.shared.setdefault("_n", 0)
    ctx.shared["_n"] = n + 1
    return n


@strategy(stateful=True)
def _all_in_on_first_bar(ctx: StrategyContext):
    n = _tick(ctx)
    if n != 0:
        return
    for sym in ctx.symbols:
        ctx.long(
            sym,
            OrderSpec(size=0.5, reason="cohort entry", size_mode="capital"),
        )


def _mod():
    return _FixtureMod(_all_in_on_first_bar)


def _run(symbols: list[str], capital: float = 10_000.0):
    cfg = _cfg(symbols, capital)
    return run(
        Backtest(cfg),
        _feed(symbols),
        BacktestInputs(strategy_mod=_mod()),
    )


def test_symbol_order_is_invariant():
    symbols = ["AAA", "BBB", "CCC"]
    perms = [
        symbols,
        ["BBB", "CCC", "AAA"],
        ["CCC", "AAA", "BBB"],
        list(reversed(symbols)),
    ]
    results = [_run(order) for order in perms]
    base = results[0].final_state.portfolio
    for perm_result in results[1:]:
        portfolio = perm_result.final_state.portfolio
        assert portfolio.cash == pytest.approx(base.cash)
        ledger = sorted(
            (t.symbol, round(t.qty, 6), t.entry_time) for t in portfolio.trades
        )
        base_ledger = sorted(
            (t.symbol, round(t.qty, 6), t.entry_time) for t in base.trades
        )
        assert ledger == base_ledger


def test_same_timestamp_batch_allocates_equally_and_all_fill():
    symbols = ["AAA", "BBB", "CCC", "DDD"]
    result = _run(symbols, capital=10_000.0)
    trades = list(result.final_state.portfolio.trades)
    assert len(trades) == len(symbols)  # all four entries filled
    notionals = [t.qty * t.entry_price for t in trades]
    # each entry ~1/4 of capital; total never exceeds it
    for notional in notionals:
        assert notional == pytest.approx(2_500.0, rel=0.05)
    assert sum(notionals) <= 10_000.0 + 1e-6


@strategy(stateful=True)
def _close_one_open_rest(ctx: StrategyContext):
    n = _tick(ctx)
    if n == 0:
        for sym in ctx.symbols:
            if sym != "DDD":
                ctx.long(
                    sym,
                    OrderSpec(size=0.2, reason="open", size_mode="capital"),
                )
    elif n == 2:
        ctx.close("AAA", CloseSpec(reason="rotate"))
        ctx.long(
            "DDD",
            OrderSpec(size=0.2, reason="open", size_mode="capital"),
        )


def test_close_in_same_cohort_is_not_scaled_and_frees_cash():
    symbols = ["AAA", "BBB", "CCC", "DDD"]
    cfg = _cfg(symbols)
    result = run(
        Backtest(cfg),
        _feed(symbols),
        BacktestInputs(strategy_mod=_FixtureMod(_close_one_open_rest)),
    )
    closed = [t for t in result.final_state.portfolio.trades if t.symbol == "AAA"]
    assert len(closed) == 1
    assert closed[0].exit_time is not None  # the close actually happened
    # DDD entered despite the book being otherwise invested: the AAA close
    # funded it.
    ddd = [t for t in result.final_state.portfolio.trades if t.symbol == "DDD"]
    assert len(ddd) == 1
    # Neither the close nor its price was scaled: exit qty == entry qty.
    assert closed[0].qty == result.final_state.portfolio.trades[0].qty
    assert result.final_state.portfolio.cash >= 0


@strategy(stateful=True)
def _oversize_entry(ctx: StrategyContext):
    n = _tick(ctx)
    if n == 0:
        ctx.long(
            "AAA",
            OrderSpec(size=50.0, reason="oversize", size_mode="capital"),
        )


def test_insufficient_cash_rejection_reported_in_metrics(capsys):
    cfg = _cfg(["AAA", "BBB"])
    result = run(
        Backtest(cfg),
        _feed(["AAA", "BBB"]),
        BacktestInputs(strategy_mod=_FixtureMod(_oversize_entry)),
    )
    assert result.pf.rejected_trades >= 1
    captured = capsys.readouterr()
    assert captured.err == ""  # no mid-run stderr warning
    assert captured.out == ""  # never contaminates stdout


def test_no_rejection_when_everything_fits(capsys):
    cfg = _cfg(["AAA", "BBB"])
    result = run(
        Backtest(cfg),
        _feed(["AAA", "BBB"]),
        BacktestInputs(strategy_mod=_mod()),
    )
    assert result.pf.rejected_trades == 0
    assert capsys.readouterr().err == ""


@strategy(stateful=True)
def _rotating_cohort(ctx: StrategyContext):
    n = _tick(ctx)
    for sym in ctx.symbols:
        # The schedule must depend ONLY on symbol identity, never on list
        # position. Deriving it from the loop index would permute the
        # STRATEGY along with the symbol order, and then the invariance test
        # would be comparing two different strategies — the assertion would
        # fail for a reason that has nothing to do with the engine.
        #
        # Two entries per symbol per cycle across the whole book, so every
        # symbol opens on the SAME bar: that is the cohort that must share the
        # book. Size is deliberately generous relative to capital so the group
        # asks for more than is available and the allocation actually binds.
        phase = sum(ord(c) for c in sym) % 2
        if ctx.quantity(sym) == 0:
            if (n + phase) % 2 == 0:
                ctx.long(
                    sym,
                    OrderSpec(size=2.0, reason="rotating entry", size_mode="capital"),
                )
        elif (n + phase) % 3 == 0:
            ctx.close(sym, CloseSpec(reason="rotating exit"))


def _run_rotating(symbols: list[str], capital: float = 10_000.0):
    cfg = _cfg(symbols, capital)
    return run(
        Backtest(cfg),
        _feed(symbols, n=24),
        BacktestInputs(strategy_mod=_FixtureMod(_rotating_cohort)),
    )


def test_rotating_cohort_is_order_invariant_under_tight_cash():
    symbols = ["AAA", "BBB", "CCC", "DDD", "EEE"]
    perms = [
        symbols,
        list(reversed(symbols)),
        ["CCC", "EEE", "AAA", "DDD", "BBB"],
        ["EEE", "DDD", "CCC", "BBB", "AAA"],
        ["BBB", "AAA", "EEE", "CCC", "DDD"],
    ]
    results = [_run_rotating(order) for order in perms]
    base = results[0].final_state.portfolio
    base_ledger = sorted((t.symbol, round(t.qty, 6), t.entry_time) for t in base.trades)
    assert base_ledger, "fixture must actually trade, else the guard is vacuous"
    for order, perm_result in zip(perms[1:], results[1:]):
        portfolio = perm_result.final_state.portfolio
        ledger = sorted(
            (t.symbol, round(t.qty, 6), t.entry_time) for t in portfolio.trades
        )
        assert ledger == base_ledger, f"order dependence under {order!r}"
        assert portfolio.cash == pytest.approx(base.cash)


#: Symbols KEPT OPEN across the second burst (by identity, so the split is a
#: property of the symbol, not of its position in the list).
_HELD = frozenset({"AAA", "BBB", "CCC"})


@strategy(stateful=True)
def _cohort_over_held_book(ctx: StrategyContext):
    n = _tick(ctx)
    if n == 0:
        for sym in ctx.symbols:
            if ctx.quantity(sym) == 0:
                ctx.long(
                    sym,
                    OrderSpec(size=0.35, reason="burst1", size_mode="capital"),
                )
    elif n == 3:
        for sym in ctx.symbols:
            if sym not in _HELD and ctx.quantity(sym) != 0:
                ctx.close(sym, CloseSpec(reason="free half"))
    elif n == 5:
        for sym in ctx.symbols:
            if sym not in _HELD and ctx.quantity(sym) == 0:
                ctx.long(
                    sym,
                    OrderSpec(size=0.35, reason="burst2", size_mode="capital"),
                )
    elif n == 9:
        for sym in ctx.symbols:
            if ctx.quantity(sym) != 0:
                ctx.close(sym, CloseSpec(reason="final flush"))


def _ledger_for(mod, symbols: list[str], capital: float = 10_000.0):
    cfg = _cfg(symbols, capital)
    portfolio = run(
        Backtest(cfg),
        _distinct_feed(symbols),
        BacktestInputs(strategy_mod=mod),
    ).final_state.portfolio
    ledger = sorted(
        (t.symbol, round(t.qty, 8), str(t.entry_time)) for t in portfolio.trades
    )
    return ledger, round(portfolio.cash, 8)


def test_cohort_over_held_book_is_order_invariant():
    symbols = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    perms = [
        symbols,
        list(reversed(symbols)),
        ["DDD", "EEE", "FFF", "AAA", "BBB", "CCC"],
        ["FFF", "CCC", "AAA", "EEE", "BBB", "DDD"],
        ["CCC", "AAA", "EEE", "DDD", "FFF", "BBB"],
    ]
    base_ledger, base_cash = _ledger_for(_FixtureMod(_cohort_over_held_book), symbols)
    assert base_ledger, "fixture must trade, else the guard is vacuous"

    # The fixture must actually exercise the claim: symbols each enter TWICE
    # (burst1 + burst2) and the second enter is on a non-flat book.
    second_bar = sorted({t[2] for t in base_ledger if t[0] == "DDD"})
    assert len(second_bar) == 2, f"DDD must enter twice, got {second_bar}"

    for order in perms[1:]:
        ledger, cash = _ledger_for(_FixtureMod(_cohort_over_held_book), order)
        assert ledger == base_ledger, f"order-dependent ledger under {order!r}"
        assert cash == pytest.approx(base_cash, abs=1e-6), (
            f"order-dependent cash under {order!r}"
        )


def test_cohort_over_held_book_scales_uniformly():
    symbols = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    portfolio = run(
        Backtest(_cfg(symbols)),
        _distinct_feed(symbols),
        BacktestInputs(strategy_mod=_FixtureMod(_cohort_over_held_book)),
    ).final_state.portfolio

    second = [t for t in portfolio.trades if t.symbol not in _HELD and _is_second(t)]
    assert len(second) == 3, f"expected the 3 freed symbols to re-enter, got {second}"

    # scale = applied_qty / unconstrained_qty, where the unconstrained qty is
    # what the DSL would have emitted unshared: ``size * capital / signal_close``.
    # The signal bar is the bar BEFORE the fill (``fill_at_next_open``), and the
    # close is read back from the same feed the run used, so the expectation is
    # derived from the engine's input rather than restating its arithmetic. The
    # 4 dp floor applied after scaling bounds the relative error at ~2e-6
    # (measured); a per-symbol drain diverged by ~1%, five orders larger.
    factors = [
        t.qty / round(0.35 * 10_000.0 / _signal_close(t.symbol, t.entry_time), 4)
        for t in second
    ]
    for f in factors:
        assert f == pytest.approx(factors[0], rel=1e-5), (
            f"cohort was not scaled uniformly: factors={factors}"
        )
    assert factors[0] < 1.0, "fixture must press the cash constraint, else vacuous"
    assert portfolio.cash >= -1e-9, "cash must never go negative"


def _signal_close(symbol: str, entry_time) -> float:
    frame = _distinct_feed([symbol])
    closes = frame[(symbol, "close")]
    return float(closes.loc[pd.Timestamp(entry_time)])


def _is_second(trade) -> bool:
    return str(trade.entry_time) != "2025-01-01 00:00:00"
