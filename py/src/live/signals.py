"""Signals bridge — project a strategy-as-screen run into actionable ``LiveSignal``s.

No separate signal vocabulary: the live layer consumes the same driver
``ibkr bt screen`` uses (``run_screen_from_strategy``) and re-shapes each row
into a ``LiveSignal``.

**Close reconstruction.** The screen vocabulary is ``long|short|flat`` — there
is no ``"close"`` row. A close is reconstructed from a ``flat`` row that carries
a ``sig_ts``: ``_resolve_posture`` sets ``flat`` ONLY from a close and stamps
``sig_ts``/``signals`` from that close, so a ``flat`` row with a ``sig_ts`` IS a
close. A ``flat`` row with no ``sig_ts`` was never signalled -> HOLD (drop). A
``close`` intent is idempotent downstream: reconciling a flat target against a
flat book is a no-op.

**Why the driver's ``max_age_days`` is not used.** Its filter DROPS every flat
row, which deletes exactly the rows a close is derived from. We call the driver
with ``max_age_days=None`` (all rows) and apply the age filter locally, on the
``long``/``short``/``close`` actions, so a stale close is still filtered.

**Why the book is passed in.** The driver's window is short (a warm-up tail), so
the strategy starts flat inside it and a lot entered earlier is invisible — an
exit conditioned on holding that lot would never fire. ``book`` seeds the run's
portfolio with the lots the live book actually holds, so the strategy's own exit
rule can be evaluated against them. It is the book the CYCLE read (the account's
truth), never a re-derivation.

**Repair rows.** A row tagged ``repair:<held>`` is a strategy heal emission for a
HALF-OPEN surface: the ``<held>`` sibling is in the live book, the row's symbol is
the missing leg. It is decided from the CURRENT book (not a historical setup
bar), so it bypasses the age filter and is sized off the held sibling's notional
over the live missing-leg price; any missing input drops the row (fail closed).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import pandas as pd

from src.bt import load_strategy
from src.bt.screen import ScreenRequest, ScreenRow, run_screen_from_strategy
from src.bt.state import BacktestState, PortfolioState, create_initial_backtest_state
from src.bt.strategies.types import REPAIR_TAG_PREFIX
from src.bt.types import StrategyConfig
from src.live.types import LiveSignal, SignalAction
from src.utils import parse_timestamp

#: Actions that carry an order decision (never emitted as ``flat``).
ACTIONABLE: frozenset[SignalAction] = frozenset({"long", "short", "close"})


@dataclass(frozen=True)
class ScreenProjection:
    """One screen run's rows plus the feed and book they must be read against.

    The feed (``state`` + ``base_iv``) is the one the screen ACTUALLY ran on, so
    a ref price can never come from the raw config's research base interval.
    """

    rows: tuple[ScreenRow, ...]
    state: BacktestState
    base_iv: str
    book: PortfolioState | None = None
    max_age_days: int | None = None


def live_signals(
    config_path: str,
    max_age_days: int | None = None,
    *,
    book: PortfolioState | None = None,
) -> tuple[LiveSignal, ...]:
    """Run the strategy-as-screen and project its actionable rows.

    Calls ``run_screen_from_strategy`` with ``max_age_days=None`` (all rows,
    including flat) and maps every actionable row to a ``LiveSignal`` priced at
    the symbol's last close of the base interval. ``long``/``short`` rows pass
    through; a ``flat`` row with a ``sig_ts`` becomes a ``close`` (see module
    docstring). The local age filter drops a stale posture. A row whose
    base-interval frame is missing/empty or whose last close is non-finite or
    ``<= 0`` is dropped. The row's executable fields (``qty``, ``stop_loss``,
    ``take_profit``, ``tag``) are carried through verbatim, so a strategy that
    sizes its own opens (``ctx.long(..., size=)``) keeps that sizing on the live
    path; ``position_id`` is not (see ``_to_live_signal``). ``book`` (the live
    book, when the caller has one) seeds the run so the strategy sees the lots
    it already holds (see module docstring). Pure mapping; the only I/O is the
    screen run.
    """
    config = load_strategy(config_path)
    screen = run_screen_from_strategy(
        ScreenRequest(
            config_path=config_path,
            max_age_days=None,
            initial_state=None if book is None else _seed_state(book, config),
        )
    )
    return project_signals(
        ScreenProjection(
            rows=screen.rows,
            state=screen.state,
            # The ref price must come from the feed the screen ACTUALLY ran on
            # (its resolved bars, i.e. ``exec_bars`` when declared), never the
            # raw config's research base interval.
            base_iv=screen.config.bars[0],
            book=book,
            max_age_days=max_age_days,
        )
    )


def project_signals(projection: ScreenProjection) -> tuple[LiveSignal, ...]:
    """Project one screen run's rows into actionable ``LiveSignal``s (pure).

    Repair rows are decided from the CURRENT live book (see module docstring);
    every other row passes the local age filter and is priced off the feed.
    """
    out: list[LiveSignal] = []
    for row in projection.rows:
        if row.tag.startswith(REPAIR_TAG_PREFIX):
            repair = _repair_signal(row, projection)
            if repair is not None:
                out.append(repair)
            continue
        if not _is_fresh(row, projection.max_age_days):
            continue
        action = _action_of(row)
        if action is None or action not in ACTIONABLE:
            continue
        price = _ref_price(projection.state, row.symbol, projection.base_iv)
        if price is None:
            continue
        out.append(_to_live_signal(row, action, price))
    return tuple(out)


def _repair_signal(row: ScreenRow, projection: ScreenProjection) -> LiveSignal | None:
    """A half-open repair row -> ``LiveSignal``; ``None`` drops it (fail closed).

    The repair is decided from the CURRENT live book, so it skips the age filter
    (a stale setup bar says nothing about a half-open book today). The held
    sibling must be in the book with usable prices on both legs; the quantity is
    the held notional over the live missing-leg price.
    """
    held_sym = row.tag.removeprefix(REPAIR_TAG_PREFIX)
    action = _action_of(row)
    if action is None:
        return None
    book = projection.book
    if book is None or not book.positions.get(held_sym):
        return None
    missing_price = _ref_price(projection.state, row.symbol, projection.base_iv)
    held_price = _ref_price(projection.state, held_sym, projection.base_iv)
    if missing_price is None or held_price is None:
        return None
    held_qty = sum(abs(lot.qty) for lot in book.positions[held_sym])
    qty = round(held_qty * held_price / missing_price, 4)
    if not math.isfinite(qty) or qty <= 0:
        return None
    return LiveSignal(
        symbol=row.symbol,
        action=action,
        score=row.score,
        reasons=row.signals,
        signal_ts=row.ts,
        price=missing_price,
        qty=qty,
        bar_ts=row.ts,
        stop_loss=row.stop_loss,
        take_profit=row.take_profit,
        tag=row.tag,
    )


def _seed_state(book: PortfolioState, config: StrategyConfig) -> BacktestState:
    """Engine state holding *book*'s lots, so the strategy sees its own posture.

    Built from the config's capital/window knobs and then given the book's
    portfolio outright: the lots, their entry prices and their cash ARE the
    book's, so no engine default leaks into what the strategy reads.
    """
    state = create_initial_backtest_state(
        symbols=list(config.symbols),
        initial_capital=config.initial_capital,
        start_timestamp=parse_timestamp(config.trading_start),
    )
    return replace(state, portfolio=book)


def _action_of(row: ScreenRow) -> SignalAction | None:
    """Live action for a row, or ``None`` to HOLD.

    ``long``/``short`` pass through, and the driver's explicit ``close`` action
    (a ``ctx.close`` signal, ``_side_of`` in the screen driver) maps to ``close``
    too. The older shape survives: a ``flat`` row with a ``sig_ts`` came from a
    close -> ``close``. A ``flat`` row with no ``sig_ts`` never signalled ->
    ``None`` (HOLD, drop).
    """
    if row.action in ("long", "short", "close"):
        return row.action
    if row.action == "flat" and row.sig_ts is not None:
        return "close"
    return None


def _is_fresh(row: ScreenRow, max_age_days: int | None) -> bool:
    """Local posture-age filter (the driver's is unusable — it drops flat rows).

    Drop when ``max_age_days > 0`` and the row's posture-setting bar trails its
    own data bar by more than ``max_age_days``. ``None`` or ``<= 0`` disables.
    """
    if max_age_days is None or max_age_days <= 0 or row.sig_ts is None:
        return True
    return (row.ts - row.sig_ts) <= pd.Timedelta(days=max_age_days)


def _ref_price(state: BacktestState, symbol: str, base_iv: str) -> float | None:
    """Last close of *symbol*'s base-interval frame, or ``None`` when unusable.

    ``None`` (missing frame, empty frame, non-finite or non-positive close)
    means the row has no tradable reference price and must be dropped — never
    emit a ``LiveSignal`` with ``price <= 0``.
    """
    frame = state.candles.get((symbol, base_iv))
    if frame is None or len(frame) == 0:
        return None
    price = float(frame["close"].iloc[-1])
    if not math.isfinite(price) or price <= 0:
        return None
    return price


def _to_live_signal(row: ScreenRow, action: SignalAction, price: float) -> LiveSignal:
    """Map an actionable ``ScreenRow`` + resolved action + ref price to a signal."""
    return LiveSignal(
        symbol=row.symbol,
        action=action,
        score=row.score,
        reasons=row.signals,
        signal_ts=row.sig_ts,
        price=price,
        qty=float(row.qty),
        bar_ts=row.ts,
        stop_loss=row.stop_loss,
        take_profit=row.take_profit,
        # ``position_id`` is deliberately NOT forwarded: a row's id lives in the
        # BACKTEST lot space (``symbol_ts_seq``), while live lots are keyed by
        # conid. Carrying it would make ``reconcile._close_intents`` match no lot
        # and turn every exit into a silent no-op. Absent, a close covers the
        # symbol's whole owned book, which is what the strategy asked for.
        tag=row.tag,
    )
