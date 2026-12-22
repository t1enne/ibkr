"""Pure sim execution helpers — intent → signal → cohort settlement.

No I/O, no held state, no routing. :func:`sim_place_cohort` prices each intent
through the injected ``SimExchange`` (per-order, as real routing is) and settles
the whole cohort ONCE through the exchange's ``settle_cohort`` — the SAME atomic
primitive the backtest uses — so an over-subscribed multi-open cycle SCALES by one
shared cash factor exactly as a backtest cohort does. The stateless sim adapter
(``src.live.adapters.sim.adapter``) calls it and lets the ledger record the
results; failure is a value (``OrderResult.ok``/``Result``), never an exception
that kills the cycle.

``trade_signal``/``intent_to_signal``/``ref_candle`` are shared with the IBKR
edge and ``reconcile``'s synthetic sizing probes, so the signal shape and the
ref-price bar are defined once for every caller.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

import pandas as pd

from src.bt.exchange import SimExchange  # noqa: F401  # re-exported: the cohort frame names it
from src.bt.portfolio.pure import FillRejection, SettlementOptions, next_position_id
from src.bt.state import (
    ActionType,
    Candle,
    FillEvent,
    PortfolioState,
    Position,
    TradeSignal,
)
from src.live.identity import OrderOutcome
from src.live.rounding import round2
from src.live.types import LiveSignal, OrderIntent, PortfolioView, SignalSpec, SimCohort


@dataclass(frozen=True)
class OrderResult:
    """The outcome of one placement: the fill (when it landed) or why it didn't."""

    intent: OrderIntent
    fill: FillEvent | None  # None when rejected (simulated or broker)
    ok: bool
    message: str = ""
    position_id: str | None = None  # book lot handle: the opened lot, or the closed lot
    #: How this order was dispositioned. ``ADOPTED`` = an already-working order
    #: was seen and not re-sent; the rest mirror the outcome vocabulary.
    outcome: OrderOutcome = OrderOutcome.PLACED
    #: The ``FeedError.kind`` behind a failed result (``None`` for an ``ok`` one),
    #: so the CLI can render the machine-readable failure alongside the outcome.
    error_kind: str | None = None
    #: Shares this order actually filled, when the edge knows it (``None`` when it
    #: does not). Reported as a shortfall against ``intent.qty``: the posture model
    #: diffs sides, not sizes, so a partial entry is never topped up and the
    #: shortfall is the only trace of it.
    filled_qty: float | None = None


def trade_signal(spec: SignalSpec) -> TradeSignal:
    """The ONE probe-``TradeSignal`` factory for the live execution path.

    ``fill_at_next_open=False`` so ``execute_signal`` prices at ``spec.price``
    rather than a next-open tick. Shared by ``intent_to_signal`` (a real order)
    and reconcile's synthetic sizing probes, so the signal shape is defined once.
    """
    return TradeSignal(
        action=spec.action,
        symbol=spec.symbol,
        timestamp=spec.ts,
        price=spec.price,
        qty=spec.qty,
        reason=spec.reason,
        position_id=spec.position_id,
        stop_loss=spec.stop_loss,
        take_profit=spec.take_profit,
        tag=spec.tag,
        position_side=spec.position_side,
        fill_at_next_open=False,
    )


def position_side_of(
    portfolio: PortfolioView | None, intent: OrderIntent
) -> ActionType | None:
    """The side of the lot a close targets, read from the book by ``position_id``.

    ``execute_signal`` needs the position's side to lean friction the right way
    (a long closes by selling, a short by buying to cover) and an ``OrderIntent``
    carries only the lot id. ``None`` for a non-close, an unset id, or a book
    holding no such lot — the broker reports those separately (``_close_error``),
    so this never invents a side it cannot prove.
    """
    if portfolio is None or intent.action is not ActionType.close:
        return None
    pid = intent.position_id
    if not pid:
        return None
    return next(
        (
            pos.type
            for pos in portfolio.positions.get(intent.symbol, ())
            if pos.position_id == pid
        ),
        None,
    )


def intent_to_signal(
    intent: OrderIntent, ts: pd.Timestamp, portfolio: PortfolioView | None = None
) -> TradeSignal:
    """Pure: ``OrderIntent`` → ``TradeSignal`` for the shared execution path.

    A close intent carries ``position_id``, which ``_close_position`` requires;
    passing the pre-cycle book resolves that lot's side (``position_side_of``) so
    the close's friction leans against the position rather than defaulting to a
    sell. Opens ignore the book.
    """
    return trade_signal(
        SignalSpec(
            symbol=intent.symbol,
            action=intent.action,
            price=intent.ref_price,
            qty=intent.qty,
            ts=ts,
            reason=intent.reason,
            position_id=intent.position_id,
            stop_loss=intent.stop_loss,
            take_profit=intent.take_profit,
            tag=intent.tag,
            position_side=position_side_of(portfolio, intent),
        )
    )


def ref_candle(price: float, symbol: str, ts: pd.Timestamp) -> Candle:
    """The synthetic ref-price bar a live fill prices against (all OHLCV = ref)."""
    return Candle(
        timestamp=ts,
        symbol=symbol,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=0.0,
        interval=None,
    )


def _open_ranks(
    intents: tuple[OrderIntent, ...], open_indexes: tuple[int, ...]
) -> dict[int, int]:
    """Map each open intent to its application index among the cohort's opens.

    ``apply_fills`` settles its (long/short) opens sorted by ``signal.symbol``
    (stable), so open ``j`` in that sorted order mints its ``position_id`` from
    seq ``base + j`` where ``base`` is the pre-cohort trade count (see
    ``next_position_id``). Reproducing that index here lets the broker report
    the EXACT id settlement minted, so the ledger owns a truly reachable lot.
    """
    sorted_by_symbol = sorted(
        range(len(open_indexes)), key=lambda j: intents[open_indexes[j]].symbol
    )
    return {open_indexes[j]: k for k, j in enumerate(sorted_by_symbol)}


def _close_error(portfolio: PortfolioState, intent: OrderIntent) -> str | None:
    """Why a close cannot apply, mirroring ``_close_position``'s two guards.

    A missing ``position_id``, or an id that matches no lot on a non-empty
    symbol, raises inside ``_close_position`` and would abort the whole cohort;
    pre-checking keeps one bad close a failed order, not a dead cycle. An empty
    symbol is a legal no-op close (``_close_position`` returns unchanged).
    """
    pid = intent.position_id
    if not pid:
        return (
            f"_close_position requires position_id on TradeSignal. "
            f"Signal for {intent.symbol} has no position_id set."
        )
    lots = portfolio.positions.get(intent.symbol)
    if not lots:
        return None
    if pid not in {p.position_id for p in lots}:
        return (
            f"Position {pid} not found for symbol {intent.symbol}. "
            f"Available: {[p.position_id for p in lots]}"
        )
    return None


def _rejection_message(rejection: FillRejection) -> str:
    """A rejected-open message built from the shared ``FillRejection`` record."""
    return (
        f"open rejected: needs {rejection.cash_used} cash, "
        f"have {rejection.available_cash}"
    )


def _named_lot(
    portfolio: PortfolioState, symbol: str, position_id: str
) -> Position | None:
    """The settled lot with *position_id* on *symbol* (the applied open), if any."""
    return next(
        (
            p
            for p in portfolio.positions.get(symbol, ())
            if p.position_id == position_id
        ),
        None,
    )


@dataclass(frozen=True)
class _CohortSettlement:
    """The settled cohort's state, gathered so per-order results need one frame.

    Built once in :func:`sim_place_cohort` after ``settle_cohort`` and read by
    :func:`_result` for every order; a frozen frame keeps that hand-off at three
    parameters instead of ten positional scalars.
    """

    book: PortfolioState
    ts: pd.Timestamp
    fills: Mapping[int, FillEvent]
    rejected: Mapping[int, str]
    exhausted: Mapping[str, FillRejection]
    open_base: int
    open_rank: Mapping[int, int]
    log: Callable[[str], None]


def sim_place_cohort(
    portfolio: PortfolioState,
    intents: tuple[OrderIntent, ...],
    cohort: SimCohort,
) -> tuple[PortfolioState, tuple[OrderResult, ...]]:
    """Pure-ish: price each intent, settle the cohort, return the book AND results.

    The ONE sim execution path. Pricing is per-order via ``execute_signal`` (real
    routing is per-order) while the book settles ONCE through the exchange's
    ``settle_cohort`` — the SAME atomic primitive the backtest uses — so an
    over-subscribed multi-open cycle SCALES by one shared cash factor rather than
    rejecting the tail, and the settled book equals the backtest's on the same
    fills. ``FillRejection``s from genuine exhaustion are surfaced per-order; one
    bad close is a failed order, never a dead cohort.
    """
    if not intents:
        return portfolio, ()
    at = cohort.ts if cohort.ts is not None else pd.Timestamp.now()
    rejected: dict[int, str] = {}
    fills: dict[int, FillEvent] = {}
    for i, intent in enumerate(intents):
        if intent.action is ActionType.close:
            error = _close_error(portfolio, intent)
            if error is not None:
                rejected[i] = error
                continue
        fills[i] = cohort.exchange.execute_signal(
            intent_to_signal(intent, at, portfolio),
            ref_candle(intent.ref_price, intent.symbol, at),
            cohort.params,
        )
    # The pre-cohort trade count is the ``base`` the next open's position_id
    # seq builds from (``next_position_id``); opens settle sorted by symbol.
    open_base = len(portfolio.trades)
    open_rank = _open_ranks(
        intents,
        tuple(
            i
            for i, intent in enumerate(intents)
            if intent.action in (ActionType.long, ActionType.short)
        ),
    )
    settled, rejections, _scales = cohort.exchange.settle_cohort(
        portfolio,
        tuple(fills[i] for i in sorted(fills)),
        SettlementOptions(commission_model=cohort.params.commission_model),
    )
    settlement = _CohortSettlement(
        book=settled,
        ts=at,
        fills=fills,
        rejected=rejected,
        exhausted={r.symbol: r for r in rejections},
        open_base=open_base,
        open_rank=open_rank,
        log=cohort.log,
    )
    results = tuple(_result(settlement, intent, i) for i, intent in enumerate(intents))
    return settled, results


def _result(
    settlement: _CohortSettlement, intent: OrderIntent, index: int
) -> OrderResult:
    """Per-order outcome after the cohort settled (scaled qty for applied opens)."""
    if index in settlement.rejected:
        return OrderResult(
            intent=intent,
            fill=None,
            ok=False,
            message=settlement.rejected[index],
            outcome=OrderOutcome.REJECTED,
            filled_qty=0.0,
        )
    routed = settlement.fills[index]
    if intent.action is ActionType.close:
        fill, position_id = routed, intent.position_id
    else:
        failure = settlement.exhausted.get(intent.symbol)
        if failure is not None:
            return OrderResult(
                intent=intent,
                fill=None,
                ok=False,
                message=_rejection_message(failure),
                outcome=OrderOutcome.REJECTED,
                filled_qty=0.0,
            )
        position_id = next_position_id(
            intent.symbol,
            settlement.ts,
            settlement.open_base + settlement.open_rank[index],
        )
        lot = _named_lot(settlement.book, intent.symbol, position_id)
        # The cohort's shared scale only moves qty (SL/TP/price untouched), so
        # report the SETTLED qty, not the pre-scale request.
        qty = lot.qty if lot is not None else routed.signal.qty
        fill = replace(routed, filled_qty=qty, signal=replace(routed.signal, qty=qty))
    message = (
        f"{intent.action.value} {intent.symbol} qty={round2(fill.signal.qty):g} "
        f"@ {round2(fill.executed_price):g}"
    )
    settlement.log(message)
    return OrderResult(
        intent=intent,
        fill=fill,
        ok=True,
        message=message,
        position_id=position_id,
        filled_qty=fill.filled_qty,
    )


def manual_close_signals(
    book: PortfolioView,
    owned: frozenset[str] | None,
    *,
    symbol: str | None = None,
) -> tuple[LiveSignal, ...]:
    """Synthetic ``close`` signals for every owned open lot (pure).

    The manual-ops core: ``live close``/``live flatten`` inject these as the
    cycle's ``SignalSource``, so a manual close runs the IDENTICAL pipeline
    tail (reconcile → cohort → persist under lease) as a strategy-signalled
    close — no second placement path. ``owned=None`` means every lot (the
    reconcile ``owned`` convention); otherwise only lots whose ``position_id``
    the scope's fill fold owns. ``symbol`` scopes to one symbol. Each lot gets
    its own signal targeted by ``position_id``; flat/zero lots are skipped.
    """
    signals: list[LiveSignal] = []
    for lots in book.positions.values():
        for lot in lots:
            if lot.qty == 0 or (symbol is not None and lot.symbol != symbol):
                continue
            if owned is not None and lot.position_id not in owned:
                continue
            signals.append(
                LiveSignal(
                    symbol=lot.symbol,
                    action="close",
                    score=0.0,
                    reasons=("manual close",),
                    signal_ts=None,
                    price=lot.last_price or lot.entry_price,
                    qty=abs(lot.qty),
                    position_id=lot.position_id or None,
                    tag="manual",
                )
            )
    return tuple(signals)
