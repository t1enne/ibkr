"""Shared stand-ins for the cycle suites: one ``FakeAdapter`` and one book builder."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast

import pandas as pd

from src.bt.state import ActionType, FillEvent, PortfolioState, Position
from src.live.book import BookOwnership
from src.live.pipeline import SignalSource
from src.live.pure import OrderResult, intent_to_signal
from src.live.result import Err, Ok, Result
from src.live.types import (
    FeedError,
    LiveSignal,
    OrderIntent,
    PortfolioSnapshot,
    SignalAction,
)

TS: pd.Timestamp = cast("pd.Timestamp", pd.Timestamp("2024-06-03 15:00"))

FetchResult = Ok[PortfolioSnapshot, FeedError] | Err[PortfolioSnapshot, FeedError]
PlaceResult = Ok[OrderResult, FeedError] | Err[OrderResult, FeedError]
CohortResult = (
    Ok[tuple[OrderResult, ...], FeedError] | Err[tuple[OrderResult, ...], FeedError]
)


def book(*lots: Position, cash: float = 100_000.0) -> PortfolioState:
    """A flat book holding *lots*, grouped by symbol, at *cash*."""
    grouped: dict[str, tuple[Position, ...]] = {}
    for pos in lots:
        grouped[pos.symbol] = grouped.get(pos.symbol, ()) + (pos,)
    return PortfolioState(
        cash=cash,
        positions=grouped,
        trades=(),
        equity_curve=(),
        initial_capital=cash,
    )


def lot(pid: str, symbol: str = "AAPL") -> Position:
    """One long lot at 10 @ 100 carrying the lot id *pid*."""
    return Position(
        symbol=symbol,
        qty=10.0,
        entry_price=100.0,
        entry_time=TS,
        stop_loss=None,
        take_profit=None,
        last_price=100.0,
        type=ActionType.long,
        position_id=pid,
    )


def placed_result(intent: OrderIntent, pid: str | None = None) -> OrderResult:
    """An ``ok`` PLACED result whose fill is the intent's own size and price."""
    fill = FillEvent(
        signal=intent_to_signal(intent, TS),
        filled_qty=intent.qty,
        executed_price=intent.ref_price,
        commission=0.0,
        slippage=0.0,
        timestamp=TS,
    )
    return OrderResult(intent=intent, fill=fill, ok=True, position_id=pid)


def lot_id_of(intent: OrderIntent) -> str | None:
    """The lot id a fake open mints (``L1``); a close answers its own target."""
    return intent.position_id if intent.action is ActionType.close else "L1"


@dataclass(frozen=True)
class FakeOptions:
    """The FakeAdapter knob set (defaults are the fold replay double)."""

    ownership: BookOwnership = field(default_factory=lambda: BookOwnership(kind="fold"))
    reject: frozenset[str] = frozenset()
    scope: str = "S1"
    pid_of: Callable[[OrderIntent], str | None] = lot_id_of


_FAKE_OPTIONS = FakeOptions()


class FakeAdapter:
    """A ``LiveAdapter`` double: scripted book, recorded placements, no real edge."""

    def __init__(
        self,
        book: PortfolioState,
        options: FakeOptions = _FAKE_OPTIONS,
    ) -> None:
        self._book = book
        self.ownership = options.ownership
        self.scope = options.scope
        self.seeded: PortfolioState | None = None
        self.placed: list[OrderIntent] = []
        self.resynced = 0
        self.attested = 0
        self.events: list[str] = []
        self._reject = options.reject
        self._pid_of = options.pid_of

    async def read_book(self) -> FetchResult:
        return Ok(PortfolioSnapshot(self._book, TS))

    async def resync(self) -> Result[tuple[OrderResult, ...], FeedError]:
        self.resynced += 1
        self.events.append("resync")
        return Ok(())

    async def attest_protection(
        self, book: PortfolioState
    ) -> Result[tuple[OrderResult, ...], FeedError]:
        self.attested += 1
        self.events.append("attest")
        return Ok(())

    async def place(self, book: PortfolioState, intent: OrderIntent) -> PlaceResult:
        self.events.append("place")
        self.seeded = book
        self.placed.append(intent)
        if intent.symbol in self._reject:
            return Ok(OrderResult(intent=intent, fill=None, ok=False, message="no"))
        return Ok(placed_result(intent, self._pid_of(intent)))

    async def place_cohort(
        self, book: PortfolioState, intents: tuple[OrderIntent, ...]
    ) -> CohortResult:
        results: list[OrderResult] = []
        for intent in intents:
            placed = await self.place(book, intent)
            assert isinstance(placed, Ok)
            results.append(placed.value)
        return Ok(tuple(results))

    async def cancel_order(self, order_id: str) -> Result[None, FeedError]:
        self.events.append("cancel_order")
        return Ok(None)

    async def close(self) -> Ok[None, FeedError]:
        return Ok(None)


def signal_source(
    acts: tuple[tuple[SignalAction, float], ...], ts: pd.Timestamp = TS
) -> SignalSource:
    """A ``SignalSource`` yielding one AAPL signal per ``(action, qty)`` pair."""

    def _f(
        config_path: str,
        max_age_days: int | None = None,
        *,
        book: PortfolioState | None = None,
    ) -> tuple[LiveSignal, ...]:
        _ = config_path, max_age_days, book
        return tuple(
            LiveSignal(
                symbol="AAPL",
                action=action,
                score=1.0,
                reasons=(),
                signal_ts=ts,
                price=100.0,
                qty=qty,
            )
            for action, qty in acts
        )

    return _f


class ErrCohortFake(FakeAdapter):
    """An adapter whose cohort placement fails at the cohort level (a port-level Err)."""

    async def place_cohort(
        self, book: PortfolioState, intents: tuple[OrderIntent, ...]
    ) -> Err[tuple[OrderResult, ...], FeedError]:
        self.placed.extend(intents)
        return Err(FeedError(kind="transport", message="cohort refused"))
