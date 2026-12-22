"""Tests for half-open two-leg surfaces: detection, report, and pipeline flow.

A surface (pair/book) is half-open when one leg opened and its sibling did not.
These tests pin three layers: the pure ``half_open_surfaces`` predicate over
order results, the ``CycleReport`` unsafe/``unsafe_outcomes`` contract, and the
pipeline end-to-end against a scripted adapter (rejected leg -> unsafe report;
next cycle emits only the repair leg, never a duplicate).
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from src.bt.state import ActionType, FillEvent, PortfolioState, Position
from src.data.db import get_connection
from src.live.book import BookOwnership
from src.live.identity import OrderOutcome
from src.live.pipeline import CycleInputs, CycleLedger, SignalSource, run_cycle
from src.live.pure import OrderResult, intent_to_signal
from src.live.report import CycleReport, half_open_surfaces, unsafe_outcomes
from src.live.result import Err, Ok, Result
from src.live.tests.ledgers import live_ledger
from src.live.types import (
    FeedError,
    LiveConfig,
    LiveSignal,
    OrderIntent,
    PortfolioSnapshot,
    SignalAction,
)

TS = cast("pd.Timestamp", pd.Timestamp("2024-06-03 15:00"))
SURFACE = "surface:UUP/DBA"
CFG = LiveConfig(
    strategy_type="momo_breadth_div",
    symbols=("UUP", "DBA"),
    initial_capital=100_000.0,
    strategy_params={},
    bars=("1d",),
    warmup="1y",
)


# --- pure predicate over order results --------------------------------------


def _intent(symbol: str, action: ActionType, tag: str) -> OrderIntent:
    return OrderIntent(
        symbol=symbol, action=action, qty=10.0, ref_price=100.0, reason="open", tag=tag
    )


def _result(
    intent: OrderIntent,
    outcome: OrderOutcome,
    *,
    ok: bool = True,
) -> OrderResult:
    return OrderResult(intent=intent, fill=None, ok=ok, outcome=outcome)


def test_surface_with_one_placed_and_one_rejected_leg_is_half_open() -> None:
    results = (
        _result(_intent("UUP", ActionType.long, SURFACE), OrderOutcome.PLACED),
        _result(
            _intent("DBA", ActionType.short, SURFACE),
            OrderOutcome.REJECTED,
            ok=False,
        ),
    )
    assert half_open_surfaces(results) == (SURFACE,)


def test_surface_with_both_legs_placed_is_whole() -> None:
    results = (
        _result(_intent("UUP", ActionType.long, SURFACE), OrderOutcome.PLACED),
        _result(_intent("DBA", ActionType.short, SURFACE), OrderOutcome.PLACED),
    )
    assert half_open_surfaces(results) == ()


def test_surface_groups_do_not_cross_match_and_untagged_opens_are_ignored() -> None:
    # One opened leg of a surface and one rejected leg of ANOTHER surface is not
    # a half-open pair; untagged opens are not grouped at all.
    results = (
        _result(
            _intent("UUP", ActionType.long, "surface:UUP/DBA"), OrderOutcome.PLACED
        ),
        _result(
            _intent("XLE", ActionType.short, "surface:XLE/XLB"),
            OrderOutcome.REJECTED,
            ok=False,
        ),
        _result(_intent("SPY", ActionType.long, ""), OrderOutcome.PLACED),
        _result(_intent("QQQ", ActionType.short, ""), OrderOutcome.REJECTED, ok=False),
    )
    assert half_open_surfaces(results) == ()


def test_pending_and_unprotected_legs_are_not_missing() -> None:
    placed = _result(_intent("UUP", ActionType.long, SURFACE), OrderOutcome.PLACED)
    for outcome in (OrderOutcome.PENDING, OrderOutcome.UNPROTECTED):
        leg = _result(_intent("DBA", ActionType.short, SURFACE), outcome)
        assert half_open_surfaces((placed, leg)) == ()


def test_failed_repair_is_named_and_successful_or_pending_repair_is_not() -> None:
    failed = _result(
        _intent("DBA", ActionType.short, "repair:UUP"),
        OrderOutcome.REJECTED,
        ok=False,
    )
    assert half_open_surfaces((failed,)) == ("repair:UUP->DBA",)

    for outcome in (OrderOutcome.PLACED, OrderOutcome.ADOPTED, OrderOutcome.PENDING):
        done = _result(_intent("DBA", ActionType.short, "repair:UUP"), outcome)
        assert half_open_surfaces((done,)) == ()


# --- CycleReport unsafe contract --------------------------------------------


def _empty_book() -> PortfolioState:
    return PortfolioState(
        cash=100_000.0,
        positions={},
        trades=(),
        equity_curve=(),
        initial_capital=100_000.0,
    )


def _report(
    results: tuple[OrderResult, ...] = (),
    half_open: tuple[str, ...] = (),
) -> CycleReport:
    return CycleReport(
        as_of=TS,
        signals=(),
        intents=(),
        results=results,
        portfolio_before=_empty_book(),
        half_open=half_open,
    )


def test_half_open_report_is_unsafe_and_named_by_unsafe_outcomes() -> None:
    report = _report(half_open=(SURFACE,))
    assert report.is_unsafe()
    assert unsafe_outcomes(report) == (f"half_open:{SURFACE}",)


def test_rejected_single_open_stays_safe_without_half_open() -> None:
    rejected = _result(
        _intent("UUP", ActionType.long, SURFACE), OrderOutcome.REJECTED, ok=False
    )
    report = _report(results=(rejected,))
    assert not report.is_unsafe()
    assert unsafe_outcomes(report) == ()


# --- pipeline against a scripted adapter -------------------------------------


def _lot(symbol: str, pid: str, qty: float, entry: float, side: ActionType) -> Position:
    return Position(
        symbol=symbol,
        qty=qty,
        entry_price=entry,
        entry_time=TS,
        stop_loss=None,
        take_profit=None,
        last_price=entry,
        type=side,
        position_id=pid,
    )


def _book(*lots: Position) -> PortfolioState:
    grouped: dict[str, tuple[Position, ...]] = {}
    for pos in lots:
        grouped[pos.symbol] = grouped.get(pos.symbol, ()) + (pos,)
    return PortfolioState(
        cash=100_000.0,
        positions=grouped,
        trades=(),
        equity_curve=(),
        initial_capital=100_000.0,
    )


def _candle_db(path: Path) -> None:
    con = get_connection(path)
    con.execute("CREATE TABLE candle (ticker TEXT, timestamp INTEGER)")
    for ticker in CFG.symbols:
        con.execute(
            "INSERT INTO candle VALUES (?,?)", (ticker, int(TS.timestamp() * 1000))
        )
    con.commit()
    con.close()


def _sig(symbol: str, action: SignalAction, tag: str, qty: float = 10.0) -> LiveSignal:
    return LiveSignal(
        symbol=symbol,
        action=action,
        score=1.0,
        reasons=(tag,),
        signal_ts=TS,
        price=100.0,
        qty=qty,
        bar_ts=TS,
        tag=tag,
    )


def _placed_result(intent: OrderIntent) -> OrderResult:
    """An ``ok`` PLACED result carrying a fill for *intent*."""
    fill = FillEvent(
        signal=intent_to_signal(intent, TS),
        filled_qty=intent.qty,
        executed_price=intent.ref_price,
        commission=0.0,
        slippage=0.0,
        timestamp=TS,
    )
    return OrderResult(
        intent=intent,
        fill=fill,
        ok=True,
        position_id=f"{intent.symbol}-1",
        outcome=OrderOutcome.PLACED,
    )


def _rejected_result(intent: OrderIntent) -> OrderResult:
    return OrderResult(
        intent=intent,
        fill=None,
        ok=False,
        message="rejected",
        outcome=OrderOutcome.REJECTED,
    )


def _source_fn(signals: tuple[LiveSignal, ...]) -> SignalSource:
    def _f(
        config_path: str,
        max_age_days: int | None = None,
        *,
        book: PortfolioState | None = None,
    ) -> tuple[LiveSignal, ...]:
        return signals

    return _f


class _ScriptedAdapter:
    """A minimal ``LiveAdapter`` double: scripted book, per-symbol rejects."""

    def __init__(
        self,
        book: PortfolioState,
        reject: frozenset[str] = frozenset(),
    ) -> None:
        self._book = book
        self._reject = reject
        self.placed: list[OrderIntent] = []
        self._scope = "S1"
        self._ownership = BookOwnership(kind="fold")

    @property
    def scope(self) -> str:
        return self._scope

    @property
    def ownership(self) -> BookOwnership:
        return self._ownership

    async def read_book(self) -> Ok[PortfolioSnapshot, FeedError]:
        return Ok(PortfolioSnapshot(self._book, TS))

    async def resync(self) -> Ok[tuple[OrderResult, ...], FeedError]:
        return Ok(())

    async def attest_protection(
        self, book: PortfolioState
    ) -> Ok[tuple[OrderResult, ...], FeedError]:
        return Ok(())

    async def place(
        self, book: PortfolioState, intent: OrderIntent
    ) -> Result[OrderResult, FeedError]:
        return Ok(self._settle(intent))

    async def place_cohort(
        self, book: PortfolioState, intents: tuple[OrderIntent, ...]
    ) -> Result[tuple[OrderResult, ...], FeedError]:
        self.placed.extend(intents)
        return Ok(tuple(self._settle(intent) for intent in intents))

    def _settle(self, intent: OrderIntent) -> OrderResult:
        if intent.symbol in self._reject:
            return _rejected_result(intent)
        return _placed_result(intent)

    async def cancel_order(self, order_id: str) -> Result[None, FeedError]:
        return Ok(None)

    async def close(self) -> Ok[None, FeedError]:
        return Ok(None)


class _ErrCohortAdapter(_ScriptedAdapter):
    """An adapter whose cohort placement fails at the cohort level (transport)."""

    async def place_cohort(
        self, book: PortfolioState, intents: tuple[OrderIntent, ...]
    ) -> Err[tuple[OrderResult, ...], FeedError]:
        self.placed.extend(intents)
        return Err(FeedError(kind="transport", message="cohort refused"))


async def _cycle(
    tmp_path: Path,
    ledger: CycleLedger,
    adapter: _ScriptedAdapter,
    signals: tuple[LiveSignal, ...],
) -> CycleReport:
    db = tmp_path / "c.sqlite"
    if not db.exists():
        _candle_db(db)
    return await run_cycle(
        CycleInputs(
            config=CFG,
            adapter=adapter,
            ledger=ledger,
            strategy_id="S1",
            scope="S1",
            config_path="x.json",
            now=TS,
            db_path=db,
            signal_source=_source_fn(signals),
        )
    )


@pytest.mark.asyncio
async def test_pipeline_rejects_one_leg_then_repairs_only_the_missing_leg(
    tmp_path: Path,
) -> None:
    ledger = live_ledger(tmp_path / "l.sqlite")
    surface_opens = (
        _sig("UUP", "long", SURFACE),
        _sig("DBA", "short", SURFACE),
    )
    rejected_adapter = _ScriptedAdapter(_book(), reject=frozenset({"DBA"}))

    first = await _cycle(tmp_path, ledger, rejected_adapter, surface_opens)

    assert first.half_open == (SURFACE,)
    assert first.is_unsafe()
    assert unsafe_outcomes(first) == (f"half_open:{SURFACE}",)
    assert [i.symbol for i in rejected_adapter.placed] == ["UUP", "DBA"]

    # The UUP leg landed: record it in the ledger so the next cycle's divergence
    # oracle agrees with the account book that now holds it.
    uup_result = next(r for r in first.results if r.intent.symbol == "UUP")
    ledger.record_results("S1", (uup_result,), TS)
    repair_adapter = _ScriptedAdapter(
        _book(_lot("UUP", "UUP-1", 10.0, 100.0, ActionType.long))
    )
    repair = _sig("DBA", "short", "repair:UUP", qty=8.0)

    second = await _cycle(tmp_path, ledger, repair_adapter, (repair,))

    assert [i.symbol for i in second.intents] == ["DBA"]
    assert [i.symbol for i in repair_adapter.placed] == ["DBA"]
    # The held sibling was never re-emitted or re-placed.
    all_placed = [i.symbol for i in rejected_adapter.placed + repair_adapter.placed]
    assert all_placed.count("UUP") == 1
    assert second.half_open == ()
    assert not second.is_unsafe()
    assert unsafe_outcomes(second) == ()


@pytest.mark.asyncio
async def test_pipeline_cohort_error_is_unsafe_then_repair_heals_without_duplicate(
    tmp_path: Path,
) -> None:
    ledger = live_ledger(tmp_path / "l.sqlite")
    surface_opens = (
        _sig("UUP", "long", SURFACE),
        _sig("DBA", "short", SURFACE),
    )
    failed_adapter = _ErrCohortAdapter(_book())

    first = await _cycle(tmp_path, ledger, failed_adapter, surface_opens)

    assert first.placement_error is not None
    assert first.is_unsafe()
    assert [i.symbol for i in failed_adapter.placed] == ["UUP", "DBA"]

    # Despite the cohort-level Err the UUP leg landed at the broker and seeded
    # the next cycle's book; book it in the ledger to match the account read.
    uup_fill = _placed_result(_intent("UUP", ActionType.long, SURFACE))
    ledger.record_results("S1", (uup_fill,), TS)
    repair_adapter = _ScriptedAdapter(
        _book(_lot("UUP", "UUP-1", 10.0, 100.0, ActionType.long))
    )
    repair = _sig("DBA", "short", "repair:UUP", qty=8.0)

    second = await _cycle(tmp_path, ledger, repair_adapter, (repair,))

    assert [i.symbol for i in second.intents] == ["DBA"]
    assert [i.symbol for i in repair_adapter.placed] == ["DBA"]
    assert second.half_open == ()
    assert not second.is_unsafe()
