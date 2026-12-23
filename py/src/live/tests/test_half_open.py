"""Tests for half-open two-leg surfaces: detection, report, and pipeline flow.
A surface (pair/book) is half-open when one leg opened and its sibling did not."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from src.bt.state import ActionType, PortfolioState
from src.data.db import get_connection
from src.live.identity import OrderOutcome
from src.live.pipeline import CycleInputs, CycleLedger, SignalSource, run_cycle
from src.live.pure import OrderResult
from src.live.report import CycleReport, half_open_surfaces, unsafe_outcomes
from src.live.tests.env import live_config
from src.live.tests.fakes import (
    TS,
    ErrCohortFake,
    FakeAdapter,
    FakeOptions,
    book,
    lot,
    placed_result,
)
from src.live.tests.ledgers import live_ledger
from src.live.types import LiveSignal, OrderIntent, SignalAction

SURFACE = "surface:UUP/DBA"
CFG = live_config(strategy_type="momo_breadth_div", symbols=("UUP", "DBA"))
_OPTS = FakeOptions()


def _side_pid(intent: OrderIntent) -> str | None:
    """A per-symbol lot id, so a two-leg surface books one lot per symbol."""
    return (
        intent.position_id
        if intent.action is ActionType.close
        else f"{intent.symbol}-1"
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


def _report(
    results: tuple[OrderResult, ...] = (),
    half_open: tuple[str, ...] = (),
) -> CycleReport:
    return CycleReport(
        as_of=TS,
        signals=(),
        intents=(),
        results=results,
        portfolio_before=book(),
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


def _sig(symbol: str, action: SignalAction, tag: str) -> LiveSignal:
    return LiveSignal(
        symbol=symbol,
        action=action,
        score=1.0,
        reasons=(tag,),
        signal_ts=TS,
        price=100.0,
        qty=10.0,
        bar_ts=TS,
        tag=tag,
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


@dataclass(frozen=True)
class _CycleSpec:
    """One scripted cycle's fixed inputs: its temp dir, ledger and adapter."""

    root: Path
    ledger: CycleLedger
    adapter: FakeAdapter
    signals: tuple[LiveSignal, ...]


def _candle_db(path: Path) -> None:
    """A one-row-per-symbol candle file for the surface's two legs."""
    con = get_connection(path)
    con.execute("CREATE TABLE candle (ticker TEXT, timestamp INTEGER)")
    for ticker in CFG.symbols:
        con.execute(
            "INSERT INTO candle VALUES (?,?)", (ticker, int(TS.timestamp() * 1000))
        )
    con.commit()
    con.close()


async def _cycle(spec: _CycleSpec) -> CycleReport:
    db = spec.root / "c.sqlite"
    if not db.exists():
        _candle_db(db)
    return await run_cycle(
        CycleInputs(
            config=CFG,
            adapter=spec.adapter,
            ledger=spec.ledger,
            strategy_id="S1",
            scope="S1",
            config_path="x.json",
            now=TS,
            db_path=db,
            signal_source=_source_fn(spec.signals),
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
    rejected = FakeAdapter(
        book(), replace(_OPTS, reject=frozenset({"DBA"}), pid_of=_side_pid)
    )

    first = await _cycle(_CycleSpec(tmp_path, ledger, rejected, surface_opens))

    assert first.half_open == (SURFACE,)
    assert first.is_unsafe()
    assert unsafe_outcomes(first) == (f"half_open:{SURFACE}",)
    assert [i.symbol for i in rejected.placed] == ["UUP", "DBA"]

    # The UUP leg landed: record it in the ledger so the next cycle's divergence
    # oracle agrees with the account book that now holds it.
    uup_result = next(r for r in first.results if r.intent.symbol == "UUP")
    ledger.record_results("S1", (uup_result,), TS)
    repair_adapter = FakeAdapter(
        book(lot("UUP-1", "UUP")), replace(_OPTS, pid_of=_side_pid)
    )
    repair = replace(_sig("DBA", "short", "repair:UUP"), qty=8.0)

    second = await _cycle(_CycleSpec(tmp_path, ledger, repair_adapter, (repair,)))

    assert [i.symbol for i in second.intents] == ["DBA"]
    assert [i.symbol for i in repair_adapter.placed] == ["DBA"]
    # The held sibling was never re-emitted or re-placed.
    all_placed = [i.symbol for i in rejected.placed + repair_adapter.placed]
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
    failed = ErrCohortFake(book(), replace(_OPTS, pid_of=_side_pid))

    first = await _cycle(_CycleSpec(tmp_path, ledger, failed, surface_opens))

    assert first.placement_error is not None
    assert first.is_unsafe()
    assert [i.symbol for i in failed.placed] == ["UUP", "DBA"]

    # Despite the cohort-level Err the UUP leg landed at the broker and seeded
    # the next cycle's book; book it in the ledger to match the account read.
    uup_fill = placed_result(_intent("UUP", ActionType.long, SURFACE), "UUP-1")
    ledger.record_results("S1", (uup_fill,), TS)
    repair_adapter = FakeAdapter(
        book(lot("UUP-1", "UUP")), replace(_OPTS, pid_of=_side_pid)
    )
    repair = replace(_sig("DBA", "short", "repair:UUP"), qty=8.0)

    second = await _cycle(_CycleSpec(tmp_path, ledger, repair_adapter, (repair,)))

    assert [i.symbol for i in second.intents] == ["DBA"]
    assert [i.symbol for i in repair_adapter.placed] == ["DBA"]
    assert second.half_open == ()
    assert not second.is_unsafe()
