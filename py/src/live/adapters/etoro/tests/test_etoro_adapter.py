"""P1 etoro read path: captured-fixture mapping, resolver, dispatch, attest.

Pinned behaviours (spec §E P1, live-critical categories only): a captured
flat portfolio reads as a funded empty book; non-empty hand-built
``positions[]`` fails closed in ``read_book`` (Q3 gate) while
``parse_position`` pins only the ``etoro:``-pid namespacing identity
invariant; a 401 is an auth ``Err``; the resolver is
read-only and fails closed on unproven metadata tradability; placement
methods refuse under dry-run with ZERO POSTs (P2 placement exercised in
``test_etoro_placement.py``); attest agrees/disagrees on attached SL/TP
and never consults the resolver (pid-only).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from httpx import Response

from src.bt.state import ActionType, PortfolioState, Position
from src.live.adapters.etoro.adapter import (
    EtoroAdapter,
    EtoroClient,
    build_etoro_adapter,
    parse_position,
)
from src.live.adapters.etoro.tests.conftest import (
    BASE,
    CFG,
    FIXTURES,
    RecordingRouter,
    broker_rows,
    fixture_body,
    seed_broker_row,
    seed_symbol_row,
    serve_portfolio,
    serve_search_and_instruments,
)
from src.live.result import Err, Ok
from src.live.tests.ledgers import live_ledger
from src.live.types import OrderIntent

pytestmark = pytest.mark.asyncio


def _adapter(
    tmp_path: Path,
    data_db: Path,
    client: EtoroClient | None = None,
    *,
    dry_run: bool = True,
) -> EtoroAdapter:
    """An etoro adapter over temp ledger/data DBs (demo client, fake keys)."""
    return build_etoro_adapter(
        CFG,
        "etoro_momo_breadth_div_us",
        live_ledger(tmp_path / "ledger.sqlite"),
        dry_run,
        lambda _msg: None,
        client=client or EtoroClient(public_key="PUB", user_key="USR"),
        data_db_path=data_db,
    )


def _armed_book() -> PortfolioState:
    """Hand-built armed book for attest pins (read_book refuses non-flat)."""
    lot = Position(
        symbol="SPY",
        qty=1.5,
        entry_price=500.0,
        entry_time=pd.Timestamp.now(tz="UTC"),
        stop_loss=490.0,
        take_profit=520.0,
        last_price=500.0,
        type=ActionType.long,
        position_id="etoro:910000001",
    )
    return PortfolioState(
        cash=1.0,
        positions={"SPY": (lot,)},
        trades=(),
        equity_curve=(),
        initial_capital=100_000.0,
    )


async def test_captured_flat_portfolio_reads_as_empty_book(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """The P0 capture: credit cash, no lots, sim-shape owns_book=True."""
    serve_portfolio(router)
    adapter = _adapter(tmp_path, data_db)
    snap = await adapter.read_book()
    assert isinstance(snap, Ok)
    doc = json.loads((FIXTURES / "portfolio_demo.json").read_text())
    assert adapter.owns_book is True
    assert snap.value.portfolio.cash == doc["body"]["clientPortfolio"]["credit"]
    assert snap.value.portfolio.positions == {}
    assert router.posts == []


async def test_parse_position_pid_namespacing_invariant() -> None:
    """Identity invariant ONLY: dual-cased pids namespace ``etoro:<pid>``.

    Hand-built fixture qty/sign/isBuy/SLTP semantics are NOT proven truth
    (Q3) — no assertion here treats them as such; ``read_book`` refuses
    non-empty positions entirely (next test). Ticker identity comes from
    the injected reverse map; unknown instruments fall back ``ETORO#<id>``.
    """
    reverse = {"3000": "SPY"}
    spy = parse_position(
        {
            "positionID": 910000001,
            "instrumentID": 3000,
            "isBuy": True,
            "units": 1.5,
            "openRate": 500.0,
            "stopLossRate": 490.0,
            "takeProfitRate": 520.0,
        },
        reverse,
    )
    assert spy.position_id == "etoro:910000001"
    assert spy.ticker == "SPY"
    unknown = parse_position(
        {
            "positionId": 910000002,
            "instrumentId": 999001,
            "IsBuy": False,
            "units": 2.0,
            "openRate": 10.0,
        },
        reverse,
    )
    assert unknown.position_id == "etoro:910000002"
    assert unknown.ticker == "ETORO#999001"


async def test_read_book_nonempty_positions_fails_closed_q3(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """Q3 gate: hand-built non-flat shape => whole-book Err, never mis-mapped."""
    seed_broker_row(data_db, "etoro", "SPY", "3000")
    seed_broker_row(data_db, "etoro", "QQQ", "3006")
    serve_portfolio(router, "portfolio_with_positions.json")
    result = await _adapter(tmp_path, data_db).read_book()
    assert isinstance(result, Err)
    assert "Q3" in result.error.message
    assert "unproven" in result.error.message
    assert router.posts == []


async def test_auth_failure_is_err_not_snapshot(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """The captured 401 body maps to Err(auth); nothing is invented past it."""
    status, body = fixture_body("error_auth.json")
    router.get(f"{BASE}/trading/info/demo/portfolio").mock(
        return_value=Response(status, json=body)
    )
    result = await _adapter(tmp_path, data_db).read_book()
    assert isinstance(result, Err)
    assert result.error.kind == "auth"
    assert router.posts == []


async def test_attest_agrees_then_disagrees_on_attached_rates(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """Agreement is silent; a moved stop is UNPROTECTED; a dead read too."""
    seed_broker_row(data_db, "etoro", "SPY", "3000")
    seed_broker_row(data_db, "etoro", "QQQ", "3006")
    serve_portfolio(router, "portfolio_with_positions.json")
    adapter = _adapter(tmp_path, data_db)
    book = _armed_book()
    assert await adapter.attest_protection(book) == Ok(())
    (lot,) = book.positions["SPY"]
    moved = PortfolioState(
        cash=book.cash,
        positions={
            "SPY": (
                Position(
                    symbol=lot.symbol,
                    qty=lot.qty,
                    entry_price=lot.entry_price,
                    entry_time=lot.entry_time,
                    stop_loss=1.0,
                    take_profit=lot.take_profit,
                    last_price=lot.last_price,
                    type=lot.type,
                    position_id=lot.position_id,
                ),
            )
        },
        trades=(),
        equity_curve=(),
        initial_capital=100_000.0,
    )
    rows = await adapter.attest_protection(moved)
    assert isinstance(rows, Ok)
    assert [row.outcome.value for row in rows.value] == ["unprotected"]


async def test_attest_failed_read_reports_every_armed_target(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """A 500 portfolio read mid-attest: armed lots are naked, never clean."""
    seed_broker_row(data_db, "etoro", "SPY", "3000")
    seed_broker_row(data_db, "etoro", "QQQ", "3006")
    serve_portfolio(router, "portfolio_with_positions.json")
    adapter = _adapter(tmp_path, data_db)
    book = _armed_book()
    router.get(f"{BASE}/trading/info/demo/portfolio").mock(return_value=Response(500))
    rows = await adapter.attest_protection(book)
    assert isinstance(rows, Ok)
    assert rows.value, "failed read must not attest clean"
    assert all(row.error_kind == "unprotected" for row in rows.value)
    assert router.posts == []


async def test_placement_methods_refuse_with_zero_posts(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """Dry-run placement (P1-era pin): place/cohort/cancel Err(rejected), 0 POSTs."""
    serve_portfolio(router)
    adapter = _adapter(tmp_path, data_db)
    book = PortfolioState(
        cash=1.0, positions={}, trades=(), equity_curve=(), initial_capital=1.0
    )
    intent = OrderIntent(
        symbol="SPY", action=ActionType.long, qty=1.0, ref_price=1.0, reason="x"
    )
    for result in (
        await adapter.place(book, intent),
        await adapter.place_cohort(book, (intent,)),
    ):
        assert isinstance(result, Err)
        assert result.error.kind == "rejected"
    cancelled = await adapter.cancel_order("etoro:1")
    assert isinstance(cancelled, Err)
    assert router.posts == []


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry", "non-dry"])
async def test_resolver_unproven_tradability_fails_closed_zero_writes(
    tmp_path: Path, data_db: Path, router: RecordingRouter, dry_run: bool
) -> None:
    """Candidate + search agree, but P0 metadata proves no tradability (Q5).

    Err(rejected), and the data DB contents are identical afterwards in
    BOTH dry and non-dry modes: the resolver never writes (§E gate).
    """
    seed_broker_row(data_db, "etoro", "SPY", "3000")
    serve_search_and_instruments(router)
    before = broker_rows(data_db)
    result = await _adapter(tmp_path, data_db, dry_run=dry_run).resolve_ticker("SPY")
    assert isinstance(result, Err)
    assert result.error.kind == "rejected"
    assert "tradability unproven" in result.error.message
    assert broker_rows(data_db) == before
    assert router.posts == []


async def test_resolver_miss_and_id_mismatch_refuse(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """No candidate row, and a stale/wrong stored id, both refuse the open."""
    serve_search_and_instruments(router)
    adapter = _adapter(tmp_path, data_db)
    missing = await adapter.resolve_ticker("SPY")
    assert isinstance(missing, Err) and missing.error.kind == "rejected"
    seed_broker_row(data_db, "etoro", "SPY", "999")
    mismatched = await adapter.resolve_ticker("SPY")
    assert isinstance(mismatched, Err) and mismatched.error.kind == "rejected"
    assert router.posts == []


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry", "non-dry"])
async def test_read_and_attest_write_nothing_to_data_db(
    tmp_path: Path, data_db: Path, router: RecordingRouter, dry_run: bool
) -> None:
    """Contents contract (§E): read_book + attest write nothing, dry or not.

    Non-flat fixture: read_book Errs (Q3 gate) — still zero writes.
    """
    seed_broker_row(data_db, "etoro", "SPY", "3000")
    seed_broker_row(data_db, "etoro", "QQQ", "3006")
    seed_symbol_row(data_db, "SPY")
    serve_portfolio(router, "portfolio_with_positions.json")
    before = broker_rows(data_db)
    adapter = _adapter(tmp_path, data_db, dry_run=dry_run)
    result = await adapter.read_book()
    assert isinstance(result, Err)
    await adapter.attest_protection(_armed_book())
    assert broker_rows(data_db) == before
