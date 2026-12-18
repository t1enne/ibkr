"""P1 etoro read path: captured-fixture mapping, resolver, dispatch, attest.

Pinned behaviours (spec §E P1, live-critical categories only): a captured
flat portfolio reads as a funded empty book; captured non-flat portfolios
map per-lot/per-pid in ``read_book`` (Q3 partial-lift) while hand-built
shapes pin only the ``etoro:``-pid namespacing identity invariant; a 401
is an auth ``Err``; the resolver is read-only behind the Q5 capture gate
(``capture:`` seed + live anchors, no tradability metadata); placement
methods refuse under dry-run with ZERO POSTs (P2 placement exercised in
``test_etoro_placement.py``); attest agrees/disagrees on attached SL/TP
and never consults the resolver (pid-only).
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pandas as pd
import pytest
from httpx import Request, Response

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


async def test_read_book_captured_two_lots_per_trade_sentinel_levels_dropped(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """Q3 partial-lift on the executed capture: 2 lots, distinct pids, one
    Position per lot; sentinel SL 0.01/0.21 and TP 0.0 map to ``None``."""
    seed_broker_row(data_db, "etoro", "BTC", "100000", source="capture:2026-12-13")
    serve_portfolio(router, "portfolio_executed_positions.json")
    result = await _adapter(tmp_path, data_db).read_book()
    assert isinstance(result, Ok)
    lots = result.value.portfolio.positions["BTC"]
    assert [lot.position_id for lot in lots] == ["etoro:910000001", "etoro:910000002"]
    assert [lot.qty for lot in lots] == [0.01, 0.01]
    assert all(lot.stop_loss is None and lot.take_profit is None for lot in lots)
    assert all(lot.type is ActionType.long for lot in lots)
    # Divergence-only assert: broker net (0.02) vs an EMPTY ledger fold (0)
    # must disagree (held lots visible, never dropped). This alone passes
    # even if grouping were wrong — the pid/qty asserts above carry the
    # real per-lot grouping signal.
    from src.live.divergence import book_from_executions

    ledger_book = book_from_executions(())
    broker_net = sum(lot.qty for lot in lots)
    book_net = sum(lot.qty for lot in ledger_book.positions.get("BTC", ()))
    assert broker_net == pytest.approx(0.02)
    assert broker_net != book_net
    assert router.posts == []


async def test_read_book_captured_armed_tp_exact_sl_clamped_kept(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """Armed capture as-is: TP exact as requested, broker-clamped SL kept
    verbatim (semantics truth beyond the fixture is NOT asserted)."""
    seed_broker_row(data_db, "etoro", "BTC", "100000", source="capture:2026-12-13")
    serve_portfolio(router, "portfolio_executed_armed.json")
    result = await _adapter(tmp_path, data_db).read_book()
    assert isinstance(result, Ok)
    (lot,) = result.value.portfolio.positions["BTC"]
    assert lot.position_id == "etoro:910000003"
    assert lot.take_profit == 48447.1
    assert lot.stop_loss == 43170.44
    assert router.posts == []


def _level_lot(is_buy: bool, open_rate: float, sl: object, tp: object):
    """One synthetic parse_position row for _level edge pins."""
    return parse_position(
        {
            "positionID": 910000099,
            "instrumentID": 3000,
            "isBuy": is_buy,
            "units": 1.0,
            "openRate": open_rate,
            "stopLossRate": sl,
            "takeProfitRate": tp,
        },
        {"3000": "SPY"},
    )


async def test_level_guard_exactly_50pct_kept_more_drops_wrong_side_drops() -> None:
    """Boundary: exactly 50% away kept; >50%, wrong-side, equal-to-open drop."""
    long50 = _level_lot(True, 100.0, 50.0, 150.0)
    assert (long50.stop_loss, long50.take_profit) == (50.0, 150.0)
    long_far = _level_lot(True, 100.0, 49.99, 150.01)
    assert (long_far.stop_loss, long_far.take_profit) == (None, None)
    wrong = _level_lot(True, 100.0, 101.0, 99.0)
    assert (wrong.stop_loss, wrong.take_profit) == (None, None)
    equal = _level_lot(True, 100.0, 100.0, 100.0)
    assert (equal.stop_loss, equal.take_profit) == (None, None)
    short50 = _level_lot(False, 100.0, 150.0, 50.0)
    assert (short50.stop_loss, short50.take_profit) == (150.0, 50.0)
    short_wrong = _level_lot(False, 100.0, 99.0, 101.0)
    assert (short_wrong.stop_loss, short_wrong.take_profit) == (None, None)
    sentinel = _level_lot(True, 47957.95, 0.01, 0.0)
    assert (sentinel.stop_loss, sentinel.take_profit) == (None, None)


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


@pytest.mark.parametrize(
    "source",
    ["search:2026-12-13", "seed", "capture:x"],
    ids=["search-date", "seed", "capture-no-date"],
)
@pytest.mark.parametrize("dry_run", [True, False], ids=["dry", "non-dry"])
async def test_resolver_bad_source_fails_closed_zero_writes(
    tmp_path: Path,
    data_db: Path,
    router: RecordingRouter,
    dry_run: bool,
    source: str,
) -> None:
    """Q5 gate: non-``capture:<date>`` source never resolves, even when live.

    Search+instruments agree with the stored id, but the row lacks a
    ``capture:<date>`` source (per-ticker executed-fill anchor; ``capture:x``
    without the date shape is equally rejected) => Err(rejected), and the
    data DB is identical afterwards in BOTH modes (§E gate).
    """
    seed_broker_row(data_db, "etoro", "SPY", "3000", source=source)
    serve_search_and_instruments(router)
    before = broker_rows(data_db)
    result = await _adapter(tmp_path, data_db, dry_run=dry_run).resolve_ticker("SPY")
    assert isinstance(result, Err)
    assert result.error.kind == "rejected"
    assert "capture-source" in result.error.message
    assert broker_rows(data_db) == before
    assert router.posts == []


async def test_resolver_capture_seed_passes_on_real_captured_metadata(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """Q5 redesigned pass: capture: seed + captured search/instruments (which
    carry NO tradability fields) resolve Ok with zero DB writes."""
    seed_broker_row(data_db, "etoro", "SPY", "3000", source="capture:2026-12-13")
    serve_search_and_instruments(router)
    before = broker_rows(data_db)
    result = await _adapter(tmp_path, data_db).resolve_ticker("SPY")
    assert isinstance(result, Ok)
    assert result.value == "3000"
    assert broker_rows(data_db) == before
    assert router.posts == []


async def test_resolver_accepts_dot_us_listing_label(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """``<TICKER>.US`` is a naming variant of the same listing: when no bare
    item exists and both anchors carry the ``.US`` label, the open resolves."""
    seed_broker_row(data_db, "etoro", "ADI", "4264", source="capture:2026-12-18")
    router.get(f"{BASE}/market-data/search", params={"internalSymbolFull": "ADI"}).mock(
        return_value=Response(
            200,
            json={
                "page": 1,
                "pageSize": 20,
                "totalItems": 2,
                "items": [
                    {
                        "displayname": "Analog Devices Inc",
                        "internalSymbolFull": "ADI.US",
                        "instrumentId": 4264,
                    },
                    {
                        "displayname": "Analog Devices Inc",
                        "internalSymbolFull": "ADI.RTH",
                        "instrumentId": 14755,
                    },
                ],
            },
        )
    )
    router.get(f"{BASE}/market-data/instruments").mock(
        return_value=Response(
            200,
            json={
                "instrumentDisplayDatas": [
                    {
                        "instrumentID": 4264,
                        "symbolFull": "ADI.US",
                        "instrumentDisplayName": "Analog Devices Inc",
                    }
                ]
            },
        )
    )
    before = broker_rows(data_db)
    result = await _adapter(tmp_path, data_db).resolve_ticker("ADI")
    assert isinstance(result, Ok)
    assert result.value == "4264"
    assert broker_rows(data_db) == before
    assert router.posts == []


async def test_resolver_refuses_rth_only_listing_label(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """A ``.RTH`` (extended-hours) variant is still NOT the instrument."""
    seed_broker_row(data_db, "etoro", "ADI", "14755", source="capture:2026-12-18")
    router.get(f"{BASE}/market-data/search", params={"internalSymbolFull": "ADI"}).mock(
        return_value=Response(
            200,
            json={
                "page": 1,
                "pageSize": 20,
                "totalItems": 1,
                "items": [
                    {
                        "displayname": "Analog Devices Inc",
                        "internalSymbolFull": "ADI.RTH",
                        "instrumentId": 14755,
                    }
                ],
            },
        )
    )
    router.get(f"{BASE}/market-data/instruments").mock(
        return_value=Response(
            200,
            json={
                "instrumentDisplayDatas": [
                    {
                        "instrumentID": 14755,
                        "symbolFull": "ADI.RTH",
                        "instrumentDisplayName": "Analog Devices Inc",
                    }
                ]
            },
        )
    )
    result = await _adapter(tmp_path, data_db).resolve_ticker("ADI")
    assert isinstance(result, Err)
    assert result.error.kind == "rejected"
    assert router.posts == []


async def test_resolver_miss_and_id_mismatch_refuse(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """No candidate row, and a stale/wrong stored id, both refuse the open."""
    serve_search_and_instruments(router)
    adapter = _adapter(tmp_path, data_db)
    missing = await adapter.resolve_ticker("SPY")
    assert isinstance(missing, Err) and missing.error.kind == "rejected"
    seed_broker_row(data_db, "etoro", "SPY", "999", source="capture:2026-12-13")
    mismatched = await adapter.resolve_ticker("SPY")
    assert isinstance(mismatched, Err) and mismatched.error.kind == "rejected"
    assert router.posts == []


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry", "non-dry"])
async def test_read_and_attest_write_nothing_to_data_db(
    tmp_path: Path, data_db: Path, router: RecordingRouter, dry_run: bool
) -> None:
    """Contents contract (§E): read_book + attest write nothing, dry or not,
    when every position id is already mapped (an unmapped id on a live read
    persists its resolved ``search:`` row — see the persistence test).

    Non-flat hand-built fixture maps lots (Q3 partial-lift) — still zero
    writes, and a QQQ short lot with 0.0 levels reads as unarmed (None).
    """
    seed_broker_row(data_db, "etoro", "SPY", "3000")
    seed_broker_row(data_db, "etoro", "QQQ", "3006")
    seed_symbol_row(data_db, "SPY")
    serve_portfolio(router, "portfolio_with_positions.json")
    before = broker_rows(data_db)
    adapter = _adapter(tmp_path, data_db, dry_run=dry_run)
    result = await adapter.read_book()
    assert isinstance(result, Ok)
    assert set(result.value.portfolio.positions) == {"SPY", "QQQ"}
    await adapter.attest_protection(_armed_book())
    assert broker_rows(data_db) == before


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry", "non-dry"])
async def test_unmapped_position_resolves_in_memory_on_dry_run_only_live_persists(
    tmp_path: Path, data_db: Path, router: RecordingRouter, dry_run: bool
) -> None:
    """Durability INV-6: a dry read resolves in memory only; a live read persists.

    An unmapped position instrumentID is resolved from the instruments capture;
    the dry run parses the resolved ticker while writing NO ``broker_symbol``
    row, and the live read upserts the validated ``search:`` row.
    """
    seed_symbol_row(data_db, "SPY")
    serve_portfolio(router, "portfolio_equity_executed.json")
    serve_search_and_instruments(router)
    before = broker_rows(data_db)
    result = await _adapter(tmp_path, data_db, dry_run=dry_run).read_book()
    assert isinstance(result, Ok)
    (lot,) = result.value.portfolio.positions["SPY"]
    assert lot.position_id == "etoro:910000001"
    if dry_run:
        assert broker_rows(data_db) == before
    else:
        rows = broker_rows(data_db)
        assert [(row[0], row[1], row[2]) for row in rows] == [("etoro", "SPY", "3000")]
        assert str(rows[0][4]).startswith("search:")
    assert router.posts == []


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry", "non-dry"])
async def test_unresolvable_position_fails_closed_with_no_write_in_both_modes(
    tmp_path: Path, data_db: Path, router: RecordingRouter, dry_run: bool
) -> None:
    """An unresolvable id is the same typed error naming it, dry or not."""
    seed_symbol_row(data_db, "SPY")
    serve_portfolio(router, "portfolio_equity_executed.json")
    status, body = fixture_body("error_auth.json")
    router.get(f"{BASE}/market-data/instruments").mock(
        return_value=Response(status, json=body)
    )
    before = broker_rows(data_db)
    result = await _adapter(tmp_path, data_db, dry_run=dry_run).read_book()
    assert isinstance(result, Err)
    assert result.error.kind == "rejected"
    assert "3000" in result.error.message
    assert "ETORO#" not in result.error.message
    assert broker_rows(data_db) == before
    assert router.posts == []


async def test_conflicting_stronger_mapping_fails_closed_and_writes_nothing(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """A stored ``capture:`` id for the resolved ticker blocks the weaker
    ``search:`` auto-resolve: the read fails closed naming the conflict and
    leaves the stored row untouched."""
    seed_symbol_row(data_db, "SPY")
    seed_broker_row(data_db, "etoro", "SPY", "9999", source="capture:2026-12-13")
    serve_portfolio(router, "portfolio_equity_executed.json")
    serve_search_and_instruments(router)
    before = broker_rows(data_db)
    result = await _adapter(tmp_path, data_db, dry_run=False).read_book()
    assert isinstance(result, Err)
    assert result.error.kind == "rejected"
    assert "3000" in result.error.message
    assert "9999" in result.error.message
    assert "SPY" in result.error.message
    assert broker_rows(data_db) == before
    assert router.posts == []


async def test_client_requests_carry_distinct_wellformed_request_ids(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """Every request mints a fresh UUID x-request-id (Q1-refuted world: ids
    never dedupe, so reuse across requests would be a silent footgun)."""
    seen: list[str] = []

    def _capture(request: Request) -> Response:
        seen.append(request.headers["x-request-id"])
        _status, body = fixture_body("portfolio_demo.json")
        return Response(200, json=body)

    router.get(f"{BASE}/trading/info/demo/portfolio").mock(side_effect=_capture)
    adapter = _adapter(tmp_path, data_db)
    await adapter.read_book()
    await adapter.read_book()
    assert len(seen) >= 2
    assert len(set(seen[:2])) == 2
    for header in seen[:2]:
        assert str(uuid.UUID(header)) == header
