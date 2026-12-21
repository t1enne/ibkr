"""P1 etoro read path: captured-fixture mapping, resolver, dispatch, attest.

Pinned behaviours (spec §E P1, live-critical categories only): a captured
flat portfolio reads as a funded empty book; captured non-flat portfolios
map per-lot/per-pid in ``read_book`` (Q3 partial-lift) while hand-built
shapes pin only the ``etoro:``-pid namespacing identity invariant; a 401
is an auth ``Err``; the resolver is read-only behind the Q5 gate (a
seed-legal stored source + live triple-anchor, no tradability metadata);
placement
methods refuse under dry-run with ZERO POSTs (P2 placement exercised in
``test_etoro_placement.py``); attest agrees/disagrees on attached SL/TP
and never consults the resolver (pid-only).
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
import pytest
from httpx import Request, Response

from src.bt.state import ActionType, PortfolioState, Position
from src.live.adapters.etoro.adapter import (
    EtoroAdapter,
    EtoroClient,
    EtoroReadRequest,
    _attached_ok,
    _level_attached,
    build_etoro_adapter,
    parse_position,
    parse_short_metadata,
    read_etoro_account,
)
from src.live.adapters.etoro.seed import SeedRow
from src.live.adapters.etoro.tests.conftest import (
    BASE,
    CFG,
    FIXTURES,
    AdapterOpts,
    EtoroEnv,
    RecordingRouter,
    broker_rows,
    fixture_body,
    seed_broker_row,
    seed_symbol_row,
    serve_portfolio,
    serve_search_and_instruments,
)
from src.live.adopt import AdoptRow
from src.live.book import AccountLot, filters_by_owned, scope_lots
from src.live.divergence import book_from_executions, guard_divergence
from src.live.ledger import SqliteLedger
from src.live.result import Err, Ok
from src.live.tests.ledgers import live_ledger
from src.live.types import AdapterBuildRequest, OrderIntent

pytestmark = pytest.mark.asyncio

#: The scope every fixture adapter trades; ``read_book`` returns ONLY its lots.
SCOPE = "etoro_momo_breadth_div_us"


#: ``_adapter``'s baseline: a dry-run read path over a fresh ledger.
_ADAPTER_OPTS = AdapterOpts(dry_run=True)


def _adapter(
    tmp_path: Path,
    data_db: Path,
    opts: AdapterOpts = _ADAPTER_OPTS,
) -> EtoroAdapter:
    """An etoro adapter over temp ledger/data DBs (demo client, fake keys)."""
    return build_etoro_adapter(
        AdapterBuildRequest(
            cfg=CFG,
            scope=SCOPE,
            ledger=(
                opts.ledger
                if opts.ledger is not None
                else live_ledger(tmp_path / "ledger.sqlite")
            ),
            dry_run=opts.dry_run,
            log=lambda _msg: None,
            allow_oth=opts.allow_oth,
        ),
        EtoroClient(public_key="PUB", user_key="USR"),
        data_db_path=data_db,
    )


def _own(ledger: SqliteLedger, *lots: tuple[str, str, float, float]) -> None:
    """Book one opening fill per ``(symbol, lot pid, qty, price)`` into the fold.

    Ownership IS the fill fold: a lot belongs to the scope whose fills hold it,
    so a test that expects a lot back from ``read_book`` books it here.
    """
    ledger.adopt_executions(
        SCOPE,
        tuple(
            AdoptRow(
                symbol=symbol,
                lot_key=pid,
                side="BUY",
                qty=qty,
                price=price,
                cash_delta=-qty * price,
                execution_id=f"adopt-{pid}",
            )
            for symbol, pid, qty, price in lots
        ),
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
    """The P0 capture: credit cash, no lots, account_filtered ownership."""
    serve_portfolio(router)
    adapter = _adapter(tmp_path, data_db)
    snap = await adapter.read_book()
    assert isinstance(snap, Ok)
    doc = json.loads((FIXTURES / "portfolio_demo.json").read_text())
    assert adapter.ownership.kind == "account_filtered"
    assert filters_by_owned(adapter.ownership) is True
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
    seed_broker_row(data_db, SeedRow("etoro", "BTC", "100000", "capture:2026-12-13"))
    serve_portfolio(router, "portfolio_executed_positions.json")
    ledger = live_ledger(tmp_path / "ledger.sqlite")
    _own(
        ledger,
        ("BTC", "etoro:910000001", 0.01, 47957.95),
        ("BTC", "etoro:910000002", 0.01, 47959.21),
    )
    result = await _adapter(
        tmp_path, data_db, replace(_ADAPTER_OPTS, ledger=ledger)
    ).read_book()
    assert isinstance(result, Ok)
    lots = result.value.portfolio.positions["BTC"]
    assert [lot.position_id for lot in lots] == ["etoro:910000001", "etoro:910000002"]
    assert [lot.qty for lot in lots] == [0.01, 0.01]
    assert all(lot.stop_loss is None and lot.take_profit is None for lot in lots)
    assert all(lot.type is ActionType.long for lot in lots)
    assert router.posts == []


async def test_read_book_returns_only_owned_lots_and_never_diverges_on_foreign(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """A shared demo account's foreign lot is NOT this scope's book.

    The captured fixture holds two BTC lots; the scope's fill fold owns one and
    the other is foreign (another scope on the same demo account, or a manual
    position). Before the ownership filter both appeared in the book, so
    ``guard_divergence`` reported the foreign pid as ``missing_ours`` and every
    cycle exited 3 on DIVERGENCE. The owned lot alone must read back AND agree
    with the fill fold the cycle compares against.
    """
    seed_broker_row(data_db, SeedRow("etoro", "BTC", "100000", "capture:2026-12-13"))
    serve_portfolio(router, "portfolio_executed_positions.json")
    ledger = live_ledger(tmp_path / "ledger.sqlite")
    _own(ledger, ("BTC", "etoro:910000001", 0.01, 47957.95))
    result = await _adapter(
        tmp_path, data_db, replace(_ADAPTER_OPTS, ledger=ledger)
    ).read_book()
    assert isinstance(result, Ok)
    book = result.value.portfolio
    assert [lot.position_id for lot in book.positions["BTC"]] == ["etoro:910000001"]
    seen = {lot.position_id for lots in book.positions.values() for lot in lots}
    assert "etoro:910000002" not in seen
    ours = book_from_executions(ledger.executions_of(SCOPE))
    assert guard_divergence(ours, book) == ()
    assert router.posts == []


async def test_read_book_captured_armed_tp_exact_sl_clamped_kept(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """Armed capture as-is: TP exact as requested, broker-clamped SL kept
    verbatim (semantics truth beyond the fixture is NOT asserted)."""
    seed_broker_row(data_db, SeedRow("etoro", "BTC", "100000", "capture:2026-12-13"))
    serve_portfolio(router, "portfolio_executed_armed.json")
    ledger = live_ledger(tmp_path / "ledger.sqlite")
    _own(ledger, ("BTC", "etoro:910000003", 0.01, 47967.44))
    result = await _adapter(
        tmp_path, data_db, replace(_ADAPTER_OPTS, ledger=ledger)
    ).read_book()
    assert isinstance(result, Ok)
    (lot,) = result.value.portfolio.positions["BTC"]
    assert lot.position_id == "etoro:910000003"
    assert lot.take_profit == 48447.1
    assert lot.stop_loss == 43170.44
    assert router.posts == []


@dataclass(frozen=True)
class _LevelCase:
    """One synthetic position row's inputs for the protective-level edge pins."""

    is_buy: bool
    open_rate: float
    sl: object
    tp: object


def _level_lot(case: _LevelCase):
    """One synthetic parse_position row for the protective-level edge pins."""
    return parse_position(
        {
            "positionID": 910000099,
            "instrumentID": 3000,
            "isBuy": case.is_buy,
            "units": 1.0,
            "openRate": case.open_rate,
            "stopLossRate": case.sl,
            "takeProfitRate": case.tp,
        },
        {"3000": "SPY"},
    )


async def test_level_guard_exactly_50pct_kept_more_drops_wrong_side_drops() -> None:
    """Long keeps exactly 50% away; short drops >=50% (captured sentinel)."""
    long50 = _level_lot(_LevelCase(True, 100.0, 50.0, 150.0))
    assert (long50.stop_loss, long50.take_profit) == (50.0, 150.0)
    long_far = _level_lot(_LevelCase(True, 100.0, 49.99, 150.01))
    assert (long_far.stop_loss, long_far.take_profit) == (None, None)
    wrong = _level_lot(_LevelCase(True, 100.0, 101.0, 99.0))
    assert (wrong.stop_loss, wrong.take_profit) == (None, None)
    equal = _level_lot(_LevelCase(True, 100.0, 100.0, 100.0))
    assert (equal.stop_loss, equal.take_profit) == (None, None)
    # Captured unarmed short SL is 1.5 x openRate (sentinel-class); exactly
    # 50% away must map to None, never a trusted level.
    short50 = _level_lot(_LevelCase(False, 100.0, 150.0, 50.0))
    assert (short50.stop_loss, short50.take_profit) == (None, None)
    short_wrong = _level_lot(_LevelCase(False, 100.0, 99.0, 101.0))
    assert (short_wrong.stop_loss, short_wrong.take_profit) == (None, None)
    sentinel = _level_lot(_LevelCase(True, 47957.95, 0.01, 0.0))
    assert (sentinel.stop_loss, sentinel.take_profit) == (None, None)


async def test_short_metadata_fixture_proven_shape() -> None:
    """Captured search metadata rows pass; absent/mismatched flags fail closed."""
    docs = json.loads((FIXTURES / "search_metadata.json").read_text())
    for ticker, broker_id in (("SPY", "3000"), ("QQQ", "3006"), ("IWM", "3005")):
        body = docs[ticker]["body"]
        assert parse_short_metadata(body, ticker, broker_id) is None
        assert parse_short_metadata(body, ticker, "999") is not None
        missing = {
            "items": [
                {
                    "instrumentId": int(broker_id),
                    "internalSymbolFull": ticker,
                }
            ]
        }
        assert "missing isDelisted/isBuyEnabled" in (
            parse_short_metadata(missing, ticker, broker_id) or ""
        )
    iwm = docs["IWM"]["body"]
    refused = {
        "items": [
            {
                **iwm["items"][0],
                "isBuyEnabled": False,
            }
        ]
    }
    assert "isBuyEnabled=False" in (parse_short_metadata(refused, "IWM", "3005") or "")


async def test_short_blocked_symbol_capture_pins() -> None:
    """DBA/CRNT/IONS captured short fills parse as short lots with exact levels."""
    reverse = {"3102": "DBA", "6411": "CRNT", "4084": "IONS"}
    cases = (
        ("dba", "DBA", 1.0, 28.76, 23.88),
        ("crnt", "CRNT", 10.0, 2.59, 2.15),
        ("ions", "IONS", 1.0, 30.58, 25.39),
    )
    for suffix, symbol, units, stop_loss, take_profit in cases:
        pos = parse_position(
            json.loads((FIXTURES / f"position_short_{suffix}.json").read_text()),
            reverse,
        )
        assert pos.ticker == symbol and pos.is_buy is False
        assert pos.units == units
        assert (pos.stop_loss, pos.take_profit) == (stop_loss, take_profit)
        opened = json.loads(
            (FIXTURES / f"open_short_{suffix}_response.json").read_text()
        )
        order = opened["body"]["orderForOpen"]
        assert order["isBuy"] is False
        assert (order["stopLossRate"], order["takeProfitRate"]) == (
            stop_loss,
            take_profit,
        )
        closed = json.loads(
            (FIXTURES / f"close_short_{suffix}_response.json").read_text()
        )
        assert closed["status"] == 200
        assert closed["body"]["orderForClose"]["orderType"] == 19
    qty1 = json.loads((FIXTURES / "open_short_crnt_qty1_response.json").read_text())
    assert qty1["body"]["orderForOpen"]["isBuy"] is False
    assert qty1["body"]["orderForOpen"]["amountInUnits"] == 1.0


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


async def test_level_attached_tolerates_one_broker_rate_tick() -> None:
    """Regression (live WDAY): a raw computed level vs the broker's 2-dp rounded
    rate must attach, while a genuinely different level stays fail-closed.

    Live: sent 142.26041107859726, position row 142.27 (Δ0.0096) — the old
    abs_tol=1e-9 read that rounding as UNPROTECTED.
    """
    raw = 142.26041107859726
    assert _level_attached(raw, 142.27)
    assert _level_attached(raw, 142.26)
    assert _level_attached(None, 142.27)  # unarmed leg unchanged
    assert not _level_attached(raw, 142.25)  # 0.0104 > one tick
    assert not _level_attached(raw, 142.29)  # genuinely different level
    assert not _level_attached(raw, None)
    assert not _level_attached(47487.76, 43170.44)  # captured armed SL clamp
    lot = AccountLot(
        key="etoro:910000001",
        symbol="WDAY",
        side="long",
        qty=1.0,
        avg_cost=150.0,
        last_price=None,
        market_value=150.0,
        stop_loss=142.27,
        take_profit=158.51,
    )
    assert _attached_ok(raw, 158.5053, lot)  # both rounded legs attach
    assert not _attached_ok(raw, 158.60, lot)  # a moved TP still fails closed


async def test_attest_agrees_then_disagrees_on_attached_rates(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """Agreement is silent; a moved stop is UNPROTECTED; a dead read too."""
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "3000", "seed"))
    seed_broker_row(data_db, SeedRow("etoro", "QQQ", "3006", "seed"))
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
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "3000", "seed"))
    seed_broker_row(data_db, SeedRow("etoro", "QQQ", "3006", "seed"))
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
    ["search:2026-12-13", "seed", "capture:2026-12-13"],
    ids=["search-date", "seed", "capture-date"],
)
@pytest.mark.parametrize("dry_run", [True, False], ids=["dry", "non-dry"])
async def test_resolver_seed_legal_sources_pass_on_captured_metadata(
    env: EtoroEnv,
    dry_run: bool,
    source: str,
) -> None:
    """Q5 gate: any seed-legal stored source resolves when the live
    triple-anchor agrees on the captured field-free metadata, zero DB
    writes, zero POSTs, in BOTH modes (§E gate).
    """
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "3000", source))
    serve_search_and_instruments(router)
    before = broker_rows(data_db)
    result = await _adapter(
        tmp_path, data_db, replace(_ADAPTER_OPTS, dry_run=dry_run)
    ).resolve_ticker("SPY")
    assert isinstance(result, Ok)
    assert result.value == "3000"
    assert broker_rows(data_db) == before
    assert router.posts == []


@pytest.mark.parametrize(
    "source",
    ["capture:x", "garbage", ""],
    ids=["capture-no-date", "garbage", "empty"],
)
@pytest.mark.parametrize("dry_run", [True, False], ids=["dry", "non-dry"])
async def test_resolver_malformed_source_fails_closed_zero_writes(
    env: EtoroEnv,
    dry_run: bool,
    source: str,
) -> None:
    """Q5 gate: a source outside SOURCE_SHAPE never resolves, even when live.

    Search+instruments agree with the stored id, but the row's source is not
    ``seed``/``search:<date>``/``capture:<date>`` => Err(rejected), and the
    data DB is identical afterwards in BOTH modes (§E gate).
    """
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "3000", source))
    serve_search_and_instruments(router)
    before = broker_rows(data_db)
    result = await _adapter(
        tmp_path, data_db, replace(_ADAPTER_OPTS, dry_run=dry_run)
    ).resolve_ticker("SPY")
    assert isinstance(result, Err)
    assert result.error.kind == "rejected"
    assert "source unproven" in result.error.message
    assert broker_rows(data_db) == before
    assert router.posts == []


async def test_resolver_accepts_dot_us_listing_label(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """``<TICKER>.US`` is a naming variant of the same listing: when no bare
    item exists and both anchors carry the ``.US`` label, the open resolves."""
    seed_broker_row(data_db, SeedRow("etoro", "ADI", "4264", "seed"))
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
    seed_broker_row(data_db, SeedRow("etoro", "ADI", "14755", "capture:2026-12-18"))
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
    assert "no etoro mapping row" in missing.error.message
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "999", "search:2026-12-13"))
    before = broker_rows(data_db)
    mismatched = await adapter.resolve_ticker("SPY")
    assert isinstance(mismatched, Err) and mismatched.error.kind == "rejected"
    assert broker_rows(data_db) == before
    assert router.posts == []


async def test_resolver_instruments_symbolfull_mismatch_refuses(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """Search id+label agree, but the instruments row's ``symbolFull`` does
    not match the search label => Err(rejected), zero writes."""
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "3000", "search:2026-12-13"))
    router.get(f"{BASE}/market-data/search", params={"internalSymbolFull": "SPY"}).mock(
        return_value=Response(
            200,
            json={"items": [{"internalSymbolFull": "SPY", "instrumentId": 3000}]},
        )
    )
    router.get(f"{BASE}/market-data/instruments").mock(
        return_value=Response(
            200,
            json={
                "instrumentDisplayDatas": [
                    {"instrumentID": 3000, "symbolFull": "SPY.RTH"}
                ]
            },
        )
    )
    before = broker_rows(data_db)
    result = await _adapter(tmp_path, data_db).resolve_ticker("SPY")
    assert isinstance(result, Err)
    assert result.error.kind == "rejected"
    assert broker_rows(data_db) == before
    assert router.posts == []


async def test_resolver_ambiguous_search_refuses(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """Two exact ``internalSymbolFull == ticker`` items are ambiguous =>
    Err(rejected), even when one carries the stored id."""
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "3000", "seed"))
    router.get(f"{BASE}/market-data/search", params={"internalSymbolFull": "SPY"}).mock(
        return_value=Response(
            200,
            json={
                "items": [
                    {"internalSymbolFull": "SPY", "instrumentId": 3000},
                    {"internalSymbolFull": "SPY", "instrumentId": 3001},
                ]
            },
        )
    )
    before = broker_rows(data_db)
    result = await _adapter(tmp_path, data_db).resolve_ticker("SPY")
    assert isinstance(result, Err)
    assert result.error.kind == "rejected"
    assert broker_rows(data_db) == before
    assert router.posts == []


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry", "non-dry"])
async def test_read_and_attest_write_nothing_to_data_db(
    env: EtoroEnv, dry_run: bool
) -> None:
    """Contents contract (§E): read_book + attest write nothing, dry or not,
    when every position id is already mapped (an unmapped id on a live read
    persists its resolved ``search:`` row — see the persistence test).

    Non-flat hand-built fixture maps lots (Q3 partial-lift) — still zero
    writes, and a QQQ short lot with 0.0 levels reads as unarmed (None).
    """
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "3000", "seed"))
    seed_broker_row(data_db, SeedRow("etoro", "QQQ", "3006", "seed"))
    seed_symbol_row(data_db, "SPY")
    serve_portfolio(router, "portfolio_with_positions.json")
    before = broker_rows(data_db)
    ledger = live_ledger(tmp_path / "ledger.sqlite")
    _own(
        ledger,
        ("SPY", "etoro:910000001", 1.5, 500.0),
        ("QQQ", "etoro:910000002", 2.0, 10.0),
    )
    adapter = _adapter(
        tmp_path, data_db, replace(_ADAPTER_OPTS, dry_run=dry_run, ledger=ledger)
    )
    result = await adapter.read_book()
    assert isinstance(result, Ok)
    assert set(result.value.portfolio.positions) == {"SPY", "QQQ"}
    await adapter.attest_protection(_armed_book())
    assert broker_rows(data_db) == before


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry", "non-dry"])
async def test_unmapped_position_resolves_in_memory_on_dry_run_only_live_persists(
    env: EtoroEnv, dry_run: bool
) -> None:
    """Durability INV-6: a dry read resolves in memory only; a live read persists.

    An unmapped position instrumentID is resolved from the instruments capture;
    the dry run parses the resolved ticker while writing NO ``broker_symbol``
    row, and the live read upserts the validated ``search:`` row.
    """
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    seed_symbol_row(data_db, "SPY")
    serve_portfolio(router, "portfolio_equity_executed.json")
    serve_search_and_instruments(router)
    before = broker_rows(data_db)
    ledger = live_ledger(tmp_path / "ledger.sqlite")
    _own(ledger, ("SPY", "etoro:910000001", 1.0, 708.9))
    result = await _adapter(
        tmp_path, data_db, replace(_ADAPTER_OPTS, dry_run=dry_run, ledger=ledger)
    ).read_book()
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
    env: EtoroEnv, dry_run: bool
) -> None:
    """An unresolvable id is the same typed error naming it, dry or not."""
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    seed_symbol_row(data_db, "SPY")
    serve_portfolio(router, "portfolio_equity_executed.json")
    status, body = fixture_body("error_auth.json")
    router.get(f"{BASE}/market-data/instruments").mock(
        return_value=Response(status, json=body)
    )
    before = broker_rows(data_db)
    result = await _adapter(
        tmp_path, data_db, replace(_ADAPTER_OPTS, dry_run=dry_run)
    ).read_book()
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
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "9999", "capture:2026-12-13"))
    serve_portfolio(router, "portfolio_equity_executed.json")
    serve_search_and_instruments(router)
    before = broker_rows(data_db)
    result = await _adapter(
        tmp_path, data_db, replace(_ADAPTER_OPTS, dry_run=False)
    ).read_book()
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


async def test_read_book_and_read_account_scope_lots_agree(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """P2 R: ``read_book`` IS ``read_etoro_account`` -> ``scope_lots``.

    The captured portfolio holds two BTC lots and the scope owns one. The
    account read + the pure owned filter must yield the same single lot the
    cycle book returns; dropping the owned filter in ``scope_lots`` returns the
    foreign pid too and fails. ``marks=False`` is the cycle read, so no lot
    carries a guessed mark (``book_to_state`` falls back to the entry price).
    """
    seed_broker_row(data_db, SeedRow("etoro", "BTC", "100000", "capture:2026-12-13"))
    serve_portfolio(router, "portfolio_executed_positions.json")
    ledger = live_ledger(tmp_path / "ledger.sqlite")
    _own(ledger, ("BTC", "etoro:910000001", 0.01, 47957.95))
    adapter = _adapter(tmp_path, data_db, replace(_ADAPTER_OPTS, ledger=ledger))

    book = await adapter.read_book()
    account = await read_etoro_account(
        EtoroReadRequest(adapter.client, data_db, dry_run=True, marks=False)
    )

    assert isinstance(book, Ok) and isinstance(account, Ok)
    owned = ledger.ownership_of(SCOPE)
    from_reader = {(lot.key, lot.symbol) for lot in scope_lots(account.value, owned)}
    from_book = {
        (position.position_id, symbol)
        for symbol, positions in book.value.portfolio.positions.items()
        for position in positions
    }
    assert from_reader == from_book == {("etoro:910000001", "BTC")}
    assert all(lot.last_price is None for lot in account.value.lots)
    assert router.posts == []
