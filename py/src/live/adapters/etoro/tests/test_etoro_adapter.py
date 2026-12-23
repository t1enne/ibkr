"""P1 etoro read path over captured fixtures: mapping, resolver, attest."""

from __future__ import annotations

import json
from collections import namedtuple
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from httpx import Response

from src.bt.state import ActionType, PortfolioState, Position
from src.live.adapters.etoro.adapter import (
    EtoroAdapter,
    EtoroClient,
    EtoroReadRequest,
    ParsedPosition,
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
    payload,
    seed_broker_row,
    seed_symbol_row,
    serve_portfolio,
    serve_search_and_instruments,
)
from src.live.adopt import AdoptRow
from src.live.book import filters_by_owned, scope_lots
from src.live.divergence import book_from_executions, guard_divergence
from src.live.ledger import SqliteLedger
from src.live.result import Err, Ok
from src.live.tests.ledgers import live_ledger
from src.live.types import AdapterBuildRequest, OrderIntent

pytestmark = pytest.mark.asyncio

SCOPE = "etoro_momo_breadth_div_us"
_ADAPTER_OPTS = AdapterOpts(dry_run=True)


def _adapter(
    tmp_path: Path, data_db: Path, opts: AdapterOpts = _ADAPTER_OPTS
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
    """Book one opening fill per ``(symbol, lot pid, qty, price)`` pair."""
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


def _lot(spec: tuple[bool, float, object, object]) -> ParsedPosition:
    is_buy, open_rate, sl, tp = spec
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
    """Dual-cased pids namespace ``etoro:<pid>``; unknown ids fall back."""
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
    assert (spy.position_id, spy.ticker) == ("etoro:910000001", "SPY")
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
    assert (unknown.position_id, unknown.ticker) == ("etoro:910000002", "ETORO#999001")


_LotCase = namedtuple("_LotCase", "fixture pids stop_loss take_profit")


_LOTS = (
    _LotCase(
        "portfolio_executed_positions.json",
        ("etoro:910000001", "etoro:910000002"),
        None,
        None,
    ),
    _LotCase("portfolio_executed_armed.json", ("etoro:910000003",), 43170.44, 48447.1),
)


@pytest.mark.parametrize(
    "case", _LOTS, ids=["two-lots-sentinel-levels", "armed-exact-levels"]
)
async def test_read_book_captured_lots(env: EtoroEnv, case: _LotCase) -> None:
    """Q3 partial-lift: one Position per captured pid, sentinels map to None."""
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    seed_broker_row(data_db, SeedRow("etoro", "BTC", "100000", "capture:2026-12-13"))
    serve_portfolio(router, case.fixture)
    ledger = live_ledger(tmp_path / "ledger.sqlite")
    _own(ledger, *(("BTC", pid, 0.01, 47957.95) for pid in case.pids))
    result = await _adapter(
        tmp_path, data_db, replace(_ADAPTER_OPTS, ledger=ledger)
    ).read_book()
    assert isinstance(result, Ok)
    lots = result.value.portfolio.positions["BTC"]
    assert [lot.position_id for lot in lots] == list(case.pids)
    assert [lot.qty for lot in lots] == [0.01 for _ in case.pids]
    assert all(lot.stop_loss == case.stop_loss for lot in lots)
    assert all(lot.take_profit == case.take_profit for lot in lots)
    assert all(lot.type is ActionType.long for lot in lots)
    assert router.posts == []


async def test_read_book_scopes_to_owned_lots_and_matches_account(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """Shared demo foreign lot dropped; read_book == account -> scope_lots."""
    seed_broker_row(data_db, SeedRow("etoro", "BTC", "100000", "capture:2026-12-13"))
    serve_portfolio(router, "portfolio_executed_positions.json")
    ledger = live_ledger(tmp_path / "ledger.sqlite")
    _own(ledger, ("BTC", "etoro:910000001", 0.01, 47957.95))
    adapter = _adapter(tmp_path, data_db, replace(_ADAPTER_OPTS, ledger=ledger))
    result = await adapter.read_book()
    assert isinstance(result, Ok)
    book = result.value.portfolio
    assert [lot.position_id for lot in book.positions["BTC"]] == ["etoro:910000001"]
    ours = book_from_executions(ledger.executions_of(SCOPE))
    assert guard_divergence(ours, book) == ()
    account = await read_etoro_account(
        EtoroReadRequest(adapter.client, data_db, dry_run=True, marks=False)
    )
    assert isinstance(account, Ok)
    owned = ledger.ownership_of(SCOPE)
    from_reader = {(lot.key, lot.symbol) for lot in scope_lots(account.value, owned)}
    from_book = {
        (position.position_id, symbol)
        for symbol, positions in book.positions.items()
        for position in positions
    }
    assert from_reader == from_book == {("etoro:910000001", "BTC")}
    assert all(lot.last_price is None for lot in account.value.lots)
    assert router.posts == []


async def test_level_guard_exactly_50pct_kept_more_drops_wrong_side_drops() -> None:
    """Long keeps exactly 50% away; short drops >=50%; wrong side drops."""
    kept = _lot((True, 100.0, 50.0, 150.0))
    assert (kept.stop_loss, kept.take_profit) == (50.0, 150.0)
    for spec in (
        (True, 100.0, 49.99, 150.01),
        (True, 100.0, 101.0, 99.0),
        (True, 100.0, 100.0, 100.0),
        (False, 100.0, 150.0, 50.0),
        (False, 100.0, 99.0, 101.0),
    ):
        dropped = _lot(spec)
        assert (dropped.stop_loss, dropped.take_profit) == (None, None)
    sentinel = _lot((True, 47957.95, 0.01, 0.0))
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


async def test_attest_moved_stop_and_failed_read_fail_closed(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """Agreement silent; moved stop UNPROTECTED; failed read never clean."""
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "3000", "seed"))
    seed_broker_row(data_db, SeedRow("etoro", "QQQ", "3006", "seed"))
    serve_portfolio(router, "portfolio_with_positions.json")
    adapter = _adapter(tmp_path, data_db)
    book = _armed_book()
    assert await adapter.attest_protection(book) == Ok(())
    (lot,) = book.positions["SPY"]
    moved = replace(book, positions={"SPY": (replace(lot, stop_loss=1.0),)})
    rows = await adapter.attest_protection(moved)
    assert isinstance(rows, Ok)
    assert [row.outcome.value for row in rows.value] == ["unprotected"]
    router.get(f"{BASE}/trading/info/demo/portfolio").mock(return_value=Response(500))
    failed = await adapter.attest_protection(book)
    assert isinstance(failed, Ok) and failed.value
    assert all(row.error_kind == "unprotected" for row in failed.value)
    assert router.posts == []


async def test_placement_methods_refuse_with_zero_posts(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """Dry-run placement: place/cohort/cancel Err(rejected), zero POSTs."""
    serve_portfolio(router)
    adapter = _adapter(tmp_path, data_db)
    book = PortfolioState(1.0, {}, (), (), 1.0)
    intent = OrderIntent("SPY", ActionType.long, 1.0, 1.0, "x")
    results = (
        await adapter.place(book, intent),
        await adapter.place_cohort(book, (intent,)),
        await adapter.cancel_order("etoro:1"),
    )
    assert all(isinstance(r, Err) and r.error.kind == "rejected" for r in results)
    assert router.posts == []


_SourceCase = namedtuple("_SourceCase", "source resolved")


_SOURCES = (
    _SourceCase("search:2026-12-13", "3000"),
    _SourceCase("seed", "3000"),
    _SourceCase("capture:2026-12-13", "3000"),
    _SourceCase("capture:x", None),
    _SourceCase("garbage", None),
    _SourceCase("", None),
)


@pytest.mark.parametrize(
    "case",
    _SOURCES,
    ids=[
        "search-date",
        "seed",
        "capture-date",
        "capture-no-date",
        "garbage",
        "empty",
    ],
)
@pytest.mark.parametrize("dry_run", [True, False], ids=["dry", "non-dry"])
async def test_resolver_source_gate(
    env: EtoroEnv, dry_run: bool, case: _SourceCase
) -> None:
    """Q5 gate: a seed-legal source resolves on agreeing anchors; any other
    source never resolves and writes nothing."""
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "3000", case.source))
    serve_search_and_instruments(router)
    before = broker_rows(data_db)
    result = await _adapter(
        tmp_path, data_db, replace(_ADAPTER_OPTS, dry_run=dry_run)
    ).resolve_ticker("SPY")
    if case.resolved is None:
        assert isinstance(result, Err) and result.error.kind == "rejected"
        assert "source unproven" in result.error.message
    else:
        assert isinstance(result, Ok) and result.value == case.resolved
    assert broker_rows(data_db) == before
    assert router.posts == []


_AnchorCase = namedtuple("_AnchorCase", "stored ticker search instruments value")


_ANCHORS = (
    _AnchorCase(
        SeedRow("etoro", "ADI", "4264", "seed"),
        "ADI",
        "search_adi_listings.json",
        "instruments_adi_us.json",
        "4264",
    ),
    _AnchorCase(
        SeedRow("etoro", "ADI", "14755", "capture:2026-12-18"),
        "ADI",
        "search_adi_rth.json",
        "instruments_adi_rth.json",
        None,
    ),
    _AnchorCase(
        SeedRow("etoro", "SPY", "3000", "search:2026-12-13"),
        "SPY",
        "search_spy_single.json",
        "instruments_spy_rth.json",
        None,
    ),
    _AnchorCase(
        SeedRow("etoro", "SPY", "3000", "seed"),
        "SPY",
        "search_spy_ambiguous.json",
        None,
        None,
    ),
)


@pytest.mark.parametrize(
    "case",
    _ANCHORS,
    ids=["dot-us-accepted", "rth-only-refused", "symbolfull-mismatch", "ambiguous"],
)
async def test_resolver_anchor_gate(env: EtoroEnv, case: _AnchorCase) -> None:
    """Stored id must match live search + instruments; else closed, zero writes."""
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    seed_broker_row(data_db, case.stored)
    router.get(
        f"{BASE}/market-data/search", params={"internalSymbolFull": case.ticker}
    ).mock(return_value=Response(200, json=payload(case.search)))
    if case.instruments is not None:
        router.get(f"{BASE}/market-data/instruments").mock(
            return_value=Response(200, json=payload(case.instruments))
        )
    before = broker_rows(data_db)
    result = await _adapter(tmp_path, data_db).resolve_ticker(case.ticker)
    if case.value is None:
        assert isinstance(result, Err) and result.error.kind == "rejected"
    else:
        assert isinstance(result, Ok) and result.value == case.value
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
    assert "no etoro mapping row" in missing.error.message
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "999", "search:2026-12-13"))
    before = broker_rows(data_db)
    mismatched = await adapter.resolve_ticker("SPY")
    assert isinstance(mismatched, Err) and mismatched.error.kind == "rejected"
    assert broker_rows(data_db) == before
    assert router.posts == []


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry", "non-dry"])
async def test_read_and_attest_write_nothing_to_data_db(
    env: EtoroEnv, dry_run: bool
) -> None:
    """Contents contract: read_book + attest write nothing, dry or not."""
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
    """INV-6: a dry read resolves in memory only; a live read persists."""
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
        assert [row[:3] for row in rows] == [("etoro", "SPY", "3000")]
        assert str(rows[0][4]).startswith("search:")
    assert router.posts == []


@pytest.mark.parametrize(
    ("dry_run", "conflict"),
    [(True, False), (False, False), (False, True)],
    ids=["dry-unresolvable", "live-unresolvable", "live-conflict"],
)
async def test_position_mapping_failures_fail_closed_zero_writes(
    env: EtoroEnv, dry_run: bool, conflict: bool
) -> None:
    """Unresolvable or conflicting mapping fails closed with zero writes."""
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    seed_symbol_row(data_db, "SPY")
    serve_portfolio(router, "portfolio_equity_executed.json")
    if conflict:
        seed_broker_row(data_db, SeedRow("etoro", "SPY", "9999", "capture:2026-12-13"))
        serve_search_and_instruments(router)
        needles = ("3000", "9999")
    else:
        status, body = fixture_body("error_auth.json")
        router.get(f"{BASE}/market-data/instruments").mock(
            return_value=Response(status, json=body)
        )
        needles = ("3000",)
    before = broker_rows(data_db)
    result = await _adapter(
        tmp_path, data_db, replace(_ADAPTER_OPTS, dry_run=dry_run)
    ).read_book()
    assert isinstance(result, Err) and result.error.kind == "rejected"
    for needle in needles:
        assert needle in result.error.message
    assert "ETORO#" not in result.error.message
    assert broker_rows(data_db) == before
    assert router.posts == []


async def test_short_metadata_captured_fixture_matches_the_parser() -> None:
    """Captured search_metadata bodies pass the real parser; mismatch refuses."""
    docs = json.loads((FIXTURES / "search_metadata.json").read_text())
    for ticker, broker_id in (("SPY", "3000"), ("QQQ", "3006"), ("IWM", "3005")):
        body = docs[ticker]["body"]
        assert parse_short_metadata(body, ticker, broker_id) is None
        assert parse_short_metadata(body, ticker, "999") is not None
