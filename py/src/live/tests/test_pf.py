"""Critical-path tests for the side-by-side pf view: NUMBERS and DIVERGENCE, never
layout."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal, cast

import httpx
import pandas as pd
import pytest
import respx
from click.testing import CliRunner, Result

from src.bt.state import ActionType
from src.exec.refs import scope_tag
from src.live import cli as live_cli
from src.live.book import AccountBook, AccountLot, OpenLot, ScopeOwnership
from src.live.cli import load_strat_config
from src.live.ledger import ExecutionRecord, SqliteLedger
from src.live.pf import (
    BrokerRead,
    PfReport,
    StoreSide,
    position_rows,
    render_pf,
    scope_stats,
)
from src.live.scope import AdapterName
from src.live.tests.env import (
    ETORO_RATES,
    DataSeed,
    LivePaths,
    LotSeed,
    broker_symbol_rows,
    etoro_read,
    ibkr_routes,
    payload,
    seed_data_db,
    seed_open_lot,
    write_strategy_config,
)
from src.live.tests.fakes import book

TS: pd.Timestamp = cast("pd.Timestamp", pd.Timestamp("2024-06-03T15:00:00Z"))


# --- (a) money math: position_rows / scope_stats ------------------------------


@dataclass(frozen=True)
class _FillSpec:
    """One stored fill fixture's symbol/side/size/price/commission."""

    symbol: str
    side: str
    qty: float
    price: float


def _fill(spec: _FillSpec) -> ExecutionRecord:
    """One stored fill with the cash delta its price and commission imply."""
    cost = spec.qty * spec.price
    delta = -(cost + 1.0) if spec.side == "BUY" else cost - 1.0
    return ExecutionRecord(
        scope="S1",
        execution_id=f"e{spec.side}{spec.qty}",
        conid=1,
        symbol=spec.symbol,
        side=spec.side,
        qty=spec.qty,
        price=spec.price,
        commission=1.0,
        cash_delta=delta,
        ts=TS,
    )


def _side(
    lots: tuple[OpenLot, ...] = (),
    trades: tuple[ExecutionRecord, ...] = (),
    cash: float = 50000.0,
) -> StoreSide:
    """A store side built by hand, so the P&L math is exercised without a ledger."""
    return StoreSide(
        scope="S1",
        db_path="/tmp/l.sqlite",
        strategy_rows=(),
        cash=cash,
        initial_capital=50000.0,
        lots=lots,
        trades=trades,
    )


def _lot(
    side: Literal["long", "short"] = "long",
    qty: float = 10.0,
    entry: float = 100.0,
) -> OpenLot:
    return OpenLot("AAPL", "AAPL", side, qty, entry, None, None, "", "r1")


def test_position_rows_round_trip_realizes_the_pnl() -> None:
    """Regression: a closed symbol's realized P&L is its sell cash minus its cost."""
    store = _side(
        trades=(
            _fill(_FillSpec("AAPL", "BUY", 10.0, 100.0)),
            _fill(_FillSpec("AAPL", "SELL", 10.0, 110.0)),
        )
    )
    (row,) = position_rows(store)
    assert (row.status, row.qty) == ("closed", 0.0)
    assert row.entry == 100.0 and row.last == 110.0  # entry avg, then exit avg
    assert row.realized == 98.0  # (1100 - 1) - (1000 + 1)


def test_unrealized_is_none_without_a_mark_never_a_guess() -> None:
    """A store-only read cannot know a mark: total P&L stays unknown, not partial."""
    store = _side(
        lots=(_lot(),), trades=(_fill(_FillSpec("AAPL", "BUY", 10.0, 100.0)),)
    )
    (row,) = position_rows(store)
    assert row.unrealized is None
    stats = scope_stats(store)
    assert (stats.unrealized_pnl, stats.total_pnl, stats.total_return) == (
        None,
        None,
        None,
    )


def test_stats_totals_realized_when_nothing_is_open() -> None:
    """With no open lot a store-only read still states a total, from the fills."""
    store = _side(
        lots=(),
        trades=(
            _fill(_FillSpec("AAPL", "BUY", 10.0, 100.0)),
            _fill(_FillSpec("AAPL", "SELL", 10.0, 110.0)),
        ),
    )
    stats = scope_stats(store)
    assert (stats.unrealized_pnl, stats.total_pnl) == (0.0, 98.0)
    assert stats.wins == 1 and stats.losses == 0


# --- (c) divergence: the report's whole reason to exist -----------------------


def _acct(key: str, symbol: str) -> AccountLot:
    """One account lot for the report fixtures (variants use ``replace``)."""
    return AccountLot(
        key=key,
        symbol=symbol,
        side="long",
        qty=10.0,
        avg_cost=100.0,
        last_price=110.0,
        market_value=1100.0,
    )


def _account(
    lots: tuple[AccountLot, ...],
    *,
    adapter: AdapterName = "sim",
    cash: float | None = 50000.0,
) -> AccountBook:
    """One account book for the report fixtures."""
    return AccountBook(
        adapter=adapter,
        account="",
        source="pf.json",
        as_of=TS,
        lots=lots,
        cash=cash,
        net_liquidation=None,
    )


def _broker() -> BrokerRead:
    """One account read: one owned lot, one foreign; S1 claims AAPL_1."""
    return BrokerRead(
        account=_account(
            (
                _acct("AAPL_1", "AAPL"),
                replace(
                    _acct("TSLA_9", "TSLA"),
                    side="short",
                    qty=5.0,
                    avg_cost=200.0,
                    last_price=190.0,
                    market_value=950.0,
                ),
            )
        ),
        ownership=(ScopeOwnership(scope="S1", lot_ids=frozenset({"AAPL_1"})),),
        adapter_net={"AAPL_1": 10.0},
    )


def _store() -> StoreSide:
    """Our store side of a report fixture: one open lot, one fill."""
    lot = OpenLot("AAPL_1", "AAPL", "long", 10.0, 100.0, None, None, "", "r1")
    return replace(
        _side(lots=(lot,)), trades=(_fill(_FillSpec("AAPL", "BUY", 10.0, 100.0)),)
    )


def _divergence(report: PfReport) -> str:
    """The report's whole divergence block, so a wording edit stays out of the test."""
    text = render_pf(report, "text")
    return text.partition("\ndivergence:")[2].strip()


def test_agreeing_books_report_no_divergence() -> None:
    """Agreement is SILENT (INV-4), and a broker lot no scope claims is FOREIGN."""
    assert (
        _divergence(PfReport(as_of=TS, stores=(_store(),), reads=(_broker(),)))
        == "none"
    )


def test_a_store_lot_the_broker_lacks_diverges_by_id() -> None:
    """A store lot the broker does not carry diverges by id, so it is not lost."""
    store = replace(
        _store(),
        lots=(OpenLot("LEGACY_1", "AAPL", "long", 10.0, 100.0, None, None, "", ""),),
    )
    read = BrokerRead(
        account=_account(()),
        ownership=(ScopeOwnership(scope="S1", lot_ids=frozenset({"LEGACY_1"})),),
        adapter_net={"LEGACY_1": 10.0},
    )
    diverged = _divergence(PfReport(as_of=TS, stores=(store,), reads=(read,)))
    assert "LEGACY_1" in diverged


def test_a_qty_edited_broker_lot_diverges_by_size() -> None:
    """A lot both books hold at different sizes is a qty divergence, not silence."""
    read = _broker()
    edited = replace(
        read,
        account=replace(
            read.account,
            lots=(replace(_acct("AAPL_1", "AAPL"), qty=99.0),),
        ),
    )
    diverged = _divergence(PfReport(as_of=TS, stores=(_store(),), reads=(edited,)))
    assert "qty mismatch" in diverged and "99" in diverged


def test_an_edited_fixture_cash_is_reported_as_a_divergence() -> None:
    """The sim broker's cash IS this scope's cash, so a mismatch is a divergence."""
    read = _broker()
    edited = replace(read, account=replace(read.account, lots=(), cash=49000.0))
    diverged = _divergence(PfReport(as_of=TS, stores=(_store(),), reads=(edited,)))
    assert "49000" in diverged and "50000" in diverged


def test_an_ibkr_scope_never_reports_a_cash_divergence() -> None:
    """The account's cash is shared by every strategy, so it is not comparable."""
    read = _broker()
    edited = replace(
        read,
        account=replace(
            read.account, adapter="ibkr", lots=read.account.lots[:1], cash=123.0
        ),
    )
    diverged = _divergence(PfReport(as_of=TS, stores=(_store(),), reads=(edited,)))
    assert diverged == "none"


# --- (e) the CLI: the resolved scope is the book a run writes ----------------


def _pf(*args: str) -> Result:
    return CliRunner().invoke(live_cli.live_pf, list(args))


def _pf_json(*args: str) -> dict[str, object]:
    """``live pf -F json`` over *args*, parsed (exit 0 asserted)."""
    result = _pf(*args, "-F", "json")
    assert result.exit_code == 0, result.output
    return cast("dict[str, object]", json.loads(result.output))


def _broker_of(doc: dict) -> dict[str, object]:
    """The report's ``broker`` block, as the JSON renders it."""
    return cast("dict[str, object]", doc["broker"])


def _lots_by_id(doc: dict) -> dict[str, dict]:
    """The broker lots keyed by their lot id (``etoro:<pid>`` / the conid)."""
    return {lot["id"]: lot for lot in cast("list[dict]", _broker_of(doc)["positions"])}


_MAPPED = (("AAPL", "3000"), ("TSLA", "3006"))
_BTC_MAPPED = (("BTC@etoro", "100000"),)


@dataclass(frozen=True)
class _EtoroPf:
    """What one eToro ``pf`` fixture seeds in the data DB and the book."""

    portfolio: str = "portfolio_with_positions.json"
    lots: tuple[LotSeed, ...] = ()
    mappings: tuple[tuple[str, str], ...] = _MAPPED
    rates: str | None = "rates.json"


def _pf_etoro(env: LivePaths, seed: _EtoroPf = _EtoroPf()) -> dict:
    """One eToro ``pf --adapter etoro -F json`` read over a seeded book."""
    seed_data_db(env.data_db, DataSeed(mappings=seed.mappings))
    ledger = SqliteLedger(env.live_db)
    for lot in seed.lots:
        seed_open_lot(ledger, "etoro_live_config", lot)
    config = write_strategy_config(env.root, symbols=["AAPL"])
    with etoro_read(seed.portfolio, rates=seed.rates) as router:
        doc = _pf_json(str(config), "--adapter", "etoro")
        assert router.calls.call_count >= 1
    return doc


def test_pf_adapter_flag_selects_the_scope(live_env: LivePaths) -> None:
    """``pf --adapter sim`` reads the SIM scope a ``run --adapter sim`` wrote."""
    ledger = SqliteLedger(live_env.live_db)
    seed_open_lot(ledger, "ibkr_live_config")
    seed_open_lot(ledger, "sim_live_config")
    config = write_strategy_config(live_env.root)
    with respx.mock(assert_all_called=False) as router:
        ibkr_routes(router)
        by_file = _pf_json(str(config))
        by_flag = _pf_json(str(config), "--adapter", "sim")

    assert cast("list[dict]", by_file["stores"])[0]["scope"] == "ibkr_live_config"
    assert cast("list[dict]", by_flag["stores"])[0]["scope"] == "sim_live_config"


def test_pf_etoro_reads_the_portfolio_and_never_reads_ibkr(
    etoro_env: LivePaths,
) -> None:
    """Regression: ``live pf --adapter etoro`` reads the demo portfolio, not IBKR."""
    report = _pf_etoro(etoro_env, _EtoroPf(lots=(LotSeed("etoro:910000001"),)))

    broker = cast("dict[str, object]", report["broker"])
    assert broker["adapter"] == "etoro"
    assert broker["cash"] == pytest.approx(129895.04)
    assert broker["net_liquidation"] is None
    by_id = {lot["id"]: lot for lot in cast("list[dict]", broker["positions"])}
    assert set(by_id) == {"etoro:910000001", "etoro:910000002"}
    assert by_id["etoro:910000001"]["owned"] is True
    assert by_id["etoro:910000001"]["symbol"] == "AAPL"
    assert by_id["etoro:910000001"]["qty"] == pytest.approx(1.5)
    assert by_id["etoro:910000002"]["owned"] is False
    assert by_id["etoro:910000002"]["side"] == "short"
    assert not any("etoro:910000002" in line for line in report["divergence"])
    # The marks come from the live rates MID, never the position's openRate.
    assert by_id["etoro:910000001"]["last_price"] == pytest.approx(705.355)
    assert by_id["etoro:910000001"]["market_value"] == pytest.approx(1.5 * 705.355)
    assert by_id["etoro:910000002"]["last_price"] == pytest.approx(640.44)
    assert not any("openRate" in w for w in cast("list[str]", broker["warnings"]))
    (row,) = cast("list[dict]", report["positions"])
    assert row["last"] == pytest.approx(705.355)
    assert row["unrealized"] == pytest.approx((705.355 - 100.0) * 10.0)


def test_pf_all_with_an_empty_store_still_reads_the_broker(
    etoro_env: LivePaths,
) -> None:
    """Regression: ``live pf --all`` reads the broker even with NO store scope."""
    seed_data_db(etoro_env.data_db, DataSeed(mappings=_MAPPED))
    SqliteLedger(etoro_env.live_db)  # migrated schema, ZERO scope rows
    with etoro_read("portfolio_with_positions.json", rates="rates.json") as router:
        report = _pf_json("--all", "--adapter", "etoro")
        assert router.calls.call_count >= 1
    assert report["divergence"] == []
    assert len(_lots_by_id(report)) == 2


def test_pf_etoro_failed_read_is_exit_1_not_a_traceback(etoro_env: LivePaths) -> None:
    """Regression: an eToro auth refusal is exit 1 with a named message."""
    config = write_strategy_config(etoro_env.root)
    with etoro_read("error_auth.json", rates=None):
        result = _pf(str(config), "--adapter", "etoro")
    assert result.exit_code == 1
    assert "etoro GET /trading/info/demo/portfolio -> 401" in result.stderr
    assert "Traceback" not in result.output


def test_pf_etoro_resolves_unmapped_position_in_memory_without_writing_mapping(
    etoro_env: LivePaths,
) -> None:
    """B2: pf reports; an unmapped instrumentID resolves in memory, zero rows written."""
    seed_data_db(etoro_env.data_db, DataSeed(symbols=(("SPY", "SMART"),)))
    ledger = SqliteLedger(etoro_env.live_db)
    seed_open_lot(ledger, "etoro_live_config", LotSeed(pid="etoro:910000001"))
    config = write_strategy_config(etoro_env.root)
    with etoro_read(
        "portfolio_equity_executed.json",
        rates="rates.json",
        instruments="instruments.json",
    ):
        result = _pf(str(config), "--adapter", "etoro")
    assert result.exit_code == 0, result.output
    assert broker_symbol_rows(etoro_env.data_db) == []


def test_pf_etoro_unmapped_id_with_instruments_401_is_exit_1_no_write(
    etoro_env: LivePaths,
) -> None:
    """Regression: an unmapped id whose instruments lookup 401s fails closed."""
    seed_data_db(etoro_env.data_db, DataSeed(symbols=(("SPY", "SMART"),)))
    config = write_strategy_config(etoro_env.root)
    with etoro_read("portfolio_equity_executed.json", instruments="error_auth.json"):
        result = _pf(str(config), "--adapter", "etoro")
    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert broker_symbol_rows(etoro_env.data_db) == []


def test_pf_etoro_missing_rate_degrades_to_open_rate_and_names_the_lot(
    etoro_env: LivePaths,
) -> None:
    """A lot with no rates row keeps openRate and is named in warnings, never a fake mark."""
    report = _pf_etoro(
        etoro_env,
        _EtoroPf(portfolio="portfolio_executed_positions.json", mappings=_BTC_MAPPED),
    )

    broker = _broker_of(report)
    by_id = _lots_by_id(report)
    assert by_id["etoro:910000001"]["last_price"] == pytest.approx(47957.95)
    assert by_id["etoro:910000002"]["last_price"] == pytest.approx(47959.21)
    warnings = cast("list[str]", broker["warnings"])
    assert any("no live rate for BTC@etoro (etoro:910000001)" in w for w in warnings)


def test_pf_etoro_failed_rates_read_degrades_every_lot_to_open_rate(
    etoro_env: LivePaths,
) -> None:
    """S1: a failed rates GET is exit 0, every lot keeps open_rate, warning says so."""
    seed_data_db(etoro_env.data_db, DataSeed(mappings=_MAPPED))
    config = write_strategy_config(etoro_env.root, symbols=["AAPL"])
    down = payload("etoro_rates_down.json")
    with etoro_read("portfolio_with_positions.json", rates="rates.json") as router:
        router.get(ETORO_RATES).mock(return_value=httpx.Response(500, json=down))
        result = _pf(str(config), "--adapter", "etoro", "-F", "json")
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    broker = _broker_of(report)
    by_id = _lots_by_id(report)
    assert by_id["etoro:910000001"]["last_price"] == pytest.approx(500.0)
    assert by_id["etoro:910000002"]["last_price"] == pytest.approx(10.0)
    warnings = cast("list[str]", broker["warnings"])
    assert any(
        "etoro rates read failed" in w and "openRate (entry)" in w for w in warnings
    )
    assert "Traceback" not in result.output


def test_pf_etoro_queued_orders_stay_a_warning_not_a_table(
    etoro_env: LivePaths,
) -> None:
    """Q-B: queued ordersForOpen rows surface as a warning, never as working orders."""
    report = _pf_etoro(
        etoro_env, _EtoroPf(portfolio="portfolio_orders_for_open.json", rates=None)
    )

    broker = cast("dict[str, object]", report["broker"])
    assert broker["working_orders"] == []
    assert broker["ours_orders"] == []
    assert any("ordersForOpen" in w for w in cast("list[str]", broker["warnings"]))


def test_pf_etoro_armed_stop_loss_and_take_profit_reach_the_display(
    etoro_env: LivePaths,
) -> None:
    """Regression: live pf now carries the eToro portfolio's attached SL/TP."""
    report = _pf_etoro(
        etoro_env,
        _EtoroPf(
            portfolio="portfolio_executed_armed.json",
            lots=(LotSeed("etoro:910000003", symbol="BTC@etoro"),),
            mappings=_BTC_MAPPED,
        ),
    )

    (lot,) = cast("list[dict]", cast("dict", report["broker"])["positions"])
    assert lot["stop_loss"] == pytest.approx(43170.44)
    assert lot["take_profit"] == pytest.approx(48447.1)
    (row,) = cast("list[dict]", report["positions"])
    assert row["symbol"] == "BTC@etoro"
    assert row["stop_loss"] == pytest.approx(43170.44)
    assert row["take_profit"] == pytest.approx(48447.1)


def test_pf_etoro_sentinel_stop_loss_and_take_profit_stay_none(
    etoro_env: LivePaths,
) -> None:
    """Fail-closed: captured near-zero SL sentinels (0.01/0.21) never display as levels."""
    report = _pf_etoro(
        etoro_env,
        _EtoroPf(portfolio="portfolio_executed_positions.json", mappings=_BTC_MAPPED),
    )

    positions = cast("list[dict]", cast("dict", report["broker"])["positions"])
    assert positions
    assert all(
        lot["stop_loss"] is None and lot["take_profit"] is None for lot in positions
    )


def test_etoro_cycle_unresolved_position_read_fails_with_zero_posts(
    etoro_env: LivePaths,
) -> None:
    """Regression: the cycle reader fails closed before placement — zero POSTs."""
    import asyncio

    from src.live.adapters.etoro.adapter import EtoroClient, build_etoro_adapter
    from src.live.result import Err
    from src.live.types import AdapterBuildRequest, OrderIntent

    seed_data_db(etoro_env.data_db, DataSeed(symbols=(("SPY", "SMART"),)))
    config = write_strategy_config(etoro_env.root, symbols=["SPY"])
    adapter = build_etoro_adapter(
        AdapterBuildRequest(
            cfg=load_strat_config(config),
            scope="etoro_live_config",
            ledger=SqliteLedger(etoro_env.live_db),
            dry_run=False,
            log=lambda _m: None,
        ),
        client=EtoroClient(public_key="public", user_key="user"),
        data_db_path=etoro_env.data_db,
    )
    intent = OrderIntent(
        symbol="SPY", action=ActionType.long, qty=1.0, ref_price=500.0, reason="open"
    )
    with etoro_read(
        "portfolio_equity_executed.json", instruments="error_auth.json"
    ) as router:
        post_route = router.post(url__regex=".*").mock(return_value=httpx.Response(599))
        result = asyncio.run(adapter.place_cohort(book(cash=10_000.0), (intent,)))
        assert post_route.call_count == 0
    assert isinstance(result, Err)


def test_pf_all_compares_each_sim_scope_to_its_own_book(live_env: LivePaths) -> None:
    """R: two sim scopes each compare to their own JSON book, never stores[0]."""
    from src.live.adapters.sim.store import SimBook, SimBookStore

    ledger = SqliteLedger(live_env.live_db)
    store = SimBookStore(live_env.root / "sim_broker.json")
    books = (
        ("sim_a", "LOTA", "AAPL", 10.0, 100.0),
        ("sim_b", "LOTB", "MSFT", 2.0, 100.0),
    )
    for scope, pid, symbol, qty, price in books:
        seed_open_lot(ledger, scope, LotSeed(pid, symbol=symbol, qty=qty, price=price))
        store.write(
            scope,
            SimBook(
                account="SIM",
                summary={"totalcashvalue": {"amount": ledger.cash_of(scope, 0.0)}},
                positions=(
                    {
                        "conid": 1,
                        "position_id": pid,
                        "contractDesc": symbol,
                        "position": qty,
                        "avgCost": price,
                        "mktPrice": price,
                        "side": "long",
                    },
                ),
            ),
        )
    report = _pf_json("--all", "--adapter", "sim")
    assert report["divergence"] == []


def test_two_ibkr_scopes_sharing_a_conid_agree_with_the_account_sum(
    live_env: LivePaths,
) -> None:
    """R: a shared conid nets across scopes, so the account holding the sum agrees."""
    ledger = SqliteLedger(live_env.live_db)
    seed_open_lot(ledger, "ibkr_a", LotSeed("265598", qty=10.0))
    seed_open_lot(ledger, "ibkr_b", LotSeed("265598", qty=10.0))
    with respx.mock(assert_all_called=False) as router:
        ibkr_routes(
            router, _ibkr_position(_IbkrPositionSpec(265598, "AAPL", 20, 100.0, 110.0))
        )
        report = _pf_json("--all", "--adapter", "ibkr")
    assert report["divergence"] == []


@dataclass(frozen=True)
class _IbkrPositionSpec:
    """One captured-shape IBKR position row: conid, symbol, size, cost, mark."""

    conid: int
    symbol: str
    qty: float
    avg_cost: float
    mark: float


def _ibkr_position(spec: _IbkrPositionSpec) -> tuple[dict[str, object], ...]:
    """The captured-shape IBKR position row *spec* describes."""
    return (
        {
            "acctId": "DU1",
            "conid": spec.conid,
            "contractDesc": spec.symbol,
            "position": spec.qty,
            "avgCost": spec.avg_cost,
            "mktPrice": spec.mark,
            "currency": "USD",
        },
    )


def test_pf_all_covers_only_the_resolved_adapters_own_scopes(
    live_env: LivePaths,
) -> None:
    """``pf --all --adapter sim`` never shows another adapter's scope or book."""
    from src.live.adapters.sim.store import SimBook, SimBookStore

    ledger = SqliteLedger(live_env.live_db)
    seed_open_lot(ledger, "sim_a", LotSeed("LOTSIM", qty=10.0))
    seed_open_lot(ledger, "etoro_b", LotSeed("etoro:910000001", qty=1.5))
    SimBookStore(live_env.root / "sim_broker.json").write(
        "sim_a",
        SimBook(
            account="SIM",
            summary={"totalcashvalue": {"amount": ledger.cash_of("sim_a", 0.0)}},
            positions=(
                {
                    "conid": 1,
                    "position_id": "LOTSIM",
                    "contractDesc": "AAPL",
                    "position": 10.0,
                    "avgCost": 100.0,
                    "mktPrice": 100.0,
                    "side": "long",
                },
            ),
        ),
    )
    report = _pf_json("--all", "--adapter", "sim")
    assert [row["scope"] for row in cast("list[dict]", report["stores"])] == ["sim_a"]
    assert report["divergence"] == []


def test_pf_ibkr_positions_show_bracket_levels_from_the_resting_legs(
    live_env: LivePaths,
) -> None:
    """Regression: on IBKR the resting legs supply the position's sl/tp cells."""
    ledger = SqliteLedger(live_env.live_db)
    seed_open_lot(ledger, "ibkr_live_config", LotSeed("4392", symbol="AME", qty=13.0))
    positions = _ibkr_position(_IbkrPositionSpec(4392, "AME", 13, 238.0, 237.68))
    with respx.mock(assert_all_called=False) as router:
        ibkr_routes(router, positions, _captured_legs())
        report = _pf_json("--all", "--adapter", "ibkr")
    (lot,) = cast("list[dict]", cast("dict", report["broker"])["positions"])
    assert (lot["stop_loss"], lot["take_profit"]) == (224.87, 261.48)
    (row,) = cast("list[dict]", report["positions"])
    assert (row["stop_loss"], row["take_profit"]) == (224.87, 261.48)
    assert len(cast("list", cast("dict", report["broker"])["working_orders"])) == 2


def _captured_legs() -> tuple[Mapping[str, object], ...]:
    """The resting stop + limit legs one open lot carries, in the gateway's shape."""
    tag = scope_tag("ibkr_live_config")
    return (
        {
            "order_ref": f"{tag}-a",
            "orderId": "101",
            "conid": 4392,
            "ticker": "AME",
            "side": "SELL",
            "order_status": "PreSubmitted",
            "orderType": "Stop",
            "stop_price": 224.87,
        },
        {
            "order_ref": f"{tag}-b",
            "orderId": "102",
            "conid": 4392,
            "ticker": "AME",
            "side": "SELL",
            "order_status": "Submitted",
            "orderType": "Limit",
            "price": 261.48,
        },
    )
