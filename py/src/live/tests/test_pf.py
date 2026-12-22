"""Critical-path tests for the side-by-side pf view.

``pf.py`` is a display layer, so this file keeps only the tests that pin a NUMBER
(cash, P&L, realized/unrealized) or a DIVERGENCE that would be wrong if the code
were broken. Rendering, layout and JSON-shape assertions are deliberately absent.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, cast

import pandas as pd
import pytest
import respx
from click.testing import CliRunner
from httpx import Response

from src.bt.state import ActionType, FillEvent
from src.data.db import get_connection
from src.db.models.broker_symbol import BROKER_SYMBOL_DDL
from src.exec.refs import scope_tag
from src.live import cli as live_cli
from src.live.book import (
    AccountBook,
    AccountLot,
    OpenLot,
    ScopeOwnership,
)
from src.live.cli import _legacy_scopes, load_strat_config
from src.live.identity import WorkingOrder
from src.live.ledger import ExecutionRecord, SqliteLedger, StrategySeed
from src.live.pf import (
    BrokerRead,
    PfReport,
    StoreSide,
    position_rows,
    render_pf,
    scope_stats,
)
from src.live.pure import OrderResult, intent_to_signal
from src.live.scope import AdapterName
from src.live.types import AdapterBuildRequest, LiveConfig, OrderIntent

TS: pd.Timestamp = cast(pd.Timestamp, pd.Timestamp("2024-06-03T15:00:00Z"))

BASE_CONFIG = {
    "name": "pf_test",
    "strategy_type": "vwatr_div_dsl",
    "symbols": ["AAPL"],
    "initial_capital": 50000,
    "commission": 0.05,
    "warmup": "300d",
    "trading_start": "2020-09-01",
    "trading_end": "2026-09-01",
    "bars": ["1d"],
    "strategy_params": {"vwatr_period": 14},
}


_SCOPE = "pf_test"


# --- (a) reading the store: numbers, fail-loud reads, ownership ----------------


def test_strategies_of_raises_on_a_shape_drifted_table(tmp_path: Path) -> None:
    """Only a MISSING table is empty; a drifted one must fail loudly."""
    from src.live.ledger import LedgerReadError

    db = tmp_path / "drift.sqlite"
    with get_connection(db) as con:
        con.execute("CREATE TABLE live_strategy (strategy_id TEXT, wrong INTEGER)")
    with pytest.raises(LedgerReadError):
        SqliteLedger(db).strategies_of("S1")


def test_scopes_of_store_raises_on_a_shape_drifted_table(tmp_path: Path) -> None:
    """Only a MISSING table is skipped; a drifted one must fail loudly."""
    from src.live.ledger import LedgerReadError

    db = tmp_path / "drift.sqlite"
    with get_connection(db) as con:
        con.execute("CREATE TABLE live_execution (wrong INTEGER)")  # no ``scope``
    with pytest.raises(LedgerReadError):
        SqliteLedger(db).scopes_of_store()


# --- (b) money math: position_rows / scope_stats ------------------------------


@dataclass(frozen=True)
class _FillSpec:
    """One stored fill fixture's symbol/side/size/price/commission."""

    symbol: str
    side: str
    qty: float
    price: float
    commission: float = 1.0


def _fill(spec: _FillSpec) -> ExecutionRecord:
    """One stored fill with the cash delta its price and commission imply."""
    cost = spec.qty * spec.price
    delta = -(cost + spec.commission) if spec.side == "BUY" else cost - spec.commission
    return ExecutionRecord(
        scope="S1",
        execution_id=f"e{spec.side}{spec.qty}",
        conid=1,
        symbol=spec.symbol,
        side=spec.side,
        qty=spec.qty,
        price=spec.price,
        commission=spec.commission,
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


def _store(scope: str = "S1") -> StoreSide:
    """Our store side of a report fixture: one open lot, one fill."""
    return StoreSide(
        scope=scope,
        db_path="/tmp/l.sqlite",
        strategy_rows=(),
        cash=50000.0,
        initial_capital=50000.0,
        lots=(OpenLot("AAPL_1", "AAPL", "long", 10.0, 100.0, None, None, "", "r1"),),
        trades=(
            ExecutionRecord(
                scope=scope,
                execution_id="e1",
                conid=265598,
                symbol="AAPL",
                side="BUY",
                qty=10.0,
                price=100.0,
                commission=1.0,
                cash_delta=-1001.0,
                ts=TS,
            ),
        ),
    )


def _divergence(report: PfReport) -> str:
    """The report's whole divergence block, so a wording edit stays out of the test."""
    text = render_pf(report, "text")
    return text.partition("\ndivergence:")[2].strip()


def test_render_pf_text_reports_no_divergence() -> None:
    """Agreement is SILENT: a matching book reports no divergence (INV-4).

    The broker's unowned lot is foreign (its own row), never a divergence.
    """
    assert (
        _divergence(PfReport(as_of=TS, stores=(_store(),), reads=(_broker(),)))
        == "none"
    )


def test_a_foreign_lot_is_not_a_divergence() -> None:
    """A broker lot no scope claims is foreign by definition, never a divergence."""
    report = PfReport(as_of=TS, stores=(_store(),), reads=(_broker(),))
    assert _divergence(report) == "none"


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


# --- (d) CLI pf: the resolved scope is the book a run writes ------------------


def _cfg(tmp_path: Path, **live_keys: object) -> LiveConfig:
    target = tmp_path / "cfg.json"
    target.write_text(json.dumps({**BASE_CONFIG, **live_keys}))
    return load_strat_config(str(target))


@dataclass(frozen=True)
class _SeedLotSpec:
    """The stored-open-fill fixture's lot id, symbol, size and price."""

    pid: str = "L1"
    symbol: str = "AAPL"
    qty: float = 10.0
    price: float = 100.0


_SEED_LOT = _SeedLotSpec()


def _seed_open_lot(
    ledger: SqliteLedger,
    scope: str,
    spec: _SeedLotSpec = _SEED_LOT,
) -> None:
    """One stored open fill, so the scope holds a lot in its fill fold."""
    intent = OrderIntent(
        symbol=spec.symbol,
        action=ActionType.long,
        qty=spec.qty,
        ref_price=spec.price,
        reason="seed",
    )
    result = OrderResult(
        intent=intent,
        fill=FillEvent(
            signal=intent_to_signal(intent, TS),
            filled_qty=spec.qty,
            executed_price=spec.price,
            commission=0.0,
            slippage=0.0,
            timestamp=TS,
        ),
        ok=True,
        position_id=spec.pid,
    )
    ledger.record_results(scope, (result,), TS)


def test_pf_adapter_flag_selects_the_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``pf --adapter sim`` reads the SIM scope a ``run --adapter sim`` wrote.

    The bug: the flag only chose the broker to READ, not the scope, so a sim run
    followed by ``pf --adapter sim`` reported the config's default (ibkr) scope.
    Driven through the real CLI over a temp ledger (HTTP at the edge only).
    """
    import respx
    from httpx import Response

    from src.live.tests.ledgers import live_ledger

    monkeypatch.setattr("src.db.path.LIVE_DB_PATH", tmp_path / "live.db")
    settings = tmp_path / "config.toml"
    settings.write_text("")  # no [live] table: the config's adapter defaults to ibkr
    monkeypatch.setattr("src.config.CONFIG_PATH", settings)
    monkeypatch.delenv("IBKR_ACCOUNT", raising=False)
    monkeypatch.delenv("IBKR_GATEWAY_URL", raising=False)
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(BASE_CONFIG))
    ledger = live_ledger(tmp_path / "live.db")
    _seed_open_lot(ledger, "ibkr_cfg")
    _seed_open_lot(ledger, "sim_cfg")

    base = "https://localhost:5000/v1/api/"
    with respx.mock(assert_all_called=False) as router:
        router.get(f"{base}iserver/accounts").mock(
            return_value=Response(200, json=["DU1"])
        )
        router.get(f"{base}portfolio/DU1/summary").mock(
            return_value=Response(200, json={})
        )
        router.post(f"{base}portfolio/DU1/positions/invalidate").mock(
            return_value=Response(200, json={})
        )
        router.get(f"{base}portfolio/DU1/positions/0").mock(
            return_value=Response(200, json=[])
        )
        router.get(f"{base}iserver/account/orders").mock(
            return_value=Response(200, json={"orders": []})
        )
        runner = CliRunner()
        by_file = runner.invoke(live_cli.live_pf, [str(path), "-F", "json"])
        by_flag = runner.invoke(
            live_cli.live_pf, [str(path), "-F", "json", "--adapter", "sim"]
        )

    assert by_file.exit_code == 0, by_file.output
    assert json.loads(by_file.output)["stores"][0]["scope"] == "ibkr_cfg"
    assert by_flag.exit_code == 0, by_flag.output
    assert json.loads(by_flag.output)["stores"][0]["scope"] == "sim_cfg"


def _etoro_fixture(name: str) -> tuple[int, object]:
    """A captured eToro fixture's ``(status, body)`` pair."""
    path = (
        Path(__file__).resolve().parents[1]
        / "adapters"
        / "etoro"
        / "tests"
        / "fixtures"
        / name
    )
    doc = json.loads(path.read_text())
    return int(doc["status"]), doc["body"]


_ETORO_PORTFOLIO = "https://public-api.etoro.com/api/v1/trading/info/demo/portfolio"
_ETORO_INSTRUMENTS = "https://public-api.etoro.com/api/v1/market-data/instruments"
_ETORO_RATES = "https://public-api.etoro.com/api/v1/market-data/instruments/rates"


@dataclass(frozen=True)
class _EtoroSeedSpec:
    """The eToro PF fixture's mapping and symbol rows."""

    mappings: tuple[tuple[str, str], ...] = (("AAPL", "3000"), ("TSLA", "3006"))
    symbols: tuple[str, ...] = ()


_ETORO_SEED = _EtoroSeedSpec()


def _seed_etoro_reverse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spec: _EtoroSeedSpec = _ETORO_SEED,
) -> Path:
    """Point the data DB at a temp file with the real ``broker_symbol`` DDL.

    *mappings* are pre-bound ``(ticker, broker_id)`` rows; *symbols* seeds
    ``symbol`` rows so the seed tool's orphan check can accept an auto-resolution.
    """
    data_db = tmp_path / "data.sqlite"
    conn = sqlite3.connect(data_db)
    conn.execute(
        "CREATE TABLE symbol (conid INTEGER PRIMARY KEY, ticker TEXT NOT NULL,"
        " name TEXT, market TEXT NOT NULL, currency TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE candle (conid INTEGER NOT NULL, ticker TEXT NOT NULL,"
        " timestamp INTEGER NOT NULL, open REAL, high REAL, low REAL,"
        " close REAL, volume REAL)"
    )
    conn.execute(BROKER_SYMBOL_DDL)
    conn.executemany(
        "INSERT INTO symbol (conid, ticker, name, market, currency)"
        " VALUES (?, ?, NULL, 'SMART', 'USD')",
        [(i, symbol) for i, symbol in enumerate(spec.symbols, start=1)],
    )
    conn.executemany(
        "INSERT INTO broker_symbol (broker, ticker, broker_id, updated_at, source)"
        " VALUES ('etoro', ?, ?, 't', 'capture:2026-01-01')",
        spec.mappings,
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr("src.db.path.DEFAULT_DB_PATH", data_db)
    return data_db


def _seed_etoro_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spec: _EtoroSeedSpec = _ETORO_SEED,
) -> Path:
    """Temp live/data DBs, eToro credentials and an empty config.toml; cfg path."""
    monkeypatch.setattr("src.db.path.LIVE_DB_PATH", tmp_path / "live.db")
    _seed_etoro_reverse(tmp_path, monkeypatch, spec)
    monkeypatch.setenv("ETORO_PUBLIC_KEY", "public")
    monkeypatch.setenv("ETORO_API_KEY", "user")
    settings = tmp_path / "config.toml"
    settings.write_text("")
    monkeypatch.setattr("src.config.CONFIG_PATH", settings)
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(BASE_CONFIG))
    return path


def test_pf_etoro_reads_the_portfolio_and_never_reads_ibkr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: ``live pf --adapter etoro`` reads the demo portfolio, not IBKR.

    Pinned over the captured portfolio fixture: the lots come back keyed by their
    ``etoro:<pid>`` ids, only the lot our fill fold holds is ``owned`` and the
    other is a foreign row with no divergence line for it. No IBKR route is
    mocked, so any IBKR read would fail the run at the HTTP edge.
    """
    import respx
    from httpx import Response

    from src.live.tests.ledgers import live_ledger

    path = _seed_etoro_env(tmp_path, monkeypatch)
    ledger = live_ledger(tmp_path / "live.db")
    _seed_open_lot(ledger, "etoro_cfg", _SeedLotSpec(pid="etoro:910000001"))
    status, body = _etoro_fixture("portfolio_with_positions.json")
    rate_status, rate_body = _etoro_fixture("rates.json")
    runner = CliRunner()
    with respx.mock(assert_all_called=False) as router:
        route = router.get(_ETORO_PORTFOLIO).mock(
            return_value=Response(status, json=body)
        )
        router.get(_ETORO_RATES).mock(
            return_value=Response(rate_status, json=rate_body)
        )
        result = runner.invoke(
            live_cli.live_pf, [str(path), "--adapter", "etoro", "-F", "json"]
        )
        assert route.call_count == 1

    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    broker = report["broker"]
    assert broker["adapter"] == "etoro"
    assert broker["cash"] == pytest.approx(129895.04)
    assert broker["net_liquidation"] is None
    by_id = {lot["id"]: lot for lot in broker["positions"]}
    assert set(by_id) == {"etoro:910000001", "etoro:910000002"}
    assert by_id["etoro:910000001"]["owned"] is True
    assert by_id["etoro:910000001"]["symbol"] == "AAPL"
    assert by_id["etoro:910000001"]["qty"] == pytest.approx(1.5)
    assert by_id["etoro:910000002"]["owned"] is False
    assert by_id["etoro:910000002"]["side"] == "short"
    assert not any("etoro:910000002" in line for line in report["divergence"])


def _foreign_cells(output: str) -> list[list[str]]:
    """The rendered ``foreign`` position rows, split into cells."""
    return [line.split() for line in output.splitlines() if " foreign " in line]


def test_pf_all_with_an_empty_store_still_reads_the_broker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: ``live pf --all`` reads the broker even with NO store scope.

    The bug: the broker read was gated on the store yielding scopes, so an empty
    live store rendered ``positions: none`` / ``divergence: - (broker not read)``
    and hid the demo account's lots entirely. Pinned over the captured portfolio
    fixture: the portfolio GET is made, every account lot is a ``foreign`` row
    with ``owner=none``, nothing diverges, exit 0.
    """
    import respx
    from httpx import Response

    from src.live.tests.ledgers import live_ledger

    _seed_etoro_env(tmp_path, monkeypatch)
    live_ledger(tmp_path / "live.db")  # migrated schema, ZERO scope rows
    status, body = _etoro_fixture("portfolio_with_positions.json")
    rate_status, rate_body = _etoro_fixture("rates.json")
    runner = CliRunner()
    with respx.mock(assert_all_called=False) as router:
        route = router.get(_ETORO_PORTFOLIO).mock(
            return_value=Response(status, json=body)
        )
        router.get(_ETORO_RATES).mock(
            return_value=Response(rate_status, json=rate_body)
        )
        result = runner.invoke(live_cli.live_pf, ["--all", "--adapter", "etoro"])
        assert route.call_count == 1

    assert result.exit_code == 0, result.output
    assert "broker not read" not in result.output
    assert "divergence: none" in result.output
    foreign = _foreign_cells(result.output)
    assert len(foreign) == 2
    assert all(cells[-1] == "none" for cells in foreign)
    assert "adapter=etoro" in result.output
    assert "net_liq" not in result.output  # eToro states no net liquidation


def test_pf_watch_with_an_empty_store_still_renders_the_broker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a watch tick with no scope still reads + renders the broker.

    Same hole as the one-shot report, on the per-tick ``_store_and_broker``
    path: the clock seam ends the watch after one tick, which must have made the
    portfolio GET and printed the foreign rows, exit 0 (Ctrl-C).
    """
    import time

    import respx
    from httpx import Response

    from src.live.tests.ledgers import live_ledger

    _seed_etoro_env(tmp_path, monkeypatch)
    live_ledger(tmp_path / "live.db")  # migrated schema, ZERO scope rows
    slept: list[float] = []

    def end_sleep(seconds: float) -> None:
        slept.append(seconds)
        raise KeyboardInterrupt

    monkeypatch.setattr(time, "sleep", end_sleep)
    status, body = _etoro_fixture("portfolio_with_positions.json")
    rate_status, rate_body = _etoro_fixture("rates.json")
    runner = CliRunner()
    with respx.mock(assert_all_called=False) as router:
        route = router.get(_ETORO_PORTFOLIO).mock(
            return_value=Response(status, json=body)
        )
        router.get(_ETORO_RATES).mock(
            return_value=Response(rate_status, json=rate_body)
        )
        result = runner.invoke(
            live_cli.live_pf,
            ["--all", "--watch", "0.01", "--adapter", "etoro"],
        )
        assert route.call_count == 1
    assert result.exit_code == 0, result.output
    assert slept == [0.01]
    assert len(_foreign_cells(result.output)) == 2


def test_pf_etoro_failed_read_is_exit_1_not_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: an eToro auth refusal is exit 1 with a named message.

    Served from the captured ``error_auth.json`` fixture (401): the CLI must map
    ``EtoroError`` to the typed session failure, never a Python traceback.
    """
    import respx
    from httpx import Response

    path = _seed_etoro_env(tmp_path, monkeypatch)
    status, body = _etoro_fixture("error_auth.json")
    runner = CliRunner()
    with respx.mock(assert_all_called=False) as router:
        router.get(_ETORO_PORTFOLIO).mock(return_value=Response(status, json=body))
        result = runner.invoke(live_cli.live_pf, [str(path), "--adapter", "etoro"])
    assert result.exit_code == 1
    assert "etoro GET /trading/info/demo/portfolio -> 401" in result.stderr
    assert "Traceback" not in result.output


def test_pf_watch_etoro_rereads_the_portfolio_per_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: ``live pf --watch --adapter etoro`` reads the portfolio per tick.

    The clock seam ends the watch after one tick: the portfolio GET must have
    been made (a watch path that skipped etoro would make none) and the run must
    exit 0 (Ctrl-C), not the old refusal's exit 1.
    """
    import time

    import respx
    from httpx import Response

    from src.live.tests.ledgers import live_ledger

    path = _seed_etoro_env(tmp_path, monkeypatch)
    ledger = live_ledger(tmp_path / "live.db")
    _seed_open_lot(ledger, "etoro_cfg", _SeedLotSpec(pid="etoro:910000001"))
    slept: list[float] = []

    def end_sleep(seconds: float) -> None:
        slept.append(seconds)
        raise KeyboardInterrupt

    monkeypatch.setattr(time, "sleep", end_sleep)
    status, body = _etoro_fixture("portfolio_with_positions.json")
    rate_status, rate_body = _etoro_fixture("rates.json")
    runner = CliRunner()
    with respx.mock(assert_all_called=False) as router:
        route = router.get(_ETORO_PORTFOLIO).mock(
            return_value=Response(status, json=body)
        )
        router.get(_ETORO_RATES).mock(
            return_value=Response(rate_status, json=rate_body)
        )
        result = runner.invoke(
            live_cli.live_pf,
            [str(path), "--watch", "0.01", "--adapter", "etoro"],
        )
        assert route.call_count == 1
    assert result.exit_code == 0, result.output
    assert slept == [0.01]
    assert "adapter=etoro" in result.output


def test_pf_etoro_resolves_unmapped_position_in_memory_without_writing_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B2: pf reports; an unmapped instrumentID resolves in memory, zero rows written."""
    import respx
    from httpx import Response

    from src.live.tests.ledgers import live_ledger

    path = _seed_etoro_env(
        tmp_path, monkeypatch, _EtoroSeedSpec(mappings=(), symbols=("SPY",))
    )
    ledger = live_ledger(tmp_path / "live.db")
    _seed_open_lot(ledger, "etoro_cfg", _SeedLotSpec(pid="etoro:910000001"))
    status, body = _etoro_fixture("portfolio_equity_executed.json")
    inst_status, inst_body = _etoro_fixture("instruments.json")
    rate_status, rate_body = _etoro_fixture("rates.json")
    runner = CliRunner()
    with respx.mock(assert_all_called=False) as router:
        router.get(_ETORO_PORTFOLIO).mock(return_value=Response(status, json=body))
        router.get(_ETORO_INSTRUMENTS).mock(
            return_value=Response(inst_status, json=inst_body)
        )
        router.get(_ETORO_RATES).mock(
            return_value=Response(rate_status, json=rate_body)
        )
        result = runner.invoke(live_cli.live_pf, [str(path), "--adapter", "etoro"])
    assert result.exit_code == 0, result.output
    assert "SPY" in result.output
    assert "etoro:910000001" in result.output
    assert "ETORO#" not in result.output
    conn = sqlite3.connect(tmp_path / "data.sqlite")
    try:
        rows = conn.execute(
            "SELECT broker, ticker, broker_id, source FROM broker_symbol"
        ).fetchall()
    finally:
        conn.close()
    assert rows == []


def test_pf_etoro_unmapped_id_with_instruments_401_is_exit_1_no_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: an unmapped id whose instruments lookup 401s fails closed.

    Exit 1 with the id named, no broker_symbol row written and no ``ETORO#``
    placeholder in the output.
    """
    import respx
    from httpx import Response

    path = _seed_etoro_env(
        tmp_path, monkeypatch, _EtoroSeedSpec(mappings=(), symbols=("SPY",))
    )
    status, body = _etoro_fixture("portfolio_equity_executed.json")
    err_status, err_body = _etoro_fixture("error_auth.json")
    runner = CliRunner()
    with respx.mock(assert_all_called=False) as router:
        router.get(_ETORO_PORTFOLIO).mock(return_value=Response(status, json=body))
        router.get(_ETORO_INSTRUMENTS).mock(
            return_value=Response(err_status, json=err_body)
        )
        result = runner.invoke(live_cli.live_pf, [str(path), "--adapter", "etoro"])
    assert result.exit_code == 1
    assert "3000" in result.stderr
    assert "Traceback" not in result.output
    assert "ETORO#" not in result.output
    assert "ETORO#" not in result.stderr
    conn = sqlite3.connect(tmp_path / "data.sqlite")
    try:
        count = conn.execute("SELECT COUNT(*) FROM broker_symbol").fetchone()[0]
    finally:
        conn.close()
    assert count == 0


@pytest.mark.asyncio
async def test_etoro_cycle_unresolved_position_read_fails_with_zero_posts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: the cycle reader fails closed before placement — zero POSTs."""
    import respx
    from httpx import Response

    from src.bt.state import PortfolioState
    from src.live.adapters.etoro.adapter import EtoroClient, build_etoro_adapter
    from src.live.result import Err
    from src.live.tests.ledgers import live_ledger

    path = _seed_etoro_env(
        tmp_path, monkeypatch, _EtoroSeedSpec(mappings=(), symbols=("SPY",))
    )
    status, body = _etoro_fixture("portfolio_equity_executed.json")
    err_status, err_body = _etoro_fixture("error_auth.json")
    adapter = build_etoro_adapter(
        AdapterBuildRequest(
            cfg=load_strat_config(str(path)),
            scope="etoro_cfg",
            ledger=live_ledger(tmp_path / "live.db"),
            dry_run=False,
            log=lambda _m: None,
        ),
        client=EtoroClient(public_key="public", user_key="user"),
        data_db_path=tmp_path / "data.sqlite",
    )
    book = PortfolioState(
        cash=10_000.0,
        positions={},
        trades=(),
        equity_curve=(),
        initial_capital=10_000.0,
    )
    intent = OrderIntent(
        symbol="SPY", action=ActionType.long, qty=1.0, ref_price=500.0, reason="open"
    )
    with respx.mock(assert_all_called=False) as router:
        router.get(_ETORO_PORTFOLIO).mock(return_value=Response(status, json=body))
        router.get(_ETORO_INSTRUMENTS).mock(
            return_value=Response(err_status, json=err_body)
        )
        post_route = router.post(url__regex=".*").mock(return_value=Response(599))
        result = await adapter.place_cohort(book, (intent,))
        assert post_route.call_count == 0
    assert isinstance(result, Err)
    assert "3000" in result.error.message
    assert "ETORO#" not in result.error.message


# --- (e) sim broker side reads the store's own account rows -------------------


def test_legacy_scopes_lists_only_legacy_shape(tmp_path: Path) -> None:
    """Cats 5/6: legacy ``<adapter>_<name>_<8hex>`` listed; filename scopes not."""
    from src.live.tests.ledgers import live_ledger

    ledger = live_ledger(tmp_path / "live.db")
    ledger.ensure_strategy(
        StrategySeed(
            strategy_id="h1",
            scope="ibkr_old_deadbeef",
            name="old",
            initial_capital=1000.0,
        )
    )
    ledger.ensure_strategy(
        StrategySeed(
            strategy_id="h2",
            scope="ibkr_strat",
            name="strat",
            initial_capital=1000.0,
        )
    )
    ledger.ensure_strategy(
        StrategySeed(
            strategy_id="h3",
            scope="sim_other_cafebabe",
            name="other",
            initial_capital=1000.0,
        )
    )
    assert _legacy_scopes(ledger) == ("ibkr_old_deadbeef", "sim_other_cafebabe")


# --- (f) eToro marks from rates(), the honest fallback, queued-order warning ---


def test_pf_etoro_marks_come_from_the_live_rates_mid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P4: last/market_value/unrealized use the rates mid, not openRate."""
    import respx
    from httpx import Response

    from src.live.tests.ledgers import live_ledger

    path = _seed_etoro_env(tmp_path, monkeypatch)
    ledger = live_ledger(tmp_path / "live.db")
    _seed_open_lot(ledger, "etoro_cfg", _SeedLotSpec(pid="etoro:910000001"))
    status, body = _etoro_fixture("portfolio_with_positions.json")
    rate_status, rate_body = _etoro_fixture("rates.json")
    runner = CliRunner()
    with respx.mock(assert_all_called=False) as router:
        router.get(_ETORO_PORTFOLIO).mock(return_value=Response(status, json=body))
        router.get(_ETORO_RATES).mock(
            return_value=Response(rate_status, json=rate_body)
        )
        result = runner.invoke(
            live_cli.live_pf, [str(path), "--adapter", "etoro", "-F", "json"]
        )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    by_id = {lot["id"]: lot for lot in report["broker"]["positions"]}
    aapl = by_id["etoro:910000001"]
    tsla = by_id["etoro:910000002"]
    assert aapl["last_price"] == pytest.approx(705.355)  # (705.35 + 705.36) / 2
    assert aapl["market_value"] == pytest.approx(1.5 * 705.355)
    assert tsla["last_price"] == pytest.approx(640.44)  # (640.4 + 640.48) / 2
    assert not any("openRate" in w for w in report["broker"]["warnings"])
    (row,) = [r for r in report["positions"] if r["scope"] == "etoro_cfg"]
    assert row["last"] == pytest.approx(705.355)
    assert row["unrealized"] == pytest.approx((705.355 - 100.0) * 10.0)


def test_pf_etoro_missing_rate_degrades_to_open_rate_and_names_the_lot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lot with no rates row keeps openRate and is named in warnings, never a fake mark."""
    import respx
    from httpx import Response

    from src.live.tests.ledgers import live_ledger

    path = _seed_etoro_env(
        tmp_path, monkeypatch, _EtoroSeedSpec(mappings=(("BTC@etoro", "100000"),))
    )
    live_ledger(tmp_path / "live.db")
    status, body = _etoro_fixture("portfolio_executed_positions.json")
    rate_status, rate_body = _etoro_fixture("rates.json")
    runner = CliRunner()
    with respx.mock(assert_all_called=False) as router:
        router.get(_ETORO_PORTFOLIO).mock(return_value=Response(status, json=body))
        router.get(_ETORO_RATES).mock(
            return_value=Response(rate_status, json=rate_body)
        )
        result = runner.invoke(
            live_cli.live_pf, [str(path), "--adapter", "etoro", "-F", "json"]
        )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    by_id = {lot["id"]: lot for lot in report["broker"]["positions"]}
    assert by_id["etoro:910000001"]["last_price"] == pytest.approx(47957.95)
    assert by_id["etoro:910000002"]["last_price"] == pytest.approx(47959.21)
    warnings = report["broker"]["warnings"]
    assert any("no live rate for BTC@etoro (etoro:910000001)" in w for w in warnings)


def test_pf_etoro_failed_rates_read_degrades_every_lot_to_open_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S1: a failed rates GET is exit 0, every lot keeps open_rate, warning says so."""
    import respx
    from httpx import Response

    from src.live.tests.ledgers import live_ledger

    path = _seed_etoro_env(tmp_path, monkeypatch)
    live_ledger(tmp_path / "live.db")
    status, body = _etoro_fixture("portfolio_with_positions.json")
    runner = CliRunner()
    with respx.mock(assert_all_called=False) as router:
        router.get(_ETORO_PORTFOLIO).mock(return_value=Response(status, json=body))
        router.get(_ETORO_RATES).mock(
            return_value=Response(500, json={"error": "down"})
        )
        result = runner.invoke(
            live_cli.live_pf, [str(path), "--adapter", "etoro", "-F", "json"]
        )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    by_id = {lot["id"]: lot for lot in report["broker"]["positions"]}
    assert by_id["etoro:910000001"]["last_price"] == pytest.approx(500.0)
    assert by_id["etoro:910000002"]["last_price"] == pytest.approx(10.0)
    warnings = report["broker"]["warnings"]
    assert any(
        "etoro rates read failed" in w and "openRate (entry)" in w for w in warnings
    )
    assert "Traceback" not in result.output


def test_pf_etoro_queued_orders_stay_a_warning_not_a_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q-B: queued ordersForOpen rows surface as a warning, never as working orders."""
    import respx
    from httpx import Response

    from src.live.tests.ledgers import live_ledger

    path = _seed_etoro_env(tmp_path, monkeypatch)
    live_ledger(tmp_path / "live.db")
    status, body = _etoro_fixture("portfolio_orders_for_open.json")
    runner = CliRunner()
    with respx.mock(assert_all_called=False) as router:
        router.get(_ETORO_PORTFOLIO).mock(return_value=Response(status, json=body))
        result = runner.invoke(
            live_cli.live_pf, [str(path), "--adapter", "etoro", "-F", "json"]
        )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["broker"]["working_orders"] == []
    assert report["broker"]["ours_orders"] == []
    assert any("ordersForOpen" in w for w in report["broker"]["warnings"])


def test_pf_etoro_armed_stop_loss_and_take_profit_reach_the_display(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: live pf now carries the eToro portfolio's attached SL/TP.

    Over the captured armed portfolio fixture (stopLossRate 43170.44,
    takeProfitRate 48447.1 on openRate 47967.44) the broker lot AND the matching
    store position row both expose the broker's levels — previously the pf
    reader dropped them so the ``sl``/``tp`` cells were always empty.
    """
    import respx
    from httpx import Response

    from src.live.tests.ledgers import live_ledger

    path = _seed_etoro_env(
        tmp_path, monkeypatch, _EtoroSeedSpec(mappings=(("BTC@etoro", "100000"),))
    )
    ledger = live_ledger(tmp_path / "live.db")
    _seed_open_lot(
        ledger, "etoro_cfg", _SeedLotSpec(pid="etoro:910000003", symbol="BTC@etoro")
    )
    status, body = _etoro_fixture("portfolio_executed_armed.json")
    rate_status, rate_body = _etoro_fixture("rates.json")
    runner = CliRunner()
    with respx.mock(assert_all_called=False) as router:
        router.get(_ETORO_PORTFOLIO).mock(return_value=Response(status, json=body))
        router.get(_ETORO_RATES).mock(
            return_value=Response(rate_status, json=rate_body)
        )
        result = runner.invoke(
            live_cli.live_pf, [str(path), "--adapter", "etoro", "-F", "json"]
        )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    (lot,) = report["broker"]["positions"]
    assert lot["stop_loss"] == pytest.approx(43170.44)
    assert lot["take_profit"] == pytest.approx(48447.1)
    (row,) = report["positions"]
    assert row["symbol"] == "BTC@etoro"
    assert row["stop_loss"] == pytest.approx(43170.44)
    assert row["take_profit"] == pytest.approx(48447.1)


def test_pf_etoro_sentinel_stop_loss_and_take_profit_stay_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail-closed: captured near-zero SL sentinels (0.01/0.21) never display as levels."""
    import respx
    from httpx import Response

    from src.live.tests.ledgers import live_ledger

    path = _seed_etoro_env(
        tmp_path, monkeypatch, _EtoroSeedSpec(mappings=(("BTC@etoro", "100000"),))
    )
    live_ledger(tmp_path / "live.db")
    status, body = _etoro_fixture("portfolio_executed_positions.json")
    rate_status, rate_body = _etoro_fixture("rates.json")
    runner = CliRunner()
    with respx.mock(assert_all_called=False) as router:
        router.get(_ETORO_PORTFOLIO).mock(return_value=Response(status, json=body))
        router.get(_ETORO_RATES).mock(
            return_value=Response(rate_status, json=rate_body)
        )
        result = runner.invoke(
            live_cli.live_pf, [str(path), "--adapter", "etoro", "-F", "json"]
        )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["broker"]["positions"]
    assert all(
        lot["stop_loss"] is None and lot["take_profit"] is None
        for lot in report["broker"]["positions"]
    )


def test_pf_etoro_warns_that_realized_pnl_is_not_broker_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Realized stays our fill fold; eToro exposes no realized PnL and says so.

    The captured demo portfolio carries open positions only (no realized field,
    no closed-position history), so the report must not let its store-derived
    realized figure look broker-sourced.
    """
    import respx
    from httpx import Response

    from src.live.tests.ledgers import live_ledger

    _seed_etoro_env(tmp_path, monkeypatch)
    live_ledger(tmp_path / "live.db")
    status, body = _etoro_fixture("portfolio_demo.json")
    runner = CliRunner()
    with respx.mock(assert_all_called=False) as router:
        router.get(_ETORO_PORTFOLIO).mock(return_value=Response(status, json=body))
        result = runner.invoke(
            live_cli.live_pf, ["--all", "--adapter", "etoro", "-F", "json"]
        )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert any(
        "realized" in w and "not broker-reported" in w
        for w in report["broker"]["warnings"]
    )


def _seed_ibkr_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SqliteLedger:
    """Temp live DB + config path with no IBKR env, for a CLI pf report."""
    from src.live.tests.ledgers import live_ledger

    monkeypatch.setattr("src.db.path.LIVE_DB_PATH", tmp_path / "live.db")
    settings = tmp_path / "config.toml"
    settings.write_text("")
    monkeypatch.setattr("src.config.CONFIG_PATH", settings)
    monkeypatch.delenv("IBKR_ACCOUNT", raising=False)
    monkeypatch.delenv("IBKR_GATEWAY_URL", raising=False)
    return live_ledger(tmp_path / "live.db")


def _mock_ibkr_routes(
    router: respx.MockRouter,
    positions: list[dict[str, object]],
    orders: list[dict[str, object]] | None = None,
) -> None:
    """Mock the gateway routes one IBKR account read touches."""
    base = "https://localhost:5000/v1/api/"
    router.get(f"{base}iserver/accounts").mock(return_value=Response(200, json=["DU1"]))
    router.get(f"{base}portfolio/DU1/summary").mock(return_value=Response(200, json={}))
    router.post(f"{base}portfolio/DU1/positions/invalidate").mock(
        return_value=Response(200, json={})
    )
    router.get(f"{base}portfolio/DU1/positions/0").mock(
        return_value=Response(200, json=positions)
    )
    router.get(f"{base}iserver/account/orders").mock(
        return_value=Response(200, json={"orders": orders or []})
    )


# --- (g) P3: AccountBook reads, per-scope sim reads, adapter-filtered ids ------


def test_pf_all_compares_each_sim_scope_to_its_own_book(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R: two sim scopes each compare to their own JSON book, never stores[0].

    The old read took stores[0]'s scope and compared every store against that
    one book and one cash figure; distinct per-scope books must agree cleanly.
    """
    from src.live.adapters.sim.store import SimBook, SimBookStore
    from src.live.tests.ledgers import live_ledger

    monkeypatch.setattr("src.db.path.LIVE_DB_PATH", tmp_path / "live.db")
    book_path = tmp_path / "sim.json"
    monkeypatch.setenv("IBKR_SIM_BROKER_PATH", str(book_path))
    settings = tmp_path / "config.toml"
    settings.write_text("")
    monkeypatch.setattr("src.config.CONFIG_PATH", settings)
    ledger = live_ledger(tmp_path / "live.db")
    books = (
        ("sim_a", "LOTA", "AAPL", 10.0, 100.0),
        ("sim_b", "LOTB", "MSFT", 2.0, 100.0),
    )
    store = SimBookStore(book_path)
    for scope, pid, symbol, qty, price in books:
        _seed_open_lot(
            ledger, scope, _SeedLotSpec(pid=pid, symbol=symbol, qty=qty, price=price)
        )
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
    result = CliRunner().invoke(
        live_cli.live_pf, ["--all", "--adapter", "sim", "-F", "json"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["divergence"] == []


def test_two_ibkr_scopes_sharing_a_conid_agree_with_the_account_sum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R: a shared conid nets across scopes, so the account holding the sum agrees."""
    ledger = _seed_ibkr_env(tmp_path, monkeypatch)
    _seed_open_lot(
        ledger, "ibkr_a", _SeedLotSpec(pid="265598", symbol="AAPL", qty=10.0)
    )
    _seed_open_lot(
        ledger, "ibkr_b", _SeedLotSpec(pid="265598", symbol="AAPL", qty=10.0)
    )
    with respx.mock(assert_all_called=False) as router:
        _mock_ibkr_routes(
            router,
            [
                {
                    "acctId": "DU1",
                    "conid": 265598,
                    "contractDesc": "AAPL",
                    "position": 20,
                    "avgCost": 100.0,
                    "mktPrice": 110.0,
                    "currency": "USD",
                }
            ],
        )
        result = CliRunner().invoke(
            live_cli.live_pf, ["--all", "--adapter", "ibkr", "-F", "json"]
        )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["divergence"] == []


def test_ibkr_foreign_symbol_store_row_pairs_account_lot_by_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R: a non-US store row (ENI.MI) pairs the ENI account lot by conid."""
    ledger = _seed_ibkr_env(tmp_path, monkeypatch)
    _seed_open_lot(ledger, "ibkr_cfg", _SeedLotSpec(pid="200", symbol="ENI.MI"))
    with respx.mock(assert_all_called=False) as router:
        _mock_ibkr_routes(
            router,
            [
                {
                    "acctId": "DU1",
                    "conid": 200,
                    "contractDesc": "ENI",
                    "position": 10,
                    "avgCost": 100.0,
                    "mktPrice": 101.0,
                    "currency": "EUR",
                }
            ],
        )
        result = CliRunner().invoke(live_cli.live_pf, ["--all", "--adapter", "ibkr"])
    assert result.exit_code == 0, result.output
    (line,) = [text for text in result.output.splitlines() if "ENI.MI" in text]
    cells = line.split()
    assert "200" in cells  # acct_id pairs by lot id, not symbol
    assert "ours" in cells


def test_pf_all_etoro_claims_no_ibkr_conid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R: ``pf --all --adapter etoro`` filters ownership to eToro's lot space."""
    import respx
    from httpx import Response

    from src.live.tests.ledgers import live_ledger

    _seed_etoro_env(tmp_path, monkeypatch)
    ledger = live_ledger(tmp_path / "live.db")
    _seed_open_lot(
        ledger, "ibkr_a", _SeedLotSpec(pid="265598", symbol="AAPL", qty=10.0)
    )
    _seed_open_lot(
        ledger, "etoro_cfg", _SeedLotSpec(pid="etoro:910000001", symbol="AAPL", qty=1.5)
    )
    status, body = _etoro_fixture("portfolio_with_positions.json")
    rate_status, rate_body = _etoro_fixture("rates.json")
    with respx.mock(assert_all_called=False) as router:
        router.get(_ETORO_PORTFOLIO).mock(return_value=Response(status, json=body))
        router.get(_ETORO_RATES).mock(
            return_value=Response(rate_status, json=rate_body)
        )
        result = CliRunner().invoke(
            live_cli.live_pf, ["--all", "--adapter", "etoro", "-F", "json"]
        )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["divergence"] == []
    by_id = {lot["id"]: lot for lot in report["broker"]["positions"]}
    assert by_id["etoro:910000001"]["owned"] is True
    assert by_id["etoro:910000002"]["owned"] is False


def test_pf_all_covers_only_the_resolved_adapters_own_scopes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``pf --all --adapter sim`` never shows another adapter's scope or book.

    One report covers ONE adapter's lot-id space: an eToro scope's lots are a
    different broker's, so they neither render as store rows beside the sim
    book nor enter its divergence comparison.
    """
    from src.live.adapters.sim.store import SimBook, SimBookStore
    from src.live.tests.ledgers import live_ledger

    monkeypatch.setattr("src.db.path.LIVE_DB_PATH", tmp_path / "live.db")
    monkeypatch.setenv("IBKR_SIM_BROKER_PATH", str(tmp_path / "sim.json"))
    settings = tmp_path / "config.toml"
    settings.write_text("")
    monkeypatch.setattr("src.config.CONFIG_PATH", settings)
    ledger = live_ledger(tmp_path / "live.db")
    _seed_open_lot(ledger, "sim_a", _SeedLotSpec(pid="LOTSIM", symbol="AAPL", qty=10.0))
    _seed_open_lot(
        ledger, "etoro_b", _SeedLotSpec(pid="etoro:910000001", symbol="AAPL", qty=1.5)
    )
    SimBookStore(tmp_path / "sim.json").write(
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
    result = CliRunner().invoke(
        live_cli.live_pf, ["--all", "--adapter", "sim", "-F", "json"]
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert [row["scope"] for row in report["stores"]] == ["sim_a"]
    assert report["divergence"] == []


def test_pf_all_sim_with_no_sim_scope_still_reads_the_book(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no sim scope the sim broker read still happens (flat file).

    A store holding only eToro scopes leaves sim with nothing to compare, but
    the read is never gated on the store: the JSON book is read flat, claims no
    divergence and prints no warning about the other adapter's lots.
    """
    from src.live.tests.ledgers import live_ledger

    monkeypatch.setattr("src.db.path.LIVE_DB_PATH", tmp_path / "live.db")
    monkeypatch.setenv("IBKR_SIM_BROKER_PATH", str(tmp_path / "sim.json"))
    settings = tmp_path / "config.toml"
    settings.write_text("")
    monkeypatch.setattr("src.config.CONFIG_PATH", settings)
    ledger = live_ledger(tmp_path / "live.db")
    _seed_open_lot(
        ledger, "etoro_cfg", _SeedLotSpec(pid="etoro:910000001", symbol="AAPL", qty=1.5)
    )
    result = CliRunner().invoke(
        live_cli.live_pf, ["--all", "--adapter", "sim", "-F", "json"]
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["stores"] == []
    assert report["broker"]["adapter"] == "sim"
    assert report["broker"]["warnings"] == []
    assert report["divergence"] == []


# --- bracket legs belong to the position row ---------------------------------

_TAG_S1 = scope_tag("S1")


def _wo(
    ref: str,
    conid: int,
    order_type: str,
    *,
    order_id: str,
    level: float | None = None,
    status: str = "Submitted",
    side: str = "SELL",
    symbol: str = "AME",
) -> WorkingOrder:
    return WorkingOrder(
        order_ref=ref,
        order_id=order_id,
        conid=conid,
        symbol=symbol,
        side=side,
        status=status,
        filled_qty=0.0,
        order_type=order_type,
        level=level,
    )


def _bracket_read(orders: tuple[WorkingOrder, ...]) -> BrokerRead:
    """One account read: an open AME lot (conid 4392) we own, plus *orders*."""
    lot = replace(_acct("4392", "AME"), qty=13.0)
    return BrokerRead(
        account=replace(_account((lot,)), working_orders=orders),
        ownership=(ScopeOwnership(scope="S1", lot_ids=frozenset({"4392"})),),
        adapter_net={"4392": 13.0},
    )


def _working_section(read: BrokerRead) -> str:
    """The rendered working-orders block, so layout edits stay out of the test."""
    text = render_pf(PfReport(as_of=TS, stores=(), reads=(read,)), "text")
    start = text.index("working orders:")
    end = text.find("\ndivergence:", start)
    return text[start:end].strip()


def test_pf_hides_an_open_lots_own_bracket_legs() -> None:
    """The lot's own resting STP/LMT pair is not repeated in working orders."""
    read = _bracket_read(
        (
            _wo(f"{_TAG_S1}-a", 4392, "Stop", order_id="101", level=224.87),
            _wo(
                f"{_TAG_S1}-b",
                4392,
                "Limit",
                order_id="102",
                level=261.48,
                status="PreSubmitted",
            ),
        )
    )
    assert _working_section(read) == "working orders: none"


def test_pf_keeps_an_orphan_duplicate_and_foreign_leg_visible() -> None:
    """Only a single STP + single LMT per open lot is a bracket; everything else
    stays visible (a second stop, an orphan leg, a foreign order, a resting entry).
    """
    read = _bracket_read(
        (
            _wo(f"{_TAG_S1}-a", 4392, "Stop", order_id="101", level=224.87),
            _wo(
                f"{_TAG_S1}-b",
                4392,
                "Stop",
                order_id="102",
                level=210.0,
                status="PreSubmitted",
            ),
            _wo(f"{_TAG_S1}-c", 4392, "Limit", order_id="103", level=261.48),
            _wo(f"{_TAG_S1}-orphan", 777, "Stop", order_id="201", level=50.0),
            _wo("otherclient-x", 4392, "Stop", order_id="202", level=224.87),
            _wo(f"{_TAG_S1}-entry", 4392, "Market", order_id="203"),
        )
    )
    section = _working_section(read)
    assert all(
        order_id in section for order_id in ("101", "102", "103", "201", "202", "203")
    )


def test_pf_hides_ours_and_keeps_a_foreign_leg_on_the_same_lot() -> None:
    """A foreign live order is never suppressed, even on an open lot's conid."""
    read = _bracket_read(
        (
            _wo(f"{_TAG_S1}-a", 4392, "Stop", order_id="101", level=224.87),
            _wo(f"{_TAG_S1}-b", 4392, "Limit", order_id="102", level=261.48),
            _wo("otherclient-x", 4392, "Stop", order_id="202", level=224.87),
        )
    )
    section = _working_section(read)
    assert "202" in section
    assert "101" not in section and "102" not in section


def test_pf_json_keeps_all_working_orders() -> None:
    """Suppression is display-only: the raw JSON array keeps every order."""
    read = _bracket_read(
        (
            _wo(f"{_TAG_S1}-a", 4392, "Stop", order_id="101", level=224.87),
            _wo(f"{_TAG_S1}-b", 4392, "Limit", order_id="102", level=261.48),
        )
    )
    doc = json.loads(
        render_pf(PfReport(as_of=TS, stores=(), reads=(read,)), "json")
    )
    assert len(doc["broker"]["working_orders"]) == 2


def test_pf_ibkr_positions_show_bracket_levels_and_hide_the_legs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: on IBKR the resting legs supply the position's sl/tp cells
    and are not repeated as working-order rows; the JSON keeps both the levels
    and every order.
    """
    ledger = _seed_ibkr_env(tmp_path, monkeypatch)
    _seed_open_lot(
        ledger, "ibkr_cfg", _SeedLotSpec(pid="4392", symbol="AME", qty=13.0)
    )
    positions: list[dict[str, object]] = [
        {
            "acctId": "DU1",
            "conid": 4392,
            "contractDesc": "AME",
            "position": 13,
            "avgCost": 238.0,
            "mktPrice": 237.68,
            "currency": "USD",
        }
    ]
    orders: list[dict[str, object]] = [
        {
            "order_ref": f"{scope_tag('ibkr_cfg')}-a",
            "orderId": "101",
            "conid": 4392,
            "ticker": "AME",
            "side": "SELL",
            "order_status": "PreSubmitted",
            "orderType": "Stop",
            "stop_price": 224.87,
        },
        {
            "order_ref": f"{scope_tag('ibkr_cfg')}-b",
            "orderId": "102",
            "conid": 4392,
            "ticker": "AME",
            "side": "SELL",
            "order_status": "Submitted",
            "orderType": "Limit",
            "price": 261.48,
        },
    ]
    with respx.mock(assert_all_called=False) as router:
        _mock_ibkr_routes(router, positions, orders)
        json_result = CliRunner().invoke(
            live_cli.live_pf, ["--all", "--adapter", "ibkr", "-F", "json"]
        )
    assert json_result.exit_code == 0, json_result.output
    report = json.loads(json_result.output)
    (lot,) = report["broker"]["positions"]
    assert (lot["stop_loss"], lot["take_profit"]) == (224.87, 261.48)
    (row,) = report["positions"]
    assert (row["stop_loss"], row["take_profit"]) == (224.87, 261.48)
    assert len(report["broker"]["working_orders"]) == 2
    with respx.mock(assert_all_called=False) as router:
        _mock_ibkr_routes(router, positions, orders)
        text_result = CliRunner().invoke(
            live_cli.live_pf, ["--all", "--adapter", "ibkr"]
        )
    assert text_result.exit_code == 0, text_result.output
    assert "working orders: none" in text_result.output
    assert "224.87" in text_result.output and "261.48" in text_result.output
    assert "101" not in text_result.output and "102" not in text_result.output
