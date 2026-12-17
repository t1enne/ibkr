"""Critical-path tests for the side-by-side pf view.

``pf.py`` is a display layer, so this file keeps only the tests that pin a NUMBER
(cash, P&L, realized/unrealized) or a DIVERGENCE that would be wrong if the code
were broken. Rendering, layout and JSON-shape assertions are deliberately absent.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import cast

import pandas as pd
import pytest
from click.testing import CliRunner

from src.bt.state import ActionType, FillEvent
from src.data.db import get_connection
from src.live import cli as live_cli
from src.live.cli import _legacy_scopes, load_strat_config
from src.live.ledger import ExecutionRecord, SqliteLedger
from src.live.pf import (
    BrokerLot,
    BrokerSide,
    PfReport,
    StoreLot,
    StoreSide,
    position_rows,
    render_pf,
    scope_stats,
)
from src.live.pure import OrderResult, intent_to_signal
from src.live.types import LiveConfig, OrderIntent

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


def _fill(
    symbol: str,
    side: str,
    qty: float,
    price: float,
    commission: float = 1.0,
) -> ExecutionRecord:
    """One stored fill with the cash delta its price and commission imply."""
    cost = qty * price
    delta = -(cost + commission) if side == "BUY" else cost - commission
    return ExecutionRecord(
        scope="S1",
        execution_id=f"e{side}{qty}",
        conid=1,
        symbol=symbol,
        side=side,
        qty=qty,
        price=price,
        commission=commission,
        cash_delta=delta,
        ts=TS,
    )


def _side(
    lots: tuple[StoreLot, ...] = (),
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


def _lot(side: str = "long", qty: float = 10.0, entry: float = 100.0) -> StoreLot:
    return StoreLot("AAPL", "AAPL", side, qty, entry, None, None, "", "r1")


def _mark(symbol: str, price: float) -> BrokerSide:
    """A broker side carrying nothing but a last price for *symbol*."""
    return BrokerSide(
        adapter="sim",
        source="pf.json",
        account="",
        net_liquidation=None,
        cash=None,
        positions=(BrokerLot(symbol, symbol, 10.0, "long", 0.0, price, 0.0, True),),
        working_orders=(),
        ours_orders=(),
        warnings=(),
    )


def test_position_rows_round_trip_realizes_the_pnl() -> None:
    """Regression: a closed symbol's realized P&L is its sell cash minus its cost."""
    store = _side(
        trades=(
            _fill("AAPL", "BUY", 10.0, 100.0),
            _fill("AAPL", "SELL", 10.0, 110.0),
        )
    )
    (row,) = position_rows(store)
    assert (row.status, row.qty) == ("closed", 0.0)
    assert row.entry == 100.0 and row.last == 110.0  # entry avg, then exit avg
    assert row.realized == 98.0  # (1100 - 1) - (1000 + 1)


def test_unrealized_is_none_without_a_mark_never_a_guess() -> None:
    """A store-only read cannot know a mark: total P&L stays unknown, not partial."""
    store = _side(lots=(_lot(),), trades=(_fill("AAPL", "BUY", 10.0, 100.0),))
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
            _fill("AAPL", "BUY", 10.0, 100.0),
            _fill("AAPL", "SELL", 10.0, 110.0),
        ),
    )
    stats = scope_stats(store)
    assert (stats.unrealized_pnl, stats.total_pnl) == (0.0, 98.0)
    assert stats.wins == 1 and stats.losses == 0


# --- (c) divergence: the report's whole reason to exist -----------------------


def _broker() -> BrokerSide:
    """The broker side of a report fixture: one owned lot, one the store lacks."""
    return BrokerSide(
        adapter="sim",
        source="pf.json",
        account="",
        net_liquidation=None,
        cash=50000.0,
        positions=(
            BrokerLot("AAPL", "AAPL_1", 10.0, "long", 100.0, 110.0, 1100.0, True),
            BrokerLot("TSLA", "TSLA_9", 5.0, "short", 200.0, 190.0, 950.0, False),
        ),
        working_orders=(),
        ours_orders=(),
        warnings=(),
    )


def _store(scope: str = "S1") -> StoreSide:
    """Our store side of a report fixture: one open lot, one fill."""
    return StoreSide(
        scope=scope,
        db_path="/tmp/l.sqlite",
        strategy_rows=(),
        cash=50000.0,
        initial_capital=50000.0,
        lots=(StoreLot("AAPL_1", "AAPL", "long", 10.0, 100.0, None, None, "", "r1"),),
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
    """Agreement is SILENT: a matching book reports no divergence (INV-4)."""
    broker = _broker()
    assert (
        _divergence(
            PfReport(
                as_of=TS,
                stores=(_store(),),
                broker=replace(broker, positions=broker.positions[:1], cash=50000.0),
            )
        )
        == "none"
    )


def test_a_store_lot_the_broker_lacks_diverges_by_id() -> None:
    """A store lot the broker does not carry diverges by id, so it is not lost."""
    store = replace(
        _store(),
        lots=(StoreLot("LEGACY_1", "AAPL", "long", 10.0, 100.0, None, None, "", ""),),
    )
    diverged = _divergence(
        PfReport(as_of=TS, stores=(store,), broker=replace(_broker(), positions=()))
    )
    assert "LEGACY_1" in diverged


def test_a_qty_edited_broker_lot_diverges_by_size() -> None:
    """A lot both books hold at different sizes is a qty divergence, not silence."""
    broker = replace(
        _broker(),
        positions=(
            BrokerLot("AAPL", "AAPL_1", 99.0, "long", 100.0, 110.0, 1100.0, True),
        ),
    )
    diverged = _divergence(PfReport(as_of=TS, stores=(_store(),), broker=broker))
    assert "qty mismatch" in diverged and "99" in diverged


def test_an_edited_fixture_cash_is_reported_as_a_divergence() -> None:
    """The sim broker's cash IS this scope's cash, so a mismatch is a divergence."""
    diverged = _divergence(
        PfReport(
            as_of=TS,
            stores=(_store(),),
            broker=replace(_broker(), positions=(), cash=49000.0),
        )
    )
    assert "49000" in diverged and "50000" in diverged


def test_an_ibkr_scope_never_reports_a_cash_divergence() -> None:
    """The account's cash is shared by every strategy, so it is not comparable."""
    broker = _broker()
    diverged = _divergence(
        PfReport(
            as_of=TS,
            stores=(_store(),),
            broker=replace(
                broker, adapter="ibkr", positions=broker.positions[:1], cash=123.0
            ),
        )
    )
    assert diverged == "none"


# --- (d) CLI pf: the resolved scope is the book a run writes ------------------


def _cfg(tmp_path: Path, **live_keys: object) -> LiveConfig:
    target = tmp_path / "cfg.json"
    target.write_text(json.dumps({**BASE_CONFIG, **live_keys}))
    return load_strat_config(str(target))


def _seed_open_lot(ledger: SqliteLedger, scope: str, pid: str = "L1") -> None:
    """One stored open fill, so the scope holds a lot in its fill fold."""
    intent = OrderIntent(
        symbol="AAPL",
        action=ActionType.long,
        qty=10.0,
        ref_price=100.0,
        reason="seed",
    )
    result = OrderResult(
        intent=intent,
        fill=FillEvent(
            signal=intent_to_signal(intent, TS),
            filled_qty=10.0,
            executed_price=100.0,
            commission=0.0,
            slippage=0.0,
            timestamp=TS,
        ),
        ok=True,
        position_id=pid,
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


def test_pf_etoro_refuses_and_never_reads_ibkr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: ``live pf --adapter etoro`` refuses instead of reading IBKR.

    Pinned at the HTTP edge: any IBKR read would hit the catch-all route.
    """
    import respx
    from httpx import Response

    monkeypatch.setattr("src.db.path.LIVE_DB_PATH", tmp_path / "live.db")
    settings = tmp_path / "config.toml"
    settings.write_text("")
    monkeypatch.setattr("src.config.CONFIG_PATH", settings)
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(BASE_CONFIG))
    runner = CliRunner()
    with respx.mock(assert_all_called=False) as router:
        router.route(url__regex=".*").mock(return_value=Response(500))
        for argv in (
            ["--adapter", "etoro"],
            [str(path), "--adapter", "etoro"],
        ):
            result = runner.invoke(live_cli.live_pf, argv)
            assert result.exit_code == 1
            assert "etoro" in result.stderr
        assert len(router.calls) == 0


def test_pf_watch_etoro_refuses_and_never_reads_ibkr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: ``live pf --watch --adapter etoro`` refuses before the loop.

    The clock seam records any watch tick: a started watch would sleep and exit 0.
    """
    import time

    import respx
    from httpx import Response

    monkeypatch.setattr("src.db.path.LIVE_DB_PATH", tmp_path / "live.db")
    settings = tmp_path / "config.toml"
    settings.write_text("")
    monkeypatch.setattr("src.config.CONFIG_PATH", settings)
    slept: list[float] = []

    def fail_sleep(seconds: float) -> None:
        slept.append(seconds)
        raise KeyboardInterrupt

    monkeypatch.setattr(time, "sleep", fail_sleep)
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(BASE_CONFIG))
    runner = CliRunner()
    with respx.mock(assert_all_called=False) as router:
        router.route(url__regex=".*").mock(return_value=Response(500))
        for argv in (
            ["--watch", "0.01", "--adapter", "etoro"],
            [str(path), "--watch", "0.01", "--adapter", "etoro"],
        ):
            result = runner.invoke(live_cli.live_pf, argv)
            assert result.exit_code == 1
            assert "etoro" in result.stderr
        assert len(router.calls) == 0
    assert slept == []


# --- (e) sim broker side reads the store's own account rows -------------------


def test_legacy_scopes_lists_only_legacy_shape(tmp_path: Path) -> None:
    """Cats 5/6: legacy ``<adapter>_<name>_<8hex>`` listed; filename scopes not."""
    from src.live.tests.ledgers import live_ledger

    ledger = live_ledger(tmp_path / "live.db")
    ledger.ensure_strategy("h1", "ibkr_old_deadbeef", "old", 1000.0)
    ledger.ensure_strategy("h2", "ibkr_strat", "strat", 1000.0)
    ledger.ensure_strategy("h3", "sim_other_cafebabe", "other", 1000.0)
    assert _legacy_scopes(ledger) == ("ibkr_old_deadbeef", "sim_other_cafebabe")
