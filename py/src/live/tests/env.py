"""Temp-file and captured-payload wiring for the ``src/live`` suites (env + respx)."""

from __future__ import annotations

import fcntl
import importlib
import json
import os
import sqlite3
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import httpx
import pandas as pd
import peewee
import respx

import src.config
import src.db.path
from src.db import connection
from src.db.migrations.runner import run_pending
from src.db.migrations.versions import DATA_MIGRATIONS
from src.live.ledger import SqliteLedger
from src.live.tests.ledgers import migrate_live
from src.live.types import LiveConfig

FIXTURES = Path(__file__).parent / "fixtures"

#: The IBKR gateway base the captured fixtures were recorded against.
IBKR_BASE = "https://localhost:5000/v1/api/"

#: eToro's demo portfolio + rates endpoints (the two a ``pf`` read touches).
ETORO_BASE = "https://public-api.etoro.com/api/v1"
ETORO_PORTFOLIO = f"{ETORO_BASE}/trading/info/demo/portfolio"
ETORO_RATES = f"{ETORO_BASE}/market-data/instruments/rates"
ETORO_INSTRUMENTS = f"{ETORO_BASE}/market-data/instruments"

#: Every env key a live test may move; all are restored when the test ends.
_ENV_KEYS = (
    "IBKR_LIVE_DB_PATH",
    "IBKR_DB_PATH",
    "IBKR_CONFIG_PATH",
    "IBKR_SIM_BROKER_PATH",
    "IBKR_ACCOUNT",
    "IBKR_GATEWAY_URL",
    "ETORO_PUBLIC_KEY",
    "ETORO_API_KEY",
)

#: A valid strategy config: the template every live CLI test starts from.
STRATEGY_CONFIG: Mapping[str, object] = {
    "name": "live_test",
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


def payload(name: str, key: str | None = None) -> object:
    """One captured payload, or one key of it."""
    body = json.loads((FIXTURES / name).read_text())
    return body if key is None else cast("dict[str, object]", body)[key]


_BASE_LIVE_CFG = LiveConfig(
    strategy_type="momentum",
    symbols=("AAPL",),
    initial_capital=100_000.0,
    strategy_params={},
    bars=("1d",),
    warmup="1y",
)


def live_config(**overrides: object) -> LiveConfig:
    """The canonical live test config, with *overrides* applied."""
    return replace(_BASE_LIVE_CFG, **overrides)


def response(name: str, key: str | None = None, status: int = 200) -> httpx.Response:
    """A captured payload served as an ``httpx.Response``."""
    return httpx.Response(status, json=payload(name, key))


def orders_response(*rows: object, status: int = 200) -> httpx.Response:
    """A captured working-orders body carrying *rows* (never a literal)."""
    body = cast("dict[str, object]", payload("ibkr_gateway.json", "empty_orders"))
    orders = {**body, "orders": list(rows)}
    return httpx.Response(status, json=orders)


def strategy_config(**overrides: object) -> dict[str, object]:
    """The strategy-config template with *overrides* applied."""
    return {**STRATEGY_CONFIG, **overrides}


def write_strategy_config(path: Path, **overrides: object) -> str:
    """Write a valid strategy config (plus *overrides*) under *path*; its path."""
    target = path / "live_config.json"
    target.write_text(json.dumps(strategy_config(**overrides)))
    return str(target)


def _reread_paths() -> None:
    """Re-execute the two path modules so they see the env just written."""
    importlib.reload(src.config)
    importlib.reload(src.db.path)


@dataclass(frozen=True)
class LivePaths:
    """The temp files one live CLI run resolves to."""

    root: Path
    live_db: Path
    data_db: Path
    config_toml: Path

    def write_config_toml(self, text: str = "") -> None:
        """Rewrite ``config.toml`` (its ``[live]`` / ``[bot]`` tables) in place."""
        self.config_toml.write_text(text)


@contextmanager
def live_paths(root: Path) -> Generator[LivePaths]:
    """Point every live path seam at *root* for the block, then put it back."""
    saved = {key: os.environ.get(key) for key in _ENV_KEYS}
    paths = LivePaths(
        root=root,
        live_db=root / "live.db",
        data_db=root / "data.sqlite",
        config_toml=root / "config.toml",
    )
    paths.config_toml.write_text("")
    os.environ["IBKR_LIVE_DB_PATH"] = str(paths.live_db)
    os.environ["IBKR_DB_PATH"] = str(paths.data_db)
    os.environ["IBKR_CONFIG_PATH"] = str(paths.config_toml)
    for key in ("IBKR_ACCOUNT", "IBKR_GATEWAY_URL", "IBKR_SIM_BROKER_PATH"):
        os.environ.pop(key, None)
    _reread_paths()
    saved_data = connection.db.database
    saved_live = connection.live_db.database
    connection.db.init(str(paths.data_db))
    connection.live_db.init(str(paths.live_db))
    migrate_data(paths.data_db)
    migrate_live(paths.live_db)
    try:
        yield paths
    finally:
        connection.db.init(saved_data)
        connection.live_db.init(saved_live)
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        _reread_paths()


def migrate_data(path: Path) -> None:
    """Apply every ``DATA_MIGRATIONS`` entry to *path* (idempotent)."""
    database = peewee.SqliteDatabase(str(path))
    try:
        run_pending(database, DATA_MIGRATIONS)
    finally:
        database.close()


def tables_of(path: Path) -> set[str]:
    """Every table name in the sqlite file *path* (schema-presence assertions)."""
    con = sqlite3.connect(path)
    try:
        return {
            r[0]
            for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    finally:
        con.close()


def broker_symbol_rows(path: Path) -> list[tuple[object, ...]]:
    """Every ``broker_symbol`` row, for zero-write assertions on DB contents."""
    con = sqlite3.connect(path)
    try:
        return con.execute(
            "SELECT broker, ticker, broker_id, source FROM broker_symbol"
        ).fetchall()
    finally:
        con.close()


@contextmanager
def held_bot_lock(db: str | Path, scope: str) -> Generator[None]:
    """Hold the REAL bot lifetime lock file (a live bot owns *scope*)."""
    from src.bot.liveness import bot_lock_path

    path = Path(bot_lock_path(db, scope))
    path.touch()
    fd = os.open(path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def make_candle_db(path: Path, ticker: str | None, ts: pd.Timestamp | None) -> None:
    """A minimal candle table with one row (``None`` -> an empty universe DB)."""
    con = sqlite3.connect(path)
    try:
        con.execute("CREATE TABLE candle (ticker TEXT, timestamp INTEGER)")
        if ticker is not None and ts is not None:
            con.execute(
                "INSERT INTO candle VALUES (?,?)",
                (ticker, int(ts.timestamp() * 1000)),
            )
        con.commit()
    finally:
        con.close()


@dataclass(frozen=True)
class DataSeed:
    """The rows a temp data DB must hold before a broker read can resolve symbols."""

    symbols: tuple[tuple[str, str], ...] = ()
    mappings: tuple[tuple[str, str], ...] = ()
    candle_tickers: tuple[str, ...] = ()
    newest_ms: int = 0


def seed_data_db(path: Path, seed: DataSeed = DataSeed()) -> None:
    """Build *path* as a data DB holding exactly what *seed* describes."""
    migrate_data(path)
    con = sqlite3.connect(path)
    try:
        con.executemany(
            "INSERT INTO symbol (ticker, name, market, currency)"
            " VALUES (?, NULL, ?, 'USD')",
            list(seed.symbols),
        )
        con.executemany(
            "INSERT INTO broker_symbol (broker, ticker, broker_id, updated_at, source)"
            " VALUES ('etoro', ?, ?, 't', 'capture:2026-01-01')",
            seed.mappings,
        )
        con.executemany(
            "INSERT INTO candle"
            " (ticker, timestamp, open, high, low, close, volume)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    ticker,
                    seed.newest_ms - day * 86_400_000,
                    100.0,
                    100.0,
                    100.0,
                    100.0,
                    1.0,
                )
                for ticker in seed.candle_tickers
                for day in range(5)
            ],
        )
        con.commit()
    finally:
        con.close()


#: The instant every seeded fill is stamped at (a closed market day).
TS: pd.Timestamp = cast("pd.Timestamp", pd.Timestamp("2024-06-03T15:00:00Z"))


@dataclass(frozen=True)
class LotSeed:
    """One stored open fill: the lot id, symbol, size and price it books."""

    pid: str = "L1"
    symbol: str = "AAPL"
    qty: float = 10.0
    price: float = 100.0


def seed_open_lot(ledger: SqliteLedger, scope: str, seed: LotSeed = LotSeed()) -> None:
    """One stored open fill, so *scope* holds a lot in its fill fold."""
    from src.bt.state import ActionType, FillEvent
    from src.live.pure import OrderResult, intent_to_signal
    from src.live.types import OrderIntent

    intent = OrderIntent(
        symbol=seed.symbol,
        action=ActionType.long,
        qty=seed.qty,
        ref_price=seed.price,
        reason="seed",
    )
    result = OrderResult(
        intent=intent,
        fill=FillEvent(
            signal=intent_to_signal(intent, TS),
            filled_qty=seed.qty,
            executed_price=seed.price,
            commission=0.0,
            slippage=0.0,
            timestamp=TS,
        ),
        ok=True,
        position_id=seed.pid,
    )
    ledger.record_results(scope, (result,), TS)


def ibkr_routes(
    router: respx.MockRouter,
    positions: tuple[Mapping[str, object], ...] | None = None,
    orders: tuple[Mapping[str, object], ...] = (),
) -> None:
    """Install the gateway routes one IBKR account read touches."""
    positions_response = (
        response("ibkr_gateway.json", "empty_positions")
        if positions is None
        else httpx.Response(200, json=list(positions))
    )
    router.get(f"{IBKR_BASE}iserver/accounts").mock(
        return_value=response("ibkr_gateway.json", "accounts")
    )
    router.get(f"{IBKR_BASE}portfolio/DU1/summary").mock(
        return_value=response("ibkr_gateway.json", "empty_summary")
    )
    router.post(f"{IBKR_BASE}portfolio/DU1/positions/invalidate").mock(
        return_value=response("ibkr_gateway.json", "empty_summary")
    )
    router.get(f"{IBKR_BASE}portfolio/DU1/positions/0").mock(
        return_value=positions_response
    )
    router.get(f"{IBKR_BASE}iserver/account/orders").mock(
        return_value=orders_response(*orders)
    )
    router.get(f"{IBKR_BASE}iserver/account/trades").mock(
        return_value=response("ibkr_gateway.json", "empty_trades")
    )


#: The captured eToro payloads (owned by the eToro adapter suite, read here).
ETORO_FIXTURES = (
    Path(__file__).resolve().parents[1] / "adapters" / "etoro" / "tests" / "fixtures"
)


def etoro_fixture(name: str) -> tuple[int, object]:
    """A captured eToro fixture's ``(status, body)`` pair."""
    doc = json.loads((ETORO_FIXTURES / name).read_text())
    return int(doc["status"]), doc["body"]


@contextmanager
def etoro_read(
    name: str,
    rates: str | None = None,
    instruments: str | None = None,
) -> Generator[respx.MockRouter]:
    """respx serving one captured portfolio body (and optionally rates/instruments)."""
    with respx.mock(assert_all_called=False) as router:
        router.get(ETORO_PORTFOLIO).mock(side_effect=_serve(name))
        for url, fixture in (
            (ETORO_RATES, rates),
            (ETORO_INSTRUMENTS, instruments),
        ):
            if fixture is not None:
                router.get(url).mock(side_effect=_serve(fixture))
        yield router


def _serve(fixture: str):
    """One respx side effect replaying the captured *fixture* body."""
    status, body = etoro_fixture(fixture)
    return lambda _request: httpx.Response(status, json=body)
