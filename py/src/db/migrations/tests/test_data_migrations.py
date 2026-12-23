"""The candle file's data migrations: one series key per listing, no broker ids."""

from __future__ import annotations

from collections.abc import Iterator

import peewee
import pytest

from src.db.migrations.runner import run_down, run_pending
from src.db.migrations.types import Migration, MigrationRefused, Registry
from src.db.migrations.versions import DATA_MIGRATIONS
from src.db.migrations.versions import data_0003_symbol_ticker_unique as m0003
from src.db.migrations.versions import data_0005_ticker_identity as m0005

pytestmark = pytest.mark.db

_MEXI_CONID = 295338948
_US_CONID = 268995
_BTC_IBKR_CONID = 741192224
_BTC_ETORO_ID = "100000"

_INDEX_ONLY: Registry = (Migration(name=m0003.NAME, up=m0003.up, down=m0003.down),)
_ONLY_0005: Registry = (Migration(name=m0005.NAME, up=m0005.up, down=m0005.down),)


@pytest.fixture()
def db(tmp_path) -> Iterator[peewee.SqliteDatabase]:
    database = peewee.SqliteDatabase(str(tmp_path / "data.sqlite"))
    yield database


def _seed(db: peewee.SqliteDatabase, rows: tuple[tuple[int, str, str], ...]) -> None:
    run_pending(db, (DATA_MIGRATIONS[0],))
    for conid, ticker, market in rows:
        db.execute_sql(
            "INSERT INTO symbol (conid, ticker, market, currency, name) "
            "VALUES (?, ?, ?, 'USD', NULL)",
            (conid, ticker, market),
        )


def _rows(db: peewee.SqliteDatabase, sql: str) -> list[tuple[object, ...]]:
    return [tuple(row) for row in db.execute_sql(sql).fetchall()]


def _indexes(db: peewee.SqliteDatabase) -> set[str]:
    return {str(row[0]) for row in db.execute_sql("SELECT name FROM sqlite_master")}


def test_fresh_file_applies_once_and_keys_symbol_by_ticker(db) -> None:
    names = run_pending(db, DATA_MIGRATIONS)

    assert m0005.NAME in names
    assert run_pending(db, DATA_MIGRATIONS) == ()
    assert "symbol_ticker_unique" not in _indexes(db)
    assert "delisted_at" in {
        str(r[1]) for r in db.execute_sql("PRAGMA table_info(symbol)")
    }
    with pytest.raises(peewee.IntegrityError):
        db.execute_sql(
            "INSERT INTO symbol (ticker, market, currency) VALUES ('X','X','X')"
        )
        db.execute_sql(
            "INSERT INTO symbol (ticker, market, currency) VALUES ('X','X','X')"
        )
    sql = db.execute_sql
    sql("INSERT INTO broker_symbol VALUES ('ibkr', 'BTC@ibkr', '1', 't', 'seed')")
    with pytest.raises(peewee.IntegrityError):
        sql("INSERT INTO broker_symbol VALUES ('ibkr', 'btc@ibkr', '2', 't', 'seed')")
    with pytest.raises(peewee.IntegrityError):
        sql("INSERT INTO broker_symbol VALUES ('ibkr', 'SHOP', '1', 't', 'seed')")


def test_the_index_refuses_a_duplicate_ticker_and_down_gives_it_back(db) -> None:
    _seed(db, ((_US_CONID, "EA", "SMART"),))
    assert run_pending(db, _INDEX_ONLY) == (m0003.NAME,)

    with pytest.raises(peewee.IntegrityError):
        db.execute_sql(
            "INSERT INTO symbol (conid, ticker, market, currency) "
            "VALUES (2, 'EA', 'MEXI', 'MXN')"
        )

    assert run_down(db, _INDEX_ONLY) == (m0003.NAME,)
    db.execute_sql(
        "INSERT INTO symbol (conid, ticker, market, currency) "
        "VALUES (2, 'EA', 'MEXI', 'MXN')"
    )
    assert _rows(db, "SELECT COUNT(*) FROM symbol") == [(2,)]
    assert "symbol_ticker_unique" not in _indexes(db)


def test_the_preflight_refuses_miskeyed_and_unmapped_rows(db) -> None:
    _seed(db, ((_US_CONID, "EA", "SMART"), (_MEXI_CONID, "EA", "MEXI")))
    with pytest.raises(MigrationRefused, match=str(_MEXI_CONID)):
        run_pending(db, _INDEX_ONLY)
    assert "symbol_ticker_unique" not in _indexes(db)

    fresh = peewee.SqliteDatabase(str(db.database) + ".2")
    _seed(fresh, ((42, "SHOP", "TSX"),))
    with pytest.raises(MigrationRefused, match="unmapped venue TSX"):
        run_pending(fresh, _INDEX_ONLY)


def test_the_migration_carries_its_own_frozen_vocabulary() -> None:
    assert m0003.series_key("EA", "MEXI") == "EA.MX"
    assert m0003.series_key("SHOP", "TSX") is None
    assert m0003.series_key("AAPL", "SMART") == "AAPL"


def test_data_0004_backfills_ibkr_rows_once_and_preserves_symbol(db) -> None:
    _seed(db, ((_US_CONID, "EA", "SMART"), (_MEXI_CONID, "SHOP", "SMART")))
    run_pending(db, DATA_MIGRATIONS[:4])
    assert _rows(
        db,
        "SELECT broker, ticker, broker_id, source FROM broker_symbol ORDER BY ticker",
    ) == [
        ("ibkr", "EA", str(_US_CONID), "seed"),
        ("ibkr", "SHOP", str(_MEXI_CONID), "seed"),
    ]
    assert run_pending(db, DATA_MIGRATIONS[:4]) == ()
    assert _rows(db, "SELECT COUNT(*) FROM symbol") == [(2,)]


def _seed_btc_collision(db: peewee.SqliteDatabase, candle_rows: int = 3) -> None:
    _seed(db, ((_BTC_IBKR_CONID, "BTC", "SMART"), (_US_CONID, "AAPL", "SMART")))
    db.execute_sql(
        "INSERT INTO broker_symbol VALUES ('etoro', 'BTC', ?, 't', 'capture:2026-12-13')",
        (_BTC_ETORO_ID,),
    )
    for i in range(candle_rows):
        db.execute_sql(
            "INSERT INTO candle (ticker, conid, timestamp, open, high, low, close, volume) "
            "VALUES ('BTC', ?, ?, 1, 2, 0.5, 1.5, 10)",
            (_BTC_IBKR_CONID, i),
        )
    db.execute_sql(
        "INSERT INTO candle (ticker, conid, timestamp, open, high, low, close, volume) "
        "VALUES ('AAPL', ?, 0, 1, 2, 0.5, 1.5, 10)",
        (_US_CONID,),
    )


def _conid_columns(db: peewee.SqliteDatabase) -> tuple[set[str], set[str]]:
    return (
        {str(r[1]) for r in db.execute_sql("PRAGMA table_info(symbol)")},
        {str(r[1]) for r in db.execute_sql("PRAGMA table_info(candle)")},
    )


def test_data_0005_renames_collision_and_down_restores_conids(db) -> None:
    _seed_btc_collision(db, candle_rows=4)
    run_pending(db, DATA_MIGRATIONS)

    symbol_cols, candle_cols = _conid_columns(db)
    assert "conid" not in symbol_cols and "conid" not in candle_cols
    assert _rows(db, "SELECT COUNT(*) FROM symbol") == [(2,)]
    assert _rows(db, "SELECT COUNT(*) FROM candle") == [(5,)]
    assert _rows(db, "SELECT ticker FROM symbol ORDER BY ticker") == [
        ("AAPL",),
        ("BTC@ibkr",),
    ]
    assert _rows(
        db,
        "SELECT ticker, COUNT(*) FROM candle WHERE ticker LIKE 'BTC%' GROUP BY ticker",
    ) == [("BTC@ibkr", 4)]
    assert _rows(
        db,
        "SELECT broker, ticker, broker_id FROM broker_symbol "
        "WHERE ticker LIKE 'BTC%' ORDER BY broker",
    ) == [
        ("etoro", "BTC@etoro", _BTC_ETORO_ID),
        ("ibkr", "BTC@ibkr", str(_BTC_IBKR_CONID)),
    ]

    assert run_down(db, _ONLY_0005) == (m0005.NAME,)
    symbol_cols, candle_cols = _conid_columns(db)
    assert "conid" in symbol_cols and "conid" in candle_cols
    assert _rows(db, "SELECT conid, ticker FROM symbol ORDER BY ticker") == [
        (_US_CONID, "AAPL"),
        (_BTC_IBKR_CONID, "BTC"),
    ]
    assert _rows(
        db,
        "SELECT ticker, conid, COUNT(*) FROM candle GROUP BY ticker, conid "
        "ORDER BY ticker",
    ) == [("AAPL", _US_CONID, 1), ("BTC", _BTC_IBKR_CONID, 4)]
    assert _rows(
        db,
        "SELECT broker, ticker FROM broker_symbol WHERE ticker = 'BTC' ORDER BY broker",
    ) == [("etoro", "BTC"), ("ibkr", "BTC")]
    assert "symbol_ticker_unique" in _indexes(db)


def test_data_0005_refuses_unrecognised_collision_and_missing_conid(db) -> None:
    _seed(db, ((_US_CONID, "BTC", "SMART"),))
    db.execute_sql(
        "INSERT INTO broker_symbol VALUES ('etoro', 'BTC', ?, 't', 'capture:2026-12-13')",
        (_BTC_ETORO_ID,),
    )
    with pytest.raises(MigrationRefused, match="BTC"):
        run_pending(db, DATA_MIGRATIONS)
    symbol_cols, _ = _conid_columns(db)
    assert "conid" in symbol_cols

    fresh = peewee.SqliteDatabase(str(db.database) + ".2")
    _seed_btc_collision(fresh, candle_rows=1)
    run_pending(fresh, DATA_MIGRATIONS)
    fresh.execute_sql(
        "DELETE FROM broker_symbol WHERE broker = 'ibkr' AND ticker = 'AAPL'"
    )
    with pytest.raises(MigrationRefused, match="no ibkr broker_symbol id"):
        run_down(fresh, _ONLY_0005)
    symbol_cols, candle_cols = _conid_columns(fresh)
    assert "conid" not in symbol_cols and "conid" not in candle_cols
