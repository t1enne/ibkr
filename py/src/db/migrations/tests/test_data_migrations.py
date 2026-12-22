"""The candle file's data migrations: one series key per listing, no broker ids.

Exercised on a temp sqlite file seeded with the real file's shape (two ``EA``
listings, one stored under a key its venue does not derive), and the assertions
are the contract:

* the registry applies once and a second run applies nothing;
* the unique index exists, the orphan index is gone, and a duplicate ticker is
  refused by SQLite rather than by a reader's diligence;
* the preflight refuses a mis-keyed row / an unmapped venue with the offending
  row named, so the index can never be built over ambiguous data — re-keying one
  listing is operator work, not a migration;
* ``down`` of ``data_0003`` drops exactly its own index and no row;
* the migration carries its OWN frozen venue vocabulary, so history cannot drift
  with :mod:`src.data.venue`;
* ``data_0005`` leaves ``ticker`` as ``symbol``'s primary key with no ``conid``
  anywhere, renames the known ``BTC`` tape collision, keeps every row, and has a
  real inverse.
"""

from __future__ import annotations

from collections.abc import Iterator

import peewee
import pytest

from src.db.migrations.runner import run_down, run_pending
from src.db.migrations.types import Migration, MigrationRefused, Registry
from src.db.migrations.versions import DATA_MIGRATIONS
from src.db.migrations.versions import data_0003_symbol_ticker_unique as m0003
from src.db.migrations.versions import data_0004_broker_symbol as m0004
from src.db.migrations.versions import data_0005_ticker_identity as m0005
from src.db.migrations.versions import data_0006_fundamentals_wide as m0006
from src.db.migrations.versions import data_0007_symbol_delisted_at as m0007

pytestmark = pytest.mark.db

_MEXI_CONID = 295338948
_US_CONID = 268995

#: The real file's pre-``data_0005`` identity (the known BTC tape collision).
_BTC_IBKR_CONID = 741192224
_BTC_ETORO_ID = "100000"

#: The index migration alone, so a refusal/down can be exercised on its own.
_INDEX_ONLY: Registry = (Migration(name=m0003.NAME, up=m0003.up, down=m0003.down),)

#: ``data_0005`` alone: its inverse cannot unwind the irreversible migrations
#: before it, so an unwind test targets it exactly.
_ONLY_0005: Registry = (Migration(name=m0005.NAME, up=m0005.up, down=m0005.down),)


@pytest.fixture()
def db(tmp_path) -> Iterator[peewee.SqliteDatabase]:
    """An isolated sqlite file with the real ``symbol``/``candle`` tables."""
    database = peewee.SqliteDatabase(str(tmp_path / "data.sqlite"))
    yield database


def _seed(db: peewee.SqliteDatabase, rows: tuple[tuple[int, str, str], ...]) -> None:
    """Build the file AS OF ``data_0001`` and insert ``(conid, ticker, market)``.

    The historical shape on purpose: these tests exercise the history, and
    ``data_0003``/``data_0004`` read ``symbol.conid``, which only ``data_0005``
    drops. Building the legacy shape also means the re-key and the collision
    rename run over rows that really carry a ``conid``.
    """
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


def test_a_fresh_file_applies_the_registry_in_tuple_order_once(db):
    names = run_pending(db, DATA_MIGRATIONS)

    assert names == (
        "data_0001_baseline",
        "data_0002_drop_migrated_live_tables",
        m0003.NAME,
        m0004.NAME,
        m0005.NAME,
        m0006.NAME,
        m0007.NAME,
    )
    assert run_pending(db, DATA_MIGRATIONS) == (), "a second run applies once"
    assert "symbol_symbol_idx" not in _indexes(db)
    assert "delisted_at" in {
        str(r[1]) for r in db.execute_sql("PRAGMA table_info(symbol)")
    }
    # ``data_0005`` makes the ticker the PRIMARY KEY, so the standalone unique
    # index ``data_0003`` added is now redundant and goes with the old table.
    assert "symbol_ticker_unique" not in _indexes(db)
    with pytest.raises(peewee.IntegrityError):
        db.execute_sql(
            "INSERT INTO symbol (ticker, market, currency) VALUES ('X','X','X')"
        )
        db.execute_sql(
            "INSERT INTO symbol (ticker, market, currency) VALUES ('X','X','X')"
        )


def test_the_index_refuses_a_duplicate_ticker_and_down_gives_it_back(db):
    """``down`` is the lossless inverse: the constraint goes, no row does."""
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


def test_a_split_series_needs_no_migration(db):
    """A re-keyed listing satisfies the index: the one-off fix is data, not history."""
    _seed(db, ((_US_CONID, "EA", "SMART"), (_MEXI_CONID, "EA.MX", "MEXI")))

    assert run_pending(db, DATA_MIGRATIONS) == (
        "data_0002_drop_migrated_live_tables",
        m0003.NAME,
        m0004.NAME,
        m0005.NAME,
        m0006.NAME,
        m0007.NAME,
    ), "the baseline was already applied by the seed"


def test_the_preflight_refuses_the_mis_keyed_row_and_names_it(db):
    """The index cannot be built over a listing stored under the wrong key."""
    _seed(db, ((_US_CONID, "EA", "SMART"), (_MEXI_CONID, "EA", "MEXI")))

    with pytest.raises(MigrationRefused, match=str(_MEXI_CONID)):
        run_pending(db, _INDEX_ONLY)

    assert "symbol_ticker_unique" not in _indexes(db), "a refusal writes nothing"


def test_the_preflight_refuses_an_unmapped_venue(db):
    """A venue with no key rule is data the operator must fix, not a suffix."""
    _seed(db, ((42, "SHOP", "TSX"),))

    with pytest.raises(MigrationRefused, match="unmapped venue TSX"):
        run_pending(db, _INDEX_ONLY)


def test_the_migration_carries_its_own_frozen_vocabulary():
    """A historical migration must not change because src/data/venue.py grew."""
    assert m0003.series_key("EA", "MEXI") == "EA.MX"
    assert m0003.series_key("SHOP", "TSX") is None
    assert m0003.series_key("AAPL", "SMART") == "AAPL"


def test_data_0004_backfills_ibkr_rows_once_and_preserves_symbol(db):
    """Every symbol row gains exactly one ('ibkr', ticker, str(conid)) row.

    Zero etoro rows come from the migration; a registry re-run is a no-op
    (idempotence is the version registry, never INSERT OR IGNORE); symbol
    rows themselves are untouched BY THIS MIGRATION (``data_0005`` is the one
    that re-keys them, so this test stops before it).
    """
    _seed(db, ((_US_CONID, "EA", "SMART"), (_MEXI_CONID, "SHOP", "SMART")))
    run_pending(db, DATA_MIGRATIONS[:4])
    rows = _rows(
        db,
        "SELECT broker, ticker, broker_id, source FROM broker_symbol ORDER BY ticker",
    )
    assert rows == [
        ("ibkr", "EA", str(_US_CONID), "seed"),
        ("ibkr", "SHOP", str(_MEXI_CONID), "seed"),
    ]
    assert run_pending(db, DATA_MIGRATIONS[:4]) == ()
    assert _rows(db, "SELECT COUNT(*) FROM broker_symbol") == [(2,)]
    assert _rows(db, "SELECT COUNT(*) FROM symbol") == [(2,)]


def test_data_0004_fresh_file_has_table_and_ticker_check(db):
    """Fresh path: baseline create_tables + data_0004 IF NOT EXISTS both hold.

    The uppercase CHECK is a series-key invariant on BOTH paths; the UNIQUE
    (broker, broker_id) index refuses a second ticker for one broker id.
    """
    run_pending(db, DATA_MIGRATIONS)
    db.execute_sql("INSERT INTO broker_symbol VALUES ('ibkr', 'EA', '1', 't', 'seed')")
    with pytest.raises(peewee.IntegrityError):
        db.execute_sql(
            "INSERT INTO broker_symbol VALUES ('ibkr', 'ea', '2', 't', 'seed')"
        )
    with pytest.raises(peewee.IntegrityError):
        db.execute_sql(
            "INSERT INTO broker_symbol VALUES ('ibkr', 'SHOP', '1', 't', 'seed')"
        )


def _seed_btc_collision(db: peewee.SqliteDatabase, candle_rows: int = 3) -> None:
    """The real file's BTC collision: two brokers, one plain ticker, N bars."""
    _seed(db, ((_BTC_IBKR_CONID, "BTC", "SMART"), (_US_CONID, "AAPL", "SMART")))
    # Only the eToro rows are seeded: ``data_0004`` backfills the IBKR ones from
    # ``symbol.conid``, and seeding them too would collide on the UNIQUE id index.
    db.execute_sql(
        "INSERT INTO broker_symbol VALUES ('etoro', 'AAPL', '1001', 't', "
        "'search:2026-12-13')"
    )
    db.execute_sql(
        "INSERT INTO broker_symbol VALUES ('etoro', 'BTC', ?, 't', "
        "'capture:2026-12-13')",
        (_BTC_ETORO_ID,),
    )
    for i in range(candle_rows):
        db.execute_sql(
            "INSERT INTO candle (ticker, conid, timestamp, open, high, low, close, "
            "volume) VALUES ('BTC', ?, ?, 1, 2, 0.5, 1.5, 10)",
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


def test_data_0005_keys_symbol_by_ticker_and_drops_every_conid(db):
    """No broker id survives in ``symbol``/``candle``; every row does."""
    _seed_btc_collision(db)
    symbol_before = _rows(db, "SELECT COUNT(*) FROM symbol")
    candle_before = _rows(db, "SELECT COUNT(*) FROM candle")

    run_pending(db, DATA_MIGRATIONS)

    symbol_cols, candle_cols = _conid_columns(db)
    assert "conid" not in symbol_cols
    assert "conid" not in candle_cols
    assert _rows(db, "SELECT COUNT(*) FROM symbol") == symbol_before
    assert _rows(db, "SELECT COUNT(*) FROM candle") == candle_before
    # The PK is the ticker: a second row for one key is refused by SQLite.
    with pytest.raises(peewee.IntegrityError):
        db.execute_sql(
            "INSERT INTO symbol (ticker, market, currency) VALUES ('AAPL', 'X', 'USD')"
        )
    assert "candle_ticker_timestamp_idx" in _indexes(db)


def test_data_0005_renames_the_known_btc_collision_on_every_table(db):
    """``BTC`` becomes the two tapes it always was, mapped to their own ids."""
    _seed_btc_collision(db, candle_rows=5)

    run_pending(db, DATA_MIGRATIONS)

    assert _rows(db, "SELECT ticker FROM symbol ORDER BY ticker") == [
        ("AAPL",),
        ("BTC@ibkr",),
    ]
    assert _rows(
        db,
        "SELECT ticker, COUNT(*) FROM candle WHERE ticker LIKE 'BTC%' GROUP BY ticker",
    ) == [("BTC@ibkr", 5)]
    assert _rows(
        db,
        "SELECT broker, ticker, broker_id, source FROM broker_symbol "
        "WHERE ticker LIKE 'BTC%' ORDER BY broker",
    ) == [
        ("etoro", "BTC@etoro", _BTC_ETORO_ID, "capture:2026-12-13"),
        ("ibkr", "BTC@ibkr", str(_BTC_IBKR_CONID), "seed"),
    ]


def test_data_0005_refuses_an_unrecognised_collision_and_writes_nothing(db):
    """A ``BTC`` that is NOT the known collision is operator work, not a guess.

    A plain ticker quoted by both brokers is normal (``AAPL`` is 265598 at IBKR and
    1001 at eToro), so the rename keys on the exact evidence, and any other
    ``BTC`` refuses by name instead of being re-keyed on a hunch.
    """
    _seed(db, ((_US_CONID, "BTC", "SMART"),))
    db.execute_sql(
        "INSERT INTO broker_symbol VALUES ('etoro', 'BTC', ?, 't', "
        "'capture:2026-12-13')",
        (_BTC_ETORO_ID,),
    )

    with pytest.raises(MigrationRefused, match="BTC"):
        run_pending(db, DATA_MIGRATIONS)

    symbol_cols, _ = _conid_columns(db)
    assert "conid" in symbol_cols, "a refusal leaves the schema as it was found"


def test_data_0005_down_restores_both_conids_and_the_plain_btc_keys(db):
    """The inverse is real: every dropped value is reconstructible."""
    _seed_btc_collision(db, candle_rows=4)
    run_pending(db, DATA_MIGRATIONS)
    assert run_down(db, _ONLY_0005) == (m0005.NAME,)

    symbol_cols, candle_cols = _conid_columns(db)
    assert "conid" in symbol_cols
    assert "conid" in candle_cols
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


def test_data_0005_refuses_the_inverse_when_a_conid_is_gone(db):
    """No IBKR id means no ``conid``: refuse before any write, never invent one."""
    _seed_btc_collision(db, candle_rows=1)
    run_pending(db, DATA_MIGRATIONS)
    db.execute_sql(
        "DELETE FROM broker_symbol WHERE broker = 'ibkr' AND ticker = 'AAPL'"
    )

    with pytest.raises(MigrationRefused, match="no ibkr broker_symbol id"):
        run_down(db, _ONLY_0005)

    symbol_cols, candle_cols = _conid_columns(db)
    assert "conid" not in symbol_cols, "the refused inverse wrote nothing"
    assert "conid" not in candle_cols


def test_data_0005_fresh_file_takes_a_qualified_ticker_but_not_a_lowercase_base(db):
    """The rebuilt CHECK constrains the BASE, so a broker qualifier is legal."""
    run_pending(db, DATA_MIGRATIONS)
    db.execute_sql(
        "INSERT INTO broker_symbol VALUES ('ibkr', 'BTC@ibkr', '1', 't', 'seed')"
    )
    with pytest.raises(peewee.IntegrityError):
        db.execute_sql(
            "INSERT INTO broker_symbol VALUES ('ibkr', 'btc@ibkr', '2', 't', 'seed')"
        )
    with pytest.raises(peewee.IntegrityError):
        db.execute_sql(
            "INSERT INTO broker_symbol VALUES ('ibkr', '@ibkr', '3', 't', 'seed')"
        )
