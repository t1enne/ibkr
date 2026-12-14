"""``data_0005``'s gates: the refusals that must happen before the first write.

Method: build the real file's SHAPE on a temp sqlite (``data_0001``'s frozen DDL,
then ``data_0002``–``data_0004``), put the real file's one disagreeing identity in
it, and drive the registry. What is asserted is the contract the review found
broken:

* the identity AGREEMENT gate — ``symbol.conid`` must equal
  ``broker_symbol(ibkr, ticker).broker_id`` — refuses by NAME and leaves the
  schema AND the rows exactly as found (zero writes, so no 555MB of WAL);
* once the operator corrects that one row, ``up`` applies and ``down`` restores
  ``conid = 29816844`` exactly (the inverse was lossy on the real file because the
  wrong id won);
* IBKR's ``BTC`` renaming while eToro's mapping is a different id emits a NOTE, not
  silence, and leaves that tape's plain key alone;
* ``down`` with mixed ``BTC`` + ``BTC@ibkr`` candle rows refuses with a message,
  never a bare ``IntegrityError`` from the uniqueness index;
* a fresh file and an upgraded one converge on the same ``sqlite_master`` text;
* the preflight reads identity before AND after the migration (the operator's gate
  cannot be the thing that crashes).
"""

from __future__ import annotations

from collections.abc import Iterator

import peewee
import pytest

from src.data.venue import try_series_key
from src.db.introspect import table_columns
from src.db.migrations import preflight
from src.db.migrations.runner import run_down, run_pending
from src.db.migrations.types import Migration, MigrationRefused, Registry
from src.db.migrations.versions import DATA_MIGRATIONS
from src.db.migrations.versions import data_0005_ticker_identity as m0005

pytestmark = pytest.mark.db

#: The real file's one hand-verified mismatch: ``ENI.MI`` is 29816844, and a live
#: ``search:`` resolution once wrote ``7`` into its mapping.
_ENI_CONID = 29816844
_ENI_POISON = "7"
_ENI_POISON_SOURCE = "search:2026-12-14"
_BTC_IBKR_CONID = 741192224
_BTC_ETORO_ID = "100000"
_AAPL_CONID = 268995

#: The pre-``data_0005`` registry: the file the operator is about to migrate.
_UP_TO_0004: Registry = DATA_MIGRATIONS[:4]

#: ``data_0005`` alone, so its inverse can be exercised without unwinding the
#: irreversible migrations before it.
_ONLY_0005: Registry = (Migration(name=m0005.NAME, up=m0005.up, down=m0005.down),)


@pytest.fixture()
def db(tmp_path) -> Iterator[peewee.SqliteDatabase]:
    """An isolated sqlite file built at ``data_0004`` level with real rows."""
    database = peewee.SqliteDatabase(str(tmp_path / "data.sqlite"))
    yield database


def _seed_at_0004(db: peewee.SqliteDatabase, *, btc_etoro_id: str | None) -> None:
    """Build the operator's pre-``data_0005`` shape: 0001..0004 plus real rows.

    ``symbol``/``candle`` come from ``data_0001``'s frozen DDL, ``broker_symbol``
    from ``data_0004``'s backfill, and the three listings are the real file's
    (``ENI.MI`` 29816844, ``AAPL``, and the ``BTC`` tape collision). Rows go in
    between the two registry slices because ``data_0004`` backfills from
    ``symbol.conid``.
    """
    run_pending(db, DATA_MIGRATIONS[:1])
    for conid, ticker, market in (
        (_ENI_CONID, "ENI.MI", "BVME"),
        (_AAPL_CONID, "AAPL", "SMART"),
        (_BTC_IBKR_CONID, "BTC", "SMART"),
    ):
        db.execute_sql(
            "INSERT INTO symbol (conid, ticker, market, currency, name) "
            "VALUES (?, ?, ?, 'USD', NULL)",
            (conid, ticker, market),
        )
    for timestamp in range(3):
        db.execute_sql(
            "INSERT INTO candle (ticker, conid, timestamp, open, high, low, close, "
            "volume) VALUES ('ENI.MI', ?, ?, 1, 2, 0.5, 1.5, 10)",
            (_ENI_CONID, timestamp),
        )
        db.execute_sql(
            "INSERT INTO candle (ticker, conid, timestamp, open, high, low, close, "
            "volume) VALUES ('BTC', ?, ?, 1, 2, 0.5, 1.5, 10)",
            (_BTC_IBKR_CONID, timestamp),
        )
    run_pending(db, _UP_TO_0004)
    if btc_etoro_id is not None:
        db.execute_sql(
            "INSERT INTO broker_symbol VALUES ('etoro', 'BTC', ?, 't', "
            "'capture:2026-12-13')",
            (btc_etoro_id,),
        )


def _poison_eni_mapping(db: peewee.SqliteDatabase) -> None:
    """Write the real file's disagreement: mapping ``7`` beside conid 29816844."""
    db.execute_sql(
        "UPDATE broker_symbol SET broker_id = ?, source = ? "
        "WHERE broker = 'ibkr' AND ticker = 'ENI.MI'",
        (_ENI_POISON, _ENI_POISON_SOURCE),
    )


def _corrected(db: peewee.SqliteDatabase) -> None:
    """The operator's fix, after verifying the contract id by hand."""
    db.execute_sql(
        "UPDATE broker_symbol SET broker_id = ?, source = 'seed' "
        "WHERE broker = 'ibkr' AND ticker = 'ENI.MI'",
        (str(_ENI_CONID),),
    )


def _rows(db: peewee.SqliteDatabase, sql: str) -> list[tuple[object, ...]]:
    return [tuple(row) for row in db.execute_sql(sql).fetchall()]


def _applied(db: peewee.SqliteDatabase) -> set[str]:
    return {
        str(row[0])
        for row in db.execute_sql("SELECT name FROM peewee_migration").fetchall()
    }


def test_up_refuses_a_disagreeing_identity_and_writes_nothing(db):
    """B1: the mapping is about to become the only id, so a mismatch is a refusal."""
    _seed_at_0004(db, btc_etoro_id=_BTC_ETORO_ID)
    _poison_eni_mapping(db)
    symbol_rows = _rows(db, "SELECT conid, ticker, market FROM symbol ORDER BY ticker")
    mapping_rows = _rows(db, "SELECT * FROM broker_symbol ORDER BY broker, ticker")
    candle_rows = _rows(db, "SELECT ticker, conid, COUNT(*) FROM candle GROUP BY 1, 2")

    with pytest.raises(MigrationRefused) as refused:
        run_pending(db, DATA_MIGRATIONS)

    message = str(refused.value)
    assert "ENI.MI" in message
    assert str(_ENI_CONID) in message, "the gate names the symbol row's own id"
    assert _ENI_POISON in message, "and the id that would have won"
    # Zero writes: the destructive drop never ran, so nothing was paid for in WAL.
    assert "conid" in table_columns(db, "symbol")
    assert "conid" in table_columns(db, "candle")
    assert _rows(db, "SELECT conid, ticker, market FROM symbol ORDER BY ticker") == (
        symbol_rows
    )
    assert _rows(db, "SELECT * FROM broker_symbol ORDER BY broker, ticker") == (
        mapping_rows
    )
    assert (
        _rows(db, "SELECT ticker, conid, COUNT(*) FROM candle GROUP BY 1, 2")
        == candle_rows
    )
    assert m0005.NAME not in _applied(db)


def test_up_refuses_a_symbol_row_with_no_ibkr_mapping(db):
    """No mapping is no identity: the inverse could not restore a ``conid``."""
    _seed_at_0004(db, btc_etoro_id=None)
    db.execute_sql(
        "DELETE FROM broker_symbol WHERE broker = 'ibkr' AND ticker = 'AAPL'"
    )

    with pytest.raises(MigrationRefused, match="AAPL"):
        run_pending(db, DATA_MIGRATIONS)

    assert "conid" in table_columns(db, "symbol"), "a refusal is not a half-migration"


def test_agreement_then_up_and_down_restore_the_verified_conid_exactly(db):
    """The B1 pin end to end: after the operator's fix the inverse is lossless.

    This is the test that would have caught the review's blocker: with the poison
    in place the refusal fires; once the mapping is corrected, ``up`` applies and
    ``down`` brings back 29816844 on the symbol row AND on all three of its candles
    (before the gate, the inverse returned 7).
    """
    _seed_at_0004(db, btc_etoro_id=_BTC_ETORO_ID)
    _poison_eni_mapping(db)
    with pytest.raises(MigrationRefused):
        run_pending(db, DATA_MIGRATIONS)

    _corrected(db)
    names = run_pending(db, DATA_MIGRATIONS)

    assert names[-1] == m0005.NAME
    assert "conid" not in table_columns(db, "symbol")
    assert "conid" not in table_columns(db, "candle")
    assert _rows(
        db,
        "SELECT ticker, broker_id FROM broker_symbol "
        "WHERE broker = 'ibkr' AND ticker = 'ENI.MI'",
    ) == [("ENI.MI", str(_ENI_CONID))]

    assert run_down(db, _ONLY_0005) == (m0005.NAME,)

    assert _rows(db, "SELECT ticker, conid FROM symbol ORDER BY ticker") == [
        ("AAPL", _AAPL_CONID),
        ("BTC", _BTC_IBKR_CONID),
        ("ENI.MI", _ENI_CONID),
    ]
    assert _rows(
        db,
        "SELECT DISTINCT ticker, conid FROM candle WHERE ticker = 'ENI.MI'",
    ) == [("ENI.MI", _ENI_CONID)]


def test_the_note_names_an_etoro_btc_that_keeps_its_plain_key(db, capsys):
    """Minor (a): only IBKR's tape is known, so that one is not a silent half-job."""
    _seed_at_0004(db, btc_etoro_id="999")

    run_pending(db, DATA_MIGRATIONS)

    note = capsys.readouterr().err
    assert "note" in note
    assert "BTC@ibkr" in note
    assert "999" in note
    assert "keeps the plain key BTC" in note
    # eToro's tape is only a MAPPING here (no symbol/candle rows of its own), so
    # what must NOT happen is that its row is renamed onto a key IBKR now owns.
    assert _rows(db, "SELECT ticker FROM symbol ORDER BY ticker") == [
        ("AAPL",),
        ("BTC@ibkr",),
        ("ENI.MI",),
    ]
    assert _rows(
        db,
        "SELECT broker, ticker, broker_id FROM broker_symbol WHERE ticker LIKE 'BTC%'",
    ) == [("ibkr", "BTC@ibkr", str(_BTC_IBKR_CONID)), ("etoro", "BTC", "999")]


def test_down_refuses_mixed_btc_and_qualified_candle_rows(db):
    """Minor (b): a collision is named, never a bare IntegrityError."""
    _seed_at_0004(db, btc_etoro_id=_BTC_ETORO_ID)
    run_pending(db, DATA_MIGRATIONS)
    # A plain ``BTC`` bar beside the migrated tape at the SAME timestamp: the
    # rename back would break the ticker/timestamp uniqueness index.
    db.execute_sql(
        "INSERT INTO candle (ticker, timestamp, open, high, low, close, volume) "
        "VALUES ('BTC', 0, 1, 2, 0.5, 1.5, 10)"
    )

    with pytest.raises(MigrationRefused, match="BOTH BTC@ibkr and BTC"):
        run_down(db, _ONLY_0005)

    assert "conid" not in table_columns(db, "candle"), "the refused inverse wrote none"


def _schema(db: peewee.SqliteDatabase) -> dict[str, object]:
    """The comparable schema: normalised DDL text, columns, PK, and indexes."""
    tables = {
        str(name): " ".join(str(sql or "").split())
        for name, sql in db.execute_sql(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table' "
            "AND name IN ('symbol', 'candle', 'broker_symbol')"
        ).fetchall()
    }
    columns = {
        name: tuple(
            (str(row[1]), str(row[2]), int(row[5]))
            for row in db.execute_sql(f"PRAGMA table_info({name})").fetchall()
        )
        for name in tables
    }
    indexes = {
        str(row[0]): " ".join(str(row[1] or "").split())
        for row in db.execute_sql(
            "SELECT name, sql FROM sqlite_master WHERE type = 'index' "
            "AND sql IS NOT NULL"
        ).fetchall()
    }
    return {"tables": tables, "columns": columns, "indexes": indexes}


def test_a_fresh_file_and_an_upgraded_file_converge_on_one_schema(db, tmp_path):
    """Minor (d): the two paths must not drift in ``sqlite_master``.

    ``data_0004``/``data_0005`` both DETECT state by reading that text, so a fresh
    file whose ``broker_symbol`` came from the peewee model and an upgraded one
    whose came from ``data_0004``'s DDL would disagree about whether the rebuild is
    still owed. Compared after whitespace normalisation, over both files.
    """
    fresh = peewee.SqliteDatabase(str(tmp_path / "fresh.sqlite"))
    run_pending(fresh, DATA_MIGRATIONS)
    _seed_at_0004(db, btc_etoro_id=_BTC_ETORO_ID)
    run_pending(db, DATA_MIGRATIONS)

    assert _schema(db) == _schema(fresh)


def test_the_preflight_answers_before_and_after_the_migration(db):
    """M2: the operator's gate cannot be the thing that raises ``no such column``."""
    _seed_at_0004(db, btc_etoro_id=_BTC_ETORO_ID)

    before = preflight.report(db, try_series_key)
    assert before.ok, "the pre-0005 shape is clean"

    run_pending(db, DATA_MIGRATIONS)

    after = preflight.report(db, try_series_key)
    assert after.ok
    # A post-migration tape that no IBKR mapping covers: the reader must report it
    # instead of inventing an id (a symbol row CAN exist without one now).
    db.execute_sql(
        "INSERT INTO symbol (ticker, name, market, currency) "
        "VALUES ('BTC@etoro', 'Bitcoin', 'CRYPTO', 'USD')"
    )
    (finding,) = preflight.report(db, try_series_key).unmapped
    assert (finding.ident, finding.ticker) == ("unmapped", "BTC@etoro")
    listings = preflight.read_listings(db)
    assert {listing.ticker: listing.ident for listing in listings} == {
        "AAPL": str(_AAPL_CONID),
        "BTC@etoro": "unmapped",
        "BTC@ibkr": str(_BTC_IBKR_CONID),
        "ENI.MI": str(_ENI_CONID),
    }


def test_the_preflight_still_names_a_mis_keyed_row_after_the_migration(db):
    """The post-0005 read is not merely alive: it still names the offending row."""
    _seed_at_0004(db, btc_etoro_id=None)
    run_pending(db, DATA_MIGRATIONS)
    for table in ("symbol", "candle"):
        db.execute_sql(f"UPDATE {table} SET ticker = 'ENI' WHERE ticker = 'ENI.MI'")
    db.execute_sql(
        "UPDATE broker_symbol SET ticker = 'ENI' WHERE broker = 'ibkr' "
        "AND ticker = 'ENI.MI'"
    )

    report = preflight.report(db, try_series_key)

    assert not report.ok
    (finding,) = report.miskeyed
    assert (finding.ticker, finding.market, finding.derived) == (
        "ENI",
        "BVME",
        "ENI.MI",
    )
    assert finding.ident == str(_ENI_CONID), "named by its broker_symbol id"
    assert any("mis-keyed: id 29816844 ENI" in line for line in report.lines())
