"""``data_0005`` — ``ticker`` is the key; broker ids live only in ``broker_symbol``.

``symbol`` is keyed by ``conid`` and ``candle`` carries a ``conid`` that is not
part of its key. Both say the same thing twice: a broker's opaque instrument id
stored beside a series key. They disagree the moment one instrument is reachable
through two tapes (eToro's crypto ``BTC`` beside IBKR's Grayscale Bitcoin Mini ETF
``BTC`` — same name, incomparable prices), and only ``broker_symbol`` is shaped to
hold that: one row per ``(broker, ticker)``. So this migration:

1. drops ``candle.conid`` (in place — see below);
2. rebuilds ``symbol`` keyed by ``ticker``, dropping ``conid`` entirely;
3. rebuilds ``broker_symbol``'s ticker ``CHECK`` so a broker-qualified key is
   legal (the old check demanded the whole string be upper-case, and a qualifier
   is lower-case by vocabulary);
4. renames the ONE known tape collision to its broker-qualified keys:
   ``BTC`` -> ``BTC@ibkr`` here and in ``candle``/``broker_symbol``, and the seeded
   eToro row to ``BTC@etoro``. Nothing else is renamed: a plain ticker stays the
   norm, and a qualifier exists only where two brokers' tapes truly collide.

``ALTER TABLE ... DROP COLUMN`` is used for ``candle`` because the column is in no
index, key or ``CHECK`` and the column count drops in place — no 7.9M-row copy. It
needs SQLite >= 3.35, so an older library is refused loudly rather than served a
half-migrated file. ``symbol`` cannot use it (``conid`` is the PRIMARY KEY), so it
is rebuilt create/copy/drop/rename — the repo's rename-never-drop shape, with the
old table dropped only as the swap itself.

The collision rename is guarded, not assumed: it runs only where the stored IBKR
id is the known ETF contract, and a plain ticker bound to two brokers' *different*
ids is otherwise REFUSED by name. Nothing here can tell whether two ids are one
instrument (``AAPL`` is 265598 at IBKR and 1001 at eToro), so guessing would be
re-keying data on a hunch — operator work, not a migration (``data_0003``'s rule).

EVERY REFUSAL IS READ-ONLY AND RUNS FIRST (``_audit_forward``): the destructive
``DROP COLUMN`` and the two table rebuilds are unreachable until every gate has
passed. On the real 850MB file a refusal after the drop costs ~555MB of WAL, and
"nothing has been written" must be true of the FILE, not only of the transaction.

The first gate is the identity AGREEMENT: for every ``symbol`` row,
``broker_symbol(ibkr, ticker).broker_id`` must equal ``symbol.conid`` as an
integer. It is not a formality — the real file held one disagreeing row
(``ENI.MI``: symbol 29816844, mapping ``7`` from a live ``search:`` resolution),
and since ``broker_symbol`` becomes the SOLE authority, applying the migration
would bless ``7`` and silently change live routing, candle ownership and the
inverse below. A disagreement is an operator decision, never a migration's.

When IBKR's ``BTC`` is the known contract but the OTHER broker's ``BTC`` is not
the known eToro crypto id (or has no row at all), only IBKR's tape is renamed and
a NOTE goes to stderr: that tape keeps the plain key and its own id, and an
operator comparing the two files must not have to guess why one ``BTC`` survived.

``down`` is a real inverse, not a refusal: every dropped value is reconstructible
(``broker_symbol(ibkr, ticker) -> broker_id`` covers every ``symbol`` row, and a
candle row's id is its ticker's), so it renames the collision back, rebuilds
``symbol`` with ``conid`` as PRIMARY KEY from that mapping, and rebuilds ``candle``
repopulating ``conid`` by join. It refuses — before any write — when a ``symbol``
row has no IBKR id or a candle row has no symbol row, because there the inverse
would lose a row, and when a key it must collapse back is still occupied (mixed
``BTC`` + ``BTC@ibkr`` rows), because there the uniqueness index would otherwise
surface as a bare ``IntegrityError``.

NOTE ON THE LEDGER: ``data_0004`` is NOT edited even though it reads
``symbol.conid``. It is applied on the operator's file, and a migration's text must
stay the history that actually ran; a fresh file therefore walks the same path
(``data_0001`` still builds the shape of its own day) instead of skipping to today.
"""

from __future__ import annotations

import sqlite3
import sys
from dataclasses import dataclass

import peewee

from src.db.introspect import table_columns, table_exists
from src.db.migrations.types import MigrationRefused
from src.db.models.broker_symbol import (
    LEGACY_TICKER_CHECK,
    broker_symbol_ddl,
)

#: The name recorded in ``peewee_migration``.
NAME = "data_0005_ticker_identity"

#: ``DROP COLUMN`` needs this; older libraries are refused, never approximated.
_MIN_SQLITE = (3, 35, 0)

#: The one known tape collision, and the evidence identifying it: the IBKR
#: contract that tape is, and the eToro capture that anchors its crypto id.
_PLAIN = "BTC"
_IBKR_KEY = "BTC@ibkr"
_ETORO_KEY = "BTC@etoro"
_IBKR_ID = "741192224"
_ETORO_ID = "100000"
_ETORO_SOURCE = "capture:2026-12-13"

#: The re-keyed ``symbol`` shape: the ticker alone, no broker id.
_SYMBOL_DDL = (
    "CREATE TABLE symbol__new (ticker TEXT NOT NULL PRIMARY KEY, name TEXT, "
    "market TEXT NOT NULL, currency TEXT NOT NULL)"
)

#: The legacy shapes ``down`` restores, matching what ``data_0001`` builds.
_SYMBOL_LEGACY_DDL = (
    "CREATE TABLE symbol__old (conid INTEGER NOT NULL PRIMARY KEY, "
    "ticker TEXT NOT NULL, market TEXT NOT NULL, currency TEXT NOT NULL, name TEXT)"
)
_CANDLE_LEGACY_DDL = (
    "CREATE TABLE candle__old (id INTEGER PRIMARY KEY AUTOINCREMENT, "
    "ticker TEXT NOT NULL, conid INTEGER NOT NULL REFERENCES symbol(conid), "
    "timestamp INTEGER NOT NULL, open REAL NOT NULL, high REAL NOT NULL, "
    "low REAL NOT NULL, close REAL NOT NULL, volume REAL NOT NULL)"
)
_CANDLE_INDEX = (
    "CREATE UNIQUE INDEX IF NOT EXISTS candle_ticker_timestamp_idx "
    "ON candle (ticker, timestamp)"
)
_SYMBOL_INDEX = (
    "CREATE UNIQUE INDEX IF NOT EXISTS symbol_ticker_unique ON symbol (ticker)"
)

#: The base-only ticker check this migration puts on ``broker_symbol`` is the
#: live model's (``TICKER_BASE_CHECK``), and its DDL text comes from
#: :func:`~src.db.models.broker_symbol.broker_symbol_ddl`: one statement, shared by
#: the baseline, ``data_0004`` and this rebuild, so fresh and upgraded files cannot
#: drift in ``sqlite_master`` (which is what ``data_0004``/``data_0005`` read back
#: to detect state).

#: The check ``data_0004`` created, imported from the same one home.
_LEGACY_TICKER_CHECK = LEGACY_TICKER_CHECK

#: How many disagreeing ``symbol`` rows a refusal names before summarising.
_MAX_NAMED_ROWS = 20


def up(db: peewee.SqliteDatabase) -> None:
    """Re-key ``symbol``, drop both ``conid`` columns, relax the ticker CHECK."""
    moves = _audit_forward(db)
    _drop_candle_conid(db)
    _rekey_symbol(db)
    _rekey_broker_symbol(db)
    for move in moves:
        _move_tape(db, move)


def down(db: peewee.SqliteDatabase) -> None:
    """Restore both ``conid`` columns, the plain ``BTC`` keys and the old CHECK."""
    _require_collapse_safe(db)
    _require_reconstructible(db)
    _rename_backward(db)
    _restore_symbol_conid(db)
    _restore_candle_conid(db)
    _restore_broker_symbol_check(db)


@dataclass(frozen=True)
class _TapeMove:
    """One key the collision rename moves, decided before any write."""

    broker: str
    source: str
    target: str
    evidence: str | None = None


def _audit_forward(db: peewee.SqliteDatabase) -> tuple[_TapeMove, ...]:
    """Every read-only gate of ``up``, in one place, before the first write.

    Returns the collision moves to apply. Nothing here writes: a refusal must cost
    no WAL, and a destructive ``DROP COLUMN`` behind it would cost ~555MB on the
    real file.

    Raises:
        MigrationRefused: the SQLite library is too old, a ``symbol`` ticker is
            missing or not upper-case, a ``symbol.conid`` disagrees with its IBKR
            mapping, or the collision cannot be resolved by the known evidence.
    """
    _require_drop_column()
    _require_keyable_tickers(db)
    _require_agreement(db)
    return _plan_forward(db)


def _require_drop_column() -> None:
    """Refuse an SQLite too old to drop a column in place."""
    if tuple(sqlite3.sqlite_version_info) < _MIN_SQLITE:
        raise MigrationRefused(
            f"data_0005 needs SQLite >= {'.'.join(map(str, _MIN_SQLITE))} to drop "
            f"candle.conid in place; this library is {sqlite3.sqlite_version}. "
            "Upgrade the interpreter's SQLite and re-run — nothing has been written."
        )


def _require_keyable_tickers(db: peewee.SqliteDatabase) -> None:
    """Refuse a ``symbol`` ticker that could not be its own upper-case key."""
    if "conid" not in table_columns(db, "symbol"):
        return
    bad = db.execute_sql(
        "SELECT COUNT(*) FROM symbol WHERE ticker IS NULL OR UPPER(ticker) <> ticker"
    ).fetchone()
    if bad is not None and int(bad[0]):
        raise MigrationRefused(
            "data_0005 cannot key symbol by ticker: "
            f"{int(bad[0])} row(s) have a missing or non-upper-case ticker. Normalise "
            "those rows and re-run; nothing has been written."
        )


def _require_agreement(db: peewee.SqliteDatabase) -> None:
    """Refuse unless ``broker_symbol(ibkr, ticker).broker_id`` IS ``symbol.conid``.

    The migration leaves the mapping as the ONLY place a broker id lives, so any
    disagreement makes one of the two values silently authoritative: ``up`` would
    bless the mapping (routing, candle ownership), and ``down`` would rebuild
    ``conid`` from it. The real file shipped exactly such a pair — ``ENI.MI`` at
    29816844 against a mapping of ``7`` written by a live ``search:`` — so this is
    a gate, not a formality, and it names every offending row for the operator.

    Raises:
        MigrationRefused: a ``symbol`` row's ``conid`` disagrees with (or has no)
            IBKR mapping, or ``broker_symbol`` is absent altogether.
    """
    if "conid" not in table_columns(db, "symbol"):
        return
    if not table_exists(db, "broker_symbol"):
        raise MigrationRefused(
            "data_0005 cannot verify instrument identity: broker_symbol is missing, "
            "so symbol.conid has nowhere to survive. Apply data_0004 first (or "
            "restore a backup); nothing has been written."
        )
    rows = db.execute_sql(
        "SELECT s.ticker, s.conid, b.broker_id FROM symbol s "
        "LEFT JOIN broker_symbol b "
        "ON b.broker = 'ibkr' AND b.ticker = s.ticker "
        "WHERE b.broker_id IS NULL OR CAST(b.broker_id AS INTEGER) <> s.conid "
        "ORDER BY s.ticker"
    ).fetchall()
    if not rows:
        return
    named = ", ".join(
        f"{ticker} (conid {conid}, ibkr {mapped})"
        for ticker, conid, mapped in rows[:_MAX_NAMED_ROWS]
    )
    more = len(rows) - _MAX_NAMED_ROWS
    raise MigrationRefused(
        f"data_0005 refuses to start: {len(rows)} symbol row(s) disagree with their "
        "ibkr broker_symbol id, and this migration would make the mapping the only "
        f"identity: {named}"
        + (f" (+{more} more)" if more > 0 else "")
        + ". Verify the real instrument id, correct those broker_symbol rows ("
        "UPDATE broker_symbol SET broker_id = <verified id> WHERE broker = 'ibkr' "
        "AND ticker = <ticker>), then re-run; nothing has been written."
    )


def _plan_forward(db: peewee.SqliteDatabase) -> tuple[_TapeMove, ...]:
    """The collision renames ``up`` will apply — decided by reading only.

    Raises:
        MigrationRefused: the plain ticker is not the known collision, or a target
            key is already occupied (two tapes would merge into one).
    """
    if not _symbol_has(db, _PLAIN):
        return ()
    ibkr_id = _mapping_id(db, "ibkr", _PLAIN)
    etoro_id = _mapping_id(db, "etoro", _PLAIN)
    if ibkr_id != _IBKR_ID:
        if etoro_id is not None:
            raise MigrationRefused(
                f"data_0005 cannot resolve {_PLAIN}: ibkr quotes {ibkr_id} and etoro "
                f"{etoro_id}, which is not the known collision. Qualify the tickers "
                "by hand (symbol, candle, broker_symbol) and re-run; nothing has been "
                "written."
            )
        return ()
    moves = [_TapeMove("ibkr", _PLAIN, _IBKR_KEY)]
    if etoro_id == _ETORO_ID:
        moves.append(_TapeMove("etoro", _PLAIN, _ETORO_KEY, _ETORO_SOURCE))
    else:
        # Not a refusal: only IBKR's tape is known, so eToro's keeps the plain key
        # and its own id. Said out loud, because a plain `BTC` left beside
        # `BTC@ibkr` is otherwise read as this migration having half-finished.
        print(
            f"data_0005: note — {_PLAIN} is renamed to {_IBKR_KEY} for ibkr ({_IBKR_ID}), "
            f"but the etoro mapping is {etoro_id or 'unmapped'} (known crypto id is "
            f"{_ETORO_ID}), so that tape keeps the plain key {_PLAIN} with its own id. "
            "Qualify it by hand once its id is verified.",
            file=sys.stderr,
        )
    for move in moves:
        if _symbol_has(db, move.target):
            raise MigrationRefused(
                f"data_0005 cannot rename {move.source} to {move.target}: "
                f"{move.target} already exists. Decide which row is the tape you "
                "want, fix it by hand, and re-run; nothing has been written."
            )
    return tuple(moves)


def _require_collapse_safe(db: peewee.SqliteDatabase) -> None:
    """Refuse the inverse before a key it must collapse back is still occupied.

    ``down`` moves ``BTC@ibkr``/``BTC@etoro`` back onto ``BTC``. Where both keys
    are live, SQLite would answer with a bare ``IntegrityError`` (the ticker
    uniqueness index, or ``broker_symbol``'s primary key) after the transaction
    started — safe, but it says nothing about which rows to merge.

    Raises:
        MigrationRefused: a rename source and its plain target both exist.
    """
    for broker, key in (("ibkr", _IBKR_KEY), ("etoro", _ETORO_KEY)):
        if not _symbol_has(db, key):
            continue
        if _symbol_has(db, _PLAIN):
            raise MigrationRefused(
                f"data_0005 cannot be reversed: {key} and {_PLAIN} are both symbol "
                "rows, so collapsing them would merge two tapes' candles under one "
                "key. Merge or delete the rows you want by hand and re-run; nothing "
                "has been written."
            )
        mixed = db.execute_sql(
            "SELECT COUNT(*) FROM candle a JOIN candle b ON a.timestamp = b.timestamp "
            "WHERE a.ticker = ? AND b.ticker = ?",
            (key, _PLAIN),
        ).fetchone()
        if mixed is not None and int(mixed[0]):
            raise MigrationRefused(
                f"data_0005 cannot be reversed: {int(mixed[0])} timestamp(s) carry "
                f"candles under BOTH {key} and {_PLAIN}, so the rename would break "
                "the ticker/timestamp uniqueness. Delete the rows you want to lose "
                "and re-run; nothing has been written."
            )
        clashing = db.execute_sql(
            "SELECT COUNT(*) FROM broker_symbol WHERE broker = ? AND ticker IN (?, ?)",
            (broker, key, _PLAIN),
        ).fetchone()
        if clashing is not None and int(clashing[0]) > 1:
            raise MigrationRefused(
                f"data_0005 cannot be reversed: broker {broker} holds mappings for "
                f"both {key} and {_PLAIN}, so the rename would duplicate its key. "
                "Delete the stale mapping and re-run; nothing has been written."
            )


def _drop_candle_conid(db: peewee.SqliteDatabase) -> None:
    """Drop ``candle.conid`` in place (no-op once it is gone)."""
    if "conid" not in table_columns(db, "candle"):
        return
    db.execute_sql("ALTER TABLE candle DROP COLUMN conid")


def _rekey_symbol(db: peewee.SqliteDatabase) -> None:
    """Rebuild ``symbol`` with ``ticker`` as PRIMARY KEY and no ``conid``.

    ``IF NOT EXISTS`` cannot express a re-key, so the presence of the column is the
    guard: a file already carrying the new shape is left untouched. The tickers
    themselves were validated by ``_require_keyable_tickers``.
    """
    if "conid" not in table_columns(db, "symbol"):
        return
    db.execute_sql(_SYMBOL_DDL)
    db.execute_sql(
        "INSERT INTO symbol__new (ticker, name, market, currency) "
        "SELECT ticker, name, market, currency FROM symbol"
    )
    db.execute_sql("DROP TABLE symbol")
    db.execute_sql("ALTER TABLE symbol__new RENAME TO symbol")


def _rekey_broker_symbol(db: peewee.SqliteDatabase) -> None:
    """Rebuild ``broker_symbol`` so a qualified ticker passes its CHECK.

    The pre-migration check was ``ticker = UPPER(ticker)``, which refused every
    ``BASE@broker`` key; the new one constrains the BASE. Guarded on the stored
    DDL text, so a file already carrying the base-only check is left untouched.
    """
    row = db.execute_sql(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'broker_symbol'"
    ).fetchone()
    if row is None or _LEGACY_TICKER_CHECK not in str(row[0]):
        return
    db.execute_sql(broker_symbol_ddl("broker_symbol__new"))
    db.execute_sql(
        "INSERT INTO broker_symbol__new (broker, ticker, broker_id, updated_at, "
        "source) SELECT broker, ticker, broker_id, updated_at, source "
        "FROM broker_symbol"
    )
    db.execute_sql("DROP TABLE broker_symbol")
    db.execute_sql("ALTER TABLE broker_symbol__new RENAME TO broker_symbol")
    db.execute_sql(
        "CREATE UNIQUE INDEX IF NOT EXISTS broker_symbol_broker_id_unique "
        "ON broker_symbol (broker, broker_id)"
    )
    db.execute_sql(
        "CREATE INDEX IF NOT EXISTS broker_symbol_ticker_idx ON broker_symbol (ticker)"
    )


def _rename_backward(db: peewee.SqliteDatabase) -> None:
    """``BTC@ibkr``/``BTC@etoro`` -> ``BTC`` (the pre-migration spelling)."""
    for broker, key in (("ibkr", _IBKR_KEY), ("etoro", _ETORO_KEY)):
        if _mapping_id(db, broker, key) is None and not _symbol_has(db, key):
            continue
        _move_tape(db, _TapeMove(broker, key, _PLAIN))


def _move_tape(
    db: peewee.SqliteDatabase,
    move: _TapeMove,
) -> None:
    """Rename one tape's key in ``symbol``, ``candle`` and *broker*'s mapping row.

    Every table that names the ticker moves together, so no row is ever left under
    a key its mapping no longer explains. A *target* that already exists is refused:
    two tapes would silently merge into one key.

    Raises:
        MigrationRefused: *target* is already present beside *source*.
    """
    broker, source, target, evidence = (
        move.broker,
        move.source,
        move.target,
        move.evidence,
    )
    if _symbol_has(db, source):
        if _symbol_has(db, target):
            raise MigrationRefused(
                f"data_0005 cannot rename {source} to {target}: {target} already "
                "exists. Decide which row is the tape you want, fix it by hand, and "
                "re-run; nothing has been written."
            )
        db.execute_sql(
            "UPDATE symbol SET ticker = ? WHERE ticker = ?", (target, source)
        )
        db.execute_sql(
            "UPDATE candle SET ticker = ? WHERE ticker = ?", (target, source)
        )
    db.execute_sql(
        "UPDATE broker_symbol SET ticker = ? WHERE broker = ? AND ticker = ?",
        (target, broker, source),
    )
    if evidence is not None:
        db.execute_sql(
            "UPDATE broker_symbol SET source = ? WHERE broker = ? AND ticker = ?",
            (evidence, broker, target),
        )


def _symbol_has(db: peewee.SqliteDatabase, ticker: str) -> bool:
    """Whether ``symbol`` holds *ticker*."""
    found = db.execute_sql(
        "SELECT 1 FROM symbol WHERE ticker = ?", (ticker,)
    ).fetchone()
    return found is not None


def _mapping_id(db: peewee.SqliteDatabase, broker: str, ticker: str) -> str | None:
    """*broker*'s stored instrument id for *ticker* (``None`` when unmapped)."""
    row = db.execute_sql(
        "SELECT broker_id FROM broker_symbol WHERE broker = ? AND ticker = ?",
        (broker, ticker),
    ).fetchone()
    return None if row is None else str(row[0])


def _require_reconstructible(db: peewee.SqliteDatabase) -> None:
    """Refuse the inverse where a dropped ``conid`` could not be rebuilt.

    Two checks, both before any write: every ``symbol`` row must have an IBKR id
    (the only place the value now lives), and every candle ticker must have a
    ``symbol`` row (the join that restores ``candle.conid``).
    """
    if "conid" in table_columns(db, "symbol"):
        return
    unmapped = db.execute_sql(
        "SELECT COUNT(*) FROM symbol s WHERE NOT EXISTS (SELECT 1 FROM broker_symbol b "
        "WHERE b.broker = 'ibkr' AND b.ticker = s.ticker)"
    ).fetchone()
    if unmapped is not None and int(unmapped[0]):
        raise MigrationRefused(
            f"data_0005 cannot be reversed: {int(unmapped[0])} symbol row(s) have no "
            "ibkr broker_symbol id, so their conid is gone. Restore a backup instead."
        )
    orphan = db.execute_sql(
        "SELECT COUNT(DISTINCT c.ticker) FROM candle c WHERE NOT EXISTS "
        "(SELECT 1 FROM symbol s WHERE s.ticker = c.ticker)"
    ).fetchone()
    if orphan is not None and int(orphan[0]):
        raise MigrationRefused(
            f"data_0005 cannot be reversed: {int(orphan[0])} candle ticker(s) have no "
            "symbol row, so their conid is gone. Restore a backup instead."
        )


def _restore_symbol_conid(db: peewee.SqliteDatabase) -> None:
    """Rebuild ``symbol`` with ``conid`` as PRIMARY KEY, read from ``broker_symbol``."""
    if "conid" in table_columns(db, "symbol"):
        return
    db.execute_sql(_SYMBOL_LEGACY_DDL)
    db.execute_sql(
        "INSERT INTO symbol__old (conid, ticker, market, currency, name) "
        "SELECT CAST(b.broker_id AS INTEGER), s.ticker, s.market, s.currency, s.name "
        "FROM symbol s JOIN broker_symbol b "
        "ON b.broker = 'ibkr' AND b.ticker = s.ticker"
    )
    db.execute_sql("DROP TABLE symbol")
    db.execute_sql("ALTER TABLE symbol__old RENAME TO symbol")
    db.execute_sql(_SYMBOL_INDEX)


def _restore_candle_conid(db: peewee.SqliteDatabase) -> None:
    """Rebuild ``candle`` with ``conid`` repopulated by joining ``symbol``.

    A full table copy: the column is NOT NULL and REFERENCES ``symbol``, and SQLite
    cannot add either to an existing table. ``id`` is copied, so the rebuild changes
    no value at all.
    """
    if "conid" in table_columns(db, "candle"):
        return
    db.execute_sql(_CANDLE_LEGACY_DDL)
    db.execute_sql(
        "INSERT INTO candle__old "
        "(id, ticker, conid, timestamp, open, high, low, close, volume) "
        "SELECT c.id, c.ticker, s.conid, c.timestamp, c.open, c.high, c.low, "
        "c.close, c.volume FROM candle c JOIN symbol s ON s.ticker = c.ticker"
    )
    db.execute_sql("DROP TABLE candle")
    db.execute_sql("ALTER TABLE candle__old RENAME TO candle")
    db.execute_sql(_CANDLE_INDEX)


def _restore_broker_symbol_check(db: peewee.SqliteDatabase) -> None:
    """Put ``broker_symbol``'s whole-string upper-case CHECK back.

    Runs last, AFTER the qualified keys are gone: ``BTC@ibkr`` could never satisfy
    it, so the pre-migration spellings have to exist before it is recreated.
    """
    row = db.execute_sql(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'broker_symbol'"
    ).fetchone()
    if row is None or _LEGACY_TICKER_CHECK in str(row[0]):
        return
    db.execute_sql(broker_symbol_ddl("broker_symbol__old", legacy=True))
    db.execute_sql(
        "INSERT INTO broker_symbol__old (broker, ticker, broker_id, updated_at, "
        "source) SELECT broker, ticker, broker_id, updated_at, source "
        "FROM broker_symbol"
    )
    db.execute_sql("DROP TABLE broker_symbol")
    db.execute_sql("ALTER TABLE broker_symbol__old RENAME TO broker_symbol")
    db.execute_sql(
        "CREATE UNIQUE INDEX IF NOT EXISTS broker_symbol_broker_id_unique "
        "ON broker_symbol (broker, broker_id)"
    )
    db.execute_sql(
        "CREATE INDEX IF NOT EXISTS broker_symbol_ticker_idx ON broker_symbol (ticker)"
    )
