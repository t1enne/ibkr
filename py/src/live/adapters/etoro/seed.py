"""Offline ``broker_symbol`` seed tool — the ONLY post-migration writer.

Run by one operator, outside any cycle, against a reviewed seed file
(JSON list of ``{broker, ticker, broker_id, source}``). It prints a diff
(insert/update/conflict/no-op per row) and applies nothing unless ``--apply``
is given. Validation precedes any SQL: broker spelling against
``BrokerName`` from :mod:`src.live.scope` (never bt's same-named vocab),
UPPERCASE ticker present in ``symbol`` or ``candle``, canonical ASCII
``broker_id``, and no ``(broker, broker_id)`` already bound to a different
ticker. Apply is ONE ``BEGIN IMMEDIATE`` transaction with explicit
``ON CONFLICT(broker, ticker) DO UPDATE`` upserts — any violation rolls
back every row; ``INSERT OR IGNORE`` is banned (spec §D.7).

SOURCE STRENGTH GATES EVERY OVERWRITE (``capture:`` > ``seed`` > ``search:``, see
:func:`~src.db.models.broker_symbol.decide_mapping_write`): an equal-or-weaker
claim on a different id is REFUSED by name, and only a stronger one may re-point a
row. This is the ``ENI.MI`` lesson — a live ``search:`` overwrote a ``seed`` id
and the migration would have blessed the wrong instrument. Strength is checked in
:func:`validate_rows` (before any SQL) and the diff says ``no-op``/``update`` to
match, so ``--apply`` confirms what will actually land.

Manual-SQL emergency runbook (operator only, never a cycle): use the same
upsert shape and columns, and FIRST check the broker spelling is exactly
``'ibkr'`` or ``'etoro'`` lowercase — the manual path bypasses vocab
validation, and a typo row is dead (blocks the cycle, fail-closed).
Id-swaps between two tickers trip UNIQUE mid-apply: apply those in two
steps. The TypeScript pipeline must NEVER write ``broker_symbol``.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import get_args

from src.data.ticker import broker_of, normalise, require_broker
from src.db.models.broker_symbol import (
    SourceConflict,
    canonical_broker_id,
    decide_mapping_write,
)
from src.live.scope import BrokerName

# Public: adapter resolver reuses this exact shape (no second copy).
SOURCE_SHAPE = re.compile(
    r"(seed|search:[0-9]{4}-[0-9]{2}-[0-9]{2}|capture:[0-9]{4}-[0-9]{2}-[0-9]{2})"
)
_UPSERT = (
    "INSERT INTO broker_symbol (broker, ticker, broker_id, updated_at, source) "
    "VALUES (?, ?, ?, ?, ?) "
    "ON CONFLICT(broker, ticker) DO UPDATE SET "
    "broker_id=excluded.broker_id, updated_at=excluded.updated_at, "
    "source=excluded.source"
)


@dataclass(frozen=True)
class SeedRow:
    """One validated seed input row (broker_id already canonical)."""

    broker: str
    ticker: str
    broker_id: str
    source: str


class SeedRejected(ValueError):
    """A seed row failed validation; no SQL has run."""


def _series_key(broker: object, raw: object) -> str:
    """The row's series key: grammar-validated, qualifier matching *broker*.

    A qualified key (``BTC@etoro``) is the honest way to name a tape whose plain
    ticker names another broker's instrument; a key qualified for a DIFFERENT
    broker is refused here, because seeding it would bind one broker's id to
    another broker's tape.

    Raises:
        SeedRejected: not a string, malformed, or qualified for another broker.
    """
    if not isinstance(raw, str):
        raise SeedRejected(f"ticker {raw!r} is not a string")
    try:
        return require_broker(normalise(raw), str(broker))
    except ValueError as exc:
        raise SeedRejected(str(exc)) from None


def _now_iso() -> str:
    """The tool clock's ISO8601 UTC stamp, written on every insert/update."""
    return datetime.now(UTC).isoformat()


def validate_rows(
    raw: Sequence[object], conn: sqlite3.Connection
) -> tuple[SeedRow, ...]:
    """Validate raw seed dicts against vocab, shape, and the data DB. No writes.

    An ORPHAN check exception: an unqualified ticker must name a stored series (in
    ``symbol`` or ``candle``), while a broker-qualified one need not — a tape can
    exist at one broker only (eToro's crypto ``BTC@etoro`` has no IBKR candles), and
    the qualifier already pins which broker it belongs to.

    Rejects (``SeedRejected``): a broker outside ``BrokerName``, a malformed
    ticker or one qualified for another broker, an orphan ticker (in neither
    ``symbol`` nor ``candle``), a non-canonical ``broker_id``, a malformed
    ``source``, a ``(broker, broker_id)`` already bound to a different ticker, or a
    duplicate ``(broker, ticker)`` with a differing ``broker_id`` — in the file or
    the DB.
    """
    rows: list[SeedRow] = []
    bound: dict[tuple[str, str], str] = {}
    bound_by_ticker: dict[tuple[str, str], str] = {}
    for item in raw:
        if not isinstance(item, dict):
            raise SeedRejected(f"seed row is not an object: {item!r}")
        broker, ticker = item.get("broker"), item.get("ticker")
        broker_id, source = item.get("broker_id"), item.get("source")
        if broker not in get_args(BrokerName):
            raise SeedRejected(
                f"broker {broker!r} not in BrokerName {get_args(BrokerName)}"
            )
        ticker = _series_key(broker, ticker)
        canon = canonical_broker_id(broker_id)
        if canon is None:
            raise SeedRejected(
                f"broker_id {broker_id!r} is not canonical ASCII decimal"
            )
        if not isinstance(source, str) or SOURCE_SHAPE.fullmatch(source) is None:
            raise SeedRejected(
                f"source {source!r} is not 'seed', 'search:<date>', or 'capture:<date>'"
            )
        known = conn.execute(
            "SELECT 1 FROM symbol WHERE ticker = ? UNION SELECT 1 FROM candle "
            "WHERE ticker = ? LIMIT 1",
            (ticker, ticker),
        ).fetchone()
        if known is None and broker_of(ticker) is None:
            raise SeedRejected(f"ticker {ticker} in neither symbol nor candle (orphan)")
        clash = conn.execute(
            "SELECT ticker FROM broker_symbol WHERE broker = ? AND broker_id = ?",
            (broker, canon),
        ).fetchone()
        if clash is not None and clash[0] != ticker:
            raise SeedRejected(f"{broker}:{canon} already bound to {clash[0]}")
        # Source strength, checked here so a refusal costs no transaction: an
        # equal-or-weaker claim must never re-point a stored id (that is how
        # ENI.MI's 29816844 became '7'), and `--apply` is confirmed against a diff
        # that already knows the row will be refused.
        stored = conn.execute(
            "SELECT broker_id, source FROM broker_symbol WHERE broker = ? AND ticker = ?",
            (broker, ticker),
        ).fetchone()
        try:
            decide_mapping_write(
                ticker=ticker,
                existing=None if stored is None else (stored[0], stored[1]),
                broker_id=canon,
                source=source,
            )
        except SourceConflict as exc:
            raise SeedRejected(str(exc)) from None
        prior = bound.setdefault((str(broker), canon), ticker)
        if prior != ticker:
            raise SeedRejected(f"{broker}:{canon} bound to two tickers in seed file")
        prior_id = bound_by_ticker.setdefault((str(broker), ticker), canon)
        if prior_id != canon:
            raise SeedRejected(
                f"{broker}:{ticker} duplicate in seed file with differing "
                f"broker_id ({prior_id} vs {canon})"
            )
        rows.append(
            SeedRow(broker=str(broker), ticker=ticker, broker_id=canon, source=source)
        )
    return tuple(rows)


def plan_rows(conn: sqlite3.Connection, rows: Sequence[SeedRow]) -> tuple[str, ...]:
    """The reviewed diff lines (insert/update/no-op) — reads only, writes nothing.

    The verb follows the SAME decision ``apply_rows`` will take
    (:func:`~src.db.models.broker_symbol.decide_mapping_write`), so a row whose
    evidence is not strong enough reads as ``no-op`` instead of promising an update
    the apply path would then refuse.
    """
    lines: list[str] = []
    for row in rows:
        found = conn.execute(
            "SELECT broker_id, source FROM broker_symbol WHERE broker = ? AND ticker = ?",
            (row.broker, row.ticker),
        ).fetchone()
        decided = decide_mapping_write(
            ticker=row.ticker,
            existing=None if found is None else (found[0], found[1]),
            broker_id=row.broker_id,
            source=row.source,
        )
        verb = "insert" if found is None else ("no-op" if decided is None else "update")
        lines.append(
            f"{verb} {row.broker} {row.ticker} -> {row.broker_id} ({row.source})"
        )
    return tuple(lines)


def apply_rows(
    db_path: Path, rows: Sequence[SeedRow], *, stamp: str | None = None
) -> None:
    """Apply validated rows in ONE ``BEGIN IMMEDIATE`` transaction (all or nothing).

    The rows are pre-validated: :func:`validate_rows` has already refused any row
    whose ``source`` cannot outrank the stored one, so this stays a plain upsert on
    purpose — a mid-apply UNIQUE violation must still reach the caller as SQLite's
    own error, which is what proves the transaction rolls back.
    """
    when = stamp or _now_iso()
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        for row in rows:
            conn.execute(
                _UPSERT, (row.broker, row.ticker, row.broker_id, when, row.source)
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def load_seed_file(path: Path) -> list[object]:
    """Load a reviewed seed JSON file (a list of row objects)."""
    data: object = json.loads(path.read_text())
    if not isinstance(data, list):
        raise SeedRejected("seed file must be a JSON list of rows")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry: print the diff; apply only with ``--apply`` (operator-confirmed)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed_file", type=Path)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument(
        "--apply", action="store_true", help="apply after printing the diff"
    )
    args = parser.parse_args(argv)
    conn = sqlite3.connect(args.db)
    try:
        rows = validate_rows(load_seed_file(args.seed_file), conn)
        plan = plan_rows(conn, rows)
    except sqlite3.Error as exc:
        print(
            f"error: data DB unusable ({exc}); apply data migrations "
            "(incl. data_0004 broker_symbol) then retry",
            file=sys.stderr,
        )
        return 1
    except SeedRejected as exc:
        print(f"error: seed rejected: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()
    for line in plan:
        print(line)
    if not args.apply:
        print("dry run: no rows written (pass --apply to apply the reviewed diff)")
        return 0
    apply_rows(args.db, rows)
    print(f"applied {len(rows)} row(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
