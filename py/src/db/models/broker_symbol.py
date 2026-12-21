"""``broker_symbol`` — the multi-broker instrument mapping (data DB).

One row per ``(broker, ticker)``: the broker's opaque instrument id for a
series-key ticker, stored as canonical decimal TEXT. ``broker`` is plain TEXT
with no DB CHECK by design (spec §D.4): the sole vocabulary authority is
``BrokerName`` in ``src/live/scope.py`` — this leaf layer must not import it,
so the model stores the string and the offline seed tool validates spelling.
``updated_at``/``source`` answer when a row changed and from what evidence;
only the seed tool and ``data_0004`` write them, never a live cycle.

``ticker`` keeps its OWN spelling rules under the qualifier grammar
(:mod:`src.data.ticker`): the BASE must be upper-case and non-empty, while a
``@broker`` qualifier is lower-case by vocabulary. The table CHECK therefore
constrains the base, not the whole string.

Indexes are separate from ``create_tables`` (fundamentals precedent): the
``(broker, broker_id)`` UNIQUE and the reverse-lookup ``ticker`` index are
ensured by :func:`ensure_broker_symbol_indexes`, called by ``data_0004``.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

from peewee import CharField, Check, CompositeKey, Model, SqliteDatabase

from src.db.connection import db
from src.db.types import MappingClaim

#: ASCII decimal only. ``str.isdigit()`` also passes Unicode digits
#: (``'١٢٣'``, ``'²'``), which must never canonicalize into an instrument id.
_ASCII_DIGITS = re.compile(r"[0-9]+")

#: The part of a ticker before any broker qualifier (``BTC`` of ``BTC@ibkr``).
_TICKER_BASE = "substr(ticker, 1, instr(ticker || '@', '@') - 1)"

#: The series key's BASE must be upper-case and non-empty. A broker qualifier
#: (``BTC@ibkr``) is lower-case BY VOCABULARY (see :mod:`src.shared.brokers`), so the
#: older ``ticker = UPPER(ticker)`` check refused exactly the qualified keys the
#: tape-collision rule needs; this constrains the base instead.
TICKER_BASE_CHECK = (
    f"length({_TICKER_BASE}) > 0 AND {_TICKER_BASE} = UPPER({_TICKER_BASE})"
)

BROKER_ID_UNIQUE_INDEX = "broker_symbol_broker_id_unique"
TICKER_INDEX = "broker_symbol_ticker_idx"

#: The broker every ``symbol``/``candle`` row's ids come from until another
#: broker's adapters exist: this repo's price histories are IBKR's tape.
IBKR = "ibkr"

#: The pre-qualifier check, exactly as ``data_0004`` created it on the operator's
#: file. Frozen here so ``data_0001``/``data_0004`` can build that shape and
#: ``data_0005`` can recognise it by TEXT rather than by guesswork.
LEGACY_TICKER_CHECK = "ticker = UPPER(ticker)"

#: ONE ``broker_symbol`` CREATE template. Every creator (baseline, ``data_0004``,
#: ``data_0005``'s rebuilds) and every state DETECTOR reads this text, so a fresh
#: file and an upgraded one cannot drift in ``sqlite_master``.
_BROKER_SYMBOL_TEMPLATE = (
    "CREATE TABLE IF NOT EXISTS {table} ("
    "broker TEXT NOT NULL, ticker TEXT NOT NULL, "
    "broker_id TEXT NOT NULL, updated_at TEXT NOT NULL, source TEXT NOT NULL, "
    "CHECK ({check}), PRIMARY KEY (broker, ticker))"
)


def broker_symbol_ddl(table: str = "broker_symbol", *, legacy: bool = False) -> str:
    """The ONE ``broker_symbol`` CREATE text — the only place its shape is written.

    ``legacy`` selects the pre-qualifier CHECK (``ticker = UPPER(ticker)``), which
    is the shape ``data_0004`` wrote and the one ``data_0005`` must recognise and
    rebuild; *table* lets a rebuild target a temporary name and still be the same
    statement.
    """
    check = LEGACY_TICKER_CHECK if legacy else TICKER_BASE_CHECK
    return _BROKER_SYMBOL_TEMPLATE.format(table=table, check=check)


#: The table as ``data_0004`` left it on an existing file (the real file's
#: ``sqlite_master``). Migrations that must reproduce history use THIS text, never
#: the live model's, so a fresh file walks the operator's path.
LEGACY_BROKER_SYMBOL_DDL = broker_symbol_ddl(legacy=True)

#: The current table: the SAME text every creator uses, so the two paths converge.
BROKER_SYMBOL_DDL = broker_symbol_ddl()

#: Source strength, strongest first: a ``capture:`` is an executed fill, a
#: ``seed`` is a reviewed row, a ``search:`` is a live lookup's best guess. The
#: rank is what stops a live resolution from re-pointing a reviewed id — the
#: ``ENI.MI`` poisoning this rule exists for. An unrecognised source ranks 0.
SOURCE_RANK: dict[str, int] = {"capture": 3, "seed": 2, "search": 1}


class SourceConflict(ValueError):
    """A write would replace a stored instrument id with no better evidence."""


def source_rank(source: str) -> int:
    """Strength of *source* (``capture:`` > ``seed`` > ``search:`` > unknown).

    Keyed on the prefix before the ``:``, so ``search:2026-12-14`` ranks as
    ``search``; the date says WHEN, never how strongly it was known.
    """
    return SOURCE_RANK.get(source.partition(":")[0], 0)


def decide_mapping_write(
    ticker: str,
    existing: MappingClaim | None,
    incoming: MappingClaim,
) -> MappingClaim | None:
    """The claim to store for *ticker*, or ``None`` to write none.

    *existing* is the stored claim, or ``None`` when the ticker is unmapped.
    The rules, all fail-closed:

    * unmapped -> insert;
    * same id -> relabel only when the new source is STRONGER (provenance is
      upgraded, never downgraded or churned);
    * different id, stronger new source -> upgrade (correcting a weaker stored id);
    * different id, equal or weaker new source -> refuse, because the only way to
      tell which id is right is the evidence, and the stored one has as much or
      more. This is what a live ``search:`` must never do to a ``seed``/``capture``
      row.

    Raises:
        SourceConflict: a different id would replace an id whose evidence is at
            least as strong. The message names both ids and both sources.
    """
    if existing is None:
        return incoming
    stored_id, stored_source = existing.broker_id, existing.source
    stronger = source_rank(incoming.source) > source_rank(stored_source)
    if str(stored_id) == str(incoming.broker_id):
        return incoming if stronger else None
    if stronger:
        return incoming
    raise SourceConflict(
        f"refusing to re-point {ticker}: stored {stored_id} ({stored_source}) is at "
        f"least as strong as {incoming.broker_id} ({incoming.source}). Correct the "
        "stored row with evidence that outranks it, or verify it first."
    )


def canonical_broker_id(value: object) -> str | None:
    """Canonical decimal string for an instrument id, or ``None`` if invalid.

    ASCII ``[0-9]+`` only (never ``isdigit()``), leading zeros stripped
    (``"0123" -> "123"``, all-zero -> ``"0"``); empty, signed, spaced, or
    scientific forms are rejected. Ints are accepted (never ``bool``).
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return str(value) if value >= 0 else None
    if not isinstance(value, str) or _ASCII_DIGITS.fullmatch(value) is None:
        return None
    return value.lstrip("0") or "0"


class BrokerSymbolSchema(Model):
    """One broker's instrument id for one series-key ticker."""

    broker = CharField()
    ticker = CharField(constraints=[Check(TICKER_BASE_CHECK)])
    broker_id = CharField()
    updated_at = CharField()
    source = CharField()

    class Meta:
        database = db
        table_name = "broker_symbol"
        primary_key = CompositeKey("broker", "ticker")


#: The model this module owns, for ``create_tables(DATA_MODELS)`` and migrations.
BROKER_SYMBOL_MODELS: tuple[type[Model], ...] = (BrokerSymbolSchema,)


def create_broker_symbol_table(
    db_conn: SqliteDatabase, *, ddl: str = BROKER_SYMBOL_DDL
) -> None:
    """Create ``broker_symbol`` if absent — the ``data_0004`` half of the split.

    On a fresh file the baseline already made the table, so ``IF NOT EXISTS`` is a
    no-op there; on an existing file this is the only creation path. *ddl* is the
    one text every creator shares (:data:`BROKER_SYMBOL_DDL`); a migration
    reproducing history passes :data:`LEGACY_BROKER_SYMBOL_DDL` instead.
    """
    db_conn.execute_sql(ddl)


def ensure_broker_symbol_indexes(db_conn: SqliteDatabase) -> None:
    """Ensure the UNIQUE ``(broker, broker_id)`` and ``ticker`` indexes.

    ``IF NOT EXISTS`` per index, so the call is idempotent on fresh and
    existing files alike. A conflicting pre-existing row makes the UNIQUE
    creation fail loudly — never silently kept (spec §D.5).
    """
    db_conn.execute_sql(
        f"CREATE UNIQUE INDEX IF NOT EXISTS {BROKER_ID_UNIQUE_INDEX} "
        "ON broker_symbol (broker, broker_id)"
    )
    db_conn.execute_sql(
        f"CREATE INDEX IF NOT EXISTS {TICKER_INDEX} ON broker_symbol (ticker)"
    )


def _key(ticker: str) -> str:
    """*ticker* in its stored spelling: upper-case BASE, qualifier verbatim.

    Deliberately not a full grammar check: validation belongs to
    :func:`src.data.ticker.parse`, at the write and resolution boundaries. This
    leaf layer must store and compare the SAME spelling those boundaries produce,
    and casing only the base is the one rule it needs (``BTC@ibkr`` must not become
    ``BTC@IBKR``).
    """
    base, _, broker = ticker.strip().partition("@")
    return base.strip().upper() + (f"@{broker}" if broker else "")


def broker_id_for(ticker: str, broker: str = IBKR) -> str | None:
    """*broker*'s instrument id for series key *ticker*, or ``None`` if unmapped.

    The one way a code path obtains a broker id: the ``symbol``/``candle`` tables
    no longer carry one, so this mapping is the authority (its
    ``(broker, ticker)`` primary key makes the answer single).
    """
    row = BrokerSymbolSchema.get_or_none(
        (BrokerSymbolSchema.broker == broker)
        & (BrokerSymbolSchema.ticker == _key(ticker))
    )
    return None if row is None else str(row.broker_id)


def ticker_for_broker_id(broker_id: object, broker: str = IBKR) -> str | None:
    """The series key *broker_id* is bound to for *broker*, or ``None``.

    Canonicalises *broker_id* first, so a str/int difference between callers can
    never miss the row; a non-canonical value (blank, signed, non-ASCII) is ``None``
    rather than a query. The reverse direction is exact — the UNIQUE
    ``(broker, broker_id)`` index is what makes it so.
    """
    canon = canonical_broker_id(broker_id)
    if canon is None:
        return None
    row = BrokerSymbolSchema.get_or_none(
        (BrokerSymbolSchema.broker == broker) & (BrokerSymbolSchema.broker_id == canon)
    )
    return None if row is None else str(row.ticker)


def record_broker_id(
    ticker: str,
    claim: MappingClaim,
    *,
    broker: str = IBKR,
) -> str:
    """Upsert *ticker*'s instrument id for *broker*; return the canonical id.

    Ordered so a bad id is refused BEFORE any write, and shaped as an explicit
    ``ON CONFLICT(broker, ticker) DO UPDATE`` (never ``INSERT OR IGNORE``, spec
    §D.7): a silently dropped row is an instrument id that goes missing.

    What the update may CHANGE is decided by :func:`decide_mapping_write`: a new
    id needs strictly stronger evidence than the stored one, so a live
    ``search:`` cannot re-point a ``seed``/``capture`` row (the ``ENI.MI``
    poisoning), and an equal-or-weaker claim on a different id refuses by name.

    Raises:
        ValueError: *claim.broker_id* is not canonical ASCII decimal.
        SourceConflict: the write would replace a stored id with equal or weaker
            evidence.
    """
    canon = canonical_broker_id(claim.broker_id)
    if canon is None:
        raise ValueError(
            f"broker id {claim.broker_id!r} for {ticker} is not canonical ASCII decimal"
        )
    key = _key(ticker)
    incoming = MappingClaim(canon, claim.source)
    # One transaction per decision: the read that proves the source is strong
    # enough and the write it allows must not be split by another writer.
    with BrokerSymbolSchema._meta.database.atomic():
        stored = BrokerSymbolSchema.get_or_none(
            (BrokerSymbolSchema.broker == broker) & (BrokerSymbolSchema.ticker == key)
        )
        existing = (
            None
            if stored is None
            else MappingClaim(str(stored.broker_id), str(stored.source))
        )
        decided = decide_mapping_write(key, existing, incoming)
        if decided is not None:
            BrokerSymbolSchema._meta.database.execute_sql(
                "INSERT INTO broker_symbol (broker, ticker, broker_id, updated_at, "
                "source) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(broker, ticker) DO UPDATE SET "
                "broker_id=excluded.broker_id, updated_at=excluded.updated_at, "
                "source=excluded.source",
                (broker, key, decided.broker_id, _now_iso(), decided.source),
            )
    return canon


def _now_iso() -> str:
    """The write clock's ISO-8601 UTC stamp for ``updated_at``."""
    return datetime.now(UTC).isoformat()


__all__ = [
    "BROKER_ID_UNIQUE_INDEX",
    "BROKER_SYMBOL_DDL",
    "BROKER_SYMBOL_MODELS",
    "IBKR",
    "LEGACY_BROKER_SYMBOL_DDL",
    "LEGACY_TICKER_CHECK",
    "SOURCE_RANK",
    "TICKER_BASE_CHECK",
    "TICKER_INDEX",
    "BrokerSymbolSchema",
    "SourceConflict",
    "broker_id_for",
    "broker_symbol_ddl",
    "canonical_broker_id",
    "create_broker_symbol_table",
    "decide_mapping_write",
    "ensure_broker_symbol_indexes",
    "record_broker_id",
    "source_rank",
    "ticker_for_broker_id",
]
