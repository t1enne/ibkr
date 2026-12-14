"""``data_0001`` — baseline: claim the candle/research tables already there.

``symbol`` and ``candle`` were created by the TypeScript data pipeline (they exist
on any DB this repo reads) and ``fundamental`` by the earlier bootstrap call; their
columns already match :mod:`src.db.models`, so this migration's job is not to build
them but to mark them as owned and current — which is what makes the framework's
bookkeeping agree with reality on an existing file.

``create_tables`` is ``IF NOT EXISTS``, so running it against existing tables is a
no-op, and it is what creates them on a genuinely fresh file.

``symbol``/``candle`` are created from FROZEN DDL below, not from the current
models: a fresh file must walk the same history the operator's file walked, and
``data_0003``/``data_0004`` read ``symbol.conid`` — a column later migrations drop.
The models describe TODAY's shape; this module describes the shape of its own day
(the same reason ``data_0003`` carries its own frozen venue vocabulary).

``fundamental`` carries a SECOND piece of schema ``create_tables`` cannot express:
its natural-key UNIQUE index, which is what makes the fundamentals insert
idempotent. So the migration also runs
:func:`~src.db.models.fundamentals.ensure_natural_key_index`, which collapses any
duplicate keys a pre-constraint table already holds (otherwise ``CREATE UNIQUE
INDEX`` would fail) and then creates the index under its stable name. Both steps are
idempotent, so an already-indexed file is untouched.

NOTE: this migration is already recorded as applied on the operator's DB, so edits
to ``up`` reach only a FRESH file. The operator's ``fundamental`` table already
carries ``fundamental_natural_key_idx``, so there is nothing outstanding there —
but a schema change that must reach existing files belongs in a NEW migration, never
in an edit to this one.

``down`` is a genuine no-op, not a refusal: this migration changed no durable row,
so undoing it means only forgetting the bookkeeping row. That is the one place in
this repo where a round trip is meaningful — it never existed for the live book,
whose migrations all rename or copy rows.
"""

from __future__ import annotations

import peewee

from src.db.models import DATA_MODELS, ensure_natural_key_index
from src.db.models.broker_symbol import LEGACY_BROKER_SYMBOL_DDL

NAME = "data_0001_baseline"

#: The candle/research shape as of this migration, frozen (see the module docstring).
#: The candle index comes with it: the TS pipeline that built these tables created
#: it, so a file claiming this shape must carry it too.
_LEGACY_DDL: tuple[str, ...] = (
    (
        'CREATE TABLE IF NOT EXISTS "symbol" ("conid" integer primary key, '
        '"ticker" text not null, "market" text not null, "currency" text not null, '
        '"name" text)'
    ),
    (
        'CREATE TABLE IF NOT EXISTS "candle" ("id" integer primary key autoincrement, '
        '"ticker" text not null, "conid" integer not null references "symbol" '
        '("conid"), "timestamp" integer not null, "open" real not null, '
        '"high" real not null, "low" real not null, "close" real not null, '
        '"volume" real not null)'
    ),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS candle_ticker_timestamp_idx "
        "ON candle (ticker, timestamp)"
    ),
    # ``broker_symbol`` is created from the shared FROZEN text, not left to
    # ``create_tables`` below: the model describes today's CHECK, while the shape
    # of this migration's day is what ``data_0004`` put on the operator's file.
    # Both detectors (``data_0004``/``data_0005``) read that text back, so a fresh
    # file must walk the same path instead of diverging in ``sqlite_master``.
    LEGACY_BROKER_SYMBOL_DDL,
)


def up(db: peewee.SqliteDatabase) -> None:
    """Claim the candle/research tables and the fundamentals natural-key index.

    The models are permanently bound to the process-global data handle, so the
    ``bind_ctx`` is what makes ``create_tables`` target the db the RUNNER is
    working on (the CLI may be pointed at a different file).
    """
    for statement in _LEGACY_DDL:
        db.execute_sql(statement)
    with db.bind_ctx(DATA_MODELS):
        db.create_tables(DATA_MODELS)
        ensure_natural_key_index(db)


def down(db: peewee.SqliteDatabase) -> None:
    """No-op: this migration owns no rows and drops nothing.

    Deliberately does NOT drop the tables. An operator unwinding the bookkeeping is
    asking to forget a marker, not to destroy the bulk data the TS pipeline and the
    fundamental ingest filled.
    """
