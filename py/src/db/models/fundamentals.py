"""peewee model for the ``fundamental`` table (wide fiscal rows).

Lives here with ``symbol``/``candle`` for one reason: the migration framework owns
every table in the candle/research file, and a model defined outside
:mod:`src.db` is one the baseline cannot create, index or migrate. The model binds
to the ONE concrete process-global :data:`src.db.connection.db` — this table has a
single target in the process, so the per-instance rebind the ``live_*`` models need
buys nothing here.

Each row is one filed statement period: natural key
``(ticker, statement, period_start, period_end, filed, form)`` with one nullable
value column per normalized statement field. ``statement`` stays in the key
because a balance-sheet span is an instant while an income span is a quarter/YTD,
``filed`` keeps a restatement a separate row so as-first-stated PIT falls out of
storage, and ``form`` is part of the filing identity: real filings carry two
forms (an 8-K beside a 10-Q) on one span+filed, so both must be storable without
a winner. The per-statement field-name tuples below are the single source for the
wide columns (the domain dataclasses in
:mod:`src.data.fundamentals.schema` assert against them at import).
"""

from __future__ import annotations

from peewee import CharField, FloatField, IntegerField, Model, SqliteDatabase

from src.db.connection import db

#: Normalized value columns of each statement, in dataclass declaration order.
INCOME_FIELDS: tuple[str, ...] = (
    "revenue",
    "cost_of_revenue",
    "gross_profit",
    "operating_income",
    "net_income",
    "eps_basic",
    "eps_diluted",
)
BALANCE_FIELDS: tuple[str, ...] = (
    "assets",
    "current_assets",
    "cash",
    "liabilities",
    "current_liabilities",
    "debt",
    "equity",
    "shares_outstanding",
)
CASHFLOW_FIELDS: tuple[str, ...] = (
    "operating_cash_flow",
    "capex",
    "investing_cash_flow",
    "free_cash_flow",
    "dividends_paid",
    "buybacks",
)

#: Statement literal -> normalized field-name tuple (the wide columns that
#: statement may populate). The leaf owns these so :mod:`src.db` never imports
#: the domain dataclasses.
FIELD_COLUMNS_BY_STATEMENT: dict[str, tuple[str, ...]] = {
    "income": INCOME_FIELDS,
    "balance": BALANCE_FIELDS,
    "cashflow": CASHFLOW_FIELDS,
}

#: Every value column of the wide table, in declaration order.
VALUE_COLUMNS: tuple[str, ...] = INCOME_FIELDS + BALANCE_FIELDS + CASHFLOW_FIELDS

#: Natural key of a stated filing, enforced UNIQUE — the constraint that makes
#: :func:`src.data.fundamentals.schema.insert_fundamentals` idempotent, mirroring
#: the candle table's ticker+timestamp index. ``form`` is part of the filing
#: identity because one span+filed can carry two forms in the real file, so the
#: key must keep both rows instead of electing an arbitrary winner.
NATURAL_KEY_COLUMNS: tuple[str, ...] = (
    "ticker",
    "statement",
    "period_start",
    "period_end",
    "filed",
    "form",
)

#: Name of the UNIQUE index backing :data:`NATURAL_KEY_COLUMNS`.
NATURAL_KEY_INDEX = "fundamental_natural_key_idx"

#: Peewee derives index names from the table+columns (an overlong hashed name), so
#: the index is created explicitly under a stable name instead. The DDL lives next
#: to :data:`NATURAL_KEY_COLUMNS` so the two cannot drift apart.
NATURAL_KEY_DDL = (
    f"CREATE UNIQUE INDEX IF NOT EXISTS {NATURAL_KEY_INDEX} "
    f"ON fundamental ({', '.join(NATURAL_KEY_COLUMNS)})"
)

#: Delete every row sharing a natural key except the lowest ``id`` (the first
#: write, which is what the current insert would have kept anyway). A grouped
#: subquery rather than a window function, so it runs on any SQLite.
_COLLAPSE_DUPES = (
    "DELETE FROM fundamental WHERE id NOT IN ("
    "SELECT MIN(id) FROM fundamental "
    f"GROUP BY {', '.join(NATURAL_KEY_COLUMNS)})"
)


class FundamentalSchema(Model):
    """Wide fiscal fundamentals row (one filed statement period)."""

    ticker = CharField()
    statement = CharField()
    period_start = IntegerField()
    period_end = IntegerField()
    filed = IntegerField()
    form = CharField()
    revenue = FloatField(null=True)
    cost_of_revenue = FloatField(null=True)
    gross_profit = FloatField(null=True)
    operating_income = FloatField(null=True)
    net_income = FloatField(null=True)
    eps_basic = FloatField(null=True)
    eps_diluted = FloatField(null=True)
    assets = FloatField(null=True)
    current_assets = FloatField(null=True)
    cash = FloatField(null=True)
    liabilities = FloatField(null=True)
    current_liabilities = FloatField(null=True)
    debt = FloatField(null=True)
    equity = FloatField(null=True)
    shares_outstanding = FloatField(null=True)
    operating_cash_flow = FloatField(null=True)
    capex = FloatField(null=True)
    investing_cash_flow = FloatField(null=True)
    free_cash_flow = FloatField(null=True)
    dividends_paid = FloatField(null=True)
    buybacks = FloatField(null=True)

    class Meta:
        database = db
        table_name = "fundamental"


# The model's value columns must match the field-name tuples exactly (order and
# names), so a new domain field cannot be added without its wide column.
assert (
    tuple(
        name
        for name in FundamentalSchema._meta.fields
        if name
        not in {
            "id",
            "ticker",
            "statement",
            "period_start",
            "period_end",
            "filed",
            "form",
        }
    )
    == VALUE_COLUMNS
)

#: The models this module owns, for a migration or a ``create_tables`` call.
FUNDAMENTAL_MODELS: tuple[type[Model], ...] = (FundamentalSchema,)


def collapse_duplicate_keys(db_conn: SqliteDatabase) -> int:
    """Remove duplicate natural-key rows; return how many were removed.

    Needed only to make the UNIQUE index creatable on a table that predates it.
    Safe when there is nothing to collapse (the DELETE matches no rows) and on a
    table created in the same call (it is empty).
    """
    removed = db_conn.execute_sql(_COLLAPSE_DUPES).rowcount
    return int(removed) if removed and removed > 0 else 0


def refuse_legacy_sparse(db_conn: SqliteDatabase) -> None:
    """Refuse the legacy sparse shape before any wide-key operation.

    Sparse rows are one per field, so collapsing on the wide natural key would
    delete facts. The operator reshapes the file with ``ibkr db migrate``
    (``data_0006``) instead.
    """
    columns = {
        str(row[1])
        for row in db_conn.execute_sql("PRAGMA table_info(fundamental)").fetchall()
    }
    if "field" in columns and VALUE_COLUMNS[0] not in columns:
        raise RuntimeError(
            "fundamental is still the legacy sparse table; run `ibkr db migrate` "
            "to reshape it to one wide row per filing before writing."
        )


def ensure_natural_key_index(db_conn: SqliteDatabase) -> int:
    """Collapse duplicate keys, then create the natural-key UNIQUE index.

    The index is created separately from ``create_tables`` because that call does
    not ALTER an existing table: a DB written before the constraint existed already
    has the table and would otherwise never gain the constraint that makes the
    insert idempotent. A table that predates it may also hold the very duplicates
    the constraint forbids, which would make ``CREATE UNIQUE INDEX`` fail — those
    are collapsed first. ``IF NOT EXISTS`` keeps the whole thing idempotent and
    safe on a table created in the same call.

    Refuses loudly on the legacy sparse shape (see :func:`refuse_legacy_sparse`).

    Returns the number of duplicate rows removed.
    """
    refuse_legacy_sparse(db_conn)
    removed = collapse_duplicate_keys(db_conn)
    db_conn.execute_sql(NATURAL_KEY_DDL)
    return removed


__all__ = [
    "BALANCE_FIELDS",
    "CASHFLOW_FIELDS",
    "FIELD_COLUMNS_BY_STATEMENT",
    "FUNDAMENTAL_MODELS",
    "INCOME_FIELDS",
    "NATURAL_KEY_COLUMNS",
    "NATURAL_KEY_DDL",
    "NATURAL_KEY_INDEX",
    "VALUE_COLUMNS",
    "FundamentalSchema",
    "collapse_duplicate_keys",
    "ensure_natural_key_index",
    "refuse_legacy_sparse",
]
