"""peewee models for the candle/research file: ``symbol`` and ``candle``.

Both bind to the ONE concrete process-global :data:`src.db.connection.db`, created
from :func:`src.db.path.resolve_db_path`. There is no per-instance rebind here:
these two tables have exactly one target in the process, so a single class-level
binding is the simplest correct thing.

The path used to be ``os.getcwd()/".."/"data"/"ibkr.db"`` (see
:mod:`src.data.types` history): that read or WROTE a different file depending on
the caller's working directory. Resolving it file-relative fixes that, and is a
deliberate behaviour change.

**The key is the ticker, and no broker id lives here.** ``symbol.ticker`` is the
primary key — the tape identity of one price history (see :mod:`src.data.ticker`),
and ``candle`` rows hang off that same string. A broker's opaque instrument id
lives ONLY in ``broker_symbol`` (:mod:`src.db.models.broker_symbol`), because the
two tables answer different questions: a series has one key, but a broker answers
about its own instrument, and a schema storing the id in both places disagrees with
itself the moment one instrument is reachable through two tapes.
"""

from __future__ import annotations

from peewee import CharField, FloatField, IntegerField, Model

from src.db.connection import db


class SymbolSchema(Model):
    """One tape's listing, keyed by its ticker (the series key, PK).

    ``delisted_at`` is the ms epoch UTC instant the tape ENDED (end of the UTC
    delisting day), or ``NULL`` while still listed. Operator-set only
    (``ibkr data delist``); no download or live cycle writes it, and it is never
    a filter on stored candle rows — only the fetch planner reads it.
    """

    ticker = CharField(primary_key=True)
    name = CharField(null=True)
    market = CharField()
    currency = CharField()
    delisted_at = IntegerField(null=True)

    class Meta:
        database = db
        table_name = "symbol"


class CandleSchema(Model):
    """One OHLCV bar of one tape, keyed by (ticker, timestamp)."""

    ticker = CharField()
    timestamp = IntegerField()
    open = FloatField()
    high = FloatField()
    low = FloatField()
    close = FloatField()
    volume = FloatField()

    class Meta:
        database = db
        table_name = "candle"


#: The models this module owns, for a migration or a ``create_tables`` call that
#: needs all of them in one place.
CANDLE_MODELS: tuple[type[Model], ...] = (SymbolSchema, CandleSchema)

__all__ = ["CANDLE_MODELS", "CandleSchema", "SymbolSchema"]
