"""peewee models for the candle/research file.

Every model with a single concrete target belongs here (see
:mod:`src.db.connection` for the split rationale): the migration framework can
only create, index or migrate a table whose model it can import. The ``live_*``
models are per-instance and live in :mod:`src.live.models`.

:data:`DATA_MODELS` is the whole file's schema in one tuple — what a baseline
creates and what a migration reasons about.
"""

from __future__ import annotations

from peewee import Model

from src.db.models.broker_symbol import (
    BROKER_SYMBOL_MODELS,
    BrokerSymbolSchema,
    broker_id_for,
    canonical_broker_id,
    ensure_broker_symbol_indexes,
    record_broker_id,
    ticker_for_broker_id,
)
from src.db.models.candles import CANDLE_MODELS, CandleSchema, SymbolSchema
from src.db.models.fundamentals import (
    BALANCE_FIELDS,
    CASHFLOW_FIELDS,
    FIELD_COLUMNS_BY_STATEMENT,
    FUNDAMENTAL_MODELS,
    INCOME_FIELDS,
    NATURAL_KEY_COLUMNS,
    NATURAL_KEY_DDL,
    NATURAL_KEY_INDEX,
    VALUE_COLUMNS,
    FundamentalSchema,
    ensure_natural_key_index,
)

#: Every table in the candle/research file. ``create_tables`` builds these; the
#: natural-key index on ``fundamental`` is created separately (see
#: :func:`~src.db.models.fundamentals.ensure_natural_key_index`).
DATA_MODELS: tuple[type[Model], ...] = (
    CANDLE_MODELS + FUNDAMENTAL_MODELS + BROKER_SYMBOL_MODELS
)

__all__ = [
    "BALANCE_FIELDS",
    "BROKER_SYMBOL_MODELS",
    "CANDLE_MODELS",
    "CASHFLOW_FIELDS",
    "DATA_MODELS",
    "FIELD_COLUMNS_BY_STATEMENT",
    "FUNDAMENTAL_MODELS",
    "INCOME_FIELDS",
    "NATURAL_KEY_COLUMNS",
    "NATURAL_KEY_DDL",
    "NATURAL_KEY_INDEX",
    "VALUE_COLUMNS",
    "BrokerSymbolSchema",
    "CandleSchema",
    "FundamentalSchema",
    "SymbolSchema",
    "broker_id_for",
    "canonical_broker_id",
    "ensure_broker_symbol_indexes",
    "ensure_natural_key_index",
    "record_broker_id",
    "ticker_for_broker_id",
]
