"""The ordered migration registries.

ORDER IS THE CONTRACT. Each registry is an explicit tuple, in the order the
migrations must run. There is no filename scan and no discovery: a rename cannot
silently reorder history, and a new migration is added by editing this file where
a reviewer sees it next to its neighbours.

TWO registries, never one (the live/data file split):

* :data:`LIVE_MIGRATIONS` — the durable live book in ``data/live.db``. It is one
  clean baseline that builds the target schema; the live file carries no legacy
  shape, so there is nothing to absorb or re-key.
* :data:`DATA_MIGRATIONS` — the candle/research file in ``data/ibkr.db``.

``ibkr db migrate`` runs both (one per file); ``ibkr db status`` reports both.
"""

from __future__ import annotations

from src.db.migrations.types import Migration, Registry
from src.db.migrations.versions import (
    data_0001_baseline,
    data_0002_drop_migrated_live_tables,
    data_0003_symbol_ticker_unique,
    data_0004_broker_symbol,
    data_0005_ticker_identity,
    data_0006_fundamentals_wide,
    data_0007_symbol_delisted_at,
    live_0001_baseline,
    live_0002_drop_order_intent,
)

#: The live book's history, oldest first. ``down`` is omitted where no safe
#: inverse exists (see each module's docstring).
LIVE_MIGRATIONS: Registry = (
    Migration(name=live_0001_baseline.NAME, up=live_0001_baseline.up, down=None),
    Migration(
        name=live_0002_drop_order_intent.NAME,
        up=live_0002_drop_order_intent.up,
        down=None,
    ),
)

#: The candle/research file's history, oldest first.
#:
#: ``data_0003`` refuses to build its index over a mis-keyed row and names the
#: offending listing instead (see :mod:`src.db.migrations.preflight`). Fixing such
#: a row is OPERATOR work — a data fix on one file, run once, not a step in the
#: history every future file must replay. Widening what a key means is a
#: migration; renaming one listing's key is not.
DATA_MIGRATIONS: Registry = (
    Migration(
        name=data_0001_baseline.NAME,
        up=data_0001_baseline.up,
        down=data_0001_baseline.down,
    ),
    Migration(
        name=data_0002_drop_migrated_live_tables.NAME,
        up=data_0002_drop_migrated_live_tables.up,
        down=None,
    ),
    Migration(
        name=data_0003_symbol_ticker_unique.NAME,
        up=data_0003_symbol_ticker_unique.up,
        down=data_0003_symbol_ticker_unique.down,
    ),
    Migration(
        name=data_0004_broker_symbol.NAME,
        up=data_0004_broker_symbol.up,
        down=None,
    ),
    Migration(
        name=data_0005_ticker_identity.NAME,
        up=data_0005_ticker_identity.up,
        down=data_0005_ticker_identity.down,
    ),
    Migration(
        name=data_0006_fundamentals_wide.NAME,
        up=data_0006_fundamentals_wide.up,
        down=data_0006_fundamentals_wide.down,
    ),
    Migration(
        name=data_0007_symbol_delisted_at.NAME,
        up=data_0007_symbol_delisted_at.up,
        down=None,
    ),
)

__all__ = ["DATA_MIGRATIONS", "LIVE_MIGRATIONS"]
