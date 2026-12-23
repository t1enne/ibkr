"""Migrated temp books for the live tests; an unmigrated file must FAIL LOUD."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import peewee

from src.db.migrations.runner import run_pending
from src.db.migrations.versions import LIVE_MIGRATIONS
from src.live.ledger import SqliteLedger, StrategySeed


def migrate_live(path: str | Path) -> None:
    """Apply every ``LIVE_MIGRATIONS`` entry to *path* (idempotent)."""
    db = peewee.SqliteDatabase(str(path))
    try:
        run_pending(db, LIVE_MIGRATIONS)
    finally:
        db.close()


def live_ledger(path: str | Path) -> SqliteLedger:
    """A :class:`SqliteLedger` on *path*, with the live schema already applied."""
    migrate_live(path)
    return SqliteLedger(path)


@dataclass(frozen=True)
class SeedSpec:
    """One strategy row's audit identity: the scope it owns and its cash seed."""

    scope: str
    capital: float = 50_000.0
    strategy_id: str = "h"
    name: str = "n"


def seed_strategy(ledger: SqliteLedger, spec: SeedSpec) -> None:
    """Write *spec*'s ``live_strategy`` audit row (the first write seeds the cash)."""
    ledger.ensure_strategy(
        StrategySeed(
            strategy_id=spec.strategy_id,
            scope=spec.scope,
            name=spec.name,
            initial_capital=spec.capital,
        )
    )
