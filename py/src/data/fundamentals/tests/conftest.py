"""Shared temp DB wiring for the fundamentals tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import peewee
import pytest

from src.data.types import SymbolSchema
from src.db.models.fundamentals import FundamentalSchema


@pytest.fixture()
def fund_db(tmp_path: Path) -> Iterator[peewee.SqliteDatabase]:
    """A temp sqlite file with ``symbol`` and ``fundamental`` models bound."""
    database = peewee.SqliteDatabase(str(tmp_path / "fund.sqlite"))
    models = (SymbolSchema, FundamentalSchema)
    with database.bind_ctx(models):
        database.create_tables([SymbolSchema])
        yield database
