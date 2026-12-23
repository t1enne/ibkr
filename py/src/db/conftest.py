"""Restore process-global peewee bindings after every test under ``src/db``."""

from __future__ import annotations

from collections.abc import Iterator

import peewee
import pytest

from src.db.models import DATA_MODELS
from src.live.models import LIVE_MODELS

#: Every model bound to a process-global handle; both tuples are the schema truth.
_MODELS: tuple[type[peewee.Model], ...] = DATA_MODELS + LIVE_MODELS


@pytest.fixture(autouse=True)
def _restore_model_bindings() -> Iterator[None]:
    """Snapshot each model's binding, and put it back when the test is done."""
    assert _MODELS, "no models to restore: this guard would be a silent no-op"
    before = tuple(
        (model, model._meta.database, model._schema._database) for model in _MODELS
    )
    yield
    for model, meta_db, schema_db in before:
        model._meta.database = meta_db
        model._schema._database = schema_db
        del model._meta.table  # Drop the Table node built for the leaked target.
    assert all(
        model._meta.database is meta_db and model._schema._database is schema_db
        for model, meta_db, schema_db in before
    ), "a model binding was not restored"
