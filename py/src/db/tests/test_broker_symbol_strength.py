"""``broker_symbol`` writes are gated by SOURCE STRENGTH, not ``DO UPDATE``."""

from __future__ import annotations

from collections.abc import Iterator

import peewee
import pytest

from src.db.models.broker_symbol import (
    BrokerSymbolSchema,
    SourceConflict,
    create_broker_symbol_table,
    ensure_broker_symbol_indexes,
    record_broker_id,
    source_rank,
)
from src.db.types import MappingClaim

pytestmark = pytest.mark.db

_SOURCES = ("capture:2026-12-13", "seed", "search:2026-12-14")
_STORED_ID = "29816844"
_OTHER_ID = "7"


@pytest.fixture()
def database(tmp_path) -> Iterator[peewee.SqliteDatabase]:
    handle = peewee.SqliteDatabase(str(tmp_path / "data.sqlite"))
    create_broker_symbol_table(handle)
    ensure_broker_symbol_indexes(handle)
    yield handle
    handle.close()


def _stored(handle: peewee.SqliteDatabase) -> tuple[str, str]:
    row = handle.execute_sql(
        "SELECT broker_id, source FROM broker_symbol WHERE broker = 'ibkr' "
        "AND ticker = 'ENI.MI'"
    ).fetchone()
    assert row is not None
    return (str(row[0]), str(row[1]))


def test_the_matrix_of_sources_and_ids(database) -> None:
    for stored_source in _SOURCES:
        for new_source in _SOURCES:
            for same_id in (True, False):
                database.execute_sql("DELETE FROM broker_symbol")
                with database.bind_ctx((BrokerSymbolSchema,)):
                    record_broker_id("ENI.MI", MappingClaim(_STORED_ID, stored_source))
                    new_id = _STORED_ID if same_id else _OTHER_ID
                    stronger = source_rank(new_source) > source_rank(stored_source)
                    if same_id:
                        record_broker_id("ENI.MI", MappingClaim(new_id, new_source))
                        expected = new_source if stronger else stored_source
                        assert _stored(database) == (_STORED_ID, expected)
                    elif stronger:
                        record_broker_id("ENI.MI", MappingClaim(new_id, new_source))
                        assert _stored(database) == (_OTHER_ID, new_source)
                    else:
                        with pytest.raises(SourceConflict) as refused:
                            record_broker_id("ENI.MI", MappingClaim(new_id, new_source))
                        assert _STORED_ID in str(refused.value)
                        assert _OTHER_ID in str(refused.value)
                        assert _stored(database) == (_STORED_ID, stored_source)


def test_the_live_search_cannot_re_point_a_seeded_id(database) -> None:
    with database.bind_ctx((BrokerSymbolSchema,)):
        record_broker_id("ENI.MI", MappingClaim(_STORED_ID, "seed"))
        with pytest.raises(SourceConflict, match="refusing to re-point ENI.MI"):
            record_broker_id("ENI.MI", MappingClaim(_OTHER_ID, "search:2026-12-14"))
    assert _stored(database) == (_STORED_ID, "seed")


def test_an_unmapped_ticker_is_inserted(database) -> None:
    with database.bind_ctx((BrokerSymbolSchema,)):
        assert record_broker_id(
            "ENI.MI", MappingClaim(_STORED_ID, "search:2026-12-14")
        ) == (_STORED_ID)
    assert _stored(database) == (_STORED_ID, "search:2026-12-14")
