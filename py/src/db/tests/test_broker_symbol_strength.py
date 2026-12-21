"""``broker_symbol`` writes are gated by SOURCE STRENGTH, not by ``DO UPDATE``.

Method: bind the model to a temp file, write one stored ``(id, source)`` pair, then
ask for a new pair and assert both the decision and the stored row. The matrix is
every combination of (stored source, new source) × (same id, different id), because
this is the rule that would have stopped the real poisoning: a live
``search:2026-12-14`` re-pointed ``ENI.MI`` from 29816844 to ``7``, and once
``broker_symbol`` is the only identity that write silently changes live routing.
"""

from __future__ import annotations

from collections.abc import Iterator

import peewee
import pytest

from src.db.models.broker_symbol import (
    BrokerSymbolSchema,
    SourceConflict,
    broker_symbol_ddl,
    create_broker_symbol_table,
    decide_mapping_write,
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
    """A temp data file carrying the real ``broker_symbol`` table."""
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
    """Stronger wins and is written; equal-or-weaker on a different id refuses."""
    for stored_source in _SOURCES:
        for new_source in _SOURCES:
            for same_id in (True, False):
                database.execute_sql("DELETE FROM broker_symbol")
                with database.bind_ctx((BrokerSymbolSchema,)):
                    record_broker_id("ENI.MI", MappingClaim(_STORED_ID, stored_source))
                    new_id = _STORED_ID if same_id else _OTHER_ID
                    stronger = source_rank(new_source) > source_rank(stored_source)
                    stored = database.execute_sql("SELECT 1").fetchone()
                    assert stored is not None

                    if same_id:
                        # Provenance may be upgraded, never downgraded or churned.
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
                        assert _stored(database) == (_STORED_ID, stored_source), (
                            "a refusal writes nothing"
                        )


def test_the_live_search_cannot_re_point_a_seeded_id(database) -> None:
    """The exact real-file poisoning: this is the write that must never land."""
    with database.bind_ctx((BrokerSymbolSchema,)):
        record_broker_id("ENI.MI", MappingClaim(_STORED_ID, "seed"))

        with pytest.raises(SourceConflict, match="refusing to re-point ENI.MI"):
            record_broker_id("ENI.MI", MappingClaim(_OTHER_ID, "search:2026-12-14"))

    assert _stored(database) == (_STORED_ID, "seed")


def test_an_equal_strength_disagreement_refuses_instead_of_picking_one(
    database,
) -> None:
    """Two ``seed`` rows naming different contracts is an operator decision."""
    with database.bind_ctx((BrokerSymbolSchema,)):
        record_broker_id("ENI.MI", MappingClaim(_STORED_ID, "seed"))

        with pytest.raises(SourceConflict):
            record_broker_id("ENI.MI", MappingClaim(_OTHER_ID, "seed"))


def test_an_unmapped_ticker_is_inserted(database) -> None:
    with database.bind_ctx((BrokerSymbolSchema,)):
        assert record_broker_id(
            "ENI.MI", MappingClaim(_STORED_ID, "search:2026-12-14")
        ) == (_STORED_ID)

    assert _stored(database) == (_STORED_ID, "search:2026-12-14")


def _normalised(sql: str) -> str:
    """*sql* without whitespace runs and without ``IF NOT EXISTS`` (see below)."""
    return " ".join(sql.replace("IF NOT EXISTS ", "").split())


def test_one_ddl_text_is_the_only_place_the_shape_is_written(database) -> None:
    """Minor (c): both migrations detect state by reading this text back."""
    stored = database.execute_sql(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'broker_symbol'"
    ).fetchone()
    assert stored is not None
    # ``IF NOT EXISTS`` survives into ``sqlite_master`` on some SQLite builds and is
    # stripped on others, so it is not part of the shape being compared.
    assert _normalised(str(stored[0])) == _normalised(broker_symbol_ddl())


def test_decide_mapping_write_is_pure() -> None:
    assert decide_mapping_write(
        "ENI.MI",
        None,
        MappingClaim("1", "search:2026-12-14"),
    ) == MappingClaim("1", "search:2026-12-14")
    assert (
        decide_mapping_write(
            "ENI.MI",
            MappingClaim("1", "seed"),
            MappingClaim("1", "search:2026-12-14"),
        )
        is None
    ), "a weaker source never relabels a stronger row"
