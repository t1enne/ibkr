"""Seed-tool pins (spec §D.7): vocab, orphan, canonical-id, atomic upsert."""

from __future__ import annotations

import json
import sqlite3
from collections import namedtuple
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest

from src.db.models.broker_symbol import canonical_broker_id, source_rank
from src.live.adapters.etoro.seed import (
    SeedRejected,
    SeedRow,
    apply_rows,
    load_seed_file,
    plan_rows,
    validate_rows,
)
from src.live.adapters.etoro.tests.conftest import (
    FIXTURES,
    broker_rows,
    seed_broker_row,
    seed_symbol_row,
)


@contextmanager
def _open(data_db: Path) -> Generator[sqlite3.Connection]:
    """A plain connection for validation reads (the tool's own shape)."""
    con = sqlite3.connect(data_db)
    try:
        yield con
    finally:
        con.close()


def _raw(**overrides: object) -> dict[str, object]:
    """One valid seed row, with per-test overrides."""
    row: dict[str, object] = {
        "broker": "etoro",
        "ticker": "SPY",
        "broker_id": "3000",
        "source": "search:2026-12-13",
    }
    row.update(overrides)
    return row


@pytest.mark.parametrize("broker", ["sim", "ETORO", ""])
def test_seed_rejects_non_brokername_spellings(data_db: Path, broker: str) -> None:
    """'sim' is the AdapterName trap; case/empty variants are dead rows."""
    seed_symbol_row(data_db, "SPY")
    with _open(data_db) as conn, pytest.raises(SeedRejected, match="BrokerName"):
        validate_rows([_raw(broker=broker)], conn)
    assert broker_rows(data_db) == []


def test_seed_accepts_capture_source_shape(data_db: Path) -> None:
    """Q5 gate seed: ``capture:<date>`` (executed-fill anchor) validates."""
    seed_symbol_row(data_db, "BTC@ibkr")
    with _open(data_db) as conn:
        rows = validate_rows(
            [
                _raw(
                    ticker="BTC@etoro",
                    broker_id="100000",
                    source="capture:2026-12-13",
                )
            ],
            conn,
        )
    assert rows[0].source == "capture:2026-12-13"


def test_seed_rejects_orphan_ticker(data_db: Path) -> None:
    """A ticker in neither symbol nor candle is refused before any SQL."""
    with _open(data_db) as conn, pytest.raises(SeedRejected, match="orphan"):
        validate_rows([_raw(ticker="ZZZZ")], conn)


@pytest.mark.parametrize("bad_id", ["", "+3000", " 3000", "3e3", "١٢٣", "²", "30a0"])
def test_seed_rejects_non_canonical_ids(data_db: Path, bad_id: str) -> None:
    """ASCII [0-9]+ only: Unicode digits that pass isdigit() are rejected."""
    seed_symbol_row(data_db, "SPY")
    with _open(data_db) as conn, pytest.raises(SeedRejected, match="canonical"):
        validate_rows([_raw(broker_id=bad_id)], conn)
    assert canonical_broker_id("03000") == "3000"
    assert canonical_broker_id("000") == "0"
    assert canonical_broker_id(3000) == "3000"
    assert canonical_broker_id(True) is None
    assert canonical_broker_id(3.5) is None
    assert canonical_broker_id(-1) is None


def test_seed_upsert_corrects_a_wrong_row(data_db: Path) -> None:
    """A stronger source corrects a poisoned row; stamp/source are set."""
    seed_symbol_row(data_db, "SPY")
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "999", "search:2026-12-01"))
    with _open(data_db) as conn:
        rows = validate_rows([_raw(broker_id="03000", source="seed")], conn)
        assert rows[0].broker_id == "3000"
        assert plan_rows(conn, rows) == ("update etoro SPY -> 3000 (seed)",)
    apply_rows(data_db, rows, stamp="2026-12-13T00:00:00+00:00")
    assert broker_rows(data_db) == [
        ("etoro", "SPY", "3000", "2026-12-13T00:00:00+00:00", "seed")
    ]


def test_seed_apply_is_atomic_on_unique_violation(data_db: Path) -> None:
    """An id-swap trips UNIQUE mid-apply: NOTHING from the batch lands."""
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "3000", "seed"))
    seed_broker_row(data_db, SeedRow("etoro", "QQQ", "3006", "seed"))
    before = broker_rows(data_db)
    swap = (
        SeedRow(broker="etoro", ticker="SPY", broker_id="3006", source="seed"),
        SeedRow(broker="etoro", ticker="QQQ", broker_id="3000", source="seed"),
    )
    with pytest.raises(sqlite3.IntegrityError):
        apply_rows(data_db, swap, stamp="t")
    assert broker_rows(data_db) == before, "no partial reviewed diff may land"


def test_p0_seed_file_applies_all_proven_rows(data_db: Path) -> None:
    """Every P0-proven eligible ticker (exactly-one search match) seeds clean."""
    raw = load_seed_file(FIXTURES / "seed_etoro.json")
    for i, row in enumerate(raw):
        assert isinstance(row, dict)
        seed_symbol_row(data_db, str(row["ticker"]), conid=1000 + i)
    with _open(data_db) as conn:
        rows = validate_rows(raw, conn)
        plan = plan_rows(conn, rows)
    assert len(rows) == 20
    assert all(line.startswith("insert ") for line in plan)
    apply_rows(data_db, rows, stamp="2026-12-13T00:00:00+00:00")
    stored = broker_rows(data_db)
    assert len(stored) == 20
    assert {row[1] for row in stored} == {row.ticker for row in rows}
    # The file on disk stays the reviewed list the tool consumed.
    assert json.loads((FIXTURES / "seed_etoro.json").read_text()) == raw


@pytest.mark.db
@pytest.mark.asyncio
async def test_ibkr_poisoned_row_resolution_async(data_db: Path) -> None:
    """An etoro seed row cannot move IBKR's listing tie-break to its own id."""
    import peewee
    from ib_rest_api_client.models import SecdefSearchResponseItem

    from src.data.types import SymbolSchema
    from src.db.models.broker_symbol import BrokerSymbolSchema
    from src.live.adapters.ibkr import broker as broker_mod

    seed_broker_row(data_db, SeedRow("ibkr", "AAPL", "7654321", "seed"))
    seed_broker_row(data_db, SeedRow("etoro", "AAPL", "424242", "seed"))
    seed_symbol_row(data_db, "AAPL")
    candidates = tuple(
        SecdefSearchResponseItem(conid=c, symbol="AAPL", description="NASDAQ")
        for c in ("424242", "7654321")
    )
    database = peewee.SqliteDatabase(str(data_db))
    with database.bind_ctx((SymbolSchema, BrokerSymbolSchema)):
        assert broker_mod._db_broker_id_for_listing("AAPL", None) == "7654321"
        chosen = broker_mod._prefer_db_conid(candidates, "AAPL", None)
    assert chosen.conid == "7654321"


def test_seed_rejects_duplicate_ticker_with_differing_id(data_db: Path) -> None:
    """Duplicate (broker, ticker) with differing ids in one file => loud Err."""
    seed_symbol_row(data_db, "SPY")
    with _open(data_db) as conn, pytest.raises(SeedRejected, match="duplicate"):
        validate_rows([_raw(), _raw(broker_id="3006")], conn)
    assert broker_rows(data_db) == []


def test_seed_main_missing_tables_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Dry-plan on a DB without tables: clean error naming the migration."""
    from src.live.adapters.etoro.seed import main

    empty_db = tmp_path / "empty.sqlite"
    sqlite3.connect(empty_db).close()
    seed_file = tmp_path / "seed.json"
    seed_file.write_text(json.dumps([_raw()]))
    assert main([str(seed_file), "--db", str(empty_db)]) == 1
    captured = capsys.readouterr()
    assert "Traceback" not in captured.out + captured.err
    assert "data_0004" in captured.err
    assert "no such table" in captured.err


_SOURCES = ("capture:2026-12-13", "seed", "search:2026-12-13")


_StrengthCase = namedtuple("_StrengthCase", "stored_source new_source same_id")


_MATRIX = tuple(
    _StrengthCase(stored, new, same)
    for stored in _SOURCES
    for new in _SOURCES
    for same in (True, False)
)


@pytest.mark.parametrize(
    "case",
    _MATRIX,
    ids=[
        f"{c.stored_source}-{c.new_source}-{'same' if c.same_id else 'diff'}"
        for c in _MATRIX
    ],
)
def test_seed_source_strength_matrix(data_db: Path, case: _StrengthCase) -> None:
    """M4: ``DO UPDATE`` is gated by source strength, not unconditional."""
    stored_source, new_source, same_id = (
        case.stored_source,
        case.new_source,
        case.same_id,
    )
    seed_symbol_row(data_db, "SPY")
    stored_id = "999"
    new_id = stored_id if same_id else "3000"
    seed_broker_row(data_db, SeedRow("etoro", "SPY", stored_id, stored_source))
    with _open(data_db) as conn:
        stronger = source_rank(new_source) > source_rank(stored_source)
        if same_id or stronger:
            rows = validate_rows([_raw(broker_id=new_id, source=new_source)], conn)
            verb = "no-op" if same_id and not stronger else "update"
            assert plan_rows(conn, rows) == (
                f"{verb} etoro SPY -> {new_id} ({new_source})",
            )
        else:
            with pytest.raises(SeedRejected, match="refusing to re-point SPY"):
                validate_rows([_raw(broker_id=new_id, source=new_source)], conn)
            assert broker_rows(data_db) == [
                ("etoro", "SPY", stored_id, "t", stored_source)
            ], "a refusal writes nothing"


def test_seed_cannot_downgrade_a_capture_with_a_search(data_db: Path) -> None:
    """The real poisoning shape: a live search must not move a captured id."""
    seed_symbol_row(data_db, "SPY")
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "100000", "capture:2026-12-13"))
    with _open(data_db) as conn, pytest.raises(SeedRejected, match="100000"):
        validate_rows([_raw(broker_id="7", source="search:2026-12-14")], conn)
    assert broker_rows(data_db) == [
        ("etoro", "SPY", "100000", "t", "capture:2026-12-13")
    ]
