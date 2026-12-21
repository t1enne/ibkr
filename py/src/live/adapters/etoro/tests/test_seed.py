"""Seed-tool pins (spec §D.7): vocab, orphan, canonical-id, atomic upsert.

The seed tool is the only post-migration writer of ``broker_symbol``; these
pins prove a wrong row can be CORRECTED by the explicit upsert, a bad
broker spelling (``'sim'``/``'ETORO'``/``''``) never reaches SQL, an orphan
ticker is refused app-side, non-ASCII ids are rejected, and a mid-apply
UNIQUE violation rolls back the WHOLE reviewed diff (no partial landing).
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pytest

from src.db.models.broker_symbol import canonical_broker_id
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


def _conn(data_db: Path) -> sqlite3.Connection:
    """A plain connection for validation reads (the tool's own shape)."""
    return sqlite3.connect(data_db)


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
    conn = _conn(data_db)
    try:
        with pytest.raises(SeedRejected, match="BrokerName"):
            validate_rows([_raw(broker=broker)], conn)
    finally:
        conn.close()
    assert broker_rows(data_db) == []


def test_seed_accepts_capture_source_shape(data_db: Path) -> None:
    """Q5 gate seed: ``capture:<date>`` (executed-fill anchor) validates."""
    seed_symbol_row(data_db, "BTC@ibkr")
    conn = _conn(data_db)
    try:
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
    finally:
        conn.close()
    assert rows[0].source == "capture:2026-12-13"
    btc = [
        r
        for r in load_seed_file(FIXTURES / "seed_etoro.json")
        if isinstance(r, dict) and r.get("ticker") == "BTC@etoro"
    ]
    assert btc == [
        {
            "broker": "etoro",
            "ticker": "BTC@etoro",
            "broker_id": "100000",
            "source": "capture:2026-12-13",
        }
    ]


def test_seed_rejects_orphan_ticker(data_db: Path) -> None:
    """A ticker in neither symbol nor candle is refused before any SQL."""
    conn = _conn(data_db)
    try:
        with pytest.raises(SeedRejected, match="orphan"):
            validate_rows([_raw(ticker="ZZZZ")], conn)
    finally:
        conn.close()


@pytest.mark.parametrize("bad_id", ["", "+3000", " 3000", "3e3", "١٢٣", "²", "30a0"])
def test_seed_rejects_non_canonical_ids(data_db: Path, bad_id: str) -> None:
    """ASCII [0-9]+ only: Unicode digits that pass isdigit() are rejected."""
    seed_symbol_row(data_db, "SPY")
    conn = _conn(data_db)
    try:
        with pytest.raises(SeedRejected, match="canonical"):
            validate_rows([_raw(broker_id=bad_id)], conn)
    finally:
        conn.close()


def test_canonical_id_edges() -> None:
    """Leading zeros strip; all-zero is "0"; ints pass, bools/floats do not."""
    assert canonical_broker_id("03000") == "3000"
    assert canonical_broker_id("000") == "0"
    assert canonical_broker_id(3000) == "3000"
    assert canonical_broker_id(True) is None
    assert canonical_broker_id(3.5) is None
    assert canonical_broker_id(-1) is None


def test_seed_upsert_corrects_a_wrong_row(data_db: Path) -> None:
    """A stronger source corrects a poisoned row; stamp/source are set.

    The stored id came from a live ``search:`` and the reviewed ``seed`` row
    outranks it, so the update is allowed (a live ``search:`` writing over a
    ``seed`` row is what the matrix in ``test_seed_source_strength`` refuses).
    """
    seed_symbol_row(data_db, "SPY")
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "999", "search:2026-12-01"))
    conn = _conn(data_db)
    try:
        rows = validate_rows([_raw(broker_id="03000", source="seed")], conn)
        assert rows[0].broker_id == "3000"
        assert plan_rows(conn, rows) == ("update etoro SPY -> 3000 (seed)",)
    finally:
        conn.close()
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
    conn = _conn(data_db)
    try:
        rows = validate_rows(raw, conn)
        plan = plan_rows(conn, rows)
    finally:
        conn.close()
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
async def test_ibkr_poisoned_row_resolution_async(
    data_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1 pin via the REAL tie-break: a poisoned id from another broker is ignored.

    Only the secdef search edge is mocked (broker boundary); the tie-break is real
    and reads ``broker_symbol``: the ibkr row says 7654321 while a poisoned ETORO
    row claims 424242, and secdef offers both. Resolution must pick 7654321 and the
    eToro row must not be able to move an IBKR order onto another instrument.
    """
    import peewee
    from ib_rest_api_client.models import SecdefSearchResponseItem

    from src.data.types import SymbolSchema
    from src.db.models.broker_symbol import BrokerSymbolSchema
    from src.live.adapters.ibkr import broker as broker_mod

    seed_broker_row(data_db, SeedRow("ibkr", "AAPL", "7654321", "seed"))
    seed_broker_row(data_db, SeedRow("etoro", "AAPL", "424242", "seed"))
    seed_symbol_row(data_db, "AAPL")

    async def _search(ticker: str, venue: str | None = None):
        return tuple(
            SecdefSearchResponseItem(conid=c, symbol=ticker, description="NASDAQ")
            for c in ("424242", "7654321")
        )

    monkeypatch.setattr(broker_mod, "search_contracts", _search)
    database = peewee.SqliteDatabase(str(data_db))
    with database.bind_ctx((SymbolSchema, BrokerSymbolSchema)):
        assert broker_mod._db_broker_id_for_listing("AAPL", None) == "7654321"
        assert await broker_mod._default_conid_lookup("AAPL") == 7654321


def test_seed_rejects_duplicate_ticker_with_differing_id(data_db: Path) -> None:
    """Duplicate (broker, ticker) with differing ids in one file => loud Err."""
    seed_symbol_row(data_db, "SPY")
    conn = _conn(data_db)
    try:
        with pytest.raises(SeedRejected, match="duplicate"):
            validate_rows([_raw(), _raw(broker_id="3006")], conn)
    finally:
        conn.close()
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


def _rank(source: str) -> int:
    from src.db.models.broker_symbol import source_rank

    return source_rank(source)


@dataclass(frozen=True)
class _StrengthCase:
    """One cell of the (stored source x new source x same-id) matrix."""

    stored_source: str
    new_source: str
    same_id: bool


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
    """M4: ``DO UPDATE`` is gated by source strength, not unconditional.

    ``(stored source, new source) × (same id, different id)``. A stronger source may
    re-point a row; an equal-or-weaker one may only relabel the SAME id, and is
    refused by name when the ids differ — that refusal is what would have stopped
    the live ``search:`` write that put ``7`` on ``ENI.MI``.
    """
    stored_source, new_source, same_id = (
        case.stored_source,
        case.new_source,
        case.same_id,
    )
    seed_symbol_row(data_db, "SPY")
    stored_id = "999"
    new_id = stored_id if same_id else "3000"
    seed_broker_row(data_db, SeedRow("etoro", "SPY", stored_id, stored_source))
    conn = _conn(data_db)
    try:
        stronger = _rank(new_source) > _rank(stored_source)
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
    finally:
        conn.close()


def test_seed_cannot_downgrade_a_capture_with_a_search(data_db: Path) -> None:
    """The real poisoning shape: a live search must not move a captured id."""
    seed_symbol_row(data_db, "SPY")
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "100000", "capture:2026-12-13"))
    conn = _conn(data_db)
    try:
        with pytest.raises(SeedRejected, match="100000"):
            validate_rows([_raw(broker_id="7", source="search:2026-12-14")], conn)
    finally:
        conn.close()
    assert broker_rows(data_db) == [
        ("etoro", "SPY", "100000", "t", "capture:2026-12-13")
    ]
