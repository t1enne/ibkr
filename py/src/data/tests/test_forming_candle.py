"""TDD: candle loaders must not hand back a forming bucket as a closed bar."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from src.data.db import query_candles
from src.data.tests.support import env_vars, write_candle_db
from src.data.types import CandleWindow
from src.timestamps import parse_timestamp
from src.utils import LocalCandleRequest, get_local_candles


@pytest.fixture()
def seeded(tmp_path: Path) -> Iterator[Path]:
    db = tmp_path / "candles.db"
    rows: list[tuple[object, ...]] = []
    for day, hours in (
        ("2024-01-02", ("14:30", "15:00", "16:00", "17:00", "18:00", "19:00", "20:00")),
        ("2024-01-03", ("14:30",)),
    ):
        for i, hhmm in enumerate(hours):
            rows.append(
                (
                    "SPY",
                    int(parse_timestamp(f"{day} {hhmm}").value // 1_000_000),
                    10.0 + i,
                    11.0,
                    9.0,
                    10.5 + i,
                    100.0,
                )
            )
    write_candle_db(db, rows)
    with env_vars(IBKR_DB_PATH=str(db)):
        yield db


def _daily(seeded: Path) -> list[object]:
    return list(
        query_candles(
            "SPY",
            CandleWindow(
                parse_timestamp("2024-01-02"),
                parse_timestamp("2024-01-03 14:30"),
                "1d",
            ),
            db_path=str(seeded),
        ).index
    )


def test_both_loaders_drop_the_forming_day(seeded: Path) -> None:
    """Ending mid-session must not report that session as a completed daily bar."""
    expected = [parse_timestamp("2024-01-02")]
    assert _daily(seeded) == expected
    out = get_local_candles(
        LocalCandleRequest(
            "SPY",
            parse_timestamp("2024-01-02"),
            parse_timestamp("2024-01-03 14:30"),
            "1d",
        )
    )
    assert list(out.index) == expected


def test_intraday_loader_drops_the_forming_bucket(seeded: Path) -> None:
    out = get_local_candles(
        LocalCandleRequest(
            "SPY",
            parse_timestamp("2024-01-02"),
            parse_timestamp("2024-01-03 15:00"),
            "4h",
        )
    )
    assert list(out.index) == [
        parse_timestamp("2024-01-02 14:30"),
        parse_timestamp("2024-01-02 18:30"),
    ]


def test_boundary_end_drops_its_bucket_and_no_end_keeps_history(seeded: Path) -> None:
    assert list(
        query_candles(
            "SPY",
            CandleWindow(
                parse_timestamp("2024-01-02"),
                parse_timestamp("2024-01-03 00:00"),
                "1d",
            ),
            db_path=str(seeded),
        ).index
    ) == [parse_timestamp("2024-01-02")]
    out = get_local_candles(
        LocalCandleRequest("SPY", parse_timestamp("2024-01-02"), None, "1d")
    )
    assert list(out.index) == [
        parse_timestamp("2024-01-02"),
        parse_timestamp("2024-01-03"),
    ]
