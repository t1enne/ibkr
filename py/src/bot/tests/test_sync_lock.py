"""Critical-path tests for the host-wide bot candle-sync lock (``src/bot/sync``).

What can silently regress, and nothing else:

* Two concurrent ``sync_cfg`` calls (two bots on the same candle DB) never
  overlap inside ``download`` — without the lock both hit the gateway at once.
* The lock path is keyed on the CANDLE DB: the second bot must resolve the same
  file, so a drift to the live DB, a per-scope tag or a temp dir breaks it.
* A failed download still releases the lock — one bot's error must not wedge
  its siblings behind a held ``flock``.

File existence is deliberately NOT asserted: the lock is the open fd.

aim: pin mutual exclusion, lock-path keying and release on failure.
"""

from __future__ import annotations

import asyncio
import threading
import time
from datetime import date
from pathlib import Path

import pytest

from src.bot.sync import sync_cfg, sync_lock_path
from src.live.types import LiveConfig

#: How long the fake download holds the lock. Long enough that two unserialized
#: threads reliably overlap, short enough to keep the test well under a second.
HOLD_S = 0.15

#: Join/handshake bound. A leaked ``flock`` blocks a waiter forever, and these
#: tests must fail on that hang instead of hanging pytest.
WAIT_S = 5.0


def _cfg() -> LiveConfig:
    """A minimal config: only ``symbols``/``bars``/``warmup`` reach the sync."""
    return LiveConfig(
        strategy_type="vwatr_div_dsl",
        symbols=("AAPL",),
        initial_capital=50_000.0,
        strategy_params={},
        bars=("1d",),
        warmup="300d",
    )


@pytest.fixture
def candle_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the resolved candle DB — and hence the sync lock — at a temp file.

    ``DEFAULT_DB_PATH`` is read at import, so the env override is paired with a
    patched default (the way the rest of the suite isolates the DB).
    """
    db = tmp_path / "candles.db"
    monkeypatch.setenv("IBKR_DB_PATH", str(db))
    monkeypatch.setattr("src.db.path.DEFAULT_DB_PATH", db)
    return db


def test_concurrent_syncs_never_overlap(
    candle_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two bots syncing at once serialize: the second never enters ``download``
    while the first is inside it."""
    del candle_db  # fixture only isolates the lock file
    guard = threading.Lock()
    state = {"active": 0, "peak": 0}
    spans: list[tuple[float, float]] = []

    async def fake_download(symbols: list[str], *, from_date: date, bar: str) -> None:
        del symbols, from_date, bar
        start = time.monotonic()
        with guard:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        await asyncio.sleep(HOLD_S)
        with guard:
            state["active"] -= 1
            spans.append((start, time.monotonic()))

    monkeypatch.setattr("src.bot.sync.download", fake_download)

    go = threading.Barrier(2)
    failures: list[BaseException] = []

    def run() -> None:
        try:
            go.wait(WAIT_S)
            sync_cfg(_cfg(), today=date(2025, 1, 2))
        except BaseException as exc:  # surface thread failures instead of hanging  # noqa: BLE001
            failures.append(exc)

    threads = [threading.Thread(target=run), threading.Thread(target=run)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(WAIT_S)
        assert not thread.is_alive()  # a leaked lock blocks the waiter forever

    assert failures == []
    assert len(spans) == 2
    assert state["peak"] == 1  # the second sync never entered while the first held
    spans.sort()
    assert spans[1][0] >= spans[0][1]  # disjoint intervals: no duplicated fetch


def test_sync_lock_path_sits_beside_the_candle_db(candle_db: Path) -> None:
    """The lock is keyed on the candle DB, so every bot process on the host
    resolves the same path."""
    assert sync_lock_path() == f"{candle_db}.sync.lock"


def test_failed_download_still_releases_the_lock(
    candle_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exception propagates AND drops the lock, so a sibling bot proceeds."""
    del candle_db
    delivered = False

    async def failing_download(
        symbols: list[str], *, from_date: date, bar: str
    ) -> None:
        del symbols, from_date, bar
        raise RuntimeError("gateway down")

    async def noop_download(symbols: list[str], *, from_date: date, bar: str) -> None:
        del symbols, from_date, bar

    monkeypatch.setattr("src.bot.sync.download", failing_download)
    with pytest.raises(RuntimeError, match="gateway down"):
        sync_cfg(_cfg(), today=date(2025, 1, 2))

    monkeypatch.setattr("src.bot.sync.download", noop_download)

    def sibling() -> None:
        nonlocal delivered
        sync_cfg(_cfg(), today=date(2025, 1, 2))
        delivered = True

    # Daemon so a leaked lock (this test failing) cannot wedge the pytest exit.
    waiter = threading.Thread(target=sibling, daemon=True)
    waiter.start()
    waiter.join(WAIT_S)
    assert delivered  # a leaked flock would still be held here
