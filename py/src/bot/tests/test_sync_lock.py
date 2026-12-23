"""Critical-path tests for the host-wide bot candle-sync lock (``src/bot/sync``)."""

from __future__ import annotations

import asyncio
import threading
import time
from datetime import date
from pathlib import Path

import pytest

from src.bot.sync import SyncSettings, sync_cfg, sync_lock_path
from src.bot.tests.support import env_vars
from src.data.dl import DownloadRequest
from src.live.types import LiveConfig

#: How long the fake download holds the lock. Long enough that two unserialized
#: threads reliably overlap, short enough to keep the test well under a second.
HOLD_S = 0.15

#: Join/handshake bound. A leaked ``flock`` blocks a waiter forever, and these
#: tests must fail on that hang instead of hanging pytest.
WAIT_S = 5.0


def _cfg() -> LiveConfig:
    return LiveConfig(
        strategy_type="vwatr_div_dsl",
        symbols=("AAPL",),
        initial_capital=50_000.0,
        strategy_params={},
        bars=("1d",),
        warmup="300d",
    )


@pytest.fixture
def candle_db(tmp_path: Path):
    """Point the resolved candle DB — and hence the sync lock — at a temp file."""
    db = tmp_path / "candles.db"
    with env_vars(IBKR_DB_PATH=str(db)):
        yield db


def test_concurrent_syncs_never_overlap(candle_db: Path) -> None:
    """Two bots syncing at once serialize inside ``download``."""
    del candle_db  # fixture only isolates the lock file
    guard = threading.Lock()
    state = {"active": 0, "peak": 0}
    spans: list[tuple[float, float]] = []

    async def fake_download(request: DownloadRequest) -> None:
        del request
        start = time.monotonic()
        with guard:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        await asyncio.sleep(HOLD_S)
        with guard:
            state["active"] -= 1
            spans.append((start, time.monotonic()))

    settings = SyncSettings(fetch=fake_download)
    go = threading.Barrier(2)
    failures: list[BaseException] = []

    def run() -> None:
        try:
            go.wait(WAIT_S)
            sync_cfg(_cfg(), today=date(2025, 1, 2), settings=settings)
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
    """The lock is keyed on the candle DB, so every bot resolves one path."""
    assert sync_lock_path() == f"{candle_db}.sync.lock"


def test_failed_download_still_releases_the_lock(candle_db: Path) -> None:
    """An exception propagates AND drops the lock, so a sibling bot proceeds."""
    del candle_db
    delivered = False

    async def failing_download(request: DownloadRequest) -> None:
        del request
        raise RuntimeError("gateway down")

    async def noop_download(request: DownloadRequest) -> None:
        del request

    with pytest.raises(RuntimeError, match="gateway down"):
        sync_cfg(
            _cfg(),
            today=date(2025, 1, 2),
            settings=SyncSettings(fetch=failing_download),
        )

    def sibling() -> None:
        nonlocal delivered
        sync_cfg(
            _cfg(),
            today=date(2025, 1, 2),
            settings=SyncSettings(fetch=noop_download),
        )
        delivered = True

    # Daemon so a leaked lock (this test failing) cannot wedge the pytest exit.
    waiter = threading.Thread(target=sibling, daemon=True)
    waiter.start()
    waiter.join(WAIT_S)
    assert delivered  # a leaked flock would still be held here
