"""Tests for the candle DB backup script (scripts/backup_ibkr_db.py)."""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from stat import S_IMODE

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "backup_ibkr_db.py"

pytestmark = pytest.mark.db


def _system_interpreter() -> str | None:
    """A system python distinct from the venv one cron must not depend on."""
    here = Path(sys.executable).resolve()
    for candidate in ("/usr/bin/python3", shutil.which("python3")):
        if candidate and Path(candidate).exists():
            resolved = Path(candidate).resolve()
            if resolved != here:
                return str(resolved)
    return None


SYSTEM_PYTHON = _system_interpreter()


def _wal_db(path: Path) -> sqlite3.Connection:
    """Create *path* in WAL mode with one candle row; returns the open writer."""
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE candle (id INTEGER PRIMARY KEY, close REAL)")
    conn.execute("INSERT INTO candle (close) VALUES (1.5)")
    conn.commit()
    return conn


def _run(db: Path, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run the backup script on *db* from *cwd* (never the repo)."""
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(db)],
        check=False,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _closes(db: Path) -> list[float]:
    """Read back candle closes from *db* and confirm it passes quick_check."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        assert conn.execute("PRAGMA quick_check").fetchall() == [("ok",)]
        return [row[0] for row in conn.execute("SELECT close FROM candle")]
    finally:
        conn.close()


def test_snapshot_captures_committed_wal_rows_from_foreign_cwd(tmp_path: Path) -> None:
    db = tmp_path / "ibkr.db"
    writer = _wal_db(db)
    try:
        # Fixture precondition: the WAL is live, so a plain file copy loses rows.
        assert Path(f"{db}-wal").stat().st_size > 0
        # Stale partials from an earlier crash (``-journal`` included) must not
        # survive next to, or be recovered into, the fresh snapshot.
        for suffix in ("", "-wal", "-shm", "-journal"):
            Path(f"{db}.bak.new{suffix}").write_bytes(b"stale")
        elsewhere = tmp_path / "cron-cwd"
        elsewhere.mkdir()
        result = _run(db, elsewhere)
        assert result.returncode == 0, result.stderr
        gen1 = db.with_name("ibkr.db.bak.1")
        assert gen1.is_file()
        assert S_IMODE(gen1.stat().st_mode) == 0o600  # no world-readable copy
        assert not list(tmp_path.glob("ibkr.db.bak.new*"))
        assert not list(tmp_path.glob("ibkr.db.bak.1-*"))  # no wal/shm sidecars
        assert _closes(gen1) == [1.5]
    finally:
        writer.close()


def test_rotation_promotes_new_snapshot_and_overwrites_oldest(tmp_path: Path) -> None:
    db = tmp_path / "ibkr.db"
    writer = _wal_db(db)
    try:
        assert _run(db, tmp_path).returncode == 0
        for close in (2.5, 3.5):
            writer.execute("INSERT INTO candle (close) VALUES (?)", (close,))
            writer.commit()
            assert _run(db, tmp_path).returncode == 0
        assert _closes(db.with_name("ibkr.db.bak.1")) == [1.5, 2.5, 3.5]
        assert _closes(db.with_name("ibkr.db.bak.2")) == [1.5, 2.5]
    finally:
        writer.close()


@pytest.mark.parametrize("damage", [b"not a sqlite database", b"", None])
def test_damaged_or_missing_source_fails_closed(
    tmp_path: Path, damage: bytes | None
) -> None:
    db = tmp_path / "ibkr.db"
    if damage is None:
        # Neither generation nor any ``.bak.new*`` partial is created.
        assert _run(db, tmp_path).returncode == 1
        assert not list(tmp_path.glob("ibkr.db.bak*"))
        return
    writer = _wal_db(db)
    try:
        assert _run(db, tmp_path).returncode == 0
        writer.execute("INSERT INTO candle (close) VALUES (2.5)")
        writer.commit()
        assert _run(db, tmp_path).returncode == 0
    finally:
        writer.close()
    gen1 = db.with_name("ibkr.db.bak.1")
    gen2 = db.with_name("ibkr.db.bak.2")
    before = (gen1.read_bytes(), gen2.read_bytes())
    for sidecar in ("-wal", "-shm"):
        Path(f"{db}{sidecar}").unlink(missing_ok=True)
    db.write_bytes(damage)

    result = _run(db, tmp_path)

    assert result.returncode == 1
    assert result.stderr.strip() != ""
    assert not db.with_name("ibkr.db.bak.new").exists()
    assert (gen1.read_bytes(), gen2.read_bytes()) == before
    assert _closes(gen1) == [1.5, 2.5]


@pytest.mark.skipif(
    SYSTEM_PYTHON is None, reason="no system interpreter distinct from the venv one"
)
def test_runs_under_system_interpreter_with_cron_minimal_env(tmp_path: Path) -> None:
    """Bare System python, minimal env, cwd outside the repo: no third-party import."""
    db = tmp_path / "ibkr.db"
    writer = _wal_db(db)
    try:
        assert SYSTEM_PYTHON is not None  # guarded by the skipif above
        result = subprocess.run(
            [SYSTEM_PYTHON, str(SCRIPT), str(db)],
            check=False,
            cwd=tmp_path,
            env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        assert _closes(db.with_name("ibkr.db.bak.1")) == [1.5]
    finally:
        writer.close()
