"""Tests for the candle DB backup script (scripts/backup_ibkr_db.py).

The script's real path runs in a subprocess from a foreign cwd against a temp
sqlite file in WAL mode with a live writer connection — the same shape as the
production candle DB, so a plain file copy would drop the committed WAL rows
and fail these tests. Only the public contract is asserted: exit code, which
backup generations exist, and what rows they hold.

One test re-runs the script under the SYSTEM interpreter with a cron-minimal env
to prove it is stdlib-only (no project venv, no peewee).
"""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from stat import S_IMODE

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "backup_ibkr_db.py"

pytestmark = pytest.mark.db


def _system_interpreter() -> str | None:
    """A system python that is NOT the interpreter running these tests.

    Cron has no project venv, so the interpreter must be a different binary than
    the venv one — otherwise a third-party import (peewee) would sneak through
    unnoticed. ``None`` when none is available (test is skipped).
    """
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


@dataclass(frozen=True)
class _RunSpec:
    """Interpreter and environment for one script subprocess invocation."""

    python: str
    env: dict[str, str] | None = None


_DEFAULT_RUN = _RunSpec(sys.executable)


def _run(
    db: Path,
    cwd: Path,
    spec: _RunSpec = _DEFAULT_RUN,
) -> subprocess.CompletedProcess[str]:
    """Run the backup script on *db* from *cwd* (never the repo)."""
    return subprocess.run(
        [spec.python, str(SCRIPT), str(db)],
        check=False,
        cwd=cwd,
        env=spec.env,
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


def test_rotation_promotes_new_snapshot_and_demotes_old_one(tmp_path: Path) -> None:
    db = tmp_path / "ibkr.db"
    writer = _wal_db(db)
    try:
        first = _run(db, tmp_path)
        assert first.returncode == 0, first.stderr
        writer.execute("INSERT INTO candle (close) VALUES (2.5)")
        writer.commit()
        second = _run(db, tmp_path)
        assert second.returncode == 0, second.stderr
        assert _closes(db.with_name("ibkr.db.bak.1")) == [1.5, 2.5]
        assert _closes(db.with_name("ibkr.db.bak.2")) == [1.5]
    finally:
        writer.close()


def test_third_run_overwrites_the_oldest_generation(tmp_path: Path) -> None:
    """The third run must replace an existing ``bak.2``, not just create it."""
    db = tmp_path / "ibkr.db"
    writer = _wal_db(db)
    try:
        assert _run(db, tmp_path).returncode == 0
        writer.execute("INSERT INTO candle (close) VALUES (2.5)")
        writer.commit()
        assert _run(db, tmp_path).returncode == 0
        writer.execute("INSERT INTO candle (close) VALUES (3.5)")
        writer.commit()
        third = _run(db, tmp_path)
        assert third.returncode == 0, third.stderr
        assert _closes(db.with_name("ibkr.db.bak.1")) == [1.5, 2.5, 3.5]
        assert _closes(db.with_name("ibkr.db.bak.2")) == [1.5, 2.5]
    finally:
        writer.close()


def _two_generations(db: Path, tmp_path: Path) -> None:
    """Create *db* with two real generations already rotated in."""
    writer = _wal_db(db)
    try:
        assert _run(db, tmp_path).returncode == 0
        writer.execute("INSERT INTO candle (close) VALUES (2.5)")
        writer.commit()
        assert _run(db, tmp_path).returncode == 0
    finally:
        writer.close()


def test_failed_run_leaves_both_generations_untouched(tmp_path: Path) -> None:
    db = tmp_path / "ibkr.db"
    _two_generations(db, tmp_path)
    gen1 = db.with_name("ibkr.db.bak.1")
    gen2 = db.with_name("ibkr.db.bak.2")
    before = (gen1.read_bytes(), gen2.read_bytes())
    db.write_bytes(b"not a sqlite database")  # corrupt source, backups intact

    result = _run(db, tmp_path)

    assert result.returncode == 1
    assert result.stderr.strip() != ""
    assert not db.with_name("ibkr.db.bak.new").exists()
    assert (gen1.read_bytes(), gen2.read_bytes()) == before
    assert _closes(gen1) == [1.5, 2.5]
    assert _closes(gen2) == [1.5]


def test_zero_byte_source_fails_closed(tmp_path: Path) -> None:
    """A wiped source passes quick_check; it must still never rotate in."""
    db = tmp_path / "ibkr.db"
    _two_generations(db, tmp_path)
    gen1 = db.with_name("ibkr.db.bak.1")
    gen2 = db.with_name("ibkr.db.bak.2")
    before = (gen1.read_bytes(), gen2.read_bytes())
    for sidecar in ("-wal", "-shm"):
        Path(f"{db}{sidecar}").unlink(missing_ok=True)
    db.write_bytes(b"")  # 0-byte source: no rows region at all

    result = _run(db, tmp_path)

    assert result.returncode == 1
    assert not db.with_name("ibkr.db.bak.new").exists()
    assert (gen1.read_bytes(), gen2.read_bytes()) == before


def test_missing_source_fails_closed(tmp_path: Path) -> None:
    db = tmp_path / "ibkr.db"

    result = _run(db, tmp_path)

    assert result.returncode == 1
    # Neither generation nor any ``.bak.new*`` partial is created.
    assert not list(tmp_path.glob("ibkr.db.bak*"))


@pytest.mark.skipif(
    SYSTEM_PYTHON is None, reason="no system interpreter distinct from the venv one"
)
def test_runs_under_system_interpreter_with_cron_minimal_env(tmp_path: Path) -> None:
    """Cron's shape: bare ``/usr/bin/python3``, minimal env, cwd outside the repo.

    The minimal env keeps only PATH and HOME, so no VIRTUAL_ENV/python venv is on
    ``sys.path``: any third-party import in the script fails here (the regression
    this test guards \u2014 ``src.db`` __init__ dragging peewee in).
    """
    db = tmp_path / "ibkr.db"
    writer = _wal_db(db)
    try:
        elsewhere = tmp_path / "cron-cwd"
        elsewhere.mkdir()
        assert SYSTEM_PYTHON is not None  # guarded by the skipif above
        result = _run(
            db,
            elsewhere,
            _RunSpec(SYSTEM_PYTHON, {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}),
        )
        assert result.returncode == 0, result.stderr
        assert _closes(db.with_name("ibkr.db.bak.1")) == [1.5]
    finally:
        writer.close()
