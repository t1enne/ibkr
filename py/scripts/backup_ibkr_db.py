#!/usr/bin/env python3
"""Daily online backup of the candle DB with a two-generation rotation.

The snapshot goes through the stdlib sqlite3 online backup API, never a file
copy: the source runs in WAL mode with a live ``-wal``/``-shm``, so ``cp`` of
the main file drops committed WAL pages and yields a torn database.

Flow: snapshot to ``<db>.bak.new`` -> fsync -> ``PRAGMA quick_check`` -> rotate
``<db>.bak.1`` to ``<db>.bak.2`` and ``<db>.bak.new`` to ``<db>.bak.1``.

Fail-closed: nothing rotates unless the new snapshot passed verification. A
failed run deletes its partial ``.bak.new``, leaves both existing generations
untouched and exits non-zero. Verification also rejects a snapshot with no rows
region (``page_count == 0``): an empty source passes ``quick_check``, so without
that check a wiped DB would rotate an empty file in and evict both generations.
The snapshot is created 0600 — it is a full copy of the candle DB. Paths resolve through ``src/db/path.py`` (honours
``IBKR_DB_PATH``), so the script works from any cwd (cron).

Stdlib-only on purpose: cron runs it with the SYSTEM interpreter and a minimal
env, with no project venv on ``sys.path``. Nothing here may reach a third-party
import.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sqlite3
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import ModuleType
from urllib.parse import quote

# ``scripts/backup_ibkr_db.py`` -> ``py/`` (repo root); file-relative so the
# single path truth resolves identically from any cwd (cron runs from $HOME).
PY_DIR = Path(__file__).resolve().parents[1]


def _load_path_module() -> ModuleType:
    """Load ``src/db/path.py`` by location, bypassing the ``src.db`` package.

    ``import src.db.path`` executes ``src/db/__init__.py``, which re-exports
    ``src.db.connection`` -> ``peewee`` -> ModuleNotFoundError under the system
    interpreter cron uses. ``path.py`` is a documented LEAF (it imports nothing
    from ``src.*``), so exec'ing the file alone keeps the single path truth
    without dragging the package initializer into the import graph.
    """
    source = PY_DIR / "src" / "db" / "path.py"
    # A private module name: the file must not shadow (or be shadowed by) the
    # real ``src.db.path`` should both ever be loaded in one process.
    spec = importlib.util.spec_from_file_location("_ibkr_db_path", source)
    assert spec is not None, source
    assert spec.loader is not None, source
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


resolve_db_path = _load_path_module().resolve_db_path


class BackupError(RuntimeError):
    """A backup step failed; the existing generations must stay untouched."""


#: The snapshot holds every candle row, so it never gets the 0644 sqlite default.
FILE_MODE = 0o600


@dataclass(frozen=True)
class BackupPaths:
    """The four files of one backup cycle: source plus its three destinations."""

    db: Path
    new: Path
    gen1: Path
    gen2: Path


def backup_paths(db: Path) -> BackupPaths:
    """Derive the snapshot and rotation paths that live next to *db*."""
    return BackupPaths(
        db=db,
        new=db.with_name(f"{db.name}.bak.new"),
        gen1=db.with_name(f"{db.name}.bak.1"),
        gen2=db.with_name(f"{db.name}.bak.2"),
    )


def _ro_uri(path: Path) -> str:
    """A read-only sqlite URI for *path* (percent-encoded, ``mode=ro``)."""
    return f"file:{quote(str(path))}?mode=ro"


def _create_private(path: Path) -> None:
    """Create *path* at 0600 for sqlite to write into.

    sqlite creates its destination with the process umask (0644 conventionally)
    and only afterwards could we narrow it; creating the file ourselves closes
    that world-readable window, and the ``chmod`` pins the mode past any umask.
    """
    os.close(os.open(path, os.O_CREAT | os.O_WRONLY, FILE_MODE))
    os.chmod(path, FILE_MODE)


def _snapshot(source: Path, dest: Path) -> None:
    """Copy *source* into *dest* through sqlite's online backup API.

    Reads the source on a read-only connection and writes a fresh destination
    file, so a concurrent writer's committed WAL pages are captured.
    """
    # A full-scan online backup against a live WAL writer can outlast the 5 s
    # default busy timeout; wait for the lock instead of failing the run.
    src = sqlite3.connect(_ro_uri(source), uri=True, timeout=30)
    _create_private(dest)
    dst = sqlite3.connect(dest)
    try:
        src.backup(dst)
        # The backup copies the WAL header, so switch to DELETE journal mode: a
        # backup must be ONE self-contained file, not a main file with sidecars.
        dst.execute("PRAGMA journal_mode=DELETE")
        dst.commit()
    finally:
        dst.close()
        src.close()


def _fsync_path(path: Path) -> None:
    """Flush one file or directory *path* to disk."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync(path: Path) -> None:
    """Flush *path* and its directory so a crash cannot reorder the rename."""
    _fsync_path(path)
    _fsync_path(path.parent)


def _verify(path: Path) -> None:
    """Fail closed unless *path* is a non-empty DB that passes ``quick_check``."""
    conn = sqlite3.connect(_ro_uri(path), uri=True)
    try:
        rows = conn.execute("PRAGMA quick_check").fetchall()
        page_count = conn.execute("PRAGMA page_count").fetchone()
    finally:
        conn.close()
    if rows != [("ok",)]:
        raise BackupError(f"quick_check failed: {rows!r}")
    # quick_check says ok for a 0-page database too, so a wiped source would
    # otherwise slip through. A real candle DB always has a schema page.
    assert page_count is not None, path
    if page_count[0] < 1:
        raise BackupError(f"snapshot has no pages (empty source?): {path}")


def _rotate(paths: BackupPaths) -> Path:
    """Promote ``bak.new`` to ``bak.1``, demoting the old ``bak.1`` to ``bak.2``."""
    if paths.gen1.exists():
        os.replace(paths.gen1, paths.gen2)
    os.replace(paths.new, paths.gen1)
    # The renamed files were fsynced before the renames; the directory entries
    # are not, so a power loss right here could roll the rotation back.
    _fsync_path(paths.db.parent)
    return paths.gen1


def backup(db: Path) -> Path:
    """Snapshot *db*, verify it, then rotate; returns the new ``bak.1`` path.

    A failure at any step before the rotation removes the partial ``.bak.new``
    and re-raises, so the existing generations are never touched.
    """
    if not db.is_file():
        raise BackupError(f"source database not found: {db}")
    # A 0-byte source is a wiped DB: refuse before sqlite or any rotation runs.
    if db.stat().st_size == 0:
        raise BackupError(f"source database is empty: {db}")
    paths = backup_paths(db)
    # ``-journal`` too: a crash mid-snapshot leaves a rollback journal beside it.
    for suffix in ("", "-wal", "-shm", "-journal"):
        Path(f"{paths.new}{suffix}").unlink(missing_ok=True)
    try:
        _snapshot(db, paths.new)
        _fsync(paths.new)
        _verify(paths.new)
    except BaseException:
        paths.new.unlink(missing_ok=True)
        raise
    return _rotate(paths)


def main(argv: list[str]) -> int:
    """CLI entry point: one summary line on success, one error line on failure."""
    parser = argparse.ArgumentParser(
        description="Online backup of the candle DB (2-generation rotation)."
    )
    parser.add_argument(
        "db", nargs="?", help="override DB path (default: the candle DB)"
    )
    args = parser.parse_args(argv)
    source = resolve_db_path(args.db)
    try:
        dest = backup(source)
    except (BackupError, sqlite3.Error, OSError) as exc:
        print(f"backup FAILED: {source}: {exc}", file=sys.stderr, flush=True)
        return 1
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    size = dest.stat().st_size
    print(f"backup ok {stamp} src={source} dest={dest} bytes={size}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
