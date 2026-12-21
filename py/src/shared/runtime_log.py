"""Structured timestamped log output — compact tables for pipe/cron logs.

Every line starts with ``[YYYY-MM-DD HH:MM:SS]`` so a ``tail -f`` or ``cat``
reads like a real log. Styled with ``click.style`` when on a TTY; plain text
when piped. Tables via ``src.bt.table``. Use this everywhere a running process
writes progress or diagnostics to stdout/stderr — replaces raw ``print()``,
bare ``logger.warning(...)`` and ``click.echo`` without a timestamp.

The helpers are **thin wrappers** over a shared ``click.echo`` — they always
print to stderr unless the ``file`` param says otherwise.
"""

from __future__ import annotations

import datetime
import sys
from dataclasses import dataclass
from typing import IO

import click

from src.shared.style import Styler


@dataclass(frozen=True)
class Progress:
    """How far a bounded operation has got: ``done`` steps out of ``total``.

    Shared by :func:`retry` (attempt N of M) and :func:`step` (N/M done) so the
    two progress lines render the same counter shape.
    """

    done: int
    total: int


def _ts() -> str:
    return datetime.datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")


def _styler(file: IO[str] | None = None) -> Styler:
    """ANSI on TTY, plain for pipe/cron."""
    f = file or sys.stderr
    return Styler(enabled=f.isatty())


#: Gates :func:`info` only. ``warn``/``error``/``retry``/``success`` always speak:
#: a quiet run must still surface what went wrong, and only the per-chunk
#: chatter is what a progress bar cannot share a terminal with.
_VERBOSE: bool = True


def set_verbose(enabled: bool) -> None:
    """Suppress (or restore) the ordinary ``info`` stream for this process.

    Set by a command that owns the terminal with a progress bar; the caller
    must restore it, so a later command in the same process still logs.
    """
    global _VERBOSE
    _VERBOSE = enabled


def info(msg: str, *, file: IO[str] | None = None) -> None:
    """Timestamped info line — ordinary progress. Silent when not verbose."""
    if not _VERBOSE:
        return
    click.echo(_ts() + " " + msg, err=file is None, nl=True, file=file)


def warn(msg: str, *, file: IO[str] | None = None) -> None:
    """Timestamped warning."""
    s = _styler(file)
    click.echo(
        _ts() + " " + s.role(msg, "warn"),
        err=file is None,
        file=file,
    )


def error(msg: str, *, file: IO[str] | None = None) -> None:
    """Timestamped error."""
    s = _styler(file)
    click.echo(
        _ts() + " " + s.role(msg, "bad"),
        err=file is None,
        file=file,
    )


def retry(label: str, progress: Progress, *, file: IO[str] | None = None) -> None:
    """Compact retry line — NO flood of 4 lines per attempt.

    ``label`` is the whole free-form text (operation name plus a detail), so the
    line reads ``[ts] RETRY <label> (attempt N/M)`` with no quoting or separator
    of its own.
    """
    s = _styler(file)
    status = f"attempt {progress.done}/{progress.total}"
    if progress.done == progress.total:
        status = s.role("exhausted", "bad")
    click.echo(
        _ts() + " " + s.role("RETRY", "warn") + f" {label} ({status})",
        err=file is None,
        file=file,
    )


def success(name: str, detail: str = "", *, file: IO[str] | None = None) -> None:
    """A retried operation succeeded on a later attempt."""
    s = _styler(file)
    click.echo(
        _ts() + " " + s.role("OK", "good") + f" {name}{' ' + detail if detail else ''}",
        err=file is None,
        file=file,
    )


def step(progress: Progress, label: str = "", *, file: IO[str] | None = None) -> None:
    """Compact progress line — ``[HH:MM:SS] N/M label``."""
    pct = f"{progress.done / progress.total * 100:.0f}%" if progress.total else ""
    click.echo(
        _ts() + f" {progress.done}/{progress.total} {pct} {label}".rstrip(),
        err=file is None,
        file=file,
    )
