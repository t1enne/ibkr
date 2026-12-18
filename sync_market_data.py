"""Thin shim: cron entry point for ``ibkr data dl`` (no business logic of its own).

Cron contract: with no arguments it builds the default ``data dl`` argv — a
lookback from the local date, 1h bars, and every pass strat config as a ``-U``
universe file — runs it, and forwards the process exit code. With any arguments
it forwards them verbatim and adds none of the defaults, so the caller owns the
whole ``dl`` invocation.

Gateway bring-up and login are NOT done here: ``ibkr data dl`` needs a reachable,
authenticated gateway which the caller owns (``scripts/daily_pass_screens.py``
calls its own ``ensure_gateway()`` first).
"""

from __future__ import annotations

import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

PY_DIR = Path(__file__).resolve().parent / "py"
PASS_DIR = PY_DIR / "strats" / "pass"
#: Lookback for the default argv; ``data dl`` ends at now, so no ``--to``.
DL_DAYS = 30
DL_BAR = "1h"


def default_args() -> list[str]:
    """The no-arg ``data dl`` argv: one ``-U`` per sorted pass strat config.

    Each pass config is a valid universe file for ``data dl`` (every one has no
    ``exchange`` field, so ``resolve_symbol_list``'s venue rule passes), so the
    union of their symbols reproduces the old sync's symbol set.
    """
    start = (date.today() - timedelta(days=DL_DAYS)).isoformat()
    universes = [
        arg
        for path in sorted(PASS_DIR.glob("*.json"))
        for arg in ("-U", str(path.resolve()))
    ]
    return [*universes, "--from", start, "--bar", DL_BAR]


def main() -> int:
    argv = sys.argv[1:] or default_args()
    result = subprocess.run(
        ["uv", "--directory", str(PY_DIR), "run", "ibkr", "data", "dl", *argv]
    )
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
