"""Live clock domain: naive UTC, the same domain the replay bar clock is in.

The engine creates its own ``Position.entry_time`` from bar timestamps, which
are naive UTC (``ctx.timestamp`` and every engine fill share that domain). Broker
and ledger instants arrive tz-aware UTC instead, so every live boundary that
writes an ``entry_time`` into a ``Position`` normalises through :func:`utc_naive`
— a strategy then compares ``ctx.timestamp < pos.entry_time`` like with like.
"""

from __future__ import annotations

import pandas as pd


def utc_naive(ts: pd.Timestamp) -> pd.Timestamp:
    """*ts* as naive UTC: a naive input is taken as UTC, not local time."""
    if ts.tz is None:
        return ts
    return ts.tz_convert("UTC").tz_localize(None)


__all__ = ["utc_naive"]
