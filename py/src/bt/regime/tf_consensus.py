"""Pure cross-timeframe trend-consensus logic.

Shared by the screen layer (``tf_divergence`` ranking) and the backtest
strategy (``tf_momentum``) so the two never drift apart. One source of truth
for how per-timeframe ``BULL``/``BEAR``/``RANGE`` labels fold into a weighted
direction, how the execution timeframe is weighted, and what counts as
divergence.
"""

from __future__ import annotations

from collections.abc import Sequence

type TrendLabel = str | None  # "BULL" / "BEAR" / "RANGE" / None (unresolved)

_MINUTES: dict[str, int] = {"m": 1, "h": 60, "d": 1440, "w": 10080}


def tf_minutes(iv: str) -> int | None:
    """Resolve an interval string to minutes (``1h``=60, ``1d``=1440)."""
    text = iv.strip().lower()
    digits = "".join(c for c in text if c.isdigit())
    unit = "".join(c for c in text if not c.isdigit())
    if not digits or not unit:
        return None
    n = int(digits)
    minutes = _MINUTES.get(unit)
    return n * minutes if minutes is not None else None


def is_lowest_tf(iv: str, all_ivs: Sequence[str]) -> bool:
    """True when ``iv`` has the minimum bar length among ``all_ivs``.

    The lowest bar length = the execution timeframe (shortest period has the
    most bars, highest frequency). Unparseable intervals never win.
    """
    mins = {k: tf_minutes(k) for k in all_ivs}
    resolvable = {k: m for k, m in mins.items() if m is not None}
    if not resolvable or iv not in resolvable:
        return False
    return resolvable[iv] == min(resolvable.values())
