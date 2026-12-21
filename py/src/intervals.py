"""Bar-size vocabulary — a dependency-free leaf module (stdlib only).

Deliberately NOT under ``src.data`` and importing nothing from ``src.*``: both
``src.utils`` and ``src.data.*`` read the bar grammar, and importing any
``src.data`` module runs its initializer, which reaches back into ``src.utils``
(see ``src/timestamps.py`` for the same cycle). A top-level leaf is the only
place every layer reaches without an initializer hop.

``NATIVE_BAR`` is the ONE place the stored cadence is stated. The candle table
has no bar column, so the granularity of the single series is a code constant:
swapping the db and changing this constant must ship together. Two spellings
exist and both are translated here — the store speaks the canonical token
(``"30m"``) while IBKR spells half an hour ``"30min"`` (its ``m`` is *month*),
so every bar crossing that boundary goes through :func:`to_ibkr_bar`.
"""

from __future__ import annotations

import re
from typing import Final

#: Canonical token for the stored candle granularity. ``"30min"`` is accepted on
#: input (see :func:`canonical_bar`) and never emitted.
NATIVE_BAR: Final[str] = "30m"

#: Minutes per unit suffix. ``M`` is deliberately absent: pandas reads it as
#: month-end, so accepting it as minutes would silently mis-size a request.
_UNIT_MINUTES: Final[dict[str, int]] = {
    "m": 1,
    "min": 1,
    "h": 60,
    "d": 1440,
    "D": 1440,
    "w": 10080,
    "W": 10080,
}

_BAR_RE: Final[re.Pattern[str]] = re.compile(r"^(\d+)(min|m|h|d|D|w|W)$")

#: Largest unit first: the canonical spelling prefers the coarsest unit that
#: divides the span evenly (``90`` minutes stays ``"90m"``, ``60`` becomes ``"1h"``).
_CANONICAL_UNITS: Final[tuple[tuple[int, str], ...]] = (
    (10080, "w"),
    (1440, "d"),
    (60, "h"),
)


class CandleBarError(ValueError):
    """A bar size the caller cannot have: unparseable, or not servable."""


def bar_minutes(bar: str) -> int | None:
    """Minutes one *bar* spans, or ``None`` when the token is not a bar size."""
    match = _BAR_RE.match(bar.strip())
    if match is None:
        return None
    count = int(match.group(1))
    if count <= 0:
        return None
    return count * _UNIT_MINUTES[match.group(2)]


def canonical_bar(bar: str) -> str | None:
    """The canonical spelling of *bar*, or ``None`` when it is not a bar size."""
    minutes = bar_minutes(bar)
    if minutes is None:
        return None
    for unit_minutes, suffix in _CANONICAL_UNITS:
        if minutes % unit_minutes == 0:
            return f"{minutes // unit_minutes}{suffix}"
    return f"{minutes}m"


def _native_minutes() -> int:
    """Minutes in ``NATIVE_BAR``; asserted so the constant cannot go unparseable."""
    minutes = bar_minutes(NATIVE_BAR)
    assert minutes is not None, f"NATIVE_BAR must parse: {NATIVE_BAR!r}"
    return minutes


def is_native(bar: str) -> bool:
    """True when *bar* is the stored granularity — served with no resampling."""
    return bar_minutes(bar) == _native_minutes()


def needs_resample(bar: str) -> bool:
    """True when *bar* is coarser than the stored granularity."""
    minutes = bar_minutes(bar)
    return minutes is not None and minutes > _native_minutes()


def is_finer_than_native(bar: str) -> bool:
    """True when *bar* is finer than the stored granularity — not servable."""
    minutes = bar_minutes(bar)
    return minutes is not None and minutes < _native_minutes()


def to_ibkr_bar(bar: str) -> str:
    """IBKR's spelling of *bar*.

    IBKR's minute unit is ``"min"`` because its ``m`` means month, so half an
    hour must be sent as ``"30min"`` or the gateway returns monthly bars.
    Raises :class:`CandleBarError` on a token that is not a bar size.
    """
    canonical = canonical_bar(bar)
    if canonical is None:
        raise CandleBarError(f"Unparseable bar size: {bar!r}")
    minutes = bar_minutes(bar)
    assert minutes is not None, bar
    if canonical.endswith("m"):
        return f"{minutes}min"
    return canonical
