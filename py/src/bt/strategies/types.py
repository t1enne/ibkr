"""Typed strategy parameter dataclasses.

Each strategy defines a frozen dataclass with its parameters and defaults.
The engine instantiates these once from StrategyConfig.strategy_params dict,
and strategies receive a typed instance instead of a raw dict.

Usage in a strategy module:
    from dataclasses import dataclass
    from src.bt.strategies.types import StrategyParams

    @dataclass(frozen=True)
    class Params(StrategyParams):
        fast: int = 9
        slow: int = 14
        vol_window: int = 20

    def on_candle(state, candle, params: Params) -> list[TradeSignal]:
        ema_fast = ta.ema(closes, params.fast)  # typed, no .get()
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, Self, TypeVar, cast

import pandas as pd

if TYPE_CHECKING:
    from src.bt.strategies.fundamentals_context import Fundamentals
    from src.bt.strategies.macro_context import Macro
    from src.bt.strategies.ta_context import TaContext

#: Surface/repair tag convention shared with the live layer. A two-leg surface
#: tags BOTH legs ``surface:<a>/<b>`` so a half-open open is visible in a cycle
#: report; a heal emission tags the missing leg ``repair:<held_sym>`` so the
#: live bridge sizes it from the held lot and treats it as fresh.
SURFACE_TAG_PREFIX = "surface:"
REPAIR_TAG_PREFIX = "repair:"

T = TypeVar("T", bound="StrategyParams")


@dataclass(frozen=True)
class StrategyParams:
    """Base class for typed strategy parameters.

    Provides from_dict() that extracts only declared fields,
    ignoring extras. Subclass with your strategy's parameters.

    Example:
        @dataclass(frozen=True)
        class Params(StrategyParams):
            fast: int = 9
            slow: int = 14
            vol_window: int = 20
            vol_multiplier: float = 1.5
    """

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        """Extract declared fields from a raw dict, filling defaults for missing keys.

        Extra keys in the dict (e.g., engine-injected 'symbols', 'rolling_window_size')
        are ignored — they're available via StrategyConfig directly.
        """
        field_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in d.items() if k in field_names}
        return cls(**filtered)


# ---------------------------------------------------------------------------
# Plot spec — declarative, JSON-safe chart description a DSL module's optional
# module-level ``plot(ctx, params) -> PlotSpec`` returns. ``output.py`` splices
# it under each symbol/frame; the dashboard renders it. No plotly in here.
# ---------------------------------------------------------------------------

PlotStyle = Literal["line", "dots", "band", "histogram"]
MarkerKind = Literal["pivot_low", "pivot_high", "div_long", "div_short", "signal"]

# A sparse series is ``((ms_epoch, value), ...)`` — a tuple, not a list, so a
# PlotSpec stays hashable/frozen and serializes without a custom encoder.
SparseSeries = tuple[tuple[int, float], ...]


def ms(ts: pd.Timestamp | datetime | int) -> int:
    """Epoch milliseconds for ``ts`` (``int`` passes through).

    Milliseconds to match the candle DB's ``timestamp`` unit; an int is assumed
    to already be ms epoch.
    """
    if isinstance(ts, int):
        return ts
    return int(pd.Timestamp(ts).value // 1_000_000)


def sparse(s: pd.Series) -> SparseSeries:
    """``Series`` -> ``((ms_epoch, value), ...)`` with NaN rows dropped.

    NaN is dropped (not zero-filled) so a chart shows a genuine gap rather than
    a plotted spike to zero at the warmup head.
    """
    out: list[tuple[int, float]] = []
    for ts, val in s.items():
        fval = float(val)
        if not math.isnan(fval):
            out.append((ms(cast("pd.Timestamp", ts)), fval))
    return tuple(out)


@dataclass(frozen=True)
class Overlay:
    """A line/dots series drawn on the price pane (or a named sub-pane)."""

    series: SparseSeries
    name: str
    style: PlotStyle = "line"
    panel: str = "price"


@dataclass(frozen=True)
class Panel:
    """A sub-row series under the price pane (e.g. an oscillator).

    ``hlines`` draws horizontal reference levels (MFI 20/80) on the same row.
    """

    series: SparseSeries
    name: str
    hlines: tuple[float, ...] = ()


@dataclass(frozen=True)
class Marker:
    """A single point glyph on the price pane (pivot / divergence / signal).

    No ``symbol`` field: ``plot(ctx, params)`` is called once per symbol and the
    payload nests the spec under that symbol's frame.
    """

    ts: int
    price: float
    kind: MarkerKind


@dataclass(frozen=True)
class Leg:
    """A divergence leg: the line joining the two pivots of an accepted pair.

    A ``Marker`` is one point; a leg is four numbers, so it needs its own type.
    """

    a_ts: int
    a_price: float
    b_ts: int
    b_price: float
    kind: Literal["div_long", "div_short"]


@dataclass(frozen=True)
class Profile:
    """A volume profile anchored at one bar: horizontal price/volume bins.

    ``bins`` are ``((bin_mid_price, volume), ...)`` pairs and ``poc`` is the
    price of the max-volume bin, so a profile cannot be reduced to the
    time-series a ``Marker``/``Overlay`` carries. ``kind`` colours it.
    """

    ts: int
    bins: tuple[tuple[float, float], ...]
    poc: float
    kind: Literal["long", "short"]


@dataclass(frozen=True)
class PlotSpec:
    """Declarative chart description returned by a module-level ``plot``.

    Serialized verbatim with ``dataclasses.asdict`` into the plot payload, so
    every field must be a JSON-native scalar/tuple.
    """

    overlays: tuple[Overlay, ...] = ()
    panels: tuple[Panel, ...] = ()
    markers: tuple[Marker, ...] = ()
    legs: tuple[Leg, ...] = ()
    profiles: tuple[Profile, ...] = ()


# ---------------------------------------------------------------------------
# DSL contracts — frozen payloads exchanged between the engine, the strategy
# context and the strategy modules. None of these is a strategy JSON field:
# ``Params`` (a ``StrategyParams`` subclass) stays the only JSON surface.
# ---------------------------------------------------------------------------

#: Headroom a :meth:`StrategyContext.resize` BUY leaves inside cash. It is not
#: merely a spread haircut: the qty is computed at the DECISION bar's close and
#: the fill lands at the NEXT OPEN, so the dollar cost of a fully-funded order is
#: ``cash * (1 - reserve) * (1 + gap)``. 1% therefore rejects on any overnight gap
#: above 1% -- measured on SPY daily, three entries at +1.10%, +1.11% and +1.83%
#: were dropped for exactly that. 2% covers the largest gap seen on that feed
#: with margin, and costs at most 2% of the entry weight (a capped fill lands
#: UNDER the requested weight, never over).
RESIZE_CASH_RESERVE = 0.02


@dataclass(frozen=True)
class DslEnv:
    """Everything a ``StrategyContext`` reads beyond the bar it was built for.

    ``params`` is the strategy module's typed ``Params`` instance (``Any``
    because the engine resolves it to whichever dataclass the module declares).
    ``fundamentals``/``macro`` are ``None`` when the run attached no such store,
    so ``ctx.fundamentals``/``ctx.macro`` can fail loud instead of serving an
    empty one.
    """

    # Any: strategy module's typed ``Params`` instance, or a raw dict when untyped.
    params: Any
    ta: TaContext
    symbols: tuple[str, ...]
    interval: str
    fundamentals: Fundamentals | None = None
    macro: Macro | None = None


@dataclass(frozen=True)
class OrderSpec:
    """Payload of ``ctx.long``/``ctx.short``: one fresh lot's size and levels.

    ``size`` is a 0..1 fraction of the ``size_mode`` capital base; ``None`` emits
    ``qty=0`` so the engine's shared sizing layer computes the share count.
    ``sl``/``tp`` are ABSOLUTE prices (the ``set_stops`` convention), never
    fractions. ``reason=None`` maps to the action's own name (``"long"`` /
    ``"short"``) at emit time -- the leg default.
    """

    size: float | None = None
    sl: float | None = None
    tp: float | None = None
    tag: str = ""
    reason: Any = None
    size_mode: Literal["capital", "equity"] = "equity"


@dataclass(frozen=True)
class CloseSpec:
    """Payload of ``ctx.close``: the exit reason and an optional intra-bar guard.

    ``guard_price`` models an intra-bar stop trigger: the engine fills at the
    adverse worse-of ``(guard, next_open)`` instead of naively at next open.
    """

    reason: Any = "close"
    guard_price: float | None = None


@dataclass(frozen=True)
class PartialCloseSpec:
    """Payload of ``ctx.partial_close``: the shed fraction and the lot target.

    ``qty`` is a fraction ``(0, 1]`` of the target lot's current quantity. ``lot``
    targets by ``position_id``; ``tag`` targets by the ``ctx.long(..., tag=...)``
    label; for neither, the newest lot is used.
    """

    qty: float
    lot: str = ""
    tag: str = ""
    reason: str = "partial close"


@dataclass(frozen=True)
class ResizeSpec:
    """Payload of ``ctx.resize``: the target weight and its cash headroom.

    ``size`` is the NET LONG target as a 0..1 fraction of live MTM equity;
    ``cash_reserve`` bounds a BUY so the fill cannot overspend cash.
    """

    size: float
    cash_reserve: float = RESIZE_CASH_RESERVE
    reason: str = "resize"
    tag: str = ""


@dataclass(frozen=True)
class StopSpec:
    """Payload of ``ctx.set_stops``: absolute SL/TP levels for every open lot.

    ``None`` for a leg leaves it unchanged; the portfolio layer ratchets the
    levels (tighten-only, never widen).
    """

    sl: float | None = None
    tp: float | None = None
    reason: Any = "stops"
    tag: str = ""


@dataclass(frozen=True)
class PlotView:
    """What a post-run ``plot(ctx, params)`` call needs: symbol, interval, params."""

    symbol: str
    interval: str
    # Any: strategy's resolved ``Params`` instance, or a raw params dict.
    params: Any = None


@dataclass(frozen=True)
class TaInit:
    """Inputs of ``init_ta``/``TaContext.from_data``: which feeds to prefetch.

    ``htf_feeds`` must be the SAME mapping instance handed to ``candle_generator``
    so HTF feed rows equal the rows the engine accumulates. ``fundamentals``,
    when given, is bound for the ``ctx.fundamentals`` metric accessors.
    """

    symbols: Sequence[str]
    base_interval: str
    htf_feeds: Mapping[str, pd.DataFrame] | None = None
    fundamentals: Fundamentals | None = None


@dataclass(frozen=True)
class RollingSpan:
    """Two rolling widths for a ``TaContext`` accessor (``vwatr_baseline``).

    ``period`` is the inner indicator window and ``window`` the outer plain
    rolling mean applied to it.
    """

    period: int = 14
    window: int = 60
