"""Climax/absorption reversal on commodity ETFs -- long and short mean reversion.

Archetype: MEAN REVERSION. A wide, high-volume bar that closes in its bottom
quartile while sweeping a prior swing low (mirror: top quartile at a prior swing
high) is treated as capitulation / absorbed supply, not conviction: the extreme
is faded back toward the EMA (accepted value), never chased as a breakout.

Mechanism, per bar:
1. CLIMAX TRIGGER. Bar volume and bar range are each percentile-ranked against
   the prior ``lookback`` bars ONLY (current bar excluded from the reference
   window). Volume rank >= ``vol_pct_min`` and range rank >= ``range_pct_min``
   arm the bar; the close must sit in the bottom/top quartile of the bar range,
   the bar must sweep the prior swing low/high of the same ``lookback`` window,
   and the close must be on the discount/premium side of the EMA (so the
   reversion target lies in the fade direction). Both directions, one lot.
2. DYNAMIC SIZE (score -> size). Position size is continuous, not a fixed size
   behind a binary filter:
   ``size = base_size * vol_rank * range_rank * clamp(|close - ema| / (2*ATR), 0, 1)``.
   Higher volume, wider range and a larger mispricing from value all amplify
   the bet; the score can never exceed 1, so ``base_size`` caps it.
3. EXIT. Hard ATR bracket (``sl_atr`` ATRs from the signal close, absolute
   price), value-normalization exit (close reaches the EMA from the fade side),
   and a time stop (``max_hold_bars`` bars held). No take-profit bracket: the
   EMA itself is the target and is dynamic.

Entry fills at the NEXT bar's open (``fill_next_bar``); the climax bar's own
close/high/low are used only to shape the signal on that completed bar, never
to fill. All reads are cursor-truncated SeriesViews (no lookahead). There is no
VIX gate: commodity ETFs are not equity-beta, and a VIX threshold here would be
a fitted knob without a mechanism.

State lives in ``ctx.shared`` via ``@strategy(stateful=True)``, minted fresh
per run/window, so there is no cross-window bleed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.types import CloseSpec, OrderSpec, StrategyParams

STRATEGY_TYPE = "climax_absorption_mr_dsl"

# Structural constants (not fitted degrees of freedom worth sweeping).
_QUARTILE = 0.25  # climax close must sit in the bottom/top 25% of its range
_ATR_LEN = 14  # ATR period for the stop and the distance normalization
_DIST_FULL_ATR = 2.0  # distance-from-value (ATR units) at which size saturates
_HOLD_KEY = "climax_hold_bars"  # ctx.shared key: sym -> bars held

Side = Literal["long", "short"]


@dataclass(frozen=True)
class Params(StrategyParams):
    """The fitted knobs; everything else in this module is structural."""

    lookback: int = 100  # prior bars for volume/range percentiles and swing
    vol_pct_min: float = 0.90  # climax volume percentile arm threshold
    range_pct_min: float = 0.75  # climax range percentile arm threshold
    ema_len: int = 20  # accepted-value EMA (reversion target & side filter)
    sl_atr: float = 2.0  # hard stop distance in ATRs from the signal close
    max_hold_bars: int = 24  # time stop, bars held before closing
    base_size: float = 0.25  # cap on equity fraction at score == 1.0


@dataclass(frozen=True)
class _Signal:
    """A climax-absorption candidate with its score and stop level."""

    side: Side
    score: float
    sl: float


def _climax_signal(ctx: StrategyContext, params: Params, sym: str) -> _Signal | None:
    """Return this bar's climax-fade signal for ``sym``, or ``None``."""
    assert params.lookback > 0, "lookback must be positive"
    assert 0.0 <= params.vol_pct_min < 1.0, "vol_pct_min must be in [0, 1)"
    assert 0.0 <= params.range_pct_min < 1.0, "range_pct_min must be in [0, 1)"
    assert params.ema_len > 0, "ema_len must be positive"
    bars = ctx.ohlcv(sym)
    if len(bars.close) < params.lookback + 1:
        return None
    closes = bars.close.tail(params.lookback + 1).copy()
    highs = bars.high.tail(params.lookback + 1).copy()
    lows = bars.low.tail(params.lookback + 1).copy()
    volumes = bars.volume.tail(params.lookback + 1).copy()
    cur_close = closes[-1]
    cur_high = highs[-1]
    cur_low = lows[-1]
    cur_vol = volumes[-1]
    cur_range = cur_high - cur_low
    if not (np.isfinite(cur_close) and np.isfinite(cur_range) and cur_range > 0.0):
        return None
    atr = ctx.ta.atr(sym, _ATR_LEN)[-1]
    ema = ctx.ta.ema(sym, params.ema_len)[-1]
    if not (np.isfinite(atr) and np.isfinite(ema) and atr > 0.0):
        return None
    prior_ranges = highs[:-1] - lows[:-1]
    vol_rank = float(np.mean(volumes[:-1] < cur_vol))
    range_rank = float(np.mean(prior_ranges < cur_range))
    if vol_rank < params.vol_pct_min or range_rank < params.range_pct_min:
        return None
    close_pos = (cur_close - cur_low) / cur_range
    prior_low = float(lows[:-1].min())
    prior_high = float(highs[:-1].max())
    if cur_close < ema and close_pos <= _QUARTILE and cur_low <= prior_low:
        side: Side = "long"
        sl = cur_close - params.sl_atr * atr
    elif cur_close > ema and close_pos >= 1.0 - _QUARTILE and cur_high >= prior_high:
        side = "short"
        sl = cur_close + params.sl_atr * atr
    else:
        return None
    dist_score = min(abs(cur_close - ema) / (_DIST_FULL_ATR * atr), 1.0)
    score = vol_rank * range_rank * dist_score
    assert 0.0 <= score <= 1.0, f"climax score out of range: {score}"
    if score <= 0.0:
        return None
    assert params.sl_atr > 0.0, "sl_atr must be positive"
    if side == "long":
        assert sl < cur_close, "long stop must sit below the signal close"
    else:
        assert sl > cur_close, "short stop must sit above the signal close"
    return _Signal(side=side, score=score, sl=sl)


def _manage_held(ctx: StrategyContext, sym: str, qty: float) -> None:
    """Advance a held lot's exits: normalization or time stop (SL is bracketed)."""
    params: Params = ctx.params
    holds: dict[str, int] = ctx.shared[_HOLD_KEY]
    bars_held = holds.get(sym, 0) + 1
    holds[sym] = bars_held
    ema = ctx.ta.ema(sym, params.ema_len)[-1]
    close = ctx.price(sym)
    if not (np.isfinite(ema) and np.isfinite(close)):
        return
    if qty > 0.0:
        if close >= ema:
            ctx.close(sym, CloseSpec(reason="normalize"))
        elif bars_held >= params.max_hold_bars:
            ctx.close(sym, CloseSpec(reason="time"))
    else:
        if close <= ema:
            ctx.close(sym, CloseSpec(reason="normalize"))
        elif bars_held >= params.max_hold_bars:
            ctx.close(sym, CloseSpec(reason="time"))


@strategy(stateful=True)
def on_candle(ctx: StrategyContext) -> None:
    """Fade climax bars back toward the EMA; manage held exits first."""
    if ctx.phase == "warmup":
        return
    params: Params = ctx.params
    assert params.base_size > 0.0, "base_size must be positive"
    assert params.max_hold_bars > 0, "max_hold_bars must be positive"
    holds: dict[str, int] = ctx.shared.setdefault(_HOLD_KEY, {})
    for sym in ctx.symbols:
        qty = ctx.quantity(sym)
        if qty != 0.0:
            _manage_held(ctx, sym, qty)
            continue
        holds.pop(sym, None)
        sig = _climax_signal(ctx, params, sym)
        if sig is None:
            continue
        size = params.base_size * sig.score
        assert 0.0 < size <= params.base_size, f"size out of range: {size}"
        reason = f"climax_{sig.side} score={sig.score:.2f}"
        if sig.side == "long":
            ctx.long(sym, OrderSpec(size=size, sl=sig.sl, reason=reason))
        else:
            ctx.short(sym, OrderSpec(size=size, sl=sig.sl, reason=reason))
        holds[sym] = 0
