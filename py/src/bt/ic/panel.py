"""Intent-panel builder: observed strategy signals -> per-symbol IC inputs.

Definitions
-----------
- **Score**: the signed position intent carried forward per symbol — ``+1``
  long, ``-1`` short, ``0`` flat. Same-side ``rebalance`` keeps the incumbent
  sign; ``stop_update`` is ignored. Each symbol's score is a step function
  sampled on its own base-bar timestamps from the feed.
- **Forward return**: ``close[t + h] / close[t] - 1`` computed per symbol on
  that symbol's own finite base bars (horizon ``h`` of its own bars), then
  aligned to the union grid by ``ffill``.
- **Per-bar IC**: cross-sectional Spearman rank correlation across symbols on
  each base bar. A bar needs at least three symbols with finite values in both
  score and forward return and non-zero score variance; otherwise the bar is
  dropped. A panel with fewer than three symbol columns falls back to one
  pooled Spearman over all finite ``(score, fwd)`` pairs.
- **Sample window**: only the explicit ``IntentScope`` trading window is
  sampled; warmup bars are excluded.
- **Timing convention**: the score at bar ``t`` comes from signals emitted
  during bar ``t`` (visible at ``t``, no future leakage); the forward return is
  ``close[t] -> close[t + h]`` whereas the engine's default fills at the NEXT
  bar's open, so this IC measures signal quality, not executable PnL.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.bt.ic.stats import forward_returns, ic_summary, rank_ic
from src.bt.ic.types import IcSummary
from src.bt.state import ActionType, TradeSignal


@dataclass(frozen=True)
class IntentScope:
    """Symbols plus the exact inclusive trading window a panel samples."""

    symbols: tuple[str, ...]
    trading_start: pd.Timestamp
    trading_end: pd.Timestamp


class IntentCollector:
    """Engine ``signal_observer`` sink: records every observed signal in order."""

    def __init__(self) -> None:
        self._signals: list[TradeSignal] = []

    def on_signal(self, sig: TradeSignal) -> None:
        """Observer target — record one freshly-generated signal."""
        self._signals.append(sig)

    def signals(self) -> tuple[TradeSignal, ...]:
        """All recorded signals in emission order."""
        return tuple(self._signals)


def _score_events(
    signals: tuple[TradeSignal, ...], scope: IntentScope
) -> dict[str, list[tuple[pd.Timestamp, float]]]:
    """Per-symbol step-function events inside the scope's trading window."""
    side: dict[str, float] = {}
    events: dict[str, list[tuple[pd.Timestamp, float]]] = {}
    for sig in signals:
        if not (scope.trading_start <= sig.timestamp <= scope.trading_end):
            continue
        prior = side.get(sig.symbol, 0.0)
        if sig.action is ActionType.stop_update:
            continue
        if sig.action is ActionType.rebalance:
            score = prior
        elif sig.action is ActionType.long:
            score = 1.0
        elif sig.action is ActionType.short:
            score = -1.0
        else:
            score = 0.0  # close and any unknown exit
        side[sig.symbol] = score
        events.setdefault(sig.symbol, []).append((sig.timestamp, score))
    return events


def _step_series(
    events: list[tuple[pd.Timestamp, float]], index: pd.DatetimeIndex
) -> np.ndarray:
    """Sample a chronological step function on ``index``, flat 0 before first."""
    out = np.zeros(len(index), dtype=float)
    if not events or len(index) == 0:
        return out
    ordered = sorted(events, key=lambda pair: pair[0])
    ts = (
        pd.DatetimeIndex([pair[0] for pair in ordered])
        .to_numpy(dtype="datetime64[ns]")
        .astype("int64")
    )
    vals = np.asarray([pair[1] for pair in ordered], dtype=float)
    idx_ns = index.to_numpy(dtype="datetime64[ns]").astype("int64")
    pos = np.searchsorted(ts, idx_ns, side="right") - 1
    hit = pos >= 0
    out[hit] = vals[pos[hit]]
    return out


def intent_panels(
    data: pd.DataFrame, scope: IntentScope, signals: tuple[TradeSignal, ...]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build (score, close) wide base-bar panels inside the explicit window.

    ``scope`` must carry the exact trading window the engine ran; the panel
    never infers bounds from a config that ``run_window`` may have replaced.
    """
    events = _score_events(signals, scope)
    scores: dict[str, pd.Series] = {}
    closes: dict[str, pd.Series] = {}
    for sym in scope.symbols:
        try:
            close = data.xs(sym, axis=1)["close"]
        except KeyError:
            continue
        own = close.dropna().loc[scope.trading_start : scope.trading_end]
        scores[sym] = pd.Series(
            _step_series(events.get(sym, []), own.index), index=own.index
        )
        closes[sym] = own
    score_panel = pd.DataFrame(scores)
    close_panel = pd.DataFrame(closes)
    union = close_panel.index.union(score_panel.index)
    score_panel = score_panel.reindex(union).ffill().fillna(0.0)
    return score_panel, close_panel.reindex(union)


def ic_from_panels(score: pd.DataFrame, close: pd.DataFrame, horizon: int) -> IcSummary:
    """Aggregate rank IC of a score panel against forward base-bar returns."""
    return ic_summary(rank_ic(score, forward_returns(close, horizon)))


__all__ = ["IntentCollector", "IntentScope", "ic_from_panels", "intent_panels"]
