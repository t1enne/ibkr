"""Shared signal-IC primitives: rank-IC math and intent-panel builder.

No CLI, no runner. Definitions
------------------------------
- **Score**: signed position intent per symbol (long ``+1``, short ``-1``,
  flat ``0``) carried forward on the symbol's own base bars.
- **Forward return**: ``close[t + h] / close[t] - 1`` per symbol on its own
  finite base bars, aligned to the union grid by ``ffill``.
- **Per-bar IC**: cross-sectional Spearman across symbols; a bar needs at
  least three symbols with finite values and non-zero score variance, else it
  is dropped. A panel with fewer than three symbol columns falls back to one
  pooled Spearman over all finite ``(score, fwd)`` pairs.
- **Sample window**: the explicit run trading window only; warmup bars are
  excluded.
- **Timing**: score at bar ``t`` comes from bar-``t`` signals (no leakage);
  the forward return is ``close[t] -> close[t + h]`` while default fills land
  at the next bar's open, so IC measures signal quality, not executable PnL.
"""

from src.bt.ic.format import ic_cells, ic_dict
from src.bt.ic.panel import (
    IntentCollector,
    IntentScope,
    ic_from_panels,
    intent_panels,
)
from src.bt.ic.stats import forward_returns, ic_summary, rank_ic
from src.bt.ic.types import IcSummary

__all__ = [
    "IcSummary",
    "IntentCollector",
    "IntentScope",
    "forward_returns",
    "ic_cells",
    "ic_dict",
    "ic_from_panels",
    "ic_summary",
    "intent_panels",
    "rank_ic",
]
