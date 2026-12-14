"""Position-sizing layer: pure, config-driven share-quantity computation."""

from src.bt.size.pure import (
    SizingMode,
    SizingParams,
    compute_qty,
    equity_of,
    risk_sized_qty,
    sized_signal,
)

__all__ = [
    "SizingParams",
    "compute_qty",
    "risk_sized_qty",
    "equity_of",
    "sized_signal",
    "SizingMode",
]
