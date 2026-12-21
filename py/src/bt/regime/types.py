"""Protocol and types for pluggable regime detection.

Two separate concepts:

  TrendRegime  — market direction (BULL/BEAR/RANGE)
  VolRegime    — volatility level (LOW_VOL/MED_VOL/HIGH_VOL)

Detectors implement RegimeDetector: (prices) -> pd.Series[int].
The mapping from int to label depends on which concept the detector models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import pandas as pd

# ---------------------------------------------------------------------------
# Trend regime (directional)
# ---------------------------------------------------------------------------

TrendRegime = Literal["BULL", "BEAR", "RANGE"]

TREND_INT_TO_LABEL: dict[int, TrendRegime] = {
    0: "RANGE",
    1: "BULL",
    2: "BEAR",
}

TREND_LABEL_TO_INT: dict[TrendRegime, int] = {
    "RANGE": 0,
    "BULL": 1,
    "BEAR": 2,
}


# ---------------------------------------------------------------------------
# Volatility regime
# ---------------------------------------------------------------------------

VolRegime = Literal["LOW_VOL", "MED_VOL", "HIGH_VOL"]

VOL_INT_TO_LABEL: dict[int, VolRegime] = {
    0: "LOW_VOL",
    1: "MED_VOL",
    2: "HIGH_VOL",
}

VOL_LABEL_TO_INT: dict[VolRegime, int] = {
    "LOW_VOL": 0,
    "MED_VOL": 1,
    "HIGH_VOL": 2,
}


class RegimeDetector(Protocol):
    """Pluggable regime detector.

    Takes a DataFrame of prices (multi-symbol candles, columns = "close"/etc.)
    and returns a Series of integer regime labels per timestamp.

    Interpretation depends on the detector implementation:
      - Trend detectors: 0=RANGE, 1=BULL, 2=BEAR
      - Vol detectors:   0=LOW_VOL, 1=MED_VOL, 2=HIGH_VOL
    """

    def __call__(self, prices: pd.DataFrame) -> pd.Series: ...


# ---------------------------------------------------------------------------
# Detector / gate knob sets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SmaDetectorConfig:
    """Knobs for ``create_sma_detector``: fast/slow cross plus flatness band."""

    price_col: str = "close"
    fast_window: int = 50
    slow_window: int = 200
    range_threshold_pct: float = 0.005


@dataclass(frozen=True)
class VolatilityDetectorConfig:
    """Knobs for ``create_volatility_detector``: vol percentiles plus direction."""

    price_col: str = "close"
    vol_window: int = 20
    low_vol_pctile: float = 0.25
    high_vol_pctile: float = 0.75
    direction_window: int = 50


@dataclass(frozen=True)
class HmmVolDetectorConfig:
    """Knobs for ``create_hmm_vol_detector``: HMM features and refit cadence."""

    price_col: str = "close"
    n_regimes: int = 3
    vol_window: int = 20
    momentum_window: int = 10
    min_train_size: int = 252
    retrain_interval: int = 50


@dataclass(frozen=True)
class SmaTrendSpec:
    """Knobs for ``sma_trend``: SMA lengths, timeframe and range band."""

    fast: int = 50
    slow: int = 200
    bar: str = "1d"
    range_threshold_pct: float = 0.005


@dataclass(frozen=True)
class AboveSmaSpec:
    """Knobs for ``above_sma``: SMA window and candle timeframe."""

    window: int
    bar: str = "1d"


@dataclass(frozen=True)
class WeeklySmaSpec:
    """Knobs for ``weekly_above_sma``: window, timeframe, return gate and cache.

    ``cache`` is caller-owned (hand the strategy's ``GLOBAL`` dict) so the
    strategy keeps control of lifetime and reset.
    """

    window: int = 50
    bar: str = "1d"
    min_weekly_return: float = -99.0
    cache: dict | None = None
