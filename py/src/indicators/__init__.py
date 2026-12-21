"""Indicators — technical analysis, Kalman filters, HMM regime detection, and macro assets."""

from src.indicators.adaptive_entropy import (
    AdaptiveEntropyConfig,
    AdaptiveEntropyResult,
    OnlineAdaptiveEntropy,
    adaptive_entropy,
)
from src.indicators.hmm.hmm import MarketRegimeHMM, create_regime_features
from src.indicators.hmm.strategy import OnlineRegime, OnlineRegimeResult
from src.indicators.hmm.types import RegimeStats
from src.indicators.kalman.online import PairsKalmanOnline
from src.indicators.kalman.pure import compute_stats, run_filter, run_pairs_kalman
from src.indicators.kalman.strategy import OnlinePairs, OnlinePairsResult
from src.indicators.kalman.types import (
    FilterResult,
    KalmanConfig,
    KalmanStats,
    PairsKalmanConfig,
    PairsKalmanResult,
)
from src.indicators.macro import deflated_log_prices, init_macro_indicator
from src.indicators.ta import (
    adx,
    atr,
    bollinger_bands,
    efficiency_ratio,
    ema,
    lsma,
    macd,
    mfi,
    minus_di,
    momentum,
    normalized_slope,
    obv,
    plus_di,
    rsi,
    sma,
    stochastic,
    volatility,
    vwma,
)
from src.indicators.types import MacdParams, OhlcBars, OhlcvBars
from src.indicators.volume_profile import (
    OnlineVolumeProfile,
    OnlineVP,
    VolumeProfile,
    VolumeProfileSnapshot,
    volume_profile,
)

__all__ = [  # noqa: RUF022  # grouped by kind, comments mark sections
    # Shared indicator value types
    "OhlcBars",
    "OhlcvBars",
    "MacdParams",
    # TA
    "ema",
    "sma",
    "rsi",
    "atr",
    "bollinger_bands",
    "macd",
    "stochastic",
    "momentum",
    "volatility",
    "vwma",
    "obv",
    "mfi",
    "lsma",
    "plus_di",
    "minus_di",
    "adx",
    "efficiency_ratio",
    "normalized_slope",
    # Volume Profile
    "volume_profile",
    "VolumeProfile",
    "OnlineVolumeProfile",
    "VolumeProfileSnapshot",
    "OnlineVP",
    # Kalman
    "run_filter",
    "compute_stats",
    "run_pairs_kalman",
    "PairsKalmanOnline",
    "OnlinePairs",
    "OnlinePairsResult",
    "KalmanConfig",
    "KalmanStats",
    "FilterResult",
    "PairsKalmanConfig",
    "PairsKalmanResult",
    # HMM
    "MarketRegimeHMM",
    "RegimeStats",
    "create_regime_features",
    "OnlineRegime",
    "OnlineRegimeResult",
    # Macro assets
    "init_macro_indicator",
    "deflated_log_prices",
    # Adaptive entropy trend
    "adaptive_entropy",
    "OnlineAdaptiveEntropy",
    "AdaptiveEntropyConfig",
    "AdaptiveEntropyResult",
]
