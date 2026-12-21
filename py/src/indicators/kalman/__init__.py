"""Kalman filter module — price smoothing, trend estimation, pairs trading.

Exports
-------
Univariate filter (batch):
    KalmanConfig, KalmanStats, FilterResult
    run_filter, compute_stats     — from src.indicators.kalman.pure

Pairs-trading filter (batch):
    PairsKalmanConfig, PairsKalmanResult
    run_pairs_kalman              — from src.indicators.kalman.pure

Pairs-trading filter (online / backtest hot path):
    PairsKalmanOnline             — from src.indicators.kalman.online

Strategy-level owner:
    OnlinePairs                   — from src.indicators.kalman.strategy
"""

from __future__ import annotations

from src.indicators.kalman.online import PairsKalmanOnline
from src.indicators.kalman.pure import compute_stats, run_filter, run_pairs_kalman
from src.indicators.kalman.strategy import OnlinePairs, OnlinePairsResult
from src.indicators.kalman.types import (
    FilterResult,
    KalmanConfig,
    KalmanStats,
    OnlineLevelConfig,
    PairsKalmanConfig,
    PairsKalmanResult,
)

__all__ = [
    "FilterResult",
    "KalmanConfig",
    "KalmanStats",
    "OnlineLevelConfig",
    "OnlinePairs",
    "OnlinePairsResult",
    "PairsKalmanConfig",
    "PairsKalmanOnline",
    "PairsKalmanResult",
    "compute_stats",
    "run_filter",
    "run_pairs_kalman",
]
