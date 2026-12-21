from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class HmmConfig:
    """Configuration for the batch HMM regime detector."""

    n_regimes: int = 3
    vol_window: int = 20
    momentum_window: int = 10
    min_train_size: int = 252
    update_interval: int = 50
    random_state: int = 42
    bars_per_year: int = 252


@dataclass(frozen=True)
class HmmOnlineConfig:
    """Configuration for the online HMM regime detector."""

    n_regimes: int = 3
    window_size: int = 500
    vol_window: int = 20
    momentum_window: int = 10
    retrain_interval: int = 50
    random_state: int = 42
    bars_per_year: int = 252
    fit_once: bool = False


@dataclass(frozen=True)
class ForecastMoments:
    """Mean and variance forecast series over a planning horizon."""

    means: np.ndarray
    variances: np.ndarray


@dataclass(frozen=True)
class AllocationPolicy:
    """Mean-variance risk aversion and trading-penalty band width."""

    risk_aversion: float
    rho: float = 0.0


@dataclass
class RegimeStats:
    n_regimes: int
    mean_return: dict[int, float] = field(default_factory=dict)
    volatility: dict[int, float] = field(default_factory=dict)
    frequency: dict[int, float] = field(default_factory=dict)
