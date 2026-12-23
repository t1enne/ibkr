from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.indicators.hmm import MarketRegimeHMM
from src.indicators.hmm.types import HmmConfig

VOL_WINDOW = 20
MOMENTUM_WINDOW = 10
MIN_TRAIN_SIZE = 60


def _prices(n: int) -> pd.Series:
    rng = np.random.default_rng(4)
    walk = 100.0 * np.exp(np.cumsum(rng.standard_normal(n) * 0.01))
    return pd.Series(walk, index=pd.date_range("2024-01-01", periods=n, freq="D"))


def test_fit_needs_min_train_size_plus_feature_warmup():
    boundary = MIN_TRAIN_SIZE + max(VOL_WINDOW, MOMENTUM_WINDOW)
    prices = _prices(boundary)
    cfg = HmmConfig(
        n_regimes=3,
        vol_window=VOL_WINDOW,
        momentum_window=MOMENTUM_WINDOW,
        min_train_size=MIN_TRAIN_SIZE,
        random_state=42,
    )

    model = MarketRegimeHMM(cfg).fit(prices)
    assert model.fitted

    with pytest.raises(ValueError):
        MarketRegimeHMM(cfg).fit(prices.iloc[:-1])
