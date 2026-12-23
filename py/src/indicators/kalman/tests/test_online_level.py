from __future__ import annotations

import numpy as np
import pandas as pd

from src.indicators.kalman.pure import run_filter
from src.indicators.kalman.strategy import (
    _Z_VAR_ALPHA,
    OnlineLevel,
    OnlineLevelResult,
)
from src.indicators.kalman.types import KalmanConfig, OnlineLevelConfig

# The shipped strategy settings (kalman_mr_regime_dsl's strategy_params).
Q, R = 1e-4, 1e-3
WARMUP = 150


def _replay(
    prices: list[float], config: OnlineLevelConfig | None = None
) -> list[float]:
    f = OnlineLevel(config=config)
    out: list[float] = []
    for p in prices:
        r = f.observe(p)
        out.append(r.z_stat if r.z_stat is not None else 0.0)
    return out


def _random_walk(n: int = 1500, vol: float = 0.01, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.exp(np.cumsum(rng.standard_normal(n) * vol))


def _replay_results(
    prices: list[float], config: OnlineLevelConfig | None = None
) -> list[OnlineLevelResult]:
    f = OnlineLevel(config=config)
    return [f.observe(p) for p in prices]


def _mean_abs(values: list[float | None]) -> float:
    present = [abs(v) for v in values if v is not None]
    assert present
    return float(np.mean(present))


def test_matches_batch_run_filter():
    price = _random_walk(500, vol=0.015)
    s = pd.Series(price)

    bres = run_filter(
        s, KalmanConfig(process_noise=Q, measurement_noise=R, adaptive=False)
    )

    f = OnlineLevel(
        OnlineLevelConfig(process_noise=Q, measurement_noise=R, warmup_bars=WARMUP)
    )
    online_resid = []
    for p in price:
        r = f.observe(float(p))
        assert r.residual is not None
        online_resid.append(r.residual)

    np.testing.assert_allclose(
        np.array(online_resid), bres.residuals.values, rtol=0, atol=1e-9
    )


def test_z_stat_is_scale_free_on_a_random_walk():
    log_path = np.cumsum(np.random.default_rng(11).standard_normal(1500) * 0.01)

    sds = {}
    for level in (5.0, 150.0):  # ~$148 vs ~$3.3e65 — absurd gap on purpose
        z = np.abs(np.array(_replay(list(np.exp(log_path + level)))[WARMUP:]))
        sds[level] = float(z.std())
        assert 0.5 < sds[level] < 5.0, f"|z| sd at level {level}: {sds[level]}"

    # Scale-free: the price level must not move the signal's scale at all.
    assert abs(sds[5.0] - sds[150.0]) < 0.05


def test_fires_on_sustained_overshoot():
    n = 300
    rng = np.random.default_rng(3)
    base = 100 + rng.standard_normal(n).cumsum() * 0.08
    price = list(base)
    # Last 30 bars jump +1.5% and hold — a genuine overextension the level
    # filter (low q) cannot immediately absorb.
    for i in range(max(0, n - 30), n):
        price[i] = price[i - 1] * 1.015
    z = _replay(
        price,
        OnlineLevelConfig(process_noise=1e-5, measurement_noise=1e-2),
    )
    # The ramp is the last 30 bars; z spikes at its first bar then decays as the
    # self-standardising scale catches up.
    assert max(z[-35:]) > 3.0, f"no positive overshoot z: {z[-35:]}"


def test_quiet_on_a_pure_random_walk():
    z = _replay(list(_random_walk(300, vol=0.006, seed=5)))
    tail = np.array(z[-100:])
    assert abs(float(tail.mean())) < 1.0, f"biased z: {tail.mean()}"
    assert float(np.abs(tail).max()) < 5.0, f"runaway z: {tail}"


def test_deterministic():
    price = list(_random_walk(300, vol=0.01, seed=99))
    assert _replay(price, OnlineLevelConfig(process_noise=Q)) == _replay(
        price, OnlineLevelConfig(process_noise=Q)
    )


def test_drift_free_stays_flat_on_a_ramp():
    ramp = [100.0 * float(np.exp(0.01 * i)) for i in range(300)]
    drift = _replay_results(ramp, OnlineLevelConfig(drift=True))
    free = _replay_results(ramp, OnlineLevelConfig(drift=False))

    assert all(r.velocity == 0.0 for r in free)
    assert drift[-1].velocity is not None and drift[-1].velocity > 0.005
    assert _mean_abs([r.residual for r in free[200:]]) > 0.01
    assert _mean_abs([r.residual for r in drift[200:]]) < 1e-3
    assert _mean_abs([r.z_stat for r in free[200:]]) > 0.5
    assert _mean_abs([r.z_stat for r in drift[200:]]) < 0.1


def test_drift_free_quiet_on_flat_price():
    results = _replay_results([100.0] * 200, OnlineLevelConfig(drift=False))
    assert all(r.velocity == 0.0 for r in results)
    assert _mean_abs([r.z_stat for r in results[WARMUP:]]) < 1e-9


def test_sigma_alpha_sets_residual_scale_ewma():
    price = list(_random_walk(400, vol=0.01, seed=7))
    default = _replay_results(price, OnlineLevelConfig(drift=False))
    explicit = _replay_results(
        price, OnlineLevelConfig(drift=False, sigma_alpha=_Z_VAR_ALPHA)
    )
    slow = _replay_results(
        price, OnlineLevelConfig(drift=False, sigma_alpha=_Z_VAR_ALPHA / 10.0)
    )

    assert [r.z_stat for r in default] == [r.z_stat for r in explicit]
    assert [r.z_stat for r in default] != [r.z_stat for r in slow]
    assert [r.sigma for r in default] != [r.sigma for r in slow]
