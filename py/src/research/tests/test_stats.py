"""Unit tests for pure research statistics on synthetic panels."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from src.research.stats import (
    bench_regimes,
    catalyst_intraday,
    momentum_sweep,
    regime_stats,
    residual_dispersion,
    residual_returns,
    vol_clustering,
)
from src.research.types import MomentumSpec

DAYS = 400
INDEX = pd.date_range("2020-01-01", periods=DAYS, freq="D")

_MOM_5 = MomentumSpec(lookbacks=(5,), horizons=(5,))
_MOM_21 = MomentumSpec(lookbacks=(21,), horizons=(21,))
_MOM_5_21 = MomentumSpec(lookbacks=(5, 21), horizons=(5, 21))


def _frame(data: dict[str, list[float]]) -> pd.DataFrame:
    return pd.DataFrame(data, index=INDEX)


def _shared_factor(rng: np.random.Generator, n: int = 8) -> pd.DataFrame:
    """Residual columns sharing one strong factor: expect high rho / high PC1."""
    factor = rng.standard_normal(DAYS)
    cols = {
        f"s{k}": (5.0 * factor + rng.standard_normal(DAYS)).tolist() for k in range(n)
    }
    return _frame(cols)


def _white_noise(rng: np.random.Generator, n: int = 8) -> pd.DataFrame:
    return _frame({f"s{k}": rng.standard_normal(DAYS).tolist() for k in range(n)})


def test_dispersion_detects_factor_but_not_white_noise() -> None:
    factor = residual_dispersion(_shared_factor(np.random.default_rng(7)))
    assert factor.mean_pairwise_rho is not None and factor.mean_pairwise_rho > 0.8
    assert factor.pc1_var_share is not None and factor.pc1_var_share > 0.8
    assert factor.effective_n is not None and factor.effective_n < 3.0
    noise = residual_dispersion(_white_noise(np.random.default_rng(3)))
    assert noise.mean_pairwise_rho is not None and abs(noise.mean_pairwise_rho) < 0.2
    assert noise.pc1_var_share is not None and noise.pc1_var_share < 0.4


def test_residual_equal_to_bench_is_zero() -> None:
    """A member whose return exactly equals the benchmark has ~zero residual."""
    rng = np.random.default_rng(5)
    bench = pd.Series(rng.standard_normal(DAYS) * 0.01, index=INDEX)
    ret = _frame({"name": bench.tolist()})
    resid = residual_returns(ret, bench)
    vals = resid["name"].dropna()
    assert len(vals) > 0 and float(vals.abs().mean()) < 1e-2


def test_momentum_positive_trend_detected() -> None:
    """Stable per-name tilt => strong positive cross-sectional forecast."""
    rng = np.random.default_rng(11)
    cols = np.array([0.0, 0.02, 0.04, 0.06])[:, None] + 0.01 * rng.standard_normal(
        (4, DAYS)
    )
    resid = _frame({f"t{k}": cols[k].tolist() for k in range(4)})
    cell = momentum_sweep(resid, resid, _MOM_5)[0]
    assert cell.n_rows >= 30
    assert cell.spearman is not None and cell.spearman > 0.3
    assert cell.net_decile_bps is not None and cell.net_decile_bps > 0


def test_catalyst_up_drift_down_fade() -> None:
    up = _sparse_after(0.30, 0.05)
    down = _sparse_after(-0.30, -0.05)
    result = catalyst_intraday({"UP": up, "DOWN": down}, threshold_sigma=2.5)
    sides = {s.direction: s for s in result.sides}
    assert sides["up"].events > 10
    assert sides["up"].fwd_1h_mean_bps is not None and sides["up"].fwd_1h_mean_bps > 0
    assert sides["down"].events > 10
    assert (
        sides["down"].fwd_1h_mean_bps is not None and sides["down"].fwd_1h_mean_bps < 0
    )


def _sparse_after(spike_val: float, post_val: float) -> pd.Series:
    """Mostly-calm hourly bars with isolated extremes whose next bar is fixed."""
    vals = np.zeros(4000)
    vals[200::200] = spike_val
    vals[201::200] = post_val
    return pd.Series(vals)


def test_vol_clustering_blocky_positive_and_tiny_no_crash() -> None:
    """Blocky vol gives positive AC; a tiny panel returns None without crashing."""
    vol_hi = np.random.default_rng(1).normal(0, 0.05, DAYS // 2)
    vol_lo = np.random.default_rng(2).normal(0, 0.001, DAYS - DAYS // 2)
    resid = _frame({"name": np.concatenate([vol_hi, vol_lo]).tolist()})
    result = vol_clustering(resid)
    assert result.n_members == 1
    assert result.mean_ac1 is not None and result.mean_ac1 > 0.2
    tiny = vol_clustering(pd.DataFrame({"a": [0.0] * 5}, index=INDEX[:5]))
    assert tiny.mean_ac1 is None and tiny.spike_n == 0


def test_regime_buckets_cover_all_three() -> None:
    bucket = bench_regimes(pd.Series(np.linspace(0.0, 0.2, DAYS), index=INDEX))
    counts = bucket.value_counts()
    assert set(counts.index) == {"down", "flat", "up"}
    assert counts.get("up", 0) > 0
    resid = _white_noise(np.random.default_rng(1), n=6)
    assert len(regime_stats(bucket, resid)) == 3


# ── De-overlapped (effective) independent-sample significance ──


def _noise_frame(rng_seed: int, n: int, days: int) -> pd.DataFrame:
    """Independent white-noise residual columns (zero real cross-sectional edge)."""
    rng = np.random.default_rng(rng_seed)
    idx = pd.date_range("2015-01-01", periods=days, freq="D")
    col = {f"m{k}": list(rng.standard_normal(days) * 0.01) for k in range(n)}
    return pd.DataFrame(col, index=idx)


def test_overlap_inflates_pooled_but_not_effective_t() -> None:
    """White-noise pooling must not out-signify the de-overlapped effective t."""
    noise = _noise_frame(202, n=8, days=1500)
    cell = momentum_sweep(noise, noise, _MOM_21)[0]
    assert cell.n_effective >= 30
    assert cell.t_stat is not None and cell.t_effective is not None
    # The effective t must be small (<2 gate) even if pooled looks significant.
    assert abs(cell.t_effective) < 2.0
    assert abs(cell.t_effective) <= abs(cell.t_stat) + 1e-9
    assert cell.n_effective < cell.n_rows
    # A panel too short for a stride-decimated sample flags and leaves t None.
    short = _noise_frame(1, n=3, days=60)
    tiny = momentum_sweep(short, short, _MOM_21)[0]
    assert tiny.t_effective is None or tiny.n_effective_too_small
    if tiny.t_effective is None:
        assert tiny.n_effective_too_small


def test_momentum_effective_fields_populated() -> None:
    noise = _noise_frame(7, n=6, days=1200)
    cells = momentum_sweep(noise, noise, _MOM_5_21)
    assert len(cells) == 4
    c = next(x for x in cells if x.lookback == 21 and x.horizon == 21)
    assert c.n_effective < c.n_rows
    assert c.n_effective_too_small == (c.t_effective is None and c.n_effective < 30)


def _ar1(rng: np.random.Generator, days: int) -> np.ndarray:
    """A persistent AR(1) series: x_t = 0.9 x_{t-1} + 0.03 noise."""
    return lfilter([1.0], [1.0, -0.9], 0.03 * rng.standard_normal(days))


def test_effective_t_survives_when_real_persistence_exists() -> None:
    """A genuine persistent effect keeps a significant de-overlapped t."""
    rng = np.random.default_rng(9)
    idx = pd.date_range("2015-01-01", periods=3000, freq="D")
    resid = pd.DataFrame({f"m{k}": _ar1(rng, 3000) for k in range(10)}, index=idx)
    c = momentum_sweep(resid, resid, _MOM_21)[0]
    assert c.n_effective >= 30
    assert c.t_effective is not None
    assert abs(c.t_effective) >= 2.0
