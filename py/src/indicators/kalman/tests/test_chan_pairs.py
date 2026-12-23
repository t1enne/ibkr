from __future__ import annotations

import math
import random
from dataclasses import dataclass

import pytest

from src.indicators.kalman.chan_pairs import (
    DELTA,
    VE,
    ChanPairsConfig,
    ChanPairsFilter,
    ChanPairsState,
    ChanPrices,
    step,
)


@dataclass(frozen=True)
class _SeriesConfig:
    n: int = 5000
    delta: float = DELTA
    seed: int = 0
    beta: float = 1.7
    alpha: float = 3.0
    ve: float = VE
    lo: float = 80.0
    hi: float = 120.0
    drift: bool = True


def _ols_slope(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / sxx


def _model_series(
    cfg: _SeriesConfig,
) -> tuple[list[float], list[float], list[float]]:
    rng = random.Random(cfg.seed)
    sd = math.sqrt(cfg.delta / (1.0 - cfg.delta)) if cfg.drift else 0.0
    beta_t, alpha_t = cfg.beta, cfg.alpha
    xs, ys, beta_path = [], [], []
    for _ in range(cfg.n):
        x = rng.uniform(cfg.lo, cfg.hi)
        beta_t += rng.gauss(0.0, sd)
        alpha_t += rng.gauss(0.0, sd)
        xs.append(x)
        beta_path.append(beta_t)
        ys.append(beta_t * x + alpha_t + rng.gauss(0.0, math.sqrt(cfg.ve)))
    return xs, ys, beta_path


# ── 1. convergence to the generating beta ───────────────────────


@pytest.mark.slow
def test_beta_converges_to_generating_beta() -> None:
    path_err = []
    frozen_err = []
    for seed in range(10):
        xs, ys, beta_path = _model_series(_SeriesConfig(seed=seed))
        f = ChanPairsFilter()
        for x, y in zip(xs, ys):
            out = f.update(x, y)
        path_err.append(abs(out.beta - beta_path[-1]) / 1.7)

        xs, ys, _ = _model_series(_SeriesConfig(seed=seed, drift=False))
        f = ChanPairsFilter()
        for x, y in zip(xs, ys):
            out = f.update(x, y)
        frozen_err.append(abs(out.beta - 1.7) / 1.7)

    assert sum(path_err) / len(path_err) < 5e-3
    assert max(path_err) < 1e-2
    assert sum(frozen_err) / len(frozen_err) < 1e-3


# ── 2. the Vw -> 0 limit is an OLS limit ────────────────────────


def _ols_limit_rel_err(n: int, config: ChanPairsConfig, seed: int = 7) -> float:
    rng = random.Random(seed)
    xs = [rng.uniform(80.0, 120.0) for _ in range(n)]
    ys = [1.7 * x + 3.0 for x in xs]  # noise-free: OLS slope is exactly 1.7
    f = ChanPairsFilter(config)
    for x, y in zip(xs, ys):
        out = f.update(x, y)
    return abs(out.beta - _ols_slope(xs, ys)) / abs(_ols_slope(xs, ys))


def test_vw_to_zero_reduces_to_ols() -> None:
    assert _ols_limit_rel_err(20_000, ChanPairsConfig(delta=1e-12, ve=1e-9)) < 1e-6
    # Same recursion at the reference's Ve after 2,000 bars is NOT OLS yet: the
    # zero prior still holds beta ~1.5% high.  Pinned so neither direction can drift.
    assert _ols_limit_rel_err(
        2_000, ChanPairsConfig(delta=1e-12, ve=VE)
    ) == pytest.approx(1.375e-2, rel=0.05)


# ── 3. e and S are correctly standardised ───────────────────────


@pytest.mark.slow
def test_z_is_standard_normal_on_white_noise() -> None:
    zs: list[float] = []
    for seed in range(10):
        xs, ys, _ = _model_series(_SeriesConfig(seed=seed))
        f = ChanPairsFilter()
        for i, (x, y) in enumerate(zip(xs, ys)):
            out = f.update(x, y)
            if i >= 1000:
                zs.append(out.z)

    n = len(zs)
    frac1 = sum(abs(z) > 1.0 for z in zs) / n
    frac2 = sum(abs(z) > 2.0 for z in zs) / n
    mean = sum(zs) / n
    sd = math.sqrt(sum((z - mean) ** 2 for z in zs) / n)

    assert abs(frac1 - 0.317) < 0.03, f"|z|>1 fraction {frac1:.4f}"
    assert abs(frac2 - 0.046) < 0.02, f"|z|>2 fraction {frac2:.4f}"
    assert abs(sd - 1.0) < 0.1, f"sd(z) {sd:.4f}"


# ── 4. the first-bar R = 0 special case ─────────────────────────


def test_first_bar_zero_prior_and_second_bar_R() -> None:
    vw = DELTA / (1.0 - DELTA)
    x1, y1 = 100.0, 101.0
    x2, y2 = 110.0, 112.0
    x3, y3 = 10.0, 12.0

    s0 = ChanPairsState()
    s1, o1 = step(s0, ChanPairsConfig(), ChanPrices(x=x1, y=y1))
    assert o1.innovation == y1  # theta_0 = (0, 0), so e_1 = y_1 - 0 exactly
    assert o1.beta == 0.0
    assert o1.alpha == 0.0
    assert o1.s == math.sqrt(VE)
    assert s1.p == ((0.0, 0.0), (0.0, 0.0))  # R = 0 => K = 0 => P stays zero
    assert o1.ready is False  # item 6: "trade if days > 1"

    s2, o2 = step(s1, ChanPairsConfig(), ChanPrices(x=x2, y=y2))
    q2 = vw * (x2 * x2 + 1.0) + VE  # R_2 = P_1 + Vw = Vw, because P_1 = 0
    assert o2.s == pytest.approx(math.sqrt(q2), rel=1e-12)
    assert o2.innovation == y2  # theta_1 is still (0, 0)
    assert o2.ready is True
    assert s2.p_beta_beta > 0.0

    _s3, o3 = step(s2, ChanPairsConfig(), ChanPrices(x=x3, y=y3))
    q3 = (
        (s2.p_beta_beta + vw) * x3 * x3
        + 2.0 * s2.p_beta_alpha * x3
        + (s2.p_alpha_alpha + vw)
        + VE
    )
    q3_vw_only = vw * (x3 * x3 + 1.0) + VE
    assert o3.s == pytest.approx(math.sqrt(q3), rel=1e-12)
    assert abs(o3.s / math.sqrt(q3_vw_only) - 1.0) > 1e-3


# ── 5. causality ────────────────────────────────────────────────


def test_prefix_filtering_matches_full_series() -> None:
    xs, ys, _ = _model_series(_SeriesConfig(n=200, seed=3))
    full = ChanPairsFilter()
    states: list[ChanPairsState] = []
    for x, y in zip(xs, ys):
        full.update(x, y)
        states.append(full.state)

    for t in (1, 2, 7, 50, 137, 200):
        prefix = ChanPairsFilter()
        for x, y in zip(xs[:t], ys[:t]):
            prefix.update(x, y)
        assert prefix.state == states[t - 1]
