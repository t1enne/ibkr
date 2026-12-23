from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from src.bt.cache import RenderKey, ReportDocument, store_document
from src.bt.combo.runs import load_benchmark, load_runs
from src.bt.combo.types import Clamp, ComboRequest
from src.bt.report import RunRequest, report_key
from src.data.tests.support import env_vars

_FRAME_DATES = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])


@contextmanager
def _candle_db(path: Path, closes: dict[str, float]) -> Generator[None]:
    con = sqlite3.connect(path)
    try:
        con.execute(
            "CREATE TABLE candle (ticker TEXT NOT NULL, timestamp INTEGER NOT NULL,"
            " open REAL, high REAL, low REAL, close REAL, volume REAL)"
        )
        for day, close in closes.items():
            ts = cast("pd.Timestamp", pd.Timestamp(day, tz="UTC"))
            stamp = int(ts.timestamp() * 1000)
            con.execute(
                "INSERT INTO candle VALUES ('SPY', ?, ?, ?, ?, ?, 1.0)",
                (stamp, close, close, close, close),
            )
        con.commit()
    finally:
        con.close()
    saved = os.environ.get("IBKR_DB_PATH")
    os.environ["IBKR_DB_PATH"] = str(path)
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("IBKR_DB_PATH", None)
        else:
            os.environ["IBKR_DB_PATH"] = saved


def _frame(index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({"leg": range(len(index))}, index=index)


def test_edge_frame_dates_survive_and_untraded_dates_drop(tmp_path: Path) -> None:
    closes = {
        "2024-01-01": 100.0,
        "2024-01-02": 110.0,
        "2024-01-03": 115.5,
        "2024-01-04": 117.81,
    }
    with _candle_db(tmp_path / "candles.sqlite", closes):
        bench = load_benchmark("SPY", _frame(_FRAME_DATES))
    assert bench.returns.index[0] == _FRAME_DATES[0]
    assert bench.returns.index[-1] == _FRAME_DATES[-1]
    assert bench.returns.loc[_FRAME_DATES[0]] == pytest.approx(0.10)
    assert bench.returns.loc[_FRAME_DATES[-1]] == pytest.approx(0.02)
    assert len(bench.returns) == len(_FRAME_DATES)

    dates = pd.to_datetime(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
    )
    closes = {
        "2024-01-01": 100.0,
        "2024-01-02": 110.0,
        # 2024-01-03 absent: the benchmark did not trade that day.
        "2024-01-04": 132.0,
        "2024-01-05": 145.2,
        "2024-01-08": 174.24,
    }
    with _candle_db(tmp_path / "candles2.sqlite", closes):
        bench = load_benchmark("SPY", _frame(dates))
    assert dates[1] not in bench.returns.index
    assert pd.isna(bench.closes.loc[dates[1]])
    assert bench.returns.loc[dates[3]] == pytest.approx(145.2 / 132.0 - 1.0)
    assert bench.returns.loc[dates[4]] == pytest.approx(174.24 / 145.2 - 1.0)


def test_aborts_when_the_aligned_sample_is_too_short(tmp_path: Path) -> None:
    with _candle_db(tmp_path / "short.sqlite", {"2024-01-04": 100.0}):
        try:
            load_benchmark("SPY", _frame(_FRAME_DATES))
        except SystemExit as exc:
            assert "need at least two" in str(exc)
        else:
            raise AssertionError("a one-bar benchmark must abort")


def _symbol_candle_db(path: Path, days: tuple[str, ...]) -> None:
    """A tiny candle DB carrying both the symbol row and daily bars for AAPL."""
    con = sqlite3.connect(path)
    try:
        con.execute(
            "CREATE TABLE symbol (ticker TEXT PRIMARY KEY, name TEXT,"
            " market TEXT NOT NULL, currency TEXT NOT NULL, delisted_at INTEGER)"
        )
        con.execute(
            "CREATE TABLE candle (ticker TEXT NOT NULL, timestamp INTEGER NOT NULL,"
            " open REAL, high REAL, low REAL, close REAL, volume REAL)"
        )
        con.execute("INSERT INTO symbol VALUES ('AAPL', 'Apple', 'SMART', 'USD', NULL)")
        for i, day in enumerate(days):
            ts = cast("pd.Timestamp", pd.Timestamp(day, tz="UTC"))
            px = 10.0 + i
            con.execute(
                "INSERT INTO candle VALUES ('AAPL', ?, ?, ?, ?, ?, 1000.0)",
                (int(ts.timestamp() * 1000), px, px + 0.5, px - 0.5, px + 0.2),
            )
        con.commit()
    finally:
        con.close()


def _write_config(path: Path, strategy_type: str = "pf_equal_weight") -> None:
    """Write a minimal strategy config over AAPL matching ``_symbol_candle_db``."""
    path.write_text(
        json.dumps(
            {
                "name": "probe",
                "strategy_type": strategy_type,
                "symbols": ["AAPL"],
                "initial_capital": 10000.0,
                "commission": 0.0,
                "warmup": "0d",
                "trading_start": "2024-01-02",
                "trading_end": "2024-01-04",
                "bars": ["1d"],
                "strategy_params": {},
                "benchmark_symbols": [],
                "fill_next_bar": False,
            }
        )
    )


def _combo_request(path: Path, workers: int | None = None) -> ComboRequest:
    return ComboRequest(
        paths=(path,),
        weights_spec=None,
        start=None,
        end=None,
        benchmark="SPY",
        workers=workers,
    )


def _seed_env(cache_dir: Path, db_path: Path, config_toml: Path) -> dict[str, str]:
    return {
        "IBKR_BT_CACHE_DIR": str(cache_dir),
        "IBKR_DB_PATH": str(db_path),
        "IBKR_CONFIG_PATH": str(config_toml),
    }


def test_load_runs_serves_a_cached_config_leg_without_engine(tmp_path: Path) -> None:
    cfg = tmp_path / "probe.json"
    _write_config(cfg)
    cache_dir = tmp_path / "cache"
    db = tmp_path / "missing.sqlite"
    env = _seed_env(cache_dir, db, tmp_path / "none.toml")
    with env_vars(**env):
        request = _combo_request(cfg, workers=2)
        key = report_key(
            RunRequest(
                config_path=cfg,
                render=RenderKey("json", False, False),
                window=("2024-01-02", "2024-01-04"),
            )
        )
        body = {
            "equity_curve": [
                {"ts": "2024-01-02 00:00:00", "equity": 100.0},
                {"ts": "2024-01-03 00:00:00", "equity": 101.0},
            ]
        }
        store_document(cache_dir, key, ReportDocument(fmt="json", body=body))
        legs, clamp = load_runs(request)
    assert [leg.label for leg in legs] == ["probe"]
    assert legs[0].mode == "re-run"
    assert legs[0].window == (date(2024, 1, 2), date(2024, 1, 4))
    assert clamp == Clamp(date(2024, 1, 2), date(2024, 1, 4), False)
    assert list(legs[0].curve.index) == [
        cast("pd.Timestamp", pd.Timestamp("2024-01-02")),
        cast("pd.Timestamp", pd.Timestamp("2024-01-03")),
    ]
    assert not db.exists()


def test_load_runs_computes_and_stores_a_missed_config_leg(tmp_path: Path) -> None:
    cfg = tmp_path / "probe.json"
    _write_config(cfg)
    db = tmp_path / "candles.sqlite"
    _symbol_candle_db(db, ("2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"))
    cache_dir = tmp_path / "cache"
    env = _seed_env(cache_dir, db, tmp_path / "none.toml")
    with env_vars(**env):
        legs, clamp = load_runs(_combo_request(cfg))
        expected_key = report_key(
            RunRequest(
                config_path=cfg,
                render=RenderKey("json", False, False),
                window=("2024-01-02", "2024-01-04"),
            )
        )
        stored = [p.name for p in cache_dir.iterdir()]
    assert [leg.label for leg in legs] == ["probe"]
    leg = legs[0]
    assert leg.mode == "re-run"
    assert leg.window == (date(2024, 1, 2), date(2024, 1, 4))
    assert clamp == Clamp(date(2024, 1, 2), date(2024, 1, 4), False)
    assert not leg.curve.empty
    assert leg.curve.index.is_monotonic_increasing
    assert stored == [f"{expected_key.digest}.json"]


def test_load_runs_surfaces_a_config_leg_failure_as_system_exit(
    tmp_path: Path,
) -> None:
    bad = tmp_path / "bad.json"
    _write_config(bad, strategy_type="no_such_strategy")
    db = tmp_path / "candles.sqlite"
    _symbol_candle_db(db, ("2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"))
    env = _seed_env(tmp_path / "cache", db, tmp_path / "none.toml")
    with env_vars(**env):
        try:
            load_runs(_combo_request(bad))
        except SystemExit as exc:
            message = str(exc)
        else:
            raise AssertionError("a failing config leg must abort with SystemExit")
    assert f"bt run failed for {bad}" in message
    assert "no_such_strategy" in message
