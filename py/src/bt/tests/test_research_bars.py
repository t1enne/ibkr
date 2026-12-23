from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.bt import run_backtest_results
from src.bt.tests.test_options import _cfg
from src.data.tests.support import env_vars, write_candle_db


def test_research_run_loads_bars_not_exec_bars(tmp_path: Path) -> None:
    write_candle_db(tmp_path / "empty.sqlite", [])
    cfg = _cfg()
    cfg.exec_bars = ["bogus", "1d"]
    with env_vars(IBKR_DB_PATH=str(tmp_path / "empty.sqlite")):
        results = run_backtest_results(cfg, max_gap=pd.Timedelta.max)
    assert results.config.bars == ["1d"]
