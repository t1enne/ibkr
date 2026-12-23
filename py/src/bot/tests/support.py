"""Shared helpers for the bot tests: real env, real sqlite, no mocks."""

from __future__ import annotations

import json
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from src.bot.registry import BotRegistry
from src.live.types import LiveConfig

BASE_CONFIG = {
    "name": "bot_test",
    "strategy_type": "vwatr_div_dsl",
    "symbols": ["AAPL", "MSFT"],
    "initial_capital": 50000,
    "commission": 0.05,
    "warmup": "300d",
    "trading_start": "2020-09-01",
    "trading_end": "2026-09-01",
    "bars": ["1d"],
    "strategy_params": {"vwatr_period": 14},
}


def write_config(path: Path, *, name: str = "bot_test") -> str:
    """Write a valid live strategy config; return its path."""
    path.write_text(json.dumps({**BASE_CONFIG, "name": name}))
    return str(path)


def mini_cfg(*, bars: str = "1d") -> LiveConfig:
    """A minimal LiveConfig: only the cadence-relevant fields matter here."""
    return LiveConfig(
        strategy_type="vwatr_div_dsl",
        symbols=("AAPL",),
        initial_capital=50_000.0,
        strategy_params={},
        bars=(bars,),
        warmup="300d",
    )


def bot_registry(tmp_path: Path) -> BotRegistry:
    """A BotRegistry over temp paths."""
    return BotRegistry(tmp_path / "live.db", tmp_path / "runtime")


@contextmanager
def env_vars(**values: str) -> Generator[None]:
    """Set environment variables for the block and restore them afterwards."""
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
