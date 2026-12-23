"""Temp-path fixtures for the ``src/live`` suites: seams moved through env, no mocks."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from src.live.tests.env import DataSeed, LivePaths, live_paths, seed_data_db


@pytest.fixture()
def live_env(tmp_path: Path) -> Iterator[LivePaths]:
    """A temp live book, data file and ``config.toml`` wired through the env."""
    with live_paths(tmp_path) as paths:
        yield paths


@pytest.fixture()
def etoro_env(live_env: LivePaths) -> LivePaths:
    """``live_env`` plus eToro credentials and an empty (tabled) data DB."""
    os.environ["ETORO_PUBLIC_KEY"] = "public"
    os.environ["ETORO_API_KEY"] = "user"
    seed_data_db(live_env.data_db, DataSeed())
    return live_env
