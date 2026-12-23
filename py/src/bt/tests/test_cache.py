"""Report cache: keyed identity, DB fingerprint, corrupt-tolerant load/store, seam."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import replace
from enum import Enum
from pathlib import Path

import pandas as pd
import pytest

from src.bt.cache import (
    CacheKey,
    RenderKey,
    ReportDocument,
    RunIdentity,
    cache_enabled,
    db_fingerprint,
    load_document,
    resolve_cache_dir,
    run_key,
    store_document,
)
from src.bt.report import (
    ReportResult,
    ResolvedRun,
    RunRequest,
    cached_report,
    report_document,
    report_key,
)
from src.bt.types import StrategyConfig
from src.data.tests.support import env_vars


def _cfg() -> StrategyConfig:
    return StrategyConfig(
        name="base",
        strategy_type="probe",
        symbols=["AAPL"],
        initial_capital=10000.0,
        warmup="1d",
        trading_start="2024-01-01",
        trading_end="2024-12-31",
        bars=["1d"],
        strategy_params={"lookback": 5},
        rolling_window_size=10,
        benchmark_symbols=["SPY"],
        cohort_scaling=True,
        commission=1.0,
        spread_bps=5.0,
        slippage_bps=2.0,
        fill_next_bar=True,
    )


def _identity(config_path: Path, db_path: Path, cfg: StrategyConfig) -> RunIdentity:
    return RunIdentity(
        config_path=config_path,
        config=cfg,
        max_gap=None,
        render=RenderKey("json", False, False),
        db_path=db_path,
    )


_CHANGES: list[tuple[str, Callable[[StrategyConfig], StrategyConfig]]] = [
    ("strategy_type", lambda c: replace(c, strategy_type="other")),
    ("symbols", lambda c: replace(c, symbols=["MSFT"])),
    ("initial_capital", lambda c: replace(c, initial_capital=1.0)),
    ("warmup", lambda c: replace(c, warmup="2d")),
    ("trading_start", lambda c: replace(c, trading_start="2024-02-01")),
    ("trading_end", lambda c: replace(c, trading_end="2024-11-30")),
    ("bars", lambda c: replace(c, bars=["1h"])),
    ("strategy_params", lambda c: replace(c, strategy_params={"lookback": 7})),
    ("rolling_window_size", lambda c: replace(c, rolling_window_size=20)),
    ("benchmark_symbols", lambda c: replace(c, benchmark_symbols=["QQQ"])),
    ("cohort_scaling", lambda c: replace(c, cohort_scaling=False)),
    ("commission", lambda c: replace(c, commission=2.0)),
    ("spread_bps", lambda c: replace(c, spread_bps=6.0)),
    ("slippage_bps", lambda c: replace(c, slippage_bps=3.0)),
    ("fill_next_bar", lambda c: replace(c, fill_next_bar=False)),
]


@pytest.mark.parametrize(
    "change", [fn for _, fn in _CHANGES], ids=[name for name, _ in _CHANGES]
)
def test_run_key_changes_on_each_run_affecting_field(
    tmp_path: Path, change: Callable[[StrategyConfig], StrategyConfig]
) -> None:
    base = _identity(tmp_path / "cfg.json", tmp_path / "db.sqlite", _cfg())
    changed = replace(base, config=change(base.config))
    assert run_key(changed) != run_key(base)


def test_run_key_ignores_name_scope_and_exec_bars(tmp_path: Path) -> None:
    base = _identity(tmp_path / "cfg.json", tmp_path / "db.sqlite", _cfg())
    changes: tuple[Callable[[StrategyConfig], StrategyConfig], ...] = (
        lambda c: replace(c, name="other"),
        lambda c: replace(c, scope="other"),
        lambda c: replace(c, exec_bars=["1d"]),
    )
    for change in changes:
        assert run_key(replace(base, config=change(base.config))) == run_key(base)


def test_run_key_covers_render_path_gap_and_data(tmp_path: Path) -> None:
    base = _identity(tmp_path / "a.json", tmp_path / "db.sqlite", _cfg())
    base_key = run_key(base)
    variants = (
        replace(base, render=RenderKey("text", False, False)),
        replace(base, render=RenderKey("json", True, False)),
        replace(base, render=RenderKey("json", False, True)),
        replace(base, max_gap=pd.Timedelta.max),
        replace(base, max_gap=pd.Timedelta(hours=1)),
        replace(base, config_path=tmp_path / "b.json"),
    )
    for variant in variants:
        assert run_key(variant) != base_key
    default_gap = replace(base, max_gap=pd.Timedelta(hours=96))
    assert run_key(default_gap) == base_key
    db = tmp_path / "db.sqlite"
    db.write_bytes(b"x")
    with_db = _identity(tmp_path / "a.json", db, _cfg())
    assert run_key(with_db) != base_key
    other = tmp_path / "other.sqlite"
    other.write_bytes(b"x")
    assert run_key(_identity(tmp_path / "a.json", other, _cfg())) != run_key(with_db)


def test_db_fingerprint_tracks_mtime_size_and_sidecars(tmp_path: Path) -> None:
    db = tmp_path / "ibkr.db"
    assert db_fingerprint(db) == {"missing": True}
    db.write_bytes(b"a")
    assert db_fingerprint(db)["size"] == 1
    db.write_bytes(b"ab")
    assert db_fingerprint(db)["size"] == 2
    os.utime(db, ns=(2_000_000_000, 2_000_000_000))
    stamp = db_fingerprint(db)
    assert stamp["db"] == str(db.resolve())
    assert stamp["mtime_ns"] == 2_000_000_000
    wal = tmp_path / "ibkr.db-wal"
    wal.write_bytes(b"wl")
    os.utime(wal, ns=(3_000_000_000, 3_000_000_000))
    assert db_fingerprint(db)["mtime_ns"] == 3_000_000_000


def test_db_fingerprint_degrades_a_path_error_to_missing(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    assert db_fingerprint(blocker / "db.sqlite") == {"missing": True}


def test_load_document_reads_a_missing_file_as_none(tmp_path: Path) -> None:
    key = CacheKey("0123456789abcdef")
    assert load_document(tmp_path / "none", key, "json") is None


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        '{"schema": 2, "key": "{key}", "fmt": "text", "body": "x"}',
        '{"schema": 1, "key": "bad", "fmt": "text", "body": "x"}',
        '{"schema": 1, "key": "{key}", "fmt": "text", "body": {"a": 1}}',
        '{"schema": 1, "key": "{key}", "fmt": "jsonl", "body": "x"}',
        '{"schema": 1, "key": "{key}", "fmt": "text"}',
    ],
)
def test_load_document_rejects_corrupt_or_mismatched_entries(
    tmp_path: Path, text: str
) -> None:
    key = CacheKey("0123456789abcdef")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / f"{key.digest}.json").write_text(text.replace("{key}", key.digest))
    assert load_document(cache_dir, key, "text") is None


def test_load_document_treats_a_fmt_mismatch_as_a_miss(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    key = CacheKey("0123456789abcdef")
    store_document(cache_dir, key, ReportDocument(fmt="text", body="hello"))
    assert load_document(cache_dir, key, "json") is None
    assert load_document(cache_dir, key, "text") == ReportDocument(
        fmt="text", body="hello"
    )


def test_store_document_round_trips_overwrites_without_tmp_residue(
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "cache"
    key = CacheKey("0123456789abcdef")
    first = ReportDocument(fmt="json", body={"metrics": {}, "total_trades": 0})
    store_document(cache_dir, key, first)
    assert load_document(cache_dir, key, "json") == first
    second = ReportDocument(fmt="text", body="hello")
    store_document(cache_dir, key, second)
    assert load_document(cache_dir, key, "text") == second
    assert [p.name for p in cache_dir.iterdir()] == [f"{key.digest}.json"]


def test_store_document_serializes_enums_by_value(tmp_path: Path) -> None:
    class _Color(Enum):
        RED = "red"

    cache_dir = tmp_path / "cache"
    key = CacheKey("0123456789abcdef")
    store_document(cache_dir, key, ReportDocument(fmt="json", body={"c": _Color.RED}))
    assert load_document(cache_dir, key, "json") == ReportDocument(
        fmt="json", body={"c": "red"}
    )


def test_store_document_swallows_failures_and_refuses_bad_bodies(
    tmp_path: Path,
) -> None:
    key = CacheKey("0123456789abcdef")
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory")
    store_document(blocked, key, ReportDocument(fmt="text", body="x"))
    assert blocked.read_text() == "not a directory"
    store_document(tmp_path / "fresh", key, ReportDocument(fmt="text", body={"a": 1}))
    assert not (tmp_path / "fresh").exists()


def test_resolve_cache_dir_and_enabled_read_env(tmp_path: Path) -> None:
    override = tmp_path / "override"
    assert resolve_cache_dir(override) == override
    with env_vars(IBKR_BT_CACHE_DIR=str(tmp_path / "env")):
        assert resolve_cache_dir() == tmp_path / "env"
        assert resolve_cache_dir(override) == override
    with env_vars(IBKR_BT_CACHE="1"):
        assert cache_enabled()
    with env_vars(IBKR_BT_CACHE="0"):
        assert not cache_enabled()


def _write_config(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "name": "probe",
                "strategy_type": "probe",
                "symbols": ["AAPL"],
                "initial_capital": 10000.0,
                "warmup": "0d",
                "trading_start": "2024-01-01",
                "trading_end": "2024-01-31",
                "bars": ["1d"],
                "strategy_params": {},
            }
        )
    )


def _request(path: Path) -> RunRequest:
    return RunRequest(
        config_path=path,
        render=RenderKey("json", False, False),
        fill_next_bar=False,
    )


def _boom(resolved: ResolvedRun, render: RenderKey) -> ReportDocument:
    raise AssertionError("compute must not run on a cache hit")


def test_report_document_recomputes_when_the_stored_fmt_differs(
    tmp_path: Path,
) -> None:
    cfg = tmp_path / "cfg.json"
    _write_config(cfg)
    cache_dir = tmp_path / "cache"
    request = _request(cfg)
    expect = ReportDocument(fmt="json", body={"metrics": {}, "total_trades": 0})
    with env_vars(IBKR_BT_CACHE_DIR=str(cache_dir), IBKR_DB_PATH=str(tmp_path / "db")):
        store_document(
            cache_dir, report_key(request), ReportDocument("text", "tampered")
        )
        assert cached_report(request) is None
        result = report_document(request, compute=lambda resolved, render: expect)
    assert result.document == expect


def test_report_document_serves_a_stored_hit_without_compute(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.json"
    _write_config(cfg)
    cache_dir = tmp_path / "cache"
    request = _request(cfg)
    with env_vars(IBKR_BT_CACHE_DIR=str(cache_dir), IBKR_DB_PATH=str(tmp_path / "db")):
        key = report_key(request)
        stored = ReportDocument(fmt="json", body={"metrics": {}, "total_trades": 0})
        store_document(cache_dir, key, stored)
        result = report_document(request, compute=_boom)
    assert result == ReportResult(document=stored, key=key)


def test_report_document_computes_stores_and_recomputes(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.json"
    _write_config(cfg)
    cache_dir = tmp_path / "cache"
    request = _request(cfg)
    calls: list[ResolvedRun] = []
    body = {"metrics": {"sharpe": 1.0}, "total_trades": 0}

    def compute(resolved: ResolvedRun, render: RenderKey) -> ReportDocument:
        calls.append(resolved)
        return ReportDocument(fmt=render.fmt, body=body)

    with env_vars(IBKR_BT_CACHE_DIR=str(cache_dir), IBKR_DB_PATH=str(tmp_path / "db")):
        first = report_document(request, compute=compute)
        assert first.document.body == body
        assert load_document(cache_dir, first.key, "json") == first.document
        assert report_document(request, compute=_boom) == first
        assert report_document(request, use_cache=False, compute=compute) == first
        assert len(calls) == 2
        with env_vars(IBKR_BT_CACHE="0"):
            assert report_document(request, compute=compute) == first
        assert len(calls) == 3
        cfg.write_text(cfg.read_text().replace("2024-01-31", "2024-02-01"))
        restamped = report_document(request, compute=compute)
    assert restamped.key != first.key
    assert len(calls) == 4
