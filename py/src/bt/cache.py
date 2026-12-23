"""Result cache for ``bt run`` reports (shared with ``bt combo`` config legs).

Content-addressed per (config path x run fingerprint x render flags): one
envelope per key under ``<root>/<digest>.json``. The key covers every
run-affecting config field, the resolved candle DB fingerprint and the render
knobs, so a hit replays the stored rendered body with no engine work.

Bump ``SCHEMA_VERSION`` on any engine, metrics or renderer semantic change:
old entries then never match and are simply recomputed. Writes are atomic
(same-directory temp file + ``os.replace``); any unreadable, corrupt, wrong
schema/key or wrong-body-type entry is a miss, never an error.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.bt.cmds._shared import _json_default
from src.bt.data_feed import DEFAULT_MAX_GAP
from src.bt.types import StrategyConfig
from src.shared.digest import canonical_digest

logger = logging.getLogger(__name__)

#: Envelope schema version. Raise on any semantic change to the run/rendering.
SCHEMA_VERSION = 1

_KEY_LENGTH = 16
_CACHE_DIR_ENV = "IBKR_BT_CACHE_DIR"
_CACHE_DISABLE_ENV = "IBKR_BT_CACHE"

#: ``py/src/bt/cache.py`` -> py/src/bt -> py/src -> py -> repo root.
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CACHE_DIR = _REPO_ROOT / "data" / "bt_cache"


@dataclass(frozen=True)
class RenderKey:
    """What a report run was asked to render: format and its two flags."""

    fmt: str
    include_trades: bool
    plot_spec: bool


@dataclass(frozen=True)
class RunIdentity:
    """Everything the cache key hashes: path, config, gap, render, data DB."""

    config_path: Path
    config: StrategyConfig
    max_gap: pd.Timedelta | None
    render: RenderKey
    db_path: Path


@dataclass(frozen=True)
class CacheKey:
    """The content-addressed key of one cached report entry."""

    digest: str


@dataclass(frozen=True)
class ReportDocument:
    """One rendered report: ``fmt`` and its JSON-shaped ``body``."""

    fmt: str
    body: object


def _max_gap_token(max_gap: pd.Timedelta | None) -> str:
    """Stable token for a resolved gap threshold: default ns, ``off`` or ns."""
    if max_gap is None:
        return str(DEFAULT_MAX_GAP.value)
    if max_gap == pd.Timedelta.max:
        return "off"
    assert max_gap.value > 0
    return str(max_gap.value)


def _config_payload(config: StrategyConfig) -> dict[str, object]:
    """The run-affecting fields only; name, scope and exec_bars are excluded."""
    return {
        "strategy_type": config.strategy_type,
        "symbols": list(config.symbols),
        "initial_capital": config.initial_capital,
        "warmup": config.warmup,
        "trading_start": config.trading_start,
        "trading_end": config.trading_end,
        "bars": list(config.bars),
        "strategy_params": config.strategy_params,
        "rolling_window_size": config.rolling_window_size,
        "benchmark_symbols": list(config.benchmark_symbols),
        "cohort_scaling": config.cohort_scaling,
        "commission": config.commission,
        "spread_bps": config.spread_bps,
        "slippage_bps": config.slippage_bps,
        "fill_next_bar": config.fill_next_bar,
    }


def _stat_or_none(path: Path) -> os.stat_result | None:
    """``path.stat()`` or ``None`` when the file is missing or unreadable."""
    try:
        return path.stat()
    except OSError:
        return None


def db_fingerprint(db_path: Path) -> dict[str, object]:
    """Identity stamp of the candle DB file and its SQLite sidecars.

    Any write to the DB changes mtime or size and therefore the key. A missing
    or unreadable DB (or a sidecar that disappears mid-call) stamps
    ``{"missing": true}`` so a path error is a miss, never a raised OSError.
    """
    resolved = Path(db_path).resolve()
    base = _stat_or_none(resolved)
    if base is None:
        return {"missing": True}
    sidecars = [
        resolved.with_name(resolved.name + suffix) for suffix in ("-wal", "-shm")
    ]
    sidecar_stats = [
        stat for sidecar in sidecars if (stat := _stat_or_none(sidecar)) is not None
    ]
    stats = [base, *sidecar_stats]
    return {
        "db": str(resolved),
        "mtime_ns": max(st.st_mtime_ns for st in stats),
        "size": base.st_size,
    }


def _identity_payload(identity: RunIdentity) -> dict[str, object]:
    """The full hashed payload: schema, path, config, gap, render and data."""
    render = identity.render
    return {
        "schema": SCHEMA_VERSION,
        "path": str(Path(identity.config_path).resolve()),
        "config": _config_payload(identity.config),
        "max_gap": _max_gap_token(identity.max_gap),
        "render": {
            "fmt": render.fmt,
            "include_trades": render.include_trades,
            "plot_spec": render.plot_spec,
        },
        "data": db_fingerprint(identity.db_path),
    }


def run_key(identity: RunIdentity) -> CacheKey:
    """The cache key for one resolved report identity."""
    digest = canonical_digest(_identity_payload(identity), length=_KEY_LENGTH)
    assert len(digest) == _KEY_LENGTH
    return CacheKey(digest=digest)


def resolve_cache_dir(override: Path | None = None) -> Path:
    """Cache root: *override*, else ``IBKR_BT_CACHE_DIR``, else repo default."""
    if override is not None:
        return Path(override)
    env = os.environ.get(_CACHE_DIR_ENV)
    return Path(env) if env else _DEFAULT_CACHE_DIR


def cache_enabled() -> bool:
    """Whether the report cache is on: disabled only by ``IBKR_BT_CACHE=0``."""
    return os.environ.get(_CACHE_DISABLE_ENV) != "0"


def _entry_path(cache_dir: Path, key: CacheKey) -> Path:
    """The ``<cache_dir>/<digest>.json`` file for one key."""
    assert len(key.digest) == _KEY_LENGTH
    return Path(cache_dir) / f"{key.digest}.json"


def _valid_body(fmt: str, body: object) -> bool:
    """Whether ``body`` has the JSON type ``fmt`` renders."""
    if fmt in {"json", "plot"}:
        return isinstance(body, dict)
    if fmt == "jsonl":
        return isinstance(body, list)
    if fmt == "text":
        return isinstance(body, str)
    return False


def load_document(
    cache_dir: Path, key: CacheKey, expected_fmt: str
) -> ReportDocument | None:
    """The stored document for ``key`` rendered as ``expected_fmt``, else ``None``.

    Never raises: missing/unreadable file, bad JSON, wrong schema or key, a
    tampered ``fmt`` mismatch or an invalid body type all read as a miss so the
    caller recomputes.
    """
    path = _entry_path(cache_dir, key)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    if not isinstance(raw, dict):
        return None
    if raw.get("schema") != SCHEMA_VERSION or raw.get("key") != key.digest:
        return None
    fmt = raw.get("fmt")
    body = raw.get("body")
    if fmt != expected_fmt or not _valid_body(expected_fmt, body):
        return None
    return ReportDocument(fmt=expected_fmt, body=body)


def store_document(cache_dir: Path, key: CacheKey, document: ReportDocument) -> None:
    """Atomically write the envelope for ``key``; failures warn, never raise.

    Writes a same-directory temp file then ``os.replace`` so a reader never
    sees a partial entry and no ``.tmp`` residue is left behind.
    """
    if not _valid_body(document.fmt, document.body):
        logger.warning("bt cache: refusing %s body for %s", document.fmt, key.digest)
        return
    path = _entry_path(cache_dir, key)
    payload = {
        "schema": SCHEMA_VERSION,
        "key": key.digest,
        "fmt": document.fmt,
        "body": document.body,
    }
    tmp = path.with_name(f".{key.digest}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload, default=_json_default), encoding="utf-8")
        os.replace(tmp, path)
    except OSError, TypeError, ValueError:
        logger.warning("bt cache: could not store %s", key.digest, exc_info=True)
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


__all__ = [
    "SCHEMA_VERSION",
    "CacheKey",
    "RenderKey",
    "ReportDocument",
    "RunIdentity",
    "cache_enabled",
    "db_fingerprint",
    "load_document",
    "resolve_cache_dir",
    "run_key",
    "store_document",
]
