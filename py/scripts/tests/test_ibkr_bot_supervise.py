"""Tests for the Hermes-managed bot supervisor (scripts/ibkr_bot_supervise.py)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from src.exec.refs import scope_tag

MOD_PATH = Path(__file__).resolve().parents[1] / "ibkr_bot_supervise.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ibkr_bot_supervise", MOD_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ibkr_bot_supervise"] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load()
NOW = datetime(2026, 12, 19, 9, 30, tzinfo=UTC)

#: Fake ``uv``: logs argv in ``calls.log``; ``bot start`` prints a live
#: message, ``live pf`` plays ``pf.json`` next to it (missing => rc 1).
FAKE_UV = """#!/bin/sh
d=$(dirname "$0")
echo "$*" >> "$d/calls.log"
case " $* " in
  *" start "*) echo '[{"message": "live (pid 1)"}]' ;;
  *) if [ -f "$d/pf.json" ]; then cat "$d/pf.json"; else echo "portfolio 500" >&2; exit 1; fi ;;
esac
"""


@dataclass(frozen=True)
class _Harness:
    """Temp repo plus the fake ``uv`` dir holding playback files and the log."""

    repo: Path
    fake_bin: Path

    def restarts(self) -> list[str]:
        log = self.fake_bin / "calls.log"
        if not log.exists():
            return []
        return [line for line in log.read_text().splitlines() if "bot start" in line]

    def set_pf(self, doc: dict[str, Any] | None) -> None:
        pf = self.fake_bin / "pf.json"
        if doc is None:
            pf.unlink(missing_ok=True)
        else:
            pf.write_text(json.dumps(doc))

    def log_tail(self, scope: str, text: str) -> None:
        path = self.repo / "runtime" / f"{scope.replace('_', '-')}-2026.log"
        path.write_text(text)


@pytest.fixture
def harness(tmp_path: Path) -> Iterator[_Harness]:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    uv = fake_bin / "uv"
    uv.write_text(FAKE_UV)
    uv.chmod(0o755)
    repo = tmp_path / "repo"
    (repo / "runtime").mkdir(parents=True)
    saved = os.environ.copy()
    os.environ["PATH"] = f"{fake_bin}:{saved['PATH']}"
    os.environ["IBKR_LIVE_DB_PATH"] = str(tmp_path / "live.db")
    try:
        yield _Harness(repo=repo, fake_bin=fake_bin)
    finally:
        os.environ.clear()
        os.environ.update(saved)


def _run(state: dict[str, Any], minutes: int = 0) -> Any:
    """A fresh supervisor tick at NOW + *minutes* (fresh pf cache per tick)."""
    return mod._SupervisorRun(
        state=state, now=NOW + timedelta(minutes=minutes), pf_cache={}
    )


def _pf(**broker: Any) -> dict[str, Any]:
    """A ``live pf`` document; keyword args are the broker read's keys."""
    divergence = broker.pop("divergence", [])
    return {"divergence": divergence, "broker": broker}


def _exit3(harness: _Harness, scope: str) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Target, exit-3 row and empty state for an ``adapter_stem`` scope."""
    adapter, stem = scope.split("_", 1)
    state: dict[str, Any] = {"scopes": {}}
    row: dict[str, Any] = {"scope": scope, "state": "exited", "exit_code": 3}
    return mod._target(harness.repo, adapter, stem), row, state


_CANCELLED = [{"symbol": "UUP", "status": "Cancelled"}]
_OWNED = [{"symbol": "UUP", "owned": True}]
_WO_BMY = [{"symbol": "BMY", "status": "PreSubmitted"}]
_UNOWNED = [{"symbol": "UUP", "owned": False}]
_READ = _pf()["broker"]
_DIRTY_READ = _pf(positions=_UNOWNED)["broker"]


@pytest.mark.parametrize(
    ("doc", "clean", "needle"),
    [
        (_pf(working_orders=_CANCELLED, positions=_OWNED), True, "clean"),
        (_pf(divergence=["qty mismatch X"]), False, "divergence"),
        (_pf(snapshot_unstable="changed"), False, "snapshot"),
        (_pf(working_orders=_WO_BMY), False, "working order BMY"),
        (_pf(warnings=["1 queued open order"]), False, "queued open order"),
        (_pf(positions=_UNOWNED), False, "unowned lot UUP"),
        ({"divergence": [], "broker": [_READ]}, True, "clean"),
        ({"divergence": [], "broker": [_READ, _DIRTY_READ]}, False, "unowned lot UUP"),
    ],
)
def test_clean_book_verdict_table(doc: object, clean: bool, needle: str) -> None:
    got_clean, reason = mod._clean_book_verdict(doc)
    assert got_clean is clean
    assert needle in reason


def test_structural_refusal_markers() -> None:
    for marker in mod.STRUCTURAL_MARKERS:
        assert mod._structural_refusal(f"x {marker} y") == marker
    assert mod._structural_refusal("plain gateway 500") is None


def test_exit3_structural_never_restarts_and_alerts_once(
    harness: _Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    target, row, state = _exit3(harness, "ibkr_momo_breadth_div_us")
    harness.log_tail("ibkr_momo_breadth_div_us", "No Trading Permission")

    assert mod._handle(target, row, _run(state))
    assert mod._handle(target, row, _run(state))

    assert harness.restarts() == []
    out = capsys.readouterr().out
    assert out.count("ALERT ") == 1
    assert "structural refusal" in out


def test_exit3_self_heals_once_on_a_clean_book(
    harness: _Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    target, row, state = _exit3(harness, "ibkr_mfi_pivotdiv_vixband")
    harness.log_tail("ibkr_mfi_pivotdiv_vixband", "order failed 500")
    harness.set_pf(_pf())

    mod._handle(target, row, _run(state))
    mod._handle(target, row, _run(state, 20))

    assert len(harness.restarts()) == 1
    out = capsys.readouterr().out
    assert "SELF-HEALED — ibkr_mfi_pivotdiv_vixband" in out
    assert out.count("ALERT ") == 1
    assert "self-heal already attempted" in out


def test_exit3_blocked_alert_dedupes_across_volatile_reasons(
    harness: _Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    target, row, state = _exit3(harness, "ibkr_mfi_pivotdiv_vixband")
    harness.log_tail("ibkr_mfi_pivotdiv_vixband", "gateway 500")
    dirty = _pf(working_orders=_WO_BMY)

    for pf in (dirty, None, dirty):
        harness.set_pf(pf)
        mod._handle(target, row, _run(state))

    assert harness.restarts() == []
    out = capsys.readouterr().out
    assert out.count("ALERT ") == 1
    assert "book not clean: working order BMY" in out


def test_crash_loop_quarantines_after_max_restarts(
    harness: _Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    scope = "sim_momo_breadth_div_us"
    state: dict[str, Any] = {"scopes": {}}
    row = {"scope": scope, "state": "stale", "exit_code": None}
    target = mod._target(harness.repo, "sim", "momo_breadth_div_us")

    for i in range(4):
        mod._handle(target, row, _run(state, 20 * i))
    # A later tick inside the window stays quarantined and silent.
    mod._handle(target, row, _run(state, 100))

    assert len(harness.restarts()) == mod.MAX_RESTARTS
    out = capsys.readouterr().out
    assert out.count("ALERT ") == 1
    assert "crash loop" in out
    assert state["scopes"][scope]["quarantined"] is True


def test_scope_tag_matches_the_live_tag_scheme() -> None:
    for scope in ("ibkr_momo_breadth_div_us", "etoro_vwatr_sel29_topk8", "a-b_c"):
        assert mod._scope_tag(scope) == scope_tag(scope)


def test_stopped_and_live_scopes_clear_state_silently(
    harness: _Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    stopped, live = "ibkr_momo_breadth_div_us", "sim_momo_breadth_div_us"
    flag = mod._stop_flag_path(harness.repo, stopped)
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.write_text("")
    state: dict[str, Any] = {
        "scopes": {stopped: {"alert": "unsafe:structural"}, live: {"quarantined": True}}
    }
    stopped_target = mod._target(harness.repo, "ibkr", "momo_breadth_div_us")
    live_target = mod._target(harness.repo, "sim", "momo_breadth_div_us")
    stopped_row = {"scope": stopped, "state": "exited", "exit_code": 3}
    live_row = {"scope": live, "state": "live", "exit_code": 0}

    assert mod._handle(stopped_target, stopped_row, _run(state))
    # Also skipped when the row is gone (a stopped bot may be forgotten).
    assert mod._handle(stopped_target, None, _run(state))
    assert mod._handle(live_target, live_row, _run(state))

    assert harness.restarts() == []
    assert state["scopes"] == {}
    assert capsys.readouterr().out == ""
