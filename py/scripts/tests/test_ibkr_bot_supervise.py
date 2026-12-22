"""Tests for the Hermes-managed bot supervisor (scripts/ibkr_bot_supervise.py).

Covers the behaviour the supervisor adds on top of ``bot ls``: alert dedupe,
the crash-loop quarantine, and the narrow exit-3 self-heal (clean-book only,
structural refusals never).
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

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


def _doc(**overrides: Any) -> dict[str, Any]:
    broker: dict[str, Any] = {
        "snapshot_unstable": None,
        "working_orders": [],
        "warnings": [],
        "positions": [],
    }
    doc: dict[str, Any] = {"divergence": [], "broker": broker}
    doc.update(overrides)
    if "broker_overrides" in overrides:
        broker.update(overrides["broker_overrides"])
    return doc


def test_clean_book_verdict_accepts_cancelled_working_rows() -> None:
    doc = _doc(
        broker_overrides={
            "working_orders": [{"symbol": "UUP", "status": "Cancelled"}],
            "positions": [{"symbol": "UUP", "owned": True}],
        }
    )
    assert mod._clean_book_verdict(doc) == (True, "clean")


@pytest.mark.parametrize(
    ("overrides", "needle"),
    [
        ({"divergence": ["qty mismatch X"]}, "divergence"),
        ({"broker_overrides": {"snapshot_unstable": "changed"}}, "snapshot"),
        (
            {
                "broker_overrides": {
                    "working_orders": [{"symbol": "BMY", "status": "PreSubmitted"}]
                }
            },
            "working order BMY",
        ),
        (
            {
                "broker_overrides": {
                    "warnings": ["etoro reports 1 queued open order(s)"]
                }
            },
            "queued open order",
        ),
        (
            {"broker_overrides": {"positions": [{"symbol": "UUP", "owned": False}]}},
            "unowned lot UUP",
        ),
    ],
)
def test_clean_book_verdict_rejects_dirty_book(overrides: dict, needle: str) -> None:
    clean, reason = mod._clean_book_verdict(_doc(**overrides))
    assert not clean
    assert needle in reason


def test_clean_book_verdict_handles_sim_broker_list() -> None:
    read = _doc()["broker"]
    assert mod._clean_book_verdict({"divergence": [], "broker": [read]}) == (
        True,
        "clean",
    )
    dirty = dict(read)
    dirty["positions"] = [{"symbol": "UUP", "owned": False}]
    clean, reason = mod._clean_book_verdict({"divergence": [], "broker": [read, dirty]})
    assert not clean
    assert "unowned lot UUP" in reason


def test_structural_refusal_markers() -> None:
    tail = "BUY 709 UUP ARCA — No Trading Permission, Customer Ineligible"
    assert mod._structural_refusal(tail) == "No Trading Permission"
    assert mod._structural_refusal("plain gateway 500") is None


def test_exit3_structural_never_restarts_and_alerts_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        mod,
        "_log_tail",
        lambda root, scope: "No Trading Permission, Customer Ineligible",
    )
    calls: list[tuple] = []
    monkeypatch.setattr(
        mod, "_restart", lambda *a, **k: calls.append(a) or (True, "started")
    )
    state: dict[str, Any] = {"scopes": {}}
    row = {"scope": "ibkr_momo_breadth_div_us", "state": "exited", "exit_code": 3}

    target = mod._target(tmp_path, "ibkr", "momo_breadth_div_us")
    assert mod._handle(target, row, mod._SupervisorRun(state, NOW, {}))
    assert mod._handle(target, row, mod._SupervisorRun(state, NOW, {}))

    assert calls == []
    out = capsys.readouterr().out
    assert out.count("ALERT ") == 1
    assert "structural refusal" in out


def test_exit3_self_heals_once_on_a_clean_book(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(mod, "_log_tail", lambda root, scope: "order failed 500")
    monkeypatch.setattr(mod, "_probe_book_clean", lambda root, adapter: (True, "clean"))
    calls: list[tuple] = []
    monkeypatch.setattr(
        mod, "_restart", lambda *a, **k: calls.append(a) or (True, "started")
    )
    state: dict[str, Any] = {"scopes": {}}
    row = {"scope": "ibkr_mfi_pivotdiv_vixband", "state": "exited", "exit_code": 3}

    target = mod._target(tmp_path, "ibkr", "mfi_pivotdiv_vixband")
    mod._handle(target, row, mod._SupervisorRun(state, NOW, {}))
    mod._handle(target, row, mod._SupervisorRun(state, NOW + timedelta(minutes=20), {}))

    assert len(calls) == 1
    out = capsys.readouterr().out
    assert "SELF-HEALED — ibkr_mfi_pivotdiv_vixband" in out
    assert out.count("ALERT ") == 1
    assert "self-heal already attempted" in out


def test_exit3_dirty_book_never_restarts_and_alerts_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(mod, "_log_tail", lambda root, scope: "gateway 500")
    monkeypatch.setattr(
        mod,
        "_probe_book_clean",
        lambda root, adapter: (False, "working order BMY PreSubmitted"),
    )
    calls: list[tuple] = []
    monkeypatch.setattr(
        mod, "_restart", lambda *a, **k: calls.append(a) or (True, "started")
    )
    state: dict[str, Any] = {"scopes": {}}
    row = {"scope": "ibkr_mfi_pivotdiv_vixband", "state": "exited", "exit_code": 3}

    target = mod._target(tmp_path, "ibkr", "mfi_pivotdiv_vixband")
    for _ in range(3):
        mod._handle(target, row, mod._SupervisorRun(state, NOW, {}))

    assert calls == []
    out = capsys.readouterr().out
    assert out.count("ALERT ") == 1
    assert "book not clean: working order BMY" in out


def test_exit3_blocked_alert_dedupes_across_volatile_reasons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(mod, "_log_tail", lambda root, scope: "gateway 500")
    reasons = iter(
        [
            (False, "working order BMY PreSubmitted"),
            (False, "book-read-failed rc=1: portfolio 500"),
            (False, "working order BMY PreSubmitted"),
        ]
    )
    monkeypatch.setattr(mod, "_probe_book_clean", lambda root, adapter: next(reasons))
    monkeypatch.setattr(mod, "_restart", lambda *a, **k: (True, "started"))
    state: dict[str, Any] = {"scopes": {}}
    row = {"scope": "ibkr_mfi_pivotdiv_vixband", "state": "exited", "exit_code": 3}

    target = mod._target(tmp_path, "ibkr", "mfi_pivotdiv_vixband")
    for _ in range(3):
        mod._handle(target, row, mod._SupervisorRun(state, NOW, {}))

    out = capsys.readouterr().out
    assert out.count("ALERT ") == 1


def test_crash_loop_quarantines_after_max_restarts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(
        mod, "_restart", lambda *a, **k: calls.append(a) or (True, "started")
    )
    state: dict[str, Any] = {"scopes": {}}
    row = {"scope": "sim_momo_breadth_div_us", "state": "stale", "exit_code": None}

    target = mod._target(tmp_path, "sim", "momo_breadth_div_us")
    for i in range(4):
        mod._handle(
            target,
            row,
            mod._SupervisorRun(state, NOW + timedelta(minutes=20 * i), {}),
        )
    # A later tick inside the window stays quarantined and silent.
    mod._handle(
        target, row, mod._SupervisorRun(state, NOW + timedelta(minutes=100), {})
    )

    assert len(calls) == mod.MAX_RESTARTS
    out = capsys.readouterr().out
    assert out.count("ALERT ") == 1
    assert "crash loop" in out
    assert state["scopes"]["sim_momo_breadth_div_us"]["quarantined"] is True


def test_scope_tag_matches_the_live_tag_scheme() -> None:
    from src.exec.refs import scope_tag

    for scope in ("ibkr_momo_breadth_div_us", "etoro_vwatr_sel29_topk8", "a-b_c"):
        assert mod._scope_tag(scope) == scope_tag(scope)


def test_stopped_scope_is_skipped_silently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("IBKR_LIVE_DB_PATH", str(tmp_path / "live.db"))
    calls: list[tuple] = []
    monkeypatch.setattr(mod, "_restart", lambda *a, **k: calls.append(a) or (True, "x"))
    scope = "ibkr_momo_breadth_div_us"
    flag = mod._stop_flag_path(tmp_path, scope)
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.write_text("")
    state: dict[str, Any] = {"scopes": {scope: {"alert": "unsafe:structural"}}}
    row = {"scope": scope, "state": "exited", "exit_code": 3}

    target = mod._target(tmp_path, "ibkr", "momo_breadth_div_us")
    assert mod._handle(target, row, mod._SupervisorRun(state, NOW, {}))
    # Also skipped when the row is gone (a stopped bot may be forgotten).
    assert mod._handle(target, None, mod._SupervisorRun(state, NOW, {}))

    assert calls == []
    assert scope not in state["scopes"]
    assert capsys.readouterr().out == ""


def test_live_row_clears_supervisor_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state: dict[str, Any] = {
        "scopes": {
            "sim_momo_breadth_div_us": {"alert": "crash-loop", "quarantined": True}
        }
    }
    row = {"scope": "sim_momo_breadth_div_us", "state": "live", "exit_code": 0}

    target = mod._target(tmp_path, "sim", "momo_breadth_div_us")
    assert mod._handle(target, row, mod._SupervisorRun(state, NOW, {}))
    assert "sim_momo_breadth_div_us" not in state["scopes"]
