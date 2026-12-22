"""Tests for the static policy gate (``scripts/check_policy.py``).

Tiny synthetic source strings pin each rule's boundary: arity 3-ok/4-fail,
the <25% test LOC ratio, mock detection, and the fixtures-only allowlist.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

CHECKER = Path(__file__).resolve().parents[1] / "check_policy.py"


def _load_checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_policy", CHECKER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


POLICY = _load_checker()


def _target(source: str, *, test: bool = True, fixtures: bool = False) -> object:
    return POLICY.Target(
        rel="t.py",
        source=source,
        tree=ast.parse(source),
        is_test=test,
        has_fixture_context=fixtures,
    )


def _rules(source: str, **kwargs: bool) -> list[str]:
    return [v.rule for v in POLICY.check_target(_target(source, **kwargs))]


def test_arity_boundary() -> None:
    assert _rules("def f(a, b, c):\n    pass\n") == []
    assert _rules("def g(a, b, c, d):\n    pass\n") == ["arity"]
    assert _rules("def g(a, b, c, d):\n    pass\n", test=False) == ["arity"]


def test_arity_self_cls_and_varargs() -> None:
    assert _rules("class C:\n    def m(self, a, b, c):\n        pass\n") == []
    assert _rules("class C:\n    def m(cls, a, b, c):\n        pass\n") == []
    assert _rules("def h(*args, **kwargs):\n    pass\n") == []
    assert _rules("def h(a, b, *args, **kwargs):\n    pass\n") == ["arity"]
    assert _rules("def k(a, b, *, c):\n    pass\n") == []
    assert _rules("def k(a, b, *, c, d):\n    pass\n") == ["arity"]


def test_ratio_threshold() -> None:
    assert POLICY.ratio_ok(24, 100)
    assert not POLICY.ratio_ok(25, 100)
    assert not POLICY.ratio_ok(30, 100)
    assert POLICY.ratio_ok(0, 0)


def test_mock_libraries_and_fixtures_flagged() -> None:
    src = "from unittest.mock import patch\n\ndef t(mocker):\n    pass\n"
    assert _rules(src).count("no-mock") == 2
    src2 = "import pytest_mock\n\ndef t(monkeypatch):\n    pass\n"
    assert _rules(src2).count("no-mock") == 2
    assert _rules("from unittest import mock\n") == ["no-mock"]
    assert _rules("import unittest\n") == []


def test_respx_requires_fixtures_reference() -> None:
    assert _rules("import respx\n") == ["respx-no-fixture"]
    assert (
        _rules('import respx\nFIXTURES = Path(__file__).parent / "fixtures"\n') == []
    )
    assert _rules("import respx\n", fixtures=True) == []
    assert _rules("import respx\n", test=False) == []


def test_inline_response_payload_flagged() -> None:
    inline = 'import httpx\nresp = httpx.Response(200, json={"ok": True})\n'
    assert _rules(inline) == ["inline-response"]
    loaded = "import httpx\nresp = httpx.Response(200, json=load_fixture())\n"
    assert _rules(loaded) == []


def test_scan_reports_ratio_and_violations(tmp_path: Path) -> None:
    (tmp_path / "src" / "tests").mkdir(parents=True)
    (tmp_path / "src" / "a.py").write_text("def a():\n    pass\n", encoding="utf-8")
    (tmp_path / "src" / "tests" / "test_a.py").write_text(
        "def b():\n    pass\n", encoding="utf-8"
    )
    report = POLICY.scan(tmp_path)
    assert report.test_loc == 2
    assert report.total_loc == 4
    assert not POLICY.ratio_ok(report.test_loc, report.total_loc)
    assert report.violations == ()
