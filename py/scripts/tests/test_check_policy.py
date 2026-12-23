"""Tests for the static policy gate (``scripts/check_policy.py``)."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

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


def _bar_array_rules(source: str) -> list[str]:
    target = POLICY.Target(
        rel="src/bt/strategies/s.py",
        source=source,
        tree=ast.parse(source),
        is_test=False,
        has_fixture_context=False,
    )
    return [v.rule for v in POLICY._bar_array_violations(target)]


def _write_tree(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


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


def test_respx_requires_fixtures_evidence() -> None:
    assert _rules("import respx\n") == ["respx-no-fixture"]
    assert _rules("import respx\n# fixtures\n") == ["respx-no-fixture"]
    assert _rules("import respx\n", fixtures=True) == []
    assert _rules("import respx\n", test=False) == []


def test_inline_response_payload_flagged() -> None:
    inline = 'import httpx\nresp = httpx.Response(200, json={"ok": True})\n'
    assert _rules(inline) == ["inline-response"]
    loaded = "import httpx\nresp = httpx.Response(200, json=load_fixture())\n"
    assert _rules(loaded) == []


def test_inline_response_local_name_payload_flagged() -> None:
    local = (
        "import httpx\n"
        "def test_x():\n"
        '    payload = {"ok": True}\n'
        "    httpx.Response(200, json=payload)\n"
    )
    assert _rules(local) == ["inline-response"]
    fixture_local = (
        "import httpx\n"
        "def test_x():\n"
        "    payload = load_fixture()\n"
        "    httpx.Response(200, json=payload)\n"
    )
    assert _rules(fixture_local) == []
    mixed = (
        "import httpx\n"
        "def test_x():\n"
        "    trade = load_trade()\n"
        "    trades = [trade]\n"
        "    httpx.Response(200, json=trades)\n"
    )
    assert _rules(mixed) == []


def test_respx_literal_payload_flagged() -> None:
    direct = 'import respx\nrespx.post("http://x", json={"ok": True})\n'
    assert _rules(direct, fixtures=True) == ["inline-response"]
    route = 'import respx\nrespx.route("http://x", content="body")\n'
    assert _rules(route, fixtures=True) == ["inline-response"]
    local = (
        "import respx\n"
        "def test_x():\n"
        '    payload = {"ok": True}\n'
        '    respx.post("http://x", json=payload)\n'
    )
    assert _rules(local, fixtures=True) == ["inline-response"]
    loaded = (
        "import respx\n"
        "def test_x():\n"
        "    payload = load_fixture()\n"
        '    respx.post("http://x", json=payload)\n'
    )
    assert _rules(loaded, fixtures=True) == []
    chained = 'import respx\nrespx.get("http://x").mock(json={"ok": True})\n'
    assert _rules(chained, fixtures=True) == ["inline-response"]


def test_bar_array_flags_unguarded_per_bar_read() -> None:
    src = (
        "from src.bt.strategies.dsl import strategy\n"
        "\n"
        "@strategy()\n"
        "def on_candle(ctx):\n"
        '    return ctx.ohlcv("SPY").close.to_array()\n'
    )
    assert _bar_array_rules(src) == ["bar-array"]


def test_bar_array_exempts_cached_reads() -> None:
    direct = (
        "from src.bt.strategies.dsl import strategy\n"
        "\n"
        "@strategy()\n"
        "def on_candle(ctx):\n"
        '    cache = ctx.shared.setdefault("k", {})\n'
        "    ts = ctx.timestamp\n"
        "    if ts in cache:\n"
        "        return cache[ts]\n"
        '    return ctx.ohlcv("SPY").close.to_array()\n'
    )
    caller = (
        "from src.bt.strategies.dsl import strategy\n"
        "\n"
        "@strategy()\n"
        "def on_candle(ctx):\n"
        '    cache = ctx.shared.setdefault("k", {})\n'
        "    if ctx.timestamp in cache:\n"
        "        return cache[ctx.timestamp]\n"
        "    return _reads(ctx)\n"
        "\n"
        "def _reads(ctx):\n"
        '    return ctx.ohlcv("SPY").close.to_array()\n'
    )
    assert _bar_array_rules(direct) == []
    assert _bar_array_rules(caller) == []


def test_bar_array_exempts_plot() -> None:
    src = (
        "from src.bt.strategies.dsl import strategy\n"
        "\n"
        "@strategy()\n"
        "def on_candle(ctx):\n"
        "    return plot(ctx)\n"
        "\n"
        "def plot(ctx):\n"
        '    return ctx.ohlcv("SPY").close.to_array()\n'
    )
    assert _bar_array_rules(src) == []


def test_bar_array_exempts_unreachable_helpers() -> None:
    src = (
        "from src.bt.strategies.dsl import strategy\n"
        "\n"
        "@strategy()\n"
        "def on_candle(ctx):\n"
        "    return None\n"
        "\n"
        "def _unused(ctx):\n"
        '    return ctx.ohlcv("SPY").close.to_array()\n'
    )
    assert _bar_array_rules(src) == []


def test_bar_array_exempts_day_stamp_guard() -> None:
    src = (
        "from src.bt.strategies.dsl import strategy\n"
        "\n"
        "@strategy()\n"
        "def on_candle(ctx):\n"
        "    day = _bar_day(ctx)\n"
        "    if prev.day == day:\n"
        "        return prev\n"
        "    return _closes(ctx)\n"
        "\n"
        "def _closes(ctx):\n"
        '    return ctx.ohlcv("SPY", "1d").close.to_array()\n'
    )
    assert _bar_array_rules(src) == []


def test_bar_array_unguarded_early_return_still_flagged() -> None:
    src = (
        "from src.bt.strategies.dsl import strategy\n"
        "\n"
        "@strategy()\n"
        "def on_candle(ctx):\n"
        "    n = len(ctx.shared)\n"
        "    if n == 0:\n"
        "        return None\n"
        "    return _closes(ctx)\n"
        "\n"
        "def _closes(ctx):\n"
        '    return ctx.ohlcv("SPY", "1d").close.to_array()\n'
    )
    assert _bar_array_rules(src) == ["bar-array"]


def test_ratchet_counts_and_baseline() -> None:
    baseline = {"arity": 0, "no-mock": 2}
    assert POLICY.ratchet_regressions({}, baseline) == ()
    assert POLICY.ratchet_regressions({"arity": 1}, baseline) == ("arity",)
    assert POLICY.ratchet_regressions({"no-mock": 2}, baseline) == ()
    assert POLICY.ratchet_regressions({"no-mock": 3}, baseline) == ("no-mock",)
    assert POLICY.ratchet_regressions({"parse": 1}, baseline) == ("parse",)


def test_baseline_round_trip() -> None:
    baseline = POLICY.baseline_from_counts({"arity": 2})
    assert baseline["arity"] == 2
    assert baseline["parse"] == 0
    text = POLICY.serialize_baseline(baseline)
    assert POLICY.parse_baseline(text) == baseline


def test_gate_ratchet_and_update_baseline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_tree(tmp_path, {"src/app.py": "def f(a, b, c, d):\n    pass\n"})
    assert POLICY.main([str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "src/app.py:1: arity" in out
    assert "baseline: FAIL" in out
    assert POLICY.TEST_LOC_HINT not in out
    assert POLICY.main([str(tmp_path), "--update-baseline"]) == 0
    capsys.readouterr()
    baseline = POLICY.load_baseline(tmp_path / "scripts" / "policy_baseline.json")
    assert baseline["arity"] == 1
    assert baseline["parse"] == 0
    assert POLICY.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "src/app.py:1: arity" in out
    assert "baseline: ok" in out


def test_empty_scan_fails_loudly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert POLICY.main([str(tmp_path)]) == 1
    assert "empty scan" in capsys.readouterr().out
    _write_tree(tmp_path, {"scripts/thing.py": "VALUE = 1\n"})
    assert POLICY.main([str(tmp_path)]) == 1
    assert "no src/ directory" in capsys.readouterr().out


def test_changed_filter_keeps_global_ratio(tmp_path: Path) -> None:
    _write_tree(
        tmp_path,
        {
            "src/a.py": "def a(x, y, z, w):\n    pass\n",
            "src/b.py": "def b(x, y, z, w):\n    pass\n",
            "src/tests/test_t.py": "def t():\n    pass\n",
        },
    )
    full = POLICY.scan(tmp_path)
    scoped = POLICY.scan(tmp_path, changed=frozenset({"src/a.py"}))
    assert [v.rel for v in scoped.violations] == ["src/a.py"]
    assert len(full.violations) == 2
    assert scoped.total_loc == full.total_loc
    assert scoped.test_loc == full.test_loc


def test_changed_summary_marks_tree_wide_ratio(tmp_path: Path) -> None:
    _write_tree(tmp_path, {"src/a.py": "VALUE = 1\n"})
    report = POLICY.scan(tmp_path)
    health = POLICY.evaluate(report, {}, "HEAD~1")
    line = POLICY.summary_line(report, health)
    assert "changed vs HEAD~1" in line
    assert "tree-wide" in line


def test_parse_args_flags(tmp_path: Path) -> None:
    options = POLICY.parse_args([str(tmp_path), "--changed", "HEAD~1", "--report"])
    assert options.root == tmp_path
    assert options.changed == "HEAD~1"
    assert not options.update_baseline
    assert options.report


def test_fixture_dir_evidence_requires_real_files(tmp_path: Path) -> None:
    _write_tree(tmp_path, {"src/pkg/tests/test_respx.py": "import respx\n# fixtures\n"})
    empty = tmp_path / "src" / "pkg" / "tests" / "fixtures"
    empty.mkdir(parents=True)
    report = POLICY.scan(tmp_path)
    assert [v.rule for v in report.violations] == ["respx-no-fixture"]
    (empty / "payload.json").write_text("{}\n", encoding="utf-8")
    assert POLICY.scan(tmp_path).violations == ()


def test_fixture_dir_under_nearest_tests_ancestor(tmp_path: Path) -> None:
    _write_tree(
        tmp_path,
        {
            "src/pkg/tests/sub/test_respx.py": "import respx\n",
            "src/pkg/tests/fixtures/payload.json": "{}\n",
        },
    )
    assert POLICY.scan(tmp_path).violations == ()


def test_imported_conftest_with_fixtures_evidence(tmp_path: Path) -> None:
    _write_tree(
        tmp_path,
        {
            "src/pkg/tests/test_x.py": (
                "import respx\n"
                "from src.other.tests.conftest import helper\n"
                "respx.get('http://x')\n"
            ),
            "src/other/tests/conftest.py": (
                "from pathlib import Path\n"
                'FIXTURES = Path(__file__).parent / "fixtures"\n'
            ),
            "src/other/tests/fixtures/data.json": "{}\n",
        },
    )
    assert POLICY.scan(tmp_path).violations == ()


def test_package_breakdown_and_report(tmp_path: Path) -> None:
    _write_tree(
        tmp_path,
        {
            "src/pkg/app.py": "VALUE = 1\nVALUE2 = 2\n",
            "src/pkg/tests/test_app.py": "def t():\n    pass\n",
            "src/other/app.py": "VALUE = 3\n",
        },
    )
    report = POLICY.scan(tmp_path)
    assert [stat.name for stat in report.packages] == ["src/pkg"]
    assert report.packages[0].test_loc == 2
    assert report.packages[0].total_loc == 4
    assert "src/pkg" in POLICY.package_breakdown_line(report)
    assert report.top_tests == (("src/pkg/tests/test_app.py", 2),)
    assert "test_app.py" in POLICY.top_tests_line(report)


def test_scan_reports_ratio_and_violations(tmp_path: Path) -> None:
    _write_tree(
        tmp_path,
        {
            "src/a.py": "def a():\n    pass\n",
            "src/tests/test_a.py": "def b():\n    pass\n",
        },
    )
    report = POLICY.scan(tmp_path)
    assert report.test_loc == 2
    assert report.total_loc == 4
    assert not POLICY.ratio_ok(report.test_loc, report.total_loc)
    assert report.violations == ()


def test_ratio_failure_prints_assertion_hint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    failing = tmp_path / "failing"
    passing = tmp_path / "passing"
    _write_tree(
        failing,
        {
            "src/mod.py": "VALUE = 1\n",
            "src/tests/test_x.py": "def t():\n    pass\n    pass\n",
        },
    )
    _write_tree(
        passing,
        {
            "src/mod.py": "VALUE1 = 1\nVALUE2 = 2\nVALUE3 = 3\nVALUE4 = 4\n",
            "src/tests/test_x.py": "VALUE = 1\n",
        },
    )
    assert POLICY.main([str(failing)]) == 1
    out = capsys.readouterr().out
    assert POLICY.TEST_LOC_HINT in out
    assert "docs/plans/assertions/BRIEF.md" in out
    assert POLICY.main([str(passing)]) == 0
    out = capsys.readouterr().out
    assert POLICY.TEST_LOC_HINT not in out
