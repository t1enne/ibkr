"""`bt combo` command registration, options and CLI input validation.

Goal: prove the command is mounted on the bt group, exposes the mirrored options
(including ``--format``), emits one JSON document with no ANSI on ``-F json``,
and rejects non-ISO dates / out-of-range workers before touching the filesystem
or candle DB.
Methodology: ``CliRunner`` over the real command group with no-ops avoided: the
error paths abort before any JSON read, and ``--help`` needs no inputs.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from src.bt.cli import bt_group


def test_combo_is_registered_with_all_options_including_format_flag() -> None:
    assert "combo" in bt_group.commands
    result = CliRunner().invoke(bt_group, ["combo", "--help"])
    assert result.exit_code == 0, result.output
    for flag in (
        "--weights",
        "--start",
        "--end",
        "--benchmark",
        "--workers",
        "--format",
        "-F",
    ):
        assert flag in result.output
    assert "text|json" in result.output


@pytest.mark.parametrize(
    ("extra", "needle"),
    [
        (["--start", "not-a-date"], "not an ISO date (YYYY-MM-DD)"),
        (["--end", "2024-13-40"], "not an ISO date (YYYY-MM-DD)"),
        (["--workers", "99"], "is not in the range"),
    ],
)
def test_bad_option_values_are_usage_errors(
    tmp_path: Path, extra: list[str], needle: str
) -> None:
    run = tmp_path / "run.json"
    run.write_text("{}")
    result = CliRunner().invoke(bt_group, ["combo", str(run), *extra])
    assert result.exit_code == 2, result.output
    assert needle in result.output


def test_combo_requires_at_least_one_run_path() -> None:
    result = CliRunner().invoke(bt_group, ["combo"])
    assert result.exit_code == 2, result.output


def test_combo_wires_options_and_plain_style_into_render_combo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.shared.style import PLAIN

    run = tmp_path / "run.json"
    run.write_text("{}")
    seen: list[dict[str, object]] = []

    def _fake(
        paths, weights_spec, start, end, benchmark, workers, style=None
    ) -> list[str]:
        seen.append(
            {
                "paths": tuple(paths),
                "weights_spec": weights_spec,
                "start": start,
                "end": end,
                "benchmark": benchmark,
                "workers": workers,
                "style": style,
            }
        )
        return ["ok"]

    monkeypatch.setattr("src.bt.combo.render_combo", _fake)
    runner = CliRunner()
    result = runner.invoke(
        bt_group,
        [
            "combo",
            str(run),
            "--weights",
            "1",
            "--start",
            "2024-01-01",
            "--end",
            "2024-02-01",
            "--benchmark",
            "QQQ",
            "--workers",
            "2",
        ],
    )
    assert result.exit_code == 0, result.output
    assert result.output == "ok\n"
    assert seen[-1] == {
        "paths": (run,),
        "weights_spec": "1",
        "start": "2024-01-01",
        "end": "2024-02-01",
        "benchmark": "QQQ",
        "workers": 2,
        "style": PLAIN,
    }

    result = runner.invoke(bt_group, ["combo", str(run)])
    assert result.exit_code == 0, result.output
    assert seen[-1] == {
        "paths": (run,),
        "weights_spec": None,
        "start": None,
        "end": None,
        "benchmark": "SPY",
        "workers": None,
        "style": PLAIN,
    }


def test_combo_json_format_emits_one_clean_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: ``-F json`` skips the text renderer and emits valid JSON."""
    import json

    run = tmp_path / "run.json"
    run.write_text("{}")

    def _fake_json(*_args: object) -> dict[str, object]:
        return {"performance": [], "monthly": []}

    def _boom(*_args: object, **_kwargs: object) -> list[str]:
        raise AssertionError("text renderer must not run for -F json")

    monkeypatch.setattr("src.bt.combo.render_combo_json", _fake_json)
    monkeypatch.setattr("src.bt.combo.render_combo", _boom)
    result = CliRunner().invoke(bt_group, ["combo", str(run), "-F", "json"])
    assert result.exit_code == 0, result.output
    assert "\x1b" not in result.output
    assert json.loads(result.output) == {"performance": [], "monthly": []}
