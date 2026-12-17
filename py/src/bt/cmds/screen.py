"""`bt screen` command — run a real strategy through the engine and surface
its current-bar (manual-trade) intent, including explicit close signals.

A screen is a backtest whose *intent* is surfaced, not whose fills matter: the
strategy's own ``on_candle`` runs over the configured feed, the engine's signal
observer captures every fresh emission before ``_finalize`` discards it, and the
driver projects per-symbol posture into a recency-ordered table (``text``) or a
stable machine-readable intent document (``json``) for live-trading consumption.
Signals are ordered by signal bar timestamp descending (newest first,
signal-less rows last), tie-break score descending then symbol.

Held lots are reported FIRST, by default: the lots the engine's ``_finalize``
flattened at the window's final bar (engine fills, not strategy intent). They
share the ``--trades`` record shape but are never gated by that flag.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import click

from src.bt.cmds._shared import _json_default, parse_max_gap
from src.bt.table import render_from_dicts

if TYPE_CHECKING:
    from src.bt.screen.run_strategy import ScreenRow, ScreenRun

#: Column order for the printed table: the executable fields of the posture-
#: setting signal, so the row is an order ticket, not a metric sheet. ``date``
#: is the bar the signal fired on (a stale/retained setup shows an old date).
#: Rows are ordered newest ``date`` first (no-signal rows last), tie-break
#: score descending then symbol — not by score. ``price`` is the signal-time
#: price; ``qty`` absolute shares (0 = engine-sized); ``sl``/``tp`` blank when
#: the strategy set none.
TABLE_COLS = [
    "symbol",
    "action",
    "score",
    "price",
    "qty",
    "sl",
    "tp",
    "date",
    "signals",
]

#: Column order for the ``--trades`` table AND the always-on held table (the
#: lots ``_finalize`` flattened at window end). Entry and exit stamps make a lot
#: visible; the engine's final-bar flatten is why every held exit is present.
#: Held rows are ordered newest ``entry_time`` first (tie-break symbol);
#: ``--trades`` rows keep the engine's fill order.
TRADE_COLS = [
    "symbol",
    "position",
    "qty",
    "entry_time",
    "entry_price",
    "exit_time",
    "exit_price",
    "pnl",
    "close_reason",
]


@click.command(name="screen")
@click.argument("strategy_file", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--warmup",
    "-w",
    type=int,
    default=None,
    show_default=False,
    help="Trailing history to load in days (default: the config's warmup). "
    "A screen only needs enough bars to warm the strategy + display indicators, "
    "never the config's multi-year backtest span.",
)
@click.option(
    "--max-age",
    "-a",
    type=int,
    default=5,
    show_default=True,
    help="Only report postures whose setting bar is within N days of the "
    "symbol's own latest bar. 0 = no limit.",
)
@click.option(
    "--format",
    "-F",
    "fmt",
    type=click.Choice(["text", "json"]),
    default="text",
    help="Output format: text (ranked table) or json (machine-readable intent "
    "for a live trading system; actionable long/short/close signals only).",
)
@click.option(
    "--max-gap",
    "max_gap",
    type=str,
    default=None,
    help="Max tolerated bar gap (e.g. '7d'; default 4d/96h). 'off' disables.",
)
@click.option(
    "--trades",
    "trades",
    is_flag=True,
    default=False,
    help="Include the run's executed trades (open -> close); default off.",
)
def screen(
    strategy_file: str,
    warmup: int | None,
    max_age: int,
    fmt: str,
    max_gap: str | None,
    trades: bool,
) -> None:
    """Run a strategy and surface its current-bar intent (opens AND closes).

    STRATEGY_FILE: the same JSON strategy config a ``bt run`` consumes. The
    strategy module runs over its configured feed; each symbol's latest emitted
    intent is projected as an action + score (1.0 = fresh on the newest bar,
    0.8 = an older/retained setup). Actions are ``long``/``short`` (open or
    reorient), ``close`` (explicit exit) and ``flat`` (no signal — text only).
    Signals are ordered by signal bar timestamp descending (newest first,
    signal-less rows last), tie-break score descending then symbol. Held lots
    are ordered by ``entry_time`` descending, tie-break symbol.

    Each row prints the setting signal's executable fields — signal-time price,
    qty, stop-loss, take-profit, and the bar it fired on — so the table is a
    ticket, not a metric sheet. Output is an intent rank only: screens never
    trade, so a high score means "the condition fired", not "expected profit"
    (pre-cost by design).

    ``-F json`` emits only actionable (``long``/``short``/``close``) rows with
    the same executable fields plus ``position_id``/``tag``, so a live layer
    can act without replaying the engine. The payload always carries ``held``
    — the lots ``_finalize`` flattened at window end (engine fills, not
    strategy intent) — immediately before ``signals``.

    ``--trades`` (default off) additionally surfaces the run's executed trades:
    a second text table after the intent table, or a ``trades`` key in the json
    payload. The screen runs the real engine, so these are its fills — the
    final-bar ``_finalize`` flatten included, not strategy intent.
    """
    from src.bt.output import trade_json
    from src.bt.screen.run_strategy import (
        render_screen_json,
        run_screen_from_strategy,
    )

    run = run_screen_from_strategy(
        strategy_file,
        max_age_days=max_age or None,
        include_trades=trades,
        warmup_days=warmup,
        max_gap=parse_max_gap(max_gap),
    )

    if fmt == "json":
        payload: dict[str, object] = dict(
            render_screen_json(run, strategy=strategy_file)
        )
        if trades:
            payload["trades"] = [trade_json(t) for t in run.trades]
        click.echo(json.dumps(payload, indent=2, default=_json_default))
        return

    for line in _render_text(run, trades=trades):
        click.echo(line)


def _render_text(run: ScreenRun, *, trades: bool) -> list[str]:
    """ScreenRun -> the text output's lines (pure; no ``click.echo`` inside).

    Fixed block order: the held table (only when the window ended holding), the
    intent table (or the empty-run notice), then the optional executed-trade
    table. Row order is inherited from ``run``: held and signals are newest
    first (see ``ScreenRun``), trades keep the engine's fill order. Split out
    of :func:`screen` so the held branch is unit-testable without a DB or a
    live run.
    """
    # Imported here (not module top) to avoid a circular import: src.bt imports
    # the cli, which imports this command, before ``Backtest`` is exported.
    from src.bt.screen.run_strategy import trade_table_row

    lines: list[str] = []
    # Held lots first: the engine's flattened book, named as such so it is not
    # read as strategy intent. Nothing extra when the window ended flat.
    if run.held:
        lines.append("Held at end of window (engine flattened):")
        lines.extend(_table_lines(TRADE_COLS, [trade_table_row(t) for t in run.held]))
        lines.append("")
    table_rows = [_ticket_row(r) for r in run.rows]
    if not table_rows:
        lines.append("No recent signals.")
    else:
        lines.extend(_table_lines(TABLE_COLS, table_rows))
    if trades:
        lines.extend(_trade_block([trade_table_row(t) for t in run.trades]))
    return lines


def _trade_block(rows: list[dict[str, str]]) -> list[str]:
    """The executed-trade table block (blank-line separated; empty if no rows)."""
    if not rows:
        return []
    return ["", *_table_lines(TRADE_COLS, rows)]


def _table_lines(columns: list[str], rows: list[dict[str, str]]) -> list[str]:
    """The ONE aligned-table formatting path (held and executed tables share it)."""
    return render_from_dicts(columns, rows, align="<")


def _ticket_row(r: ScreenRow) -> dict[str, str]:
    """One screen row -> the signal's executable fields (blank on non-signal)."""
    # Posture-stale on purpose: ``date`` shows the LAST posture-setting bar
    # (where the signal actually fired), not newest tape, so retained reason
    # strings can't be read as fresh signals.
    return {
        "symbol": r.symbol,
        "action": r.action,
        "score": f"{r.score:.3f}",
        "price": _num(r.price),
        "qty": _num(r.qty),
        "sl": _num(r.stop_loss),
        "tp": _num(r.take_profit),
        "date": str(r.sig_ts) if r.sig_ts is not None else str(r.ts),
        "signals": ", ".join(r.signals),
    }


def _num(v: float | None) -> str:
    """Price/level float -> fixed decimals; None renders blank (no sl/tp)."""
    return "" if v is None else f"{v:.2f}"


def register(group: click.Group) -> None:
    """Register this command onto the bt group."""
    group.add_command(screen)
