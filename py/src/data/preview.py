"""`data preview` command — dry-run gap analysis without downloading.

Owns the preview orchestration (previously buried in the `sync` module).
Imports gap primitives from the ibkr layer and symbol resolution from
`symbols` — it never imports from `sync`.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from datetime import date, datetime

import click

from src.data._shared import display_preview, resolve_symbol_list
from src.data.ibkr.candles import (
    _merge_and_sort_gaps,
    calculate_gaps,
    find_internal_gaps,
    get_existing_range,
)
from src.data.symbols import resolve_symbols
from src.data.types import (
    CandleWindow,
    FetchPlan,
    ISymbol,
    PreviewResult,
    SymbolRequest,
)
from src.shared.cli import TypedCommand

# ── Preview orchestration ──────────────────────────────────────


async def preview(
    symbols: SymbolRequest,
    window: CandleWindow,
) -> PreviewResult:
    """Dry-run: show what gaps exist without making any API fetch calls.

    Resolves symbols, checks existing DB data, calculates gap plans.
    No candles are fetched — this is a pure preview.

    Args:
        symbols: Tickers to preview plus their venue (``None`` = US path)
        window: Requested fetch window (venue is refined per resolved symbol)

    Returns:
        PreviewResult with per-symbol FetchPlans and total gap count.
    """
    resolved = await resolve_symbols(list(symbols.tickers), symbols.exchange)
    from_dt = window.from_datetime
    to_dt = window.to_datetime
    assert from_dt is not None, "preview needs a start bound"
    assert to_dt is not None, "preview needs an end bound"

    async def _plan_for(symbol: ISymbol) -> FetchPlan:
        oldest, newest = await get_existing_range(symbol.ticker)
        sym_window = replace(window, market=symbol.market)
        edge_gaps = calculate_gaps(sym_window, (oldest, newest))
        internal_gaps = await asyncio.to_thread(
            find_internal_gaps, symbol.ticker, sym_window, 48.0
        )
        all_gaps = _merge_and_sort_gaps(edge_gaps + internal_gaps)
        return FetchPlan(
            ticker=symbol.ticker,
            conid=symbol.conid,
            gaps=all_gaps,
        )

    plans = await asyncio.gather(*[_plan_for(s) for s in resolved])

    total_gaps = sum(len(p.gaps) for p in plans)
    return PreviewResult(
        resolved=len(resolved),
        total_gaps=total_gaps,
        plans=plans,
    )


# ── Command ────────────────────────────────────────────────────


@dataclass(frozen=True)
class PreviewCli:
    """Click payload for ``data preview`` (field names == click parameter names)."""

    symbols: tuple[str, ...]
    universe: tuple[str, ...]
    from_date: str
    to_date: str | None


@click.command(name="preview", cls=TypedCommand)
@click.argument("symbols", nargs=-1, required=False)
@click.option(
    "--universe",
    "-U",
    multiple=True,
    help="Universe/strategy file PATH (repeatable, or as a *.json positional).",
)
@click.option(
    "--from", "-f", "from_date", required=True, help="Start date (YYYY-MM-DD)"
)
@click.option("--to", "-t", "to_date", help="End date (YYYY-MM-DD)")
def preview_cmd(args: PreviewCli) -> None:
    """Preview what gaps exist without downloading.

    Shows both fetch gaps (missing data that would be downloaded)
    and gaps >48h in existing data.
    """
    symbols_list = resolve_symbol_list(args.symbols, args.universe)
    f_date = date.fromisoformat(args.from_date)
    t_date = date.fromisoformat(args.to_date) if args.to_date else None
    to_dt = datetime.combine(t_date, datetime.max.time()) if t_date else datetime.now()
    window = CandleWindow(
        from_datetime=datetime.combine(f_date, datetime.min.time()),
        to_datetime=to_dt,
    )

    async def _run() -> PreviewResult:
        return await preview(symbols_list, window)

    result = asyncio.run(_run())
    display_preview(result, args.from_date, args.to_date)


def register(group: click.Group) -> None:
    """Register this command onto the data group."""
    group.add_command(preview_cmd)
