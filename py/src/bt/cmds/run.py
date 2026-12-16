"""`bt run` command."""

from __future__ import annotations

import json
import os

import click

from src.bt.cmds._shared import (
    FILL_NEXT_BAR_HELP,
    _json_default,
    parse_max_gap,
    resolved_bt_config,
)


@click.command(name="run")
@click.argument("strategy_file", type=click.Path(exists=True))
@click.option(
    "--format",
    "-F",
    "fmt",
    type=click.Choice(["jsonl", "json", "text", "plot"]),
    default="text",
    help="Output format: jsonl (equity curve lines), json (full result), "
    "text (summary), or plot (chart payload inline for dashboards). Trade "
    "list gated by --trades (default off).",
)
@click.option(
    "-o",
    "--output",
    "output",
    type=click.Path(dir_okay=False, path_type=str),
    default=None,
    help="Write output to FILE instead of stdout (any format).",
)
@click.option(
    "--plot",
    "plot",
    is_flag=True,
    default=False,
    help="Run the backtest then open the Streamlit dashboard over the result.",
)
@click.option(
    "--trades",
    "trades",
    is_flag=True,
    default=False,
    help="Include the full trade list in the output.",
)
@click.option(
    "--max-gap",
    "max_gap",
    type=str,
    default=None,
    help="Max tolerated gap between consecutive bars (e.g. '7d', '168h', "
    "'1w'; default 4d/96h). 'off' disables the data-integrity gap check.",
)
@click.option(
    "--no-plot-spec",
    "no_plot_spec",
    is_flag=True,
    default=False,
    help="Skip the strategy's declarative plot spec (candlesticks only). "
    "Also suppressed when IBKR_PLOT_SPEC=0.",
)
@click.option(
    "--fill-next-bar/--no-fill-next-bar",
    "fill_next_bar",
    default=None,
    help=FILL_NEXT_BAR_HELP,
)
def run(
    strategy_file: str,
    fmt: str,
    output: str | None,
    plot: bool,
    trades: bool,
    max_gap: str | None,
    no_plot_spec: bool,
    fill_next_bar: bool | None,
):
    """Run a backtest from a strategy JSON config file.

    STRATEGY_FILE: JSON config with symbols, dates, strategy params.

    --plot runs the backtest then launches the Streamlit dashboard over the
    result (overrides --format/--output); the dashboard always gets the full
    trade set (chart markers need it).

    --trades (default off) gates the trade LIST in every format.
    Off, the list is omitted but the trade COUNT is always reported (text
    keeps the ``Trades`` header with a one-line note; json/jsonl/plot carry a
    top-level ``trade_count``).

    When the strategy defines a module-level ``plot(ctx, params)``, its
    declarative spec is included in the plot payload; ``--no-plot-spec`` (or
    IBKR_PLOT_SPEC=0) suppresses it.

    Output:
      text  — human-readable summary table.
      json  — full structured result as one JSON document (metrics, trades,
              equity curve, benchmarks).
      jsonl — equity curve points as JSON lines, then a final metrics+trades
              record.
      plot  — one JSON document of metrics, per-symbol candle bars, and
              trades, sized for candlestick dashboards.
    """
    from src.bt import (
        get_backtest_results_analysis,
        load_strategy,
        run_backtest_results,
    )
    from src.bt.dashboard import launch_dashboard
    from src.bt.output import (
        render_plot_json,
        render_result_json,
        render_result_jsonl,
    )

    config = load_strategy(strategy_file)
    config = resolved_bt_config(config, fill_next_bar)
    results = run_backtest_results(config, max_gap=parse_max_gap(max_gap))
    spec = _plot_spec_enabled(no_plot_spec)
    if plot:
        launch_dashboard(render_plot_json(results, plot=spec))
        return
    if fmt == "plot":
        payload = render_plot_json(results, plot=spec, include_trades=trades)
    elif fmt == "json":
        payload = render_result_json(results, include_trades=trades)
    elif fmt == "jsonl":
        lines = render_result_jsonl(results, include_trades=trades)
        text = "\n".join(json.dumps(line, default=_json_default) for line in lines)
        _emit(text + "\n", output)
        return
    else:
        click.echo(
            get_backtest_results_analysis(
                results.pf,
                benchmark_curves=results.benchmark_curves,
                include_trades=trades,
            )
        )
        return
    _emit(json.dumps(payload, indent=2, default=_json_default), output)


def _emit(text: str, output: str | None) -> None:
    """Write text to an output file if given, else stdout."""
    if output:
        with open(output, "w") as fh:
            fh.write(text)
    else:
        click.echo(text)


def _plot_spec_enabled(no_plot_spec: bool) -> bool:
    """Whether the strategy's declarative plot spec is included in payloads.

    Off via ``--no-plot-spec`` or ``IBKR_PLOT_SPEC=0`` (belt-and-braces for
    non-interactive callers that must not pay for, or emit, plot geometry).
    """
    return not (no_plot_spec or os.environ.get("IBKR_PLOT_SPEC") == "0")


def register(group: click.Group) -> None:
    """Register this command onto the bt group."""
    group.add_command(run)
