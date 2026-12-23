---
name: backtester
description: Backtest quantitative trading strategies independently — create JSON configs, write custom strategies, run backtests, and interpret results. Use when asked to "backtest a trading strategy", "test a pairs trade", "run a backtest", "create a strategy", or "evaluate a trading idea".
allowed-tools: Bash(uv:*), Bash(cd:*), Bash(find:*), Bash(cat:*), Bash(ls:*), Bash(grep:*), Read, Write, Edit
---

# IBKR Backtesting — Standalone Agent Skill

Full backtesting agent for the IBKR PY quantitative trading toolkit. Design, implement, and run strategy backtests end-to-end.

## Hard rules (read first)

1. **Never test a strategy.** Strategies, `strats/*.json`, research scripts and
   sweeps are exempt from `AGENTS.md`'s test rule. No `test_<strategy>.py`, no
   strategy fixtures. Tests cover _engine_ code only (indicators, metrics,
   sizing, risk, portfolio). Validate strategies by **running** them.
2. **`bt sweep` / `bt split` / `bt optimize` before any script.** Grid, IS/OOS
   and walk-forward questions all have a subcommand. A hand-rolled
   candle-load + grid-loop + `run()` harness is forbidden; that is `bt sweep`
   (`bt optimize` if folds must also validate OOS). Custom scripts only when
   the task exceeds this surface — say so first.
3. **Never filter or re-derive output.** No `grep`/`head`/`tail` over a report,
   no recomputing a metric in scratch code. Risk lives in the tail (kurtosis,
   skewness, stability, per-symbol draws, worst-DD). If you cut rows, name them.
4. **Don't add config fields or modules** to work around a missing capability —
   check the DSL surface and the `bt` subcommands first.

## Workflow

The **strategy development lifecycle** below is mandatory. Do not skip stages,
and do not grow scope before the current stage is signed off.

### Stage 0 — Prove the edge with IC, then minimum parameters

**Quantify the edge before writing anything.** A theory is a claim about
predictive edge; until that claim is measured it is an assertion. Before a
strategy config or module exists, write a research script (fine to write and
run — leave no output files on disk, report the numbers) that computes the
theory's information coefficient (IC):

- **IC against forward returns, at the holding horizon the theory implies.**
  Cross-sectional theories: rank (Spearman) correlation of the signal against
  forward returns, per bar, across the dev universe — then aggregate the series
  of per-bar ICs. Time-series (single-instrument) theories: the same
  correlation on the signal's own forward-return series, reported the same way.
- **Report the numbers, do not assert them:** mean IC; its t-stat / IC
  information ratio over time; sign stability across sub-periods of the window;
  IC decay across forward horizons (does the edge exist at the horizon the
  strategy would hold?); and turnover / tail character (how often the signal
  flips, how much of the edge sits in a few extreme bars).
- **Gate — no proven IC, no config.** A theory that cannot show a clearly
  positive mean IC, with significance that clears noise and a stable sign
  across sub-periods, has NO EDGE TO CHASE: stop there, kill the idea, do not
  write a config. The significance bar is a user-set gate, written as-is — not
  a measured stat to re-derive (same convention as the Sharpe > 1.5 gate).

Precedent: `scripts/analysis/fundamental_ic.py` — a cross-sectional, PIT
fundamental IC study (per-bar rank IC, horizon decay).

**Then minimum parameters.** Use **as few params as possible**. Before adding
any param, stop and ask: _can the signal generation be rewritten so this param
is unnecessary?_

A param is a fitted degree of freedom. Every one you add trades robustness for
`sweep` surface and invites curve-fit. Prefer:

- Rewriting the signal condition (structural change) over thresholding a new knob.
- Hard-coded structural constants (e.g. "close above 200d SMA") over tunable `**params`.
- Deriving a value from data (ATR-scaled, percentile-ranked) over an absolute number.

Hard-coding a structural constant is allowed and encouraged; adding a param to
absorb a bad signal is not. State the justification when you do add a param.

**Doctrine — archetype first, leading edge, dynamic sizing (Stage 0, before
any run).** Declare the archetype in the module docstring (no config field
exists — don't invent one): **Mean Reversion, Trend, or Arbitrage**
(relative-value/pairs/spread). Rules must match it: MR fades extremes toward a
level/mean (POC, VWAP, bands, z-scores) and exits on normalization; Trend
enters on alignment/breakout momentum and exits on alignment decay/flip; Arb
trades linked legs as a unit on relative mispricing. Mixed signals: name the
dominant (exit) archetype — it governs the hold. Archetype-mismatched rules
are design smells.

**VIX is the only leading indicator.** Price-derived indicators (EMA, RSI,
MACD, price/distance z-scores, VP/POC, return entropy…) lag or coincide —
they confirm, time, and exit; they do not predict. VIX (implied vol,
forward-looking) may lead/gate/regime-condition entries. Build the leading
edge from VIX/macro/fundamental context where available; never claim another
indicator leads.

**Dynamic params almost always win.** Prefer score→size over binary filters +
fixed size: assign a score from bands, distances, fundamentals, or macros,
then damp or amplify position size with it (gate only at score extremes).
Binary is fine to arm/confirm a signal; the score scales size. Static
thresholds/sizes are fitted degrees of freedom; a continuous band→score→size
map uses the regime and degrades gracefully — one score map replaces many
static thresholds, so justify each score input (minimum-params payoff).
Structural caps (max size, cash) still bind.

**Self-observing sizing — the strategy watches its own results.** A strategy
should observe its OWN recent realized performance and feed it back into
position size. Keep a small rolling record of its own closed trades / equity
path in `ctx.shared` (stateful DSL — minted fresh per run/window, so it is
split/sweep-safe) and expose at least these observations:

- **Drawdown** — distance from the strategy's own rolling equity peak.
- **Realized volatility** — dispersion of its own recent per-trade or per-bar returns.
- **MFE capture** — realized P&L as a fraction of max favorable excursion: is the exit giving profit back?
- **Win rate** — hit rate over the last N closed trades.

Map those observations into a **continuous size multiplier**, in the same
spirit as score→size above: damp when its own recent record is poor (deep own
DD, high own vol, low capture, cold win rate) and restore — or amplify up to a
structural cap — when the record is strong. Rules:

- **Size only.** The multiplier never sets direction, entry or exit; it scales
  a signal that already passed its own rules. Never a binary veto.
- **Backward-looking, never a leading edge.** Realized own-performance is
  price-derived — it does not predict. It may only damp/amplify size, never
  gate entries as if it were a forecast.
- **Floor the multiplier above zero.** A looping de-risk (multiplier → 0, no
  trades, no new observations) starves the feedback; the window must be long
  enough that one loss does not shut the strategy down.
- **Structural caps still bind** (max size, cash, cohort scale).

### Stage 1 — Develop on 10 symbols, 2 years

Write the strategy config with **`symbols` = 10 instruments** and a trading
window of **2 years**. That is the development sample. Stage 0 already proved
the raw signal; the config now has to show the edge survives fills, costs and
portfolio constraints on a sample wide enough for signal-to-noise to be
readable — a 1-symbol, 1-year run reports mostly noise, so its Sharpe barely
answers anything.

When the run completes, **spawn a specialized subagent to trade-review the run
(`quant`, `trader`, or `reviewer`)**. The review stress-tests the **idea**, not the
run: mechanical correctness (rules faithful? lookahead/off-by-one? arm/entry/exit
as stated?) is a one-line gate — verdict + counts, decisive bar if it fails —
not the body. The body asks: are holds matched to the episode the entry
presupposes (flag trades closed in a bar or two against a longer-lived regime
as too short/too tight/whipsawed out), what did MFE/MAE capture vs give back,
where is DD concentrated, what single regime assumption kills the idea, and is
the trigger noisy/stale? Archetype mismatch and static-where-dynamic-would-do
(Stage 0 doctrine) are standing proposal candidates. It ends with **ranked, mandatory improvement proposals
(max ~5)**: change → mechanism → minimal param cost → how to test next
(`bt run`/`sweep`/`split`) → expected capture/DD effect. Per-trade detail only
where it serves capture analysis. Full doctrine: the reviewer agent definition.

Report the gate verdict, capture/DD findings, and proposals; **do not proceed
until the user approves the entries and exits.**

**Validation gate — find edge before splitting.** Search first: `bt run`/`sweep`
(or `optimize`'s IS tune) on the development window until canonical-report
Sharpe > 1.5. Only then spend splits/OOS validation (`bt split` folds,
expand-and-validate). Below 1.5 keep searching (sweeps, ablations, design
changes) or kill/refine — splitting a Sharpe <1.5 variant validates noise.
Sequence: Stage 1 fidelity/trade review → search to Sharpe > 1.5 → split
validation → expansion classification. The gate waives nothing else:
Scaled/Rejected = 0 credibility, honestly reported Kurt/DD/PF, and Stage 1
per-trade review still bind. `1.5` is a user-set gate, written as-is — not a
measured stat to re-derive.

### Recovery from a losing run — diagnose, flip-test, pivot, or kill

A loser (negative expectancy / poor `bt run`) is evidence, not a tuning
prompt. Never silently discard it, and never sweep params to rescue it. Work
this loop in order; do not expand (Stage 2) from a losing or unapproved run.

1. **Diagnose before changing anything.** Read the full `bt run` output —
   never `grep`/`head`/filter it, never re-derive metrics (Hard rules).
   Split the loss by: long vs short; per-symbol; regime/period; drawdown
   concentration; hold time vs the episode the entry presupposes; MFE/MAE
   capture vs giveback; entry/exit timing; whipsaw/churn; and costs, scaling,
   and rejected fills. State one falsifiable hypothesis for the loss
   ("X causes it because Y; if X is removed/changed, Z should follow").
   No hypothesis, no change. This extends the Stage 1 trade-review body.
2. **Sign-flip diagnostic — only if step 1 suggests the signal is
   systematically backwards.** Invert direction/score/threshold and run
   `bt run` as a diagnostic only: same params, same window, 10 symbols, 2y.
   If the inverted signal wins and clears the Sharpe > 1.5 validation gate
   above, validate IS/OOS with `bt split` before believing it — a sign error
   found by flipping is a hypothesis, not an edge. Do not flip (record this
   in the fail note) when losses are at
   noise level, when costs/fills dominate either direction, or when the
   apparent gain is a plausible artifact of this dev window.
3. **Signal research pivot — if diagnosis and flip test do not explain or
   rescue it.** Return to Stage 0: redeclare Mean Reversion / Trend /
   Arbitrage; VIX is the only leading indicator, price-derived indicators
   only confirm/time/exit. Try a different signal family, trigger, or exit
   thesis — minimum new params, prefer dynamic score→size over binary
   filters. Each pivot is a new hypothesis: test on the 10-symbol / 2-year
   dev window, then Stage 1 trade-review and user approval before any Stage 2
   expansion.
4. **Anti-overfit / kill.** Hard rules: no `bt sweep` to save a loser; no
   new params or filters to patch a broken thesis; no re-running the same
   hypothesis with tweaks. Kill criteria: after diagnosis, a justified
   sign-flip test, and one genuine pivot (or a stated reason fewer suffice),
   classify to `strats/fail/` and stop. The fail note (module docstring /
   report — no new config field) must record: archetype and original
   hypothesis; the falsifiable loss hypothesis and the splits that support
   or refute it; the flip result, or why flipping was not justified; the
   pivot tried, or why none was; the role of costs/fills; and what new
   evidence (data, regime, mechanism — not new params) would reopen it.
   Without that note, the same loss will be retried later under a new name.

### Stage 2 — Expand only after approval

On explicit user approval of the entries/exits, begin expanding. Grow **one
axis at a time, exponentially** from the 10-symbol / 2-year dev sample — do not
jump to the final universe/window:

1. **Universe:** 10 → 20 → 40 → … symbols. Re-check `bt run` after each step.
2. **Window:** 2y → 4y → full available history. Re-check after each step.

Exponential growth means the doubling step where the edge breaks is the answer
you were looking for — a metric that collapses at 20 symbols or 4 years is
evidence, not a setback. Post-gate, use `bt split --folds` to separate IS from
OOS as the window grows; never tune on the expanded window without an OOS check.

Only after the expanded run survives do you move the config to its earned
bucket under `strats/<pass|wip|fail>/`.

### Commands per stage

1. **Understand the request** — what symbols, what kind of strategy, what timeframe?
2. **Pick or write a strategy module** — reuse an existing `STRATEGY_TYPE` if one fits, otherwise write a new one (DSL by default).
3. **Write the JSON config** — create `strats/<pass|wip|fail>/<name>.json`.
4. **Run the backtest** — `uv run ibkr bt run strats/<pass|wip|fail>/<name>.json`.
5. **Interpret and report** — summarize equity curve, metrics, drawdowns, trade log.

## Project Location

```bash
cd /home/nasrt/Documents/code/dev/ibkr/py
```

## Prerequisites

- Python 3.14+
- `uv` package manager
- Project dependencies: `uv sync`
- **IBKR REST API client** at `../ib-rest-api-client/` (local dependency). If missing, generate it:
  ```bash
  cd /home/nasrt/Documents/code/dev/ibkr/ib-rest-api-client
  uvx openapi-python-client generate --path ../py/openapi.spec.json --output-dir .
  cd ../py && uv sync
  ```
- **Gateway session** — login required before data sync or API calls:
  ```bash
  export IBKR_USERNAME=... IBKR_PASSWORD=... TRADING_MODE=paper
  uv run python scripts/login_ibkr.py
  ```
  Gateway must be running (see `../client-portal/`).

## Backtest a Strategy in 3 Steps

### Step 1: Pick or Write a Strategy Module

Strategies live in `src/bt/strategies/`. Authoring is **DSL-only** — decorate a
function of a `StrategyContext` with `@strategy(...)`; the module is
auto-discovered (any module exposing `STRATEGY_TYPE` is registered; nothing to
wire). The DSL owns candle iteration, cursor-safe indicator prefetch, and
signal construction, so you write _what_ to do, not _how_ data reaches you:

```python
# src/bt/strategies/my_strategy.py
from src.bt.strategies.dsl import strategy

STRATEGY_TYPE = "my_strategy"

@strategy()
def on_candle(ctx):
    fast = ctx.ta.ema("AAPL", 9)
    slow = ctx.ta.ema("AAPL", 21)
    px = ctx.price("AAPL")
    if ctx.cross_over(fast, slow):
        # sl/tp are ABSOLUTE prices (same convention as ctx.set_stops)
        ctx.long("AAPL", size=0.1, sl=px * 0.96, tp=px * 1.08, reason="ema cross up")
    elif ctx.cross_under(fast, slow):
        ctx.close("AAPL", reason="ema cross down")
```

Surface (all cursor-safe, no future bars):

- `ctx.ta` — prefetched indicators: `ema`, `sma`, `atr`, `rsi`, `adx`, `highest`,
  `lowest`, `sum`, `close`, `ohlcv`, `field` — e.g. `ctx.ta.rsi("AAPL", 14)` returns a `SeriesView`.
  Read the current bar with `view[-1]` / `.last()`; count back with negative indexing
  (`view[-2]` = one bar ago); never out of range — the view is cursor-truncated, so it
  structurally cannot leak a future bar.
- `ctx.long / ctx.short(sym, size=, sl=, tp=, size_mode="equity"|"capital")` — open a fresh lot,
  `size` = 0..1 fraction of the capital base: `size_mode="equity"` (default) sizes off live MTM
  equity, `"capital"` off initial capital. `sl`/`tp` are **ABSOLUTE PRICES**, same convention
  as `ctx.set_stops` — a strategy holding a fractional distance (`p.entry_stop_atr * atr / px`)
  converts it itself (`px * (1 - pct)` long, `px * (1 + pct)` short; helper: `sl_tp_from_pct`).
  The level is fixed at signal time, so it reflects the signal bar's price, not the fill's.
  `None` (default) leaves that leg unarmed.
- `ctx.set_stops(sym, sl=, tp=)` — re-arm SL/TP for every open lot, ratchet-only (never widens);
  absolute prices, `None` leaves a leg unchanged. Takes effect from the NEXT bar.
- `ctx.close(sym)` — close all lots; `ctx.partial_close(sym, qty, lot=, tag=)` — shed a fraction of one.
- `ctx.ohlcv(sym)`, `ctx.price(sym)`, `ctx.position(sym)`, `ctx.quantity(sym)`, `ctx.avg_entry(sym)`.
- `ctx.cross_over / cross_under`, `ctx.change`, `ctx.barssince`, `ctx.nz` (Pine built-ins).
- `ctx.shared` — cross-call state, only with `@strategy(stateful=True)`; a fresh dict per run/window
  (never module globals; clear between `split`/`sweep` windows by construction).
- `ctx.state` — raw `BacktestState` for power needs (portfolio/candles lookup is not forbidden,
  just bypassed — prefer the shortcut methods).

Cross-timeframe reads (base bar vs HTF) go through `ctx.ta.<indicator>(sym, interval=...)`
or `state.candles.get((sym, interval))` — both cursor-truncated and **HTF-safe**.
An HTF read exposes **completed buckets only** (Pine `lookahead=false`): a
higher-timeframe bar becomes visible only once its bucket has closed, so the
forming bucket's future-inclusive OHLC never leaks. `interval=None` (default)
aliases to the base interval.

Register a strategy by dropping the file in `src/bt/strategies/` — the import
path is `src.bt.strategies.<module_name>`. Optional typed `Params` dataclass
(subclass of `StrategyParams`, see `types.py`) and the engine instantiates it
from `strategy_params` instead of a dict.

### Step 2: Write the JSON Config

Create `strats/<pass|wip|fail>/<name>.json` (configs are dropped in the
classification bucket they earn — see `strats/README.md`):

```json
{
  "name": "strategy-name",
  "training_start": "2024-01-01",
  "training_end": "2024-01-02",
  "trading_start": "2024-01-02",
  "trading_end": "2025-01-01",
  "commission": 0.1,
  "initial_capital": 10000,
  "strategy_type": "my_strategy", // must match a discovered STRATEGY_TYPE
  "bars": ["1h", "4h"],
  "strategy_params": {
    "fast": 9,
    "slow": 30
  },
  "symbols": ["COIN", "AAPL"]
}
```

**Config field reference:**

- `training_start`/`training_end` — warmup window (data loaded for indicator/model warmup before trading)
- `trading_start`/`trading_end` — actual backtest window
- `bars` — list of bar sizes; `bars[0]` is the base signal interval and the
  single source of truth for it (the `@strategy` decorator takes no interval
  argument). Additional entries (e.g. `["1h", "4h"]`) add higher-timeframe
  feeds, readable via `ctx.ta.<ind>(sym, interval="4h")` or
  `state.candles.get((sym, "4h"))`; both expose completed buckets only. There
  is no separate `htf` field.
- `commission` — fixed commission per trade
- `strategy_params` — arbitrary dict forwarded verbatim to `on_candle(state, candle, params)`;
  position sizing, stop-loss/take-profit, and any model hyper-params live here
  (strategy-owned, per-trade). There is **no** top-level `model_updater`/`model_params` —
  cross-candle model state is owned by the strategy itself
- `fill_next_bar` — optional fill-timing override for this strategy: `true`
  fills each signal at the NEXT bar's open, `false` fills it on its own signal
  bar at the signal price. Leave it out and the run reads
  `config.toml [bt] fill_next_bar` (then the code default, same-bar fill),
  so an existing JSON keeps its behavior. `--fill-next-bar` /
  `--no-fill-next-bar` on `bt run`/`split`/`sweep`/`optimize` overrides both.

**Available tickers** — see `/home/nasrt/Documents/code/dev/ibkr/py/universes/*.json` for symbols with local data.

### Step 3: Run the Backtest

```bash
cd /home/nasrt/Documents/code/dev/ibkr/py
uv run ibkr bt run strats/<bucket>/<name>.json --trades   # full trade list (off by default)
make run bt run strats/<bucket>/<name>.json   # same, via Make shortcut
```

> **Note:** Make intercepts its own flags (`--help`, `--format`). To pass them through to `ibkr`, use `-- ` separator: `make run bt run strat.json -- --format jsonl`.

**For programmatic use** (if you need structured output):

```python
import asyncio
from src.bt import load_strategy, Backtest, run
from src.bt.data_feed import load_candles
from src.bt.strategies import init_strat

config = load_strategy("strats/wip/<config>.json")
bt = Backtest(config)
df = load_candles(config.symbols, bt.window.train_start, bt.window.test_end, config.bars[0])
strat_mod = init_strat(config.strategy_type)
results = run(bt, df, strat_mod=strat_mod)
# results.pf → PortfolioResult (total_return, sharpe_ratio, trades, equity_curve, ...)
# results.data → dict[str, pd.DataFrame] of candles
# results.final_state → BacktestState
```

## Interpreting Results

The `bt run` report contains:

- **Drawdown periods** — worst 5 drawdowns with dates and duration
- **Trade log** — every trade with entry/exit times, prices, PnL, direction, reason, SL/TP levels. **Omitted by default** (big runs can hold thousands): pass `--trades` to print/serialize the full list. Off, every format still reports the count — text keeps the `Trades` header as a one-line note, `json`/`jsonl`/`plot` carry a top-level `total_trades`.
- **Statistics** — win rate, total trades, starting capital, total P&L, backtest duration
- **Metrics table** — annual return, volatility, Sharpe, Calmar, Sortino, Omega, max drawdown, stability, skewness, kurtosis, alpha, beta, plus **Scaled Trades** and **Rejected Trades**: Scaled counts opening fills whose qty was reduced by a shared cohort cash scale, Rejected counts fills dropped for genuine cash exhaustion. `sweep`/`split`/`optimize` reports use the shared canonical set (Sharpe, Ann, MaxDD, Kurt, Skew, Win, Trades, Scaled/Rej) and their `-F json` emits the identical per-run metric dict.

**Read the whole report before reporting.** A healthy Sharpe can hide fat tails
(kurtosis/skewness), regime dependence (stability), or one symbol's bleed. Never
summarize from the headline number; never trim except explicitly.

**Scope discipline:** a report from a 1-symbol / ≤1-year run is an _entry/exit
review artifact_, not evidence of an edge. Do not present it as a strategy
verdict, and do not expand scope without the Stage 2 approval gate above.

| Question                              | Command                                   |
| ------------------------------------- | ----------------------------------------- |
| Does this config work?                | `bt run <config>`                         |
| Best params over the whole window?    | `bt sweep <config> '{grid}'`              |
| Are locked params curve-fit?          | `bt split <config> --folds N`             |
| Tune per fold, validate OOS honestly? | `bt optimize <config> '{grid}' --folds N` |

Sweep = search. Split = sanity check. Optimize = both, chained honestly.

## Design Heuristics

When building or modifying strategies, follow these patterns from the codebase.
The parameter-minimization rule from Stage 0 is a hard rule, not a heuristic.

### Keep `on_candle()` simple

One function, no classes. Read state, compute indicators, return signals. The engine handles the rest.

### Volume filtering

Volume confirmation is a common guard. Cross-check volume against price action
before emitting an entry signal.

### Ranging/squeeze detection

Use EMA convergence + ATR contraction to detect a squeeze before a guarded
breakout entry.

### Statefulness within strategy

Write strategies that need cross-call state on the **stateful DSL**
(`@strategy(stateful=True)`): hold it in `ctx.shared`, a fresh dict the engine
mints **per run/window**, so cross-window bleed is impossible and strategies are
safe to run concurrently (including across `sweep`/`split`/`optimize` worker
processes). Model objects (e.g. `OnlinePairs`, `OnlineRegime`) live in
`ctx.shared` and are fed per candle; there is no engine `model_updater`/
`ModelState` channel.

### Always handle "no position" and "in position" paths

```python
position = state.portfolio.positions.get(symbol)
if not position:
    # entry logic
else:
    # exit logic
```

### Multi-timeframe reads

Prefer DSL `ctx.ta.<ind>(sym, interval=freq)` for HTF indicators — it computes
once over the full series and does O(1) cursor-truncated reads, and it is the
same door as the base interval. `state.candles.get((sym, freq))` also works and
is now HTF-safe (completed buckets only), but it rebuilds a DataFrame per call
(O(N²) if used per candle). Both expose **completed buckets only**
(Pine `lookahead=false`). There is no `state.model_state` channel; cross-candle
model state is owned by the strategy (`ctx.shared`).

## Testing

**Never write tests for strategies** — even ones with nontrivial computation.
Test only **engine** code (indicators, metrics, sizing, risk, portfolio).
Strategy validation = run the backtest and read the full report.

```bash
make test                                     # all tests
make test-fast                                # quick tests (no header)
uv run pytest src/bt/engine/tests/ -v
uv run pytest src/bt/portfolio/tests/ -v
uv run pytest src/bt/risk/tests/ -v
```

## Common Gotchas

- **Don't invent a workflow.** Check for an existing `bt` subcommand first.
- **Don't launder output.** A re-derived metric or `grep`-ed report is not evidence.
- **Data availability**: when an agent needs candles that are missing/stale, just run `data dl` (see the runbook below) — `data query` only _reads_ the local DB and never fetches.
- **Two sources, one command.** `data dl` fetches candles via the IBKR Gateway **and** company fundamentals from SEC EDGAR (no Gateway, disk-cached) — one symbol list, both passes, always. US macro = `scripts/fetch_macro_fred.py` (`FRED_API_KEY` is configured, writes `assets/*.csv`) is separate and not fixed by `data dl`.
- **Bar size**: strategies expect the bar size in config to match available data. Most data is `1h`.
- **HTF lookahead**: `state.candles.get((sym, freq))` and the DSL `ctx.ta`
  `interval=` reads are both safe — each exposes COMPLETED HTF buckets only
  (Pine `lookahead=false`), never the forming bucket's future-inclusive OHLC.
- **Multiple symbols**: the engine iterates all symbols per timestamp. `on_candle` fires only on the last symbol per timestamp (so `state.candles` has all symbols' data). Signals for any symbol are valid — engine routes fills by `signal.symbol`. Pending signals for non-current symbols fill when that symbol's own `_execute_pending` stage runs (same bar cycle, later in the timestamp iteration).
- **Model-backed strategies** (e.g. a Kalman pairs filter): the model is
  strategy-owned — an `OnlinePairs`-style filter object lives in `ctx.shared`
  (stateful DSL), fed per candle from `state.candles`. No engine `model_updater`
  is involved.

## `data dl` — one-shot candle + fundamentals download (when data is missing/stale)

When a backtest has no data or a symbol's daily read looks stale, just attempt:

```bash
uv run ibkr data dl AAPL MSFT --from 2019-01-01        # backfill + refresh
uv run ibkr data dl --universe universes/nsdq.json --from 2019-01-01
```

One command, two independent sources: candles from the IBKR Gateway (bounded
by `--from`/`--to`) **and** SEC EDGAR fundamentals (direct SEC HTTP, no
Gateway). The symbol list is resolved once and feeds both passes; the SEC pass
always runs.

Idempotent and gap-based; `--from` earlier = deeper history. Don't loop chunks.
Its `0 fetch gaps`/`up to date` tail can print even on success, so confirm the
file actually grew:

```bash
uv run ibkr data query AAPL        # max date should advance
```

Needs an authenticated Gateway at `https://localhost:5000/v1/api`:

```bash
uv run python -c "import httpx;print(httpx.get('https://localhost:5000/v1/api/iserver/auth/status',verify=False,timeout=8).json().get('authenticated'))"  # True = ready
uv run python scripts/login_ibkr.py   # else login
```

## SEC EDGAR fundamentals (part of `data dl`, no Gateway needed)

The same command stores SEC EDGAR (XBRL) filings in the local DB as **wide
fiscal rows** — one row per `(ticker, statement, period span, filed)` filing
with a nullable column per normalized field (partial XBRL coverage leaves holes,
not fabricated values), plus a `fundamentals:` recap block:

```bash
uv run ibkr data dl AAPL MSFT --from 2019-01-01        # candles + fundamentals
uv run ibkr data dl AAPL --from 2019-01-01 --refresh-fundamentals   # ignore SEC cache
```

Fundamentals options (they only affect the SEC pass):

- `--fundamentals-from`, `--fundamentals-to` — bound the **filing** window (the
  `filed` date, not the fiscal period: a 10-K filed in 2024 restates 2022's
  period, and excluding it by period would drop exactly the point-in-time facts
  we keep). Unset by default — the candle `--from` is deliberately **not**
  imposed, so as-first-stated history keeps its earliest filings.
- `--refresh-fundamentals` — bypass the on-disk payload cache and re-fetch.
- `--fundamentals-cache` — payload cache dir (default `../data/fundamentals_cache`).

Idempotent. The per-symbol recap prints rows written (or `up to date` when `0`),
fiscal periods landed, and the filed span — re-run after new filings appear.
Symbols SEC has no CIK for (ETF, non-US registrant) report `0 rows` without
aborting the batch.

**Reading fundamentals in a strategy** — no CLI read path; use the cursor-safe
`ctx.fundamentals` surface inside `on_candle`:

```python
series = ctx.fundamentals.income("AAPL").net_income   # fiscal-period SeriesPIT, not a bar series
latest = series[-1]       # most recent period whose filing the strategy has already seen
                          # as-first-stated: a restatement never rewrites a prior period,
                          # rows filed after the cursor are invisible (no lookahead)
snap = ctx.fundamentals.latest("AAPL", "income")  # newest-filed (restated) statement instead
```

Reference implementation: `vwatr_div_dsl.py` `risk_scale="earn"` — same-quarter
YoY earnings growth (`series = ctx.fundamentals.income(sym).net_income`; match
the period ~365 days earlier, 330–400-day window) scaling position size,
clamped to [0.5, 1.5].

## FRED macro data & macro indicators (optional strategy data)

US macro series live as two-column `assets/<name>.csv` files (`date`, `<name>`;
**blank cells = FRED no-print dates**) consumed by `src.indicators.macro`.

**Fetch / refresh:**

```bash
export FRED_API_KEY=...     # free key from fred.stlouisfed.org
uv run python scripts/fetch_macro_fred.py               # all defaults
uv run python scripts/fetch_macro_fred.py --out assets --series GDPC1 INDPRO
```

Default set: `gdpc1`/`gdp` (GDP), `payems`/`unrate` (employment), `indpro`/`tcu`
(production), `bopgstb` (trade balance), `dgs2`/`t10y2y` (yields), `hyspread`
(HY OAS), `vix` (VIXCLS). `cpi` is World Bank data (annual inflation chained
into a 1.0-based daily level — **not** from FRED, different loader). All series
are forward-filled onto a daily grid on load, so every value is the latest
known print.

**Read in a strategy — `ctx.macro` (preferred):**

```python
@strategy()
def on_candle(ctx):
    vix = ctx.macro.vix          # assets/vix.csv, loaded once per run
    if len(vix) and vix.rank(250) > 0.6:
        ...                      # stress regime
```

`ctx.macro.<stem>` resolves `assets/<stem>.csv` (the on-disk FRED stem read
verbatim — `ctx.macro.dgs10`, `ctx.macro.t10y2y`). Surface: `[-1]`, `[-2]`,
`slices`, `len()`, `.last()`, `.date`, `.rank(window)`. An unknown stem raises
naming the available stems; `getattr(ctx.macro, stem, None)` silently disables a
filter and is not the idiom.

**Lookahead rule (why `.rank()` and `[-1]` are safe):** a print dated `D` is
`D`'s close, so on an INTRADAY base bar dated `D` visible prints are strictly
`< D` (one session of lag), while a COMPLETED bar of `1d` or larger dated `D`
sees `<= D`. The engine binds `config.bars[0]` at attach time. Two consequences:
`bars: ["1d"]` is only sound on settled data (a forming daily bar is not
covered), and macro is a static file, so a live strategy gates freshness itself
on `ctx.macro.<stem>.date` (a forward-filled grid row, which may be a weekend).

**Lower level (pre-`ctx.macro`, no cursor safety you'd have to re-derive):**

```python
from src.indicators.macro import init_macro_indicator

vix = init_macro_indicator("vix")     # loads assets/vix.csv once at init
level = vix(ts)                       # latest VIX print with release date <= ts
```

`init_macro_indicator("<name>")` returns `f(ts) -> float | None` — a single
`Series.asof`, structurally unable to leak a future observation. Out-of-span or
missing asset → `None` (treat as neutral). Bind **once** per run.

The `ctx.shared` + `searchsorted` idiom below is what `ctx.macro` replaced; it
is kept only for `vwatr_div_dsl.py` `risk_scale="fred"` (VIX percentile vs
prior 250 prints, scaled to [0.5, 1.5]) — its `side="left"` cutoff lags a FULL
bar more than the `ctx.macro` rule on a `1d` base bar, so do not copy it into new
work:

```python
from src.indicators.macro._shared import load_daily

@strategy(stateful=True)
def on_candle(ctx):
    cache = ctx.shared.setdefault("macros", {})
    if "vix" not in cache:
        s = load_daily("vix")
        cache["vix"] = (
            np.asarray(s.index.values, dtype="datetime64[ns]"),
            s.to_numpy(dtype=float),
        )
    dates, values = cache["vix"]
    j = int(np.searchsorted(dates, np.datetime64(ctx.candle.timestamp))) - 1
    pct = float(np.mean(values[max(0, j - 250) : j] < values[j]))  # prior prints only
```

`deflated_log_prices(nominal, cpi)` is a separate pure vectorised helper
(`ln(nominal) - ln(cpi)` real prices), not part of the cursor-indicator API.

## Module Reference

All CLI groups under the `py` root command — also callable via `make run <subcommand> <args>`:

| Group  | Commands                                               | Description                                                                                                                      |
| ------ | ------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------- |
| `data` | `dl`, `query`, `preview`                               | Sync/download OHLCV from IBKR **and** SEC EDGAR fundamentals (one `dl`), query local DB                                          |
| `bt`   | `run`, `sweep`, `split`, `optimize`, `screen`, `combo` | Backtesting engine, hyperparam sweep, IS/OOS validation, walk-forward tuning, live-intent screening, multi-strategy blend report |
| `live` | `run`, `abandon`                                       | One-shot reconcile cycle against the IBKR account (paper or live); see README § Live Trading                                     |

### `bt sweep` — hyperparameter sweep

Sweeps a `PARAM_GRID` over a strategy and ranks every combo by a chosen metric
(`--sort-by`, default `annual_return`). Any list-valued leaf in the grid is
swept (cartesian); scalars override once. Shown `--limit` top N if given.

```bash
uv run ibkr bt sweep strat.json '{"strategy_params":{"position_size":[0.8,0.95]}}'
uv run ibkr bt sweep strat.json '{...grid...}' --sort-by sharpe_ratio --limit 5 --format json
```

Candle data loads once per distinct (symbol set, bar) and is window-sliced per
combo — no per-combo reload. Every report (text and `-F json`) uses one
canonical metric set — Sharpe, Ann, MaxDD, Kurt, Skew, Win, Trades, Scaled/Rej —
so columns and JSON keys never drift; the `params` column is one `k=v` per
line, so a wide grid grows row height rather than line width. `-F json` emits
the same per-run metric dict (incl. `kurtosis`, `skewness`, `scaled_trades`,
`rejected_trades`) under each result's `metrics`, plus an `ic` summary record. `bt sweep` and
`bt optimize` append `IC`/`t` columns (per-bar rank IC of captured intent vs
forward base-bar returns, horizon set by `--ic-horizon`; sweep `--sort-by`
also accepts `ic`/`ic_t`).

### `bt split` — IS/OOS walk-forward validation

Evaluates a strategy's **fixed** params across in-sample/out-of-sample windows
(does **not** re-tune per fold). Two modes:

- `--is-end <date>` — single anchor split: IS=`[trading_start, is_end]`.
- `--folds <n>` — expansion-window walk-forward (IS grows from `trading_start`).

```bash
uv run ibkr bt split strats/<bucket>/<config>.json --folds 4
uv run ibkr bt split strats/<bucket>/<config>.json --is-end 2020-12-31 --format json
```

Reports per-fold IS/OOS cells for every canonical metric (Sharpe, Ann, MaxDD,
Kurt, Skew, Win, Trades, Scaled/Rej), plus a summary of mean/min OOS Sharpe and
OOS→IS degradation. `-F json` emits the same per-run metric dict per fold's
`is`/`oos`. Useful to check whether a strategy's edge survives out-of-sample
rather than being curve-fit to the training window.

Run folds in parallel with `--workers N` (default `6`, max `6`) — each IS/OOS window pair is
an independent unit of work.

### `bt optimize` — per-fold IS tune → OOS validate

Bridges `bt sweep` (tune params, whole window) and `bt split` (locked params).
Per fold it sweeps a param grid **on the in-sample window**, locks the best
combo, and validates it on the out-of-sample window.

```bash
uv run ibkr bt optimize strats/<bucket>/<config>.json \
  '{"strategy_params":{"atr_mult":[1.5,2.0,2.5]}}' --folds 4
uv run ibkr bt optimize strats/<bucket>/<config>.json \
  '{"strategy_params":{"ma_slow":[50,100,200]}}' --is-end 2020-12-31 --format json
```

Honest about overfitting: per-fold tuning curve-fits the IS window, and the OOS
result prices that cost. If mean OOS Sharpe holds up across folds the edge is
likely real; if IS is strong but OOS collapses, the grid is fitting noise.
Reports perf-fold chosen params + IS/OOS canonical metrics (same columns as
`bt split`, incl. Scaled/Rej) and the IC/t columns (JSON: `is_ic`/`oos_ic`), plus
mean/min OOS Sharpe.

**Neither `sweep`+`split` nor `optimize` is a clean test — both leak.**

- `sweep`+`split` leaks _selection into OOS_: sweep picks params on the whole
  window, then split cuts folds out of data those params already saw.
- `optimize` leaks _IS selection into OOS_: OOS is honest w.r.t. the chosen
  params, but degenerate IS optima (knife-edge param, overfit tail) carry
  forward. Low fold count makes one bad pick poison that fold's OOS.

Which is worse depends on split width and param count. Never quote either
number alone. Read the OOS **distribution**, not the mean:

1. Inspect perfold chosen params. High fold-to-fold param variance = IS
   selection is noise; the OOS number is meaningless regardless of OOS
   discipline. This is the tell.
2. Report OOS min and spread across folds, not just the mean.
3. For a genuinely clean test, nest: tune on IS, select on a middle segment,
   OOS untouched until the end.

`split` measures stability of a _fixed_ config. `optimize` measures a _search_.
Testing a search → `optimize`, with the param-variance check in step 1.

**A run with rejected or scaled fills is not a solid result.** A cash
shortfall SCALES a multi-open cohort (silent — entries land at `scale ×
plan`), only a lone open rejects. Risk-sized entries then realize less $
risk than authored. Cohort membership is order-sensitive (clock, data gaps,
Stage 4 vs 6), so WHICH entries fill full / scaled / never depends on symbol
list composition. Each report carries a `Scaled/Rej` column — the count of fills
partially scaled (`scaled_trades`) over those rejected (`rejected_trades`) for
genuine cash exhaustion — so a non-zero value is
visible next to Sharpe/Kurt instead of buried in a stderr warning.
`[bt] WARNING: N fill(s) rejected` or chronic over-subscription = metrics not
comparable across symbol permutations or config edits. Fix sizing before
quoting numbers.

Run folds in parallel with `--workers N` (default `6`, max `6`) — each fold tunes its IS
and validates its OOS independently (combos inside a fold stay sequential).

### `bt screen` — current-bar intent from a real strategy

Runs a strategy's own `on_candle` through the real engine over a trailing
warm-up window ending at the newest data bar, then surfaces **intent**, not
fills: each symbol's latest emitted posture as an action + score. Actions are
`long`/`short` (open or reorient), `close` (explicit exit) and `flat` (no
signal — text only). Rows are ordered by recency of entry, never by score:
signals by their signal bar timestamp descending (newest first, signal-less
rows last; tie-break score descending then symbol), held lots by `entry_time`
descending (tie-break symbol). `--trades` keeps the engine's fill order.

Before the intent report, `bt screen` always prints/reports the **held lots**:
the positions still open when the window ended, which the engine's `_finalize`
force-closed at the final bar. They are engine fills, not strategy intent
(`close_reason == end`), and are reported by default — no flag; ordered by
`entry_time` descending (tie-break symbol).

An explicit `close` on the final bar is `fill_at_next_open=True` under the
strategy's fill timing, so it stays pending and `_finalize` drops it: that lot
is force-closed and reported under `held` while `signals` also shows the
`close` — expected, not a contradiction. (With fill-on-signal-bar timing the
close fills on its own bar instead, so nothing is left held.)

The intent table is an order ticket, not a metric sheet: signal-time price,
qty, stop-loss, take-profit, and the bar it fired on. Output is an intent rank
only — a high score means "the condition fired", never "expected profit".

```bash
uv run ibkr bt screen strats/pass/<config>.json            # newest-first intent table
uv run ibkr bt screen strats/pass/<config>.json -F json    # live-consumer payload
uv run ibkr bt screen strats/pass/<config>.json --trades   # + executed-trade table
uv run ibkr bt screen strats/pass/*.json                   # several configs, in argument order
```

`STRATEGY_FILE` takes one or more configs (shell globs expand). One file prints
exactly as above. Several files run in argument order: text puts a
`strategy: <path>` header before each table with one blank line between files;
`-F json` emits an **array** of the same per-run payload objects (each already
carries `strategy`), so a consumer indexes them.

`-F json` emits only actionable (`long`/`short`/`close`) rows under `signals`
(with `position_id`/`tag`), so a live layer can act without replaying the
engine; a no-signal `flat` row is never emitted as an instruction to flatten.
The payload carries a `held` list (the `_finalize`-flattened lots, same
record shape as `trades`), immediately before `signals`.

`--trades` (default **off**) additionally surfaces the run's executed trades,
from the engine's real fills (open → close). Text mode prints a second table
after the intent table (symbol, position, qty, entry/exit time and price, pnl,
close_reason; blank for an unclosed trade). JSON mode adds a `trades` key — one
dict per trade (`trade_json`): the full fill record incl. `stop_loss`,
`take_profit`, `commission`, `slippage`, `status`, `close_reason`, `reason`.
The run flattens its book at the final bar, so the last fills are `_finalize`,
**not** strategy intent — read them as the engine's realized book, not as
signals to act on. Off by default, so text output is unchanged unless
`--trades` asks for the table; the JSON payload always carries `held`
regardless (that key is not gated by the flag).

### `bt combo` — blend several strategies into one portfolio report

Blends reported equity curves — legs are `bt run -F json` payloads and/or
strategy configs, in argument order — over their common date window into one
weighted portfolio report: each leg beside the blend and the benchmark, so a
combination is judged as one book instead of as separate backtests. One leg is
valid too — `bt combo strat.json` adds **monthly returns** and **per-year SR**.

```bash
uv run ibkr bt combo run_a.json run_b.json                          # equal weight
uv run ibkr bt combo strat_a.json strat_b.json --weights "0.6,0.4"  # one blend
uv run ibkr bt combo strat_a.json strat_b.json --weights "0.6,0.4;0.5,0.5"
uv run ibkr bt combo run_a.json run_b.json --start 2020-01-01 --end 2024-12-31
```

`--weights "w1,w2;w3,w4"` matches the legs in order; each `;`-separated group
adds a blend row (omit for equal weights). `--start`/`--end` override the common
window bounds, `--workers N` re-runs config legs concurrently, `-F json` emits
the same tables as one machine-readable JSON document, and `--benchmark SYMBOL`
(default `SPY`) picks the regression/correlation leg.

Report sections: **Performance** (one row per leg, blend and benchmark),
**daily-return correlation** (legs + benchmark), **per-year SR and return**, and
**monthly return**. Monthly and yearly figures are additive plain sums of the
month's returns, never compounded.

Sign colouring (red/green) touches return figures only — Performance
`Ann`/`MaxDD`/`Tot`, the return tail of a per-year `SR / return` cell, and every
monthly column — and only when stdout is a TTY: piped output is plain text with
no escape codes.

### Live consumption (`ibkr live run`)

A live cycle loads the **same strategy JSON** and runs the strategy's own
`on_candle` through the screen bridge for the current bar, then reconciles that
resulting posture against the live book. There is no backtest replay: the
strategy is the only source of intent, and everything downstream (sizing, cash
boundedness, order identity) belongs to `src/live`.

The screen run is a SHORT trailing window, so its strategy starts flat inside
it — a lot entered before the window head would be invisible, and an exit
conditioned on holding it would never fire. The live cycle therefore seeds the
run (`run_screen_from_strategy(..., initial_state=...)`) with the book it just
READ: the strategy sees the lots live actually holds (their entries, their
advisory SL/TP) and its own exit rules fire against them, so a multi-year
position can finally produce a close. CLI `bt screen` is unseeded for now — a
standalone screen is posture-only, with no book to carry in.

When authoring, that means the live edge acts on **posture only** — `long`,
`short`, `flat`, plus an explicit `qty` when the strategy sizes itself. It places
market DAY orders, and an intent carrying stop-loss or take-profit is **refused**
rather than sent naked, so a stop-dependent strategy is not live-ready until that
changes. `scope` (defaulting to the strategy name) is the ownership key for the
live book and the order-id prefix — two configs sharing a name share one book,
its cash and its fills.

### Parallelism (`--workers`)

`bt sweep`, `bt split` and `bt optimize` each accept `--workers N` (`sweep` default `1` =
sequential; `split`/`optimize` default `6`; **hard cap `6`**) to parallelize their independent units of work —
grid combos (sweep) or folds (split, optimize) — over a **process pool** via
`concurrent.futures.ProcessPoolExecutor`, not threads (`src/bt/parallel.py`).
The engine is pure over immutable inputs, so separate worker processes get
isolation for free; the shared candle feed pickles once per worker, and
streaming output order is preserved.

**The cap is `MAX_WORKERS = 6`** in `src/bt/parallel.py` — the single truth. The
CLI refuses a larger request (usage error, exit `2`); the pool clamps any
programmatic one. Past 6 the pool oversubscribes the host: cores are already
saturated and each extra worker is another full copy of the feed, so it burns
RAM and spawn time for no time saved.

**When to use `--workers`** (every count returns identical results; it is a
throughput knob, not a correctness one):

- There is a **fixed ~2s spawn cost** per pooled run (forkserver + workers on
  Py 3.14). The pool only helps when the units it parallelizes are expensive
  by comparison — so keep `--workers 1` for trivial runs (a few combos/folds on
  a small daily feed), where the spawn cost exceeds any savings.
- **`bt sweep`: biggest win** — parallelizes the cartesian grid. A 198-combo
  sweep measured **≈3x faster at `--workers 8`** (41s → 14s) before the cap
  landed; `--workers 6` is the ceiling now. Use it whenever the grid has dozens
  of combos or a large feed.
- **`bt split`: only with many folds / heavy feeds** — each fold is just an
  IS+OOS pair, and the spawn overhead dwarfs a few folds (a 4-fold daily split
  was _slower_ pooled: 3s → 6s). Reach for `--workers` at `--folds 10+` or on
  large intraday feeds.
- **`bt optimize`: same as split** — fold-level parallelism (the in-fold IS
  sweep stays sequential). It is heavier than split (grid × folds), so it
  pays off at lower fold counts.

- **Memory scales with `--workers`** — each pooled worker holds its own copy
  of the loaded feed (pickled once per worker), so peak RSS rises roughly with
  worker count on top of the parent. No fixed per-worker number exists: measure
  actual RSS before raising `--workers` on a large universe, and size from a
  **fresh measurement** — available RAM varies widely between runs on the same
  machine, so a remembered figure is not a budget.

Effective workers are capped at `min(MAX_WORKERS, unit count)`, so a request
larger than the number of combos/folds wastes nothing (it only costs spawn
time). Rule of thumb: raise `--workers` only once a single run would take more
than a few seconds, and never past `6`.
