# IBKR PY — Composable Quantitative Trading Toolkit

Modular CLI toolkit for quantitative trading: data synchronization, indicator computation, statistical models, and a functional backtesting engine. Configure strategies in JSON, run from the terminal, iterate fast.

## Quickstart

```bash
uv sync
uv run ibkr bt run strats/pass/<config>.json
uv run ibkr bt run strats/pass/<config>.json --trades   # full trade list (default off)
make run bt run strats/pass/<config>.json   # same, via Make shortcut
```

Configs live classified under `strats/{pass,wip,fail}/` (see `SKILL.md`);
the module behind each is `strategy_type` in the JSON.

> **Agents: read [SKILL.md](SKILL.md) before writing or changing any strategy.**
> It is the strategy-authoring contract. Do not infer authoring conventions
> from this README or from `src/bt/strategies/` alone.

`make run` with no args shows available commands:

```bash
make run bt -- --help              # Click help for backtesting subgroup
```

**Make eats its own flags.** To pass CLI options through to `ibkr` (`--format`, `--help`, `-F`)
you must separate them with `--`:

```bash
make run bt run strats/pass/<config>.json -- --format jsonl
```

Run `make run <args>` for zero extra typing; use `uv run ibkr <args>` directly to avoid the `--` syntax.

## Agent Rules (read before touching strategies)

Hard rules for AI agents. The usual failure is not a broken backtest — it's an
agent burning a session rebuilding machinery the toolkit already has.

1. **Read [SKILL.md](SKILL.md) first.** Any strategy authoring, editing, tuning
   or evaluation starts there. Skipping it causes rules 2–5.
2. **Never test a strategy.** Strategies, `strats/*.json`, research and sweeps
   are exempt from `AGENTS.md`'s test rule — no `test_<strategy>.py`, no
   fixtures. Tests cover _engine_ code only. Validate strategies by **running** them.
3. **Use `bt run` / `bt sweep` / `bt split` / `bt optimize` — no throwaway
   harnesses.** A bespoke candle-load + grid-loop + `run()` script is forbidden;
   that is `bt sweep` (`bt optimize` if folds must also validate OOS). Custom
   scripts only beyond this surface — say so first.
4. **Never mangle output.** No `grep`/`head` when reporting, no re-deriving
   metrics in scratch code. Read the full output; the risk story (kurtosis,
   skewness, stability, per-symbol bleed) is in the tail. Name any trim.
5. **`--workers` is throughput, not correctness, and is capped at `6`.** Raise
   it for many combos or folds; keep `1` for trivial runs. Higher requests are
   refused — pooling past 6 oversubscribes the host.

## Architecture

Pure functions + immutable state. No classes, no side effects in the hot path.

### Pipeline (per candle)

```
append_candle → execute_pending → generate_signals
     → execute_pending (same-bar) → check_risk → mark_to_market
```

- Signals fill on their own bar at the signal price by default (fill_at_next_open=False), or at the next bar's open when enabled.
- Risk checks (stop-loss / take-profit) run after same-bar fills, so they always see the post-rebalance position.
- Higher-timeframe candles accumulate alongside base candles; HTF-only candles skip the pipeline.

### Composition

Strategies are authored on the **strategy DSL** (`@strategy()`-decorated functions
of a `StrategyContext`; see `src/bt/strategies/dsl.py`). Decoration produces an
adapter that plugs into auto-discovery — every module exposing `STRATEGY_TYPE`
is registered. The DSL owns cursor-safe indicator prefetch, per-symbol signal
bucketing, and (for `stateful` strategies) a per-run `ctx.shared` holder. The
engine core still takes a callable `on_candle(state, candle, params)` — the DSL
adapter satisfies that shape, and test doubles / programmatic `run()` callers
may too — but authoring surface is DSL-only. The engine composes a `SimExchange`
broker adapter (`src/bt/exchange/sim.py`) for execution; `RiskHandler` is a
dataclass wrapping the injectable `check_risk` function.

### Multi-Symbol & Multi-Interval Data Flow

#### Per-timestamp iteration

The candle generator yields every symbol at every timestamp, then interleaves any
higher-timeframe (HTF) candles sharing the same timestamp. Base-interval candles
run through the full pipeline; HTF-only candles are merely accumulated and skip
the rest.

With `symbols: ["AAPL", "GOOGL", "MSFT"]` and `bars: ["1h", "4h"]` each
1h timestamp produces:

```
AAPL:1h  → full pipeline (append, signals, risk, mtm)
GOOGL:1h → full pipeline
MSFT:1h  → full pipeline
AAPL:4h  → append only (if 4h boundary)
GOOGL:4h → append only (if 4h boundary)
MSFT:4h  → append only (if 4h boundary)
```

#### `on_candle` invocation rule

`on_candle` fires **only on the last symbol per timestamp** (i.e. `candle.symbol
== symbols[-1]`). The `candle` parameter carries that symbol's OHLCV + interval.

**Why:** This guarantees `state.candles` has accumulated every symbol's data
up to the current timestamp, so the strategy can read cross-sectional (multi-symbol)
decisions in one shot. If the engine fired `on_candle` on every symbol,
the first symbol's invocation would see incomplete data for later symbols.

#### `state.candles` — the CandleStore

All candles — base and HTF — accumulate in `state.candles`, a `Mapping[(str, str),
DataFrame]` keyed by `(symbol, interval)`. It is wrapped in a `CandleStore` that
supports lookahead-safe access:

```python
# Get DataFrame up to current timestamp (safe — no future data)
df = state.candles[("AAPL", "1h")]
df = state.candles.get(("AAPL", "4h"))           # None if not present

# O(1) fast path — latest close or bar count (no DataFrame allocation)
close = state.candles.latest("AAPL", "1h")       # float | None
n     = state.candles.count("AAPL", "4h")         # int
```

Before `on_candle` fires, the engine calls `state.candles.advance(current_ts)`,
which sets a cursor. All DataFrame-building access (`__getitem__`, `get`,
iteration) truncates rows beyond the cursor. Fast-path methods (`latest`,
`count`) ignore the cursor and return the absolute latest value.

#### `candle.interval` — which bar is this?

`ctx.candle.interval` is `"1h"` for base bars, `"4h"` for HTF bars, etc. The
engine fires the strategy only on base-interval candles, so `ctx.candle.interval`
is the signal interval at every call. Multi-interval strategies that also read
HTF structure use `ctx.ta` with an explicit `interval=`, or read the accumulated
store via `ctx.state.candles` (both cursor-truncated; both expose **completed
HTF buckets only** — Pine `lookahead=false`):

```python
@strategy()
def on_candle(ctx):
    # HTF trend read through ctx.ta: one compute, O(1) cursor-truncated reads.
    htf_close = ctx.ta.close(ctx.candle.symbol, interval="4h")
    if len(htf_close) > 0:
        trend_up = htf_close[-1] > htf_close[-2]
    ...
```

#### Multi-symbol strategy pattern

The engine has already accumulated every symbol up to the current timestamp
when the strategy runs (fires on the last symbol), so cross-sectional reads are
complete. Read any symbol from `ctx.state.candles`, then emit signals per
target symbol with `ctx.long/close`. Returned signals are bucketed by
`signal.symbol` — the engine drains each symbol's queue when its candle
iteration reaches the execution stage. Prefer a typed `Params` dataclass
(fields reachable as attributes on `ctx.params`; see `StrategyParams`):

```python
from dataclasses import dataclass
from src.bt.strategies.types import StrategyParams
from src.bt.strategies.dsl import strategy

STRATEGY_TYPE = "momentum_top"

@dataclass(frozen=True)
class Params(StrategyParams):
    warmup: int = 20
    top_n: int = 1
    size: float = 0.05

@strategy()
def on_candle(ctx):
    params: Params = ctx.params
    closes = {}
    for sym in ctx.symbols:
        df = ctx.state.candles.get((sym, ctx.interval))
        if df is not None and len(df) >= params.warmup:
            closes[sym] = df["close"].iloc[-1]
    for sym in sorted(closes, key=lambda s: closes[s])[: params.top_n]:
        ctx.long(sym, size=params.size)   # engine routes this signal to sym's bucket
```

Signals carry `signal.symbol` — the engine routes each signal to its
symbol's bucket in `state.pending_signals` (a `dict[str, tuple[TradeSignal,
...]]`). Execution is O(1) per symbol, no scan over unrelated signals.

```
src/
├── data/             ← IBKR market data sync, DB, resampling
├── indicators/       ← TA, Kalman filters, HMM regime detection
├── bt/               ← Backtesting engine
│   ├── engine/       ← Backtest loop (pure functional), candle store
│   ├── strategies/   ← Strategy implementations (auto-discovered)
│   ├── state/        ← Immutable dataclasses + factories
│   ├── types.py      ← StrategyConfig, EngineWindow, Protocol types
│   ├── portfolio/    ← Position sizing, fill application, mark-to-market
│   ├── execution/    ← Signal → fill with slippage/spread
│   ├── risk/         ← Stop-loss/take-profit checks
│   ├── regime/       ← Regime detection (HMM, trend, volatility)
│   ├── metrics.py    ← Sharpe, Sortino, Calmar, drawdowns
│   └── data_feed/    ← Load/sync OHLCV candles
├── utils.py          ← Shared utilities
└── main.py           ← CLI entry point (Click)
```

## CLI Reference

```bash
# Backtesting
uv run ibkr bt run <strategy.json> [--format jsonl] [--trades]   # --trades = full trade list (off by default)
uv run ibkr bt split <strategy.json> --folds 4          # IS/OOS walk-forward
uv run ibkr bt split <strategy.json> --is-end 2020-12-31  # single anchor split
uv run ibkr bt sweep <strategy.json> '{...grid...}'     # hyperparameter sweep
uv run ibkr bt optimize <strategy.json> '{...grid...}' --folds 4  # per-fold IS tune → OOS validate
uv run ibkr bt screen <strategy.json>                   # current-bar intent (opens AND closes)
uv run ibkr bt screen <strategy.json> --trades          # + executed-trade table (default off)
uv run ibkr bt combo a.json [b.json] [--weights "0.6,0.4"]  # blend 1+ runs/configs → one report (`-F json` = JSON)
# All three parallelize units across worker processes with:
#   --workers N   (split/optimize default 6; sweep default 1; hard cap 6)

# Inspect what's on disk (recap: date range, rows, gaps >48h) — no Gateway needed
uv run ibkr data query AAPL
uv run ibkr data query --universe universes/nsdq.json

# Download / refresh candles + SEC fundamentals (see `data dl` runbook below)
uv run ibkr data dl AAPL MSFT --from 2019-01-01

# Pipe workflows
uv run ibkr data query AAPL --from 2024-01-01 | uv run ibkr bt run strategy.json
```

### `data dl` — download / refresh OHLCV **and** SEC fundamentals

```bash
uv run ibkr data dl AAPL MSFT --from 2019-01-01   # backfill + refresh tail
uv run ibkr data dl --universe universes/nsdq.json --from 2019-01-01
```

One command, two transports: candles come from the IBKR Gateway (bounded by
`--from`/`--to`, idempotent, `on_conflict_ignore`); SEC EDGAR fundamentals come
directly from SEC (no Gateway, payloads cached on disk) as wide fiscal rows
(one row per filed statement period, nullable field columns), reported in a
`fundamentals:` recap block. The symbol list is resolved once for
both, and the SEC pass always runs. `--fundamentals-from`/`--fundamentals-to`
bound the _filing_ date, `--refresh-fundamentals` bypasses the SEC payload
cache, `--fundamentals-cache` sets its directory. The candle window is
deliberately not applied to filings.

#### Non-US markets

A universe declares the venue its tickers list on. Without it resolution is
US-only: Borsa Italiana, Xetra and friends are invisible to a bare-ticker
lookup, and one ticker can be listed on several venues at once.

```json
{ "symbols": ["ENI.MI", "ISP.MI"], "exchange": "BVME", "from_date": "2019-01-01" }
```

- `exchange` is an IBKR venue code (`BVME` Borsa Italiana, `IBIS` Xetra, `SBF`
  Paris, `LSE`, `AEB`, `BM`, `VSE`…). It filters the gateway's contract search
  and is stored as the symbol's `market`, which selects its holiday calendar —
  without it every foreign holiday is reported as a data gap.
- A market suffix in the symbol (`ENI.MI`) is a LOCAL namespace label: it keeps a
  foreign listing from colliding with a same-named US ticker in `symbol`/`candle`
  (`DIA`, `TIP`, `WBD` exist on both sides). The gateway search strips it, the
  stored ticker keeps it, and a suffix always WINS over `exchange` — so a mixed
  venue universe is one plain list, with no second spelling of the venue:

  ```json
  { "symbols": ["ENI.MI", "AI.PA", "SAP.DE"], "exchange": "BVME" }
  ```

  The suffix→venue rule is canonical and one-way: an unmapped venue is a config
  error, never an invented suffix.

  | suffix | venue | suffix | venue | suffix | venue |
  |---|---|---|---|---|---|
  | `MI` | `BVME`/`MIL` | `PA` | `SBF` | `DE` | `IBIS`/`FWB` |
  | `AS` | `AEB` | `L` | `LSE` | `MC` | `BM` |
  | `VI` | `VSE` | `SW` | `EBS` | `MX` | `MEXI` |

  A key never states which venue it was STORED under (see the alias column); the
  `symbol` row is the authority, the suffix only picks which venue to ASK when a
  symbol is unresolved.
- A `symbol` row is written on first resolution, so a fresh DB needs no seeding.
- Backtests run each symbol's gap guard on ITS venue's calendar, and live orders
  carry `exchange = venue` (never a naked SMART order for a BVME listing).

`universes/ftse_italia.json` is a ready 100-name Borsa Italiana universe (FTSE
MIB + Italia Mid Cap). SEC EDGAR covers US filers only, so the fundamentals pass
SKIPS non-US series (summary: `Skipped (not US-listed): N`) instead of reporting
them as not found.

`--from` sets the history floor — earlier = deeper backfill plus the trailing
tail in one call. Its `0 fetch gaps`/`up to date` tail is _post-download_ output
and can print even on a successful fill; always confirm with:
```bash
uv run ibkr data query AAPL        # max date should advance
```

Needs an authenticated IBKR Gateway at `https://localhost:5000/v1/api`:

```bash
uv run python -c "import httpx;print(httpx.get('https://localhost:5000/v1/api/iserver/auth/status',verify=False,timeout=8).json().get('authenticated'))"  # True = ready
uv run python scripts/login_ibkr.py   # else login (.env holds creds)
```

`data query`/`preview` need no login, and the SEC fundamentals half of
`data dl` doesn't either — only its candle half touches the live Gateway.

### `bt sweep` — hyperparameter sweep

Sweeps a param grid over a strategy and ranks every combo by a chosen metric
(`--sort-by`, default `annual_return`). `PARAM_GRID` is a partial-config JSON
that deep-merges into the strategy config; any value that is a **list** is
swept (cartesian product over all sweepable leaves), scalars override once.

```bash
uv run ibkr bt sweep strat.json '{"strategy_params":{"position_size":[0.8,0.95],"drift_tolerance":[0.01,0.05]}}'
uv run ibkr bt sweep strat.json '{...grid...}' --sort-by sharpe_ratio --limit 5 --format json
```

Candle data loads once per distinct (symbol set, bar) and is window-sliced per
combo — no per-combo reload. Ranked by `--sort-by`; use `--limit` to show only
the top N.

Every report — `bt run|sweep|split|optimize`, text and `-F json` — draws from
one canonical metric set (Sharpe, Ann, MaxDD, Kurt, Skew, Win, Trades,
Scaled), so the columns and the JSON keys can never drift. The sweep table's
`params` column is one `k=v` per line, so a wide swept grid grows row height
instead of blowing the line width. `--format json` emits the same per-run
metric dict — including `kurtosis`, `skewness`, `scaled_trades` and
`win_rate` — under each result's `metrics`.

### `bt split` — in-sample vs out-of-sample validation

Evaluates a strategy's **fixed** parameter set across IS/OOS windows. Two modes:

- `--is-end <date>` — single anchor split: IS=`[trading_start, is_end]`, OOS=`[is_end+1d, trading_end]`.
- `--folds <n>` — expansion-window walk-forward: IS always starts at `trading_start` and grows, producing `n` non-empty folds.

```bash
uv run ibkr bt split strats/pass/<config>.json --folds 4
uv run ibkr bt split strats/pass/<config>.json --is-end 2020-12-31 --format json
```

Options: `--min-is-years` (walk-forward first-fold history floor, default 5.0),
`--train-start` (warmup override), `--format text|json`. Does **not** re-tune
params per fold — it answers _"given these locked params, how does performance
hold up out-of-sample?"_ The wide table pairs IS/OOS columns for every
canonical metric (incl. Kurt, Skew, Scaled); `-F json` emits the same per-run
metric dict per fold's `is`/`oos`.

Run folds in parallel across worker processes with `--workers N` (default `6`, max `6`).
Each fold (IS+OOS window pair) is independent; the shared candle + benchmark
feeds pickle once per worker, not per fold.

### `bt optimize` — walk-forward parameter optimization

Bridges `bt sweep` and `bt split`. Per fold: sweep the param grid **on the
fold's in-sample window**, pick the best combo (by `--sort-by`, default
`sharpe_ratio`), lock it, and run the **out-of-sample** window with those
params. OOS metrics are never optimized against.

```bash
uv run ibkr bt optimize strats/pass/<config>.json \
  '{"strategy_params":{"atr_mult":[1.5,2.0,2.5]}}' --folds 4
uv run ibkr bt optimize strat.json '{...grid...}' --is-end 2020-12-31 --format json
```

Param grid shape matches `bt sweep` (list-valued leaves swept, scalars
override once). **Honest about overfitting:** tuning per fold curve-fits the IS
window, and the OOS result prices that cost. If mean OOS Sharpe holds up across
folds, the edge is likely real; if IS is strong but OOS collapses, the grid is
fitting noise. Reports per-fold chosen params + IS/OOS metrics (same canonical
columns as `bt split`, incl. Scaled), and an aggregate of mean/min OOS Sharpe.
`-F json` emits the canonical per-run metric dict for both `is` and `oos`.

Run folds in parallel across worker processes with `--workers N` (default `6`, max `6`) —
each fold tunes its own IS window and validates its OOS independently (combos
inside a fold stay sequential).

### Parallelism (`--workers`)

`bt sweep`, `bt split` and `bt optimize` all accept `--workers N` (`sweep`
default `1` = sequential; `split`/`optimize` default `6`) to parallelize their
independent units of work — grid combos (sweep) or folds (split, optimize) —
across a **process pool** (`multiprocessing`
/ `concurrent.futures`), not threads. Backtests are CPU-bound, and because
their engine is pure over immutable inputs, separate worker processes get
isolation for free. The shared candle feed is pickled once per worker, and
deterministic streaming order is preserved for `--format text`.

**Hard cap: `N` ≤ 6.** `MAX_WORKERS` in `src/bt/parallel.py` is the single
truth. The CLI refuses a larger number (usage error, exit `2`) and the pool
clamps any programmatic request, because pooling past 6 oversubscribes the
host — the CPU is saturated and every extra worker is another full copy of the
feed, so it costs RAM and spawn time to finish no sooner. Effective workers
are additionally capped at the unit count, so `--workers` above the number of
combos/folds wastes nothing.

#### When to use `--workers`

`--workers` is a throughput knob, not a correctness one — every count returns
**identical** results. The question is only whether a process pool is _faster_.
There is a **fixed cost of ~2s per pooled run** (spawning a `forkserver` + worker
processes on Python 3.14), so the pool wins only when the units it parallelizes
are cheap by comparison. Roughly: if total compute is under a few seconds, keep
`--workers 1`; the pool starts paying off around many-combo sweeps and
many-fold splits over heavy feeds.

- **`bt sweep` — biggest win.** Parallelize the cartesian grid of combos. On a
  198-combo sweep this measured **≈3x faster with `--workers 8`** (41s → 14s)
  before the cap landed; `--workers 6` is the ceiling now. Reach for
  `--workers` whenever the grid has dozens of combos or the feed is large.
- **`bt split` — only with many folds / heavy feeds.** It parallelizes across
  folds, and each fold is just an IS+OOS pair. With a handful of folds on a
  small daily feed the ~2s spawn cost exceeds the compute, so `--workers 4`
  was **slower** (3s → 6s CLI wall-clock) than `--workers 1`. `--workers`
  helps here only for high `--folds` (e.g. 10+) or large intraday feeds.
- **`bt optimize` — same as split.** Fold-level parallelism; inside a fold the
  IS sweep stays sequential. Use `--workers` for many folds + a large grid.
  A single optimize is heavier than a split (grid × folds), so it benefits at
  lower fold counts than split.

**Memory scales with `--workers`.** Each pooled worker holds its own copy of the
loaded feed (the feed is pickled once per worker), so peak RSS grows roughly
with worker count on top of the parent. There is no fixed number to quote —
measure your actual per-run RSS (`/usr/bin/time -v`, or `ps` on a running
worker) before raising `--workers` on a large universe, and size it from a
**fresh measurement**: available RAM on a given machine varies widely between
runs, so a remembered number is not a budget.

**Rule of thumb:** `bt sweep` defaults to `--workers 1`; `bt split`/`bt optimize`
default to `6`. Raise `--workers` when a single unrunnable run
would take more than a few seconds (many combos, many folds, or heavy
per-candle data). When in doubt, time `--workers 1` first — if it is already
fast (<~2s), more workers will only add overhead. Stop at `6`: that is the
host budget, and the CLI refuses more. Effective workers are also capped at the
unit count, so an oversized `--workers` is harmless — it just costs spawn time.

All commands usable via `make run <subcommand> <args>`.

## Live Trading

`src/live/` runs the **same strategies the backtester runs**, as a one-shot
reconcile cycle you schedule yourself (there is no daemon):

```bash
# Reconcile and report; place nothing, write nothing, take no lock.
uv run ibkr live run strats/pass/<config>.json --adapter sim --dry-run

# Place through the Client Portal Gateway on a real account.
uv run ibkr live run strats/pass/<config>.json --adapter ibkr

# Keep the gateway up + logged in, fresh session 24/7 (foreground; Ctrl-C to
# stop supervising — the container keeps running). Default subcommand is `start`.
uv run ibkr gw start
# uv run ibkr gw          # same as above
uv run ibkr gw stop       # tear the compose stack down

# The gateway lifecycle is `ibkr gw`; a cycle only needs the session there.
# Top up candles separately with the existing orchestrator when you need them.

# Close lots manually through the normal cycle (synthetic close signals).
uv run ibkr live flatten strats/pass/<cfg>.json --scope <scope>
uv run ibkr live close strats/pass/<cfg>.json --scope <scope> --symbol AAPL
# Cancel one resting order by ref (broker-only; foreign refs refused).
uv run ibkr live cancel strats/pass/<cfg>.json --scope <scope> --order-ref <ref>
```

`--adapter sim` settles a paper book locally from a JSON fixture; `--adapter ibkr`
places real orders (and is the default). Precedence is `--adapter` > `[live] adapter`
in `config.toml` — that file is the one place the default lives, so change it there
rather than at a call site. (There is no `adapter` key in the strategy JSON.)

The gateway lifecycle lives in `ibkr gw`: `gw start` (the default subcommand)
brings the compose stack up detached, logs the session in via Playwright when
it is unauthenticated (`--mode paper|live`, default `$TRADING_MODE`), then
supervises the gateway in the foreground — a `/tickle` keepalive and a daily
container bounce for the fresh IBKR session. `gw stop` tears the stack down.
A cycle does not probe readiness — keeping the session fresh, logging in, and
deciding `paper` vs `live` are all `ibkr gw`'s job; `live run` just trades through
the session it finds. See `ibkr gw start --help` for the rest.

### The cycle

lease → fetch the book → freshness check → seed the broker → re-check open orders
→ read signals → reconcile → place the cohort → record outcomes → prune.
Nothing is placed until the book is fresh **and** the broker's working orders have
been read successfully.

Reconcile diffs **posture, not size**: closes always precede opens (so a close
funds the same cycle's open), absence of a signal is HOLD — never flatten — and
an order that only partially fills is a completed entry whose residual is not
chased; the shortfall is reported on the order instead.

### Order identity

Every order carries a client order id of the form `scope_tag-token`, derived
only from `(scope, symbol, action, position_id)` — **never** from the clock or
the decision bar — so a re-run over the same decision re-uses the same id and a
duplicate submission is absorbed by the broker's cOID dedupe. OPEN order state
lives at the broker, not in a local table: a cycle decides what exists from the
gateway's working-orders and executions reads, and reports an order it cannot
prove as unknown (`unresolved`) rather than guessing. Adoption looks for our own
`order_ref` on the gateway's working-orders read, so an order placed by any other
client can never be adopted.

### Guards on the order edge

- **close** — refused unless the account net is readable, is on the side being
  reduced, and is at least as large as the quantity sent, so a close cannot flip
  into an open on a shared account.
- **open** — the notional is bounded by the cash the sizer used, and the account
  net must agree with the net the ledger accounts for across all scopes; an
  unexplained net means a fill we cannot see.
- **cohort** — opens share ONE cash scale, the backtest's own rule including its
  commission reserve, and a closing quantity is floored so it can never overshoot
  the lot.
- **unsupported** — stop-loss, take-profit and limit orders are **refused**, not
  silently dropped; the live edge places market DAY orders only.

### State and locking

One sqlite file (`../data/live.db`, overridable via `IBKR_LIVE_DB_PATH`)
holds `live_strategy` and `live_execution`. A scope is
`<adapter>_<filename_stem>` — derived purely from the adapter and the config
path, so config edits never re-mint it; the config hash is an audit column on
`live_strategy`. There is no
separate position/cash table: the book is DERIVED from `live_execution` (cash is
the scope's `initial_capital` plus its `SUM(cash_delta)`). The live file is built
by one clean baseline migration (`live_0001_baseline`) and carries no legacy shape
to absorb. A cycle holds an OS advisory lock next to the database
(`<db>.<scope_tag>.cycle.lock`), so two overlapping cycles cannot place off the
same book, while two different scopes still run concurrently.

### Exit codes

| code | meaning                                                                                                  |
| ---- | -------------------------------------------------------------------------------------------------------- |
| `0`  | clean cycle                                                                                              |
| `1`  | config / stale data / gateway failure                                                                    |
| `2`  | usage error                                                                                              |
| `3`  | **unsafe cycle** — placement or resync error, or an order left unresolved, wedged, timed out or diverged |

Cron should alert on anything non-zero. `--allow-unsafe` forces `0` for callers
that consume the report themselves; it does not belong in a scheduled run.

Open gaps and the review backlog are tracked in [todo.md](todo.md).

## Toolchain

| Tool                        | Purpose            |
| --------------------------- | ------------------ |
| Python 3.14+                | Runtime            |
| `uv`                        | Package management |
| `ty`                        | Type checking      |
| `ruff format`               | Formatting         |
| `pytest` + `pytest-asyncio` | Testing            |
| `make`                      | Script runner      |

```bash
make check       # lint + format + typecheck + tests
make test        # all tests
make test-fast   # quick tests
```

## Key Types

```python
# StrategyConfig — loaded from JSON via load_strategy()
@dataclass
class StrategyConfig:
    name: str; strategy_type: str; symbols: list[str]
    initial_capital: float; commission: float
    training_start: str; training_end: str
    trading_start: str; trading_end: str
    bars: list[str]; strategy_params: dict
    rolling_window_size: int | None
    benchmark_symbols: list[str]

# BacktestResults — returned by run()
@dataclass(frozen=True)
class BacktestResults:
    pf: PortfolioResult         # all metrics + trades + equity curve
    data: dict                  # candles dict keyed by symbol
    final_state: BacktestState  # full state at end of backtest
    benchmark_curves: dict[str, pd.Series]
```

### Programmatic API

```python
from src.bt import load_strategy, Backtest, run, get_backtest_results_analysis
from src.bt.data_feed import load_candles
from src.bt.strategies import init_strat

config = load_strategy("strats/pass/momentum_compression_breakout_ae_gate_SPY.json")
bt = Backtest(config)
df = load_candles(config.symbols, bt.window.train_start, bt.window.test_end, config.bars[0])
results = run(bt, df, strat_mod=init_strat(config.strategy_type))
print(get_backtest_results_analysis(results.pf))
```

## IBKR REST API Client

The `ib-rest-api-client` package is a local dependency (`../ib-rest-api-client`), generated from `openapi.spec.json` (IBKR's OpenAPI spec).

> **Note:** the checked-in spec is **stale for `/iserver/account/orders`** — it
> lists no `order_ref`/`cOID` field, while the live Gateway echoes the client
> order id as `order_ref`. Captured responses under
> `src/live/adapters/ibkr/tests/fixtures/` are the contract for that endpoint.

### Setup

Run the Gateway login script before any data sync or API call:

```bash
export IBKR_USERNAME=...
export IBKR_PASSWORD=...
export TRADING_MODE=paper          # or "live"

uv run python scripts/login_ibkr.py
```

This logs into IBKR Client Portal Gateway via Playwright. The Gateway must be running (see `../client-portal/`).

### Regenerating the Client

After an API spec update:

```bash
cd ../ib-rest-api-client
uvx openapi-python-client generate --path ../py/openapi.spec.json --output-dir .
cd ../py && uv sync
```

## Resources

- **Strategy authoring & backtesting workflow**: [SKILL.md](SKILL.md) — read before any strategy work
- **Coding standards for contributors**: [AGENTS.md](AGENTS.md)
- **Open live-trading work**: [todo.md](todo.md)
