---
name: simple-strat
description: Simplify a strategy that has many parameters down to ~6-7 (lower is better) by rethinking it from first principles. Collapse redundant indicators/thresholds, derive values from data, optionally change the bar interval, and write the result as a SEPARATE lean strategy module + config. Use when asked to simplify a strategy, cut parameters, reduce knobs, or make a strategy leaner.
---

# Simple-Strat: parameter diet from first principles

## What this skill is (and what it is NOT)

Reducing a strategy to **fewer behavioral knobs** — target ≤ 7, ideally 5-6, lower is better — by changing the structure of the signal, not by deleting config keys.

Three traps this skill exists to prevent:

1. **The hidden-default trap.** Removing a key from `strategy_params` does NOT remove the knob: `Params.from_dict` fills the dataclass default and the old value stays live. A config with 5 keys over a module with 16 `Params` fields is not a simplified strategy. If the knob is gone, the **code** must not contain it.
2. **The magic-number trap.** Moving a threshold from JSON into a literal in the module is not a reduction — it is a hidden parameter. A literal is either *structural* (e.g. "close above the 200d SMA", no fitting) or *fitted* (counts as a knob, derive it or remove it).
3. **The refit trap.** Finding a different single indicator that scores better on the dev window is not simplification unless it deserves to replace the stack on mechanism. Port the *shape*, not the fit.

It is NOT a sweep-and-prune pass, not "find the best params", and not "add a filter to fix a weakness". If a fix needs a new knob, the design is not ready.

## Contract

- **Input:** a strategy config path (e.g. `strats/wip/foo.json`), or a strategy module name. If only a module is given, locate the config(s) referencing its `STRATEGY_TYPE` first.
- **Output:** a NEW lean strategy module + NEW lean config:
  - `src/bt/strategies/<stem>_lean.py`
  - `strats/wip/<name>_lean.json` (move to `strats/pass/` only after validation **and** user approval)
- **Never modify the original module or config.** The original is the control baseline.
- **Knob budget:** ≤ 7 behavior knobs in the lean module's `Params` + lean config; target 5-6; 3-4 is excellent when the mechanism is intact. Count every `Params` field that changes behavior, any fitted numeric constant left in strategy code, and any config key. Config plumbing (`symbols`, `trading_start/end`, `initial_capital`, `warmup`, `bars`, `exec_bars`, `commission`, `spread_bps`, `slippage_bps`, `benchmark_symbols`, `strategy_type`) is reported for reproducibility but not counted.
- **Separate files required** whenever logic, `Params`, or the signal changes. Copy the config only if `Params` is already minimal and the removed keys are provably dead — state that explicitly.
- Validate by **running** the strategy. Never write tests for strategies or configs (repo rule).
- Read the **full** `bt run` / `bt split` report — never `grep`/`head`/`tail` it, never re-derive metrics.
- No scratch result dumps. The lean module and its config are the only deliverables.

## Step 0 — Audit before changing anything

1. **Inventory the knobs at both layers.** Read `Params` in the module AND `strategy_params` in the config. Quick inventory:

```bash
uv run python - <<'PY'
import dataclasses, json
from src.bt.strategies import init_strat, resolve_params

cfg = json.load(open("strats/wip/<name>.json"))
mod = init_strat(cfg["strategy_type"])
p = resolve_params(cfg["strategy_type"], cfg["strategy_params"])
keys = sorted(cfg["strategy_params"])
fields = sorted(f.name for f in dataclasses.fields(p)) if dataclasses.is_dataclass(p) else keys
print("config keys:", len(keys), keys)
print("Params fields:", len(fields), fields)
print("hidden defaults:", sorted(set(fields) - set(keys)))
PY
```

Also scan the module for fitted literals (thresholds, multipliers, lookbacks, timeouts, caps) that are not in `Params`.

2. **Baseline run** the original config on its declared sample. Read the full report and record the canonical metrics: Sharpe, Ann, MaxDD, Kurt, Skew, Win, Trades, **Scaled**, **Rejected**; also record symbol count, window, `bars`, `exec_bars`, capital, fees. Non-zero `Scaled`/`Rejected` makes the run advisory across symbol permutations — carry that into every comparison.

3. **State the archetype + thesis in two sentences.** Archetype is one of **Mean Reversion / Trend / Arbitrage** (module docstring may declare it; if not, infer from the rules and say so). Then: what observable predicts what forward move, at what holding horizon, and what invalidates it. If the module's rules contradict the archetype, flag it before simplifying — the design error matters more than the param count.

4. **Write the audit table** (in the reply, not a file):  
   `param -> role (signal / trigger / selection / sizing / risk / exit / regime) -> type (theory / derived / fitted / structural) -> keep / collapse / derive / delete -> replacement`.

   Look for groups where several knobs perform one job; those are the biggest cuts.

## Step 1 — First-principles teardown

Work group by group, in this order:

1. **Find the carrier.** What is the ONE observable + condition that does the predictive work? If the entry needs four conditions, which one carries the thesis and which are confirmation? Keep the carrier. Fold genuine confirmation into a continuous score or delete it; do not keep three redundant filters.
2. **Derive instead of tune.** Replace absolute thresholds with data-derived quantities: percentile rank, rolling z-score, ATR/realized-vol normalization, rolling quantile, distance in vol units. A derived threshold has no knob.
3. **Collapse multi-indicator stacks.** Replace several indicators + bounds with ONE measure of the same invariant where possible:
   - RSI + MFI + OBV thresholds → one signed flow measure (e.g. OBV-slope z or MFI-centered percentile) with one gate or size map.
   - EMA fast/slow/cross + slope + ADX → one trend location/distance (price vs long EMA, or return z-score); the distance sizes.
   - ATR period + trail_len + trail_mult + entry-stop mult → one volatility unit (ATR) and one trail width; entry distance is the same unit.
   - VIX level + rank bounds + band factor → one VIX percentile-rank band → continuous size score.
   - pivot_bars + lookback + min_gap + min_osc_gap → one swing window + gaps measured in ATR or z units derived from it.
   - top_n + select_bars + risk_topk + risk_amp → one rank score + one top-k (or no selection); size from the score.
   - time_stop + arm_timeout + cooldown → one structural invalidation (trail/decay) or one horizon derived from the holding period.
   - several size tilts/caps → one continuous score→size map plus structural caps only.
4. **Prefer score→size over binary gates** (repo doctrine). A continuous score from bands/distances/fundamentals/macros replaces many static thresholds and degrades gracefully. Gate only at score extremes.
5. **Delete timing artifacts** (cooldowns, re-arm counts, confirmation counts) unless they encode the holding horizon itself; replace with the structural exit.
6. **Prune what doesn't serve the thesis.** If removal preserves the mechanism, delete. If it breaks the mechanism, state the reason and either derive the value or keep one knob with justification.

**Collapse test:** the replacement must serve the same mechanism and measure the same invariant more directly. If it only approximates the old fitted formula on the dev sample, it is a refit — reject it.

## Step 2 — Bar interval (explicit axis, not a default change)

- `bars[0]` is the strategy clock; `bars[1:]` are HTF feeds loaded alongside. `exec_bars` affects only `bt screen`/live, never research.
- Stored granularity is **30m** (`src/intervals.py::NATIVE_BAR`); coarser bars are resampled on read; anything finer than 30m is unavailable.
- Try one alternative interval when timing matters or bar-count params look arbitrary. Coarser can suppress noise; finer can improve stop/entry/exit timing or permit a simpler trigger. Compare the same lean config at both intervals.
- **Never silently reinterpret bar-count params.** Changing `bars[0]` changes the unit of every lookback/cooldown/trail-length. Either re-express them in time (hours/days) / derive from the window, or keep the signal on the original HTF via `ctx.ta(sym, interval="1d")` and use the finer base only for trigger/timing. Porting daily→finer execution is covered by `.agents/skills/downsample/SKILL.md`.
- `warmup` is a calendar duration (converted to bars at `bars[0]`); a strategy's own readiness bar count is interval-sensitive — verify enough history at a finer grid.
- Finer bars multiply trades and costs: check Trades, Scaled, Rejected, and drawdown concentration, not only Sharpe.

## Step 3 — Write the lean module + config

- New module `src/bt/strategies/<stem>_lean.py`. Discovery scans every `*.py` in `src/bt/strategies/` for modules with both `STRATEGY_TYPE` and `on_candle` (skip names starting with `_` and `utils`). `STRATEGY_TYPE` must be unique — use `"<old_type>_lean"`.
- New `Params(StrategyParams)` declares **only surviving knobs**; delete dead branches and dead fields. No `if False`, no deprecated params kept "for compatibility".
- Hard-code structural constants (with the rationale in a comment); never hard-code a fitted value to dodge the budget — that counts as a knob.
- Docstring: archetype, one-line thesis, why the lean rules preserve it, what was removed. No performance numbers or driftable stats.
- Typed, pure functions; no module-level mutable state (use `ctx.shared` on the stateful DSL).
- New config: copy, then update `name` (`<name>_lean`), `strategy_type`, and `strategy_params` to match the lean `Params` exactly. Keep symbols, window, capital, warmup, fees, benchmark symbols identical unless the single tested axis is the interval. State any deliberate deviation.

## Step 4 — Run baseline vs lean

- Run both on the **same** symbols / window / capital / fees / interval (unless testing interval as the axis). Read both FULL reports.
- Compare the canonical metric set plus knob count and interval in the reply.
- If the lean loses behavior: fix the **rule** or derive the value — do not restore a knob. Diagnose which removed quantity carried real information; reformulate it as a composite/derived measure.
- Sweeps over the lean are allowed only to confirm the surviving (`≤ 7`) knobs are not knife-edge. Never sweep to rescue a loser or to "match" the baseline.

## Step 5 — Validation gate and classification

- Default dev sample: 10 symbols, 2 years (repo Stage 1). If the user supplies a different sample, use it and state the deviation.
- Search first on the dev window until canonical Sharpe > **1.5**; only then spend OOS. Below 1.5, keep refining structurally or report/kill — do not split noise.
- Run `uv run ibkr bt split <lean config> --folds 4 --workers 6`; report per-fold OOS Sharpe + mean/min and IS→OOS decay. Compare to baseline folds if available.
- Classify: `strats/pass/` only with user approval; `strats/wip/` if promising; `strats/fail/` with the fail note if not. Original stays untouched.
- If the lean cannot clear the gate and no honest structural repair remains, say so — do not re-add the old knobs and call it simplified.

## Using `strats/pass/` — helpful, not gospel

- Read pass configs for **shape**: knob count, naming, continuous vs binary sizing/exit/selection, what the engine accepts. `strats/pass/vwatr_sel29_topk8.json` is the leanest current reference — but check its module `Params` too; config keys ≠ live knobs.
- Other pass configs are heavier; a pass file is not license to keep many params. Passing does not make a large knob set a target.
- **Never copy values.** A pass value was fitted to its signal, universe, and window. Copy the pattern, derive/verify your own.
- Not always helpful: a pass config may be another archetype, horizon, or scale, or its edge may live in code constants or HTF reads invisible in JSON. If it does not illuminate your thesis, ignore it.

## Reporting

Report, concisely:

1. Original module/config path and lean module/config path.
2. Archetype + thesis (1-2 lines).
3. Knob inventory: before → after counts; surviving knobs (name, role, why irreducible or why derived); structural constants hard-coded.
4. Removed/collapsed knobs: what went, what replaced it, or why deleted.
5. Interval: baseline `bars` vs lean `bars`; reason.
6. Metrics table baseline vs lean — Sharpe, Ann, MaxDD, Kurt, Skew, Win, Trades, Scaled, Rejected; plus `bt split` fold summary if run.
7. Verdict (`pass` / `wip` / `fail`) and the risk story from the tail metrics (kurtosis, skew, worst drawdown, per-symbol distortion).

## Failure signatures (recognise these)

- **Config shrunk, module untouched** → defaults still drive the old knobs. Write the sibling module.
- **Moments moved from JSON into code literals** → still params. Derive them or count them.
- **Sharpe holds on dev only after re-fitting the survivors** → not simplification; check OOS.
- **Finer interval lifts Sharpe but Trades/Scaled/Rejected or DD concentration explodes** → likely noise/cost artifact.
- **A pass config copied value-for-value** → wrong signal/window; invalid.
- **One "better" indicator replaced three only because it was fit on the same window** → refit, not collapse.
- **No coherent archetype/thesis** → cannot remove params from an unnamed idea; stop and report the structural problem first.

## Rules

- Separate lean module + config; never edit the original strategy or config.
- Target ≤ 7 behavioral knobs; list every survivor and why it cannot be derived or removed.
- Count `Params` fields + fitted code constants, not only JSON keys.
- Validate by running; no strategy tests.
- Full report only — no filtering, no re-derived metrics, no scratch report files.
- No sweep to rescue a loser. Sweeps only confirm the surviving knobs.
- `bt split` before calling it validated; `pass` classification needs user approval.
- Respect Stage 0 doctrine: declare the archetype; VIX is the only leading indicator (price-derived indicators confirm/time/exit); prefer dynamic score→size over binary filters; a strategy should self-observe its own recent performance (own DD, realized vol, MFE capture, win-rate) and scale size with it (size only, never a veto); every added knob needs a justification.
