# Assertion brief — fail-fast invariants in hot/critical code

**STATUS: TODO — run AFTER branch `policy-cleanup` (commits `8c3bf86`, `9addb53`) is merged to `main`.**

Why now: that branch removed ~20k lines of tests to clear `make policy`
(`test-loc < 25%`). Coverage was audited and the critical-path losses restored,
but the deletion pass showed how cheap behaviour is to lose when it lives only
in a test. Measured on `policy-cleanup`: `reconcile.py`, `book.py`,
`divergence.py`, `ledger.py`, `risk/pure.py`, `metrics.py`, `exchange/sim.py`,
`bot/registry.py` have **zero** `assert` statements; `pipeline.py`,
`identity.py`, `order_ref`, `orders.py`, `candle_store.py` have one each.

Goal: re-express the invariants that matter as in-code assertions at the site
that can violate them, so a regression fails at the first bad value instead of
in a downstream report — and without spending test lines.

Anchors below are **function names**, not line numbers (the merge will shift
them).

---

## Rules for every assertion you add

1. **Scalar, branch-free, side-effect-free.** One comparison on already-bound
   locals. No calls in the expression, no allocation, no `.copy()`, no
   `np.all(frame == …)` (that is a second pass over the data, not an assert).
2. **Boundary granularity only** — per bar, per order, per cycle, per fold.
   Never inside a per-row / per-tick numpy loop. `main` just landed a
   backtest *perf* commit; measure one `uv run ibkr bt run <cfg>` wall time
   before and after your change on a config that exercises the path.
3. **Unreachable in a correct run.** If an assert fires in the existing suite,
   the invariant or the code is wrong — stop and report, do not soften the
   assert. No `assert True  # placeholder`, no asserts that restate the line
   above.
4. **Data that is legitimately empty/None/NaN is not an assert.** Warmup bars,
   empty books, missing prices and `None` conids are normal inputs; assert only
   on values the code has already established are present.
5. **`assert` is stripped by `python -O`.** Fine for internal consistency
   invariants (repo doctrine, AGENTS.md § Negative-Space Programming). For the
   two money/order gates marked **RAISE** below, write `if not …: raise
   ValueError(...)` instead, so the gate survives `-O`.
6. Messages are short contracts (`"cohort scale must be in (0, 1]"`), no
   numbers that drift. `make policy` still applies: keep functions ≤ 3 params
   and ≤ 50 LOC, type annotations intact, docstrings ≤ 50 lines.
7. **No new tests are required** for these. If an assertion is only reachable
   via a construction the suite never makes, that is a signal the assertion is
   misplaced, not that you need a test.

---

## Tier 1 — pure invariants, cheapest, backstops a deleted test

| # | where | assert | backstops |
|---|---|---|---|
| A1 | `src/data/resample.py` — `resample_ohlcv`, `_session_anchored_resample`, `resample_multiindex` | per output bar: `high >= max(open, close)`, `low <= min(open, close)`, `high >= low` | the restored `high=max/low=min` test — this is exactly the max→first / min→first regression, and the resample output frame is small (per-bar agg, not a 1M-row scan) |
| A2 | `src/live/identity.py` — `order_ref`, `bar_token`, `intent_key`, `ref_prefix` | the composed ref contains `bar_token(decision_ts_ms)` and the 8-hex key token equals the crc32 of `(scope, symbol, action, position_id)`; `bar_token` output is lowercase base36 and contains no wall-clock digits | AGENTS.md invariant 2 (the order ref is bar-scoped, never wall-clock) at the mint site |
| A3 | `src/live/reconcile.py` — `reconcile`, `_close_intents`, `_open_intent`, `_settled_book` | every close intent's `position_id` is a lot the plan holds; never two intents for one `(symbol, action)`; an open intent is only emitted when `current_side != target_side`; a close intent never carries a size larger than the lot | reconcile posture — critical path (g) — was covered only by tests |
| A4 | `src/bt/portfolio/pure.py` — `cohort_cash_scale`, `_scale_opens` | `0 < scale <= 1` when a scale is returned; `scale is None` only when the budget cannot fund the cheapest open; after scaling, no open is `<= 0` (the floor-to-zero open is dropped, not emitted) | the shared cash-scale rule that sim, IBKR and the backtest all ride on |
| A5 | `src/bt/risk/pure.py` — `check_position_risk`, `_trail_stop`, `update_trailing_stop` | stop direction: long `stop < entry_price`, short `stop > entry_price`; `take_profit` mirrors it; a trailing stop only ever moves toward the price (long: `new_stop >= old_stop`) | a flipped stop is silent bleed; nothing asserts the sign for both sides |

## Tier 2 — money book, durability, order safety

| # | where | what | backstops |
|---|---|---|---|
| B1 | `src/live/adapters/ibkr/broker.py` — `place_cohort` / `_working_index` | **RAISE** — before any placement, the working-orders read must have succeeded and produced the index this cohort was diffed against (`if working_orders_result.is_err: raise …`). This is AGENTS.md invariant 1, currently re-derived in many tests and enforced only by control flow | never POST after a failed working-orders read |
| B2 | `src/live/ledger.py` — `_insert_execution`, `save_book`, `record_results` | **RAISE** on an append that would duplicate `(scope, execution_id)`; assert the folded book has no lot with `qty == 0` and no duplicate `position_id` inside a symbol's lot tuple | `live_execution` is an append-only fold and the only durable position record — a duplicate or zeroed lot is double exposure |
| B3 | `src/live/book.py` — `net_by_lot`, `net_by_symbol`, `open_lots`, `booked_net` | `sum(lot qty) == net_by_symbol[symbol]`; `open_lots` returns no zero-qty lot; a lot's side matches the sign of its net | the book is DERIVED from the fold; a fold bug is a silent sizing bug |
| B4 | `src/bt/portfolio/pure.py` — `apply_fills`, `_open_position`, `_close_position`, `_rebalance_position` | a fill's `qty` and its cash delta have the same magnitude; a position is never left in `portfolio.positions` with `qty == 0`; a close never leaves negative qty on the same lot | money/book accounting — critical path (c) |
| B5 | `src/live/pipeline.py` — `run_cycle`, `execute_cohort`, `_persist` | a dry run never reaches `place_cohort` or `_persist`; a cycle whose report is `unsafe` does not silently drop the unsafe outcome (assert the report's outcome tuple is non-empty when `is_unsafe()` is true) | durability — `--dry-run` writes nothing (critical path (f)) |

## Tier 3 — engine / data feed

| # | where | assert | backstops |
|---|---|---|---|
| C1 | `src/bt/engine/backtest.py` — the per-bar loop | `ts > prev_ts` (strictly increasing feed — a duplicated/out-of-order bar silently breaks HTF bucketing); a fill is never stamped earlier than the bar that emitted its signal | lookahead safety |
| C2 | `src/bt/engine/candle_store.py` — `advance`, `__getitem__`, `latest` | `advance` only moves the cursor forward; a cursor-truncated read never returns a row past the cursor | the lookahead guard is the whole reason the cursor exists |
| C3 | `src/data/ibkr/candles.py` — the gap/series builders (`planned_gaps`, `remaining_gaps`, `calculate_gaps`) | consecutive timestamps strictly increase; a gap span has `start < end`; spans are disjoint and ordered | the deleted `test_gaps` assertions |
| C4 | `src/bot/registry.py` — `resolve_targets` | when a registry row exists for the config, the resolved target reports `from_registry is True` and carries the row's scope | AGENTS.md § Bot logs: a scope is never re-minted when a registry row exists |

---

## Do not do

- Do not assert inside numpy/pandas vectorized expressions or per-row loops.
- Do not add asserts to `src/bt/strategies/**` — strategy modules are validated by
  running them; an assert on a market-derived value there can legitimately fire
  on real data and would kill a live strategy mid-run.
- Do not change any behaviour, signature, or control flow beyond the two
  **RAISE** gates (B1, B2) — those two must keep the exact refusal the code
  already performs, just made loud and `-O`-proof.
- Do not add or delete tests to make the gate happy; `make policy` must stay
  PASS. (Each added `src` line slightly *improves* the test-loc ratio — no
  budget concern here.)

## Verification

- `make check` → exit 0 (lint + format + typecheck + policy + test-fast).
- `make test` and, separately, `make test-db` → green, no assert firing.
- `make policy` → PASS, violations 0, baseline ok.
- One `uv run ibkr bt run <cfg under strats/pass/>` before and after: report the
  metric line and the wall time (Tier 1 A4/A5 and Tier 3 C1/C2 touch the hot
  path — no measurable slowdown is the bar).
- `uv run python -O -m pytest src scripts -q -m 'not db'` once, so you know
  which behaviour depends on asserts rather than raises (informational; the two
  RAISE gates must still refuse).

## Report

Per item: added / skipped (with why), the file:line and the invariant in one
sentence. Then: `make check` result, the `bt run` timing delta, and anything
that fired unexpectedly (that is a finding, not a nuisance).
