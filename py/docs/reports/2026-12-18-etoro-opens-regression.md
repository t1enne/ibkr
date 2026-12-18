# eToro opens gate — doc alignment + pass-universe coverage/proof

Date: 2026-12-18 late evening UTC (probes run 22:10–23:35Z).
Scope: doc alignment (3 spec spots) + coverage probe + read-only proof.
No orders were placed (every `live run` was `--dry-run`, which by code
(`src/live/pipeline.py:216-222` `execute_cohort`) places nothing at all),
no strats were edited, `data/ibkr.db` was touched **only** through
`python -m src.live.adapters.etoro.seed`, and nothing was committed.

## TL;DR

- **Resolver gate is source-shape-agnostic now** (`seed` | `search:<date>` |
  `capture:<date>`), the spec's three stale capture-only statements are
  aligned, and **no capture-gate rejection wording remains in code**
  (`grep -rn "only source\|requires capture\|only the etoro resolver accepts" src/`
  → 1 unrelated hit in `src/bt/engine/backtest.py:131`).
- **Opens coverage of the 4 pass universes: 231 of 238 symbols now pass the
  live triple-anchor** (was documented as 9/238 in the 2026-12-18 baseline).
  The 7 misses are `AQB, BYDDF, CGEN, KMDA, PSNL, RDHL, U` — **all 7 return
  zero search results on eToro** and have no `broker_symbol` row.
- **The 7 are not eToro-listable**, so the seed file written is empty
  (`docs/reports/2026-12-18-etoro-pass-universe-seed.json` = `[]`) and the
  apply wrote **0 rows**. Coverage cannot be improved by seeding.
- 4/4 config dry-runs are byte-identical before vs after the (empty) apply:
  `mfi` exit 3 (audit-hash refusal, operator decision), `momo` 6 signals /
  2 intents / 0 results, `vix_poc` and `vwatr` 0 signals. **0 rejected rows
  in any config** — a dry run never reaches placement, so rejection evidence
  comes from the resolver probe below.

## 1. Doc alignment (`docs/etoro-adapter-spec.md`)

Three current-contract statements corrected; `docs/etoro-capture-review.md`
left untouched (historical review record). `seed.py`, `SOURCE_RANK` and
`decide_mapping_write` were not modified — the code already accepted any
seed-legal source shape.

- **§D.4.1 step 4** (~L394-397): rows carry `source='seed'`/`'search:<date>'`/
  `'capture:<date>'`; the etoro resolver accepts any seed-legal source shape
  with the live triple-anchor (was: "`capture:<date>` — the only source the
  etoro resolver accepts").
- **§D.7** (~L481-486): gate restated as *stored `(etoro,ticker)→id` source
  matches the seed-legal `SOURCE_SHAPE` (`capture:<date>` | `seed` |
  `search:<date>`) AND live search returns exactly one
  `internalSymbolFull==ticker` (or sole `<TICKER>.US` variant) with canonical
  id == stored id AND instruments row id+`symbolFull` match; no metadata
  currency/tradability field required; any miss ⇒ Err, opens only; zero row
  writes*. The per-ticker-capture-for-opens sentence is dropped;
  `capture:` is now noted as the highest **seed-write** rank only.
- **Q5 table row** (~L694): same restatement, table-cell-safe (no `|`).

## 2. The 7 unmapped symbols — queried against live eToro

Probe: project's own client (`EtoroClient.from_env()` from
`src/live/adapters/etoro/adapter.py`), search matcher `_match()` + instruments
verifier `_verify()` from `scripts/etoro_backfill_ids.py` (exact
`internalSymbolFull`, else sole `<TICKER>.US`; instruments `symbolFull`
anchor). Credentials sourced from `~/.dotfiles/zsh/.zshscrt` — under the
sandbox's default shell `ETORO_PUBLIC_KEY`/`ETORO_API_KEY` are empty.
Sanity check in the same run: `AAPL` → id `1001` (search works).

| ticker | eToro search result | seed row written |
| --- | --- | --- |
| `AQB` | `totalItems=0`, no items | none |
| `BYDDF` | `totalItems=0`, no items | none |
| `CGEN` | `totalItems=0`, no items | none |
| `KMDA` | `totalItems=0`, no items | none |
| `PSNL` | `totalItems=0`, no items | none |
| `RDHL` | `totalItems=0`, no items | none |
| `U` | 20 items, all FX/index (`USDCAD`, `USDJPY`, `USDCHF`, `USDOLLAR`, `UK100`, `USDHKD`, …) — no `U` instrument | none |

All 7 are in `symbol` (and `candle`) so the seed tool's orphan check would
have passed; nothing was resolved to seed. These symbols **stay unopenable on
etoro** (the strategies run with a smaller openable universe unless the
universe changes — operator decision, see the baseline report §12).

Verification: all 7 already fail earlier than the source-shape check — the
resolver returns `Err[rejected] no etoro mapping row for <T>`.

## 3. Seed file + seed-tool plan/apply

- Seed file (kept in repo): `docs/reports/2026-12-18-etoro-pass-universe-seed.json`
  — content `[]` (a reviewed empty diff; only `search:` rows would ever be
  written here, never `capture:`).
- Plan: `uv run python -m src.live.adapters.etoro.seed docs/reports/2026-12-18-etoro-pass-universe-seed.json --db ../data/ibkr.db`
  → no diff lines, `dry run: no rows written`, exit 0.
- Apply: same command plus `--apply` → `applied 0 row(s)`, exit 0.
- `broker_symbol` totals unchanged: `etoro` 601 (591 `search:` + 10
  `capture:`), `ibkr` 712. No manual DB edit was made.

## 4. Read-only opens proof

### 4a. Dry-runs of the 4 pass configs (before vs after the apply)

Command per config:
`uv run ibkr live run strats/pass/<cfg>.json --adapter etoro --dry-run -F json`
(stderr: `etoro: --allow-oth ignored (no eToro meaning)` + `cycle exit N`).

| config | exit before/after | signals | intents | results | rejected rows | stderr note |
| --- | --- | --- | --- | --- | --- | --- |
| `mfi_pivotdiv_vixband` | 3 / 3 | — | — | — | — | `refused (exit 3): config changed while the book is exposed… audit hash: 55d2169d -> 3ee6c079` (audit-hash refusal, unchanged, operator decision) |
| `momo_breadth_div_us` | 0 / 0 | 6 | 2 (`UUP` long, `DBA` short) | 0 | 0 | `cycle exit 0` |
| `vix_poc_gate` | 0 / 0 | 0 | 0 | 0 | 0 | `cycle exit 0` |
| `vwatr_sel29_topk8` | 0 / 0 | 0 | 0 | 0 | 0 | `cycle exit 0` |

Before/after payloads are **identical** (diff on
`signals/intents/results/placement_error/divergences/warnings` → empty for
all three JSON configs; the `mfi` refusal text is identical). Warnings and
divergences are empty in all four.

**Why no rejected rows appear:** `execute_cohort` short-circuits on
`dry_run` (`src/live/pipeline.py:216-222`: *"a dry run or an empty cohort
places nothing"*), so `--dry-run` never calls `place_cohort` → `_place_open`
→ `resolve_ticker`. Confirmed empirically: 2 intents in `momo`, 0 results.
A `--dry-run` run therefore **cannot** exhibit resolver rejections — hence
4b. No capture-gate rejection wording appears anywhere it could appear:
the three rejection messages are `no etoro mapping row for <key>`,
`etoro mapping source unproven for <key>`, `etoro verification failed for
<key>` (`adapter.py:1431/1437/1456`).

### 4b. Resolver probe over the whole union (the actual opens gate)

Same resolver `_place_open` calls, invoked read-only against live eToro +
the data DB: `resolve_ticker` for all 238 union symbols, concurrency 3, 429s
re-probed sequentially until clean.

| | union | `Ok` (id verified) | `Err[rejected]` | `Err[rate_limit]` remaining |
| --- | --- | --- | --- | --- |
| before apply | 238 | **231** | 7 (`no etoro mapping row`) | 0 |
| after apply | 238 | **231** | 7 (same) | 0 |

Per-config, symbols not openable on etoro (identical before/after):

| config | symbols | openable | not openable |
| --- | --- | --- | --- |
| `mfi_pivotdiv_vixband` | 113 | 113 | 0 |
| `momo_breadth_div_us` | 17 | 17 | 0 |
| `vix_poc_gate` | 53 | 50 | 3 (`AQB BYDDF CGEN`) |
| `vwatr_sel29_topk8` | 140 | 133 | 7 (`AQB BYDDF CGEN KMDA PSNL RDHL U`) |

Distinct rejection wording across all 238: exactly one —
`Err[rejected] no etoro mapping row for <T>` ×7. **No capture-gate rejection
of any kind.** Passing symbols include the ~229 `search:`-only rows the
baseline reported as unopenable, e.g. `DDOG→6414`, `MTUM→4402`, `TSLA→1111`,
`NFLX→1127`, `UCTT→9045`; the 10 `capture:` rows (`SPY`, `BMY`, `CTAS`,
`INTC`, `ISRG`, `KHC`, `LRCX`, `MRVL`, `TER`, `BTC`) resolve the same way.

Note on 429s: the public search endpoint throttles at concurrency 3 — 16 of
238 calls were rate-limited on the first pass and all 16 succeeded on a
sequential retry (no ticker ended as a rate-limit failure in the final
numbers). This is a probe artifact, not a gate behaviour.

## 5. `make check`

Green: `All checks passed!` (ruff lint), format clean, typecheck clean,
`1092 passed, 179 deselected, 2 warnings in 9.07s` (the only warning is the
pre-existing `os.fork()` `DeprecationWarning` from `src/bot/tests/test_bot.py:373`).
The 19 extra tests vs the baseline's 1073 are the already-landed resolver-gate
tests in `src/live/adapters/etoro/tests/`.

## 6. Residual / follow-ups

- **7 universe symbols are unopenable on eToro** (`AQB BYDDF CGEN KMDA PSNL
  RDHL U`). If a strategy must trade them on eToro the universe needs
  amending; otherwise `vix_poc_gate` runs 50/53 and `vwatr_sel29_topk8`
  133/140 openable.
- `etoro_mfi_pivotdiv_vixband` is still refused (exit 3) by the audit-hash
  change with 8 open lots — operator decision from the baseline report §11.3,
  untouched here.
- A `--dry-run` cannot exercise the resolver; if a rejection proof per config
  is ever wanted from the CLI, it needs a read-only "resolve the universe"
  surface (today only this probe does it).
