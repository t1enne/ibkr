Rehearsed on a read-only copy of the real 850MB file myself (`/tmp` only, source opened `mode=ro`; real file re-verified untouched: ENI.MI still `7`/`search:2026-12-14`, 712 symbols, ledger ≤ `data_0004`, WAL 0).

## Verdict

**APPROVE-WITH-CHANGES. GO** for applying `data_0005` to the real DB — after the one data step (ENI.MI correction) and the backup gate below.

## Closure

**B1 — FIXED, proven on the real file.** Gates run read-only first: `data_0005:174-199` `up()` calls `_audit_forward` before `_drop_candle_conid`/`_rekey_symbol`/`_rekey_broker_symbol`; chain is `_require_drop_column` → `_require_keyable_tickers` → `_require_agreement` → `_plan_forward` (`:206-227`). Agreement is `CAST(b.broker_id AS INTEGER) <> s.conid` with `LEFT JOIN` so a *missing* mapping also refuses (`:263-273`), names ≤20 rows + count, and tells the operator the exact `UPDATE`.
Rehearsal on the copy: **refused in 0.00s, WAL 0 bytes, `symbol.conid` and `candle.conid` intact, `peewee_migration` unchanged**, message `ENI.MI (conid 29816844, ibkr 7)`. Zero-write claim true of the FILE, not just the txn — prior minor resolved.
Pins: `test_data_0005_gates.py:133,164,177`. Revert analysis — removing `_require_agreement` from `_audit_forward` makes `153-155` (`pytest.raises(MigrationRefused)`) fail and `166` (`NAME not in _applied`) fail; `:177` also fails at its *first* `raises`. Reverting the `broker_id IS NULL` branch makes `:164` pass `up` (no raise) → fails. Both genuinely pinned, not tautological.

**M1 — FIXED.** `src/utils.py:52` `qualify(*split(symbol))` (no SQL `UPPER`, qualifier verbatim); `src/data/_shared.py:114,179` `normalise()` only; inline args via `_ticker_arg` → `click.UsageError` (`test_ticker.py:113` pins `unknown broker 'ETORO'`); bt feed loads `BTC@ibkr` and `btc@ibkr` (`test_data_feed.py:198-227`).

**M2 — FIXED.** `preflight.read_listings` is schema-aware (`preflight.py:160-162`), `db cli` delegates (`cli.py:144`, no `conid` left in it). Pins before/after plus "still names a mis-keyed row" by its `broker_symbol` id (`test_data_0005_gates.py:298,326`).

**M4 — FIXED, and it does kill the poisoning pattern.** One gate, `decide_mapping_write` (`broker_symbol.py:106-152`), used by `record_broker_id:293` (live `search:` path, `shared.py:111`) and the seed tool (`seed.py:167,204`). 18-case matrix = 3 sources × 3 sources × same/different id (`test_broker_symbol_strength.py:55`). Poisoning is stopped twice over: stored `seed`/`capture` + `search:` different id → `SourceConflict` (rank 1 < 2) — this is exactly ENI.MI, whose row came from `data_0004`'s backfill as `'seed'` (`data_0004:32`); and if a mapping were inserted straight over a disagreeing `symbol.conid`, B1 now refuses the migration.
**Operator is NOT locked out** — verified by running the seed tool against a copy re-poisoned to `7`:
- `{"ticker":"ENI.MI","broker_id":"29816844","source":"seed"}` → `update ibkr ENI.MI -> 29816844 (seed)`;
- same row with `source:"search:2026-12-14"` → loud refusal naming both ids and both sources.
Raw `UPDATE` (the path the migration's own refusal message prescribes) also works. So: no `--force` needed; `seed` source is the lawful escalation, and it is honest (operator verified). Only friction: an equal-strength fix needs the seed tool or raw SQL — documented in `seed.py`'s runbook.

**Minors — all closed.** (a) stderr note naming the id (`data_0005:311-320`, pinned `:215`); (b) `_require_collapse_safe:332-378` refuses mixed BTC/BTC@ibkr as `MigrationRefused` (pinned `:239`); (c) `broker_symbol_ddl()` is the single text, used by `data_0001`, `data_0004` (`LEGACY_`) and both 0005 rebuilds, pinned `test_broker_symbol_strength.py:122`; (d) convergence test `:282`; (e) `strats/wip/` gone, no code reference (only runtime `data/live.db` + a stale pid filename); M5 docstring rewritten (`symbols.py:100-127`) and no longer documents the impossible fallthrough.

Independent test check: `.venv/bin/python -m pytest test_data_0005_gates.py test_broker_symbol_strength.py -m db -q` → **14 passed in 1.44s**.

**Claim 6 (dev's rehearsal) — UNPROVEN.** No post-fix artifact in `/tmp` (only *my* prior-round `rehearse_down.py`, 11:08, and `mismatch.py`/`conv.py` at 11:04; fixed files are 11:34). The rehearsal exists only as `test_agreement_then_up_and_down_restore_the_verified_conid_exactly`, i.e. at *shape* level on a temp DB. I therefore ran the real thing on the copy: refuse (0.0s/0 WAL) → correct → `up` **7.7s / WAL 556MB**, 712 / 7,967,688 / 732, `BTC→BTC@ibkr`, `integrity ok` → `down` **29.2s** → ENI.MI `conid 29816844` on the symbol row **and all 25,287 candles**, BTC plain with 741192224, zero NULL conids, `integrity ok`. Precondition satisfied.

## GO — exact pre-flight (backup/restore, no `migrate --down`)

`run_down` is untouched: `--down --target data_0005` still unwinds `0001..0005`, and `data_0002`/`data_0004` are `down=None` → `IrreversibleMigrationError`. Recovery is the file, only.

1. **Verify, then correct ENI.MI first** — confirm 29816844 is the real contract (evidence: 25,287 candles under it) at IBKR. Then either `seed` file `{ibkr, ENI.MI, 29816844, seed}` + `--apply`, or `UPDATE broker_symbol SET broker_id='29816844', source='seed' WHERE broker='ibkr' AND ticker='ENI.MI'`. Nothing else may write it; `search:` cannot.
2. No writer holds the file: `fuser -v data/ibkr.db`; no bot/gateway.
3. `sqlite3 data/ibkr.db ".backup 'data/ibkr.pre-0005.db'"` (do not `cp` — WAL is 0 now but this cannot drift).
4. Verify backup: `PRAGMA integrity_check` + counts `712 / 7,967,688 / 732` + `symbol.conid`/`candle.conid` present.
5. Headroom **~2.4GB** (850 db + 556 WAL peak + 850 backup); 174G free — state it.
6. `db status` (expect only `data_0005` pending) → `db migrate --dry-run` → `db migrate` (one IMMEDIATE txn, all-or-nothing).
7. After: `db status`, re-run the three counts, `PRAGMA integrity_check`, `PRAGMA wal_checkpoint(TRUNCATE)` (556MB otherwise sits there), `ANALYZE` (stat1 stale after the rebuilds).
8. Recovery if step 6 fails: stop writers, restore `ibkr.pre-0005.db`.

Still missing (should-fix, doc only): the sequence lives only in `docs/etoro-data0005-review.md`; the repo has no operator runbook for a one-way, backup-dependent migration. No code change needed.

Residual risks: (i) 29816844 is an operator judgment — the code cannot tell 7 from 29816844; (ii) 556MB WAL spike must be checkpointed and the disk headroom respected; (iii) post-`up`, a `symbol` row with a known venue but no IBKR mapping is no longer flagged by preflight (it shows `ident='unmapped'` only for unknown venues) — the invariant is now carried by the atomic write path (`shared.py:104-111`), not by the gate; (iv) `migrate --down` stays unusable by design (M3 unchanged, correctly documented as restore-only).

db-marker pollution, one line: pre-existing peewee process-global binding, not a regression — but the repo should pin it: `py/Makefile:39` `test` uses `-m 'slow or not slow'`, a no-op filter that interleaves `db` tests with non-db ones; add a `test-db` target running `-m db` alone and make `test` use `-m 'not db'`.