# Review: eToro spec §D

**Verdict: REJECT §D as designed (table+dual-read+write-through over-engineered for 2 brokers); salvage D.2/D.4/D.6/D.8.**

Explicit answer: No. New table justified only by 3rd-broker extensibility spec itself defers. `etoro_id` column on `symbol` + offline-reviewed seed + read-only runtime miss=Err does same job, less machinery, no live-cycle writes.

## Blocking

- **B1 §D.7 dual-read inverts verified IBKR flow, drops verification.** Spec D.1: "DB conid preferred (broker.py:167-184)". False: `_db_conid_for_listing` broker.py:167-186 is tie-break only; `_default_conid_lookup` broker.py:218-249 *always* secdef-searches, exact-ticker matches, rejects `restricted` (:244), venue via `series_key(ticker,venue)` (:181). Mapping-first hit skips restricted/venue/delisting revalidation forever. Wrong/stale row = silent wrong-instrument placement, no expiry.
- **B2 No correction path.** PK `(broker,ticker)` + `INSERT OR IGNORE` + no `updated_at` (D.3 explicitly excluded) + `down=None`. Poisoned/wrong row (etoro search ambiguity, futures variant `SILVER` vs `SILVER.APR26` D.7, ticker reuse post-delisting) unfixable except hand SQL. Cache that cannot be corrected is liability, not cache.
- **B3 Write-through vs dry-run unspecified.** `pipeline.py:126`: dry-run "writes nothing at all"; `execute_cohort` pipeline.py:214 suppresses place. Spec never pins resolver call-site/dry flag. If resolution lands in read/attest path (reverse lookup D.3 needed there), dry-run writes data.db. Must pin: write-through only non-dry place path, or resolver takes `dry_run`.
- **B4 FK decorative.** D.3 FK ticker→symbol(ticker) ON UPDATE CASCADE. No `PRAGMA foreign_keys` anywhere (`grep src` = 0 hits); `connection.py:34` `_PRAGMAS={"journal_mode":"wal"}` only; raw `get_connection` connection.py:44-50 also off; zero `ForeignKeyField` in repo. FK never enforced: orphan rows on ticker re-key (exact data_0003 operator-fix scenario) silent. Also FK *requires* symbol row → kills D.2 rationale "etoro tickers may have candles with no IBKR conid" (symbol PK conid candles.py:22 NOT NULL). Spec internally inconsistent.
- **B5 Novel query-only model pattern mis-sold as precedent.** D.3: model NOT in `DATA_MODELS`, "precedent: fundamental". Opposite: `DATA_MODELS = CANDLE_MODELS + FUNDAMENTAL_MODELS` (models/__init__.py), `data_0001_baseline.up` creates fundamental via `create_tables(DATA_MODELS)` then `ensure_natural_key_index` (fundamentals.py:91). Index-outside-`create_tables` precedented; *table*-outside not. Fresh-file divergence risk either way (see simplification 3).

## Major

- **M1 §D.7 concurrency unaddressed.** Lease per-scope, other scopes concurrent (pipeline.py:119-124). Two scopes/bot+manual racing resolve+`INSERT OR IGNORE` same ticker: safe-ish via OR IGNORE, but divergent search results between racers → loser silently uses own in-memory id ≠ stored row. UNIQUE(broker,broker_id) violation → unhandled error path unspecified.
- **M2 §D.4 CHECK drift unpinned.** `BrokerName` derivation feasible/short — verified: options.py:34 `get_args(AdapterName)`, cli.py:100/bot/cli.py:77 `adapter_names()`, ~5 lines scope.py:29,35. But P1 grep-gate only counts `Literal[...]` text; no test parses DDL CHECK vs `get_args(BrokerName)`. Future broker in scope.py without `data_0005` table-rebuild (SQLite CHECK cannot ALTER) fails only at insert. Add parity test reading `sqlite_master`.
- **M3 §D.5 `down=None` argument weak.** Etoro rows "not reconstructible" — but re-resolvable by search; ibkr rows fully derivable from `symbol.conid`. Precedent exists (data_0002/live_0001-2 down=None, versions/__init__.py), so acceptable *if* table is seeded/reviewed. Under runtime write-through, irreversibility + B2 compound: bad rows permanent by design.
- **M4 §D.8 live.db no-change: holds, narrowly.** Verified: ledger.py:747 `_conid_of` isdigit→None safe; divergence.py:194-202 `_conid_of` raises loud; `load_book` ledger.py:335-350 callers ibkr-only (portfolio_source.py:220, cli.py:1454 guarded `adapter!="ibkr": continue`); `net_exposure` ledger.py:534-547 no scope filter matches `position_id==str(conid)` — prefixed `etoro:` never matches, closes phantom class *iff* etoro code never calls it (spec asserts, no guard/test pinned). Sim coherence (§D.6) fine: sim-first dispatch adapter.py:124 today.

## Minor

- TEXT opaque broker_id (D.3): cost small — int casts broker.py:187,249,363,827-833 centralized in `_conid` would absorb one `int()` at edge. Risk only normalization (`"0123"`≠`"123"`) unspecified. Int per-broker equally fine; TEXT not load-bearing.
- UNIQUE(broker,broker_id) + ticker index: needed only if table exists; column alt needs unique index on `etoro_id` anyway. Fine either design.
- §D.1 line claims otherwise accurate: symbol PK conid candles.py:21-30, ticker unique data_0003, cache broker.py:309, registries versions/__init__.py explicit tuples, runner.py:56 `atomic(IMMEDIATE)` batch.

## Top 5 simplifications (ranked)

1. **Cut new table entirely.** Replace: `etoro_instrument_id TEXT UNIQUE` nullable column on `symbol` (+ migration ADD COLUMN, down=None ok). IBKR keeps PK conid — zero dual-read, zero backfill SELECT, zero novel model pattern. Cost/risk: etoro-only ticker w/o symbol row unrepresentable — but FK already imposes that (B4), and signals need candles anyway. Alt wins unless 3rd broker funded.
2. **Cut runtime write-through.** Replace: offline seed from P0-proven fixtures (reviewed SQL/CSV), runtime read-only, miss=Err. Kills B2/B3/M1, dry-run invariant restored by construction. Cost: operator step per new instrument — rare, universe small. Spec's "offline seed = invented" wrong post-P0: fixtures are proof.
3. **If table kept: drop FK + CHECK, put model in DATA_MODELS.** Saves B5 divergence + B4 fiction; enforce broker vocab in Python (`BrokerName`) + parity test (M2). Cost: DB-level enum gone — no reader cares, Python is only writer.
4. **Cut ibkr dual-read.** IBKR resolution already works (secdef+DB tie-break). Mapping-first is optimization nobody asked for. If table kept, seed ibkr rows in migration, read mapping, miss→existing secdef flow unchanged (no legacy fallback layer, no write-through masking). Saves B1.
5. **Cut UNIQUE(broker,broker_id) reverse index initially.** Portfolio reverse lookup via per-cycle search/cache until proven hot. Cost: O(n) scan on tiny table per read — negligible at this scale; re-add with measurement.

## Residual risks if salvaged as above

Etoro search ambiguity/futures variants remain P0-gated (Q5) — seed-only makes error *visible/reviewable*, not impossible. Wrong seed still wrong placement; require exact-match + fixture test per row. `net_exposure` cross-scope ibkr summation pre-existing, unchanged.