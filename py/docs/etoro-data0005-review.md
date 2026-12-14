## Verdict

**APPROVE-WITH-CHANGES — but NO-GO to apply `data_0005` to the real DB as-is.**

Design is sound, most claims verified on a real copy. One blocker, found by rehearsal on the actual 850MB file: the inverse is **not** lossless, and a wrong routing id gets blessed.

---

## Evidence I generated (throwaway, `/tmp` only)

Copied `data/ibkr.db` via sqlite backup API, ran the repo runner on the copy:

| | measured |
|---|---|
| copy | 1.2s, 850MB |
| pending | `data_0005` only (0001–0004 recorded) ✓ |
| up | **7.0s**, WAL **555.6MB** ✓ (dev: 7.3s / 556MB) |
| after up | symbol 712, candle 7,967,688, broker 732; BTC→`BTC@ibkr` (4,142 candles), eToro→`BTC@etoro`; `integrity_check ok`; candle FK gone; `symbol_ticker_unique` gone |
| down | **27.7s**, WAL **720MB** (dev: 33.4s/556MB — WAL higher than reported) |
| down result | structurally perfect (FK, index, BTC plain, both broker rows) **but** `ENI.MI: 29816844 → 7` |

---

## Blockers

**B1 `src/db/migrations/versions/data_0005_ticker_identity.py:113-119` — `up()` never checks `symbol.conid == broker_symbol(ibkr).broker_id` before dropping the column.**
Real file has one disagreeing row: `symbol(29816844,'ENI.MI')` vs `broker_symbol('ibkr','ENI.MI','7', source='search:2026-12-14')` (written today, 25,287 candles under conid 29816844). Consequences, both proven on the copy:
- `up` silently makes `7` the only identity → `candles._refuse_unmapped_series` will hard-fail ENI.MI downloads; `broker._prefer_db_conid` tie-breaks on `7`.
- `down` rebuilds `conid` from the mapping → **symbol and 25,287 candle rows come back as 7**. Dev's claim "every dropped value is reconstructible / real inverse" is **false on this file**.
- Minimal fix: read-only gate as step 0 of `up()` (`symbol.conid <> CAST(broker_id AS INTEGER)` → `MigrationRefused` naming rows). Operator pre-flight: verify then correct the ENI.MI row to `29816844`.

---

## Majors

**M1 `src/utils.py:53` (bt data feed) — read path still folds the qualifier.** `get_local_candles` does `WHERE ticker = UPPER(?)` → `BTC@IBKR` → **zero bars**. Used by `src/bt/data_feed/__init__.py:187`, i.e. every backtest. Dev's "db.py fixed, no SQL UPPER" is only half the story: `db.py` was fixed, its callers were not.
Also `src/data/_shared.py:112,189` call `query_candles(sym.upper(), …)` → `normalise()` then raises `unknown broker 'ETORO'` (crash, not silent), and `:158` `map(str.upper, symbols)` mangles inline CLI args. Net: a qualified ticker is still unusable through `data preview|dl` and `bt run`.

**M2 `src/db/cli.py:144` + `src/db/migrations/preflight.py:144` — `ibkr db preflight` dies post-migration** (`SELECT conid … FROM symbol` → `no such column: conid`). The recommended operator sequence includes it; after apply it throws a traceback.

**M3 Rollback step in the operator plan does not exist.** `runner.run_down` (`src/db/migrations/runner.py:105-113`) takes *all* applied migrations and refuses if **any** has `down=None`; `data_0002` and `data_0004` have none → `db migrate --down --target data_0005 --yes` always raises `IrreversibleMigrationError`. Recovery = restore the file. (Side note: that docstring says target "remains applied" while the code unwinds it — pre-existing mismatch, don't build runbooks on it.)

**M4 `src/db/models/broker_symbol.py:186-193`, `src/live/adapters/etoro/seed.py:44-48` — unconditional `DO UPDATE` overwrites an existing id.** Now that `broker_symbol` is the sole authority, a `search:` re-seed re-points live routing and the candle-ownership guard. This is literally how ENI.MI became `7`. Any overwrite of a `seed`/`capture` id by a weaker source should refuse.

**M5 `src/data/symbols.py:118-121`** documents "a stored row with no IBKR mapping falls through to the API, which is what fills that mapping" — impossible: `src/data/ibkr/shared.py:98` raises because the symbol row already exists. Dead end documented as a feature (0 rows today, so no fire).

---

## Minors

- `data_0005:113-119` — "nothing has been written" is only true via the runner's one IMMEDIATE txn; the destructive `DROP COLUMN` runs *before* the refusals (`:131` is the sole pre-write gate), so a refusal costs 555MB of WAL. Move all read-only gates first.
- `data_0005:209` — if IBKR BTC = 741192224 but the eToro id differs, only IBKR is renamed and eToro stays plain `BTC`, silently, no warning.
- Fresh vs upgraded **converge** on columns/PK/indexes (verified) but `broker_symbol` DDL text differs (peewee `VARCHAR(255)`+column CHECK vs `TEXT`+table CHECK). Matters because both 0005 and 0004 detect state by matching `sqlite_master` text.
- `down()` with mixed `BTC` + `BTC@ibkr` candle rows fails as a raw `IntegrityError`, not `MigrationRefused` (txn rolls back, so safe, message poor).
- `strats/wip/etoro_btc_smoke.json` still lists `["BTC"]`, which will not exist post-0005. Note the deeper problem: `BTC@ibkr` is the **Grayscale ETF**, so retrying the smoke against it trades the same wrong instrument under a new name.
- `sqlite_stat1` stale after the rebuilds; `ANALYZE` after apply.
- Tests: behavioural pins are good (resolution via `broker_symbol`, writer without conid, refusal-before-write). Missing: (a) a test that `symbol.conid` agrees with the mapping (would have caught B1), (b) fresh-vs-upgraded schema comparison.

---

## Claims

| claim | result |
|---|---|
| symbol re-keyed to `ticker`, conid gone | verified (both paths) |
| `candle.conid` dropped in place, no 7.9M-row copy | verified — 7.0s, no row copy; FK child column drops fine on 3.46.1 with FK on or off; nothing else references it (real file has no views/triggers, candle index is `(ticker,timestamp)`) |
| version guard real, fail loud ≥3.35 | verified — `sqlite3.sqlite_version_info`, `MigrationRefused`, first statement in `up()` |
| no `PRAGMA foreign_keys` interaction | verified — only `journal_mode` is set; candle's FK is removed before `symbol` is dropped, so the ordering is safe even with FKs on |
| rename only on exact known evidence | verified — keys on ibkr id `741192224`; 20 legit cross-broker tickers left alone; other BTC mapping refuses by name |
| **down() real inverse** | **FALSE for one row** — see B1 |
| down() refuses loudly on missing mapping / orphan candle | verified (both refuse pre-write, tested) |
| `data_0001` edit legitimate | **verified and necessary** — without frozen DDL a fresh file builds today's `symbol` and `0003/0004` (which read `symbol.conid`) break. Fresh vs operator paths produce identical columns/PK/indexes. Real DB `sqlite_master` matches the frozen DDL byte-for-byte |
| conid-free writes, symbol+broker in one txn | verified (`shared.py` atomic; candle writer refuses unmapped series) |
| 963 test-fast / 382 targeted | **verified** — 963 passed (64s); db-marked `data`+`db`+`live.adapters` 47 passed; migration+ticker 29 passed |
| lint: only pre-existing debt | verified for new files (clean); remaining 40 codes are the legacy `Optional`/`timezone.utc` vintage |
| PEP 758 `except A, B:` | verified — `requires-python >=3.14`, pre-existing at `broker.py:186` |

---

## Operator sequence — corrections

Current plan (`cp` → `status` → `migrate` → `status`; rollback via `--down`) is **not sufficient**: the rollback branch cannot run (M3), and `db preflight` breaks after (M2).

Use this:

1. **Fix ENI.MI first** (verify `29816844` is the real contract, then `UPDATE broker_symbol SET broker_id='29816844' WHERE broker='ibkr' AND ticker='ENI.MI'`). Without this, `down` is lossy and ENI.MI routing changes. — *gate*
2. Confirm no writer holds the file: `fuser -v data/ibkr.db` (currently empty) and no bot/gateway process.
3. WAL is 0 bytes now, so a plain `cp` is fine — but prefer `sqlite3 data/ibkr.db ".backup '/path/ibkr.pre-0005.db'"` (or `PRAGMA wal_checkpoint(TRUNCATE)` before `cp`) so a future non-empty WAL cannot be missed.
4. Verify the backup: `sqlite3 -readonly backup.db "PRAGMA integrity_check"` and counts `712 / 7,967,688 / 732`.
5. Headroom: need **~2.4GB** (850 db + 720 WAL peak + 850 backup); 175G free — state it, don't assume it.
6. `db migrate --dry-run`, then `db migrate` (runs data then live; up is one IMMEDIATE txn — a failure rolls back whole, no partial state).
7. After: `db status`, re-run the three counts, `PRAGMA integrity_check`, `PRAGMA wal_checkpoint(TRUNCATE)` (555MB WAL will otherwise sit there), `ANALYZE`.
8. **Do not plan on `migrate --down`.** Recovery = stop writers, move the file aside, restore the `.backup`. If you want a rehearsed unwind, that only exists as the test-only `_ONLY_0005` registry.

GO/NO-GO: **NO-GO until step 1 is done** (and B1 added so it cannot recur). M1/M2 are needed before anyone points a strategy at `BTC@ibkr`, but they don't endanger the file.