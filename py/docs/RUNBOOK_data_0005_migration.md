# RUNBOOK — one-way (backup-dependent) data migration

# RUNBOOK — one-way (backup-dependent) data migration

Applies to `data_0005_ticker_identity` and to any future migration of the same
kind. Deliberately written vendored-agnostic: the sequence is reusable, the
worked example is not.

For any data migration that **cannot be rolled back in code**. Classic shape: a
migration has `down=None`, so `migrate --down` is refused for the whole chain and
the only recovery is restoring the file you took before you started.

Worked example throughout: `data_0005_ticker_identity` (ticker identity, `conid`
removal, broker-id authority) on `data/ibkr.db`. Substitute the migration name,
the DB path and the expected row counts; the sequence does not change.

---

## 0. Why there is no `--down`

`runner.run_down` (`src/db/migrations/runner.py`) collects **all** applied
migrations and raises `IrreversibleMigrationError` if **any** of them has
`down=None`. In this repo `data_0002` and `data_0004` have no `down`, so even
`migrate --down --target <latest>` unwinds nothing — it refuses immediately.

Consequences, and they are not negotiable:

- `migrate --down` is **not** a rollback path. Do not put it in a plan, do not
  try it mid-incident.
- The pre-migration `.backup` file **is** the rollback path. Take it every time.
- "We can always unwind it" is false the moment the first `down=None` migration
  is applied. Treat every migration in such a chain as one-way.

## 1. Pre-flight (no writes to the real file)

Run all of this before touching anything. If any item fails, stop here — nothing
is committed yet, so stopping is free.

1. **Know what the migration refuses and why.** Read `up()` and its audit gates.
   Gates exist because the data, not the schema, decides whether the forward step
   is safe. Rehearse on a *copy* opened read-only; confirm the refusal text, the
   exit code, and that the copy's file is untouched (`WAL` still 0 bytes,
   `peewee_migration` unchanged) — not merely that the txn rolled back.
2. **Correct poisoned data first, using a lawful source.** A refusing gate usually
   means one row is wrong. Fix that row through the documented write path (seed
   tool, capture, operator command) so the fix carries an honest `source` value;
   raw `UPDATE` is the fallback, not the default. Do not use `--force` on the
   gate. Verify the row afterwards and record the before/after values.
3. **No writer holds the file.** `fuser -v <db>` must print nothing, and no bot,
   gateway or scheduler cycle may be running against it. A writer that appears
   mid-migration turns a clean abort into a corrupt half-state.
4. **Take the backup with the sqlite backup API**, not `cp`:

   ```
   sqlite3 data/ibkr.db ".backup 'data/ibkr.pre-<name>.db'"
   ```

   `.backup` is WAL-aware and consistent under a live reader; `cp` of a DB with a
   non-empty `-wal` silently loses committed pages. Naming: `pre-<migration>`.
5. **Verify the backup, immediately.** `PRAGMA integrity_check` = `ok`; the three
   row counts match the live DB exactly; and the columns the migration *drops*
   still exist in the backup (they are the rollback material). A backup that was
   never verified is not a backup.
6. **Disk headroom.** Peak usage is roughly `size(db) + size(backup) + WAL spike`,
   where the WAL spike is proportional to the rows the migration rewrites — in the
   `data_0005` rehearsal that was 556MB on top of an 850MB DB and an 850MB backup,
   ~2.4GB total. Check `df -h` on that volume and state the number out loud.
7. **Confirm exactly one thing is pending.** `ibkr db status` must show only the
   target migration pending. Anything else pending means the file is not in the
   state you rehearsed against.

## 2. Apply

```
uv run ibkr db status            # only <name> pending
uv run ibkr db migrate --dry-run  # prints the plan, writes nothing
uv run ibkr db migrate            # one IMMEDIATE txn, all-or-nothing
```

`up()` runs as a single immediate transaction: it either completes or leaves the
file exactly as it was. Record the wall time. **On any refusal or error: stop.**
Do not retry, do not "fix it up" with SQL, do not delete the backup. Capture the
verbatim message and go to §4.

## 3. Post-checks

1. `ibkr db status` — migration now applied, nothing pending.
2. Re-run the row counts recorded in §1.5; they must be unchanged unless the
   migration is *meant* to change them (then reconcile against the rehearsal).
3. Rewritten identities read as expected (for `data_0005`: `BTC` → `BTC@ibkr` plus
   a separate `BTC@etoro`).
4. `PRAGMA integrity_check` — `ok`.
5. `PRAGMA wal_checkpoint(TRUNCATE)` — otherwise the write-ahead log keeps the
   whole rewrite on disk indefinitely.
6. `ANALYZE` — `sqlite_stat1` is stale after table rebuilds; query plans regress
   until it is refreshed.
7. Smoke the read paths the review specifically called out — the CLI queries that
   touch the changed tables, `ibkr db preflight`, and one dry-run of the live path
   that consumes them (expect exit 0, zero POSTs, zero writes). Migrations here
   have historically broken `preflight` while leaving the tables fine.

## 4. Recovery

Recovery is a file restore. There is no `down`.

```
# 1. stop every writer (bots, gateways, schedulers)
# 2. restore
sqlite3 data/ibkr.pre-<name>.db ".backup 'data/ibkr.db'"
# 3. re-verify
sqlite3 data/ibkr.db "PRAGMA integrity_check;"
```

Then restart writers and investigate offline, on a copy. Restoring discards
everything written since the backup — which is why step 1.3 (no writer) comes
before the migration, not after it.

## 5. Cleanup

**Keep the backup** until the user says otherwise — typically for a few days of
normal read/write traffic and at least one successful bot cycle. It is the only
rollback that exists. Deleting it converts a recoverable mistake into data loss.

If a future migration introduces real `down()` functions for the whole chain,
this runbook's §4 can be relaxed to `migrate --down`; until then it cannot.
