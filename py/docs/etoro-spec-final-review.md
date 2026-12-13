**Verdict: APPROVE**

1. APPLIED-CORRECT — §B.9(c) L104-107 + §D.7 L407-409, L443-445: resolver/search failure blocks opens + flip open-leg only, NEVER closes/attest/flatten (pid-only). §E P2 pin L627-629 (respx 500 + held lot ⇒ close POSTs, flat; open ⇒ Err, no POST). No surviving wording contradicts (§B.9(a) fresh-GET guard is portfolio-read, not resolver).
2. APPLIED-CORRECT — §D.7 L469-473: one `BEGIN IMMEDIATE`, any violation rolls back all; id-swap trips UNIQUE mid-apply, two-step runbook note. P1 atomicity pin L590.
3. APPLIED-CORRECT — §D.4 L307-310: seed MUST `from src.live.scope import BrokerName`; grep gate to all `src/`, bt distinct. Verified `src/bt/types.py:53` = `Literal["sim","ibkr"]`. P1 gate L595-597.
4. APPLIED-CORRECT — Runbook spelling check §D.7 L488-489 (`'ibkr'`/`'etoro'` lowercase); TS-never-writes §D.2 L208-209 + §D.7 L491.
5. APPLIED-CORRECT — §E P1 L587-588: parametrize `'sim'`/`'ETORO'`/`''`.
6. APPLIED-CORRECT — §D.3 L283-285: ASCII `[0-9]+` at write AND parse, explicit anti-`isdigit()`.
7. APPLIED-CORRECT — §E L582 P1 gate includes `test_data_migrations.py`; poisoned-ibkr-row pin L588-589.
8. APPLIED-CORRECT — §D.3 L232-242 + §D.5 L360-362: baseline `create_tables(DATA_MODELS)` on fresh, `data_0004` IF NOT EXISTS + indexes/backfill both ways, `data_0001.up` untouched. Verified `data_0001_baseline.py:48-49` (runtime tuple, `bind_ctx`) + docstring L23-28 (fresh-only edits, new migration for existing files).
9. APPLIED-CORRECT — §B.15 L122-126, §C L167, §E L554, L598, L623-625: all `1d|daily` hits (L7,9,122,125,167,534,554,598,623-624) are HTF-resampled-on-read or negations; no false absolute survives. Verified: `resample.py:72-76,84` (`completed_only=True` default, no-lookahead semantics), cfg `strats/pass/momo_breadth_div_us.json` `bars=["1h","1d"]`, `bars[0]=='1h'` gate named in P1 L598 + P2 L624-625.

New blockers: none.