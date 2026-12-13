## Verdict: APPROVE-WITH-CHANGES (minors only, no blockers — committable after 2 cheap fixes)

### Claims audit

| Claim | Verified? |
|---|---|
| P1–P4 probes, clamp verdict, no auto-clamp | ✅ w/ precision note — recomputed: P1 `43147.15/47941.15=0.900002` (−9.9998%, `0.9×open=43147.04`, Δ0.11 — README `fixtures/README.md:171` "= −10.000%" overprecise, immaterial); P2 SL request-exact, but vs openRate `0.85005` (bid≠fill base — README conflates bases, discriminator vs P1 still valid); P3 TP request-exact. No clamp code in adapter (grep: only docstring mention `adapter.py:127`) |
| P4 stable 0.01, no drift | ⚠️ Minor overclaim risk (`README.md:174,181`): valid for that one lot t0/60/300. Earlier capture's `0.01/0.21` (`README.md:110`) was **two lots at one read** — prior brief's temporal-drift reading was never proven; README says "not reproduced" without reconciling cross-lot vs temporal. Fix: one clause — "0.21 was a second lot's sentinel; sentinel value is lot-varying, never trusted." Code already treats any near-zero as `None`, so risk = docs only |
| `_level` guard, exactly-50% kept | ✅ `adapter.py:118-146`; symmetric wrong-side incl. shorts, equal-to-open dropped, `>0.5×open` dropped. Test pins all quadrants + boundary (`test_etoro_adapter.py:201`) |
| `read_book` Q3 lift, per-pid lots, unknown Err | ✅ `adapter.py:747-775`, `parse_portfolio:248-256`. Ledger keying consistent (`etoro:<pid>` both sides) |
| Divergence-vs-fold 2-lot test | ⚠️ Weak (`test_etoro_adapter.py:157-166`): asserts broker net 0.02 ≠ **empty** fold 0 — passes even if grouping were wrong; the pid/qty asserts carry the real signal. Rename/reword comment or fold actual fills. Test-quality minor, not a code defect |
| Resolver: `_tradability_proven` deleted, triple-anchor, miss⇒Err opens-only | ✅ `adapter.py:793-830`. Canonical int/str handled both sides (`canonical_broker_id`, `test_seed.py:116-121`). Cache only on success |
| Field names in fixtures | ✅/⚠️ `internalSymbolFull` proven `search.json`, `symbolFull` proven `instruments.json` — but **both fixtures are equity-only; no BTC row exists in either**. BTC extrapolation by API analogy; failure mode is Err (fail-closed), so minor residual, not false-pass |
| Seed BTC `capture:2026-12-13`, equities unchanged `search:` | ✅ `seed_etoro.json:9-14`; all 19 equity rows keep `search:2026-12-13` (gated out of opens, correct per-ticker scoping) |
| Settle poll ~12s GET-only, 1 POST | ✅ delays sum 12.0, reads at 0/0.5/1.5/3.5/6.5/9.5/12 (`adapter.py:68-71,992-1017`); dry-run returns before any poll (`adapter.py:889`); poll-GET failure continues polling → final `Err` ⇒ `UNRESOLVED`, never crash (lines 1011-1017, 1044-1051). Tests `test_etoro_placement.py:203,224` incl. exact read-count. Close condition (pid gone/reduced, `:1136-1144`) and open condition (unique fresh lot, `:1036-1042`) both correct |
| Header distinct UUID ≥2 via respx | ✅ `test_etoro_adapter.py:382-402`, asserts well-formed + distinct |
| Spec §B.8/Q1/Q2/Q3/Q5/Q9/Q10 | ✅ No drift found: `spec:446` gate verbatim, `:657` Q3, `:662-663` Q9-clamp/no-auto-clamp, `:100` poll. Counts (70/259/944) dev-attested, not re-run by reviewer |

### Findings (by leverage)

1. **should-fix (minor) `adapter.py:809`**: `source.startswith("capture:")` is laxer than spec `capture:<date>` and than seed.py's own regex (`seed.py:38-39,99`). A hand-edited DB row `capture:x` passes the adapter. Trust boundary is the reviewed seed tool, so forgery risk is operator-only — but tightening to the same date-shape regex is 2 lines and closes spec/code drift. Do it before commit.
2. **should-fix (minor) `adapter.py:824`**: symbol fallback `_pick(row,"symbolFull","internalSymbolFull")` loosens the verbatim gate (spec:446 says instruments `symbolFull` match). Prefer `symbolFull` only; fallback only adds false-pass surface.
3. **minor**: README P4 reconciliation + P1 precision (above). One-line edits.
4. **minor (test)**: divergence assert tautology (above); optionally fold real fills.
5. **Residual, spec-accepted**: unknown-instrument Err still traps `place_cohort` closes via `_fetch_full` Err (`adapter.py:891`) despite pid-only close path — resolver independence holds, portfolio-parse independence doesn't. Spec `:657` explicitly accepts; prior brief prescribed it. Note for P3, not this round.
6. Exactly-50% kept: **safe** — attest is exact-match vs intent (`adapter.py:492-496`); a kept bogus level ≠ intent ⇒ `UNPROTECTED`. No action.
7. `_sleep`/`_SETTLE_DELAYS_S` prod seams: acceptable, mirrors existing monkeypatch patterns; autouse fixture (`conftest.py:41`) scoped to etoro tests.

### Commit recommendation

Single coherent feat commit (spec+code+tests+seed-fixture cohere; splitting strands the gate from its spec). Optional pre-split if history hygiene matters: (1) `docs(etoro): record SL decode probes + Q5/Q9 spec redesign`, (2) `feat(etoro): capture-gated resolver, level guard, settle poll`. Suggested single message: `feat(etoro): Q3 partial lift, capture-source resolver, bounded settle poll`.