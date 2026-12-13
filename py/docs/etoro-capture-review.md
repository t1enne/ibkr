# Verdict: ACCEPT-WITH-NOTES

Capture package coherent, gates correctly NOT lifted by dev. Notes: SL undecodable yet (below), settle-once vs ~6-8s lag conflict, no UUID-distinctness test pin, demo credit/dates retained (harmless, non-secret).

## Fixture / README audit — Good

- Sanitization applied, consistent cross-file: `CID:0`, `token:"dummy-token"`, orderID `400000001/2/5`, pid `910000001/2/3`; open→pid→close cross-refs match (`400000001↔910000001`, `400000005↔910000003`). Gap `…003/4` = unretained 2nd close, stated in README. `instrumentID 100000` = public skill id. No real-looking tokens/ids.
- README = fixtures, all checked fields: Q1 refuted (2 lots, distinct pids/orderIDs), Q2 partial (executed == queued shape, `amount 0.0`, no pid/price), close `{orderForClose{orderType:19,statusID:1}}`, TP exact / SL≠requested, SPY Friday-close no-POST. `git status`: 7 new fixtures + README only, no code.
- Q9: attach-only proven; TP attaches as-requested, SL broker-adjusted. Q10 unchanged correct.

## SL semantics — numbers (computed)

- Armed: openRate 47967.44; requested SL 47487.76 = **−1.0000%**, TP 48447.10 = **+1.0000%**. Broker SL 43170.44: distance **4797.00 = 10.0005%** of openRate (10.0005× requested distance). Pure −10% of openRate = 43170.70, Δ0.26 ⇒ implied base 47967.16 (bid-at-fill vs openRate/ask, 0.28 spread — plausible).
- Unarmed: SL 0.01 / 0.21 = 2.1e-7 / 4.4e-6 of price ⇒ as prices, 99.9999% away = functionally no stop, yet `isNoStopLoss=false`. `_level()` (adapter.py:135) maps nonzero→real level ⇒ sentinel would be booked as a real stop 0.01. Poison if mapped naively.

Ranked hypotheses:
1. **Min-distance clamp ~10%** (long side). Fits 10.0005% exactly; TP at 1% unclamped ⇒ SL-side-specific min.
2. **Broker default 10% SL when requested SL invalid/ignored.** Same prediction at −1%/−5%; TP-exact argues field name right, but POST echo may just echo request.
3. **Encoding transform** (e.g. ÷1.1 = 43170.69, Δ0.25 — coincides w/ #1 at these numbers). Less parsimonious.
4. Field-mismatch-ignored: weak (TP same naming pattern attaches exact). Sanitization corruption: weak (internally consistent).

Unarmed sentinel: placeholder/default-init garbage most likely; drifts 0.01→0.21 in 8s unexplained (dynamic metric?).

Decode probes (design only, demo, tiny units, pre-register thresholds):
- P1 SL-only −5%: clamp/default → −10%.
- P2 SL-only −15%: clamp → −15% preserved; default/ignore → −10% again. **Discriminator.**
- P3 TP-only +1%: SL sentinel vs 10% default?
- P4 unarmed re-reads t+0/60/300s: sentinel drift?
- P5 (optional) short SL +5%: sign/min symmetry — shorts stay refused regardless.

## Q5 gate — spec flaw, redesign (a)+(b)

Spec §D.7 requires metadata-proven USD/by-units fields. Capture proves API exposes none (`fields=` silently ignored, SPY+BTC, searched everywhere). Gate unreachable by API design = adapter never trades = option (c), reject. Wrong-instrument risk under (b) alone: search exact-match-unique + canonical id == stored + `symbolFull` match triple-anchor mitigates futures variants (`SILVER` vs `SILVER.APR26` fails exact); residual same-ticker-different-instrument caught by id equality. (a) empirical capture anchors that the seeded id *executed as intended* (fill+rates). Scope (a) **per-ticker, no class generalization** — BTC capture does not license ETH/equities; each ticker needs own capture (equities in live hours). By-units capability proven per-id at capture date; terms-change residual accepted demo-only, real-money is separate gate.

Replacement §D.7/§F wording (≤3 lines):
> Resolver accepts iff stored `(etoro,ticker)→id` has `source=capture:<date>` (executed demo fill for that id) AND live search returns exactly one `internalSymbolFull==ticker` with canonical id == stored id AND instruments row id+`symbolFull` match. No metadata currency/tradability field required (API-proven absent); any miss ⇒ Err, opens only.

## Q3 partial lift — LIFT qty/pid mapping, keep SL/TP conservative

Per-trade proven: 2 lots, distinct pids, all `parse_position` fields present. Keeping full gate: `read_book` Err is fatal in `pipeline.read_portfolio` ⇒ any held lot kills every cycle incl. exit screening — trapped-position risk, worse than partial mapping. Lift with guard: drop levels that are wrong-side or >50% of openRate away (sentinel 0.01/0.21 ⇒ `None`; armed clamped 43170.44 kept as-is, attest exact-match vs intent stays `UNPROTECTED` — already fail-closed in `_level_attached`/`_settle_open`). TP armed preserved exact.

## Code invariants — verified

- Fresh UUID: `_headers()` adapter.py:285 `str(uuid.uuid4())` per request, single `_request` attempt, no httpx retry. Ambiguous POST ⇒ settle-read only, never re-POST (`_AMBIGUOUS_KINDS`, `place_cohort`). Test pin exists for no-re-POST (`test_ambiguous_post_settles_no_retry`, asserts exactly 1 POST) — **no test pins distinct x-request-ids** (grep 0 in tests).
- Settle lag vs code: `_settle_open/_settle_close` = ONE immediate re-read. Fixtures: lot visible ~8s, flat ~6s after 200s ⇒ happy-path close returns UNRESOLVED though broker closed; next cycle book-vs-ledger divergence exit 3 (safe, stalls). Recommend bounded GET-only poll (deadline ~12s, backoff), spec §B.8 amended explicitly. No re-POST under any poll.

## Next dev round (ordered, minimal)

1. Fixture parser tests on new captures (2-lot per-trade; unarmed sentinel; armed TP-exact/SL-clamped).
2. `_level` sanity guard in `parse_position` (direction-aware, >50% distance ⇒ `None`); pin fixtures.
3. `read_book`: remove non-empty gate, group lots per pid (mirror sim shape); unknown-instrument Err stays.
4. Resolver: replace `_tradability_proven` with capture-source seed check + existing live exact/id/symbol checks; seed BTC `100000 source=capture:2026-12-13` via offline tool. Spec §D.7/§F Q5 rewrite (above).
5. Settle poll GET-only in `_settle_open/_settle_close`; spec §B.8 amend.
6. Header test: distinct well-formed x-request-id across ≥2 requests.
7. Spec/README: Q1 REFUTED, Q2 partial-executed, Q3 partial, Q5 redesigned, Q9 attach-only, Q10 unchanged.
8. SL decode probes P1–P4 (operator/demo task) before any armed reliance; armed fills stay UNPROTECTED-by-attest until decoded.

**Commit fixtures: YES** — separate commit, fixtures+README only, before code changes above/evaluated with them. They are the Q1/Q2/Q3/Q5 evidence record; `portfolio_with_positions.json` stays labeled non-authoritative.