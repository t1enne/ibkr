# eToro adapter spec — implementation spec (replaces etoro-adapter-plan + simplification-parity)

Status: spec only. No code in this change. Demo-first. Real money blocked §A.
Revised per `etoro-spec-review.md` + user decision B (keep `broker_symbol`
table + broker enum — enum WILL expand beyond 2 brokers; fix-map §D.9).
Strategy cadence is **hourly (1h base, DB-native)**; signals fire on 1h bars only.
`1d` appears solely as a resampled-on-read HTF aggregation of 1h candles
(completed buckets, `lookahead=false`; `src/data/resample.py`), never a stored
daily feed and never daily cadence (§B.15, §E).
Sources: prior plan+audit (../docs/, deleted with this spec), AGENTS.md, code
quoted file:line, eToro skill `~/.agents/skills/etoro/SKILL.md` (API facts only;
unproven = P0 question, never invented).

## A. Status / scope

- P0 fixture gate first (§E). No placement code before captured demo fixtures pass.
- Demo (`/demo/` paths, demo keys) first. Real-money placement blocked on:
  - Q1 idempotency — no client-order-id in skill; limit body: "Do not send
    `IsDiscounted`, `CID`" (SKILL.md:222); `x-request-id` = unique UUID **per
    request** (SKILL.md:43). Does reusing one `x-request-id` dedupe server-side?
    Unproven. Assume NO until demo proves otherwise.
  - Q2 open-POST response shape — returns `positionId`/`orderId`/units/price?
    Unproven. Gates fill attribution + lot keying.
  - Q3 portfolio semantics — net-per-instrument vs one positionID per trade?
    `positions[]`/`orders[]` exact fields + `credit`. Gates close + guards.
- One `etoro` scope per eToro account, Phase 1 (dedicated demo account).
  Two `etoro_*` scopes / human trading same account ⇒ `DIVERGENCE` exit 3.
  Accepted, fail-closed.
- Account currency assumed USD-compatible with strategy notionals. Refuse
  instrument if P0 metadata proves non-USD quote needing conversion (Q5).

## B. Adapter design (one file, sim-shape)

Create exactly:

- `src/live/adapters/etoro/__init__.py` — docstring only (mirror sim/ibkr layout).
- `src/live/adapters/etoro/adapter.py` — ALL of: HTTP client (httpx), auth/env,
  demo/real prefix, pure parsers, ticket building, guards, settle, adapter.
  ~One file by design: eToro MVP needs no broker/orders/mapping split (audit §1.1;
  ibkr's 8 files exist for gateway ticket/reply machinery eToro lacks).
- `src/live/adapters/etoro/tests/` — `conftest.py` (respx moving-state fake),
  fixtures (§E P0), tests (§E).

Modify (small, derived — no rewiring):

- `src/live/scope.py:29,35` — add etoro (§D enum derivation; `options`/CLI/bot
  derive choices from `AdapterName`, zero edits expected — verify in P1 tests).
- `src/live/adapter.py:105-126` `resolve_adapter` — explicit `etoro` branch
  (keyword-only `etoro_client=None`) BEFORE ibkr fallthrough at :126. Unknown
  adapter must fail closed, never fall through to ibkr (existing fallthrough
  is ibkr-only by construction today; etoro branch makes that explicit).
- `src/live/run_once.py:355,371` `_build_backend` — unchanged expected: gateway
  built only for ibkr (`:371`), etoro takes `gateway=None` path. Verify P1.
- `config.toml` `[live] adapter` comment += `"etoro"`; `SKILL.md` §Live one line (P3).

Explicitly unchanged: `pipeline.py`, `reconcile.py`, `divergence.py`,
`ledger_base.py`, `identity.py`, `pure.py`/`pure_plan.py`, `src/config.py`
(adapter stays unvalidated `str` at leaf; validation in `options`).

Design rules (all adopted from audit):

1. **Sim-shape book.** `owns_book=True` (cf. sim `adapters/sim/adapter.py:81`;
   ibkr `adapters/ibkr/adapter.py:49` is `False`). No advancing read, no
   trades-window fold, no history endpoint. Engine records place responses;
   divergence = ledger fold vs fresh portfolio read = real oracle.
   `read_book` never persists ⇒ dry-run safe by construction.
2. **By-units ONLY.** `POST .../market-open-orders/by-units`, body
   `InstrumentID, IsBuy, Leverage=1, AmountInUnits`. Cash guard pre-POST:
   `units*ref_price (+ modelled cost) <= cash_bound`. No by-amount branch:
   broker inventing qty from unknown price is unguardable. Instrument lacking
   by-units ⇒ refuse that symbol (fail-closed), don't add branch.
3. **`Leverage=1` pinned.** Required wire field; no leverage concept in
   `OrderIntent`. Never send other optional fields (`IsDiscounted`, `CID`,
   `IsNoStopLoss`, ...). Omit unspecified params (skill defaults rule).
4. **SL/TP = open-position fields, no bracket machinery.** Entry body carries
   `StopLossRate`/`TakeProfitRate` iff armed. NO reuse of ibkr `protect.py`
   OCA pair / REPLACE / cancel-pair-before-close. `attest_protection` = one
   fresh portfolio GET, compare attached rates per positionID; missing/mismatch
   ⇒ `UNPROTECTED` row; failed read ⇒ `UNPROTECTED` for every armed target.
   No POST from attest. Level tighten/ratchet DEFERRED (no amend endpoint, Q9;
   close+reopen forbidden substitute). Decode (2026-12-13 probes, fixtures
   README): TP attaches exact as requested; long SL clamps to a ~10%
   min-distance (a −15% request is preserved exact), while code never
   auto-clamps — any armed mismatch stays `UNPROTECTED` until decoded
   reliance is separately approved.
5. **Cohort scale = shared pure fn.** `cohort_cash_scale`
   (`src/bt/portfolio/pure.py:319`) called from `place_cohort` in place.
   No fork. Live tail mirrors ibkr: floor scaled qty, never round up;
   scaled-to-zero ⇒ `UNFUNDED` (exit 3) distinct from cash-exhaustion `REJECTED`.
   Close-fail drops cohort opens (same rule both adapters).
6. **Per-cycle instrument cache only.** Dict on adapter instance (adapter built
   per cycle; ibkr `_conid_cache` precedent `broker.py:309`). Search once per
   symbol per cycle. No DB TTL for cache — durable candidate rows are §D
   mapping table, cache is cycle-local memo of *verified* resolution (§D.7).
7. **Dual-casing = one `_pick(body, *names)` helper** in adapter.py. Request
   casing: PascalCase open (`InstrumentID`), sic `InstrumentId` on close —
   two literal sets, no casing framework.
8. **Ambiguity = `unresolved`, never re-POST same cycle.** POST timeout /
   unparseable reply ⇒ bounded GET-only settle poll (deadline ~12s,
   exponential-ish backoff over portfolio reads; amended §B.8 from the
   one-re-read design after capture lag evidence — lots visible ~8s,
   flat ~10s after close POST); unique fingerprint match
   (instrument, side, units≈sent) ⇒ `PLACED`; poll exhausted with
   zero/ambiguous ⇒ `UNRESOLVED`. NO re-POST under any poll outcome.
   Never `REJECTED` on ambiguity (AGENTS invariant 3). Next cycle's portfolio
   read + divergence guard is the resolving net.
9. **Fail-closed guards (pre-POST, every batch):** (a) ONE fresh portfolio GET
   succeeds — Err ⇒ Err, zero POSTs (invariant 1 analog: never POST after
   failed read); (b) open guard: account net per instrument vs book exposure,
   disagreement ⇒ `divergence`, excused only by own confirmed reducing fills
   this cycle (flip); (c) close guard: target pid in portfolio AND book-owned,
   units ≥ floor(qty), else refuse. **Close-path resolver independence (§D.7):
   closes, `attest_protection`, and manual flatten/close resolve by pid only
   (`etoro:` prefix strip at client edge); resolver/search failure blocks opens
   and flip's open-leg only, NEVER exits;** (d) duplicate block: any portfolio order
   same instrument+side(+rate) ⇒ block, unattributed match ⇒ `UNRESOLVED`,
   never adopt; (e) missing `cash_bound` ⇒ refuse open; (f) **price sanity**
   (docs/etoro-btc-tape-diagnosis.md §5c): after (e), before the POST, fetch
   the live rates for the resolved instrument and reject the open when
   `|intent.ref_price - mid| / mid` exceeds `0.05` for session-traded
   instruments or `0.10` for 24/7 crypto-class ones. The class signal is
   `instrumentTypeID == 10`, observed in **operator-captured demo data held
   outside this tree** (a BTC row); no fixture in this repo proves that id, so
   the 10% band is an operator-observed heuristic, not a capture. There is NO
   `priceSource` discriminator — `MTUM` ships `instrumentTypeID` 6 *with*
   `priceSource "eToro"`, so that pairing does not hold. Unknown, absent or
   non-numeric type ⇒ strict `0.05`; a stringified `"10"` is still coerced to
   10. Ref basis
   is `intent.ref_price` itself — the DB `candle` close `signals._ref_price`
   read and the sizer used, i.e. the intent's own price basis, so no new
   intent field exists. No usable quote (missing row, non-finite/non-positive
   or crossed bid/ask, failed rates read) ⇒ reject, NEVER place blind; a
   non-finite `ref_price` (NaN/±inf — which passes every comparison gate,
   since `nan > tol` is False) is rejected the same way. The
   rejection is `REJECTED` (exit 0), not `UNRESOLVED`: a wrong-price intent is
   known-bad, so it must not burn the settle poll or surface a phantom exit 3.
   **Operator note — a persistent collision is silent.** `REJECTED` is not in
   `_UNSAFE_OUTCOMES` (`src/live/report.py`), so a tape that keeps disagreeing
   with the live mid (e.g. the `symbol_ticker_unique` same-ticker trap in §F)
   produces the SAME exit-0 rejection every cycle: no alarm, no exit 3, the
   instrument simply never opens. Watch for a `rejected` row repeating on one
   symbol across cycles — that is a broken tape, not cash exhaustion.
   Pins (9 names / 12 cases): `test_price_guard_matching_mid_posts`,
   `test_price_guard_wrong_instrument_rejects_zero_posts` (the 20.47-vs-47958
   BTC/ETF case), `test_price_guard_missing_rate_rejects_zero_posts`,
   `test_price_guard_rates_read_failure_rejects_zero_posts`,
   `test_price_guard_session_boundary_pinned` (4.98% posts / 5.02% refuses),
   `test_price_guard_crypto_boundary_pinned` (7.5% posts at 10% / 10.09%
   refuses), `test_price_guard_crossed_or_zero_quote_rejects_zero_posts`,
   `test_price_guard_unknown_type_strict_boundary_pinned` (absent type ⇒ 5%,
   stringified `"10"` ⇒ 10%), `test_price_guard_nan_ref_price_rejects_zero_posts`
   — all in `src/live/adapters/etoro/tests/test_etoro_placement.py`.
10. **Dry-run double guard:** pipeline suppresses + adapter built with
    `dry_run=True` refuses placement internally. Zero POSTs, zero rows, no lease.
11. No new `FeedKind`; reuse `unresolved/divergence/unfunded/unprotected/
    rejected`, plus `pending` for an accepted queued order (safe, no fill).
    Exit codes unchanged (0/1/2/3).
12. Identity: internal `order_ref` minted per `identity.py` (bar-free
    `scope_tag-token`) for logging/report only — never sent (broker ignores it).
13. `--allow-oth` is honoured: the request is sent, and a closed-market
    queued `ordersForOpen` order is reported as accepted `pending` (no fill
    claimed, safe exit 0). Without it a queued open stays `unresolved`.
14. Marks: `openRate` from portfolio (sim precedent last-price=entry). No
    rates endpoint in MVP (see deferrals).
15. **Hourly strategy (1h base interval, DB-native).** Strategy base/cadence =
    1h bars, signals fire hourly on the latest *closed* 1h bar; market-closed
    behaviour is per hourly bar (§C, Q6, §E P0/P2). `1d` HTF bars are permitted
    ONLY as resampled-on-read aggregation of 1h candles (completed buckets,
    `lookahead=false` — `src/data/resample.py`; AGENTS HTF pattern: native 1h,
    other bars resampled never stored), never a stored daily feed, never daily
    cadence.

Deferred post-MVP (explicit, with reason):

| Deferred | Reason / trigger to revisit |
|---|---|
| `live cancel` CLI remap (by broker orderId) | No client ref to match; cancel-by-ref impossible. Adapter `cancel_order(order_id)` may exist internally; CLI refuses on etoro scope exit 1 explicit message. Revisit when Q10 answered. |
| Limit orders | LMT entries refused at edge (parity with ibkr `types.py`). Endpoint exists (SKILL.md:213) but resting-order semantics Q3/Q10 unproven. |
| By-amount opens | §B.2. Revisit only if P0 proves by-units rejected for target instruments. |
| Adopt / book-repair | Adopt-by-ref broken (no ref); ibkr `adopt.py` conid-typed. Defer; Phase-1 recovery = verify broker flat before `live rm`. |
| `pf` broker side (3rd branch) | Store side works once scope parses; broker side needs explicit branch — P3 operator parity, not MVP. `cli.py` `_pf_broker` else-branch hardcodes ibkr today — etoro must refuse explicitly until branch lands, never fall into ibkr reader. |
| History endpoint read | No attributable executions stream proven (Q4). Unused MVP. |
| Rates endpoint | Marks := `openRate`. Revisit if divergence marks prove inadequate. |
| Leverage > 1 | Pinned 1 (§B.3). |
| SL/TP amendment / ratchet | No endpoint (Q9). |
| Shorts | `IsBuy=false` broker-may-reject; refuse until Q5 proves shortable field. |
| Partial-close execution-id fix in `pure_plan` | `{pid}:open/:close` mint collides on partial-then-final close same pid. Pin behaviour with test P2; shared-code fix = deliberate separate decision. |

## C. Parity: sim / ibkr / etoro

Legend: `=` parity · `GAP-API` intentional (eToro API lacks it) · `RISK` accidental/under-proven.

| Row | sim | ibkr | etoro (this spec) | Verdict |
|---|---|---|---|---|
| read_book | JSON, side-effect-free | advancing+persist, `owns_book=False` | portfolio GET only, `owns_book=True`, no persist | = via sim; divergence oracle real (> ibkr same-source) |
| resync | fires sim stops | no-op | no-op (SL/TP server-side) | = ibkr |
| place opens | shared settle | MKT+guards+wait | by-units market, Leverage=1 | = core; GAP-API leverage fixed |
| closes/flips | per-lot intents | opposite MKT, cancel pair first | `POST .../positions/{pid}`, `UnitsToDeduct=null`=full; flip = close then open sequential | = core; RISK close-settle latency before same-symbol open unverified |
| partial fills | n/a | partial→`unfilled`+`filled_qty`, never topped up | executed shape = queued shape (Q2 partial): orderID only, settle-read units | RISK — report actual units from settle read, never invent, never top up |
| cohort scale / lone drop | shared rule | `scale_open_cohort` | same `cohort_cash_scale` in `place_cohort` | = achievable, pure reuse |
| attest SL/TP | resting-leg read | working-orders read | fresh portfolio compare per pid | GAP-API semantics differ (attached fields, no OCA, no amend) |
| cancel | adapter yes, CLI refused | by-ref | DELETE by broker `orderId` only (3 endpoints, kind ambiguity Q10) | GAP-API; CLI cancel deferred (§B) |
| adopt (working order) | n/a | ref-match | no client ref exists | GAP-API — dedupe model broken |
| dedupe / re-send | deterministic settle | cOID absorbs re-sends | NO broker dedupe; pre-POST read + fingerprint block + never re-POST ambiguous | GAP-API — critical; residual duplicate risk §F |
| adopt (book-repair CLI) | — | conid-typed | blocked by conid plumbing | GAP-API defer |
| flatten/close CLI | shared `_manual_close` | same | free once scope/resolve land | = |
| dry-run | pipeline + adapter refuse | same | same pattern | = |
| lease | per-scope flock | same | free (`etoro_<stem>` scope_tag) | = |
| bot | generic via Literal-derived choices | same | zero etoro-specific code expected | = (P3 smoke) |
| pf broker side | `read_sim_broker` | `read_ibkr_broker` | absent MVP; must refuse, not fall into ibkr branch | GAP-API defer P3 (accidental if claimed free — it is not) |
| instrument resolution | synthetic conid | secdef search always + DB tie-break + cache | §D seeded candidate row MUST re-verify vs live search/metadata exact-match every cycle; miss/mismatch/ambiguous ⇒ Err | = shape (always live-verified), different API |
| strategy interval | 1h bars (DB-native) | 1h bars | 1h base/cadence, signals hourly; `1d` HTF only as resampled-on-read 1h aggregation (completed buckets), never stored/daily cadence (§B.15) | = |
| shorts / leverage / LMT | long+short MKT | short yes, LMT refused | short may-reject (refuse till Q5), Lev=1, LMT refused | GAP-API |
| market-closed | n/a | OTH refused w/o `--allow-oth` | per closed 1h bar: no confirm concept; closed-market request sent, queued `ordersForOpen` ⇒ `pending` with `--allow-oth` (no fill claimed, safe) else `unresolved`; reject body ⇒ rejected, never auto-confirm, never carry an open intent across a closed hourly bar (Q6) | RISK if reply-loop assumed (closed queue = safe pending with flag) |
| ambiguity | n/a | settle via working read same cycle | `unresolved` same cycle; next-cycle read resolves | RISK same-cycle weaker, next-cycle = sim-strength |
| cash/cost | modelled both sides | broker commission booked | no commission reported (spread-based, unproven); `cost_provenance("etoro")` modelled branch, zero edit | = sim assumption, flag in P0 |

## D. Multi-broker DB (core)

### D.1 Verified current state (code, not AGENTS snapshot)

- Two files (`src/db/path.py:29-36`): data `../data/ibkr.db`, live
  `../data/live.db`. Cross-file FKs impossible; none attempted.
- `symbol` (`src/db/models/candles.py:21-30`): `conid INTEGER PK`, `ticker`,
  `name`, `market`, `currency`. Ticker uniqueness is NOT in the model — it is
  `CREATE UNIQUE INDEX symbol_ticker_unique ON symbol(ticker)`
  (`data_0003_symbol_ticker_unique.py:94`). Post-`data_0003`, ticker unique proven.
- `candle` (`candles.py:33-48`): `conid` legacy int column still present,
  `ticker`, `timestamp`, OHLCV. Canonical read index `(ticker, timestamp)`
  (TS-created; AGENTS §Schema — always filter by ticker, never join via conid).
- `live_execution` (`src/live/models.py:63-77`): `position_id TEXT` (l.66,
  comment: "`str(conid)` for IBKR; a sim lot's id"), PK `CompositeKey(scope,
  execution_id)` (l.77). No broker/conid column — by design.
- Latest migrations: data `data_0003`, live `live_0002`
  (`versions/__init__.py` registries). `DATA_MIGRATIONS`/`LIVE_MIGRATIONS`
  explicit tuples, order = contract (`__init__.py:1-11`).
- IBKR resolution today (unchanged by this spec): `_db_conid_for_listing`
  (`adapters/ibkr/broker.py:167-186`) is a *tie-break only* among secdef
  results; `_default_conid_lookup` (`broker.py:218-249`) **always** secdef-
  searches, requires exact-ticker match, rejects `restricted` (`:244`), and
  checks venue via `series_key(ticker, venue)` (`:181`). Per-cycle cache
  `broker.py:309`. Any `broker_symbol` ibkr row is seed/reference only and
  must never short-circuit this verification (§D.7, B1).

### D.2 Canonical key decision

- **Canonical broker-agnostic key = `ticker`, UPPERCASE** (series key).
  `symbol.ticker` unique (above), `candle` keyed `(ticker, timestamp)`.
- **NO broker column on `symbol` or `candle`.** Symbol/candle rows are
  broker-neutral research keys; one ticker may map to many brokers.
- **No `symbol`/`candle` schema change.** Minimal-change pick, justified:
  ticker already unique-indexed post-`data_0003`; PK stays `conid` (TS pipeline
  owns that file's creation). **TS pipeline owns `symbol`/`candle` only and must
  NEVER write `broker_symbol`** (§D.1/D.7 runbook is the sole manual-SQL exception,
  by the operator, not the pipeline). Adding broker-not-null columns would lie (etoro
  tickers may have candles with no IBKR conid → PK is already wrong shape for
  multi-broker; changing PK is a re-key of the TS-owned table — out of scope).
- **No FK from `broker_symbol.ticker` to `symbol(ticker)` (B4).** There is no
  `PRAGMA foreign_keys` anywhere in `src/` (grep = 0 hits) and zero
  `ForeignKeyField` uses, so an FK would be unenforced fiction. It would also
  contradict the rationale above: an etoro-only ticker may have `candle` rows
  keyed by ticker with **no** `symbol` row (symbol PK `conid` NOT NULL), so an
  FK to `symbol` would make that legitimate mapping un-insertable. Orphan
  prevention is app-level instead: the offline seed tool (§D.7) refuses a row
  whose ticker exists in neither `symbol(ticker)` nor `candle(ticker)`.

### D.3 New table: `broker_symbol` (data DB, alongside symbol/candle)

Table kept per user decision B (not reviewer simplification 1): the broker
enum **will expand beyond `ibkr`/`etoro`**, so a generic mapping table — not a
per-broker column — is the funded shape.

File: `src/db/models/broker_symbol.py` (model class `BrokerSymbolSchema`),
appended to `DATA_MODELS` in `src/db/models/__init__.py` (B5). This follows
the `fundamental` precedent exactly: `DATA_MODELS = CANDLE_MODELS +
FUNDAMENTAL_MODELS` (`models/__init__.py:29`). **Fresh-path mechanism (pinned,
verified in code):** `data_0001_baseline.up` (`data_0001_baseline.py:48-51`) runs
`db.create_tables(DATA_MODELS)` reading the *current* `DATA_MODELS` tuple at
runtime — so once `BrokerSymbolSchema` is appended, a fresh file gets the table
from the baseline with zero edits to `data_0001.up`. **Do NOT edit frozen
`data_0001.up`** (its docstring `:23-28` reserves edits for fresh-only and
requires schema reaching existing files to land in a NEW migration). Index
creation on fresh files is NOT relied on from baseline: `data_0004` (below) runs
on every fresh file too (version registry empty) and its `IF NOT EXISTS` table +
`ensure_broker_symbol_indexes` are idempotent no-ops after baseline creation,
then backfill. So: table via baseline-`create_tables(DATA_MODELS)` on fresh,
via `data_0004` `IF NOT EXISTS` on existing; indexes/backfill via `data_0004`
both ways. No query-only orphan model.

Schema (peewee model is authority for columns/PK; migration §D.5 uses the
same column set for pre-existing DBs):

```
broker     TEXT NOT NULL          -- Python-side vocab only, no DB CHECK (M2/§D.4)
ticker     TEXT NOT NULL          -- UPPERCASE series key, CHECK (ticker = UPPER(ticker))
broker_id  TEXT NOT NULL          -- canonical decimal string (normalization below)
updated_at TEXT NOT NULL          -- ISO8601 UTC, set by seed tool at upsert
source     TEXT NOT NULL          -- 'seed' | 'search:<YYYY-MM-DD>' (seed tool only)
PRIMARY KEY (broker, ticker)
UNIQUE (broker, broker_id)        -- ensured post-create_tables, see below
INDEX (ticker)                    -- reverse lookup instrument -> ticker
```

- PK `(broker, ticker)`: one broker id per ticker per broker. Lookup path.
- `UNIQUE (broker, broker_id)`: one ticker per broker id per broker (catches
  search resolving two tickers to one instrument; seed-tool conflict surfaces
  loudly, §D.7 correction path).
- Index on `ticker`: reverse lookup (instrument → ticker) for portfolio reads.
- **Indexes ensured post-`create_tables`**, per the
  `ensure_natural_key_index` precedent (`fundamentals.py:91`):
  `ensure_broker_symbol_indexes(db_conn)` in `broker_symbol.py` creates the
  `UNIQUE (broker, broker_id)` index and the ticker index `IF NOT EXISTS`;
  called by `data_0004` only (runs on both fresh and existing files, §D.5) —
  never by editing frozen `data_0001.up`.
- **No FK** (B4, §D.2): no `PRAGMA foreign_keys` in repo, so a declared FK
  would never fire; orphan tickers are prevented by the seed tool's app-level
  `symbol`/`candle` existence check, not DB fiction.
- **No DB CHECK on `broker`** (M2 decision (i), §D.4). The uppercase-ticker
  CHECK stays: it is a series-key invariant, not an enum spelling.
- `updated_at`/`source`: kept, minimal justification — B2 correction path
  needs to answer *when did this row change, and from what evidence*;
  without them a wrong/stale row is indistinguishable from a verified one.
  Only the offline seed tool writes them (§D.7); runtime never does (B3).
  `source='seed'` = operator-reviewed seed file; `source='search:<date>'` =
  seed row captured from a live-search probe on that date (still reviewed
  before apply, §D.7).
- `broker_id TEXT`, opaque, **canonical decimal string**: normalized at the
  seed-tool write edge and at every parse edge — **ASCII regex `[0-9]+` at write
  (seed) AND parse (edge `int()`) — NOT `str.isdigit()`** (Unicode digits like
  `'١٢٣'`/`'²'` pass `isdigit()` but must be rejected). Strip leading zeros
  (`"0123"` → `"123"`; all-zero → `"0"`), reject empty, `+123`, spaces, `1e3`,
  and any non-`[0-9]` char. So
  `"0123" ≠ "123"` divergence is resolved by canonicalization, never stored
  ambiguous. IBKR conid stored as text (`CAST(conid AS TEXT)`); eToro
  `instrumentID` as text. Justification: kills phantom-conid int semantics
  (`ledger._conid_of` isdigit→int, `divergence._conid_of` int fold — §D.8);
  eToro ids arrive in mixed-casing JSON fields, proven only as numbers, no
  arithmetic ever performed. Int column would invite `int()` parses forever.
  `broker_id`→int conversion happens once at each adapter's edge (ibkr
  gateway, etoro HTTP body); everywhere upstream ids stay TEXT.

### D.4 Broker enum — one Python definition, no DB CHECK

DECISION (M2): **option (i) — drop the DB CHECK.** `BrokerName` in
`src/live/scope.py` is the sole enum definition; the only writers are Python
(the seed tool validates `broker in get_args(BrokerName)` before any insert,
plus a test pinning that rejection), so a DB CHECK guards against no real
reader. Expansion = one `Literal` entry + one dispatch branch, zero
migration — the right trade for an enum that will grow (decision B).

**Name collision (pinned):** `src/bt/types.py:53` already defines
`BrokerName = Literal["sim", "ibkr"]` (StrategyConfig vocab — a *different*
symbol). The seed tool MUST import `from src.live.scope import BrokerName`
explicitly (never bare `BrokerName`); the P1 grep gate extends to all of `src/`
noting bt's `BrokerName` is distinct vocab, live `scope.BrokerName` is the enum
source for `broker_symbol`.

Justification (2–3 lines): (a) no reader needs DB-level enforcement — every
writer is Python and validates at its edge; (b) SQLite cannot ALTER a CHECK,
so option (ii) would tax every new broker with a table-rebuild migration +
`sqlite_master` parity test forever; (c) the reviewer's simplification 3
reaches the same conclusion ("no reader cares, Python is only writer").

Home: **`src/live/scope.py`** (next to scope grammar; db layer is leaf and
must not import `src.live` — AGENTS §Database leaf rule. The seed tool lives
live-side / script-side and imports `BrokerName` from there; the db model
stores plain `TEXT` and its docstring names `scope.BrokerName` as vocab
authority without importing it.)

```python
BrokerName = Literal["ibkr", "etoro"]          # THE mapping-broker enum
AdapterName = Literal[*get_args(BrokerName), "sim"]  # flattened HERE, derived
_ADAPTERS = (*get_args(BrokerName), "sim")       # derived tuple
```

Flattening lives at this definition (plain `get_args(AdapterName)` in
`options.py` suffices) — `options.py` is unchanged, no recursive helper.

- `scope.py:29,35` replaced by derivation above. `parse_scope` (:74) checks
  `_ADAPTERS` unchanged in behaviour + etoro.
- Adapter dispatch (`adapter.py:105`): branch on membership, not string lists:
  `sim` first (synthetic, §D.6), then `etoro`, ibkr last explicit. No second
  `Literal["ibkr","etoro"]` text anywhere — grep gate in P1 tests (§E).
- Seed-tool validation is the enforcement point (M2): broker not in
  `get_args(BrokerName)` ⇒ refuse before SQL, covered by a test (§E P1).
  No `sqlite_master` parity test needed because no CHECK exists to drift.

#### D.4.1 Adding broker #3 (expansion procedure)

1. `scope.py`: add the name to `BrokerName` `Literal` (single spelling;
   `AdapterName`/`_ADAPTERS`/CLI/bot choices derive automatically).
2. `adapter.py` `resolve_adapter`: add an explicit branch for the new broker
   before the ibkr fallthrough; unknown adapters still fail closed.
3. New adapter implementation (its own package under `src/live/adapters/`,
   sim-shape if it can own its book).
4. Seed rows: offline seed tool (§D.7) after P0-style fixtures prove ids;
   rows carry `source='seed'`/`'search:<date>'`/`'capture:<date>'`; the
   etoro resolver accepts any seed-legal source shape (`seed` |
   `search:<date>` | `capture:<date>`) with the live triple-anchor.
   **No migration** (no CHECK
   to rebuild, no per-broker column) — this is the payoff of decision (i).
5. Tests: scope parse, dispatch, seed-tool vocab acceptance for the new
   name, resolver read-only contract (§D.7), `make check`.

### D.5 Migration: `data_0004_broker_symbol` (data DB only)

- Placement: append to `DATA_MIGRATIONS` in `versions/__init__.py` after
  `data_0003` (explicit order; one `BEGIN IMMEDIATE` batch per AGENTS).
  `LIVE_MIGRATIONS` untouched.
- `up` (runs on fresh AND existing DBs; pinned fresh mechanism §D.3:
  baseline `create_tables(DATA_MODELS)` may already have made the table on a
  fresh file, `data_0004` alone must suffice via `IF NOT EXISTS` — and
  `data_0001.up` is NOT edited): (1) `CREATE TABLE IF NOT EXISTS
  broker_symbol` with §D.3 columns/PK (no FK, no broker CHECK);
  (2) `ensure_broker_symbol_indexes(...)` (§D.3); (3) backfill ibkr rows
  with a plain `INSERT ... SELECT 'ibkr', UPPER(ticker), CAST(conid AS TEXT),
  <seed timestamp>, 'seed' FROM symbol` — migration runs once per DB version
  (registry-guarded), so no `INSERT OR IGNORE` is needed or permitted
  anywhere in this design (B2): a conflict must fail loudly, not silently
  keep a possibly-wrong row. Idempotence for re-runs is the version registry,
  not `OR IGNORE`.
- `down`: **None (irreversible).** Acceptable now (reviewer M3): under the
  read-only runtime, rows are only ever created by the reviewed seed tool /
  migration backfill, both reconstructible by re-running the seed tool;
  ibkr rows are fully derivable from `symbol.conid`. `run_down` refusal is
  the correct behaviour (AGENTS §Migrations).
- Etoro rows: none seeded by the migration. Empty until the offline seed
  tool (§D.7) is run post-P0 with reviewed rows.
- Live DB (`live.db`): **unchanged. No live migration.** Cross-DB: no FK
  (different files, `path.py` split deliberate).

### D.6 Sim exception

Sim is synthetic: no `broker_symbol` rows, ever. Enum for mapping stays
`('ibkr','etoro', ...)` — sim widening it would poison the vocab with a
non-broker. Bypass: dispatch branches sim first (`adapter.py:124` today);
sim adapter never consults mapping (synthetic conids/ids, JSON book).
`BrokerName` excludes sim by construction (§D.4); `AdapterName` adds it back
Python-side only.

### D.7 Resolution flow + lifecycle — read-only runtime (B1/B2/B3/M1)

#### Resolver contract (pinned, all call-sites)

**The resolver is READ-ONLY in every cycle path — read, place, attest; dry
or not.** No cycle ever writes to the data DB (`broker_symbol` included).
Writes happen only outside cycles: migration `data_0004` and the offline
seed tool. This kills the dry-run ambiguity by construction (B3:
`pipeline.py:126` "writes nothing at all" holds trivially) and the
concurrency race (M1: no racing writers — see below); the resolver needs no
`dry_run` flag because it has no writes to suppress.

Call-site contract: every resolver entry point takes `(broker, ticker)` plus
the adapter's live client/metadata source, reads the candidate row (etoro
only), performs live verification, and returns `broker_id | Err`. It never
issues INSERT/UPDATE/DELETE, never caches durably, and is safe to call from
`read_book`, `place_cohort`, and `attest_protection` alike — **with one pinned
exemption: closes, attest_protection, manual flatten/close resolve by pid only
(`etoro:` prefix strip at client edge, §D.8); resolver/search failure blocks
opens and flip's open-leg only, NEVER exits.** (Fail-closed on entry correct;
fail-closed on exit = trapped position.) Per-cycle memoization is the
adapter-instance dict (§B.6) — memory only.

```
signal/strategy ticker (UPPERCASE series key, closed 1h bar — §B.15)
  -> resolver(broker, ticker) -> broker_id (TEXT, canonical decimal)
  -> adapter call (ibkr: int(broker_id) at gateway edge only;
                   etoro: int at HTTP-body edge only)
```

- **ibkr: resolution unchanged, `broker_symbol` not consulted.** `_default_
  conid_lookup` always secdef-searches with exact-ticker match, `restricted`
  rejection, and venue checks (`broker.py:167-249`); `_db_conid_for_listing`
  remains a tie-break among search results only. `broker_symbol` ibkr rows
  (seeded by `data_0004`) are **reference/audit data only** — they never
  short-circuit, prefer, or skip verification (B1). No dual-read, no
  write-through, no legacy-fallback layer.
- **etoro: seeded candidate + mandatory per-cycle live verification.**
  1. Read candidate row `(etoro, ticker)` → `broker_id`. Miss ⇒ `Err`
     (fail-closed; runtime never creates rows).
  2. Verify against live sources **this cycle** (Q5 redesigned — reviewer
     gate, capture-proven: no metadata currency/tradability/by-units field
     exists on search/instruments/rates/exchanges, fixtures README):
     > Resolver accepts iff stored `(etoro,ticker)→id` source matches the seed-legal SOURCE_SHAPE (`capture:<date>` | `seed` | `search:<date>`) AND live search returns exactly one `internalSymbolFull==ticker` (or sole `<TICKER>.US` variant) with canonical id == stored id AND instruments row id+`symbolFull` match. No metadata currency/tradability field required (API-proven absent); any miss ⇒ Err, opens only.
     The triple-anchor replaces secdef's restricted/venue checks for etoro;
     performed fresh per cycle, zero row writes. `capture:` stays the highest
     seed-write rank only (source strength) — not a resolver gate.
  3. Miss / zero / multiple exact matches / id mismatch / stale row /
     metadata unproven / live read failure ⇒ `Err(rejected)` **for opens and
     flip's open-leg only**, **no fallback to the stored id alone, no row
     written, no looser retry** (B1) — and NEVER for closes/attest/flatten,
     which resolve by pid only (contract above; §B.9(c), §D.8).
- **No cross-broker fallback. No numeric-ticker-as-conid fallback.** Ticker
  `"1234"` never becomes conid `1234`. Miss after the broker's own
  verification ⇒ Err.
- `broker_id`→int conversion happens once at each adapter's edge; everywhere
  upstream ids stay TEXT (canonical decimal, §D.3).

#### Correction path: offline seed tool (B2, M1)

The **only** writer of `broker_symbol` rows after migration is an offline,
single-operator seed tool (script/CLI entry outside any cycle; concurrent
scopes/bot/manual cycles never write, so M1's racing-writer scenario cannot
arise — seed runs are one operator, one invocation, reviewed before apply):

1. Input: reviewed seed file (CSV/JSON: `broker, ticker, broker_id, source`)
   derived from P0-proven fixtures / live-search probe — never hand-invented
   shapes (AGENTS fixture rule). The tool prints a **diff** (insert/update/
   conflict/no-op per row) and applies nothing until the operator confirms
   the reviewed diff.
2. Validation before any SQL: `broker ∈ get_args(BrokerName)` (M2);
   `ticker == UPPER(ticker)`; ticker exists in `symbol(ticker)` **or**
   `candle(ticker)` (app-level orphan check replacing the FK, B4);
   `broker_id` canonicalized per §D.3 (leading zeros stripped, non-digit
   rejected); `(broker, broker_id)` not already bound to a different ticker.
3. Apply (**atomicity pinned**): whole seed apply in ONE `BEGIN IMMEDIATE`
   transaction; any `UNIQUE`/other violation rolls back ALL rows (no partial
   reviewed diff ever lands). Note: an id-swap between two tickers in one file
   trips `UNIQUE(broker,broker_id)` mid-apply though final state is valid —
   loud abort is acceptable; runbook: apply such swaps in two steps.
   Explicit upsert per row —
   `INSERT INTO broker_symbol(broker,ticker,broker_id,updated_at,source)
    VALUES(...) ON CONFLICT(broker,ticker) DO UPDATE SET
    broker_id=excluded.broker_id, updated_at=excluded.updated_at,
    source=excluded.source`.
   `INSERT OR IGNORE` is banned everywhere (B2): ignoring a conflict is how
   a poisoned row becomes permanent. `UNIQUE(broker,broker_id)` violations
   abort the whole apply (rollback, above) loudly.
4. `updated_at` (ISO8601 UTC, tool clock) and `source`
   (`'seed'` | `'search:<YYYY-MM-DD>'` from the seed input) are written by
   the tool on every insert/update — the only place they change.
5. Manual SQL is permitted **only** as a documented emergency runbook step
   (wrong row actively blocking a cycle, seed tool unavailable): same
   upsert shape, same columns, recorded in the runbook entry. **Runbook MUST
   include a broker-spelling check step: exact `'ibkr'`/`'etoro'` lowercase
   (the manual path bypasses vocab validation; a typo row is dead — fail-closed
   but blocks the cycle).** It is not the normal path and never a runtime
   behaviour. TS pipeline must NEVER write `broker_symbol` (§D.2).

### D.8 live_execution identity (no live schema change)

- `position_id = f"etoro:{positionID}"` namespaced at mapping edge (portfolio
  parse + fill mint). Strip prefix ONLY in client close call; absent prefix
  ⇒ fail-closed refuse (never close by raw/guessed id).
- Default recommendation adopted: **no broker column on `live_execution`, no
  live migration.** Scope prefix already partitions (`etoro_<stem>`); scope
  prefix adapter segment == `BrokerName` literal by §D.4 derivation — one
  vocabulary. No scope-filtered path needs a broker column (proof obligation
  unmet; adding one = rename-never-drop migration for zero readers).
- Phantom-int paths neutralised by prefix (verified):
  - `ledger._conid_of` (`ledger.py:747`): `"etoro:123".isdigit()` False ⇒ `None`. Safe.
  - `divergence._conid_of` (`divergence.py:194-202`): raises `LedgerReadError`
    loudly if etoro rows reach ibkr fold — desired fail-closed, not silent.
    Etoro scope uses `book_from_executions` (string-keyed, scope-filtered);
    `ledger.load_book` (`ledger.py:335-350`) is ibkr-path only, never called
    for etoro scopes.
  - `ledger.net_exposure(conid:int)` (`ledger.py:534-547`): no scope filter,
    matches `position_id == str(conid)` — namespaced id never matches.
    Etoro code must NEVER call it with a parsed pid; guard uses
    portfolio-vs-book comparison (§B.9). **Pinned test (M4 caveat):**
    etoro adapter/tests assert/grep that no etoro code path calls
    `net_exposure` (§E P1/P2) — the prefix argument holds only under this.
  - Raw numeric pid (rejected option): passes isdigit, silently becomes
    phantom IBKR conid in all three paths. Prefix kills this class.
- Partial-close mint collision (`{pid}:open/:close`) unchanged, pinned by test (§B deferrals).

### D.9 Reviewer fix-map

| Blocker | Spec change |
|---|---|
| B1 dual-read inverts ibkr verification | §D.1 corrected (tie-break only, secdef always); §D.7: ibkr never consults `broker_symbol`, etoro candidate row must re-verify live exact-match per cycle, miss/mismatch ⇒ Err, no write-through, no fallback to stored id |
| B2 no correction path | §D.3 `updated_at`+`source` columns; §D.7 offline seed tool (reviewed diff, explicit `ON CONFLICT DO UPDATE` upsert, loud conflicts); `INSERT OR IGNORE` banned everywhere; manual SQL = emergency runbook only |
| B3 write-through vs dry-run | §D.7 resolver contract: read-only in ALL cycle paths (read/place/attest, dry or not), zero data-DB writes during any cycle; writes only in migration/seed tooling outside cycles |
| B4 decorative FK + inconsistency | §D.2/§D.3 FK dropped entirely (no `PRAGMA foreign_keys` in repo); orphans prevented by seed-tool app-level `symbol`/`candle` ticker-existence check; etoro-only-ticker rationale restated consistently (candles without `symbol` row are mappable) |
| B5 novel query-only model | §D.3 model in `DATA_MODELS` (`create_tables` pattern like `fundamental`); `UNIQUE`/ticker indexes via `ensure_broker_symbol_indexes` post-create_tables (`ensure_natural_key_index` precedent) |
| M1 concurrency | Resolved by B3 fix: runtime has no writers; seed tool is single-operator offline, reviewed diff before apply (§D.7) |
| M2 CHECK drift + expansion | §D.4 decision (i): no DB CHECK, `BrokerName` Literal sole definition, seed-tool validation + rejection test, zero-migration expansion; §D.4.1 broker-#3 procedure |
| Re-review MAJOR 1 close-path | §D.7 pinned sentence: closes/attest/manual flatten resolve by pid only; resolver failure blocks opens + flip open-leg only, NEVER exits; §E P2 respx-500 pin (§B.9(c) cross-ref) |
| Re-review MAJOR 2 seed atomicity | §D.7: whole apply in ONE `BEGIN IMMEDIATE`; any violation rolls back all rows; id-swap-in-one-file trips UNIQUE mid-apply — loud abort, two-step runbook note |
| Re-review minors | §D.4 `src/bt/types.py:53` BrokerName collision: seed imports live `scope.BrokerName`, grep gate extends to `src/`; §D.7 runbook broker-spelling check + §D.1/§D.2 TS never writes `broker_symbol`; §E P1 parametrize `'sim'`/`'ETORO'`/`''`, poisoned-ibkr-row test, `test_data_migrations.py` in gate; §D.3 ASCII `[0-9]+` not `isdigit()`; §D.3/§D.5 fresh-path pinned (baseline `create_tables(DATA_MODELS)` + `data_0004` IF NOT EXISTS, `data_0001.up` untouched) |
| Re-review hourly | §B.15 reworded: 1h base/cadence, signals hourly; `1d` HTF only resampled-on-read from 1h (`src/data/resample.py`, completed buckets), never stored/daily cadence; §E P1/P2 gates name verified cfg `strats/pass/momo_breadth_div_us.json` (`bars=["1h","1d"]`) and assert `bars[0]=='1h'` |

## E. Phases — each independently verifiable

Test eligibility (AGENTS §src/live tests): invariants 1–7 only (order-safety,
exit codes, money/book, divergence, identity/scope, durability, reconcile
posture). No shape/rendering/field-list tests. Mocks only at HTTP edge
(`respx` over captured fixtures) + clock; fake broker state MUST move when
orders land. Runnable checks are the phase gates below.

### P0 — Fixture capture (demo account; no code, no placement)

Capture into `src/live/adapters/etoro/tests/fixtures/`: search, instruments
metadata, rates, portfolio (demo; real read-only only if key exists),
open-by-units response, open-by-amount response (capture only, unused),
limit response, close response, cancel response, trade history, error-auth
(401/403), error-rate-limit (429). Demo open→close→limit→cancel sequence,
fresh UUIDs. Scrub keys/userIds. **Hourly cadence (§B.15):** fixtures/session
handling are captured and exercised at 1h bar cadence (DB-native) — a
market-closed case at an hourly bar boundary (Q6) is captured explicitly; no
stored-daily-feed fixture/config/session assumption anywhere (`1d` HTF only as
resampled-on-read 1h aggregation, §B.15).

Verify:
- `python3 -c "import json,glob; [json.load(open(f)) for f in glob.glob('src/live/adapters/etoro/tests/fixtures/*.json')]"` clean.
- `grep -rn "x-user-key\|ETORO_API_KEY=" src/live/adapters/etoro/tests/fixtures/` empty.
- Q1/Q2/Q3 answered in writing or P1-placement hard-blocked (read path may proceed on Q3 only).

### P1 — DB mapping + read path + wiring (no placement)

- `data_0004_broker_symbol` + registry append (§D.5); `BrokerSymbolSchema`
  in `DATA_MODELS` + `ensure_broker_symbol_indexes` (§D.3/B5); `scope.py`
  enum derivation (§D.4, no DB CHECK); offline seed tool (§D.7/B2) with
  upsert + vocab/orphan validation; read-only resolver (§D.7): ibkr path
  unchanged (no `broker_symbol` consult), etoro candidate + per-cycle live
  exact-match verification.
- One-file etoro adapter: client (auth/env/prefix/error map), `_pick` parsers,
  `read_book` (portfolio→snapshot, `etoro:<pid>` lots, unknown instrument ⇒
  lot symbol `ETORO#<id>` so divergence still fires), `resync` no-op,
  `attest_protection` portfolio-compare. Placement methods return
  `Err(rejected)` "not wired" ONLY in P1 and must be unreachable in tests —
  no silent naked path; dry-run factory guard pinned.

Verify:
- `uv run ibkr db status` shows `data_0004` pending, live registry unchanged.
- `uv run ibkr db migrate --dry-run` then `uv run ibkr db migrate` on a COPY of data db; re-run = no-op (idempotent).
- Backfill check (python sqlite3): every `symbol` row has exactly one
  `('ibkr', ticker, str(conid))` mapping row; zero etoro rows.
- `uv run pytest src/db/tests src/db/migrations/tests/test_data_migrations.py src/live/tests/test_scope.py src/live/tests/test_adapter.py src/live/adapters/etoro/tests -q`
  — pins: missing mapping/ambiguous search/id-mismatch/stale row ⇒ Err +
  **zero data-DB writes in dry and non-dry cycles alike** (resolver
  read-only, §D.7/B3 — asserted on DB contents, respx fake);
  seed-tool upsert corrects a wrong row (`ON CONFLICT DO UPDATE`), rejects
  non-`BrokerName` broker — parametrized `'sim'`, `'ETORO'`, `''` (`'sim'` is the
  AdapterName trap) — and orphan ticker (M2/B4); **poisoned-row pin: seed a WRONG
  ibkr `broker_symbol` row, ibkr resolution unchanged (secdef-always, B1)**;
  seed apply atomicity pin: mid-file UNIQUE violation rolls back all rows
  (no partial reviewed diff, §D.7); leading-zero
  `broker_id` canonicalized (§D.3); ibkr resolution unchanged behind existing
  broker tests (secdef-always, no mapping short-circuit, B1); etoro code
  never calls `net_exposure` (grep/assert pin, M4/§D.8); grep gate: exactly
  one `Literal["ibkr", "etoro"]` in `src/` (live `scope.BrokerName` is the enum
  source for `broker_symbol`; `src/bt/types.py:53` `BrokerName=Literal["sim","ibkr"]`
  is distinct StrategyConfig vocab and must be noted, not counted).
- `uv run ibkr live run strats/pass/momo_breadth_div_us.json --adapter etoro --dry-run` exits 0/3-safely, zero POSTs (asserted in test, not eyeballed). Verified eligible cfg: `strats/pass/momo_breadth_div_us.json`, `bars=["1h","1d"]`; gate asserts `bars[0]=='1h'` for etoro runs.

### P2 — Placement (demo only)

Broker guards + settle + cohort (§B.5, B.8, B.9) in the one file; close by pid;
`cancel_order` internal (market-open endpoint). Moving-state respx fake:
POST open adds position/order to served portfolio; POST close removes/reduces.

Verify (`uv run pytest src/live/adapters/etoro/tests src/live/tests/test_engine.py src/live/tests/test_reconcile.py -q`, then `make check`):
- Failed pre-read ⇒ zero POST calls. Open-guard divergence refuse. Close-guard
  missing/foreign/unprefixed pid refuse. Missing `cash_bound` refuse.
  LMT-entry + protective-intent + unproven-short refused.
- Exact wire bodies: PascalCase keys, `Leverage=1`, `AmountInUnits`, SL/TP
  attached iff armed. Timeout-after-send + unique fingerprint ⇒ `PLACED`;
  ambiguous ⇒ `UNRESOLVED` never `REJECTED`, no second POST same cycle.
  Partial units ⇒ `filled_qty` shortfall, never topped up.
  Armed-but-unattached ⇒ fill + `UNPROTECTED`.
- Cohort: shared scale across two opens; scaled-to-zero ⇒ `UNFUNDED`;
  lone open unscaled. Close-fail drops cohort opens.
- Cycle round trip on temp ledger: flat→long→close; pid `etoro:123` in fold;
  cross-scope same-numeric ibkr row invisible to etoro fold/`owned_ids`;
  human edit between cycles ⇒ divergence exit 3. Partial-close mint
  collision pinned (behaviour documented, fix deferred §B).
- Keys on money: fill advances book+cash; dry-run ⇒ zero POSTs/rows/lease.
- Hourly (§B.15): cycle consumes the latest *closed* 1h bar only (DB-native
  interval; `1d` HTF only as resampled-on-read 1h aggregation, never stored /
  daily cadence); eligible cfg gate: `strats/pass/momo_breadth_div_us.json`
  (`bars=["1h","1d"]`), assert `bars[0]=='1h'`; market-closed hourly bar
  ⇒ no POST, no intent carried across the closed bar (Q6 fixture).
- **Close-path resolver independence pin (§D.7 MAJOR 1):** search/resolver
  failing (respx 500) + held lot ⇒ close still POSTs by pid, position flat;
  open intent same cycle ⇒ `Err`/unresolved, no POST.

### P3 — Operator parity decisions (no new money path)

- `live cancel` etoro refusal message exit 1; `pf` broker-side 3rd branch OR
  explicit etoro refusal there (never ibkr fallthrough); bot demo smoke
  (`--dry-run` spawns no child, `etoro_<stem>` scope minted); `SKILL.md` +
  `config.toml` lines; revisit Q1 (real-money gate), Q9 (amend), Q10.

Verify: `uv run pytest src/live/tests/test_cli.py src/live/tests/test_pf.py -q`,
`uv run pytest src/live/adapters/etoro/tests -q`, `make check`, bot dry-run log.

## F. Open questions (gated) + risks

| Q | Question | Gates |
|---|---|---|
| Q1 | Idempotency / `x-request-id` reuse dedupe? | **REFUTED** (2026-12-13 capture): same-`x-request-id` resend executed a second lot. Fresh UUID per POST + settle-read attribution is the only guard; real money (P3) decides on that basis |
| Q2 | Open-POST response: `positionId`? units/price? | **Proven-partial**: executed shape = queued shape (`orderID` only; no positionId/price/filled units) — settle-read attribution stands |
| Q3 | Portfolio shape + net-vs-per-trade positions; `orders[]` semantics | **Partial-lifted** (2026-12-13 capture): per-trade lots proven, `read_book` maps one Position per lot/pid; SL/TP conservative (`_level` guard: wrong-side/>50%-away ⇒ `None`), unknown-instrument Err stays. `portfolio_with_positions.json` remains hand-built/non-authoritative |
| Q4 | History shape/pagination (captured P0, unused MVP) | Post-MVP fallback only |
| Q5 | Metadata: tradable, shortable, min units, fractional, quote ccy; futures-variant exact-match proof | **Redesigned** (§D.7): metadata fields capture-proven absent everywhere hunted; gate = seed-legal source shape (`capture:<date>` / `seed` / `search:<date>`) + live search/instruments triple-anchor; `capture:` is the highest seed-write rank only. Shorts still refused (no shortable proof) |
| Q6 | Market-closed POST at a closed **1h** bar: reject vs queue? | P2 |
| Q7 | Error bodies → `auth/rate_limit/transport/rejected` map (401/403/429 fixtures) | P1 client |
| Q8 | Rate limits; portfolio pagination (single-shot assumed) | P1 client |
| Q9 | SL/TP amend endpoint? (none documented) | **Attach-only** (2026-12-13 probes): TP attaches exact, long SL min-distance clamp ~10% decoded (P2 −15% preserved exact ⇒ clamp, not default); amend/ratchet still none — P3 ratchet decision. Code never auto-clamps; armed mismatch stays UNPROTECTED |
| Q10 | Cancel kind ambiguity (`market-open` vs `limit` vs `market-close` DELETE) | **Unchanged**: market-open DELETE proven only; limit/market-close kinds unproven. P3 cancel CLI |

Top risks: (0) price-blind sizing — CLOSED 2026-12-14 by the pre-POST
price-sanity guard (§B.9(f)): a tape that only shares a *label* with the
broker instrument can no longer reach a POST (was: BTC sized off the ETF's
close, 99.96% off, stopped only by eToro's own credit check). Still open on
the IBKR adapter (not audited). (1) no idempotency — duplicate POST net is pre-read +
fingerprint block + `UNRESOLVED` only; timed-out POST that landed may
double-fire next cycle if settle read races replication. (2) Fill
attribution if Q2/Q3 unfavourable (no `positionID` in response / netted
positions) — fallback design must be chosen explicitly, never improvised.
(3) SL/TP attach-only: level-changing strategies read permanent
`UNPROTECTED` (exit 3, safe) — P3 operator decision.

## G. Out of scope

LMT entries; leverage > 1; shorts until Q5; by-amount opens; SL/TP amend;
history advancing read; rates marks; `live adopt`/book-repair for etoro;
partial-close `pure_plan` fix; `symbol` PK re-key; broker column on
`live_execution`; social/feeds/copy-portfolios; unattended bot on real money;
any second `Literal["ibkr","etoro"]` definition.
