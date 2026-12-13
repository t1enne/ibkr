**Verdict: APPROVE-WITH-CHANGES**

**Blockers**
- §E gate incomplete, non-dry zero-write unpinned: `test_etoro_adapter.py:187-204,221-233` assert DB unchanged only via `_adapter(...dry_run=True)` (`:40-54`). Behaviour correct by inspection — resolver/read/attest contain zero write SQL, ro-connections only (`adapter.py:251-293`) — but spec §E demands dry **and** non-dry asserted on contents. Fix: parametrize `dry_run=False` variant. Trivial.

**Majors**
- Hand-built positions **map, not Err**: `adapter.py:99-136` (`parse_position`), `read_book:371-405`; `units=abs(units)` `:117`. Missing field → `bad_fixture` Err whole book (safe). Present-but-wrong semantics (netting vs per-trade, signed units, `isBuy`) → silently wrong qty/type/SLTP. `test_etoro_adapter.py:76-93` treats hand-built shape as truth (shape test, AGENTS-ineligible on its face; defensible only as pid-namespacing/attest invariant). Labelling is honest: `fixtures/README.md:26-33`, `adapter.py:9-11`. P1-safe only because placement always Errs. **Hard P2 gate** until captured non-flat portfolio proves Q3.
- Options flatten: behaviour correct, placement wrong. `options.py:33-48` recursive `_literal_members` duplicates derivation already in `scope.py:41` (`_ADAPTERS`), two derivations can drift; `test_adapter.py:29-37` copies same algorithm (mirror-test). Simpler single-source fix: flatten at definition — `scope.py:35` `AdapterName = Literal[*get_args(BrokerName), "sim"]`, delete recursion, assert explicit `{"ibkr","etoro","sim"}`. Dev kept spec snippet verbatim (`etoro-adapter-spec.md:313-314`); nesting is spec's bug, but recursion in `options` is the costlier home. Nested-Literal edge itself works; `str(part)` coercion would mask a future non-str literal — moot today.
- Poisoned-ibkr pin weak + dangling: `test_seed.py:153-157` cites nonexistent "sync wrapper above"; monkeypatching `_db_conid_for_listing→None` bypasses real DB tie-break, proves only `broker_symbol` unread. Fix: real tie-break with seeded `symbol` row, or correct docstring.

**Minors**
- `cli.py:151` help hardcodes `(ibkr | sim | etoro)` — drifts from `adapter_names()` derivation (spec §D.4.1 promise), order differs too. Help-only, no behaviour change. ✓ config.toml comment-only ✓.
- Seed: duplicate `(broker,ticker)` with differing ids in one file passes validation (`seed.py:84-121`, bound keyed by id not ticker), last upsert wins silently in apply. `main()` opens RW connection for dry plan; missing tables → raw traceback.
- Migration acceptable as-is: plain INSERT `data_0004:27-31`, `UPPER(ticker)`+`CAST(conid AS TEXT)`, indexes before backfill → UPPER-duplicate aborts loudly (spec-sanctioned). `down=None` ✓, fresh `IF NOT EXISTS` ✓, registry test honest (order+once+backfill+CHECK+UNIQUE, `test_data_migrations.py:136-177`) ✓.

**Dev claims: verified / false**
- ✓ 47 targeted passed (rerun: `47 passed`). Fixture counts: search 19 tickers, instruments 19, rates 19, seed 19 rows, error_auth 401. Secret grep fixtures = 0 hits; `portfolio_demo` keys carry no account/user id (credit only). Hand-built labelled not-captured in README + adapter docstring.
- ✓ Zero POST paths: only `client.get` (`adapter.py:215`); `place/place_cohort/cancel` → `Err(rejected)` `:464-478`, no post/put/delete anywhere in etoro code. `net_exposure` absent from etoro code (grep pin `test_etoro_dispatch.py:49-53`). Resolver tradability Err real: captured metadata keys lack currency/tradable/by-units → `_tradability_proven:169-180` False → Err `:445-449` ✓ (Q5). Seed parametrize `sim/ETORO/''` (`test_seed.py:52`), ASCII `[0-9]+` + unicode-digit rejection (`broker_symbol.py:24`, tests `:76-95`), atomic `BEGIN IMMEDIATE` rollback test (`test_seed.py:116-127`) ✓.
- ✓ Scope single source: exactly one `Literal["ibkr", "etoro"]` in `src/` (`scope.py:31`); bt `BrokerName` (`bt/types.py:53`) untouched; pipeline/reconcile/divergence untouched; dispatch unknown-refuses (`adapter.py:144-146`... `live/adapter.py` fallthrough now explicit raise) ✓. Hourly gate `bars[0]=='1h'` present (`test_etoro_dispatch.py:68-75`) ✓.
- ✗ "positions fail-closed" — false for present fields (see Major 1); only missing-field → Err.
- ✗ "scoped ruff clean" incl. `cli.py` — 2 errors at `cli.py:860,866`, both pre-existing untouched lines; etoro-scope files clean (rerun ✓).
- ~ "627 pre-existing lint" — measured **642** tree-wide now; claim plausible in substance, number stale.

**Safe to proceed to P2? No** — Q3 (captured non-flat portfolio) + Q5 (tradability/currency/by-units metadata fields) still gate P2 opens; P1 Err-placement contains all risk meanwhile.