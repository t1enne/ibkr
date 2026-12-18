# Scope book model — one ownership concept, one parser per broker

Status: implemented (scope-book refactor P0–P6).

Trigger: a real eToro bot cycle exited 3 on `DIVERGENCE (missing_ours)` because
`EtoroAdapter.read_book()` returned the WHOLE shared demo account portfolio, so a
lot opened by a sibling scope reached the screen book, reconcile and the
divergence oracle. It was patched by filtering `read_book` to
`self.ledger.owned_ids(self.scope)` (`src/live/adapters/etoro/adapter.py:1125-1135`).
That one-line filter is a **temporary patch**: it fixes the symptom and leaves
four other ownership computations, two parsers per broker and one newly-wrong
open guard behind it (§2.9).

---

## 1. Assumptions

- **A1.** One broker account may be shared by N scopes (IBKR and the eToro demo
  account). `sim` is the exception: its JSON book is per scope.
- **A2.** The scope's fill fold (`live_execution`, folded by
  `divergence.book_from_executions`) is the only durable record of what a scope
  owns. The broker account is the only record of what the account holds.
- **A3.** `live pf` is a report: it never places, cancels, or writes a mapping row
  (`src/live/pf.py:1-24`).
- **A4.** The cycle must fail closed: never POST after a failed read
  (`AGENTS.md` §Live trading invariant 1), ambiguity is never "not placed" (3),
  the broker owns OPEN state (4), adoption matches by exact `scope_tag` (5).
- **A5.** The sim `missing_ours` oracle is a *feature*: a hand-added lot in the
  sim JSON book must keep producing `DIVERGENCE` and exit 3
  (`src/live/adapters/sim/tests/test_store.py:255`).

---

## 2. Duplication inventory

### 2.1 Portfolio body → lots (parsing)

| # | Concept | Site A | Site B | Verdict |
|---|---------|--------|--------|---------|
| 1 | eToro portfolio → lots | `adapters/etoro/adapter.py:276 parse_portfolio` called by `_fetch_positions` (`:1090-1101`) | same function called by `pf.read_etoro_broker` (`pf.py:319-321`) | one caller, two call sites — but see #2 |
| 2 | eToro "one fresh portfolio read" | `_fetch_positions` (`adapter.py:1090-1101`: GET + `ensure_portfolio_mappings` + `parse_portfolio`) | `_fetch_full` (`adapter.py:1240-1256`: GET + `ensure_portfolio_mappings` + `parse_portfolio` + `parse_queued_orders`) | **merge**: `_fetch_full` is `_fetch_positions` + queued; two GET-and-parse bodies in one class |
| 3 | eToro lot → cycle `Position` | `adapter.py:1130-1147` (inline `Position(...)` per pid, grouped by ticker) | `pf.py:374 _etoro_lot` → `BrokerLot` | one lot shape, two projections |
| 4 | eToro `ensure_portfolio_mappings` | `adapter.py:1096` (dry=self.dry_run) | `pf.py:320` (dry_run=True) + `adapter.py:1246` | 3 call sites, 2 dry-run policies; one parser must own it |
| 5 | eToro queued orders | `adapter.py:1253 parse_queued_orders` | `pf.py:322` + `_etoro_warnings` (`pf.py:409-433`) | one parse, two consumers |
| 6 | eToro live marks | `pf.py:348 _etoro_marks` (one `rates()` GET) | cycle uses `open_rate` as `last_price` (`adapter.py:1141`) | mark is report-only today — keep it a read option, not a second read |
| 7 | IBKR positions → lots | `adapters/ibkr/portfolio_source.py:203 parse_positions` → `build_snapshot` (`:61`) | `pf.py:468 read_stable_positions` → `parse_positions` (`stable_positions.py:144`) | **two IBKR reads**: pf/adopt use the 2-agree stable read; the cycle reads `positions_all` once |
| 8 | IBKR lot → cycle `Position` | `portfolio_source.py:131 _to_position` | `pf.py:560 _ibkr_lot` | one lot shape, two projections |
| 9 | IBKR summary | `portfolio_source.py:213 parse_summary` | `pf.py:464 parse_summary` (+ `pf.py:243` for **sim**) | one parser, 3 call sites across 2 adapters |
| 10 | sim JSON row → lot | `adapters/sim/adapter.py:315 build_account_book` + `:389 _bare_lot` | `pf.py:258 _broker_lots` (deliberately per-lot, `pf.py:263-266`) | **two parsers for one JSON file** |
| 11 | sim summary cash | `sim/adapter.py:364 _summary_cash` (`totalcashvalue.amount`) | `pf.py:243 parse_summary` (`totalcashvalue`/`availablefunds`) | two cash readers for the same JSON |
| 12 | IBKR working orders | `pf.py:549 _working_orders` + `:489 _ours_orders` | `adapters/ibkr/broker.py:858 _working_index` + `protect.py:264 resting_legs` | one parse (`orders.py:315`), two ownership marks |
| 13 | our own fills → open lots | `divergence.py:139 book_from_executions` (used by `pf.read_store` `pf.py:208`) | `divergence.py:169 book_rows_from_executions` (used by `ledger.load_book`, IBKR cycle + adopt) | two folds of the same rows; both yield `stop_loss=None` today (`trades.py:118-136`) so they agree — see §2.8 |

### 2.2 Ownership computation — every current site

| # | Site | What it computes | Key space |
|---|------|------------------|-----------|
| 1 | `ledger.py:409 owned_ids(scope)` | the scope's OPEN lot ids from its fill fold | generic (`position_id`) |
| 2 | `pipeline.py:150` | `owned = ledger.owned_ids(scope) if adapter.owns_book else None` | generic |
| 3 | `reconcile.py:239 _lots` (filter at `:250`) | closable lots filtered by `owned` | generic |
| 4 | `pure.py:354 manual_close_signals` (`:375`) | owned filter for `live close`/`flatten` | generic |
| 5 | `cli.py:1060` | `manual_close_signals(book, ledger.owned_ids(scope), symbol=)` | generic |
| 6 | `adapters/etoro/adapter.py:1125,1134` | **the patch**: drop foreign pids from the cycle book | pid |
| 7 | `cli.py:483 _owned_ids(stores)` | union of store lot ids across ALL stores (used `:515`, `:520`) | **mixed** (conid + pid) |
| 8 | `cli.py:521-524` | sim pf read: `ledger.owned_ids(scope)` for `stores[0].scope` only | generic |
| 9 | `cli.py:752` | watch frame: `owned = frozenset(lot.id for store in stores for lot in store.lots)` — a second copy of #7 | **mixed** |
| 10 | `pf.py:293-345 read_etoro_broker(owned)` | marks each `BrokerLot.owned` (`pf.py:390`) | pid |
| 11 | `pf.py:437-486 read_ibkr_broker(owned_conids)` | marks each `BrokerLot.owned` (`pf.py:570`) | conid |
| 12 | `pf.py:233 read_sim_broker(store, scope, owned)` | marks each `BrokerLot.owned` (`pf.py:281`) | generic |
| 13 | `pf.py:765 _owned_lots` | identity function over `StoreSide.lots` | — |
| 14 | `pf.py:1243` | `owned_ids = {lot.id for store in stores for lot in _owned_lots(store)}` — a third copy of #7 | **mixed** |
| 15 | `pf.py:489 _ours_orders(working, scopes)` | order ownership by `ref_is_ours` over a scope tuple | order ref |
| 16 | `cli.py:1564 _ownership(ledger, scopes, adapter)` | per-adapter `by_key`/`owned_lots`/`expected` for adopt | **adapter-filtered** (the only correct one) |
| 17 | `cli.py:1606 _open_lots(ledger, scope, lot_key)` | conid vs pid branch on `book_lot_key` | per branch |
| 18 | `identity.py:84 ref_is_ours(scope, coid)` | `coid.rsplit("-",1)[0] == scope_tag(scope)` | order ref |
| 19 | `types.py:170 is_ours(scope, execution)` | delegates to #18 | order ref |
| 20 | `protect.py:395 _is_ours(order_ref, scope_tag)` | `order_ref.startswith(f"{tag}-")` — **different semantics from #18** | order ref |
| 21 | `broker.py:1146` | `ref_is_ours(self._scope, e.order_ref)` in the fill sweep | order ref |
| 22 | `ledger.py:534 net_exposure(conid)` | signed net summed over ALL scopes (account view) | conid only |
| 23 | `pf.py:536 expected_lots(stores)` | `ExpectedLot` for the stable read — **not adapter-filtered** | store spelling |
| 24 | `capabilities.py:47,63,79,95 book_lot_key` + dispatch `cli.py:519` | "conid vs pid" as a string test | — |

24 sites, 6 independent re-derivations of the same set (#1, #7, #9, #14, #16,
#17) and 2 incompatible implementations of "is this order ours" (#18 vs #20).

### 2.3 Cross-adapter contamination (real, latent)

- `cli.py:402-405` builds `stores` from **every** scope in the store and passes
  them to `_read_broker`. `cli.py:513-520` then derives `scopes`/`owned` from
  that tuple. For `pf --all --adapter etoro` the `owned` set contains IBKR conids
  and sim ids; for `--adapter ibkr` `expected_lots` (`pf.py:536`) demands the
  IBKR account hold **every** scope's lots, including eToro pids and sim lots —
  `read_stable_positions` then reports them as unverified or refuses an empty
  snapshot (`stable_positions.py:182-194`).
- `_read_broker` sim branch (`cli.py:521-524`) reads **one** JSON book (for
  `stores[0].scope`) and hands it to a report covering **all** stores.
  `_divergence` (`pf.py:1332`) then compares every store's lots against that one
  book, and `_cash_divergence` (`pf.py:1388`) compares every store's cash against
  that one scope's cash → guaranteed false divergence lines for `pf --all` with
  two sim scopes. No test covers this (`test_pf.py` has no `--all --adapter sim`).
- `pf._position_text_rows` (`pf.py:1247-1250`) pairs an account lot to a store row
  **by symbol**, then filters by owned ids. For a non-US IBKR universe the store
  spells `ENI.MI` while the gateway reports `ENI` — the account read in
  `pf.read_ibkr_broker` never runs `SeriesSymbols` (unlike
  `portfolio_source.py:215-218` and `cli.py:1533-1537`), so the pairing silently
  never happens and the lot renders as `foreign`.

### 2.4 Cash, marks, net liquidation

| Concept | pf | cycle | Note |
|---------|----|-------|------|
| IBKR cash / net liq | `pf.py:464 parse_summary` → display-only (`BrokerSide.cash`) | derived from the ledger (`portfolio_source.py:229`) | documented split, keep |
| eToro cash | `pf.py:321` body `credit` | `adapter.py:1152 cash=cash` (same parse) | consistent |
| sim cash | `pf.py:243 parse_summary` | `sim/adapter.py:364 _summary_cash` | **two readers** (§2.1 #11) |
| sim cash divergence | `pf.py:1377-1382` (capability-gated) | `guard_divergence` has no cash | pf-only oracle, per scope — broken for `--all` (§2.3) |
| marks | `pf.py:837 _marks` keyed **by symbol**, from ALL broker lots | `portfolio_source.py:230` per conid; `sim/adapter.py:349` per row | mark pairing must be by **lot id** |
| levels (SL/TP) | `pf.py:798 _lot_levels` keyed **by lot id** | `adapter.py:1138-1139`, `sim/adapter.py:344-345` | id-keyed, correct — the mark path is the outlier |

### 2.5 Working orders / OPEN-state ownership

- pf marks ours via `_ours_orders(working, scopes)` (`pf.py:489`) — a tuple of
  scopes, not adapter-filtered.
- IBKR cycle marks ours via `protect._is_ours` (`protect.py:395`, `startswith`).
- eToro has no working-order rows at all: `parse_queued_orders` yields rows with
  no client ref (`adapter.py:239`), surfaced as a pf warning (`pf.py:425-431`)
  and as the open-duplicate guard (`adapter.py:1385-1392`).
- sim keeps working orders in the JSON book (`sim/store.py`), read by
  `sim/protect.py`.

### 2.6 `initial_capital` fallback — 5 copies of one rule

`pf.py:227` · `etoro/adapter.py:1154-1157` · `sim/adapter.py:353` ·
`ibkr/portfolio_source.py:228` · `cli.py:1546-1555 _cash_base`.

### 2.7 `as_of` — 8 producers

`cli.py:407, 438, 765, 804` · `etoro/adapter.py:1126` · `sim/adapter.py:99, 325` ·
`ibkr/portfolio_source.py:236` · `stable_positions.py:221`. The report never uses
the broker read's instant; every row group invents its own.

### 2.8 Symbol-key translation (`SeriesSymbols`)

Applied at `ibkr/portfolio_source.py:215-218` (cycle read), `cli.py:1533-1537`
(adopt plan), `ibkr/adapter.py:109-112` (wired into both edges). **Not** applied
in `pf.read_ibkr_broker` — see §2.3.

### 2.9 The one-line eToro filter — and what it broke

`adapter.py:1125-1135` drops every pid outside `ledger.owned_ids(scope)`. It fixes
the divergence oracle and introduces a **new** failure mode in the open guard:

- `adapter.py:1366-1382` compares `broker_net` (whole account, from
  `_fetch_full`) with `book_net` (now scope-filtered). Before the patch both were
  the whole account, so the guard was vacuous; after it, **any sibling scope
  holding the same instrument makes every open refuse with
  `OrderOutcome.DIVERGENCE`** — the same exit-3 class the patch was meant to
  remove, moved from the oracle to the open guard.
- IBKR solved this correctly and earlier: `broker.py:917 _open_exposure_guard`
  compares the account net against `ledger.net_exposure(conid)` **summed over all
  scopes** (`ledger.py:534-557`), and `cli._ownership` does the same for adopt.

So the correct model already exists in the tree, twice (IBKR guard, adopt
planner), and is missing from pf, the eToro guard and the eToro book filter.

---

## 3. Semantic drift table

Legend: **pf** = `live pf`; **etoro**/**ibkr**/**sim** = the cycle per adapter.

| Concept | pf | etoro | ibkr | sim | Verdict |
|---------|----|-------|------|-----|---------|
| **Which lots are in a scope's book** | store lots (fold) + account lots shown separately; `foreign` rows | account lots ∩ owned pids (the patch) | fold rows (`load_book`), marks from account | the JSON book, **unfiltered** | three different rules for one word ("book"). Target: one `BookOwnership` value per adapter |
| **What counts as owned** | `owned = lot.id ∈ _owned_ids(stores)` (`pf.py:1243`) | `pid ∈ ledger.owned_ids(scope)` (`adapter.py:1125`) | `str(conid) ∈ owned_conids` (`pf.py:570`) — but the cycle never uses it | `ledger.owned_ids(scope)` for closes only | same source (`owned_ids`), 4 re-derivations |
| **Cash** | sim: broker cash vs store cash (divergence); ibkr: display-only | account `credit`, never a scope cash | display-only summary | JSON `totalcashvalue`, else ledger | coherent, except sim `--all` |
| **Marks** | by **symbol** over all account lots (`pf.py:837`) | `open_rate` (no mark) | `mktPrice` per conid | `avgCost` | pf mark keying is the outlier |
| **Working orders** | `_ours_orders(working, scopes)` over all scopes | none (queued rows only, as a warning) | `_working_index` + `protect._is_ours` | JSON `orders` | two "ours" predicates with different matching rules (`ref_is_ours` vs `startswith`) |
| **OPEN-order state** | broker read is the only state | queued rows have no ref/status → never a `WorkingOrder` | broker reads only | JSON book is the state | coherent; only the "ours" predicate drifts |
| **Grouping** | per symbol for the merged row (`pf.py:770`), per lot for account lots (`pf.py:258`) | per lot (pid) grouped by ticker (`adapter.py:1130-1147`) | per conid row grouped by symbol (`portfolio_source.py:68-73`) | per JSON row grouped by symbol (`sim/adapter.py:330-343`) | consistent: per-lot identity, per-symbol posture |
| **Errors / `None`** | unstable snapshot → rendered, no divergence (`pf.py:1371-1374`); eToro failure → exit 1 | `parse_portfolio` raises → `Err` → exit 1 | single `positions_all` read (no stability check!) → marks and mismatch warnings from a possibly partial snapshot | unreadable JSON → empty book (`sim/store.py:67-88`) | **asymmetry**: pf/adopt refuse an unstable snapshot; the cycle never checks |
| **Fail-closed rules** | report never refuses a cycle | close guard pid-only; open guard now wrong (§2.9) | account-net guards fail closed | `owned`-scoped closes | target: the guard is a *pure* comparison of account vs Σ all scopes |

### Real latent inconsistencies, ranked

1. **eToro open guard refuses on a sibling scope's lot** (§2.9). *Blocks opens.*
2. **`pf --all` with two sim scopes reports false divergences** (§2.3). *False alarm.*
3. **`pf --all` mixes lot-id spaces** (`owned`/`expected` from all adapters)
   → spurious "unverified" warnings or an empty-snapshot refusal on IBKR.
4. **`pf` pairs account lots to store rows by symbol** → a non-US IBKR lot never
   pairs and renders `foreign` (§2.3).
5. **`pf` divergence false-positives on a conid shared by two scopes**:
   `pf.py:1355 broker_qty = {lot.id: lot.qty}` (account net for the conid) is
   compared at `pf.py:1370-1376` against ONE scope's lot qty. Two IBKR scopes
   holding AAPL (10 + 10) → account 20 vs ours 10 → `qty mismatch`. Nothing in
   the tree prevents two scopes sharing a conid (`portfolio_source.py:103-128`
   explicitly allows it).
6. **eToro `missing_ours` is now unreachable.** Correct as an invariant (§5.4),
   but only if the open guard stops comparing the account against one scope.
7. **`attest_protection` view is whole-account while `read_book` is filtered** —
   coherent today (`unprotected_rows` targets come from `book`, the lookup map
   from the whole account, `etoro/adapter.py:758-776`), and it stays coherent
   under the target because the target keeps both in one `AccountBook`.
8. **`live close`/`flatten`** run the normal cycle with `manual_close_signals`
   filtered by `ledger.owned_ids` (`cli.py:1060`) — for eToro that filter is now
   redundant with the book filter (double application). **`live adopt`** reads the
   whole account (`position_book.py:121-171`) and subtracts the per-adapter
   `owned_by_key` (`cli.py:1564`) — the only correct residual computation in the
   tree. **`live cancel`** matches by `ref_is_ours` (`cli.py:1176`) and then the
   broker's working-orders read — no lot book involved.
9. **Does any path double-count another scope's lots?** Yes: the eToro open guard
   (§2.9), `pf --all` cash/positions (item 2), and `pf` `expected_lots` (item 3).
   Sizing does not: `reconcile` sizes off the scope book and `ledger.cash_of`.

---

## 4. Target design

One concept — **the account read is shared, the scope book is derived** — and one
parser per broker, living in the adapter.

### 4.1 New module `src/live/book.py` (pure, no I/O, no adapter imports)

```python
#: A lot's durable key in its adapter's lot space: a conid ("265598"), an eToro
#: pid ("etoro:910000001") or a sim lot id ("AAPL_1720000000_0").
type LotId = str


@dataclass(frozen=True)
class AccountLot:
    """One lot the BROKER ACCOUNT holds, in the adapter's own lot-id space.

    ``symbol`` is the STORE spelling (series key) — the adapter translates at its
    read boundary, so a report row and a book row can never spell one lot twice.
    ``last_price`` is ``None`` when the adapter was not asked for marks, never a
    guess; ``market_value`` is the broker's own figure.
    """
    key: LotId
    symbol: str
    side: Literal["long", "short"]
    qty: float                       # absolute
    avg_cost: float
    last_price: float | None
    market_value: float
    stop_loss: float | None = None
    take_profit: float | None = None
    instrument_id: str | None = None  # eToro only: the mark key


@dataclass(frozen=True)
class PendingOpen:
    """One order the broker reports as pending-open (eToro ``ordersForOpen``)."""
    order_id: str
    instrument_id: str
    is_buy: bool
    qty: float
    amount: float


@dataclass(frozen=True)
class AccountBook:
    """ONE read of the broker ACCOUNT — shared by every scope trading on it.

    ``lots`` is the whole account (or, for ``sim``, the one scope's JSON book).
    ``cash``/``net_liquidation`` are account-level and display-only on a shared
    account. ``snapshot_unstable`` is set when the positions read could not be
    proven stable (``lots`` is then empty by construction). Every advisory finding
    is DATA here — never an exception — so a report can render it and a cycle can
    fail closed on ``Err`` alone.
    """
    adapter: AdapterName
    account: str
    source: str
    as_of: pd.Timestamp
    lots: tuple[AccountLot, ...]
    cash: float | None
    net_liquidation: float | None
    working_orders: tuple[WorkingOrder, ...] = ()
    pending_orders: tuple[PendingOpen, ...] = ()
    warnings: tuple[str, ...] = ()
    snapshot_unstable: str | None = None


@dataclass(frozen=True)
class OpenLot:
    """One of OUR open lots — the scope's fill fold projected for every consumer.

    Replaces ``pf.StoreLot`` and ``cli._open_lots``'s 3-tuple: the same value feeds
    the pf report, the ownership set, the adopt residual and the divergence fold.
    """
    key: LotId
    symbol: str
    side: Literal["long", "short"]
    qty: float
    entry_price: float
    stop_loss: float | None
    take_profit: float | None
    tag: str
    order_ref: str


@dataclass(frozen=True)
class ScopeOwnership:
    """The lot ids ONE scope owns: its fill fold's OPEN lots."""
    scope: str
    lot_ids: frozenset[LotId]


@dataclass(frozen=True)
class BookOwnership:
    """How a scope's book relates to the broker ACCOUNT book — a tagged union.

    ``account_filtered``   the account read IS the book, minus lots the scope does
                           not own (eToro: per-pid lots on a shared demo account).
    ``account_unfiltered`` the account read IS the book, whole (sim: the JSON book
                           is per scope and an operator edit must stay visible).
    ``fold``               our durable fold IS the book; the account read supplies
                           marks and the account-side evidence (IBKR: one account
                           nets a conid across scopes, so it cannot attribute a
                           size to one scope).
    """
    kind: Literal["account_filtered", "account_unfiltered", "fold"]


@dataclass(frozen=True)
class LotResidual:
    """One lot the ACCOUNT and the booked folds disagree on (signed quantities)."""
    kind: Literal["unbooked", "missing_account", "qty_mismatch"]
    lot: LotId
    symbol: str
    account_qty: float
    booked_qty: float


@dataclass(frozen=True)
class AdapterOwnership:
    """Every scope's booked open lots on ONE adapter, in that adapter's lot space.

    ``by_lot`` is the per-lot ownership (who claims it, at what signed size);
    ``net`` is the sum across scopes — the account's counterpart; ``expected`` is
    the stable read's completeness evidence, in the STORE's symbol spelling.
    """
    adapter: AdapterName
    by_lot: Mapping[LotId, tuple[tuple[str, float], ...]]  # lot -> ((scope, signed), ...)
    expected: tuple[ExpectedLot, ...]
    symbols: Mapping[LotId, str] = ...   # lot -> store symbol (per-symbol view)
```

**Dataclasses are data only — behaviour is module-level pure functions.** Every
value above is fields and nothing else: no methods, no properties, no custom
`__post_init__`. A question asked of a value is a free function taking that
value as its first argument (`filters_by_owned(ownership)`, never
`ownership.filters_by_owned`). Properties/Protocols are reserved for interface
seams (e.g. `LiveAdapter.ownership`). P2–P6 must not reintroduce methods.

**Pure functions (all total, no I/O):**

```python
def book_from_account(ownership: BookOwnership) -> bool
    """The book is read from the broker account, not our fill fold (# kind != "fold")."""

def filters_by_owned(ownership: BookOwnership) -> bool
    """The account read must be filtered to the scope's owned lot ids (kind == "account_filtered")."""

def closes_scoped_by_owned(ownership: BookOwnership) -> bool
    """A close must be scoped to the owned lot ids (kind == "account_unfiltered")."""

def records_results(ownership: BookOwnership) -> bool
    """Placement results advance this scope's durable book (# kind != "fold")."""

def net_by_lot(ownership: AdapterOwnership) -> Mapping[LotId, float]
    """Signed net per lot id, summed across every claiming scope."""

def claimed_lots(ownership: AdapterOwnership) -> frozenset[LotId]
    """Every lot id at least one scope claims."""

def net_by_symbol(ownership: AdapterOwnership) -> Mapping[str, float]
    """Signed net per store symbol, summed over every claimed lot."""

def open_lots(executions: tuple[ExecutionRecord, ...]) -> tuple[OpenLot, ...]
    """THE fold projection: our OPEN lots from our stored fills (delegates to
    divergence.book_from_executions; a round trip folds away)."""

def ownership_of(scope: str, executions: tuple[ExecutionRecord, ...]) -> ScopeOwnership
    """The ONE ownership producer: ScopeOwnership(scope, {lot.key for lot in open_lots(...)})."""

def scope_lots(account: AccountBook, ownership: ScopeOwnership) -> tuple[AccountLot, ...]
    """The account lots *ownership* claims (the eToro filter, as a pure value)."""

def foreign_lots(account: AccountBook, claimed: frozenset[LotId]) -> tuple[AccountLot, ...]
    """Account lots no scope claims — the report's foreign rows, never a divergence."""

def booked_net(lots: Iterable[OpenLot]) -> Mapping[LotId, float]
    """Signed net per lot id (long +, short -), summed over *lots*."""

def residuals(account: AccountBook, booked: Mapping[LotId, float]) -> tuple[LotResidual, ...]
    """Every lot where the account and *booked* disagree, sorted by lot id.
    *booked* is the SIGNED net summed over EVERY scope the caller considers."""

def symbol_net(lots: Iterable[AccountLot]) -> Mapping[str, float]
def booked_symbol_net(lots: Iterable[OpenLot]) -> Mapping[str, float]
def unexplained(account: AccountBook, booked: Mapping[str, float],
                *, in_cycle_delta: Mapping[str, float] = {}) -> Mapping[str, float]
    """symbol -> signed net the account holds that the booked folds do not explain
    (account - booked - our own confirmed in-cycle closes). The ONE open-guard oracle."""

def book_to_state(lots: Iterable[AccountLot], *, cash: float, initial_capital: float,
                  as_of: pd.Timestamp) -> PortfolioState
    """Account lots -> the cycle's PortfolioState (per-lot Position, grouped by symbol;
    last_price falls back to avg_cost when the lot carries no mark)."""

def marks_by_symbol(lots: Iterable[OpenLot], account: AccountBook | None) -> Mapping[str, float]
    """Last price per symbol from the account lots matching OUR lot ids only."""

def capital_seed(stored: float, configured: float) -> float
    """The ONE initial-capital rule: the stored seed wins, else the config's."""

def ownership_table(adapter: AdapterName) -> BookOwnership
    """The per-adapter BookOwnership — one exhaustive match, no default arm."""
```

### 4.2 The adapter seam

```python
class LiveAdapter(Protocol):
    @property
    def scope(self) -> str: ...
    @property
    def ownership(self) -> BookOwnership: ...          # replaces owns_book
    async def read_book(self) -> Result[PortfolioSnapshot, FeedError]: ...
    async def resync(self) -> ...: ...
    async def attest_protection(self, book: PortfolioState) -> ...: ...
    async def place_cohort(self, book: PortfolioState, intents: tuple[OrderIntent, ...]) -> ...: ...
    async def cancel_order(self, order_id: str) -> ...: ...
    async def close(self) -> ...: ...
```

`read_account()` is **not** on the Protocol — the pipeline never needs it. It is
each adapter's own public read, consumed by `live pf` and `live adopt`:

```python
# src/live/adapters/etoro/adapter.py
async def read_etoro_account(
    client: EtoroClient, data_db_path: Path, *, dry_run: bool, marks: bool
) -> Result[AccountBook, FeedError]
    """ONE portfolio GET -> AccountBook: the ONE eToro parse. `dry_run` reaches
    ensure_portfolio_mappings (pf/adopt-plan write nothing); `marks` adds ONE
    rates GET; queued rows land in `pending_orders`."""

# src/live/adapters/ibkr/account.py   (new: the read edge moved out of pf.py)
async def read_ibkr_account(
    client: IbkrClient, account: str, *, symbols: SeriesSymbols,
    expected: tuple[ExpectedLot, ...] = (), wait: WaitFn | None = None
) -> Result[AccountBook, FeedError]
    """Summary + working orders + the 2-agree STABLE positions read -> AccountBook.
    Symbols are translated to series keys here, once. An unstable snapshot is an
    Err(UnstableSnapshot) -> the caller decides (pf renders it, adopt refuses)."""

# src/live/adapters/sim/adapter.py
def read_sim_account(store: SimBookStore, scope: str) -> AccountBook
    """The scope's JSON book -> AccountBook (per-lot: two lots of one symbol keep
    their own position_id, as pf.py:263-266 requires)."""
```

Each adapter's `read_book()` becomes the composition, so the pipeline contract is
unchanged:

```python
async def read_book(self) -> Result[PortfolioSnapshot, FeedError]:
    account = await read_etoro_account(self.client, self.data_db_path,
                                       dry_run=self.dry_run, marks=False)
    if isinstance(account, Err):
        return Err(account.error)
    lots = scope_lots(account.value, self._ownership())     # account_filtered
    return Ok(PortfolioSnapshot(
        portfolio=book_to_state(lots, cash=account.value.cash or 0.0,
                                initial_capital=self._seed(), as_of=account.value.as_of),
        as_of=account.value.as_of, warnings=account.value.warnings))
```

- **etoro** `kind="account_filtered"`: the patch's semantics become the named
  adapter property; `scope_lots` is the one filter.
- **sim** `kind="account_unfiltered"`: `lots = account.lots` — no filter, so a
  hand-added lot stays in the cycle book and `guard_divergence` keeps firing
  `missing_ours`. `closes_scoped_by_owned(ownership)=True` keeps closes scoped to
  `ScopeOwnership`, so a close can never target a hand-added lot.
- **ibkr** `kind="fold"`: `read_book` keeps its advance (`load_book` →
  `trades.reconcile` → `save_book`) and takes marks from `read_ibkr_account`'s
  lots by lot id; `book_to_state` is fed the fold's `OpenLot`s.

### 4.3 Ownership: computed once, applied once

**Computed** in `ledger.ownership_of(scope) -> ScopeOwnership` (one producer,
replacing `owned_ids`), and — for a shared account — in
`adapter_ownership(ledger, adapter, scopes) -> AdapterOwnership` (one producer,
replacing `cli._ownership`, `cli._owned_ids`, `cli._open_lots`, `cli.py:752`,
`pf.py:1243`, `pf.expected_lots`). Both delegate to `book.open_lots`.

**Applied** at ONE point per consumer, never twice:

| Consumer | Where ownership is applied |
|----------|----------------------------|
| cycle book (eToro) | `scope_lots(account, ownership)` inside `read_book` — **once** |
| cycle closes | `reconcile(..., owned=ownership.lot_ids)` **only when** `closes_scoped_by_owned(ownership)` (sim) — the book can hold foreign lots there, and only there |
| manual close/flatten | `manual_close_signals(book, owned)` with the same rule |
| divergence oracle | not applied — the book is already scoped, so `missing_ours` is unreachable by construction for eToro and reachable for sim |
| pf | `lot.key in ownership.lot_ids` for the `owner` cell; `residuals(account, net_by_lot(adapter_ownership))` for the divergence |
| open/close guards | `unexplained(account, net_by_symbol(adapter_ownership), in_cycle_delta=...)` |
| adopt | `adapter_ownership(ledger, adapter, scopes).by_lot` (unchanged semantics) |

`owns_book: bool` is **deleted**. It did three jobs — book source, close scoping,
result recording — and `BookOwnership.kind` names all three explicitly.

Dataclasses are data only — behaviour is module-level pure functions: the
predicates and accessors in the table above are `closes_scoped_by_owned(ownership)`,
`net_by_lot(adapter_ownership)`, `net_by_symbol(adapter_ownership)` — free
functions over the value, never methods on it.

### 4.4 `PfReport` — one `BrokerRead` per account book

```python
@dataclass(frozen=True)
class BrokerRead:
    """One account read and the scopes it answers for."""
    account: AccountBook
    ownership: tuple[ScopeOwnership, ...]   # the scopes this account answers for
    adapter_net: Mapping[LotId, float]      # Σ over those scopes (adapter-filtered)

@dataclass(frozen=True)
class PfReport:
    as_of: pd.Timestamp
    stores: tuple[StoreSide, ...]
    reads: tuple[BrokerRead, ...]           # shared: one read, N scopes; sim: one per scope
    show_closed: bool = False
```

- shared account (ibkr/etoro): one `BrokerRead` whose `ownership` is every scope on
  that adapter → `residuals` compares the account against the **sum** of those
  scopes (fixes §2.9 item 5) and `foreign_lots` names the rest.
- sim: one `BrokerRead` per scope → `_divergence` and `_cash_divergence` compare
  each scope against **its own** JSON book (fixes §2.3).
- pairing account lot ↔ store row: **by lot id** (`by_id = {lot.key: lot}`), never
  by symbol (fixes §2.3 item 4). `marks_by_symbol` reads marks from owned ids only.

### 4.5 Call graph

Production — `live pf`:

```ts
live_pf (CLI)
  → _all_scopes_report(ledger: SqliteLedger, adapter: AdapterName | None, all_scopes: bool, show_closed: bool): PfReport --> cli.py
    → read_store(ledger: SqliteLedger, scope: str, *, initial_capital: float): StoreSide --> pf.py
      → ledger.executions_of(scope: str): tuple[ExecutionRecord, ...] --> ledger.py
      → open_lots(executions: tuple[ExecutionRecord, ...]): tuple[OpenLot, ...] --> book.py
      → ledger.ownership_of(scope: str): ScopeOwnership --> ledger.py
        → open_lots(executions: tuple[ExecutionRecord, ...]): tuple[OpenLot, ...] --> book.py
    → _read_broker(ledger: SqliteLedger, adapter: AdapterName | None, stores: tuple[StoreSide, ...], symbols: SeriesSymbols): tuple[BrokerRead, ...] --> cli.py
      → ownership_table(adapter: AdapterName): BookOwnership --> book.py
      → adapter_ownership(ledger: SqliteLedger, adapter: AdapterName, scopes: Iterable[str]): AdapterOwnership --> book.py
        → ledger.executions_of(scope: str): tuple[ExecutionRecord, ...] --> ledger.py
        → open_lots(executions: tuple[ExecutionRecord, ...]): tuple[OpenLot, ...] --> book.py
      → read_etoro_account(client: EtoroClient, data_db_path: Path, *, dry_run: bool, marks: bool): Result[AccountBook, FeedError] --> adapters/etoro/adapter.py
      → read_ibkr_account(client: IbkrClient, account: str, *, symbols: SeriesSymbols, expected: tuple[ExpectedLot, ...], wait: WaitFn | None): Result[AccountBook, FeedError] --> adapters/ibkr/account.py
      → read_sim_account(store: SimBookStore, scope: str): AccountBook --> adapters/sim/adapter.py
    → render_pf(report: PfReport, fmt: str, style: Styler): str --> pf.py
      → _divergence(report: PfReport): tuple[str, ...] --> pf.py
        → residuals(account: AccountBook, booked: Mapping[LotId, float]): tuple[LotResidual, ...] --> book.py
        → _cash_divergence(read: BrokerRead): tuple[str, ...] --> pf.py
      → position_rows(store: StoreSide, account: AccountBook | None): tuple[PositionRow, ...] --> pf.py
        → marks_by_symbol(lots: Iterable[OpenLot], account: AccountBook | None): Mapping[str, float] --> book.py
        → _lot_levels(lot: OpenLot, by_id: Mapping[LotId, AccountLot]): tuple[float | None, float | None] --> pf.py
      → foreign_lots(account: AccountBook, claimed: frozenset[LotId]): tuple[AccountLot, ...] --> book.py
```

Production — `live run` / `bot` / `close` / `flatten` (one path):

```ts
run_cycle(config: LiveConfig, adapter: LiveAdapter, *, ledger: CycleLedger, strategy_id: str, scope: str, config_path: str | None, max_age_days: int, dry_run: bool, db_path: str | Path | None, now: pd.Timestamp | None, signal_source: SignalSource, pre_place: Callable[[], None] | None, allow_oth: bool, pricing: PricingFn): CycleReport --> pipeline.py
  → read_portfolio(adapter: LiveAdapter): PortfolioSnapshot --> pipeline.py
    → adapter.read_book(): Result[PortfolioSnapshot, FeedError]
      etoro: read_etoro_account(client: EtoroClient, data_db_path: Path, *, dry_run: bool, marks: bool): Result[AccountBook, FeedError] --> adapters/etoro/adapter.py
        → scope_lots(account: AccountBook, ownership: ScopeOwnership): tuple[AccountLot, ...] --> book.py
        → book_to_state(lots: Iterable[AccountLot], *, cash: float, initial_capital: float, as_of: pd.Timestamp): PortfolioState --> book.py
      ibkr: fetch(): Result[PortfolioSnapshot, FeedError] --> adapters/ibkr/portfolio_source.py
        → ledger.load_book(scope: str): StrategyBook --> ledger.py
        → reconcile(scope: str, executions: tuple[Execution, ...], book: StrategyBook): tuple[StrategyBook, tuple[str, ...]] --> adapters/ibkr/trades.py
        → read_ibkr_account(client: IbkrClient, account: str, *, symbols: SeriesSymbols, expected: tuple[ExpectedLot, ...], wait: WaitFn | None): Result[AccountBook, FeedError] --> adapters/ibkr/account.py
        → book_to_state(lots: Iterable[AccountLot], *, cash: float, initial_capital: float, as_of: pd.Timestamp): PortfolioState --> book.py
      sim: read_sim_account(store: SimBookStore, scope: str): AccountBook --> adapters/sim/adapter.py
        → book_to_state(lots: Iterable[AccountLot], *, cash: float, initial_capital: float, as_of: pd.Timestamp): PortfolioState --> book.py
  → screen_signals(config_path: str | None, max_age_days: int, source: SignalSource, book: PortfolioState): tuple[LiveSignal, ...] --> pipeline.py
  → _attest(adapter: LiveAdapter, book: PortfolioState, dry_run: bool): tuple[OrderResult, ...] --> pipeline.py
    → adapter.attest_protection(book: PortfolioState): Result[tuple[OrderResult, ...], FeedError]
      etoro: read_etoro_account(client: EtoroClient, data_db_path: Path, *, dry_run: bool, marks: bool): Result[AccountBook, FeedError] --> adapters/etoro/adapter.py
        → unprotected_rows(book: PortfolioState, account: AccountBook): tuple[OrderResult, ...] --> adapters/etoro/adapter.py
      ibkr: _working_index(): Result[dict[str, WorkingOrder], FeedError] --> adapters/ibkr/broker.py
        → resting_legs(working: Sequence[WorkingOrder], *, scope_tag: str, conid: int): tuple[WorkingOrder, ...] --> protect.py
          → ref_is_tag(order_ref: str, tag: str): bool --> identity.py
  → _divergences(ledger: CycleLedger, scope: str, account: PortfolioState): tuple[Divergence, ...] --> pipeline.py
    → book_from_executions(executions: tuple[ExecutionRecord, ...]): PortfolioState --> divergence.py
    → guard_divergence(ours: PortfolioState, account: PortfolioState): tuple[Divergence, ...] --> divergence.py
  → diff_intents(signals: tuple[LiveSignal, ...], book: PortfolioState, config: LiveConfig, owned: frozenset[LotId] | None, pricing: PricingFn): tuple[OrderIntent, ...] --> pipeline.py
    → reconcile(signals: tuple[LiveSignal, ...], portfolio: PortfolioView, config: LiveConfig, owned: frozenset[LotId] | None, pricing: PricingFn): tuple[OrderIntent, ...] --> reconcile.py
      → _lots(portfolio: PortfolioView, symbol: str, owned: frozenset[LotId] | None): tuple[Position, ...] --> reconcile.py
  → execute_cohort(adapter: LiveAdapter, book: PortfolioState, intents: tuple[OrderIntent, ...], dry_run: bool): Result[tuple[OrderResult, ...], FeedError] --> pipeline.py
    → adapter.place_cohort(book: PortfolioState, intents: tuple[OrderIntent, ...]): Result[tuple[OrderResult, ...], FeedError]
      etoro: read_etoro_account(client: EtoroClient, data_db_path: Path, *, dry_run: bool, marks: bool): Result[AccountBook, FeedError] --> adapters/etoro/adapter.py
        → adapter_ownership(ledger: SqliteLedger, adapter: AdapterName, scopes: Iterable[str]): AdapterOwnership --> book.py
        → unexplained(account: AccountBook, booked: Mapping[str, float], *, in_cycle_delta: Mapping[str, float]): Mapping[str, float] --> book.py
      ibkr: _open_exposure_guard(intent: OrderIntent, conid: int, in_cycle_delta: float): FeedError | None --> adapters/ibkr/broker.py
        → ledger.booked_net(lot: LotId): float --> ledger.py
        → unexplained(account: AccountBook, booked: Mapping[str, float], *, in_cycle_delta: Mapping[str, float]): Mapping[str, float] --> book.py
  → _persist(ledger: CycleLedger, adapter: LiveAdapter, scope: str, results: tuple[OrderResult, ...], strategy_id: str, now_ts: pd.Timestamp): None --> pipeline.py
    → _record(ledger: CycleLedger, adapter: LiveAdapter, scope: str, results: tuple[OrderResult, ...], now_ts: pd.Timestamp): None --> pipeline.py
      → ledger.record_results(scope: str, results: tuple[OrderResult, ...], now: pd.Timestamp): None --> ledger.py   (only when records_results(adapter.ownership))
```

Tests (pure core — no gateway, no respx):

```ts
test_book (pure)
  → scope_lots(account: AccountBook, ownership: ScopeOwnership): tuple[AccountLot, ...]
  → residuals(account: AccountBook, booked: Mapping[LotId, float]): tuple[LotResidual, ...]
  → unexplained(account: AccountBook, booked: Mapping[str, float], *, in_cycle_delta: Mapping[str, float]): Mapping[str, float]
  → ownership_of(scope: str, executions: tuple[ExecutionRecord, ...]): ScopeOwnership
    → open_lots(executions: tuple[ExecutionRecord, ...]): tuple[OpenLot, ...]
      → book_from_executions(executions: tuple[ExecutionRecord, ...]): PortfolioState --> divergence.py
```

### 4.6 Import direction (acyclic)

```
src/live/book.py            ← imports src.bt.state, src.live.types, src.live.divergence, src.live.identity
src/live/capabilities.py    ← imports book (BookOwnership value), scope
src/live/adapters/*         ← imports book, types, ledger, identity, capabilities  (never pf, never cli, never pipeline)
src/live/pf.py              ← imports book, ledger, identity, shared.style, bt.table   (NO adapter import at all)
src/live/pipeline.py        ← imports adapter (Protocol), book, reconcile, divergence
src/live/cli.py             ← imports pf, adapters, book, capabilities, pipeline, run_once
```

`book.py` imports `divergence` (`book_from_executions`) and `identity`; neither
imports `book`, `adapters`, `pf` or `cli` — verified: no file under
`src/live/adapters/` imports `pf`, `cli` or `pipeline` today (only two *tests*
do: `adapters/sim/tests/test_store.py:32`). pf loses its five adapter imports
(`pf.py:40-58`), so the only remaining edge into the adapters is from `cli.py`.

### 4.7 The six decisions

**(a) Where ownership is computed / applied.** Computed in
`ledger.ownership_of(scope)` (per scope) and `book.adapter_ownership(...)` (per
adapter) — both pure projections of `book.open_lots`. Applied at the
**book-construction boundary** (`scope_lots` inside `read_book`), not in the
pipeline: the pipeline must stay adapter-agnostic and cannot know whether an
account book is shared, per-scope or fold-derived. `reconcile`'s `owned` filter
survives **only** where the book can hold lots the scope does not own (sim), so no
consumer filters twice.

**(b) Raw account lots vs the scope book.** One raw read `read_account()` per
adapter → `AccountBook`; one pure selector `scope_lots`/`book_to_state`; the
Protocol's `read_book()` is the composition, kept so the pipeline contract and the
IBKR advance side effect stay where they are. pf and adopt consume `read_account()`
directly and never re-derive the scope book.

**(c) `owns_book`.** Replaced by `BookOwnership.kind`
(`account_filtered` / `account_unfiltered` / `fold`) — an explicit, named,
exhaustively-matched model of the three real adapter shapes; it carries the three
facts the bool conflated (`book_from_account`, `closes_scoped_by_owned`,
`records_results`).

**(d) sim vs shared accounts.** Same abstraction, different `kind`. sim is
`account_unfiltered` with a per-scope `AccountBook`, so the JSON book's hand-added
lot stays in the cycle book and `missing_ours` keeps firing; closes stay
`owned`-scoped; pf gets one `BrokerRead` per sim scope so `--all` compares each
scope against its own book.

**(e) Errors / marks / working orders.** All are data on `AccountBook`
(`warnings`, `snapshot_unstable`, `working_orders`, `pending_orders`,
`last_price=None`), so pf's report needs never require a second read; the trading
path's fail-closed rules stay where they are (`Err` → `PortfolioFetchError` →
exit 1; guards via `unexplained`; `attest_protection` still reports every target
`UNPROTECTED` on a failed read). A mark is an opt-in flag (`marks=True`) so the
cycle pays no extra `rates()` GET.

**(f) Parser direction.** Parsers move **into the adapters** (`read_*_account`);
pf consumes `AccountBook` and stops importing any adapter. Chosen because the
reverse (adapters importing pf) inverts the existing `cli → pf → adapters` edge
into a cycle, and because the pipeline must stay adapter-agnostic. pf becomes
pure: store side, merged rows, stats, rendering, divergence.

---

## 5. Migration — behaviour-preserving phases

Each phase is independently green. Tests named **C** are characterisation (pass
before and after — AGENTS.md says to say which kind you wrote); tests named **R**
are regression (fail before, pass after). Every new test is mutation-checked by
the listed break.

### P0 — pin what must not move (tests only, no source edit)

| Test | File | Kind | Mutation it must survive |
|------|------|------|--------------------------|
| sim hand-edit → `missing_ours` → exit 3 | `adapters/sim/tests/test_store.py:255` (exists) | C | remove the JSON lot from the divergence book → must fail |
| eToro foreign pid never in the cycle book | `adapters/etoro/tests/test_etoro_adapter.py:196` (exists) | C | drop the owned filter → must fail |
| `pf` foreign row is never a divergence | `tests/test_pf.py:250` (exists) | C | treat an unclaimed lot as divergent → must fail |
| two sim lots of one symbol stay distinct | `adapters/sim/tests/test_store.py:228` (exists) | C | key sim lots by conid → must fail |
| IBKR cycle book is fold-derived | `tests/test_engine.py:362-396` (exists) | C | feed the account book into the cycle → must fail |

No deletions. Nothing in `src/` changes.

### P1 — `book.py` + one ownership producer + `BookOwnership`

Changes:
- NEW `src/live/book.py` (types + pure functions of §4.1, minus the adapters'
  `read_*_account`).
- `ledger.py`: `owned_ids(scope)` → `ownership_of(scope) -> ScopeOwnership`;
  `net_exposure(conid: int)` → `booked_net(lot: LotId) -> float` (same SQL, no
  `int` conversion — one method serves conid **and** `etoro:<pid>`).
- `capabilities.py`: add `book_ownership: BookOwnership` per adapter
  (`ibkr → fold`, `etoro → account_filtered`, `sim → account_unfiltered`); keep
  `book_lot_key` until P4.
- `adapter.py`: Protocol `owns_book -> bool` becomes `ownership -> BookOwnership`;
  each adapter's `ownership` property returns `capabilities_of(<name>).book_ownership`.
- `pipeline.py:150`: `owned = ledger.ownership_of(scope).lot_ids if
  closes_scoped_by_owned(adapter.ownership) else None`; `pipeline.py:363`:
  `if not records_results(adapter.ownership): return`.
- `cli.py:1060`: same rule via `ownership_table(parts.adapter)`.

Tests: NEW `tests/test_book.py` — **R** `ownership_of` equals the fold's open lots
and is empty for a round trip (mutation: fold closed lots → fails);
**R** the `BookOwnership` predicate functions (`closes_scoped_by_owned` true for sim only;
mutation: flip the tag → fails). Existing `owned_ids` assertions
(`tests/test_ledger.py:310,327,330`, `tests/test_engine.py:373,396,521,537`,
`tests/test_adopt.py:346,386,1035`) re-pointed to `ownership_of(...).lot_ids`.
Fake adapter `owns_book` (`tests/test_engine.py:123,129`) → `ownership`.

Deletions: `ledger.owned_ids`, `ledger.net_exposure`, `LiveAdapter.owns_book`,
three adapter `owns_book` fields.

### P2 — one `read_account()` per adapter; `read_book` composed from it

- `adapters/etoro/adapter.py`: `read_etoro_account(...)` replaces `_fetch_positions`
  and `_fetch_full`; `read_book` = `read_etoro_account(marks=False)` →
  `scope_lots` → `book_to_state`; `attest_protection` and `place_cohort` reuse the
  same call; `ensure_portfolio_mappings` and `parse_queued_orders` are called from
  exactly one place.
- NEW `adapters/ibkr/account.py`: `read_ibkr_account(...)` (moved out of
  `pf.py:437-486`: summary, working orders, `read_stable_positions`,
  `SeriesSymbols` translation). `IbkrPortfolioSource.fetch` calls it for
  summary/positions and keeps its ledger advance.
- `adapters/sim/adapter.py`: `read_sim_account(store, scope) -> AccountBook`;
  `build_account_book` = `book_to_state(read_sim_account(...))`.

Tests: **R** per adapter — `read_book` and `read_account`+`scope_lots` produce the
same lot set (etoro: mutation = drop `scope_lots`; ibkr: mutation = drop the
series-key translation; sim: mutation = drop `mtime`-free per-lot keying). All
existing adapter tests stay green (they assert through `read_book`).

Deletions: `_fetch_positions`, `_fetch_full`, `build_account_book`'s inline
grouping.

### P3 — `pf` consumes `AccountBook`; `BrokerLot`/`BrokerSide` die

- `pf.py`: `read_etoro_broker`, `read_ibkr_broker`, `read_sim_broker`,
  `_broker_lots`, `_etoro_lot`, `_ibkr_lot`, `_etoro_marks`, `_working_orders`,
  `_snapshot_side`, `_positions_reader`, `_cache_dropper` **deleted**;
  `BrokerLot`/`BrokerSide` **deleted**; `StoreLot` → `book.OpenLot`.
- `cli.py`: `_read_etoro_pf`/`_read_ibkr_pf` call the adapters' `read_*_account`;
  `_read_broker` returns `tuple[BrokerRead, ...]`, one per adapter read (shared)
  or per sim scope; `adapter_ownership` supplies `expected` **filtered to the
  adapter**.
- `pf.py` pairs account lots to store rows **by lot id**; `marks_by_symbol` reads
  marks from owned ids only; `_divergence` becomes `residuals(account,
  read.adapter_net)`.

Tests (all **R**): `pf --all` with two sim scopes — each scope compared to its own
book (mutation: reuse `stores[0].scope`'s book → fails); two IBKR scopes sharing a
conid with the account holding the sum → no divergence (mutation: compare one
scope's qty → fails); non-US IBKR store row pairs with the account lot by id
(mutation: pair by symbol → fails); `pf --all --adapter etoro` claims no IBKR
conid (mutation: unfiltered `owned` → fails). Existing `test_pf.py` assertions
that reach into `BrokerSide`/`BrokerLot` (`:134, 193, 240-300, 477-620, 823-1050`)
re-pointed to `AccountBook`; rendering assertions unchanged.

Deletions: the ten `pf.py` functions above, `BrokerLot`, `BrokerSide`,
`StoreLot`, `_owned_lots`, `expected_lots`, `_ours_orders` (→ `book`).

### P4 — `adapter_ownership`; adopt through `read_account`

- `book.adapter_ownership(ledger, adapter, scopes)` replaces `cli._ownership`
  (`cli.py:1564`) and `cli._open_lots` (`cli.py:1606`).
- `position_book.py` builds `BookPosition` from `AccountLot` (`read_*_account`),
  one translation instead of two.
- `cli.py:483 _owned_ids`, `cli.py:752`, `pf.py:1243` deleted; `capabilities.book_lot_key`
  and its dispatch (`cli.py:519`) deleted (the `_read_broker` branch on
  `caps.requires_gateway` + `read_*_account` replaces it).

Tests: **R** adopt on an account shared by two scopes plans only the residual
(exists: `tests/test_adopt.py`; mutation: drop the per-adapter scope filter →
fails); **R** `expected` contains only the adapter's lots (mutation: pass all
stores → fails).

Deletions: `_ownership`, `_open_lots`, `_owned_ids`, `book_lot_key`, the watch's
inline `owned`, `_position_text_rows`'s `owned_ids`.

### P5 — guards through `unexplained`; one "ours" predicate

- `etoro/adapter.py:1366-1382`: `broker_net`/`book_net` comparison replaced by
  `unexplained(account, adapter_ownership(ledger, "etoro",
  ledger.scopes_of_store())), in_cycle_delta={})` — computed once
  in `place_cohort` and passed down.
- `broker.py:917 _open_exposure_guard` / `:1000 _close_guard` use
  `ledger.booked_net(lot)` + `unexplained`.
- `protect.py:395 _is_ours` deleted; `identity.py` gains
  `ref_is_tag(order_ref, tag)` and `ref_is_ours` becomes
  `ref_is_tag(coid, scope_tag(scope))`.

Tests (all **R**): two eToro scopes on one instrument, account net == sum → the
open is allowed (mutation: compare against one scope → fails); a human's extra pid
on the same instrument → still `DIVERGENCE` (mutation: drop the residual check →
fails); `ref_is_tag("tag-abc-def", "tag")` is `False` (mutation: revert to
`startswith` → fails); IBKR close on a conid whose account net is smaller than our
book still refuses (exists, keep).

Deletions: `protect._is_ours`, the eToro `broker_net`/`book_net` sums.

### P6 — sweep

- `AGENTS.md` §Live trading: replace the "adapter is STATELESS / owns_book"
  wording with `BookOwnership`; note the three kinds.
- `docs/design/SCOPE_BOOK_MODEL.md` (this file) marked implemented.
- grep for `owned_ids|owns_book|BrokerSide|BrokerLot|StoreLot|_owned_ids|book_lot_key`
  → zero hits outside this document.

---

## 6. Risks and open questions (with the safer default)

| # | Question | Safer default |
|---|----------|---------------|
| 1 | Should eToro `missing_ours` be unreachable? | **Yes.** The eToro scope book is *defined* as the owned subset of the account, so `missing_ours` cannot occur; `missing_account` (the broker closed a lot we still book) and `qty_mismatch` (a partial close / broker-side stop) still exit 3. A foreign lot is the operator's business in `pf`, not a cycle refusal — provided item 2 is fixed |
| 2 | Should a **sibling scope's** lot on the same instrument block an open? | **No** — it is explained by `net_by_lot(adapter_ownership)`. A **human's** lot on the same instrument still blocks (`unexplained` is non-empty), matching `broker.py:917`. If the operator wants humans not to block either, that is a separate, explicit change |
| 3 | Should the cycle fetch eToro `rates()` for marks? | **No.** `marks=False` for the cycle keeps the GET count per cycle identical to today; pf passes `marks=True` |
| 4 | Should `pf` pair account↔store by lot id (and show the account's own symbol for a non-US universe with `--all`)? | **Yes.** Pairing by id is the only correct key; a non-US universe gets correct pairing in `pf <config>` (which has `SeriesSymbols`); `--all` keeps the identity map and says so in a warning |
| 5 | Should `pf`'s IBKR divergence become account-vs-Σ-all-scopes per conid? | **Yes.** It is the only comparison that agrees with the IBKR guards and the adopt residual; today's per-scope comparison false-positives on a shared conid |
| 6 | Delete `owns_book` outright or keep a deprecated alias? | **Delete in P1** (no dead code). Fakes/tests set `ownership` |
| 7 | `capabilities.book_lot_key = "conid"` for sim is inaccurate (sim lot ids are `SYMBOL_<ts>_<n>`) | **Delete it in P4**; nothing but the adopt scan and one dispatch branch reads it, and sim is not adoptable |
| 8 | Does the sim `missing_ours` oracle survive? | **Yes** — `account_unfiltered` + `closes_scoped_by_owned(ownership)`; pinned by `test_store.py:255` and by the P0 mutation |
| 9 | Should the IBKR cycle read also use the 2-agree stable read (pf/adopt do, the cycle does not — `portfolio_source.py:203`)? | **No, not in this change.** Marks and mismatch warnings are advisory; making the cycle pay 2+ reads / 0.5 s per cycle is a separate decision. Record it as a follow-up with the safer default "leave the cycle's single read" |
| 10 | `initial_capital` / `as_of` duplication (§2.6/§2.7) | Fold into `book.capital_seed` / `AccountBook.as_of` during P2/P3; if it slips, the duplication is benign (same rule, five copies) and must not block the ownership work |

---

## 7. YAGNI — what is NOT built

- No new durable table, no order-intent store (invariant 4 stays).
- No `LiveAdapter.read_account()` on the Protocol — the pipeline never needs it.
- No unification of `book_from_executions` and `book_rows_from_executions`: the
  IBKR fold carries `closed_at` and the `applied` watermark for the broker-stream
  advance; only the OPEN-lot projection (`open_lots`) is unified, pinned by one
  test.
- No cash divergence for a shared account (the store's own cash is the authority;
  `pf_cash_divergence` stays `False` for ibkr/etoro).
- No per-symbol lot aggregation for ownership: ownership is per lot id, posture is
  per symbol (`reconcile.current_side`), and the two never merge.
- No change to sizing, the cOID scheme, the lease, the exit-code contract, or the
  bot supervisor.

---

## 8. Files this design would touch (for the implementation launch)

NEW: `src/live/book.py`, `src/live/adapters/ibkr/account.py`,
`src/live/tests/test_book.py`.
MODIFIED: `src/live/ledger.py`, `src/live/capabilities.py`, `src/live/adapter.py`,
`src/live/pipeline.py`, `src/live/reconcile.py`, `src/live/pure.py`,
`src/live/pf.py`, `src/live/cli.py`, `src/live/position_book.py`,
`src/live/protect.py`, `src/live/identity.py`,
`src/live/adapters/etoro/adapter.py`, `src/live/adapters/ibkr/adapter.py`,
`src/live/adapters/ibkr/portfolio_source.py`, `src/live/adapters/ibkr/broker.py`,
`src/live/adapters/sim/adapter.py`, `AGENTS.md`, plus the tests listed per phase.
