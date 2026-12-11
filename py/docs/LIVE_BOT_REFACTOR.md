# Live / Bot Refactor — Design (audit of `src/live` + `src/bot`)

Date: 2026 audit pass. Status: design only, no code changed.
Scope: `src/live/**`, `src/bot/**`, touching `src/config.py`, `src/db/migrations/versions/` (additive only), `AGENTS.md`/`README.md` (drift fixes, Phase 0).

## 0. Assumptions & verified drift (read first)

These were verified in code and differ from AGENTS.md prose. The plan treats code as truth and fixes prose in Phase 0; none of these is a silent weakening.

1. **No `live_order_intent` table exists.** Dropped by `live_0002_drop_order_intent`; `src/live/models.py:81` — "There is no `live_order_intent` model: a protective/entry order's open state is the broker's". `src/live/identity.py:1-14` — broker is single source of truth; bar-free ref `scope_tag-token` (`identity.py:72-79`), re-send absorbed by IBKR cOID dedupe. AGENTS.md invariant 4 and README still describe the old table. The *intent* of that invariant (never re-mint over a working order; ambiguity = `unresolved`, never "not placed") is preserved today by broker reads + `OrderOutcome.UNRESOLVED` (`identity.py:118-142`, unsafe set `report.py:84-93`). Open Decision 5 asks whether to ratify this or resurrect the table.
2. **Adapter resolution is flag > `[live]` only.** `LiveConfig` (`src/live/types.py:400-430`) has no `adapter` field; `load_strat_config` (`run_once.py:330-367`) never reads an `adapter` key from strategy JSON. AGENTS.md's "config `adapter`" layer does not exist in code.
3. **`live abandon` no longer exists**; it is `live rm` (`cli.py:792`) plus `live adopt` (`cli.py:880`).
4. A shared core cycle **already exists**: `run_once` (`run_once.py:62`) → `pipeline.run_cycle` (`pipeline.py:98`), imported by both CLIs (`live/cli.py:67-72` comment, `bot/cli.py:706` `_run_cycle_fn`). Pain 1 is therefore not "two cycles" — it is divergence in everything *around* the shared cycle. This plan fixes the seams, it does not rewrite a working core.

## 1. Current-state map

### 1.1 Live cycle pipeline

```
live/cli.py:165 live_run ──merge_live_options──> run_once.py:62 run_once
  run_once: load_strat_config (run_once.py:330) ──> _strategy_config temp projection
            scope mint (run_once.py:95), ensure_strategy (non-dry)
            _register_manual_run (run_once.py:150) ──> bot registry row (live→bot import)
            _build_backend ──> resolve_adapter (adapter.py:113) ──> SimAdapter | IbkrAdapter(broker+source)
            _execute (run_once.py:238) ──> asyncio.run(pipeline.run_cycle)
  pipeline.py:98 run_cycle: lease ──> assert_data_fresh ──> read_portfolio
            ──> screen_signals (signals.py:63 live_signals, book-seeded)
            ──> _attest (protection backstop, read-only)
            ──> _resync (adapter.resync) ──> _divergences (divergence.py oracle)
            ──> reconcile (reconcile.py:96, pure posture diff, closes-before-opens)
            ──> execute_cohort ──> _persist (record_results + touch_cycle, non-dry only)
  report.py:32 CycleReport.is_unsafe ──> run_once.py:191 _exit_code ──> 0 / 3 (allow_unsafe)
  exceptions (ValueError/Stale/PortfolioFetch/CycleInProgress/LedgerRead) ──> cli.py:198 ClickException ──> 1
```

Pure core is genuinely functional: `reconcile` (no I/O), `divergence` oracle, `pure.py`/`pure_plan.py` settlement, `scope.py` hashing. Sim and ibkr settle through the shared cohort rule (`src/live/pure.py` `sim_place_cohort` → `SimExchange.settle_cohort`, same primitive as `src/bt/portfolio/pure.py`). The cycle lease is `ledger.cycle_lease` → `lease.py:48 file_lease`, per-scope flock, skipped on dry-run (`pipeline.py` `_lease`).

### 1.2 Bot supervisor / runner

```
bot/cli.py:131 bot_start ──> _resolve_live_options ──> per config: _target_of_config (registry-row-first)
  ──> start_one (bot/cli.py:789): scope_conflict gate ──> claim ──> _spawn_claimed
  ──> spawn.py:44 child_argv (resolved adapter + cadence flags) ──> PopenSpawner (stdout/stderr ──> scope log)
  ──> wait_ready handshake
bot/cli.py:669 bot_run_child ──> load_scope (bot/cli.py:767, mints scope itself)
  ──> loop.py:149 run_loop: hold_lifetime(scope) for life ──> write_pid_record ──> on_ready byte
  ──> _loop_body: _tick (loop.py:244) = sync_cfg (bot/sync.py:66, unless --no-sync) ──> run_cycle(config_path, cadence.max_age_days)
  ──> journal.emit cycle.exit ──> registry.record_exit_code (same value, journal first)
  ──> exit policy: 0 continue, 1 retry≤retries then exit 1, 2/3 terminal (loop.py _outcome_of)
  ──> sleep in 5s chunks polling stop flag (bot/stop.py stop_one writes flag; never signals)
bot/cli.py:558 bot_restart ──> restart_one (stop+await, refused if scope_conflict) ──> start_one
bot/targets.py:53 resolve_targets ── registry-row-first; mint only when no row matches
bot/registry.py:211 BotRegistry ── pid-row JSON files + flock probes; free functions read_pid_row/write_pid_row underneath
bot/journal.py:58 FileJournal (frozen) ── one <runtime>/<scope_tag>.log per scope, off trade path
```

### 1.3 Where OOP fights repo style (§§1,4,5: frozen dataclasses, pure fns, Protocol seams, ≤50 LOC fn / ≤150 LOC class)

| Site | Problem |
|---|---|
| `adapters/ibkr/broker.py:252` `IbkrBroker(BracketProtectionMixin)` | Mutable instance (`_book`, `_conid_cache: dict`, `seed()` mutates, broker.py:~290-310); class far over 150 LOC (file ~1500 lines). State threaded implicitly, not as parameters. |
| `adapters/ibkr/portfolio_source.py:151` `IbkrPortfolioSource` | Mutable `__init__` bag; `fetch()` persists as a side effect of a "read" (`_persist_advanced_book`). Net effect documented as stateless, object is not (`adapter.py:13-20` admits this). |
| `ledger.py:584` `SqliteLedger(MetadataStore, BookStore, CashStore)` | Triple-inheritance mixins to keep each class small; one 600+ line module. Edge class is legitimate, but capabilities are not Protocols — `pipeline.CycleLedger` (pipeline.py:73) is, and ledger conforms only structurally. |
| `bot/registry.py:211` `BotRegistry` | Mutable delegator (`_db/_runtime/_flock`) over free functions that already exist (`read_pid_row`, `write_exit_code`, `bot/cli.py` uses them directly elsewhere). Should be a frozen value or plain functions over a frozen `BotPaths`. |
| `run_once.py:16-17` | `src.live` imports `src.bot.liveness`/`src.bot.registry` concretely; `src.bot` imports `src.live.run_once`. Circular layering: the shared core cannot be composed without both packages. Registry must become a Protocol port (bots implement it, live only consumes it). |
| `reconcile.py:25-29` (module docstring admits) | Pricing uses module-level `execute_signal`, **not** an injected exchange — the one seam §4 requires is missing in the pure heart. |
| `live/cli.py` (~1250 lines), `bot/cli.py` (~1000 lines) | Wiring modules that also own rendering-adjacent logic, scope minting (`_config_scope` cli.py:389), adoption orchestration. Functions themselves mostly ≤50 LOC; modules are the smell. |

Already functional and kept as-is: `scope.py`, `reconcile.py` (modulo injection), `divergence.py`, `pure.py`, `pure_plan.py`, `identity.py`, `report.py`, `options.py` (one merge point — the model to copy), `bot/targets.py`, `bot/loop.py` cadence derivation, `bot/journal.py` (frozen, Protocol seam — compliant).

## 2. Root cause of pain 1 — every `live run` vs `bot` divergence for the same JSON

Same core cycle, different inputs around it. In impact order:

1. **Stale-data gate differs (changes signals, not just refusals).** Bot: `derive_cadence` (`loop.py:125`) default `max_age = max(1, 2×bars[0] in days)` — 1 day for any sub-daily bar — injected via `_run_cycle_fn` (`bot/cli.py:706-727`, `replace(live_options, max_age=…)`) replacing the option's value every tick. Live: `[live] max_age` or code default 5 (`options.py:47`, `cli.py:125-131`). This feeds two places: `assert_data_fresh` (pipeline) **and** the per-signal age filter in `signals.py` (`_is_fresh`). A 1h strategy: bot refuses/drops signals live accepts. **Different trades.**
2. **Pre-cycle sync exists only in bot.** `_tick` (`loop.py:244-252`) runs `sync_cfg` (`bot/sync.py:66`, downloads `bars[0]` from today−warmup) before every cycle; sync failure/timeout → exit 1, no cycle. `live run` never syncs. Bot therefore screens on a fresher tail; live screens on whatever the DB holds. **Different decision bar, different signals.**
3. **Config is loaded twice, at different times (bot only).** Child loads cfg once at start (`load_scope`, `bot/cli.py:767`) — cadence and **sync derivation keep that stale cfg for life** (`_Life.cfg`, `loop.py:87-103`). But each tick's `run_once` re-reads the JSON from disk (`run_once.py:68`). Edit the JSON while a bot runs: cycle trades the **new** config (and new scope, §3) while sync/cadence/registry still describe the old one, under the old scope's lifetime lock. `live run` has no such split — one load per invocation.
4. **Scope minting is duplicated in three places** — `run_once.py:95`, `bot/cli.py:783` (`load_scope`), `live/cli.py:389` (`_config_scope`, used by `pf`/`adopt`). Same formula today, three chances to drift; bot parent additionally resolves targets registry-first (`targets.py:53`) while `live run` always mints fresh. After an intent edit: bot start/restart **refuses** (`scope_conflict`, `bot/cli.py:837`), `live run` silently trades the new scope (§3). Same JSON, opposite behavior.
5. **Two writers can interleave on one scope.** `live run` while its bot is live: `_register_manual_run` (`run_once.py:150-185`) notices the live row and skips *registering* — but the cycle **proceeds** (it returns `None`, `run_once.py:98-99` only gates the stamp). The cycle lease only serializes overlapping cycles, not a manual run between bot ticks. Manual cadence + bot cadence + different `max_age` (point 1) = interleaved, divergent writes. `adopt` refuses this case (`cli.py:1058`); plain `run` does not.
6. **Option surfaces differ.** Bot has no `--allow-oth` (live does, `cli.py:146-155`); bot child re-merges `[live]` at child start (`bot/cli.py:683`) so `[live] format/max_age` apply, but `--allow-unsafe` is unreachable in bot (unsafe → 3 → bot exits; live can exit 0). Bot `--dry-run` = plan-only, spawns nothing (`start_one`); live `--dry-run` = full reconcile with a dry adapter. Same flag name, different semantics.
7. **Exit-code interpretation differs after the shared code.** Live: code → process exit (`cli.py:207-208`), exceptions → 1. Bot: 1 = retry (bounded, `BotOptions.retries`), 2/3 = terminal stop, sync-fail synthesizes 1 **without a cycle** (`loop.py:248-251`), unknown codes terminal. A transient that live-cron retries next tick kills a bot after `retries` ticks. Also bot child stdout (the rendered cycle report, `run_once` `click.echo`) is redirected **into the structured scope log** by `PopenSpawner` (`spawn.py:33-41`), interleave-polluting `bot logs`; live prints to the caller's stdout.
8. **Cadence/clock.** Bot: immediate first cycle, then sleep `interval` (default one `bars[0]`) in stop-poll chunks. Live: external cron/human. Decision-bar alignment at bar boundaries therefore differs run-to-run even with identical data. (Inherent to scheduling; the fix is defining equivalence over identical *inputs* — data tail, book, `as_of` — see §4.)
9. **Registry side effects.** Non-dry `live run` writes a manual pid row and stamps exit codes (`run_once.py:150`); a raising cycle leaves it `stale`. Bot writes its row at claim and stamps every cycle. `bot ls` thus shows one-shot scopes as bots — by design, but it means `live run` is not side-effect-free w.r.t. bot state, and `_live_severity` (`bot/cli.py:981`) can surface a manual run's code.

Not divergent: adapter construction (`resolve_adapter`, `adapter.py:113`), scope formula, lease, report/exit-code derivation from `CycleReport`, temp strategy projection, cost provenance. Those are already one implementation.

## 3. Root cause of pain 2 — how a config change loses scope, and manual-only trade management

### 3.1 The re-mint

`scope = <adapter>_<config_name>_<config_hash8>` where hash input is `strategy_intent_payload` (`scope.py:83-96`): `strategy_type, symbols, strategy_params, bars, warmup, size_mode, size, max_symbol_allocation`. Any edit to those → new hash → new scope string. Excluded (no re-mint): fees/spread/slippage/commission fields, `initial_capital`, exchange, file path, `[live]` knobs. Two more re-mint triggers hide in the grammar: the `<config_name>` segment comes from the JSON `name` field (`config_name_of`, `scope.py:79-81`) — renaming the strategy re-mints; changing `--adapter` re-mints (correctly).

Consequences, mechanically:

- **Book orphaned.** `live_strategy` gets a *new* row for the new scope (`ensure_strategy`, `ledger.py:152-186`, seeding `initial_capital` from the new config); the old row and all its `live_execution` fills stay under the old scope, never reconciled again. `executions_of(new_scope) = ()` → fill-fold book is flat → reconcile may re-open positions the broker still holds under the old scope. IBKR account book is assembled per-scope (trades filtered by `is_ours(scope)`, `types.py:168`), so the new scope does not even *see* the old lots as its own; worse, the account-wide exposure guard (`BookExposure`, `ports.py:20`) compares across scopes and can refuse opens for unexplained net — or, on sim, the JSON account book holds the lots while the fold says flat → `DIVERGENCE` (exit 3) on every cycle until a human intervenes.
- **Order identity orphaned.** `order_ref` prefix is `scope_tag(scope)` (`identity.py:72`); adoption matches exact prefix (`ref_is_ours`). Working orders and resting protective brackets minted under the old scope are foreign to the new one: not adopted, not attested (`_attest` targets only the new book's lots), cancellable only by raw broker order id.
- **Bot identity orphaned.** Registry row keeps old scope; `resolve_targets` registry-first keeps addressing it; `start`/`restart` refuse via `scope_conflict` (`bot/cli.py:837-860`) — correct safety behavior, but the only sanctioned recovery is "stop while flat, start fresh". Meanwhile `live run` (no conflict check) happily trades the new scope: split-brain between bot row and live book.
- **Sim book orphaned.** Sim account JSON is per-scope (`adapters/sim/store.py`); new scope starts from an empty/funded book while the old JSON still holds lots.

`live pf --all` already warns: "Retired config revisions pile up here" (`cli.py:232-236`). Today the pile-up is the *normal* result of any parameter tweak.

### 3.2 Manual-only trade management today

| Operation | Today | Gap |
|---|---|---|
| Flatten / close a symbol | Run a cycle with a config that signals close — i.e. restore/edit JSON so the strategy emits `close`. Reconcile treats absence as HOLD (`reconcile.py:8`). | No operator close/flatten verb. |
| Cancel a resting order | `LiveAdapter.cancel_order` exists (`adapter.py:100`, broker `broker.py:692`) but no CLI exposes it. | Broker-side raw op only. |
| Repair book vs broker | `live adopt` (`cli.py:880`): books residual opening fills at avg cost, zero commission, adoption-instant timestamp (`adopt.py:14-24` limits). IBKR-only. | Estimate-priced; stamps distort cash fold permanently. |
| Retire a scope | `live rm` (`cli.py:792`): deletes fold + row, refuses live/non-flat unless `--force-flat` (which *forgets* a real position). | Forgetting ≠ closing; foot-gun is documented, still manual. |
| Stop a bot | `bot stop` = flag file, awaited exit (`stop.py:52`). | Fine. No kill, by design. |
| Change strategy intent mid-book | Hand-recovery: revert JSON, flatten with old config, edit, adopt into new scope, or `rm --force-flat`. | The pain point itself. |

## 4. Target design

### 4.1 One cycle entry, identical inputs

`run_once` already is the shared body. Refactor it into a single composition function with an explicit request value; both CLIs become thin adapters that build the request and render a defined outcome. Equivalence contract: **same `CycleRequest` (config bytes, resolved options, book, data tail, `as_of`) ⇒ same intents, same placements, same exit code**, regardless of entry point. Entry-point-only concerns (scheduling, sync, journalling, spawning) live outside the request or enter it as explicit fields — never as ambient differences.

Sync: define `sync_policy` on the request. Bot default `required` (unchanged behavior); `live run` gains `--sync` using the *same* `sync_cfg`. Equivalence tests inject a fake `SyncPort`, so "same results" is testable without network.

### 4.2 One scope resolution, scope continuity (pain 2 fix)

> **SUPERSEDED by user decision (implementation):** no lineage table and no
> dynamic scope resolution. Scope is the pure filename formula
> `<adapter>_<filename_stem>` (`filename_scope`); config content never
> enters it. The §4.2 lineage design below is retained only as the rejected
> alternative. Intent guard runs against the existing
> `live_strategy.strategy_id` audit hash. Legacy hash-scope books move only
> via explicit `live migrate-scope`. Collision assumption: two configs with
> the same stem in different directories on one adapter address the same
> scope — stated, deliberately not disambiguated.

Replace three mint sites with one pure resolver in `scope.py`, backed by a stored **lineage** record. Key insight: existing scope strings do not change — the instance segment minted at a scope's birth is *frozen* as its lineage token; `config_hash` becomes what it already is in the ledger, an audit/revision column (`ledger.py:152` docstring: "strategy_id … stored as the latest revision rather than a key").

- New additive table `live_scope_lineage(adapter, config_name, canonical_scope, instance, intent_hash, created_at, updated_at)` (migration `live_0003`, rename-never-drop; `live_strategy`/`live_execution` untouched).
- `resolve_scope(cfg, adapter, lineage_row) -> ScopeResolution`: row exists → `Continued(canonical_scope, intent_changed)`; no row → `Minted(scope_of(hash))`. First non-dry cycle registers the lineage under the cycle lease. Bot registry-row-first rule is unchanged: a registry row's scope always wins for targeting/supervision; lineage only decides what a *cycle* trades, and the cycle asserts equality with the bot's held scope (below).
- `intent_diff(old_payload, new_payload) -> tuple[FieldChange, …]` (pure): per-field old/new for the 8 intent fields, rendered in every report when non-empty. Operator-visible, machine-checkable.
- **Guardrail while exposed:** if `intent_changed` and the canonical book holds open lots (fill fold), the cycle refuses *before* any read that places: exit 3 (unsafe-class refusal) unless the request carries `accept_intent_change=True` (live: `--accept-intent-change`, flag-only like `--allow-unsafe`; bot: never implicit — the bot exits 3, operator restarts with the flag once). Symbols *removed* from `symbols` while holding lots refuse unconditionally (reconcile can never close them; they are named in the refusal). While flat, intent changes proceed and update the audit hash. This replaces today's silent re-mint with an explicit, reversible decision — the hazard is addressed, not ignored.
- **Per-tick scope assertion (bot):** cycle returns its scope in `CycleOutcome`; loop compares to `_Life.scope`. Mismatch → terminal exit 1, no placement was made under the wrong lock because `resolve_scope` is consulted *before* `ensure_strategy`/placement inside the cycle and the lineage registry is the same store the bot claimed. Additionally the loop reloads cfg per tick through the request (kills §2.3 stale-cfg split): one load per tick feeds sync derivation, cadence, and cycle.
- **One-time carryover for already-orphaned books:** `live migrate-scope --from <old> --to <canonical> [--yes]` (plan printed by default). Under the cycle lease of the source scope: copy `live_execution` rows + merge `live_strategy` (cash seed from source row wins), register lineage, rename bot pid row + sim JSON book, then delete source rows in the same transaction after count verification. Refuses when the destination already holds fills (no silent merge of two folds), when a bot is live on either scope, or when source ≠ a scope `resolve_scope` would have minted for some historical hash (operator passes explicit `--from/--to`, so this is a stated pair, not a guess). Rollback: reverse invocation while flat swaps rows back (rows are moved, never dropped by schema).

Alternative considered (Open Decision 1): keep literal hash-in-scope grammar and add an alias table the fold unions over. Rejected as default: order-ref prefix changes on every migration, adoption must match a *set* of prefixes (weakens the exact-prefix invariant), `net_exposure` and `pf` must resolve aliases forever. Stable lineage keeps one prefix, one lease, one fold.

### 4.3 Functional decomposition

Pure (no I/O, no clock, no globals): `resolve_scope`, `intent_diff`, `plan_scope_continuity`, `manual_close_signals` (§4.4), existing `reconcile`/`divergence`/`pure_plan`, new `effective_max_age(cfg, options) -> int` (the ONE staleness rule, §2.1: bar-derived default `max(1, ⌈2·bars[0]⌉days)` unless `[live].max_age`/flag overrides — used by both entry points), `exit_code_of(report, allow_unsafe)`.
Frozen values: `CycleRequest`, `CycleOutcome`, `ScopeResolution` (tagged union via `kind: Literal["minted","continued"]` or two dataclasses), `ScopeLineage`, `FieldChange`, `ManualOp` (`CloseSymbol | FlattenScope | CancelOrderRef`).
Protocol seams **at edges only**: `LiveAdapter` (exists), `CycleLedger` (exists, extended with lineage methods), `RegistryPort` (new, in `src/live/ports.py`; `BotRegistry` implements it — kills the live→bot import), `SyncPort` (= existing `SyncFn`), `ClockPort` (one `now()` seam; today `pd.Timestamp.now` is scattered — sweep only where it crosses the cycle boundary), `PricingFn` for reconcile (new; default = today's module-level `execute_signal`, injected by pipeline).
Edge classes kept but tamed in Phase 5: `SqliteLedger`, `IbkrBroker`, `IbkrPortfolioSource`, `BotRegistry` become frozen-dataclass dep bundles + free functions; `_book`/`seed()` deleted (book already travels as a parameter on the adapter Protocol); conid cache becomes an explicit per-cycle parameter owned by the composition root, documented as the one sanctioned mutable-at-edge.

### 4.4 Trade-management operations over the same core

All manual ops build synthetic close signals and run the *identical* pipeline tail (`reconcile → execute_cohort → _persist` under lease + divergence + protection attest). No new placement path.

- `live close --scope S --symbol X [--dry-run]` and `live flatten --scope S`: pure `manual_close_signals(book, owned_ids, scope) -> tuple[LiveSignal,…]` (close every owned lot; symbol-scoped variant filters). Implemented as a `SignalSource` injected into `run_cycle` — core untouched.
- `live cancel --scope S --order-ref R`: lease-held, refuses refs not `ref_is_ours(scope, R)`, calls `adapter.cancel_order`, then records nothing locally (broker reads own open state); next cycle's report reflects it. Dry-run prints the resolved broker order id.
- `live adopt`, `live rm` remain, re-expressed over the same ledger port (adopt already is plan+apply; `rm` gains a pointer to `flatten` in its refusal text).

## 5. Types & signatures (target; `→` = returns)

```python
# src/live/scope.py
@dataclass(frozen=True) class ScopeLineage: adapter: AdapterName; config_name: str
    canonical_scope: str; instance: str; intent_hash: str; created_at: pd.Timestamp; updated_at: pd.Timestamp
@dataclass(frozen=True) class FieldChange: field: str; old: object; new: object
@dataclass(frozen=True) class Minted: scope: str; intent_hash: str
@dataclass(frozen=True) class Continued: scope: str; intent_hash: str; changed_fields: tuple[FieldChange, ...]
ScopeResolution = Minted | Continued
def intent_diff(old: Mapping[str, object], new: Mapping[str, object]) -> tuple[FieldChange, ...]          # pure
def resolve_scope(cfg: LiveConfig, adapter: AdapterName, lineage: ScopeLineage | None) -> ScopeResolution # pure
def effective_max_age(cfg: LiveConfig, options: LiveOptions) -> int                                        # pure, ONE rule

# src/live/cycle.py (new; run_once becomes a thin alias during migration)
@dataclass(frozen=True) class CycleRequest: config_path: str; options: LiveOptions
    allow_unsafe: bool; accept_intent_change: bool; sync: SyncPort | None; registry: RegistryPort | None
@dataclass(frozen=True) class CycleOutcome: exit_code: int; report: CycleReport | None; scope: str; scope_resolution: ScopeResolution
def run_live_cycle(req: CycleRequest) -> CycleOutcome        # THE core; raises typed cycle errors as today
def exit_code_of(report: CycleReport, allow_unsafe: bool) -> int
def plan_scope_continuity(lineage: ScopeLineage | None, resolution: ScopeResolution, exposed: bool,
                          removed_symbols: tuple[str, ...], accept: bool) -> Result[ScopeLineage, Refusal]  # pure

# src/live/ports.py (additions)
class RegistryPort(Protocol):
    def probe(self, scope: str) -> BotRecordView | None: ...
    def write_pid_record(self, scope: str, *, pid: int, started_at: pd.Timestamp, config_path: str) -> None: ...
    def record_exit_code(self, scope: str, *, pid: int, started_at: pd.Timestamp) -> bool: ...
    def claim(self, scope: str) -> AbstractContextManager[None]: ...

# src/live/pure.py (additions)
def manual_close_signals(book: PortfolioView, owned: frozenset[str] | None, *, symbol: str | None) -> tuple[LiveSignal, ...]  # pure
def pricing_fn(...)  # reconcile gains: pricing: PricingFn = execute_signal (module default, injected by pipeline)
```

## 6. Call graphs

Production:

```ts
live cli (cli.py:165 live_run)
  → run_live_cycle(req: CycleRequest): CycleOutcome --> live/cycle
    → load_strat_config(path: string): LiveConfig --> live/run_once
    → resolve_scope(cfg: LiveConfig, adapter: AdapterName, lineage: ScopeLineage | null): ScopeResolution --> live/scope
      → strategy_intent_payload(cfg: LiveConfig): Mapping<string, object> --> live/scope
      → intent_diff(old: Mapping, new: Mapping): FieldChange[] --> live/scope
    → plan_scope_continuity(lineage: ScopeLineage | null, res: ScopeResolution, exposed: boolean, removed: string[], accept: boolean): Result<ScopeLineage, Refusal> --> live/scope
    → _build_backend(cfg: LiveConfig, adapter: AdapterName, scope: string, ledger: LedgerPort, dry: boolean): LiveAdapter --> live/run_once
      → resolve_adapter(cfg: LiveConfig, name: AdapterName, scope: string, ledger: SqliteLedger, dry: boolean, log: Fn, client: IbkrClient | null, allowOth: boolean): LiveAdapter --> live/adapter
    → run_cycle(config: LiveConfig, adapter: LiveAdapter, ledger: CycleLedger, strategyId: string, scope: string, configPath: string, maxAgeDays: number, dryRun: boolean, signalSource: Fn): Promise<CycleReport> --> live/pipeline
      → assert_data_fresh(symbols: string[], maxAgeDays: number, now: Timestamp, dbPath: string | null): void --> live/freshness
      → read_portfolio(adapter: LiveAdapter): Promise<PortfolioSnapshot> --> live/pipeline
      → screen_signals(configPath: string, maxAgeDays: number, source: SignalSource, book: PortfolioState): LiveSignal[] --> live/pipeline
        → live_signals(configPath: string, maxAgeDays: number | null, book: PortfolioState | null): LiveSignal[] --> live/signals
      → reconcile(signals: LiveSignal[], book: PortfolioView, config: LiveConfig, owned: string[] | null, pricing: PricingFn): OrderIntent[] --> live/reconcile
      → execute_cohort(adapter: LiveAdapter, book: PortfolioState, intents: OrderIntent[], dryRun: boolean): Promise<Result<OrderResult[], FeedError>> --> live/pipeline
      → _persist(ledger: CycleLedger, adapter: LiveAdapter, scope: string, results: OrderResult[], strategyId: string, now: Timestamp): void --> live/pipeline
    → exit_code_of(report: CycleReport, allowUnsafe: boolean): number --> live/cycle
    → registry.record_exit_code(scope: string, code: number, pid: number, startedAt: Timestamp): boolean --> live/ports

bot supervisor (bot/cli.py bot_start / bot_restart)
  → start_one(registry: BotLiveness, spawner: BotSpawner, target: BotTarget, opts: LiveOptions, dryRun: boolean, botOpts: BotOptions): StartOutcome --> bot/cli
    → scope_conflict(target: BotTarget): string | null --> bot/cli
    → child_argv(configPath: string, readyFd: number | null, adapter: string, interval: number | null, maxAge: number | null, noSync: boolean, retries: number | null): string[] --> bot/spawn
  → bot_run_child(configPath: string, adapter: string | null, readyFd: number, interval: number | null, maxAge: number | null, noSync: boolean, retries: number | null): void --> bot/cli
    → resolve_scope(cfg: LiveConfig, adapter: AdapterName, lineage: ScopeLineage | null): ScopeResolution --> live/scope
    → run_loop(configPath: string, cfg: LiveConfig, scope: string, registry: BotRegistry, options: BotOptions, runCycle: RunCycleFn, sync: SyncFn, sleep: SleepFn, today: Fn, onReady: Fn | null, journal: Journal | null): number --> bot/loop
      → _tick(life: Life): number --> bot/loop
        → sync_cfg(cfg: LiveConfig, today: Date): void --> bot/sync
        → run_live_cycle(req: CycleRequest): CycleOutcome --> live/cycle
      → journal.emit(level: Level, event: string, fields: Mapping<string, string>): void --> bot/journal
      → registry.record_exit_code(scope: string, code: number, pid: number, startedAt: Timestamp): boolean --> bot/registry

manual ops (live/cli.py close / flatten / cancel)
  → manual_close_signals(book: PortfolioView, owned: string[] | null, symbol: string | null): LiveSignal[] --> live/pure
  → run_cycle(config: LiveConfig, adapter: LiveAdapter, ledger: CycleLedger, strategyId: string, scope: string, configPath: string, maxAgeDays: number, dryRun: boolean, signalSource: Fn): Promise<CycleReport> --> live/pipeline
```

Tests (representative; per-phase detail in §7):

```ts
test_scope_continuity.py
  → resolve_scope(cfg: LiveConfig, adapter: AdapterName, lineage: ScopeLineage | null): ScopeResolution --> live/scope
  → intent_diff(old: Mapping, new: Mapping): FieldChange[] --> live/scope
test_cycle_parity.py
  → run_live_cycle(req: CycleRequest): CycleOutcome --> live/cycle
    → run_cycle(...): Promise<CycleReport> --> live/pipeline
test_engine.py (existing, moved assertions only where noted)
  → run_cycle(...): Promise<CycleReport> --> live/pipeline
```

## 7. Phased migration (each phase independently reviewable & revertible)

Stays **identical** in every phase: exit codes 0/1/2/3 and `--allow-unsafe` flag-only semantics; per-scope flock lease ( incl. dry-run takes none); `live_strategy`/`live_execution` schemas and the one-fold book; `scope_tag`/bar-free order refs and exact-prefix adoption; cohort-scale settlement via `src/bt/portfolio/pure.py`; journal off trade path, log failure never changes exit code; one log file per scope; registry-row-first targeting; bot refuses start/restart on scope conflict until Phase 3 replaces the refusal with lineage resolution. Changes: scope *continuity* semantics (Phase 3), default `max_age` rule for `live run` (Phase 2, see decision 3), manual-op verbs (Phase 4). Test eligibility per AGENTS.md `src/live` rules: only invariants, exit contract, money/book, divergence, identity/scope, durability, reconcile posture. Rendering/shape/mock-wiring tests are deleted or moved, never added.

**Phase 0 — Correct drifted contracts (docs only).** Files: `AGENTS.md`, `README.md`. Rewrite invariant 4 to broker-authoritative wording (or per Decision 5), fix adapter-resolution prose, `abandon`→`rm`. No tests. Rollback: doc revert.

**Phase 1 — One scope resolver.** Files: `live/scope.py` (+`resolve_scope` pure, formula unchanged), `live/run_once.py:95`, `live/cli.py:389`, `bot/cli.py:767/783` call it; delete local mint copies. Tests: move `test_scope.py` mint assertions to public-entry parity (run_once scope == `_config_scope` == bot `load_scope` for same inputs; category 5). Characterization note: passes before/after by design — label it. Rollback: restore copies (formula identical).

**Phase 2 — One cycle request + parity guards.** Files: new `live/cycle.py`, slim `run_once.py` to alias; `live/options.py` (+`effective_max_age`); `bot/cli.py` `_run_cycle_fn` builds `CycleRequest` (no `replace(max_age)` hack), gains `--allow-oth`; `bot/loop.py` reloads cfg per tick and asserts `outcome.scope == life.scope` (mismatch → exit 1, terminal); `run_once` refuses a non-dry cycle whose scope has a live bot row (exit 1) unless `--force-with-bot` — closing §2.5; `RegistryPort` in `ports.py`, `BotRegistry` frozen dataclass implementing it; live cycle takes the port (kills live→bot import). Tests: new `test_cycle_parity.py` — same request via live-shaped and bot-shaped adapters ⇒ identical `CycleReport` intents/results/exit (categories 2,3,7); loop scope-mismatch test (`test_loop.py`); live-run-refused-while-bot-live (`test_cli.py`, category 6). Behavior change: live default `max_age` becomes bar-derived (Decision 3) — call out in changelog; explicit `[live].max_age` unchanged. Rollback: per-file revert; request type is additive.

**Phase 3 — Scope continuity + carryover. SUPERSEDED in part: no migration/table (filename scope instead, §4.2 note); guard + migrate-scope as below against the existing audit hash.** Files: migration `live_0003_scope_lineage` (additive table; **no** data migration — lineage rows created lazily on first post-upgrade cycle, canonical = scope that cycle minted, so existing books need zero re-key); `live/scope.py` (`intent_diff`, `plan_scope_continuity`); `live/ledger.py` (lineage get/upsert under existing `_write` txn); cycle guard (exposed+changed ⇒ exit 3 refusal naming diff + stranded symbols; `--accept-intent-change` flag-only); `live migrate-scope` command (`cli.py`) for pre-existing orphans. Tests: `test_scope_continuity.py` — friction-only edit keeps scope (cat 5), intent edit while flat continues same scope + audit hash advances (cat 3/5), intent edit while exposed refuses exit 3 and places nothing (cat 1/2), removed-symbol refusal, migrate-scope moves fills byte-identical counts and refuses non-empty destination (cat 6). Rollback: lineage table is additive and ignorable by old code (old code mints hash scopes and ignores the table — safe downgrade); `migrate-scope` reverse command covers data rollback while flat.

**Phase 4 — Manual ops over core.** Files: `live/pure.py` (`manual_close_signals`), `live/cli.py` (`close`, `flatten`, `cancel` commands; `rm` refusal text points at `flatten`), reuse `adapter.cancel_order`. Tests: close/flatten through `run_cycle` with injected source (cat 7), cancel refuses foreign ref (cat 1), dry-run writes nothing/takes no lease (cat 6, existing test patterns in `test_engine.py:294-429`). Rollback: delete commands; core signatures unchanged (`signal_source` param already exists).

**Phase 5 — Edge decomposition (highest risk, last).** Files: `reconcile.py` pricing injection (default unchanged); `adapters/ibkr/broker.py` → frozen dep bundle + free functions in `orders.py`/`confirm.py`/`protect.py`, delete `seed()`/`_book`, conid cache explicit per-cycle param; `portfolio_source.py` frozen dataclass + free persist fn; `ledger.py` mixins → free functions over frozen `LedgerHandle` (keep `SqliteLedger` name as alias). Tests: **characterization first** against captured gateway fixtures (`src/live/adapters/ibkr/tests/fixtures/`, respx) — placement/protection tests move verbatim and must pass before and after (labelled characterization, per AGENTS); regression adds only invariant pins (cat 1: never POST after failed working-orders read — existing fixture tests cover). Rollback: one module at a time; broker split is mechanical.

**Phase 6 — Bot ergonomics.** Files: `bot/spawn.py` (child report goes to journal fields or a sibling `.report` file, not interleaved into structured log — Decide in review; default: structured `cycle.report` summary line, full report only on `--format json` in `[live]`); `bot/plan.py` shows lineage/intent-diff state. Tests: logschema tests (existing `test_bot_logschema.py` patterns, cat 2). Rollback: revert spawn redirection.

## 8. Verification (per phase, no frameworks beyond current pytest)

Phase 1: `uv run pytest src/live/tests/test_scope.py src/bot/tests/test_bot.py -q` + assertion script: same JSON ⇒ one scope from all three former mint sites.
Phase 2: `uv run pytest src/live/tests/test_cycle_parity.py src/bot/tests/test_loop.py src/live/tests/test_cli.py -q`; manual: `ibkr live run <cfg> --adapter sim --dry-run` vs bot `--dry-run` plan show identical `max_age_days`.
Phase 3: `uv run pytest src/live/tests/test_scope_continuity.py src/live/tests/test_ledger.py -q` on temp sqlite (`IBKR_LIVE_DB_PATH`); sim end-to-end: open via cycle, edit param, cycle refuses (3), `--accept-intent-change` cycle continues same scope, book unchanged in `live pf`.
Phase 4: `uv run pytest src/live/tests/test_engine.py -q` + sim flatten drill.
Phase 5: `uv run pytest src/live/adapters/ibkr/tests -q` (fixture-backed) before/after each module move.
Every phase: `make check`.

## 9. Open decisions (recommended default each)

1. **Scope grammar:** amend to stable lineage instance (hash → audit) vs keep literal `<adapter>_<name>_<hash>` + alias union table. **Default: lineage** (§4.2; existing scope strings unchanged, no re-key for current books). — **SUPERSEDED: user chose the filename formula `<adapter>_<filename_stem>` (no lineage table, no dynamic resolution); see §4.2 note.**
2. **Intent edit while exposed:** refuse exit 3 until explicit accept (bot exits, operator restarts with flag) vs proceed-with-audit-warning. **Default: refuse-when-exposed; flat proceeds freely.**
3. **Unified `max_age` default:** bar-derived `max(1, 2×bars[0])` for both entry points vs `[live]` 5-day for both. **Default: bar-derived** (bot's current rule; live adopts it — behavior change flagged in Phase 2).
4. **Manual `live run` while its bot is live:** refuse (exit 1) vs allow interleaving. **Default: refuse** (single writer per scope; bot is the writer while resident).
5. **OPEN-state truth:** ratify broker-authoritative reads (current code; amend AGENTS invariant 4) vs resurrect durable `live_order_intent`. **Default: ratify broker-authoritative** — resurrecting reintroduces a second source of truth that `live_0002` deliberately removed; restate the invariant over working-orders reads + bar-free refs.
6. (Subsumed in §4.1, not counted:) `live run --sync` opt-in using bot's `sync_cfg`; equivalence defined given equal inputs.

## 10. YAGNI notes

No scope-alias union reads, no config-schema validation framework, no scheduler/daemon in `live`, no new ledger tables beyond lineage, no broker cancel-all, no resurrecting `live_order_intent`, no `Any`-typed seams. `SqliteLedger` class name and import paths preserved via aliases until Phase 5 review decides otherwise.

---

## Report back

Path: `docs/LIVE_BOT_REFACTOR.md` (returned inline — no write tool in this session; runtime to persist).
Summary: core cycle already shared (`run_once`→`pipeline.run_cycle`); divergence lives in seams — bot-only sync, cadence-derived `max_age` replacing live's 5d, stale bot cfg vs per-tick reload, 3 duplicated scope mints, manual-run-while-bot-live allowed, `--dry-run`/`--allow-oth`/`--allow-unsafe` surface gaps. Scope loss: intent-field edit (scope.py:83) re-mints hash → orphaned `live_strategy`/`live_execution` fold, orphaned order-ref prefix and bot registry row (bot refuses, live silently trades new scope). Proposed: one `CycleRequest`/`run_live_cycle`, pure `resolve_scope`+lineage continuity (existing scope strings unchanged), intent-diff guard while exposed, manual close/flatten/cancel over the same pipeline. 6 phases (0 docs → 5 edge decomposition) + Phase 6 ergonomics.
Open decisions: (1) lineage grammar vs alias table — default lineage; (2) exposed intent-edit refuse vs proceed — default refuse exit 3; (3) unified bar-derived `max_age` — default yes; (4) refuse manual run while bot live — default yes; (5) broker-authoritative OPEN vs resurrect `live_order_intent` — default broker-authoritative + AGENTS fix.