# LMT — design (consolidated)

Single design doc for the LMT feature; replaces the former `docs/plans/lmt/01..08` ladder. Entry limits only; no limit exits.

## 1. Design

- **Typed signal-chain primitive.** `order_type: OrderType` (the existing `src.exec.types.OrderType`: `MKT`/`LMT`/`STP`; 0 new enums) rides `TradeSignal → ScreenRow → LiveSignal → OrderIntent` beside `limit_price: float | None`. One invariant — `MKT` has no `limit_price`, `LMT` carries a finite `limit_price > 0`, `STP` is not an entry — lives in ONE predicate `entry_order_error(order_type, limit_price)` (`src/exec/types.py`), called from each chain type's `__post_init__` (illegal pairs unconstructible), from `SimExchange.submit` (`src/bt/exchange/sim.py:267`), and from the broker admission gates (`validate_order`, `_validate_intent`); no per-site `limit_price is not None` guesses. `OrderIntent.order_type` already exists (`src/live/types.py:308`).
- **One authoring knob.** The strategy writes only `OrderSpec(limit=...)` (`src/bt/strategies/types.py:230`); `_emit` (`src/bt/strategies/dsl.py:696`) derives `order_type = OrderType.LMT if spec.limit is not None else OrderType.MKT`. No second strategy-facing parameter; `TimeInForce` stays a builder property (entry `DAY`, protective `GTC`, D5) and is never on the chain.
- **One touch predicate, two evidence sources.** `match_limit(side, limit, bar: BarPrices)` is the only touch test (3 params). bt feeds a real bar `(open, high, low)`; live feeds a degenerate `(mark, mark, mark)` — live is mark-only, intra-bar piercing is unmatched live.
- **Resting ownership splits by venue.** `ibkr` places a native DAY `LMT` and rests it **at the broker** to DAY expiry; a working order carrying our pure ref is adopted, never repriced. `etoro` (MIT/IOT only — `_open_body` carries no limit/TIF field, `etoro/adapter.py:1290`) and `sim` self-manage the resting decision: each `ibkr bot --interval` pass re-reads one mark, re-tests touch, re-decides.
- **INV-4.** No durable resting row exists for an LMT (dropped by `live_0002`); the broker working-orders read is the **only** resting evidence. Resting state is never remembered locally — the next cycle re-reads and adopts.
- **Supervisor.** The existing `ibkr bot start --interval` loop is the cadence authority; no new process, stamp or lease state.

## 2. Assumptions & decisions

- **D1 — entry limits only, typed once.** `order_type: OrderType` + `limit_price: float | None` ride `TradeSignal → ScreenRow → LiveSignal → OrderIntent`; no limit exits. Legal pairs live in ONE function: `entry_order_error(order_type, limit_price)` — `MKT` ⇒ `limit_price is None`; `LMT` ⇒ finite `limit_price > 0`; `STP` ⇒ refused (protective only). It runs at construction (`__post_init__` on the four chain dataclasses) and at the broker gates (`SimExchange.submit`, `validate_order`, `_validate_intent`) via the same function. The strategy supplies only `limit`; the enum is derived, never a second knob.
- **D2 — two mechanisms, mark-only touch.** `ibkr` rests native DAY `LMT`. `etoro`/`sim` self-manage: compare one mark to limit (degenerate bar); touched → normal placement; untouched → `UNFILLED` (safe, exit 0), re-derived next pass. `sim` fills at `intent.ref_price`; eToro becomes market `open_by_units`. Intra-bar OHLC touch exists only in bt. eToro cannot send a wire limit (MIT/IOT only; `_open_body` at `etoro/adapter.py:1290` has no order-type/price field) — a touched eToro LMT is a plain market open.
- **D3 — marks.** eToro live `mid_price` from `_price_guard`; sim `intent.ref_price`. No snapshot field.
- **D4 — supervisor.** Existing `ibkr bot start --interval` (`bot/loop.py:145-161,174-224`) holds lease/journal; no new process/stamp.
- **D5 — TIF.** Entry tickets stay `DAY`. No GTC/GTD. `TimeInForce` is never carried on the chain.
- **D6 — resting rule.** Rest until touched/filled, window end (bt), or broker DAY expiry (live). No supersede, no reprice, no cancel-on-signal. Same-key fresh limit/MKT signals ignored while one rests; close/opposite signals do not cancel it.
  - **Partial fill.** Residual rests to DAY expiry and is never topped up: the next cycle's `IbkrPortfolioSource.fetch()` (`portfolio_source.py:220-255`) folds the execution, and `reconcile._plan_symbol` (`reconcile.py:166-196`) sees `cur == tgt` → HOLD.
  - **Divergence A (over-commit, unowned).** The resting LMT is excluded from the cohort scale (`orders.py:404-482`, `broker.py:467-501`) so siblings take the whole budget while the LMT can still fill: **live may over-commit the funded bound until DAY expiry.**
  - **Divergence B (fill size, unowned).** A carried bt limit that finally touches settles inside that bar's cohort and is scaled by `cohort_cash_scale` (`pure.py:319-337,340`): **bt shows a scaled limit fill where live fills whole at the broker.**
  - **Flatten/close do not cancel resting entry LMTs.** `ibkr live flatten` and `ibkr live close` are synthetic closes through the same pipeline (`cli.py:1130-1148`, source `:1104-1127`); the only cancel on that path is `_cancel_pair_before_close` for a protected lot's STP/TP children (`broker.py:669`). An operator flatten can therefore be silently undone by a later fill. **`ibkr live cancel --scope S --order-ref <scope_tag-token>`** (`cli.py:1252-1317`; broker-only via capability `cancel_by_ref`, ref checked by exact scope-tag segment) is the tool; the ref is in the broker log line (`cOID=<scope_tag-token>`, `broker.py:1218`/`:1488`) — `ibkr live pf` prints no client order ref. No code change.
  - **Opposite-side coexist (netting).** bt keeps two lots (long + short) and nets only for sizing (`net_quantity`, `pure.py:974`); IBKR holds one net position per conid, so a resting LMT filling after an opposite-side fill reduces or flips that single net.
- **D7 — safety guard (LMT + SL/TP on ibkr).** ibkr refuses a non-protective LMT entry carrying `stop_loss`/`take_profit` in `validate_order` (`orders.py:214`). That refusal is **permanent and structural** — a `limit`+levels strategy would backtest, trade on eToro/sim, and never trade on ibkr. It therefore reports the existing structural kind `_STRUCTURAL_KIND = "unfunded"` (`broker.py:152`) from the `validate_order` catch in `_prepare_leg` (`broker.py:860`): an already-unsafe outcome (`report.py:108`, `identity.py:223`) → **exit 3 every cycle**, operator-visible in the report row and the stderr unsafe note — never a safe `rejected` re-minted forever (the shape `UNFUNDED` was made unsafe for). Chosen over refusing at config/screen time (exit 1) because the combination is knowable only from the strategy's emitted signals (`limit`/`sl`/`tp` are `OrderSpec`/DSL fields, not config keys): a static config gate cannot see it, and a screen-time gate would be a new pre-flight pass in the cycle. eToro/sim may carry levels because fill is synchronous after touch.
- **D8 — no new concepts.** No new type/enum/module/table/migration/CLI/config key/metric row/capability field. The order-type vocabulary is the existing `src.exec.types.OrderType` (bt already imports `src.exec.types` at `src/bt/state/types.py:23`; live at `src/live/types.py:52` — no new dependency direction). The entry-price invariant is one predicate `entry_order_error`, plus the existing `unfunded` kind, the adoption ordering and the verified existing helpers (`cancel_order` `broker.py:784`, `_cancel_legs` `adapters/ibkr/protect.py:243`, `_price_sanity` MKT-only `etoro/adapter.py:1075`) reused as-is.
- **D9 — eToro LMT price guard assumption.** `_price_sanity` is skipped for touched LMT; touched becomes market open with possible worse fill (q1). Failed rates/mid read still refuses.

## 3. Types & fields (8 added fields; 0 new types / 0 new enums)

```python
# src/exec/types.py — ONE entry-price invariant (not a new type/enum)
def entry_order_error(order_type: OrderType, limit_price: float | None) -> str | None:
    # None iff legal: MKT => limit_price is None; LMT => finite > 0; else reason (STP refused)

# src/bt/state/types.py:167 — TradeSignal (add OrderType to the src.exec.types import block :23)
order_type: OrderType = OrderType.MKT
limit_price: float | None = None
# src/bt/screen/run_strategy.py:50 — ScreenRow
order_type: OrderType = OrderType.MKT
limit_price: float | None = None
# src/live/types.py:260 — LiveSignal
order_type: OrderType = OrderType.MKT
limit_price: float | None = None
# src/live/types.py:289 — OrderIntent (order_type ALREADY exists at :308)
limit_price: float | None = None
# src/bt/strategies/types.py:230 — OrderSpec (the ONE authoring knob)
limit: float | None = None
```

On each of the four chain dataclasses, ONE `__post_init__` delegates to the same predicate:
`err = entry_order_error(self.order_type, self.limit_price); if err is not None: raise ValueError(err)`.

Flat, not a nested `EntryOrder` value object: all four chain dataclasses are flat, forwarding is field-by-field (`_row_from_posture`, `_to_live_signal`, `_open_intent`) and `_signal_json` enumerates scalar keys; a nested type would add a type + JSON expansion for no extra safety over the single predicate. **JSON surface:** `_signal_json` (`run_strategy.py:616`) and `ScreenSignalJson` (`:521`) are UNCHANGED — neither `order_type` nor `limit_price` is a screen JSON key; no new JSON surface (`render_screen_json` at `:557` emits the same keys).

## 4. New + edited signatures (file:line)

New (3 functions):

```python
# src/exec/types.py
def entry_order_error(order_type: OrderType, limit_price: float | None) -> str | None:
    """None iff legal entry price spec: MKT => limit_price None; LMT => finite > 0;
    STP / other => reason string (STP is protective only). The ONE rule."""

# src/exec/matching.py
def match_limit(side: OrderSide, limit: float, bar: BarPrices) -> float | None:
    """Touch + base price for ONE bar (BarPrices: open_/high/low).
    BUY: bar.low <= limit -> min(limit, bar.open_); SELL: bar.high >= limit ->
    max(limit, bar.open_); else None. Caller proved finite limit > 0 (entry_order_error)."""

# src/live/pure.py
def limit_unfilled(intent: OrderIntent, mark: float) -> OrderResult | None:
    """None unless non-protective LMT entry not touched at single *mark*:
    match_limit(BUY/SELL, intent.limit_price, BarPrices(mark, mark, mark)).
    Untouched -> OrderResult(intent=intent, fill=None, ok=False,
    outcome=OrderOutcome.UNFILLED, error_kind="unfilled", filled_qty=0.0, message=...)."""
```

Edited signatures (enum-typed reads; bodies noted):

```python
# src/exec/matching.py:29
def match_price(order: OrderRequest, bar: BarPrices) -> float | None
    # LMT branch: limit_price is None -> None (existing guard kept); else match_limit(order.side, limit, bar)

# src/bt/strategies/types.py:230 — OrderSpec + limit field (one authoring knob)
# src/bt/strategies/dsl.py:696 (long :560 / short :591 signatures unchanged)
def _emit(self, action: ActionType, sym: str, spec: OrderSpec) -> None
    # order_type = LMT iff spec.limit is not None else MKT; TradeSignal(..., order_type=order_type,
    # limit_price=spec.limit) -> __post_init__ validates (NaN / <= 0 refused at emit)

# src/bt/engine/backtest.py:707
def _apply_fill_timing(signals: tuple[TradeSignal, ...], fill_next_bar: bool) -> tuple[TradeSignal, ...]
    # LMT signal: fill_at_next_open forced True (rests pending); others unchanged

# src/bt/engine/backtest.py:535
def _execute_cohort(batch: _CohortBatch, runtime: _EngineRuntime) -> tuple[BacktestState, tuple[FillRejection, ...], tuple[ScaleRecord, ...]]
    # long/short signal.order_type is OrderType.LMT: limit = signal.limit_price (invariant -> not None)
    # base = match_limit(side, limit, BarPrices(open_=candle.open, high=candle.high, low=candle.low))
    # base is None -> untouched: no execute_signal, symbol NOT drained (signal stays pending)
    # base -> replace(signal, price=base, fill_at_next_open=False); execute_signal fills at base + friction

# src/bt/screen/run_strategy.py:428
def _row_from_posture(sym: str, rp: ResolvedPosture, own: pd.Timestamp) -> ScreenRow
    # forwards s.order_type / s.limit_price; _signal_json (:616) UNCHANGED (no new key)

# src/bt/exchange/sim.py:267
def submit(self, order: OrderRequest) -> OrderAck
    # single guard: entry_order_error(order.order_type, order.limit_price) is not None -> self._reject

# src/live/signals.py:233 (_repair_signal :137 constructs LiveSignal directly, same forwarding)
def _to_live_signal(row: ScreenRow, action: SignalAction, price: float) -> LiveSignal
    # forwards row.order_type / row.limit_price

# src/live/reconcile.py:307
def _open_intent(spec: _OpenSpec, portfolio: PortfolioView, config: LiveConfig) -> OrderIntent
    # forwards sig.order_type / sig.limit_price; _close_intents (:281) unchanged (MKT, no limit)

# src/live/pure.py:109
def intent_to_signal(intent: OrderIntent, ts: pd.Timestamp, portfolio: PortfolioView | None = None) -> TradeSignal
    # unchanged: same-price MKT probe at ref_price; limit_unfilled already decided touch (no second test)

# src/live/adapters/ibkr/orders.py:214
def validate_order(intent: OrderIntent) -> None
    # protective -> _validate_protective (:248) unchanged
    # entry -> entry_order_error(intent.order_type, intent.limit_price) non-None -> OrderMappingError
    # non-protective LMT entry with stop_loss or take_profit -> UnsupportedOrderType [D7]
    # MKT unchanged; order_quantity unchanged
# src/live/adapters/ibkr/orders.py:293
def build_ticket(intent: OrderIntent, spec: TicketSpec) -> Ticket
    # non-protective LMT entry: body["price"] = round_to_tick(intent.limit_price);
    # body["orderType"] = intent.order_type.value; tif stays DAY entry / GTC child (existing)

# src/live/adapters/ibkr/broker.py — existing LMT edits, typed reads only
_place(intent: OrderIntent, route: _Route) -> Result[OrderResult, FeedError]     # :451; adopt before _pre_guard
place_cohort(intents: tuple[OrderIntent, ...], book: PortfolioView | None = None) -> Result[tuple[OrderResult, ...], FeedError]  # :518; working LMTs excluded from scale
_prepare_leg(intent: OrderIntent, book: PortfolioView | None = None) -> Result[_ResolvedLeg, FeedError]  # :860; LMT+levels refusal -> _STRUCTURAL_KIND (:152) [D7]
_working_index(self) -> Result[dict[str, WorkingOrder], FeedError]  # :955
_pre_guard(self, intent: OrderIntent, leg: _ResolvedLeg, route: _Route) -> FeedError | None  # :970
_open_cash_guard(self, intent: OrderIntent, qty: float) -> FeedError | None  # :1148; price = limit_price when LMT else ref_price; same tolerance
_guard_lost_predecessor(self, intent: OrderIntent, key: IntentKey) -> Result[OrderResult, FeedError] | None  # :1193
_adopt(self, intent: OrderIntent, leg: _ResolvedLeg, found: WorkingOrder) -> Result[OrderResult, FeedError]  # :1247
_submit_new(self, account: str, intent: OrderIntent, leg: _ResolvedLeg) -> Result[OrderResult, FeedError]  # :1271

# src/live/adapters/etoro/adapter.py
def _validate_intent(intent: OrderIntent) -> str | None  # :1273; protective refused; entry legal iff entry_order_error(...) is None
async def _price_guard(self, intent: OrderIntent, instrument_id: str) -> tuple[str | None, float | None]  # :1729; one rates GET; failure/no mid -> (reason, None); MKT -> (_price_sanity(...), mid); LMT -> (None, mid) [D9]
async def place_cohort(self, book: PortfolioState, intents: tuple[OrderIntent, ...]) -> Result[tuple[OrderResult, ...], FeedError]  # :1635; LMT pre-pass before _vet_intents/_scale_opens: resolve -> _price_guard -> limit_unfilled(intent, mid); UNFILLED/refused row excluded; touched caches mid (no second rates GET)
async def _prepare_open(self, intent: OrderIntent, guard: _CohortGuard) -> OrderResult | _SettleRequest  # :1765; signature unchanged
async def _submit_open(self, request: _SettleRequest) -> OrderResult | _SettleRequest  # :1802
def _open_body(intent: OrderIntent, instrument_id: int, qty: float) -> dict[str, object]  # :1290 UNCHANGED: no order_type/price field

# src/live/adapters/sim/adapter.py:198
async def place_cohort(self, book: PortfolioState, intents: tuple[OrderIntent, ...]) -> Result[tuple[OrderResult, ...], FeedError]
    # entries: LMT -> limit_unfilled(intent, intent.ref_price); untouched -> UNFILLED row,
    # not passed to sim_place_cohort (:233); touched -> existing sim_place_cohort; write-back
    # /_place_protection (:264) skip non-ok/fill-None rows
```

## 5. Call graph (changed / enum-bearing edges only; full signatures)

Production — backtest:

```ts
run_backtest(...): tuple[BacktestResults, BacktestState] --> src/bt/engine/backtest.py:218
  → _generate_signals(request: _SignalInput, runtime: _EngineRuntime): BacktestState --> src/bt/engine/backtest.py:750
    → _apply_fill_timing(signals: tuple[TradeSignal, ...], fill_next_bar: bool): tuple[TradeSignal, ...] --> src/bt/engine/backtest.py:707
      → TradeSignal.__post_init__(self): None --> src/bt/state/types.py:167
        → entry_order_error(order_type: OrderType, limit_price: float | None): str | None --> src/exec/types.py
  → _execute_cohort(batch: _CohortBatch, runtime: _EngineRuntime): tuple[BacktestState, tuple[FillRejection, ...], tuple[ScaleRecord, ...]] --> src/bt/engine/backtest.py:535
    → match_limit(side: OrderSide, limit: float, bar: BarPrices): float | None --> src/exec/matching.py
      → match_price(order: OrderRequest, bar: BarPrices): float | None --> src/exec/matching.py:29

Ctx.long(self, sym: str, spec: OrderSpec = _DEFAULT_ORDER): None --> src/bt/strategies/dsl.py:560
Ctx.short(self, sym: str, spec: OrderSpec = _DEFAULT_ORDER): None --> src/bt/strategies/dsl.py:591
  → _emit(self, action: ActionType, sym: str, spec: OrderSpec): None --> src/bt/strategies/dsl.py:696
    → OrderSpec(limit: float | None = None) --> src/bt/strategies/types.py:230
    → TradeSignal.__post_init__(self) --> src/bt/state/types.py:167
      → entry_order_error(order_type: OrderType, limit_price: float | None): str | None --> src/exec/types.py
```

Production — live:

```ts
live_signals(config_path: str, max_age_days: int | None = None, *, book: PortfolioState | None = None): tuple[LiveSignal, ...] --> src/live/signals.py:68
  → project_signals(projection: ScreenProjection): tuple[LiveSignal, ...] --> src/live/signals.py:112
    → _to_live_signal(row: ScreenRow, action: SignalAction, price: float): LiveSignal --> src/live/signals.py:233
      → LiveSignal.__post_init__(self) --> src/live/types.py:260
        → entry_order_error(order_type: OrderType, limit_price: float | None): str | None --> src/exec/types.py
    → _repair_signal(row: ScreenRow, projection: ScreenProjection): LiveSignal | None --> src/live/signals.py:137
      → LiveSignal.__post_init__(self) --> src/live/types.py:260

screen → _row_from_posture(sym: str, rp: ResolvedPosture, own: pd.Timestamp): ScreenRow --> src/bt/screen/run_strategy.py:428
  → ScreenRow.__post_init__(self) --> src/bt/screen/run_strategy.py:50
    → entry_order_error(order_type: OrderType, limit_price: float | None): str | None --> src/exec/types.py

pipeline.diff_intents(request: ReconcileInputs): tuple[OrderIntent, ...] --> src/live/pipeline.py:245
  → reconcile(request: ReconcileInputs): tuple[OrderIntent, ...] --> src/live/reconcile.py:139
    → _open_intent(spec: _OpenSpec, portfolio: PortfolioView, config: LiveConfig): OrderIntent --> src/live/reconcile.py:307
      → OrderIntent.__post_init__(self) --> src/live/types.py:289
        → entry_order_error(order_type: OrderType, limit_price: float | None): str | None --> src/exec/types.py
```

Adapter edges:

```ts
src/bt/exchange/sim.py
  SimExchange.submit(self, order: OrderRequest): OrderAck --> src/bt/exchange/sim.py:267
    → entry_order_error(order_type: OrderType, limit_price: float | None): str | None --> src/exec/types.py

ibkr:
  place_cohort(intents: tuple[OrderIntent, ...], book: PortfolioView | None = None): Result[tuple[OrderResult, ...], FeedError] --> broker.py:518
    → _place(intent: OrderIntent, route: _Route): Result[OrderResult, FeedError] --> broker.py:451
      → _prepare_leg(intent: OrderIntent, book: PortfolioView | None = None): Result[_ResolvedLeg, FeedError] --> broker.py:860
        → validate_order(intent: OrderIntent): None --> orders.py:214
          → entry_order_error(order_type: OrderType, limit_price: float | None): str | None --> src/exec/types.py
      → _working_index(self): Result[dict[str, WorkingOrder], FeedError] --> broker.py:955
      → _adopt(self, intent: OrderIntent, leg: _ResolvedLeg, found: WorkingOrder): Result[OrderResult, FeedError] --> broker.py:1247
      → _pre_guard(self, intent: OrderIntent, leg: _ResolvedLeg, route: _Route): FeedError | None --> broker.py:970
        → _open_cash_guard(self, intent: OrderIntent, qty: float): FeedError | None --> broker.py:1148
      → _guard_lost_predecessor(self, intent: OrderIntent, key: IntentKey): Result[OrderResult, FeedError] | None --> broker.py:1193
      → _submit_new(self, account: str, intent: OrderIntent, leg: _ResolvedLeg): Result[OrderResult, FeedError] --> broker.py:1271
        → build_ticket(intent: OrderIntent, spec: TicketSpec): Ticket --> orders.py:293

etoro:
  place_cohort(self, book: PortfolioState, intents: tuple[OrderIntent, ...]): Result[tuple[OrderResult, ...], FeedError] --> etoro/adapter.py:1635
    → _validate_intent(intent: OrderIntent): str | None --> etoro/adapter.py:1273
      → entry_order_error(order_type: OrderType, limit_price: float | None): str | None --> src/exec/types.py
    → _price_guard(self, intent: OrderIntent, instrument_id: str): tuple[str | None, float | None] --> etoro/adapter.py:1729
    → limit_unfilled(intent: OrderIntent, mark: float): OrderResult | None --> src/live/pure.py
      → match_limit(side: OrderSide, limit: float, bar: BarPrices): float | None --> src/exec/matching.py
    → _prepare_open(self, intent: OrderIntent, guard: _CohortGuard): OrderResult | _SettleRequest --> etoro/adapter.py:1765
      → _open_body(intent: OrderIntent, instrument_id: int, qty: float): dict[str, object] --> etoro/adapter.py:1290
    → _submit_open(self, request: _SettleRequest): OrderResult | _SettleRequest --> etoro/adapter.py:1802

sim:
  place_cohort(self, book: PortfolioState, intents: tuple[OrderIntent, ...]): Result[tuple[OrderResult, ...], FeedError] --> sim/adapter.py:198
    → limit_unfilled(intent: OrderIntent, mark: float): OrderResult | None --> src/live/pure.py
      → match_limit(side: OrderSide, limit: float, bar: BarPrices): float | None --> src/exec/matching.py
    → sim_place_cohort(portfolio: PortfolioState, intents: tuple[OrderIntent, ...], cohort: SimCohort): tuple[PortfolioState, tuple[OrderResult, ...]] --> src/live/pure.py:233
```

Tests:

```ts
src/exec/tests/test_matching.py → match_limit(side: OrderSide, limit: float, bar: BarPrices): float | None; match_price(order: OrderRequest, bar: BarPrices): float | None; entry_order_error(order_type: OrderType, limit_price: float | None): str | None
src/bt/engine/tests/test_backtest.py → run_backtest(...): tuple[BacktestResults, BacktestState]
src/live/adapters/ibkr/tests/test_orders.py → validate_order(intent: OrderIntent): None; build_ticket(intent: OrderIntent, spec: TicketSpec): Ticket
src/live/adapters/ibkr/tests/test_ibkr_broker_guards.py → validate_order(intent: OrderIntent): None; IbkrBroker.place(intent: OrderIntent, book: PortfolioView | None = None): Result[OrderResult, FeedError]
src/live/adapters/ibkr/tests/test_ibkr_broker_adopt.py → IbkrBroker.place(intent: OrderIntent, book: PortfolioView | None = None): Result[OrderResult, FeedError]
src/live/adapters/etoro/tests/test_etoro_placement.py → place_cohort(book: PortfolioState, intents: tuple[OrderIntent, ...]): Result[tuple[OrderResult, ...], FeedError]
src/live/adapters/sim/tests/test_sim.py → place_cohort(book: PortfolioState, intents: tuple[OrderIntent, ...]): Result[tuple[OrderResult, ...], FeedError]
src/live/tests/test_pure_plan.py → limit_unfilled(intent: OrderIntent, mark: float): OrderResult | None
```

## 6. Residuals (accepted, no code change)

1. **INV-4 — no durable resting row.** There is no `live_order_intent` row for an LMT (dropped by `live_0002`); the broker working-orders read is the **only** resting evidence, and the fold path persists no placement results (`records_results` False for `fold`, `book.py:183-186`). Resting state is never remembered locally: the next cycle re-reads and adopts.
2. **`_guard_lost_predecessor` (`broker.py:1193`) alarms until the fold lands.** A same-key re-emit that finds the LMT already filled in `/trades` but whose fold has not landed reports `unresolved` → exit 3. Safe (never re-mints) and recurring while the fold lags; IBKR cOID dedupe on the bar-free `scope_tag-token` ref is the backstop if the guard is raced.
3. **`place_cohort`'s upfront failed read is one bare `Err`.** A failed `_working_index()` returns a cohort-level `Err` instead of per-intent errors, so per-lot `UNPROTECTED` granularity is lost versus today's per-intent `Err`. Accepted: zero POSTs, no lot was submitted, and it matches the eToro cohort shape.
4. **Flat pair, not a tagged union.** `order_type` + `limit_price` are guarded at construction, but a type checker still sees `limit_price: float | None` after narrowing on `order_type is OrderType.LMT`; readers narrow via the invariant (one `entry_order_error` call or `assert limit is not None`). Accepted to keep the chain flat and the screen JSON unchanged; a tagged union would add types + JSON expansion for the same single gate.

## 7. Verification

1. `match_limit` + `entry_order_error` tables (`src/exec/tests/test_matching.py`): `match_limit` exact touch, gap-through `min/max(limit,open)`, untouched `None`, degenerate `(mark,mark,mark)` bar; `match_price:29` returns `None` for `limit_price is None` and delegates to `match_limit` otherwise; `entry_order_error` table: `(MKT, None)`→None, `(MKT, 1.0)`→reason, `(LMT, None)`→reason, `(LMT, 0.0)`/`(LMT, inf)`/`(LMT, nan)`→reason, `(LMT, 10.0)`→None, `(STP, 1.0)`→reason.
2. Backtest: limit signal fills next-open via `match_limit` (not `open`, not `signal.price`); `FillEvent.signal.price == base`, `.fill_at_next_open is False`; untouched stays pending, later touch fills; `fill_next_bar=false` still forces next-open; fresh same-key signal ignored while resting; close/opposite co-exist; `_finalize` clears. **Regression:** MKT-only parity unchanged.
3. `limit_unfilled` in **`src/live/tests/test_pure_plan.py`**: mark-touch returns `None`; non-touch returns `UNFILLED` with `error_kind="unfilled"`, `ok=False`, `filled_qty=0.0`; MKT/protective returns `None`; degenerate bar equals `match_limit(mark,mark,mark)`.
4. ibkr: (a) failed working-orders read → `Err`, zero POST; (b) accepted submit id for LMT → `PENDING` immediately, no wait/status poll, zero second POST; (c) working LMT → `ADOPTED`, no wait/POST, no `build_ticket`; (d) **ordering:** a working LMT whose pure ref matches is `ADOPTED` even when `_open_cash_guard` would refuse it (a sibling consumed the bound) — ADOPTED, zero POST, exit 0; (e) an adopted LMT whose config carries SL/TP is caught as `unfunded` — same `validate_order` refusal, no exception — the cycle exits 3 while the working order stays untouched; (f) bare LMT ticket has `orderType="LMT"`, `price=limit`, `tif="DAY"`, pure-ref cOID — `validate_order` admits the legal `(LMT, limit)` pair; (g) **LMT+SL/TP entry reports `unfunded` (not `rejected`)** with the refusal message, and the cycle exits 3; (h) `_open_cash_guard` uses limit notional; (i) working LMT excluded from cohort scale (siblings not shrunk/dropped). **Characterisation:** existing MKT refusal/path tests unchanged, labelled.
5. eToro: valid LMT entry admitted (`_validate_intent` calls `entry_order_error`); untouched (mid > buy limit / mid < sell limit) → `UNFILLED`, zero POST, not in `_scale_opens`; touched → one plain `open_by_units` with inline SL/TP and the **absence** of any `orderType`/`price`/limit field in the sent body; failed rates/mid refuses blind; `_scale_opens` sees a touched LMT as a market open.
6. sim: non-touch LMT → `UNFILLED` row, no JSON store write, no protection; touched LMT fills at `intent.ref_price` and writes/protects as today; `--dry-run` writes nothing, takes no lease.
7. Outcomes/**exit codes**: drive a cycle (CLI harness, `test_cli.py` style) with one `UNFILLED`, one `PENDING` and one `ADOPTED` result and assert the cycle **exit code is 0** with no unsafe note; the existing unsafe-outcome tests still exit 3; `--allow-unsafe` unchanged. No assertion on `_UNSAFE_OUTCOMES` membership (shape assertion, AGENTS-ineligible).
8. **CHARACTERISATION** — supervisor/lease behaviour is unchanged: `derive_cadence(bar="1m", *, interval=60, max_age=None).interval_s == 60` (`bot/loop.py:145-161`); `file_lease` is per-scope (`lease.py:48`), wired via `ledger.cycle_lease` (`pipeline.py:398`).
9. Fixture-backed adopted-LMT test (`test_ibkr_broker_adopt.py`): load `gateway_working_orders.json` row 0 (`orderType="Limit"`, `price`, `side="BUY"`), pass a LMT entry intent with the same pure ref; assert `ADOPTED`, zero POST, zero status calls; assert `_working_index` includes it and `place_cohort` excludes it from scale.
10. Update LMT-refusal tests (`test_orders.py`, `test_ibkr_broker_guards.py`, `test_etoro_placement.py`): mark the old ones characterisation of refused paths; add admission tests, including the `unfunded`-kind assertion of 4(g). Label all changed/new tests.
11. Docs (non-code): `AGENTS.md` § Live trading invariants — the `:370` restatement reads: ibkr LMT entries rest native DAY `LMT`; eToro/sim self-manage mark-only and **never send a wire limit (no MIT/IOT mapping)**; flatten/close do **not** cancel resting entry LMTs — `ibkr live cancel` (broker-only, exact scope-tag ref) is the tool; and add to INV-4: no durable resting row exists, so the broker working-orders read is the only resting evidence (`records_results` False for `fold`, `book.py:183-186`). `docs/etoro-adapter-spec.md` LMT/touch passages restated (touch-gated market open, mark-only). Plan-ladder docs removed; `AGENTS.md`/spec references point to this design.
12. **Enum invariant (one predicate, unconstructible illegal states).** `TestMatching` table above; `TradeSignal` / `ScreenRow` / `LiveSignal` / `OrderIntent` constructed with `(MKT, 1.0)` or `(LMT, None)` raise `ValueError` (one `__post_init__` each, same `entry_order_error`); `SimExchange.submit(OrderRequest(symbol, side, qty, order_type=LMT, order_ref, limit_price=None))` → `OrderAck(accepted=False, reason=RejectReason.INVALID)` and `(MKT, 1.0)` likewise; `_emit` with `OrderSpec(limit=None)` → `TradeSignal.order_type is MKT`/`limit_price is None`, `OrderSpec(limit=10.0)` → `LMT`/`10.0`, `OrderSpec(limit=nan)` → `ValueError`; `_signal_json` dict key set unchanged (no `order_type`/`limit_price`).

## 8. YAGNI

Not built: limit exits, eToro resting wire limits/MIT/IOT mapping, reprice rule, automatic stale-entry cancel, a flatten-time cancel of resting LMTs, native sim resting in `SimBook.orders`, GTC/GTD, a new order-type enum or nested `EntryOrder`/`OrderSpec` value object on the chain, `TimeInForce` on the chain, new supervisor/stamp/table/migration, `PortfolioSnapshot.marks`, `Unfilled` metric/counter row, capability field, new CLI command/flag/config key, per-signal cancel path, a config/screen-time pre-flight gate for LMT+levels, a screen JSON `order_type`/`limit_price` key.

## 9. COUNT

- **New fields:** 8 — `TradeSignal.order_type`, `TradeSignal.limit_price`, `ScreenRow.order_type`, `ScreenRow.limit_price`, `LiveSignal.order_type`, `LiveSignal.limit_price`, `OrderIntent.limit_price` (`OrderIntent.order_type` pre-exists at `src/live/types.py:308`), `OrderSpec.limit`
- **New functions:** 3 — `entry_order_error` (`src/exec/types.py`, one invariant predicate), `match_limit`, `limit_unfilled` (the 4 chain `__post_init__` guards are one-line delegations to `entry_order_error`, not separate rules; adoption ordering reuses the existing `_place`; the LMT+levels guard reuses the existing kind at the existing catch)
- **New types / enums / modules / tables / migrations:** 0 / 0 / 0 / 0 / 0 (reuses `src.exec.types.OrderType`; `TimeInForce` not carried)
- **New CLI commands / flags / config keys / metric rows:** 0 / 0 / 0 / 0
- **New supervisor processes / files / lease state:** 0 / 0 / 0
- **New concepts:** 2 primitives — the typed entry pair (`order_type` + `limit_price`, one invariant) on the existing signal chain; one shared touch predicate with two evidence sources (bt OHLC bar vs live single mark).

## 10. OPERATOR DECISIONS (assumed defaults)

1. **q1 — eToro touched LMT becomes market `open_by_units`: accept worse-than-limit fill?** *Assumed/default: yes, accept* (`_price_sanity` is skipped for LMT, D9). Recommended: accept. If a cap is wanted: refuse eToro LMT entries outright (in `_validate_intent`: refuse `intent.order_type is OrderType.LMT`, `etoro/adapter.py:1273`), or additionally run `_price_sanity` for LMT in `_price_guard` (drop the MKT-only condition).
2. **q2 — ibkr resting LMT after a flat-book config edit?** *Assumed/default: keep the working order and its old limit/levels to DAY expiry; no cancel path; `_adopt` adopts without reprice.* Recommended. If cancel is wanted: in `_place` before `_adopt`, when `found.order_type` is LMT and `found.level != intent.limit_price`, call existing `self.cancel_order(found.order_id)` (`broker.py:784`) and report `PENDING` for the next cycle.
3. **q3 — partial fill of a resting ibkr LMT?** *Assumed/default: confirm yes* — residual rests to DAY expiry, never topped up; `reconcile` HOLDs; next cycle's fetch folds the execution. If rejected: add cancel-of-residual in `_place`/`_cancel_pair_before_close` using existing `_cancel_legs` (`adapters/ibkr/protect.py:243`).
4. **03 Q1 — ibkr native LMT carrying SL/TP.** *Assumed/default: refuse in `validate_order`* (LMT entry with levels → `UnsupportedOrderType`, reported `unfunded`/exit 3 per D7 so it is never silent); recommended because an async fill cannot attach the bracket in the confirming cycle. Other: allow the entry and add a repair/attach pass after fill (new cycle work; not in this count).
5. **03 Q2 — backtest resting rule.** *Assumed/default: carry over until filled/window end with no supersede* (mirrors live adopt/no-reprice). Other: DAY-scoped drop after the fill bar (new engine expiry rule; understates live fills).
