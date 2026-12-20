# LMT — design (consolidated)

Single design doc for the LMT feature; replaces the former `docs/plans/lmt/01..08` ladder. Entry limits only; no limit exits.

## 1. Design

- **Signal-chain primitive.** One optional `limit_price: float | None` rides `TradeSignal → ScreenRow → LiveSignal → OrderIntent`. Nothing else on the wire: no order-type enum, no TIF field, no new type.
- **One touch predicate, two evidence sources.** `match_limit(side, limit, *, open_, high, low)` is the only touch test. bt feeds a real bar `(open, high, low)`; live feeds a degenerate `(mark, mark, mark)` — live is mark-only, intra-bar piercing is unmatched live.
- **Resting ownership splits by venue.** `ibkr` places a native DAY `LMT` and rests it **at the broker** to DAY expiry; a working order carrying our pure ref is adopted, never repriced. `etoro` (MIT/IOT only — `_open_body` carries no limit/TIF field) and `sim` self-manage the resting decision: each `ibkr bot --interval` pass re-reads one mark, re-tests touch, re-decides.
- **INV-4.** No durable resting row exists for an LMT (dropped by `live_0002`); the broker working-orders read is the **only** resting evidence. Resting state is never remembered locally — the next cycle re-reads and adopts.
- **Supervisor.** The existing `ibkr bot start --interval` loop is the cadence authority; no new process, stamp or lease state.

## 2. Assumptions & decisions

- **D1 — entry limits only.** `limit_price` rides `TradeSignal → ScreenRow → LiveSignal → OrderIntent`; no limit exits.
- **D2 — two mechanisms, mark-only touch.** `ibkr` rests native DAY `LMT`. `etoro`/`sim` self-manage: compare one mark to limit (degenerate bar); touched → normal placement; untouched → `UNFILLED` (safe, exit 0), re-derived next pass. `sim` fills at `intent.ref_price`; eToro becomes market `open_by_units`. Intra-bar OHLC touch exists only in bt. eToro cannot send a wire limit (MIT/IOT only; `_open_body` at `etoro/adapter.py:1178-1192` has no order-type/price field) — a touched eToro LMT is a plain market open.
- **D3 — marks.** eToro live `mid_price` from `_price_guard`; sim `intent.ref_price`. No snapshot field.
- **D4 — supervisor.** Existing `ibkr bot start --interval` (`bot/loop.py:145-161,174-224`) holds lease/journal; no new process/stamp.
- **D5 — TIF.** Entry tickets stay `DAY`. No GTC/GTD.
- **D6 — resting rule.** Rest until touched/filled, window end (bt), or broker DAY expiry (live). No supersede, no reprice, no cancel-on-signal. Same-key fresh limit/MKT signals ignored while one rests; close/opposite signals do not cancel it.
  - **Partial fill.** Residual rests to DAY expiry and is never topped up: the next cycle's `IbkrPortfolioSource.fetch()` (`portfolio_source.py:220-255`) folds the execution, and `reconcile._plan_symbol` (`reconcile.py:166-196`) sees `cur == tgt` → HOLD.
  - **Divergence A (over-commit, unowned).** The resting LMT is excluded from the cohort scale (`orders.py:404-482`, `broker.py:467-501`) so siblings take the whole budget while the LMT can still fill: **live may over-commit the funded bound until DAY expiry.**
  - **Divergence B (fill size, unowned).** A carried bt limit that finally touches settles inside that bar's cohort and is scaled by `cohort_cash_scale` (`pure.py:319-337,340`): **bt shows a scaled limit fill where live fills whole at the broker.**
  - **Flatten/close do not cancel resting entry LMTs.** `ibkr live flatten` and `ibkr live close` are synthetic closes through the same pipeline (`cli.py:1130-1148`, source `:1104-1127`); the only cancel on that path is `_cancel_pair_before_close` for a protected lot's STP/TP children (`broker.py:669`). An operator flatten can therefore be silently undone by a later fill. **`ibkr live cancel --scope S --order-ref <scope_tag-token>`** (`cli.py:1252-1317`; broker-only via capability `cancel_by_ref`, ref checked by exact scope-tag segment) is the tool; the ref is in the broker log line (`cOID=<scope_tag-token>`, `broker.py:1218`/`:1488`) — `ibkr live pf` prints no client order ref. No code change.
  - **Opposite-side coexist (netting).** bt keeps two lots (long + short) and nets only for sizing (`net_quantity`, `pure.py:974`); IBKR holds one net position per conid, so a resting LMT filling after an opposite-side fill reduces or flips that single net.
- **D7 — safety guard (LMT + SL/TP on ibkr).** ibkr refuses a non-protective LMT entry carrying `stop_loss`/`take_profit` in `validate_order` (`orders.py:169-180`). That refusal is **permanent and structural** — a `limit`+levels strategy would backtest, trade on eToro/sim, and never trade on ibkr. It therefore reports the existing structural kind `_STRUCTURAL_KIND = "unfunded"` (`broker.py:140`) at the existing catch (`broker.py:802-804`): an already-unsafe outcome (`report.py:102-109`) → **exit 3 every cycle**, operator-visible in the report row and the stderr unsafe note — never a safe `rejected` re-minted forever (the shape `UNFUNDED` was made unsafe for, `identity.py:151-155`). Chosen over refusing at config/screen time (exit 1) because the combination is knowable only from the strategy's emitted signals (`limit`/`sl`/`tp` are DSL calls, not config keys): a static config gate cannot see it, and a screen-time gate would be a new pre-flight pass in the cycle. eToro/sim may carry levels because fill is synchronous after touch.
- **D8 — no new concepts.** No type/enum/module/table/migration/CLI/config key/metric row/capability field. The `unfunded` kind, the adoption ordering and the verified existing helpers (`cancel_order:716`, `_cancel_legs` at `protect.py:244`, `_price_sanity` MKT-only at `etoro/adapter.py:978-1015`) are reused as-is.
- **D9 — eToro LMT price guard assumption.** `_price_sanity` is skipped for touched LMT; touched becomes market open with possible worse fill (q1). Failed rates/mid read still refuses.

## 3. Types & fields (4 added fields; 0 new types)

```python
# src/bt/state/types.py:167 — TradeSignal
limit_price: float | None = None
# src/bt/screen/run_strategy.py:48 — ScreenRow
limit_price: float | None = None
# src/live/types.py:241 — LiveSignal
limit_price: float | None = None
# src/live/types.py:270 — OrderIntent
limit_price: float | None = None
```

## 4. New + edited signatures (file:line)

```python
# src/exec/matching.py
def match_limit(
    side: OrderSide, limit: float, *, open_: float, high: float, low: float
) -> float | None:
    """Base fill when touched: BUY low<=limit -> min(limit,open_);
    SELL high>=limit -> max(limit,open_); else None. Caller guarantees finite limit>0."""

# src/live/pure.py
def limit_unfilled(intent: OrderIntent, mark: float) -> OrderResult | None:
    """None unless non-protective LMT entry not touched at single *mark*.
    Touch via match_limit(side, limit, open_=mark, high=mark, low=mark).
    Untouched returns OrderResult(intent=intent, fill=None, ok=False,
    outcome=OrderOutcome.UNFILLED, error_kind="unfilled", filled_qty=0.0, message=...)."""
```

Edited signatures (no new functions):

```python
# src/exec/matching.py:29
def match_price(order: OrderRequest, *, open_: float, high: float, low: float) -> float | None
    # LMT branch: limit is None -> None; else match_limit(...)   (guard at :43-44 kept)

# src/bt/strategies/dsl.py:590,629,752
def long(self, sym: str, size: float | None = None, sl: float | None = None,
         tp: float | None = None, tag: str = "", reason: Any = "long",
         size_mode: Literal["capital","equity"] = "equity",
         limit: float | None = None) -> None
def short(self, sym: str, size: float | None = None, sl: float | None = None,
          tp: float | None = None, tag: str = "", reason: Any = "short",
          size_mode: Literal["capital","equity"] = "equity",
          limit: float | None = None) -> None
def _emit(self, action: ActionType, sym: str, size: float | None,
          sl: float | None, tp: float | None, reason: Any, tag: str = "",
          size_mode: Literal["capital","equity"] = "equity",
          limit: float | None = None) -> None

# src/bt/engine/backtest.py:472,682,725,877 — signatures unchanged, behaviour edited
_execute_cohort(...):  # LMT: base=match_limit -> replace(price=base, fill_at_next_open=False)
                       # untouched stays pending; executed-only pending removal
_apply_fill_timing(signals, fill_next_bar):  # limit forced fill_at_next_open=True
_generate_signals(...): # ignore fresh same-(action, position_id) while a limit rests
_finalize(...):         # unchanged: clears pending, flattens

# src/bt/screen/run_strategy.py:400
def _row_from_posture(sym: str, rp: ResolvedPosture, own: pd.Timestamp) -> ScreenRow
    # forwards limit_price; _signal_json (:588) intentionally omits it

# src/live/signals.py:149
def _to_live_signal(row: ScreenRow, action: SignalAction, price: float) -> LiveSignal
    # forwards limit_price

# src/live/reconcile.py:279
def _open_intent(sig: LiveSignal, portfolio: PortfolioView, config: LiveConfig,
                 cur: Side, tgt: Side) -> OrderIntent
    # forwards limit_price

# src/live/adapters/ibkr/orders.py:169,248
def validate_order(intent: OrderIntent) -> None
    # non-protective entry LMT admitted iff action long/short + limit finite >0
    # and stop_loss/take_profit both None; LMT carrying levels -> UnsupportedOrderType;
    # MKT unchanged; protective rules unchanged; whole_quantity unchanged.
def build_ticket(intent: OrderIntent, *, conid: int, side: OrderSide,
                 order_ref: str, exchange: str | None = None) -> Ticket
    # entry LMT: body["orderType"]="LMT", body["price"]=limit_price, tif="DAY"

# src/live/adapters/ibkr/broker.py:395,450,1059,1158,1182 — signatures unchanged except noted
_place(intent: OrderIntent, *, in_cycle_delta: float,
       book: PortfolioView | None = None) -> Result[OrderResult, FeedError]
    # SIGNATURE UNCHANGED; ORDER CHANGED: _working_index() + match_working BEFORE
    # _pre_guard. Pure-ref match -> _adopt (ADOPTED; no funding guard, no wait, no POST):
    # no funding proof is owed for an order that already exists. No match -> _pre_guard
    # (unchanged guards) -> _guard_lost_predecessor -> _submit_new. Failed working read
    # fails closed (Err, zero POST) before any guard.
_prepare_leg(self, intent: OrderIntent, book: PortfolioView | None = None
             ) -> Result[tuple[OrderSide, int], FeedError]
    # signature unchanged; at the OrderMappingError catch (:802-804):
    # kind = _STRUCTURAL_KIND (:140) when intent is a non-protective LMT entry carrying
    # stop_loss or take_profit, else "unfunded"  [D7]
_open_cash_guard(self, intent: OrderIntent, whole: int) -> FeedError | None
    # price = limit_price when LMT entry, else ref_price; same tolerance
place_cohort(intents: tuple[OrderIntent, ...], book: PortfolioView | None = None
             ) -> Result[tuple[OrderResult, ...], FeedError]
    # upfront _working_index; working LMT entries excluded from scale_open_cohort input;
    # Err read -> Err (no POST); all intents still looped through _place
_adopt(intent: OrderIntent, key: IntentKey, side: OrderSide, conid: int,
       found: WorkingOrder) -> Result[OrderResult, FeedError]
    # non-protective LMT -> Ok(OrderResult(intent, fill=None, ok=True, outcome=ADOPTED,
    #  filled_qty=0.0, position_id=None, message=...)) before build_ticket
_submit_new(account: str, intent: OrderIntent, key: IntentKey, side: OrderSide,
            conid: int) -> Result[OrderResult, FeedError]
    # after accepted submit id: LMT entry returns PENDING immediately; no wait_filled.

# src/live/adapters/etoro/adapter.py:1149,1514,1584,1604
def _validate_intent(intent: OrderIntent) -> str | None
    # admit non-protective entry LMT when action long and limit finite >0
def _price_guard(self, intent: OrderIntent, instrument_id: str
                 ) -> tuple[str | None, float | None]
    # one rates GET; failure -> (refusal, None); mid None -> (refusal, None);
    # MKT -> (_price_sanity(...), mid); LMT -> (None, mid) [D9]
async def place_cohort(self, book: PortfolioState, intents: tuple[OrderIntent, ...]
                       ) -> Result[tuple[OrderResult, ...], FeedError]
    # pre-pass non-protective LMT before _scale_opens: resolve -> _price_guard ->
    # limit_unfilled; UNFILLED/refused row excluded; touched -> keep + cache guarded
async def _place_open(self, intent: OrderIntent, account: AccountBook,
                      closed_tickers: set[str], residual: Mapping[str, float],
                      *, guarded: tuple[str, float] | None = None) -> OrderResult
    # guarded supplied for touched LMT; _open_body unchanged: no order_type/price field

# src/live/adapters/sim/adapter.py:178
async def place_cohort(self, book: PortfolioState, intents: tuple[OrderIntent, ...]
                       ) -> Result[tuple[OrderResult, ...], FeedError]
    # entries: LMT -> limit_unfilled(intent, intent.ref_price); untouched -> UNFILLED row,
    # not passed to sim_place_cohort; touched -> existing sim_place_cohort; write-back
    # /_place_protection skip non-ok/fill-None rows
```

## 5. Call graph (changed edges only; full signatures)

Production — backtest:

```ts
run_backtest(bt: Backtest, candle_gen: Generator[Candle], exchange: FillSurface, risk_handler: RiskHandler, initial_state: BacktestState | None = None, strategy_mod: Any = None, benchmark_curves: Mapping[str, pd.Series] | None = None, ta: TaContext | None = None, strategy_state: dict | None = None, fundamentals: Any = None, macro: Any = None, signal_observer: Callable | None = None, htf_intervals: frozenset[str] | None = None): tuple[BacktestResults, BacktestState]
  → _flush_bar(bar: list[Candle], state: BacktestState, exchange: FillSurface, risk_handler: RiskHandler, config: StrategyConfig, bt: Backtest, resolved_params: object, strategy_fn: Callable | None, last_symbol: str | None, rows: CandleRows, eq_buffer: list, rejections: list, scales: list, signal_observer: Callable | None): BacktestState
    → _generate_signals(state: BacktestState, candle: Candle, resolved_params: object, strategy_fn: Callable | None, last_symbol: str | None, can_trade: bool, rows: CandleRows, fill_next_bar: bool, signal_observer: Callable | None = None): BacktestState
      → _apply_fill_timing(signals: tuple[TradeSignal, ...], fill_next_bar: bool): tuple[TradeSignal, ...] --> src/bt/engine/backtest.py:682
      → Ctx.long(sym: str, size: float | None = None, sl: float | None = None, tp: float | None = None, tag: str = "", reason: Any = "long", size_mode: Literal["capital","equity"] = "equity", limit: float | None = None): None --> src/bt/strategies/dsl.py:590
        → _emit(action: ActionType, sym: str, size: float | None, sl: float | None, tp: float | None, reason: Any, tag: str = "", size_mode: Literal["capital","equity"] = "equity", limit: float | None = None): None --> src/bt/strategies/dsl.py:752
    → _execute_cohort(state: BacktestState, cohort: list[tuple[TradeSignal, Candle]], exchange: FillSurface, exec_params: ExecutionParams, sizing: SizingParams, skip_next_open: bool, scale_cohorts: bool = True): tuple[BacktestState, tuple[FillRejection, ...], tuple[ScaleRecord, ...]] --> src/bt/engine/backtest.py:472
      → match_limit(side: OrderSide, limit: float, *, open_: float, high: float, low: float): float | None --> src/exec/matching.py
      → exchange.settle_cohort(portfolio: PortfolioState, fills: tuple[FillEvent, ...], *, scale_cohorts: bool = True, commission_model: CommissionModel): tuple[PortfolioState, tuple[FillRejection, ...], tuple[ScaleRecord, ...]]
        → cohort_cash_scale(requested: float, budget: float): float | None --> src/bt/portfolio/pure.py:319
  → _finalize(state: BacktestState, exchange: FillSurface, exec_params: ExecutionParams, equity_points: list | tuple | None = None): BacktestState
```

Production — live:

```ts
run_loop(...): int --> src/bot/loop.py:174
  → run_live_cycle(req: CycleRequest): CycleOutcome
    → run_cycle(config: LiveConfig, adapter: LiveAdapter, *, ledger: CycleLedger, strategy_id: str, scope: str, ...): CycleReport --> src/live/pipeline.py:103
      → screen_signals(config_path: str | None, max_age_days: int, source: SignalSource, book: PortfolioState): tuple[LiveSignal, ...]
        → _to_live_signal(row: ScreenRow, action: SignalAction, price: float): LiveSignal --> src/live/signals.py:149
      → diff_intents(signals: tuple[LiveSignal, ...], book: PortfolioState, config: LiveConfig, owned: frozenset[str] | None, pricing: PricingFn = execute_signal): tuple[OrderIntent, ...]
        → _open_intent(sig: LiveSignal, portfolio: PortfolioView, config: LiveConfig, cur: Side, tgt: Side): OrderIntent --> src/live/reconcile.py:279
      → execute_cohort(adapter: LiveAdapter, book: PortfolioState, intents: tuple[OrderIntent, ...], dry_run: bool): Result[tuple[OrderResult, ...], FeedError]
```

Adapter edges:

```ts
ibkr:
  place_cohort(intents: tuple[OrderIntent, ...], book: PortfolioView | None = None): Result[tuple[OrderResult, ...], FeedError] --> broker.py:450
    → _working_index(): Result[dict[str, WorkingOrder], FeedError]
    → scale_open_cohort(intents: tuple[OrderIntent, ...], params: ExecutionParams): CohortPlan --> orders.py:404 (working LMTs excluded)
    → _place(intent: OrderIntent, *, in_cycle_delta: float, book: PortfolioView | None = None): Result[OrderResult, FeedError] --> broker.py:395
      → _prepare_leg(intent: OrderIntent, book: PortfolioView | None = None): Result[tuple[OrderSide, int], FeedError]
        → validate_order(intent: OrderIntent): None --> orders.py:169
          → OrderMappingError → Err(feed_error("unfunded"|"rejected", ...)) --> broker.py:802-804 [D7]
      → _working_index(): Result[dict[str, WorkingOrder], FeedError]   # BEFORE _pre_guard
      → _adopt(intent: OrderIntent, key: IntentKey, side: OrderSide, conid: int, found: WorkingOrder): Result[OrderResult, FeedError] --> broker.py:1158
      → _pre_guard(self, intent: OrderIntent, side: OrderSide, conid: int, in_cycle_delta: float): FeedError | None --> broker.py:879
        → _open_cash_guard(self, intent: OrderIntent, whole: int): FeedError | None --> broker.py:1059
        → _open_exposure_guard(self, intent: OrderIntent, conid: int, in_cycle_delta: float): FeedError | None
      → _guard_lost_predecessor(self, intent: OrderIntent, key: IntentKey): Result[OrderResult, FeedError] | None --> broker.py:1104
      → _submit_new(account: str, intent: OrderIntent, key: IntentKey, side: OrderSide, conid: int): Result[OrderResult, FeedError] --> broker.py:1182
        → build_ticket(intent: OrderIntent, *, conid: int, side: OrderSide, order_ref: str, exchange: str | None = None): Ticket --> orders.py:248
etoro:
  place_cohort(self, book: PortfolioState, intents: tuple[OrderIntent, ...]): Result[tuple[OrderResult, ...], FeedError] --> etoro/adapter.py:1514
    → _price_guard(intent: OrderIntent, instrument_id: str): tuple[str | None, float | None] --> etoro/adapter.py:1584
    → limit_unfilled(intent: OrderIntent, mark: float): OrderResult | None --> src/live/pure.py
    → _place_open(intent: OrderIntent, account: AccountBook, closed_tickers: set[str], residual: Mapping[str, float], *, guarded: tuple[str, float] | None = None): OrderResult --> etoro/adapter.py:1604
sim:
  place_cohort(self, book: PortfolioState, intents: tuple[OrderIntent, ...]): Result[tuple[OrderResult, ...], FeedError] --> sim/adapter.py:178
    → limit_unfilled(intent: OrderIntent, mark: float): OrderResult | None
    → sim_place_cohort(portfolio: PortfolioState, intents: tuple[OrderIntent, ...], params: ExecutionParams, exchange: SimExchange, log: Callable[[str], None], ts: pd.Timestamp | None = None): tuple[PortfolioState, tuple[OrderResult, ...]]
```

Tests:

```ts
src/exec/tests/test_matching.py → match_limit(side: OrderSide, limit: float, *, open_: float, high: float, low: float): float | None
src/bt/engine/tests/test_backtest.py → run_backtest(...): tuple[BacktestResults, BacktestState]
src/live/adapters/ibkr/tests/test_orders.py → validate_order(intent: OrderIntent): None; build_ticket(intent: OrderIntent, *, conid: int, side: OrderSide, order_ref: str, exchange: str | None = None): Ticket
src/live/adapters/ibkr/tests/test_ibkr_broker_guards.py → validate_order(intent: OrderIntent): None; IbkrBroker.place(intent: OrderIntent, book: PortfolioView | None = None): Result[OrderResult, FeedError]
src/live/adapters/ibkr/tests/test_ibkr_broker_adopt.py → IbkrBroker.place(intent: OrderIntent, book: PortfolioView | None = None): Result[OrderResult, FeedError]
src/live/adapters/etoro/tests/test_etoro_placement.py → place_cohort(book: PortfolioState, intents: tuple[OrderIntent, ...]): Result[tuple[OrderResult, ...], FeedError]
src/live/adapters/sim/tests/test_sim.py → place_cohort(book: PortfolioState, intents: tuple[OrderIntent, ...]): Result[tuple[OrderResult, ...], FeedError]
src/live/tests/test_pure_plan.py → limit_unfilled(intent: OrderIntent, mark: float): OrderResult | None
```

## 6. Residuals (accepted, no code change)

1. **INV-4 — no durable resting row.** There is no `live_order_intent` row for an LMT (dropped by `live_0002`); the broker working-orders read is the **only** resting evidence, and the fold path persists no placement results (`records_results` False for `fold`, `book.py:183-186`). Resting state is never remembered locally: the next cycle re-reads and adopts.
2. **`_guard_lost_predecessor` (`broker.py:1104`) alarms until the fold lands.** A same-key re-emit that finds the LMT already filled in `/trades` but whose fold has not landed reports `unresolved` → exit 3. Safe (never re-mints) and recurring while the fold lags; IBKR cOID dedupe on the bar-free `scope_tag-token` ref is the backstop if the guard is raced.
3. **`place_cohort`'s upfront failed read is one bare `Err`.** A failed `_working_index()` returns a cohort-level `Err` instead of per-intent errors, so per-lot `UNPROTECTED` granularity is lost versus today's per-intent `Err`. Accepted: zero POSTs, no lot was submitted, and it matches the eToro cohort shape.

## 7. Verification

1. `match_limit` table (`src/exec/tests/test_matching.py`): exact touch, gap-through `min/max(limit,open)`, untouched `None`; finite positive limit; `match_price:29` returns `None` for `limit_price is None`.
2. Backtest: limit signal fills next-open via `match_limit` (not `open`, not `signal.price`); `FillEvent.signal.price == base`, `.fill_at_next_open is False`; untouched stays pending, later touch fills; `fill_next_bar=false` still forces next-open; fresh same-key signal ignored while resting; close/opposite co-exist; `_finalize` clears. **Regression:** MKT-only parity unchanged.
3. `limit_unfilled` in **`src/live/tests/test_pure_plan.py`**: mark-touch returns `None`; non-touch returns `UNFILLED` with `error_kind="unfilled"`, `ok=False`, `filled_qty=0.0`; MKT/protective returns `None`; degenerate bar equals `match_limit(mark,mark,mark)`.
4. ibkr: (a) failed working-orders read → `Err`, zero POST; (b) accepted submit id for LMT → `PENDING` immediately, no wait/status poll, zero second POST; (c) working LMT → `ADOPTED`, no wait/POST, no `build_ticket`; (d) **ordering:** a working LMT whose pure ref matches is `ADOPTED` even when `_open_cash_guard` would refuse it (a sibling consumed the bound) — ADOPTED, zero POST, exit 0; (e) an adopted LMT whose config carries SL/TP is caught as `unfunded` — same `validate_order` refusal at `:803`, no exception — the cycle exits 3 while the working order stays untouched; (f) bare LMT ticket has `orderType="LMT"`, `price=limit`, `tif="DAY"`, pure-ref cOID; (g) **LMT+SL/TP entry reports `unfunded` (not `rejected`)** with the refusal message, and the cycle exits 3; (h) `_open_cash_guard` uses limit notional; (i) working LMT excluded from cohort scale (siblings not shrunk/dropped). **Characterisation:** existing MKT refusal/path tests unchanged, labelled.
5. eToro: valid LMT entry admitted; untouched (mid > buy limit / mid < sell limit) → `UNFILLED`, zero POST, not in `_scale_opens`; touched → one plain `open_by_units` with inline SL/TP and the **absence** of any `orderType`/`price`/limit field in the sent body; failed rates/mid refuses blind; `_scale_opens` sees a touched LMT as a market open.
6. sim: non-touch LMT → `UNFILLED` row, no JSON store write, no protection; touched LMT fills at `intent.ref_price` and writes/protects as today; `--dry-run` writes nothing, takes no lease.
7. Outcomes/**exit codes**: drive a cycle (CLI harness, `test_cli.py` style) with one `UNFILLED`, one `PENDING` and one `ADOPTED` result and assert the cycle **exit code is 0** with no unsafe note; the existing unsafe-outcome tests still exit 3; `--allow-unsafe` unchanged. No assertion on `_UNSAFE_OUTCOMES` membership (shape assertion, AGENTS-ineligible).
8. **CHARACTERISATION** — supervisor/lease behaviour is unchanged: `derive_cadence(bar="1m", *, interval=60, max_age=None).interval_s == 60` (`bot/loop.py:145-161`); `file_lease` is per-scope (`lease.py:48`), wired via `ledger.cycle_lease` (`pipeline.py:365`).
9. Fixture-backed adopted-LMT test (`test_ibkr_broker_adopt.py`): load `gateway_working_orders.json` row 0 (`orderType="Limit"`, `price`, `side="BUY"`), pass a LMT entry intent with the same pure ref; assert `ADOPTED`, zero POST, zero status calls; assert `_working_index` includes it and `place_cohort` excludes it from scale.
10. Update LMT-refusal tests (`test_orders.py:153-156`, `test_ibkr_broker_guards.py:127-140`, `test_etoro_placement.py:615`): mark the old ones characterisation of refused paths; add admission tests, including the `unfunded`-kind assertion of 4(g). Label all changed/new tests.
11. Docs (non-code): `AGENTS.md` § Live trading invariants — the `:370` restatement reads: ibkr LMT entries rest native DAY `LMT`; eToro/sim self-manage mark-only and **never send a wire limit (no MIT/IOT mapping)**; flatten/close do **not** cancel resting entry LMTs — `ibkr live cancel` (broker-only, exact scope-tag ref) is the tool; and add to INV-4: no durable resting row exists, so the broker working-orders read is the only resting evidence (`records_results` False for `fold`, `book.py:183-186`). `docs/etoro-adapter-spec.md` LMT/touch passages restated (touch-gated market open, mark-only). Plan-ladder docs removed; `AGENTS.md`/spec references point to this design.

## 8. YAGNI

Not built: limit exits, eToro resting wire limits/MIT/IOT mapping, reprice rule, automatic stale-entry cancel, a flatten-time cancel of resting LMTs, native sim resting in `SimBook.orders`, GTC/GTD, new supervisor/stamp/table/migration, `PortfolioSnapshot.marks`, `Unfilled` metric/counter row, capability field, new CLI command/flag/config key, per-signal cancel path, a config/screen-time pre-flight gate for LMT+levels.

## 9. COUNT

- **New fields:** 4 — `TradeSignal.limit_price`, `ScreenRow.limit_price`, `LiveSignal.limit_price`, `OrderIntent.limit_price`
- **New functions:** 2 — `match_limit`, `limit_unfilled` (adoption ordering is a change inside `_place`; the LMT+levels guard reuses the existing kind at the existing catch; both add 0 functions)
- **New types / enums / modules / tables / migrations:** 0 / 0 / 0 / 0 / 0
- **New CLI commands / flags / config keys / metric rows:** 0 / 0 / 0 / 0
- **New supervisor processes / files / lease state:** 0 / 0 / 0
- **New concepts:** 2 primitives — `limit_price` on the existing signal chain; one shared touch predicate with two evidence sources (bt OHLC bar vs live single mark).

## 10. OPERATOR DECISIONS (assumed defaults)

1. **q1 — eToro touched LMT becomes market `open_by_units`: accept worse-than-limit fill?** *Assumed/default: yes, accept* (`_price_sanity` is skipped for LMT, D9). Recommended: accept. If a cap is wanted: refuse eToro LMT entries outright (one line in `_validate_intent`: return `"LMT entries unsupported on etoro"`), or additionally run `_price_sanity` for LMT in `_price_guard` (drop the MKT-only condition).
2. **q2 — ibkr resting LMT after a flat-book config edit?** *Assumed/default: keep the working order and its old limit/levels to DAY expiry; no cancel path; `_adopt` adopts without reprice.* Recommended. If cancel is wanted: in `_place` before `_adopt`, when `found.order_type` is LMT and `found.level != intent.limit_price`, call existing `self.cancel_order(found.order_id)` (`broker.py:716`) and report `PENDING` for the next cycle.
3. **q3 — partial fill of a resting ibkr LMT?** *Assumed/default: confirm yes* — residual rests to DAY expiry, never topped up; `reconcile` HOLDs; next cycle's fetch folds the execution. If rejected: add cancel-of-residual in `_place`/`_cancel_pair_before_close` using existing `_cancel_legs` (`protect.py:244`).
4. **03 Q1 — ibkr native LMT carrying SL/TP.** *Assumed/default: refuse in `validate_order`* (LMT entry with levels → `UnsupportedOrderType`, reported `unfunded`/exit 3 per D7 so it is never silent); recommended because an async fill cannot attach the bracket in the confirming cycle. Other: allow the entry and add a repair/attach pass after fill (new cycle work; not in this count).
5. **03 Q2 — backtest resting rule.** *Assumed/default: carry over until filled/window end with no supersede* (mirrors live adopt/no-reprice). Other: DAY-scoped drop after the fill bar (new engine expiry rule; understates live fills).
