# eToro BTC tape diagnosis — ticker collision, not stale data

Status: diagnosis + spec impact. Read-only investigation; no code or config changed.
Scope: why the eToro paper smoke sized a BTC long at 6257.74 units (~$300M notional),
reached a POST, produced no position, and settled `UNRESOLVED` (exit 3).

## 0. Verdict

- DB ticker `BTC` is **GRAYSCALE BITCOIN MINI ETF** (`conid=741192224`, `market=SMART`,
  `currency=USD`, last close **20.47**). It is **not** bitcoin, and it is **not** stale
  crypto data — the series is current (max ts 2026-12-11 15:00 UTC, 1h before the global
  max) and trades on US equity session hours.
- eToro `instrumentID 100000` for `BTC` is **spot bitcoin** (~$47,958 at capture).
- Same ticker, two different instruments. `symbol_ticker_unique` guarantees exactly one
  `BTC` in `symbol`, and it is the ETF. The collision is therefore **silent and
  structural**, not a mapping typo.
- Mis-sized qty = 6257.74 units (6257.74 x 20.47 ~= 128.1k "funded" against cash bound
  129,828.50) becomes 6257.74 x 47,958 ~= **$300M** at the real broker price — a ~2340x
  over-order. eToro rejected it (no position), settle refused to invent a fill, exit 3,
  `live_execution` rows 0, account flat.
- **No lawful real-BTC tape exists locally**, and the data pipeline cannot produce one
  (IBKR-only; IBKR has no crypto in this repo's ingest path).
- Today's no-fill outcome was **correct behaviour** on the settle side and **should have
  been stopped one step earlier** by a fail-closed price-consistency guard (missing).

## 1. Identity evidence (read-only, `../data/ibkr.db`, URI `mode=ro`)

Schema of record:

```
symbol(conid INTEGER PK, ticker, market, currency, name)          -- unique index on ticker
candle(id, ticker, conid, timestamp, open, high, low, close, volume)  -- timestamp = epoch ms
broker_symbol(broker, ticker, broker_id, updated_at, source, PK(broker,ticker))
```
No `secType` column. No granularity/interval column. `candle` keyed by `(ticker, timestamp)`.

Symbols:

| conid | ticker | market | cur | name |
|---|---|---|---|---|
| 741192224 | **BTC** | SMART | USD | GRAYSCALE BITCOIN MINI ETF |
| 677037673 | IBIT | SMART | USD | ISHARES BITCOIN TRUST ETF |
| 349966059 | GBTC | SMART | USD | GRAYSCALE BITCOIN TRUST ETF |
| 481691285 | COIN | SMART | USD | COINBASE GLOBAL INC -CLASS A |
| 272110 | MSTR | SMART | USD | STRATEGY INC |

No `BITO`, no `ETHE`, no `BTC-USD`/`USDT`/`XBT` series anywhere in 712 symbols.

`broker_symbol` rows for BTC:

| broker | ticker | broker_id | source |
|---|---|---|---|
| ibkr | BTC | 741192224 | seed |
| etoro | BTC | 100000 | capture:2026-12-13 |

The mapping table records *which instrument id each broker calls "BTC"*. It records
nothing about whether the two instruments **are the same thing**, and the PK
`(broker, ticker)` makes that disagreement unrepresentable rather than flagged.

`candle` for `ticker='BTC'`: 4,142 rows, 2024-07-31 13:30 UTC -> 2026-12-11 15:00 UTC,
all `conid=741192224`. Last 10 bars:

| utc | close | volume |
|---|---|---|
| 2026-12-11 15:00 | 20.47 | 2264.1 |
| 2026-12-11 14:30 | 20.18 | 4181.8 |
| 2026-12-10 20:00 | 20.89 | 3425.6 |
| 2026-12-10 19:00 | 20.97 | 2643.6 |
| 2026-12-10 18:00 | 20.95 | 4808.4 |
| 2026-12-10 17:00 | 20.98 | 2615.5 |
| 2026-12-10 16:00 | 21.01 | 3871.2 |
| 2026-12-10 15:00 | 20.86 | 4372.6 |
| 2026-12-10 14:30 | 21.16 | 2985.0 |
| 2026-12-09 20:00 | 22.17 | 9616.2 |

Granularity is inferred, not declared: 1h deltas x2952, 30m x595 (last two sessions),
19h x462 (overnight/weekend gaps). UTC hour buckets span 13-20 only -> US cash session,
~6-7 bars/day. A 24/7 asset cannot produce that histogram.

Magnitude scan across all 712 tickers (last close per ticker): exactly **one** ticker
lands in the 10k-120k band — `EQQQ.L` = 49,500, an LSE ETF quoted in GBp. No ticker in
the DB carries a spot-bitcoin-scale price. Bitcoin-adjacent closes: `GBTC` 35.71,
`IBIT` 26.23, `BTC` 20.47.

Hypothesis confirmed: **(b) different instrument entirely.** Stale-data hypothesis
refuted — the series is fresh, session-shaped, and its neighbours (IBIT, GBTC) are
same-family wrappers trading $20-36/share.

## 2. Why `BTC` resolves to the ETF

Same-ticker, one-instrument-per-ticker design:

- `symbol` has `CREATE UNIQUE INDEX symbol_ticker_unique ON symbol(ticker)` — so only one
  instrument may ever hold the ticker `BTC`, and the TS pipeline filled it with the first
  resolvable `btc` listing, i.e. the US-listed equity.
- The eToro side never touched `symbol`/`candle`; it only wrote a `broker_symbol` row. So
  the candle series stayed the ETF's, while the order went to spot BTC.
- Consequence: any `candle WHERE ticker='BTC'` read returns a ~$20 fund. Every strategy,
  signal and sizer built on that read prices the ETF while the adapter trades BTC.

## 3. Can the pipeline produce a real BTC tape? No.

Definitive from code:

- Sole `candle` writer: `src/data/ibkr/candles.py:86` (`CandleSchema.insert_many`).
- Fetch is IBKR REST only: `src/data/ibkr/candles.py:426-433`
  (`get_iserver_marketdata_history.asyncio_detailed(..., conid=conid, bar=bar, ...)`), via
  `src/data/ibkr/client.py:149-168` (`history_rest`, one IBKR base URL).
- Every path is conid-keyed: `src/data/dl.py:80-111` (`_get_candles` ->
  `candles_batch([s.conid ...])`), `src/data/ibkr/candles.py:628-655` (`candles_batch(conids: list[int])`).
  A symbol must first be resolved from an IBKR conid (`src/data/ibkr/shared.py:27-79`).
- No crypto venue integration exists anywhere in `src/`: no ccxt, no exchange REST, no
  eToro candle ingest. eToro appears only as a *trading* adapter, never as a candle source.

So: **there is no command, flag or config today that writes a spot-BTC candle series.**
`uv run ibkr data dl` ingests IBKR bars for IBKR-resolvable contracts; asking it for "BTC"
resolves, by design, to the ETF that already occupies the ticker. What is missing is a
crypto market-data source module + a distinct series key + a `symbol` row for it — not a
config tweak.

## 4. Spec impact — where the "ticker is canonical" claim breaks

Exact lines in `py/docs/etoro-adapter-spec.md` that are now wrong or incomplete:

| line | current text (excerpt) | why it breaks |
|---|---|---|
| 210 | `Canonical broker-agnostic key = ticker, UPPERCASE (series key)` | Treats ticker as *identity*. It is only a naming convention shared by brokers; two brokers' `BTC` are different underlyings. |
| 212-213 | `NO broker column on symbol or candle ... broker-neutral research keys; one ticker may map to many brokers` | Assumes a ticker maps to the same instrument across brokers. Here the mapping preserves the *label* and loses the *identity* — the exact case where broker-neutrality is unsafe. |
| 427 | `signal/strategy ticker (UPPERCASE series key, closed 1h bar — §B.15)` | Names the sizing price's provenance only as "the ticker's closed 1h bar" — never *which broker's instrument that tape belongs to*. This line authorises the $20.47 ETF close as the price of a spot-BTC order. |
| 256-264 | `broker_symbol` columns `broker, ticker, broker_id, updated_at, source` | No tape-provenance and no price-consistency record. `source='capture:<date>'` attests an *id*, never that the ticker's candle series prices that id. |
| 69-70 | `units*ref_price (+ modelled cost) <= cash_bound. No by-amount branch: broker inventing qty from unknown price is unguardable` | Correctly forbids by-amount, but assumes `ref_price` is trustworthy because it came from our DB. `ref_price` was 2350x off and every check passed. |
| 656 (Q2) | order POST returns `orderID` only — no positionId/price/filled units | Means a wrong price cannot be detected from the order response; the only available detector is a pre-POST broker quote. |

`ticker is canonical, broker-agnostic` therefore **does not hold** once two brokers'
instruments share a ticker but differ in identity/price. What actually holds: ticker is
canonical *as a series key*, and a series key is lawful for a broker instrument only if
that instrument is price-consistent with the series.

### 4.1 Minimal amendment (scope-pinned)

(a) **Tape provenance per broker instrument.** Amend 427 to: the sizing price for
`(broker, ticker)` is the `candle` series for `ticker` **only if** that broker's resolved
instrument has been verified price-consistent with that series at placement time;
otherwise the intent is refused. One sentence, no schema change.

(b) **Does `broker_symbol` need a tape-source/verification column?** **No, not for v1.**
The verification is against a *live* broker price, so any stored boolean/tape value goes
stale between cycles (the same argument §D.7 already makes for re-verifying ids every
cycle). Add a column only when a second lawful tape source exists per broker (i.e. when a
crypto ingest lands and `(etoro,BTC)` legitimately points at series `BTCUSD` rather than
`BTC`); at that point the column is `tape_ticker` (which series prices this instrument),
not a flag. Storing `tape_ticker` now would be a constant equal to `ticker` — YAGNI.

(c) **Price-consistency rule (the invariant).** At placement, fetch the broker's reference
price for the resolved instrument and compare to `intent.ref_price`:

```
mid      = (bid + ask) / 2  for the resolved instrumentID   (rates endpoint)
dev      = abs(ref_price - mid) / mid
tolerance= 0.05  (5%)  for session-traded instruments
           0.10  (10%) for 24/7 instruments (gap/vol tolerance)
refuse if mid unavailable or not finite        -> REJECTED (fail-closed)
refuse if dev > tolerance                      -> REJECTED (fail-closed)
```

Observed case: dev = |20.47 - 47958| / 47958 = **99.96%** -> refused. A legitimate
intra-cycle price drift (>5%) does not happen on a liquid instrument; 10% on crypto is
generous for a 1h bar.

(d) **Crypto-only tickers with no lawful local tape.** **Block.** Do not allow
broker-ref-priced signals for them. Reason: a signal priced by the broker at open has no
backtest provenance — the strategy's edge was measured on *some* tape, and if the local
tape is a different instrument, the signal is meaningless (a breakout on `GRAYSCALE
BITCOIN MINI ETF` is not a signal on spot BTC). Allowing it would also make sizing depend
on a broker read that the research side cannot reproduce, so paper and live become
non-comparable — the opposite of §C parity. The lawful unblock is a real crypto tape
written under a distinct series key (`BTCUSD`) with its own `symbol` row, after which
`(etoro,BTC)` maps to that series and BTC becomes normally tradable. That is a new phase
(P4), not an amendment to P2.

## 5. Sizing safety — where the price is used, where the guard belongs

Production path (verified file:line):

```ts
run_cycle(config: LiveConfig, adapter: LiveAdapter, ..., pricing: PricingFn = execute_signal): CycleReport   --> src/live/pipeline.py:104
  → screen_signals(config_path: str | None, max_age_days: int, source: SignalSource, book: PortfolioState): tuple[LiveSignal, ...]   --> src/live/pipeline.py:176
    → live_signals(config_path: str, max_age_days: int | None, *, book: PortfolioState | None): tuple[LiveSignal, ...]   --> src/live/signals.py:45
      → _ref_price(state: BacktestState, symbol: str, base_iv: str): float | None   --> src/live/signals.py:133   [DB close of ticker BTC = 20.47]
      → _to_live_signal(row: ScreenRow, action: SignalAction, price: float): LiveSignal   --> src/live/signals.py:148
  → execute_signal(...)/reconcile(...): tuple[OrderIntent, ...]   --> src/live/reconcile.py:321   [ref_price = sig.price]
    → sizer clamp qty = cash / price   --> src/bt/size/pure.py:155-157
  → execute_cohort(adapter: LiveAdapter, portfolio: PortfolioSnapshot, intents: tuple[OrderIntent, ...], dry_run: bool)   --> src/live/pipeline.py:207
    → adapter._validate_intent(intent: OrderIntent): Result[None, str]   --> src/live/adapters/etoro/adapter.py:627-633   [only qty>0 and ref_price>0]
    → _place_open(intent: OrderIntent, ...): Result[OrderOutcome, str]   --> src/live/adapters/etoro/adapter.py:932
      → cash_bound check  qty * ref_price <= cash_bound   --> adapter.py:947   [self-consistent with the bad price: 128.1k "allowed"]
      → open_by_units(...)  [HTTP POST]                    --> adapter.py:985
    → _settle_open(...): Result[OrderOutcome, str]         --> adapter.py:1024
      → _fresh_lots(pid set diff, instrument_id, is_buy, units <= qty)   --> adapter.py:578-592
      → give up: OrderOutcome.UNRESOLVED "open ambiguous: no unique settle match"   --> adapter.py:1091-1093
  → report.is_unsafe() for UNRESOLVED   --> src/live/report.py:88-98
  → cycle.exit_code_of(...) -> 3        --> src/live/cycle.py:81
```

Findings:

1. Price is read once, from the DB, in `src/live/signals.py:133` (`_ref_price`), via
   `src/bt/data_feed/__init__.py:155`. It is carried unchanged as `OrderIntent.ref_price`
   (`src/live/reconcile.py:321`) and used for qty (`src/bt/size/pure.py:155-157`).
2. No component in the order path ever compares that price to a broker quote. `rates()`
   exists (`adapter.py:397`) but is called only **after** the trade, inside `_settle_close`
   (`adapter.py:1173-1174`), to model a close fill. `instruments()` (`adapter.py:393`) is
   used only for identity (`symbolFull`, `adapter.py:822-833`), never price.
3. Existing guards are magnitude-blind: `_validate_intent` (`adapter.py:627-633`) checks
   positivity only; `cash_bound` (`adapter.py:947`) recomputes notional from the same bad
   price and therefore *passes*; the divergence guard (`adapter.py:949-970`) compares book
   net vs broker net per symbol (both zero pre-trade); the duplicate guard
   (`adapter.py:972-982`) is unrelated. The sizer clamps (`pure.py:155-157`) "inherit" the
   wrong price rather than checking it.
4. Settle is fail-closed by construction: with no client-order echo on the POST, a
   silently-rejected order leaves no fresh lot and no queued `orderID`, so `_fresh_lots`
   returns nothing and `_settle_open` returns `UNRESOLVED` (never a fabricated fill),
   which `report.is_unsafe` escalates to exit 3 with no retry.

**Judgement: the price-sanity guard is a fail-closed invariant of the money path, not
feature creep.** It is the only rung that can distinguish "our tape prices this
instrument" from "our tape happens to share a label with this instrument". It belongs at
the **adapter, pre-POST**: `_place_open`, `src/live/adapters/etoro/adapter.py:932`,
inserted after the `cash_bound` check at 947 and before `open_by_units` at 985 — both
`intent.ref_price` and the resolved `instrumentID` are in scope there, and `rates()` +
`_close_ref_price` (`adapter.py:509-527`) already know how to parse the quote. It cannot
live in the pipeline: the pipeline holds no broker price, so a pipeline-side check would
compare the DB price to itself (no-op).

Refusal must be `OrderOutcome.REJECTED`, **not** `UNRESOLVED`: a wrong-price intent is a
known-bad intent, and REJECTED keeps the cycle safe (exit 0) instead of burning the ~12 s
settle poll and surfacing a phantom exit 3. Mirroring the guard into the IBKR adapter
(`src/live/adapters/ibkr/broker.py`) has the same rationale but was not audited here.

## 6. Options to make a real paper fill possible (ranked)

| # | Option | Cost | What it proves | Deviates from production? |
|---|---|---|---|---|
| 1 | **Trade a genuinely co-listed instrument** (e.g. `IBIT`/`GBTC` on eToro instead of `BTC`) | Low: one `broker_symbol` seed row + one P0 demo capture for that ticker (spec §D.7 step 2 requires an executed capture per ticker) + strategy config change | The whole open -> settle -> ledger -> reconcile path end-to-end on an instrument where DB tape and broker instrument are the same underlying | **No** — this is the production-correct way to prove the path |
| 2 | **Add the pre-POST price-consistency guard** and keep `BTC` blocked | Low-medium: ~40 lines in `_place_open`, one `rates()` GET per placement, 2 tests (dev = 99.96% -> REJECTED; dev = 0.5% -> allowed) | That a wrong-instrument sizing can never reach a POST, and that REJECTED (exit 0) replaces UNRESOLVED (exit 3) | **No** — invariant the money path is missing |
| 3 | **Add a crypto tape source** (eToro rates/OHLC or exchange REST -> `candle` under series key `BTCUSD` + `symbol` row + backfill) | High: new ingest module, migration, history backfill before any signal is lawful, spec phase P4, §D.2 amendment | Spot-BTC research and correct sizing; unblocks BTC and any crypto strategy on parity terms | **Yes** — expands the DB beyond IBKR-only ingest; needs spec + phase |
| 4 | Size crypto by broker price at open (by-amount order / broker-ref sizing) | Low | Nothing reproducible: no local tape prices the instrument, so paper cannot be compared to research | **Yes** — explicitly rejected by spec:69-70 ("broker inventing qty from unknown price is unguardable") |
| 5 | Do nothing; document `BTC` as non-tradable on eToro until a crypto tape exists | Zero | Only that the engine fails safe (which it did — after the POST) | No |

Recommended sequence: **2 then 1** (guard first so a wrong tag can never reach a broker;
then prove the fill path on a co-listed ETF), with **3** as the only lawful route to
trading crypto — and **4 never**.

## 7. Was today's no-fill CORRECT behaviour?

**Yes on settle, no on placement — the two halves must not be conflated.**

- Correct: settle refused to invent a fill from an ambiguous broker state; it returned
  `UNRESOLVED`, the cycle exited 3, no retry fired, `live_execution` stayed empty, and the
  account stayed flat. Fail-closed, no phantom ledger, no trapped position. That is exactly
  the designed behaviour and it is why this smoke produced a diagnosis instead of corrupt
  state.
- Not correct: the POST carried a 2340x notional order to a live broker. It died because
  eToro rejected it against 129,828.50 credit — **the broker's risk check stopped it, not
  ours**. On any venue that accepts the order (margin, leverage, or a broker that fills
  partially), the same code path is a live loss. The guard in §5 is the missing control.
- Also latent: `_fresh_lots` could plausibly attribute an unrelated same-side lot under the
  unit cap to this intent (`adapter.py:578-592`) — a wrong-price order that *did* fill
  small would be booked as a success.

## 8. Residual risks / follow-ups

0. **The §5(c) guard is IMPLEMENTED** (2026-12-14, `_place_open` +
   `_price_sanity`/`_mid_price`; spec §B.9(f); 9 pins / 12 cases in
   `tests/test_etoro_placement.py`). Tolerances: 5% session, 10% for
   `instrumentTypeID` 10. Residual: that id is an **operator-observed** signal
   from demo captures held outside this tree — no repo fixture proves it, and
   `priceSource` is not a discriminator (`MTUM` is type 6 *with*
   `priceSource "eToro"`). The class signal is a type id, not a proven "24/7"
   field — an unproven/absent/non-numeric type defaults to the strict 5%.
   Second residual: `REJECTED` is not an unsafe outcome, so a persistent tape
   collision re-yields an identical exit-0 rejection every cycle with no
   alarm (spec §B.9(f) operator note).

1. `candle` has no granularity column; the spec's "closed 1h bar" (§B.15) is an assumption
   the schema does not enforce — the BTC series is mixed 1h/30m.

2. `symbol_ticker_unique` makes a same-ticker collision unresolvable in favour of the
   research instrument; any future broker with a colliding ticker hits the same trap
   (and the §B.9(f) price guard will silently reject every cycle — see item 0).

3. The IBKR adapter's own price guard was not audited; only the eToro path was traced.
4. Whether eToro lists `IBIT`/`GBTC` under those exact tickers is unverified — option 1
   requires a P0 capture to prove it before use.
