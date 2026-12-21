# eToro P0 fixtures (demo, read-only GETs only — no placement was exercised)

Captured 2026-12-13 from the demo (`/demo/`) portfolio + market-data
endpoints with a demo key. Credential values/user ids were scrubbed
before saving; the spec §E grep over this directory returns 0 hits.

- `portfolio_demo.json` — `GET /trading/info/demo/portfolio` → 200.
  Envelope `clientPortfolio.{positions,credit,orders,...}`; account was
  FLAT (`positions: []`), so position-entry fields are NOT capture-proven.
- `search.json` — `GET /market-data/search?internalSymbolFull=<t>&fields=...`
  for every eligible-cfg ticker (`strats/pass/momo_breadth_div_us.json`
  symbols) plus SPY/AAPL. Each ticker had exactly one exact match.
- `instruments.json` — `GET /market-data/instruments?instrumentIds=...` →
  `instrumentDisplayDatas[]` with `instrumentID`, `symbolFull` (not
  `internalSymbolFull`), `instrumentDisplayName`. No currency/tradable/
  by-units fields exist in this shape (Q5 unproven → resolver fails closed).
- `rates.json` — `GET /market-data/instruments/rates` → `rates[]`
  (`instrumentID`, `bid`/`ask`/`lastExecution`, ...). Unused by the P1 marks
  rule (`openRate`); captured for completeness.
- `error_auth.json` — unauthenticated search GET → 401
  `{errorCode, errorMessage}`.
- `seed_etoro.json` — reviewed seed rows derived from the exactly-one
  search matches above (`source: search:2026-12-13`). Apply offline only
  via `src/live/adapters/etoro/seed.py`; never by a cycle.
- `portfolio_with_positions.json` — NOT captured. Hand-built from the
  eToro skill's documented position fields (`positionID`, `instrumentID`,
  `isBuy`, `openRate`, `units`, `stopLossRate`, `takeProfitRate`, plus
  dual-casing variants) inside the captured envelope, because the demo
  account held no position to capture without a POST. Q3 (net vs
  per-trade positions) stays open until a captured non-flat portfolio.

Q1/Q2 (idempotency, open-POST response) were not exercised: P0 here was
read-only by instruction, so real-money placement stays blocked (spec §A).

## P2 capture (2026-12-13, demo /demo/ endpoints only, Sunday)

Attempts (minimal, adaptive): GET portfolio/search(SPY,QQQ,SPMO)/rates/
instruments (incl. `fields=` hunt for quoteCurrency/isTradable/
supportsByUnits/minUnits — none returned), exchanges, instrument-by-id
(404 RouteNotFound) — all 200 except the last. Then POST by-units SPY
AmountInUnits=0.01 (Leverage=1) → 200 `orderForOpen{...}` (below), settle
read flat, order vanished (below minimum or closed-market drop —
unresolved which). POST by-units SPY AmountInUnits=1 → 200, settle read
shows it QUEUED in `ordersForOpen[]` (statusID 11, amount/frozenAmount/
totalExternalCosts computed) — market closed (rates dated 2026-12-11
Friday close; 2026-12-13 is a Sunday). DELETE market-open-orders/{id} for
both orderIDs → 200 `{token}`; re-read after ~5s: both gone, final
portfolio flat. No position ever opened, so no close/dedupe probe ran.
Account/user ids, tokens and orderIDs below are dummy-scrubbed.

- The earliest 0.01u first POST (narrative above) has NO retained artifact — narrative only, unverifiable beyond the claim.
- `open_by_units_response.json` — POST 200 body: `{orderForOpen:
  {instrumentID, amount:0.0 (pre-settle), amountInUnits, isBuy, leverage,
  stopLossRate, takeProfitRate, isTslEnabled, mirrorID,
  totalExternalCosts, lotCount, orderID, orderType, statusID, CID,
  openDateTime, lastUpdate}, token}`. Q2 PARTLY proven: orderID present,
  NO positionId, no price/units-filled — settle-read attribution only.
- `portfolio_orders_for_open.json` — settle-read portfolio with the queued
  row in `ordersForOpen[]` (adds isDiscounted/frozenAmount/isNoTakeProfit/
  isNoStopLoss/lotCount/openPositionActionType vs the POST echo).
- `cancel_market_open_response.json` — DELETE demo market-open-orders 200
  body `{token}`. Q10 proven for the market-open kind only (skill+live);
  limit/market-close DELETE kinds stay unproven.

Verdicts: Q1 unproven (no position opened; dedupe probe not run — fresh
UUID per POST stands). Q2 proven-partial (above; executed-fill response
shape unproven). Q3 UNPROVEN (`positions[]` entry semantics still
skill-documented only; `portfolio_with_positions.json` remains
hand-built, superseded as truth source by nothing — read_book gate
stands). Q5 UNPROVEN everywhere hunted (search/instruments/rates/
exchanges carry no currency/tradable/by-units/minimum fields; resolver
stays fail-closed, live opens Err-gated). Q6 proven: closed-market
market-open POST queues in `ordersForOpen[]` (not rejected, not a
position) and cancels via market-open DELETE. Q9 unproven (no amend
endpoint in skill or capture). Q10 proven for market-open DELETE only.
Leftover paper positions: NONE (final GET flat).

## Market-open capture (2026-12-13 evening UTC, demo /demo/ only)

Freshness first: SPY (instrumentID 3000) rates at 21:08:43Z and 21:08:49Z
were byte-identical (`date` 2026-12-11T20:59:56Z, bid 705.35/ask 705.36) —
Friday close, market still closed for SPY (no 24/5 session evident); no SPY
POST was sent this run. Portfolio flat. Q5 re-hunt: requesting
currency/quoteCurrency/isTradable/tradable/supportsByUnits/minUnits/
minimumUnits/shortable/exchangeId/marketId/instrumentTypeId on search and
instruments returned ONLY the baseline keys (`displayname`,
`internalSymbolFull`, `instrumentId` / `instrumentID`, `symbolFull`,
`instrumentDisplayName`, `instrumentTypeID`, `exchangeID`, images, etc.) —
extra fields silently ignored, still absent for SPY and BTC alike.

Pivoted to BTC (instrumentID 100000, skill-documented; exact search match
`internalSymbolFull=BTC`): rates live and moving (21:09:04Z bid 47958.23 →
21:09:10Z bid 47958.64). POST by-units AmountInUnits=0.01, Leverage=1:

- `open_executed_response.json` — POST 200 `{orderForOpen{...same shape as
  the queued Sunday echo: amount 0.0, lotCount 0.0, statusID 1, orderID
  present, NO positionId, NO price/filled units}, token}`. Executed fill is
  indistinguishable from queued at response level — settle-read only.
- `portfolio_executed_positions.json` — settle-read (after dedupe probe,
  see below) with TWO lots: per-trade positions, NOT netted. Each row:
  `positionID, CID, openDateTime, openRate, instrumentID, isBuy, amount,
  leverage, orderID, orderType, units (positive 0.01 for buy), takeProfitRate
  0.0, stopLossRate, mirrorID, parentPositionID, isTslEnabled, totalFees,
  initialAmountInDollars, isSettled, redeemStatusID, initialUnits,
  isPartiallyAltered, unitsBaseValueDollars, isDiscounted,
  openPositionActionType, settlementTypeID, isDetached, openConversionRate,
  pnlVersion, totalExternalFees, totalExternalTaxes, isNoTakeProfit,
  isNoStopLoss, lotCount, stopLossVersion`.
  Unarmed rows: takeProfitRate 0.0 + isNoTakeProfit true; stopLossRate
  0.01/0.21 (near-zero sentinel-like, isNoStopLoss false) — SL sentinel
  semantics ambiguous, NOT a clean "0 = no leg" (skill `_level` maps 0→None
  but 0.01 would pass through as a real level).
- `open_dedupe_response.json` — Q1 probe: identical body re-sent reusing the
  SAME `x-request-id` → 200 with a NEW orderID/token, and settle-read then
  showed a SECOND executed lot (distinct positionID, same units). Q1
  REFUTED: x-request-id reuse does not dedupe execution (note settlement
  lag: immediate re-read still showed 1 lot; second lot visible ~8s later).
- `close_executed_response.json` — POST
  `/demo/market-close-orders/positions/{positionID}` body
  `{InstrumentId, UnitsToDeduct: null}` (full close) → 200
  `{orderForClose{positionID, instrumentID, orderID, orderType 19,
  statusID 1, CID, openDateTime, lastUpdate}, token}`. Both lots closed;
  flat re-confirmed after settle lag (~6s: immediate re-read still showed
  both lots). One representative close retained; second close identical
  shape (200, its own orderID).
- `open_armed_response.json` + `portfolio_executed_armed.json` — armed open
  `StopLossRate`/`TakeProfitRate` at bid ±1% (47487.76/48447.1 at bid
  47967.43): POST echo carries both requested rates; position row carries
  takeProfitRate EXACTLY as requested (isNoTakeProfit false) but
  stopLossRate 43170.44 ≠ requested 47487.76 (isNoStopLoss false) — TP
  attaches as-requested, SL attaches at a broker-set different level
  (semantics unexplained by capture alone). Closed by pid, flat confirmed.
- `close_armed_response.json` — armed lot's close, same shape as above.

Id scrubbing follows the existing convention: CID→0, token→`dummy-token`,
orderID→400000001…, positionID→910000001… (dummy ids, same ranges as the
hand-built fixture). Real ids/orderIDs/tokens appear nowhere (grep=0).

Verdicts post-attempt: Q1 REFUTED (same-request-id resend executed a second
lot; fresh-UUID + settle-read attribution is the only guard). Q2
proven-partial, executed shape = queued shape (orderID only; price/units/
positionId absent from response — settle-read attribution stands, no
settle-from-response beyond present fields). Q3 captured-nonflat PROVEN as
per-trade lots with all `parse_position` fields present — BUT read_book
position mapping NOT re-enabled: unarmed stopLossRate sentinel (0.01/0.21)
and armed SL≠requested make SL/TP level semantics ambiguous for the
mapping's stop_loss/take_profit, so the task gate ("any needed field
absent/ambiguous => no code change") keeps the fail-closed gate;
`portfolio_with_positions.json` remains hand-built/non-authoritative.
Q5 UNPROVEN still (no currency/tradable/by-units/minimum fields on fresh
SPY/BTC search+instruments rows; spec §D.7 requires metadata-proven
"quote ccy USD-compatible, by-units capable" — an empirical successful POST
does not meet that metadata gate; resolver stays fail-closed). Q6 stands
(SPY stale-rate evidence above; no SPY POST sent). Q9 unproven for amend
(no amend endpoint exercised; armed attach-only proof above, SL level
broker-adjusted). Q10 unchanged (market-open DELETE proven previously; no
DELETE sent this run). Attempts: 3 open POSTs (unarmed, dedupe resend,
armed) + 3 close POSTs, 0 DELETEs, all /demo/. Leftover: NONE (final GET
flat, positions/ordersForOpen empty). Code changed: NO (fixtures + this
note only).

## SL decode probes (2026-12-13 later, demo /demo/ only, BTC 0.01u Lev=1)

Numbers table only (no new JSON fixtures: executed/close shapes already
proven above; levels below are the decisive scalars). Levels computed
from live bid at send; each lot closed by pid after read, flat-confirmed
between probes. 4 open POSTs + 4 close POSTs, 0 DELETEs.

| Probe | Requested | Broker position row (openRate, stopLossRate, takeProfitRate) |
|---|---|---|
| P1 SL-only −5% | SL 45544.08 (bid 47941.14), no TP arg | openRate 47941.15, SL **43147.15** (= −9.9998% of openRate, 0.9×openRate, Δ0.11), TP 0.0/`isNoTakeProfit` |
| P2 SL-only −15% | SL 40742.91 (bid 47932.84), no TP arg | openRate 47930.01, SL **40742.91 exact** as requested (request computed off bid; = 0.85005×openRate fill base, bid≠fill), TP 0.0 |
| P3 TP-only +1% | TP 48406.60 (bid 47927.33), no SL arg | openRate 47923.42, TP **48406.60 exact**, SL 0.42 (sentinel-class, `isNoStopLoss` false) |
| P4 unarmed re-reads | neither arg | SL 0.01 at first sight (~8s), t+60s and t+300s — **stable, no drift** |

Verdict: **min-distance clamp** (hypothesis 1), NOT broker default: P2's
−15% request is preserved exactly while P1's −5% is clamped to −10%
(0.9 × openRate, Δ≈0.1). Long-side SL minimum distance ≈10% of openRate;
TP attaches exact at +1% (unclamped). P3 shows a TP-only open still gets
a sentinel-class SL (0.42), and P4 shows the unarmed sentinel is stable
at 0.01 over 300s (the earlier 0.21 reading was a second lot's sentinel;
sentinel value is lot-varying, never trusted — treat any near-zero SL
as sentinel regardless). Settle lag observed: lots
visible ~8s after POST, flat ~10s after close POST — the bounded
GET-only settle poll (~12s) replaces the single re-read. Armed reliance
stays gated: clamp decoded for longs only; code does NOT auto-clamp
requests, armed mismatch stays UNPROTECTED. Final GET flat, no leftover
positions, no queued orders.

## SPY equity capture (2026-12-14, demo /demo/ only, market open)

Read-only GETs plus ONE demo open POST, all under `/demo/`. Purpose: the
first executed *equity* fill (the earlier executed captures were BTC), giving
a real equity lot body at a session price.

- `open_equity_executed_response.json` — POST by-units `SPY` `AmountInUnits=1.0`,
  `Leverage=1`, no SL/TP args → 200 `{orderForOpen{...}, token}`; same
  shape as the BTC executed echo (orderID present, NO positionId, NO
  filled price/units, statusID 1, orderType 18).
- `portfolio_equity_executed.json` — the matching settle-read: ONE SPY lot,
  `units 1.0`, `openRate 708.9`, `amount 708.9`, `instrumentID 3000`,
  `leverage 1`, unarmed (`takeProfitRate 0.0`; `stopLossRate 0.0001` is
  **as-captured**, not scrubbed — only CIDs/tokens/orderIDs/positionIDs are
  scrubbed, rate fields are left verbatim, and 0.0001 is the same
  sentinel-class value the BTC probes showed, lot-varying).
  `portfolio_equity_executed.json` is therefore the **1.0-unit capture at
  708.90**. The separate SPY smoke run filled **0.0427 units at 708.73** —
  a different event (cohort-scaled by the live sizer), also real. Neither
  file contradicts the other: same instrument, same session, different
  sizes. Do not "correct" one to match the other.
- Neither fixture is asserted by a test yet: they are provenance for the
  executed-equity echo shape (spec §B.9(f) / resolver capture gate). The
  `instrumentTypeID == 10` crypto signal is NOT backed by anything in this
  tree — that row came from operator-side captures not committed here.

Verdicts: an executed equity fill reproduces the BTC shapes (`units` positive
for a buy, per-trade lot, no netting). Q3 mapping stays gated on the SL
sentinel question above; Q5 metadata gate unchanged. Leftover state is not
asserted here — the captured body is one lot as read at that moment, and no
close for it is retained.

## Short-side capture (2026-12-21, demo `/demo/` + market-data GETs)

Read-surface hunt: `/market-data/search` accepts extra `fields` and returns
`isBuyEnabled`, `isDelisted`, `isInternalInstrument`, `sector` beyond the
baseline triple.
A probe of ~1,900 candidate sell/short/trade field names returned NO
shortability or sell-permission field (only those four extra names).
`/market-data/instruments`, `/market-data/instruments/rates`,
`/market-data/exchanges`, `/market-data/instrument-types`,
`/market-data/stocks-industries`, `/trading/info/demo/portfolio` and
`/trading/info/demo/pnl` expose no shortability flag either. `search` and
`instruments` return `isDelisted:false` and `isBuyEnabled:true` for SPY/QQQ/IWM;
no sell-side booleans exist.

- `search_metadata.json` — live `/market-data/search?internalSymbolFull=<t>`
  with `fields=instrumentId,internalSymbolFull,displayname,isBuyEnabled,isDelisted`
  for SPY, QQQ, IWM (sanitized copy of the live response).
- `open_short_response.json` — unarmed short open: POST `/demo/market-open-orders/by-units`
  body `{InstrumentID:3005, IsBuy:false, Leverage:1, AmountInUnits:1}` on IWM
  -> 200 `{orderForOpen:{..., isBuy:false, amount:0.0, amountInUnits:1.0,
  stopLossRate:0.0, takeProfitRate:0.0, statusID:1, orderID:...}, token}`.
  Response shape matches the long open (no positionId/price; settle-read only).
- `open_short_armed_response.json` — armed short open on IWM with
  `StopLossRate=300.09` and `TakeProfitRate=249.18` echoed verbatim in the
  POST response (`isTslEnabled:false`, `statusID:1`).
- `portfolio_short_position.json` — settle read for that armed short: the
  position row is `isBuy:false`, `units:1.0` (positive), `openRate:267.94`
  (bid side), `stopLossRate:300.09` and `takeProfitRate:249.18` attached
  exactly as requested. The unarmed probe's row had `stopLossRate:401.84`
  (~1.5 x openRate, `isNoStopLoss:false`) — a short-side sentinel-class
  level, so the short level guard drops >=50%-away levels to `None`.
- `close_short_response.json` — POST `/demo/market-close-orders/positions/{positionID}`
  body `{InstrumentId:3005, UnitsToDeduct:null}` -> 200
  `{orderForClose:{positionID, instrumentID, orderID, orderType:19, statusID:1,
  CID, openDateTime, lastUpdate}, token}`; flat confirmed after settle lag.
  The short lot was closed by pid after the read; no leftover.
- `portfolio_short_queued.json` — closed-market short probe (Toyota 14646,
  Tokyo exchange closed): POST 200 `{orderForOpen:{isBuy:false,...}}`; after
  ~10s settle reads the order appeared in `ordersForOpen[]` with `statusID:11`,
  `isBuy:false`, `amountInUnits:1.0`, `amount`/`frozenAmount`,
  `totalExternalCosts`, `isNoTakeProfit:true`, `isNoStopLoss:false`, `lotCount`.
  DELETE `/demo/market-open-orders/{orderID}` cancelled it; no fill, flat.
  (A 3s read was still empty; queued visibility lagged ~10s in this probe.)

Leftover state: NONE from these probes (final portfolio read had only the
pre-existing long lots; no queued orders). All POST/DELETE were `/demo/` only;
token/account ids/orderIDs/positionIDs scrubbed to the usual dummies.

## Blocked-symbol short probes (2026-12-21, DBA / CRNT / IONS)

The three symbols the live strategies had blocked on the old blanket refusal
were tested on `/demo/` with qty 1, Leverage 1, `IsBuy:false`, inline SL/TP
(`bid x 1.12` / `bid x 0.93`):

| Symbol | Instrument | Probe | Observed |
|---|---|---|---|
| DBA | 3102 (ETF) | premarket 13:58Z | POST 200, queued `ordersForOpen[]` (`statusID:11`, `isBuy:false`, SL/TP 0.0 in queue), cancelled; no fill |
| DBA | 3102 | market open 14:30Z | POST 200 -> filled short `units:1.0`, `openRate:25.68`, `stopLossRate:28.76`, `takeProfitRate:23.88` exact; closed by pid ~10s |
| CRNT | 6411 (stock) | premarket/open 14:31Z, qty 1 | POST 200 but no position and no queued row after 25s (notional 2.31 — below minimum; no broker error); cleanup DELETE |
| CRNT | 6411 | market open 14:32Z, qty 10 | POST 200 -> filled short `units:10.0`, `openRate:2.31`, `stopLossRate:2.59`, `takeProfitRate:2.15` exact; closed by pid ~10s |
| IONS | 4084 (stock) | premarket 13:59Z | POST 200, queued `ordersForOpen[]` (`statusID:11`, `isBuy:false`, SL/TP 0.0 in queue), cancelled; no fill |
| IONS | 4084 | market open 14:31Z | POST 200 -> filled short `units:1.0`, `openRate:27.3`, `stopLossRate:30.58`, `takeProfitRate:25.39` exact; closed by pid ~10s |

No broker rejection and no per-symbol shortability difference appeared: all
three are shortable and attach inline SL/TP as exact levels when executed.
Premarket, DBA and IONS queue until regular hours (unlike IWM which filled
premarket earlier the same day — extended-hours eligibility is not exposed in
metadata). Final portfolio read matched the pre-probe long lots exactly; no
leftover orders/positions.

Fixtures: `open_short_dba_response.json`, `position_short_dba.json`,
`close_short_dba_response.json`, `open_short_crnt_qty1_response.json`,
`open_short_crnt_response.json`, `position_short_crnt.json`,
`close_short_crnt_response.json`, `open_short_ions_response.json`,
`position_short_ions.json`, `close_short_ions_response.json`.
