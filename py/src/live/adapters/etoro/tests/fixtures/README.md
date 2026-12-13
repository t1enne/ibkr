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
