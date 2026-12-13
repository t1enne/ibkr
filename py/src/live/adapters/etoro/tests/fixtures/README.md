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
