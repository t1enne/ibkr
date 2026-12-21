# eToro short-order shape and shortability gate

Captured 2026-12-21 on the eToro **demo** account (`/demo/` only). Sanitized
fixtures live in `src/live/adapters/etoro/tests/fixtures/` (details in that
directory's `README.md`).

## Evidence summary

| Surface | Result |
|---|---|
| `/market-data/search` with extra `fields` | Returns `isBuyEnabled`, `isDelisted`, `isInternalInstrument`, `sector`; NO sell/shortability field (probed ~1,900 candidate field names). |
| `/market-data/instruments`, `/market-data/instruments/rates` | Fixed metadata/marks shape; no short/sell field. |
| `/market-data/exchanges`, `/instrument-types`, `/stocks-industries` | Reference lists only. |
| `/trading/info/demo/portfolio`, `/trading/info/demo/pnl` | Account/positions/PnL; no preflight shortability flag. |
| Demo POST `.../market-open-orders/by-units` with `IsBuy:false` | **Accepted and filled** on IWM (3005): short position `isBuy:false`, positive `units`, `openRate` = bid. |
| Demo POST on closed-market instrument (Toyota 14646) | Accepted; appears ~10s later in `ordersForOpen[]` (`statusID:11`, `isBuy:false`), cancellable by DELETE. |
| Demo close `/market-close-orders/positions/{pid}` | Same `orderForClose` shape for a short lot; close-by-pid flat-confirmed. |

## Request / response shape (short)

Open by units (unarmed):

```json
{
  "InstrumentID": 3005,
  "IsBuy": false,
  "Leverage": 1,
  "AmountInUnits": 1
}
```

Armed open adds inline `StopLossRate` / `TakeProfitRate` exactly like a long;
on the captured short IWM lot both levels attached verbatim
(`stopLossRate=300.09`, `takeProfitRate=249.18` around `openRate=267.94`).
The harness's existing `_open_body` already emits this shape (`IsBuy` is
`action is long`).

Response is the long shape: `{orderForOpen:{..., isBuy:false, amount:0.0,
amountInUnits, leverage, stopLossRate, takeProfitRate, orderID, orderType:18,
statusID:1, CID, openDateTime, lastUpdate}, token}` — no `positionId` or fill
price; attribution is settle-read only (`portfolio` GET), identical to long.

Short position row (settle read): same fields as a long lot with
`isBuy:false`, `units` positive, and an unarmed `stopLossRate` that is a
sentinel-class value (~1.5x `openRate`, `isNoStopLoss:false`). The existing
level guard drops direction-wrong/too-far levels; the short branch drops
>=50%-away levels so this sentinel cannot read as a stop.

Close by pid: `POST /trading/execution/demo/market-close-orders/positions/{pid}`
with `{"InstrumentId": 3005, "UnitsToDeduct": null}` -> 200
`{orderForClose:{positionID, instrumentID, orderID, orderType:19, statusID:1,
CID, openDateTime, lastUpdate}, token}`; the existing pid-only close path is
unchanged (modelled close price uses ask for a short).

## Gate implemented

eToro exposes NO preflight shortability / sell-permission signal. The adapter
therefore uses the safest proven gate:

1. Shorts pass the same fail-closed open validation as longs (market-only,
   positive qty/ref price, required finite `cash_bound`) and the same Q5
   resolver (seed-legal stored mapping source + live search/instruments anchor)
   and pre-POST price-sanity guard.
2. A short-only metadata check reads live search with the captured tradability
   fields and refuses before any POST unless the anchor agrees and the row
   carries boolean `isDelisted:false` and `isBuyEnabled:true` (absent or
   non-bool flags refuse; delisted or buy-disabled refuse).
3. Broker response is authoritative for per-instrument shortability: a 4xx
   rejection maps to `REJECTED` (no fill, no retry); an ambiguous/transport/
   bad-fixture reply goes through the existing GET-only settle poll and only
   becomes a fill if exactly one new same-instrument short lot appears —
   otherwise `UNRESOLVED`. `IsBuy:false` is never inferred to be a fill from
   the POST echo.

This is as far as the evidence goes: shortability per instrument is NOT
provable preflight from any read surface; `isBuyEnabled`/`isDelisted` prove
exchange tradability flags only. Non-shortable instruments can still be
rejected by the broker at POST, which the adapter reports cleanly as
`REJECTED`.

## Blocked-symbol verification (DBA, CRNT, IONS)

All three previously blocked strategy symbols were tested on the demo account
with `IsBuy:false`, Leverage 1 and inline SL/TP, then closed by pid:

- **DBA** (3102): premarket POST queued in `ordersForOpen[]` (`statusID:11`,
  `isBuy:false`, SL/TP 0.0 while queued), cancelled; at 14:30Z market open the
  same order filled `units:1.0`, `openRate:25.68`, SL `28.76`, TP `23.88`
  (exact), closed by pid.
- **CRNT** (6411): qty 1 at 2.31 notional returned POST 200 but produced no
  position and no queued row (below minimum; no error body); qty 10 at 2.31
  filled `units:10.0`, `openRate:2.31`, SL `2.59`, TP `2.15` (exact), closed by
  pid. No shortability rejection.
- **IONS** (4084): premarket POST queued (`statusID:11`, `isBuy:false`),
  cancelled; at 14:31Z filled `units:1.0`, `openRate:27.3`, SL `30.58`, TP
  `25.39` (exact), closed by pid.

No per-symbol shortability difference or broker rejection was observed; the
gate above stays unchanged. Premarket queueing vs immediate fill depends on
instrument extended-hours eligibility, which is not exposed in metadata (IWM
filled premarket earlier; DBA/IONS queued until 14:30Z). Final account read
matched the pre-probe long lots exactly with zero queued/close orders left.
