# European stocks/ETFs — pass strategy backtest (2026-12-21)

Ad-hoc universe test of every strategy in `strats/pass/` on a European
stocks + ETFs universe. Candles were downloaded (30m base, the DB's single
stored cadence) and each strategy was run offline through `bt sweep` with a
grid override — no `strats/pass/*.json` file was edited.

## Summary

| strategy | Sharpe | Ann. return | MaxDD | Win | Trades | Scaled | Rejected | Skew | Kurt | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `mfi_pivotdiv_vixband` | 1.177 | 2.90% | -2.62% | 60.00% | 165 | 0 | 0 | 2.302 | 22.469 | ok |
| `vix_poc_gate_1h` | -0.646 | -4.27% | -20.88% | 39.15% | 751 | 0 | 0 | 0.631 | 7.871 | ok |
| `vwatr_sel29_topk8` | 0.414 | 3.31% | -11.57% | 56.68% | 397 | 36 | 5 | -0.189 | 4.187 | ADVISORY |

`Scaled`/`Rejected` non-zero ⇒ the run is **ADVISORY** across symbol
permutations (cash-cohort ordering); see AGENTS.md § Fills.

## Method

- **Universe file:** `universes/europe.json` — 145 resolvable European-suffix
  tickers (`.MI` `.L` `.DE` `.PA` `.AS` `.ST`) from the `symbol` table plus
  resolved liquid starters (`SAP.DE`, `ASML.AS`, `MC.PA`, `SIE.DE`, `NESN.SW`,
  `IWDA.AS`, `MEUD.PA`, `VWCE.DE`, `SXR8.DE`, `SWDA.L`).
- **Download:** `uv run ibkr data dl <SYM> --from 2024-01-01 --bar 30m` per
  symbol (serial, ~36 s/symbol). The gateway's history pacing made a
  2020-01-01 backfill of all missing symbols ~7 h, so the downloaded window
  starts 2024-01-01; the 31 already-stored Italian names keep their earlier
  history.
- **Venue alias fix (`src/data/venue.py`, `src/data/ibkr/lookup.py`):** the
  gateway serves Xetra ETFs under venue code `IBIS2` and London ETFs under
  `LSEETF`, while a series key only carries the shared suffix (`DE`, `L`).
  `IBIS2 → DE` / `LSEETF → L` (calendars `XETR` / `XLON`) were added and
  `select_listings` now accepts a candidate whose venue code derives the same
  series-key suffix family — that is what made `VWCE.DE`, `SXR8.DE` and
  `SWDA.L` resolvable. No other venue mapping changed.
- **Common window (from SQLite, not `data preview`):**
  `2023-12-29` → `2026-12-18` (2026-12-21/22 are incomplete sessions for most
  symbols, so the last full common trading day is 2026-12-18). Sweep overrides
  used `trading_start: "2023-12-29"`, `trading_end: "2026-12-18 23:59:59"`.
- **Sweep shape:** one combo, symbols wrapped in an outer list:
  `{"symbols": [[...]], "trading_start": ..., "trading_end": ...}`.
  `mfi_pivotdiv_vixband` has `benchmark_symbols: ["SPY"]` → `SPY` appended
  LAST (140 symbols). VIX is read from the FRED macro cache (`ctx.macro.vix`);
  no VIX ticker was added.
- **Gap check:** `--max-gap off` — European holiday gaps (Easter, Christmas)
  and sparse ETCs (`CPER.L` 3-week gaps) exceed the default 4-day gate.
- **Tested universe (139 symbols, exact list):**

```
A2A.MI, ACE.MI, AI.PA, AIGA.L, AMP2.MI, ANIM.MI, ARN.MI, ASC.MI, ASML.AS, AVIO.MI, AZM.MI, BAMI.MI, BC.MI, BDB.MI, BFF.MI, BFG.MI, BGN.MI, BMED.MI, BMPS.MI, BPE.MI, BRE.MI, BRNT.L, BRNT.MI, BTEC.L, BZU.MI, CALT.MI, CE.MI, CEM.MI, CIR.MI, CMB.MI, COM2.MI, COPA.L, CORN.L, CPER.L, CPR.MI, CRL.MI, CRUD.L, DAN.MI, DIA.MI, DIS1.MI, DLG.MI, ELN.MI, ENAV.MI, ENEL.MI, ENI.MI, EQQQ.L, ERG.MI, EUUS.MI, EWSP.L, F3T1.MI, FBK.MI, FCT.MI, FM.MI, G.MI, GHC.MI, GVS.MI, HER.MI, IBTA.L, ICOS.MI, IDTL.L, IF.MI, IG.MI, INW.MI, IP.MI, IRE.MI, ISP.MI, ITM.MI, IUMO.L, IVG.MI, IWDA.AS, JUVE.MI, LDO.MI, LTMC.MI, LUVE.MI, MAIRE.MI, MB.MI, MC.PA, MEUD.PA, MFEA.MI, MFEB.MI, MN.MI, MOL.MI, MONC.MI, NESN.SW, NEXI.MI, NGAS.L, NWL1.MI, OVS.MI, PHAG.L, PHIL.MI, PHN.MI, PIA.MI, PIRC.MI, PRY.MI, PST.MI, QDVA.DE, QDVF.DE, QDVG.DE, RACE.MI, REVO.MI, REY.MI, RWAY.MI, SAP.DE, SES.MI, SFER.MI, SFL.MI, SIE.DE, SL.MI, SOL.MI, SPM.MI, SRG.MI, STLAP.MI, STMPA.MI, SWDA.L, SXLB.L, SXLE.L, SXLP.L, SXLU.L, SXLV.L, SXLY.L, SXR8.DE, TEN.MI, TGYM.MI, TIP.MI, TIT.MI, TPRO.MI, TRN.MI, TXT1.MI, UCG.MI, UNI.MI, VWCE.DE, WBD.MI, WEAT.L, WIIT.MI, WMAT.L, WMAT.MI, XDEM.DE, XDEW.L, ZV.MI
```

### Symbols excluded from the tested universe (7)

- `EUNL.DE` — **no IBKR contract named `EUNL`** (gateway secdef search: `No symbol found`). The fund is iShares Core MSCI World UCITS ETF (Acc), ISIN `IE00B4L5Y983`; its IBKR listings are `IWDA` on AEB (conid 100292038 → `IWDA.AS`, already in the universe) and `SWDA` on LSEETF (conid 69169660 → `SWDA.L`, added to the universe instead).
- `YUBICO.ST` — resolved to conid 478483408 but the history fetch failed with HTTP 500 on every window (no candles stored).
- `AGRU.L` — resolved, but the history fetch fails (HTTP 500) and stored data stops at 2026-09-28 (737 rows) — stale/delisted.
- `OIL.L` — data starts 2026-06-17 (338 rows) — does not span the common window.
- `USMO.L` — data starts 2024-09-19 (1186 rows) and ends 2026-12-15 — does not span the common window.
- `GAS.MI` — data starts 2024-05-07 (6685 rows) — listed after the common window start.
- `OROX.MI` — data starts 2026-07-14 (1926 rows) — listed after the common window start.

## Per-strategy results

### `mfi_pivotdiv_vixband` — strategy_type `mfi_pivotdiv_dsl`

- Universe: 139 European symbols + `SPY` (benchmark, LAST) = 140.
- Common window: 2023-12-29 → 2026-12-18.
- Excluded: same 7 as above.
- Metrics: Sharpe **1.177**, annual return 2.90%,
  max drawdown -2.62%, win rate 60.00%,
  trades 165, scaled 0, rejected
  0, skew 2.302, kurtosis 22.469.
- Status: not advisory (no scaled/rejected fills). Tail risk is heavy
  (kurtosis 22.469).
- Saved result: `runtime/europe_test/result_mfi_pivotdiv_vixband.json` (sweep exit 0).

### `vix_poc_gate_1h` — strategy_type `vix_poc_dsl`

- Universe: 139 European symbols.
- Common window: 2023-12-29 → 2026-12-18.
- Excluded: same 7 as above.
- Metrics: Sharpe **-0.646**, annual return -4.27%,
  max drawdown -20.88%, win rate 39.15%,
  trades 751, scaled 0, rejected
  0, skew 0.631, kurtosis 7.871.
- Status: not advisory; negative Sharpe on this universe.
- Saved result: `runtime/europe_test/result_vix_poc_gate_1h.json` (sweep exit 0).

### `vwatr_sel29_topk8` — strategy_type `vwatr_div_dsl`

- Universe: 139 European symbols.
- Common window: 2023-12-29 → 2026-12-18.
- Excluded: same 7 as above.
- Metrics: Sharpe **0.414**, annual return 3.31%,
  max drawdown -11.57%, win rate 56.68%,
  trades 397, scaled 36, rejected
  5, skew -0.189, kurtosis 4.187.
- Status: **ADVISORY** — 36 scaled and 5
  rejected fills (cash cohort shortfall with a 139-name universe and the
  config's `initial_capital`).
- Saved result: `runtime/europe_test/result_vwatr_sel29_topk8.json` (sweep exit 0).

### `momo_breadth_div_us` — strategy_type `momo_breadth_div`

- **Not applicable to a European-only universe.** The strategy is a fixed
  pair: `strategy_params` requires `momo_sym=SPMO`, `breadth_sym=RSP`,
  `bench=QQQ` and seven US sector/commodity book legs (`XLE`, `XLB`, `CPER`,
  `UNG`, `USO`, `TLT`, `SLV`, `XLU`, `XBI`, `MTUM`, `XLV`, `XLY`, `UUP`,
  `DBA`) in the feed, or it dies with `KeyError: symbol ... not in TaContext
  feed`. A `symbols` override on a European name list cannot test it, and a
  forced run would only produce a bogus zero-trade result. No result saved.

## Current signals (`bt screen` on the override, offline)

Screen overrides (`trading_start 2023-12-29`, `trading_end 2026-12-18 23:59:59`,
`--max-gap off`) were written to `runtime/europe_test/screen_<cfg>.json`.

- `mfi_pivotdiv_vixband`:
- actionable signals: 3; held lots at window end: 10
  - signals: A2A.MI(close, score 1.0), STLAP.MI(close, score 0.8), ANIM.MI(long, score 0.8)
  - held: IWDA.AS(2026-12-15), QDVA.DE(2026-12-15), TEN.MI(2026-12-15), ANIM.MI(2026-12-14), ASML.AS(2026-12-14), DAN.MI(2026-12-14), DIA.MI(2026-12-11), ERG.MI(2026-12-10), IUMO.L(2026-12-10), IVG.MI(2026-11-25)
- `vix_poc_gate_1h`:
- actionable signals: 12; held lots at window end: 27
  - signals: EQQQ.L(long, score 0.8), IDTL.L(short, score 0.8), NESN.SW(short, score 0.8), TRN.MI(close, score 0.8), IG.MI(short, score 0.8), QDVA.DE(long, score 0.8), REVO.MI(long, score 0.8), TGYM.MI(short, score 0.8), BZU.MI(short, score 0.8), IVG.MI(close, score 0.8), ZV.MI(short, score 0.8), AZM.MI(close, score 0.8)
  - held: EQQQ.L(2026-12-21), IDTL.L(2026-12-21), NESN.SW(2026-12-21), IG.MI(2026-12-18), QDVA.DE(2026-12-18), REVO.MI(2026-12-18), TGYM.MI(2026-12-18), BZU.MI(2026-12-17), ZV.MI(2026-12-17), AI.PA(2026-12-15), SRG.MI(2026-12-15), SXLP.L(2026-12-15), SXLU.L(2026-12-14), ACE.MI(2026-12-11), MC.PA(2026-12-11), SXLY.L(2026-12-11), UCG.MI(2026-12-10), GVS.MI(2026-12-09), JUVE.MI(2026-12-08), G.MI(2026-12-07), CALT.MI(2026-12-04), FM.MI(2026-12-04), ARN.MI(2026-12-03), UNI.MI(2026-12-03), COM2.MI(2026-12-01), PHIL.MI(2026-11-26), DIS1.MI(2026-11-10)
- `vwatr_sel29_topk8`:
- actionable signals: 0; held lots at window end: 5
  - held: FCT.MI(2026-12-08), AMP2.MI(2026-12-07), CPR.MI(2026-12-01), SPM.MI(2026-12-01), RACE.MI(2026-11-04)

## Conclusion

- **`mfi_pivotdiv_vixband` is the only strategy that holds up on the European
  universe** — Sharpe 1.177, positive return, tiny drawdown
  (-2.62%), 165 trades, 60.00% win rate,
  no scaled/rejected fills. Return is modest (2.90%/yr) and
  kurtosis is high (22.469), so the equity curve is thin-tailed in
  count but fat in outliers.
- **`vix_poc_gate_1h` fails here** (Sharpe -0.646, max DD
  -20.88%, 751 trades, win rate 39.15%). Its
  VIX gate + 1h POC logic was tuned on US names; the European session/hours and
  much thinner liquidity produce the negative result.
- **`vwatr_sel29_topk8` is marginal and advisory** (Sharpe 0.414)
  with 36 scaled / 5 rejected fills — with 139 names and a small
  capital base the cohort scaling changes the result, so the number is not solid.
- **`momo_breadth_div_us` is not applicable** (US fixed-pair legs).
- Current signals are spread across liquid names (ASML.AS, IWDA.AS, NESN.SW,
  QDVA.DE, TEN.MI, ANIM.MI, DAN.MI, RACE.MI, CPR.MI, SPM.MI, FCT.MI, AMP2.MI);
  the Italian names dominate because they are 103 of the 139 tested symbols.
  No action was taken on any signal — this is a report only.
