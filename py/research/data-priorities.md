# Data acquisition priorities — what to buy next

Notes, 2026-12-18. Question: we have fundamentals + FRED macro + 1h candles. What is
highest leverage to start trading professionally?

Ranked by alpha-per-dollar, not by glamour. Verified against the live schema this
session (row counts and dates are the audit, not the claim — re-check before acting).

---

## What we actually hold right now

| Layer | State |
|---|---|
| Candles | 201 tickers with data, native 1h, `symbol` table has 712 rows. Most core names start 2019-11. SPY back to 2004. |
| Fundamentals | 195,045 rows / 369 tickers, wide quarterly. `income` / `balance` / `cashflow`, 28 columns. **PIT-capable**: natural key includes `filed` + `form`, restatements kept as separate rows, so as-first-stated falls out of `filed <= bar_ts`. |
| Macro | 14 FRED CSVs in `assets/`: `dgs10`, `dgs2`, `t10y2y`, `hyspread` (2023+ only), `cpi`, `gdp`, `gdpc1`, `unrate`, `payems`, `indpro`, `tcu`, `bopgstb`, `vix`, `vix3m`. |
| Cross-section metadata | `symbol` has `conid`/`ticker`/`name`/`market`/`currency` only. **No sector / industry code.** |

## Tier 0 — fixes to what we already own (beat every purchase below)

1. **Survivorship-free universe.** All 201 tickers are still listed. No delisted names,
   no mergers, no bankruptcies. Every cross-sectional result (top-k, relative strength,
   momentum) is measured on winners only. Need: historical index membership *as-of* +
   candles for dead tickers. Biggest backtest→live gap there is.
2. **History depth.** Most names start 2019-11 → one regime (post-COVID, one bull leg
   with one drawdown). SPY's 40k rows prove the source goes back further. Take a core
   50 to 2010+; cheap, and converts "worked once" into "worked through 3 regimes".
3. **Sector / industry as-of.** No GICS/SIC in the DB. Without it we cannot tell whether
   a signal is a sector bet, cannot neutralize, cannot build a risk model.
4. **FRED revised-vintage lookahead.** `gdp`, `gdpc1`, `unrate`, `payems`, `indpro`,
   `tcu`, `cpi` are *final revised* series — backtesting a macro gate on them uses the
   number nobody had at the time (GDP revisions are large). Fix with ALFRED vintages
   (`realtime_start`). Market prints (`dgs10`, `dgs2`, `t10y2y`, `hyspread`, VIX) are
   fine as-is.

## Tier 1 — new data with real cross-sectional alpha

5. **Analyst estimates + revisions.** Consensus EPS/revenue, estimate changes, surprise.
   Historically the highest-IC public fundamental factor family: it gives the *expectation*
   the market prices, which statements alone never do. (FMP / Zacks / LSEG.)
6. **Single-name options.** IV surface (skew, term structure, front IV), open interest,
   put/call. VIX is an index — it says nothing about AAPL's own positioning. Skew + term
   structure is a positioning read that leads price and is orthogonal to everything here.
7. **Earnings calendar + surprise.** The date is the point: stops us trading into earnings
   unknowingly, enables event windows. Gap risk is exactly the "hold vs the episode"
   failure mode the review gate looks for.
8. **Short interest / borrow utilization / days-to-cover.** Crowding and squeeze risk,
   cheap, semi-monthly or monthly.
9. **Insider Form 4 + 13F holdings.** EDGAR — same source as our fundamentals, near-free.
   Clustered insider buys are among the few well-published equity anomalies.

## Tier 2 — cross-asset context (mostly cheap)

10. **Cross-asset set:** DXY, gold, copper/gold, MOVE, IG spread (we only have HY from
    2023), fed-funds futures implied path, 10y breakeven. Cheap, gives a risk-on/risk-off
    state that is not price-derived.
11. **Breadth internals — derive in-house, free.** Advance-decline, % above 200dma,
    new-high/new-low, breadth divergence: all computable from the candle DB we own.
    Do this *before* buying anything.
12. **Macro release calendar with timestamps.** Point-in-time "CPI printed 08:30" so event
    windows are exact.

## Tier 3 — execution realism (needed for "professional", not for signal)

13. **Quotes/spread history + slippage model.** 1h bars mean fill cost is unknowable.
    Per-symbol median spread + impact model covers large caps; tick data only if we go
    intraday/auction-level.
14. **Borrow rates + hard-to-borrow flags** — required the moment we short with size.

## Skip for now

- More technical indicators — already infinite, no added SNR.
- News / social sentiment scraping — weak SNR, hard to make PIT.
- Tick-level L2 — we trade 1h+ bars; cost dwarfs the gain.
- Alt data (satellite, card spend, …) — needs a team just to clean.

## Order of operations

1. History depth + delisted names + sector map (fixes, near-free).
2. Breadth internals from the existing candle DB (free, days of work).
3. ALFRED vintages for the revised macro series (correctness).
4. Buy **estimates+revisions** and **single-name options** — the two with documented,
   orthogonal alpha.
5. The rest only after the first strategy clears the SKILL validation gate on an
   unbiased universe.

**Trap to avoid:** adding 8 datasets while the universe is 201 current constituents. New
signals on a biased universe only refine a measurement error.
