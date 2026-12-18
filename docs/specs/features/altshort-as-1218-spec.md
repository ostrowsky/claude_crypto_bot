# AS: long BTC, short a basket of alts (an approach seen in profitable public accounts)

Date 2026-12-18. App: trader (`trader/`). Research only, no orders. Operator request: find what earns the public leaders their
income and study what can be moved into the project. Source of the idea: public Hyperliquid accounts and vaults
(report `docs/reports/2026-12-18-leader-strategies.md`). Written before any result of this test.

## 1. Why it is a new question
- H-A shorted the past leaders against an equal-weight LONG of the same alts. H-B shorted only perps 2-60 days old. N8, S1, XSMOM
  were long only. Nobody here tested the plain structural spread "BTC up more than alts", which several leaders hold.
- **Disclosure:** it is already known that in 2023-2025 BTC gained 278% while the equal-weight alt market lost 51%
  (S1 spec). So the exploration window is NOT a fair test: a positive result there is expected and proves nothing. It can only
  kill the idea (funding, squeezes, one good year) and give the variance for the power of a fair window.

## 2. Rule (frozen)
- Universe of day i: `hype_short.universe` (perp age >= 30 days, top 100 by turnover before i, >= 50 names), without BTC.
- Every 7 days at the daily close: short the whole universe equally, long BTC; gross exposure 1 (no leverage beyond equity).
  - **AS_EQ:** 1/2 long, 1/2 short.
  - **AS_BETA:** long = b/(1+b), short = 1/(1+b), b = slope of the basket on BTC over the past 60 days (`beta_past`).
- Between rebalances quantities are fixed; a delisted perp closes at its last price. No stops.
- Costs: perp taker 0.05% + calibrated slippage by turnover bucket; sensitivity 8 and 20 bp. Funding on both legs.
- Engine: `_Book`, `build_panel`, `cost_fn`, `_summary` of `hype_short.py`.

## 3. Decision
- Exploration 2023-03-01..2025-12-31. 2 candidates, alpha 0.025 each, circular blocks of 20 days.
- **STOP** if for both: lower bound <= 0, or any of the three years <= 0, or max drawdown deeper than -35%.
- Otherwise report the power on 2020-07..2022-12 (perps, never opened) at half of the explored effect. Opening that window is
  the operator's decision. 2026 is not opened.

## 4. Tests (before code) -- `trader/test_altshort.py`
1. Weights: gross 1 after a rebalance; AS_EQ half / half; AS_BETA long = b/(1+b); BTC never in the short basket.
2. Alts flat and BTC +x% earns x%/2 on AS_EQ; everything moving together earns 0.
3. Positive funding on alts is received by the short, on BTC is paid by the long.
4. Future prices do not change past results. 5. Costs reduce the result; money is conserved. 6. The file runs as a script and reads the main checkout's data store.

## 5. Results

**STOP, exploration 2023-03..2025-12, 1 037 days (`docs/audit/results/AS_EXPLORE.json`).**

| | R, %/day (97.5%) | 2023 / 2024 / 2025 | max drawdown | corr with BTC |
|---|---|---|---|---|
| AS_EQ | +0.093 [-0.001, +0.175] | +0.058 / +0.073 / +0.143 | -21.3% | -0.24 |
| AS_BETA | +0.080 [-0.002, +0.151] | +0.051 / +0.090 / +0.094 | -19.5% | +0.01 |

Both miss only the first condition, by 0.001-0.002. The bound is not relaxed: this window favours the idea by construction (§1).
Not shown, NOT refuted. Power on 2020-07..2022-12 at half the effect is 13%, so that window would not settle it. Funding costs
~0.02 %/day; slippage is not the problem. The window stays closed. Two failed starts before the result (import path, data
path) printed no numbers.
