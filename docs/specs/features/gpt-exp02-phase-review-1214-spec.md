# GPT EXP-02 review: phase-robust inference, beta and costs (2026-12-14)

Status: pre-registered 2026-12-14, before any of the statistics below were computed.

## 1. Why

The gpt_crypto_bot project (separate bot, read-only for us) reports E4 Clean35 (+138.67 USDT)
and H09 (+158.01 USDT) over 2 590 days from 100 USDT as its best policies. Every choice behind
them (E4, the 8% / 48 h trail, threshold 35, the leveraged-token filter, H09) was made on ONE
decision schedule: phase 0 (00:05, 03:05, ... UTC). Its own H11 replays the same frozen models on
six phases (0/30/60/90/120/150 min) and six entry delays (5..30 min). Phase 0 is therefore the
development sample; phases 1..5 are the only check the history still offers.

Questions:
- Q1. Averaged over phases, does E4 Clean35 or H09 beat holding USDT? Does H09 beat Clean35?
- Q2. On the claimed phase-0 series, is the daily PnL alpha or exposure to BTC and the alt market?
- Q3. Does Q1 survive realistic costs for the coins traded (35 / 44 bp round trip)?
- Q4. Why do all 12 scenarios at phase 120 end near −85 USDT?

## 2. Disclosure: what was already seen

On 2026-12-14, before this spec, from `validation09/timing.csv` (totals only):
- totals averaged over the 36 phase × delay scenarios, carry: Clean35 −1.71, H09 −5.07; fixed: +26.79, +16.31;
- per-phase totals of the same;
- strict H09 − Clean35 positive in 9 of 36 scenarios;
- H09 phase-0 net by order size, top-12 trade concentration;
- the worst single trades at phase 120 / delay 5 (max loss −5.06 USDT).

Not seen: any per-block statistic, interval, beta regression, cost re-pricing or ruin path.

## 3. Data (read-only, `D:\Projects\gpt_crypto_bot\apps\binance_demo_bot\.runtime\`)

- `exp02/validation09/timing-windows.csv`: strict 14-day net per block for 36 cases
  `time-<p>-<d>`, p = phase index 0..5 (×30 min), d = delay index 1..6 (×5 min), Clean35 (`base`)
  and H09 (`h09`). Empty = unknown (missing held bar).
- `exp02/validation09/time-<p>-<d>-{Clean35,H09}.gz`: journals; `carry.daily` = 2 590 daily
  equities from 2019-11-01; `strict[i].orders[].fills` = [bar, price, qty, fee, quote volume].
- `exp02/timing/btc.npy`: BTCUSDT 5m [open time ms, close].
- `exp02/timing/s<sid>.npz` (`u`, `r`): 3 h return of pair `sid` ending at 30-min slot `u`,
  slot time = 1572566400 + (u − 1440) × 1800 s. Symbol of `sid` from
  `exp01-economic/h04-results/symbols.json`.

The SHA256 of every input file is recorded in the result.

## 4. Pre-registered analyses

Bootstrap everywhere: circular block bootstrap, 19 999 draws, seed 27011, percentile 95% CI.
Verdict per estimate: **SHOWN** if the lower bound > 0, **NEGATIVE** if the upper bound < 0,
**NOT_SHOWN** otherwise. No threshold, window or policy is chosen after seeing the results.

### R1. Phase-robust strict inference (primary)

- Unit: start block b (185 blocks of 14 days).
- Estimand: X_b = mean over the six phases p of strict net at delay 5 min (d = 1).
- Blocks kept: those with all six phases known, for both policies (one common set).
- Series: Clean35, H09, H09 − Clean35. Block length 4 starts (EXP-02 convention).
- Secondary, same rules:
  - mean over all 36 (p, d) cells, blocks with all 36 known;
  - phase effect D_b = X_b(p0) − mean of p1..5, for each policy. D SHOWN means phase 0 is better
    than the other phases. It cannot tell a real time-of-day effect from selection on phase 0;
    reported, not acted on.
- **E4 is phase-robust** only if R1 Clean35 is SHOWN. **H09 adds value** only if R1 H09 − Clean35
  is SHOWN.

### R2. Beta decomposition of the daily PnL

- y_t = equity_t − equity_{t−1}, USDT, from `carry.daily` (equity_{−1} = 100).
- Series: phase 0 / d 1 Clean35 and H09 (the claimed series), and the mean of y_t over the six
  phases at d 1.
- Factors, % per UTC day:
  - BTC = close at 24:00 / close at 00:00 − 1, from `btc.npy`;
  - ALT = equal-weight mean of daily returns of pairs not leveraged by the S1 rule. A daily return
    is the product of the eight non-overlapping 3 h returns ending at 03:00 .. 24:00 UTC, all
    eight required. The day needs ≥ 30 pairs. S1 rule: base ends with UP / DOWN (or BULL / BEAR)
    and root + the other suffix exists in the universe.
- Model: y = a + b_alt·ALT + b_btc·BTC, OLS; days with any value missing dropped.
- Bootstrap block 20 days.
- **Alpha** is shown only if a is SHOWN.

### R3. Costs

- R1 primary re-priced at 35 and 44 bp round trip: per strict block, subtract
  (c − 22) / 2 / 10⁴ × |qty| × price for every fill.
- This ignores path effects (later sizes, daily gate, slot), disclosed as an approximation.
- Verdicts as R1.

### R4. The phase-120 ruin (descriptive)

For the 12 phase-120 carry journals: minimum equity and its date, date of the last buy, number of
buys, equity at the end. Is −85 a single event, or a capital floor below which no order fits?

## 5. What a result changes

Nothing in our bot or trader. This is an external review: its output is the report to the
operator. If R1 Clean35 is SHOWN, E4 becomes a candidate for our own pre-registered test on the
unopened 2026 window; otherwise it is recorded in `already_tried_trader.jsonl` as not shown.

## 6. Files

- `trader/review_gpt_exp02.py`: pure functions plus `run()`. Output:
  `trader/runtime/experiments/GPT_EXP02_REVIEW.json`.
- `trader/test_review_gpt_exp02.py`: tests written from this spec before the code.

## 7. Results (2026-12-14, one run, `trader/runtime/experiments/GPT_EXP02_REVIEW.json`)

Units: USDT per 14-day block from 100 USDT. Brackets: 95% circular block bootstrap (19 999, seed 27011).

**R1 (primary), 172 blocks with all six phases known, delay 5 min:**

| series | mean | 95% CI | verdict |
|---|---|---|---|
| Clean35 | +0.163 | [−0.253, +0.574] | NOT_SHOWN |
| H09 | +0.045 | [−0.299, +0.387] | NOT_SHOWN |
| H09 − Clean35 | −0.118 | [−0.268, +0.024] | NOT_SHOWN (one-sided p = 0.945) |
| phase 0 − rest, Clean35 | +0.637 | [−0.026, +1.350] | NOT_SHOWN |
| phase 0 − rest, H09 | +0.779 | [+0.165, +1.439] | SHOWN |

- Per phase on the same blocks, Clean35 / H09:
  - 0: +0.694 / +0.694
  - 30: +0.244 / +0.066
  - 60: +0.153 / +0.219
  - 90: −0.043 / −0.156
  - 120: −0.255 / −0.480
  - 150: +0.185 / −0.071
- All 36 cells (170 blocks): Clean35 +0.163 [−0.253, +0.574], H09 +0.053 [−0.296, +0.394],
  H09 − Clean35 −0.110 [−0.258, +0.030].
- Verdict: **E4 is not phase-robust; H09 adds nothing.** Phase 0 is better than the other phases.
  For H09 the interval excludes zero. This is the signature of selection on phase 0; a real
  time-of-day effect is not excluded, but phases 60 and 120 are also hour-aligned and disagree.

**R3, costs (path effects ignored):**

| cost | Clean35 | H09 | H09 − Clean35 |
|---|---|---|---|
| 35 bp | −0.030 [−0.449, +0.380] | −0.110 [−0.458, +0.233] | −0.079 [−0.228, +0.063] |
| 44 bp | −0.164 [−0.586, +0.247] | −0.217 [−0.569, +0.127] | −0.053 [−0.201, +0.089] |

All NOT_SHOWN; every point estimate is below zero.

**R2, daily PnL on BTC and the equal-weight alt index:**
- Data: 2 555 days, 731 non-leveraged pairs. Coefficients: alpha in USDT/day, betas in USDT per 1% move.

| series | alpha | b_alt | b_btc | alpha verdict |
|---|---|---|---|---|
| Clean35 phase 0 | +0.0438 [+0.0015, +0.0871] | +0.142 [+0.113, +0.175] | +0.003 | SHOWN (nominal) |
| H09 phase 0 | +0.0530 [+0.0104, +0.0972] | +0.124 [+0.097, +0.153] | +0.004 | SHOWN (nominal) |
| Clean35, mean of 6 phases | −0.0118 [−0.0351, +0.0115] | +0.137 [+0.123, +0.152] | +0.010 | NOT_SHOWN |
| H09, mean of 6 phases | −0.0102 [−0.0297, +0.0092] | +0.112 [+0.098, +0.124] | +0.009 | NOT_SHOWN |

- The phase-0 alpha is a single selected series with a nominal interval; it is not corrected for
  the choice of phase.
- Averaged over phases, the policy is exposure to the alt market, about 0.14 USDT per 1%, i.e. a
  ~14 USDT alt position, with alpha ≈ 0.
- **Alpha is not shown.**

**R4, phase 120:**
- There is no single catastrophic trade; the worst trade is about −5 USDT. Losses outweigh gains
  steadily: Clean35 at delay 5 min −745 vs +675.
- Final equity sits at the capital floor below which the next minimum order no longer fits:
  - Clean35 ≈ 28–30 USDT (one 30 USDT order), net −70..−72;
  - H09 ≈ 15 USDT (a 15 USDT order) at delays 20–30 min, net −85; ≈ 29–34 USDT at delays 5–15 min.
- The "−85 everywhere" read on 12-14 was imprecise: Clean35 ends near −70, H09 at −65..−85. It is
  ruin by attrition, not an accounting artifact.
- A field `last_buy_block_start` computed from `j` gave dates in the 27th century: `j` is not a
  block index. It was removed and the run repeated; no statistic used it.

**Outcome:**
- E4 Clean35 and H09: not shown, recorded in `docs/audit/results/already_tried_trader.jsonl`.
- No 2026 test of E4 here: gpt_crypto_bot has already looked at 2026 (+2.72 USDT for Clean35 over
  337 days), so for E4 that window is not unopened.
