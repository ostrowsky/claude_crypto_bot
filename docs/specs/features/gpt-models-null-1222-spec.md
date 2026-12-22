# GPT's models B, D, D+QVK and B-via-D+RV against two null controls (2026-12-22)

Written before any result. Rules TH-01, TH-03, TH-04, TH-05, TH-08, TH-12, TH-13. Research only: public prices on disk, no order,
no bot module imports it. The operator asked for the check on 2026-12-22 and allowed using GPT's rules read before 2026-12-18.
`gpt_crypto_bot` itself is not opened.

## 1. Question

P6's share of early entries turned out to be geometry (15.5% on real bars, 15.8% on shuffled ones). Is the same true of GPT's other
models, and do they earn more than random bars in the same position?

## 2. Rules

Bars 4h, buy at the open of bar e, last known bar j = e - 1; sd = daily sigma, low = causal running low (`p6_core`).

| part | rule | source |
|---|---|---|
| **B** | 2 <= bars since low <= 12; rise from low 0.25..1 sd; two higher lows in a row; close above each of the last 3 closes; one signal per low; at least 6 bars after the previous B; no P6 signal at e-5..e | exact |
| **D** | every P6 or B signal is scored at 0, 4, 8, 12, 24 h; buy at the first score rank >= 2/3; at 0 h P6 needs >= 5/6 and B may not buy | exact |
| score | ridge logistic for "early entry", penalty 10, refitted each January on labels already resolved (>= 500, >= 20 per class); rank = percentile among earlier scores of the same subtype and hour | procedure exact, **features partly mine** |
| Q | trades open before the bar <= their median over the previous 180 bars | from the report |
| V | sd <= 4% | exact |
| K | correlation with every other coin held <= 0.50 over 84 bars (>= 42 common) | from the report |
| R | upper half of the signals of the same bar by priority | **priority is not described: the score rank is used** |

Features of the score (25): source flags (2), sd, ATR/price, moves over 1, 3, 6, 18, 42 bars, age of the low, gain, earlier peak, required rise,
remaining rise, share of volume on rising bars, volume change, range, place in the range, slope of lows, distance to the 7-day mean, gain and drawdown since the
first signal, 24-h move minus BTC, BTC missing, hour of the check. So **D is a re-creation, not GPT's model**. Filters act inside each model's own
stream. Exit for all: exit B (`p6_depth.exit_b`), 0.15% a side.

## 3. Data

`experiment_p6_newdata.own_pairs`, bars before 2024-01-01 only, entries 2018-01-01..2023-11-01. **2024-2026 is not read.**

## 4. Controls

a) **Shuffled worlds, 20.** Bars (o, h, l, c relative to the previous close, with volume) are permuted inside 60-day calendar blocks. All coins get the
   same permutation, so that correlations stay (K, Q and BTC would otherwise be meaningless; this differs from `p6_null.shuffle`). The whole procedure, with the yearly
   refit, runs in each world.
b) **Same-position bars.** For each signal the 20 nearest bars of the same month and other coins by turnover, distance from the low in sd, age of the low and sd; every
   11th bar, not within 0..6 bars after a signal of the model; same exit. Money = trade minus the market basket over the same hours, bought once and held (main) and rebalanced. Balance
   should be within 0.1 sd on each axis; otherwise it is stated beside the result.

Main number: money of the signals minus money of their controls, intervals by months. The same number in the shuffled worlds shows the bias of the method.

## 5. Decision, for each of the 4 models

- **KEEP**: lower bound of (b) > 0 at 1 - 0.05/4, and (b) is above all 20 shuffled worlds.
- **CLOSED**: lower 95% bound of (b) <= 0 and the early share is not above all 20 shuffled worlds.
- **NOT_SHOWN**: anything else. No new filter and no look at 2024-2026.

Early and full-cycle shares are reference only. Before 2024 GPT reported (its exit): B 13.2% early, D 20.8% on 14 719 trades, D+QVK 22.3% on 238.
These are printed beside ours as a fidelity check. Nothing is tuned to them.

## 6. Limits

2018-2023 was seen by GPT and by us, so a KEEP is not a confirmation. For small samples the detectable effect is printed (2.8 x SE).
Rollback: delete `trader/gpt_models.py`.

## 7. Result (2026-12-22): all four CLOSED

Commit of the rules 71c5113, before the run. Money = pp a trade, signals minus same-position bars, against the buy-and-hold basket.

| model | trades | early | early, shuffled mean (min..max of 20) | net a trade | money minus control, 95% | rebalanced basket |
|---|---:|---:|---:|---:|---:|---:|
| B | 20 339 | 13.2% | 14.1% (11.7..15.8) | +0.16% | +0.08 [-0.22, +0.41] | +0.11 |
| D | 13 461 | 20.1% | 20.4% (17.1..22.8) | +0.71% | +0.10 [-0.26, +0.44] | +0.14 |
| D+QVK | 173 | 23.1% | 21.8% (10.5..35.6) | +1.13% | -1.39 [-3.47, +0.17] | -1.43 |
| B via D+RV | 1 436 | 21.1% | 23.7% (17.6..26.8) | +0.31% | +0.03 [-0.65, +0.60] | +0.03 |

- **D raises the early share from 13% to 20% and does the same on shuffled bars.** The score picks bars near a low; it does not foresee a rise.
- Fidelity: GPT before 2024 had B 13.2%, D 20.8%, D+QVK 22.3% (238 graded). Ours: 13.2, 20.1, 23.1 (169 graded). D remains a re-creation.
- Full cycles: B 3.4% (shuffled 3.4), D 5.2 (4.9), D+QVK 4.1 (4.6), B via D+RV 5.2 (5.2).
- Ruled out at 95%: a gain above +0.41 (B), +0.44 (D), +0.60 (B via D+RV), +0.17 pp (D+QVK, but only 173 trades in 25 months).
- D+QVK earned +1.13% a trade while bars in the same position earned more.

Checks after the result (post hoc, no verdict depends on them):
- Balance missed 0.1 sd: position by 0.13-0.16 in all, sigma by 0.21 (D+QVK) and 0.30 (B via D+RV). With controls limited to sigma <= 4% the sigma gap falls to
  0.04 and 0.07 and the money is -1.33 [-3.51, +0.40] and -0.01 [-0.64, +0.56].
- Gains capped at +100% on both sides: B +0.02, D +0.03.
- **The shuffled-world money range is not usable** (B -1.8..+4.7): capping trades does not remove it, so it comes from the buy-and-hold basket. Probable cause, not traced: a
  collapsed coin that multiplies again in a shuffled order. It enters only the KEEP rule, which no model reached.
- D's labels are "early entry", so the model learns geometry by construction. A score trained on money was not tested here.

A second full run gave the same result file, field by field.
