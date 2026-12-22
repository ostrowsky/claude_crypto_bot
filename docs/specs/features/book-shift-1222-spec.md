# One-day shift of the coin's own order book towards bids: money against same-position bars (2026-12-22)

Goal (operator, 2026-12-16): enter a multi-day rise at its start, leave at its end. Operator's "yes, check" of 2026-12-22.
Written before any money figure for this feature was computed. No order, no key, no change of the signal bot, no download.

## 1. What is known, and why this is not a clean test
After the failed look at the depth model (`p6-own-depth-1220-spec.md` section 7) one of six features had the same sign in 2023, 2024 and 2025:
`net_1d`, +4.4 / +3.0 / +1.7 pp of EARLY share, top third against the rest of P6 signals. It is post hoc, and the early share is mostly
closeness to a low (`p6-matched-control-1221-spec.md`). 2023-2025 have been read many times. So a pass here is a reason to ask the operator
for one look at 2026, never a proof. 2026 bars are not read: bars are cut at 2026-01-01, an open trade closes at its last price.

## 2. Feature and choice
`net_1d` = ln(bid now / bid a day before) - ln(ask now / ask a day before), depth within 1%, means of the last 24 hours and of the 24 hours
before them, only hours closed at or before the fill (`p6_depth.features`, unchanged).
**Selected** = at or above the 2/3 quantile of the same population's values in the previous 180 days (at least 200 values, otherwise the entry
is left out). No other threshold, window or level is tried.

## 3. Two populations, entries 2023-02-01 .. 2025-10-31
- **P**: P6 signals on perps with depth files, where the feature was noticed. P6 stays dropped as a base; this is only the check of the finding.
- **G**: ordinary bars of the 30 liquid perps with a continuous depth record (every 11th 4h bar, not within 6 bars after a P6 signal). The
  feature was never read on them for multi-day trades. Their list was chosen by later turnover, so G is judged mainly inside itself (2 below).
The depth days around P6 signals are not used for G: they were downloaded because a signal followed, which looks ahead.

## 4. Money and criterion
Exit B, costs 0.3% a trade, minus the held equal-weight market over the same bars (rebalanced shown beside). Each entry minus the mean of its 20
nearest ordinary bars of the same month and other coins by turnover, distance from the low, age and volatility (`p6_null`); the controls are
chosen without looking at their book. 97.5% intervals (two populations), whole months resampled.
A population **ADVANCES** if all hold:
1. selected minus same-position bars: lower bound > 0;
2. selected minus rest, each net of its same-position bars: lower bound > 0;
3. (1) keeps a positive mean when the last 24 h return is added to the matching (else the book only repeats the price);
4. the matching is close: selected and rest differ from their controls by at most 0.10 sd on each of the four variables. Added before the run: a
   test with few candidate bars showed that loose matching passes the distance from the low off as an effect.
**ADVANCE** if any population advances: ask for one 2026 look. Otherwise **CLOSED**: no other window, level or threshold of this feature on
these years. The detectable effect (80% power) is published, so "closed" is not read as "refuted" below it.

## 5. Results: CLOSED (2026-12-22, `BOOK_SHIFT.json`, second run compared field by field)
Percent a trade, 97.5% intervals by months, 2023-02..2025-10; usable entries start after 200 earlier values.

| | P: P6 signals | G: ordinary bars of 30 liquid perps |
|---|---|---|
| entries (selected) | 8 764 (3 045) | 12 809 (4 277) |
| selected minus same-position bars | +0.35 [-0.27, +1.04] | +0.52 [+0.14, +0.91] |
| rest minus same-position bars | +0.28 [-0.31, +0.93] | +0.65 [+0.34, +0.97] |
| **selected minus rest** | **+0.07 [-0.56, +0.79]** | **-0.13 [-0.51, +0.23]** |
| selected minus market | +0.12 [-0.47, +0.78] | +0.45 [-0.09, +1.02] |
| selected, net | -0.10 [-3.16, +3.31] | -0.06 [-2.32, +2.49] |
| early share, selected / rest | 18.9% / 16.4% | 9.2% / 10.3% |
| selected excess 2023 / 2024 / 2025 | +1.45 / +0.65 / -0.33 | -0.11 / +1.17 / +0.16 |

- The early-share finding repeats on P (+2.5 pp) and carries no money. On bars where it was never read it has the opposite sign.
- G beats its controls with AND without the shift, so that is not the book. The 30 coins were chosen by later turnover, which favours them.
- Detectable effect of selected minus same-position bars (80% power): 0.90 pp on P, 0.53 pp on G. An effect of the book above ~0.8 pp on P and
  ~0.25 pp on G is outside the intervals of selected minus rest; a smaller one is not refuted.
- By the rule: no other window, level or threshold of this feature on 2023-2025; 2026 stays closed.

Run 1 was incomplete: group G was empty, because the continuous depth record was looked for in the worktree and not in the main checkout. Only
the path was fixed (tests `TestStores`), no rule changed. Group P had already been read then; its numbers are the same in run 2.
