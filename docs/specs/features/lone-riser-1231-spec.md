# A single coin that rises while the market is calm (2026-12-31)

- **Status: done 2026-12-31, NO RULE.** Round 1: the chosen rule failed on 2022-23. Round 2: nothing met the choice on 2020-22, 2023 was not opened for it. Registered before the first run. Offline research in `trader/lone_riser.py`; nothing in the bot changes. No shadow or canary is needed. Rollback: not needed.
- **Operator, 2026-12-31:** «найди правило для роста отдельной монеты на спокойном рынке», after NEAR (2.09 on 12-28, 2.55 on 12-31) stayed without a signal.
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%.
- **Data:** the bench of `championship-1228-spec.md` (all pairs incl. delisted, 4h bars, eligible coins, purchase at the next open, cost 0.30%, 2020-23, the maximum period of the bench). **2024-26 is not read.**

## 1. Cause
- START ranked NEAR 1st or 2nd of 93 coins on 12-29, at 0.09-0.11 against a floor of 0.359. The same coin with the market of 22-23 November gets 0.31-0.37: START buys rebounds after a fall of the whole market and is blind to a lone rise.
- Five models trained only on START's silent time failed (`start-partner-1230-spec.md`). They all had the same inputs: price, turnover, state of the market. **New here: how the coin rises**, not how much. NEAR rose in many small steps, kept its price while others fell, and its turnover grew on rising bars. One case seen in hindsight: a source of the question, not evidence.
- Closed and not repeated: the own rise as START's target, choice inside a bar with START's inputs, buying demand and futures as inputs or filters of START, the strongest coins after a pullback, a USDT 20-day high.

## 2. Calm market
A bar at which START is silent: no signal of any eligible coin during six bars (`start_partner.silent`, masks of the bench). It is 34 / 27 / 50 / 38% of the bars of 2020 / 21 / 22 / 23 (counted before this text; no outcome was computed).

## 3. Descriptors, all known at the close of the bar
Own return `g` = log return minus beta times the market (mean clipped return of the eligible coins); beta over the 180 bars before, within 0-3. `s` = standard deviation of `g` over the same bars. `z3` = sum of `g` over 18 bars / (s * sqrt 18).
"High" = highest fifth among the eligible coins of the bar that have the number (at least 10 coins).

| Rule | Signal |
|---|---|
| LONE | z3 >= 1.5 (the bare rise, base line) |
| SMOOTH | z3 >= 1 and high share of the way that was not walked back: sum of `g` / sum of abs(g), 18 bars |
| AGAINST | z3 >= 1 and high sum of `g` over those of the last 42 bars in which the market fell, in units of s * sqrt(number of them, at least 10) |
| UPTURN | z3 >= 1 and high share of turnover on bars with g > 0 over 42 bars |
| BUYERS | z3 >= 1 and high share of aggressive buying of the last day minus that of 14 days |
| STOCKING | abs(z3) < 1, own return of 14 days below zero, high share of aggressive buying over 3 days: buying before the rise |
| BASE | own path closes above its 120 closes before, for the first time in 18 bars, and the range of those closes / (s * sqrt 120) is in the lowest third |
| TOGETHER | z3 >= 1 and the mean place of SMOOTH, AGAINST, UPTURN and BUYERS is in the highest tenth |
| LEARNED | CatBoost as START, mean of seeds 42, 1, 2: START's inputs plus z3 and the six numbers above; target = first third of a rise of the own path; trained on all bars of the core coins up to 120 days before the year; START's floor formula |
| NEWMONEY | z3 >= 1 and high growth of open interest in coins over 3 days (futures data) |
| DOUBTED | z3 >= 1 and the ratio of long to short accounts now is low against its mean of 7 days (lowest fifth): the crowd bets against the rise (futures data) |

A signal is the first bar in 18 at which the rule holds; a held coin is not bought again. No cap. **Exits:** B (live) and X8 (bare 8 ATR).

## 4. Choice
The first nine rules: chosen on 2020-21, checked once on 2022-23. The two futures rules (data from 2021-12, 281 perps): chosen on 2022, checked once on 2023. Each group sends at most one candidate to its check; so there are two checks at most.

Excess = net minus the mean of all eligible coins of the same bar bought and sold at the same moments. Intervals: 20 000 draws of whole months. **Random** = 100 draws of as many random eligible coins at the same bars with the same exit (futures rules: among coins that have the data). `edge` = (excess - mean of the draws) / their standard deviation.

A candidate needs all: at least 25 trades in each year; net > 0; excess > 0 in each year; P(excess > 0) >= 80%; above at least 90 of 100 random draws; excess without the best 1% of trades above the same number of the draws on average. Of these the largest `edge` (it has no unit, so a long exit does not win by scale). None = NO_RULE for the group, its check stays closed.
With 18 candidates one or two are expected above 90 draws by luck alone; the choice is therefore no evidence.

## 5. Check, once
PASSED needs all: P >= 80%; excess > 0 in each year; net > 0; above at least 80 of 100 random draws; excess without the best 1% above that of the draws; excess above the same rule in at least 4 of 5 fair histories (1001-1005, silence computed there anew); rules with buying or futures data also above at least 4 of 5 runs with those data of the coin moved in a circle by 180 days or more; the common book of 20 slots with START grows more over the check years than START alone.
Described: the effect the check could have seen (1.68 standard deviations of the month draws), rises of 30% or more caught in their first half by START, with the rule, with random coins in its place.
A pass = a proposal of one look at 2024-26, the operator's decision. The years 2022-23 have been used by about fifteen earlier tests, so a pass there is not a proof. A failure closes these rules on 2020-23.

## 6. Anatomy (description, 2020-21, decides nothing)
Silent bars only. For every descriptor: rank correlation inside the bar with the return of the next 3, 7 and 14 days minus the bar's mean, by month, with t; one bar a day.

## 7. Tests before the code (`trader/test_lone_riser.py`)
Own return of a coin that moves with the market is zero; nothing changes when later bars change; a gap leaves no number; the smooth path ranks above the jump; AGAINST counts falling bars only; the first bar in 18; the highest fifth needs ten coins; BASE needs the narrow range; a planted rule beats its random draws and noise does not; choice and check need every condition; the check does not run without a choice; shifted data keep their values and lose their dates.

## 8. Log of round 1
**2026-12-31**, code cc2a22e, one run each. Chosen BASE + B (the only candidate that met section 4); no futures rule was chosen.

| | trades | excess a trade, pp | 80% | years | random at the same bars | net |
|---|---|---|---|---|---|---|
| BASE + B, 2020-21 (choice) | 397 | +1.39 | [-0.37, +3.61] | +1.39 / +1.39 | -0.34, above 96% | +6.94% |
| BASE + B, 2022-23 (check) | 1 291 | **-1.96** | [-2.28, -1.65] | -2.30 / -1.43 | +0.39, above 0% | -2.13% |
| START + B, same years | 2 399 | +1.65 | [+1.10, +2.19] | +2.22 / +0.58 | | +2.75% |

- **NOT_PASSED**, below all five fair histories (-0.24..+0.63). The check could have seen 0.42 pp. The common book falls from +0.70 to -0.87 (log, two years).
- NEWMONEY and DOUBTED, 2022: -1.38 and -1.36 pp with exit B, worse than every one of 100 random draws.
- **Anatomy:** in silence an own rise goes back. Rank correlation of z3 with the next 3 / 7 / 14 days: 2020-21 -0.043 / -0.016 / -0.013 (t -2.0 / -0.6 / -0.4), 2022 -0.089 / -0.071 / -0.058 (t -3.8 / -3.8 / -4.9). Smooth rises are no better than jumps, buyers and new futures money do not help.

## 9. Round 2, registered after round 1 and before its first run
**Reason:** the rule looked for the rise after it had become visible; there the coin is already dear. A lone trend begins from the coin's own fall, and START ranked NEAR first one day after its low. So: the coin fell against the market while the market is calm.
**Seen before this text:** everything in section 8. The sign of z3 in 2020-22 is known, so 2020-22 can only choose. **2023 is unseen for these rules** (only BASE was played there) and is the check.

| Rule | Signal (silent bar, first in 18, no cap) |
|---|---|
| DIP | z3 <= -1.5 |
| DEEP | z14 <= -1.5, the same over 14 days |
| TURN | z14 <= -1.5 and the own return of the last day >= +1 of its spread: the fall has turned |

Exits B and X8. Choice on 2020-22 by section 4 (all three years positive), one check on 2023 by section 5. S1 (`s1-reversal-universe-1021-spec.md`, the worst pairs of 1-28 days in all markets) lost; new here are the calm market, the market removed and the exit. None chosen = NO_RULE. No third round on these years.

## 10. Log of round 2
**2026-12-31**, one run. **NO_RULE**: nobody met section 4, so 2023 was not opened for these rules.

| | trades 2020-22 | excess a trade, pp | 80% | 2020 / 2021 / 2022 | above random draws |
|---|---|---|---|---|---|
| DIP + B | 3 171 | +0.50 | [-0.33, +1.25] | -0.62 / -1.21 / +1.62 | 66% |
| DIP + X8 | 2 404 | +5.02 | [+0.04, +11.48] | +46.40 / +1.17 / +0.08 | 59% |
| DEEP + B | 1 829 | -0.71 | [-2.20, +0.65] | -1.68 / -3.63 / +1.66 | 2% |
| DEEP + X8 | 1 571 | +0.10 | [-2.29, +2.61] | +2.24 / -0.99 / +0.39 | 0% |
| TURN + B, X8 | 274, 263 | -0.54, -2.62 | | | too few in 2020 (20, 19) |

- A coin fallen against the calm market is not a purchase either: the return of the ordering is short (3 days, t -3.6) and small, and falling coins also keep falling.

## 11. What follows
- 14 rules, 28 pairs with an exit. In a calm market neither the shape of a visible lone rise, nor who buys, nor new futures money, nor an own fall before it tells the few lasting rises from the rest. **A visible lone breakout is a reason not to buy:** 1.96 pp worse than other coins at the same bars, both years.
- So START's floor must not be lowered for calm times on the strength of NEAR or STRK.
- Closed on 2020-23: these rules and their mixes. No third round here. The bot does not change.
- Limits: "calm" means that START is silent, not low volatility; the futures rules saw 2022 only; the check years were used by earlier tests.
