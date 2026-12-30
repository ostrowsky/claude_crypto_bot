# A partner for START: a model that works only while START is silent (2026-12-30)

- **Status: done 2026-12-30, NOT USEFUL.** The ensemble failed; the cascade met the written conditions but equals random coins, so no look at 2024-26 is proposed. Registered before the first run. Offline research in `trader/start_partner.py`; nothing in the bot changes. No shadow or canary is needed. Rollback: not needed.
- **Operator, 2026-12-30:** «нужен подход дополняющий START моделью которая бы ловила вход в тренды наподобие STRK. исследуй возможность ансамблирования или каскадирования моделей».
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%.
- **Data:** the bench of `championship-1228-spec.md` (all pairs incl. delisted, 4h bars, eligible coins, purchase at the next open, cost 0.30%). **Choice on 2020-21, one check on 2022-23; 2024-26 is not read.** This is the maximum period of the bench, so it is the maximum-period backtest.

## 1. Cause, measured before this text
- STRK, December 2026 (description of one known case): START's score was at most 0.083 against 0.359. Its largest negative part is the 30-day fall of BTC (-0.5..-0.9 in log-odds); in START's own signals the largest positive part is the share of rising coins. With the market of the signal days STRK would still have reached only 0.14.
- **First guess refuted:** "START is blind when BTC falls". In 2020-21 64% of its signals came with BTC below its price of 30 days ago (rebounds).
- **What holds:** START catches waves. 64% of its raw signals fall on the busiest 10% of days. It is **silent** (no signal of any eligible coin during the last 6 bars, the present one included) on 31% of the bars of 2020-21. Rises of 30% or more still begin there: 575, of them caught 3%, against 13% of 1 585 at other times. STRK is of this kind: START was silent from 11-24.
- Seen of 2020-21: these counts only. No partner has been trained.

**Known relatives, all failed:** a model per market regime against one model for all; filters and votes on START; choice inside a bar; the coin's own rise as the target; a wide detector with a filter. All of them replaced START or filtered it. New: START stays as it is, the second model has its own territory, is trained only on it and has its own floor there.

## 2. Territory
Silent bar as above, known at its close. For the years before the judged one START's scores are cross-fitted inside the training rows (each year scored by a model of the other years; the 120 purged days by a model of all of them), so silence in training looks as it does live. Inside the judged year it is the live rule.

## 3. Five partners (CatBoost as in START: 300 trees, depth 4, rate 0.05, mean of seeds 42, 1, 2; core coins; rows 120 days before the judged year; silent bars only)
| Name | Trained to find | Kind |
|---|---|---|
| SPECIAL | START's own target (first third of a rise) | specialist |
| OWN | the first third of a rise of the coin's own path, market removed (`idea_round.own_labels`) | specialist |
| AHEAD | a close 25% above the purchase within 30 days, before a close 10% below it: also the middle of a trend | specialist |
| CASCADE | AHEAD, only on bars where a detector fires (P6, A, D, 20-day high), START's score as one more input | cascade |
| STACK | mean place inside the bar of SPECIAL, OWN and AHEAD | ensemble |

**Floor:** the score that 1.5 core coin-days a silent day reached over the silent days among the previous 90 days (at least 15 of them, otherwise no signal). Every eligible coin above it is a signal, no cap. **Exits:** B (live) and X8 (bare 8 ATR): 10 candidates. A coin is not bought while the candidate holds it.

## 4. Measure
Excess = net of the trade minus the mean of all eligible coins of the same bar bought and sold at the same moments. 20 000 draws of whole months. **Random** = as many random eligible coins at the same bars with the same exit, mean of 20 draws: the trail alone already earns something against that mean.

## 5. Choice on 2020-21
All needed: at least 25 trades in each year; net > 0; excess > 0 in both years; P(excess > 0) >= 80%; excess above random; excess without the best 1% of trades > 0 (the last rule chosen without this condition failed). Of these the largest lower 80% bound. None = NO_PARTNER and 2022-23 stays closed.

## 6. Check on 2022-23, once, the chosen one only
PASSED needs all: P >= 80%; excess > 0 in both years; net > 0; excess above random; excess above the same candidate in at least 4 of 5 fair histories (1001-1005, everything trained there anew).
Described: START + B on the same years; both together as one book of 20 slots against START alone; rises of 30% or more bought in their first half by START, by both, and by random coins in the partner's place; excess without the best 1%; early share; median; won.
A pass = a proposal of one look at 2024-26 (the operator's decision). A failure closes these ten on 2020-23.

## 7. Tests before the code (`trader/test_start_partner.py`)
Silence needs six quiet bars and does not read later ones; the floor uses earlier silent days only and gives nothing with too few; AHEAD takes the first of the two levels, and is unknown when the series ends before the answer; the cross-fit never scores a year by a model that saw it; the choice and the check need every condition; the check cannot run without a choice; a rise counts as caught only in its first half.

## 8. Amendment before 2022-23 was opened (2026-12-30, after the choice)
The choice by section 5 is **STACK|X8** (+29.1 pp a trade [+10.1, +49.4], random +14.6). The largest lower bound in points a trade compares holdings of 32 days with holdings of 8 days, so a long exit wins by scale: an error of section 5.
**CASCADE|B** also meets every condition there: +2.23 pp [+1.22, +3.35], P 100%, both years, random +0.14, without the best 1% +1.05. It is checked beside the chosen one. The price of the second candidate: it needs P >= 90%, all other conditions of section 6 unchanged.
Known at this moment: 2020-21 only. No fair history and no number of 2022-23 has been computed or printed. Code change: `ADDED` in `trader/start_partner.py`.

## 9. Log
**2026-12-30** (choice on code 5727806, check on abd249e, both clean). Result in `docs/audit/results/START_PARTNER.json`.

| Excess a trade, pp | 2020-21 (choice) | 2022-23 (check) | 80% | 2022 / 2023 | random, same bars | fair histories, 2022-23 | verdict |
|---|---|---|---|---|---|---|---|
| STACK + X8 | +29.10 | -0.95 | [-1.80, +0.03] | -1.57 / +0.17 | +0.30 | -1.18..+0.75, above 1 of 5 | NOT_PASSED |
| CASCADE + B | +2.23 | +0.54 | [+0.10, +0.97] | +0.66 / +0.38 | +0.50 | -0.13..+0.04, above 5 of 5 | conditions met at 90% (P 94.7%) |
| START + B | +0.68 | +1.65 | [+1.10, +2.19] | +2.22 / +0.58 | see below | not run here | |

**Why the cascade is still not accepted.** Condition "above random" compared with the mean of 20 draws and was met by 0.04 pp. A post hoc count with 100 draws of random eligible coins at the same bars with exit B:

| | trades | excess | random, mean (sd) | above |
|---|---|---|---|---|
| CASCADE 2020-21 | 453 | +2.23 | +0.43 (0.77) | 99% |
| CASCADE 2022-23 | 2 280 | +0.54 | +0.54 (0.25) | 52% |
| START 2020-21 | 1 348 | +0.68 | +0.13 (0.46) | 91% |
| START 2022-23 | 2 399 | +1.65 | +0.49 (0.30) | 100% |

- So in 2022-23 the model does not choose coins at all; the +0.54 is what exit B gives any coin against a sale of all coins at the same moment. The weak condition is an error of section 5-6: it should have asked for P against the draws.
- **Together with START** (20 slots, log growth): 2022 -0.26 against +0.44 alone, 2023 +0.36 against +0.25 but with far more exposure (market part 0.62 against 0.23). The partner takes slots from better signals.
- **Rises of 30%+ bought in their first half,** 2022-23: START 18.0%, with the cascade 28.9%, with random coins in its place 26.1%. Most of the added catch is the number of purchases.
- Without the best 1% -0.22 pp; 29% won; early share 13.4% against 11.8% of all coins at those bars.
- AUC inside silence in 2020-21: START's target 0.49 / 0.65, own rise 0.57 / 0.62, ahead 0.43 / 0.59: weak and unstable.
- **Side result:** START's own advantage over random coins is confirmed by draws on 2022-23.
- Closed on 2020-23: these ten. With the present inputs (price, turnover, market) a lone riser cannot be told from other coins at its start while START is silent. STRK itself was not scored: that needs data after 2023.
