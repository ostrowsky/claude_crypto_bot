# A partner for START: a model that works only while START is silent (2026-12-30)

- **Status: registered before the first run.** Offline research in `trader/start_partner.py`; nothing in the bot changes. No shadow or canary is needed. Rollback: not needed.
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
