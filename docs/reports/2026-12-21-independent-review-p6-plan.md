# Independent review of the P6 plan, checked (2026-12-21)

A separate Opus 5.6 agent (effort high) reviewed `p6-own-depth-1220-spec.md` section 8 and the results behind it. The main agent then checked
the main claims with its own code: `D:\Projects\claude_crypto_bot\trader\runtime\review_1220\null.py`, entries before 2023-11, bars before 2024.
No new variant was looked at on 2024-26.

## 1. Confirmed errors of the main agent

**P6 does not predict trend starts better than its position implies.** "Early" means a fill in the first third of a rise measured from its low;
P6 buys within ~1.5 sd of a recent low by construction, and the published controls were bars anywhere.

| early entries | P6 | random bars |
|---|---|---|
| real data | 15.5% | 9.3% |
| 4h bars shuffled inside 60 days (nothing to predict) | 15.8% | 7.0% |
| shuffled over the whole history | 16.5% | 7.7% |

Against random bars of the same month, distance from the low, age of the low and volatility: early **-0.02 pp [-2.73, +2.21]**, full cycles
+0.15 [-0.74, +1.03] (reviewer: -0.87 [-2.97, +1.09] and -0.40). So stage 0 "PASS" and the OKX / Bybit "PARTIAL" do not show prediction, and
the P6 journal criterion would pass without any.
Money against the same control: +0.48 pp [+0.05, +0.90] here, +0.15 [-0.44, +0.73] in the reviewer's version: it depends on the control, not shown.

**"+1 pp early = +0.21 pp" is not a lever.** It is a difference between groups sorted by the future. Reviewer (not re-run): signals further from
the low have 9.6 pp fewer early entries and the same money (+0.02 [-1.07, +1.17]). The 20% early criterion is withdrawn.

**Zero is not neutral in either market measure.** Random entries with exit B: +0.19 pp minus the held basket, -0.29 minus the rebalanced one.

**The 2026 reading of P6 (`P6_MEASURES.json`) was missing in the alpha ledger.** Added.

## 2. A larger effect that was overlooked: turnover
Trade minus the held basket, by fifths of 30-day turnover inside a month, exit B, 2018-23:

| | lowest | 2 | 3 | 4 | highest |
|---|---|---|---|---|---|
| P6 | +2.76 | +1.13 | +0.26 | -0.42 | -1.02 |
| random entries | +1.87 | +0.90 | -0.14 | -0.66 | -1.03 |

Lowest 40% minus the rest, random entries: **+1.99 pp [+1.12, +2.84]**; P6 +2.33 [+1.16, +3.53]. It is a property of the coins, not of the entry.
Reasons for doubt: found by looking; by year for random entries -0.8 (2019), +0.9, +2.8, +2.8, +1.0 (2023), for P6 only +0.14 in 2023; the median
trade is -1.4%; median turnover of the lowest fifth is 0.7 M USDT a day, so costs are above the model's 0.15% a side.

## 3. Corrected plan (each step needs its own spec before its result)
1. **Fix the ruler.** Control = random bars of the same month, turnover, distance from the low, age and volatility with the same exit, plus shuffled bars.
   Repeat on the already published 2024-25 signals, no new rule. Money lower bound > 0 keeps P6 as a base; otherwise P6 is dropped as one. Add this
   control to the journal's criterion before any outcome is seen.
2. **Low-turnover coins.** Lowest 40% frozen, random and P6 entries, exit B, costs by turnover group, 50% loss at delisting. One look at 2024-25. Pass: lower bound
   of the difference > 0, both years > 0, > 0 without the best 1% of trades. Detectable ~1.3 pp; for a halved effect (~1.0 pp) power is ~60%.
3. **Measure the goal by a portfolio.** 10 and 20 slots against 200 random books of equal load: share of multi-day rises captured, return,
   drawdown. Pass: above the random 95th percentile and return > 0 after costs. Only for a rule that passed step 1 or 2.
4. **GPT's B, D, R, QVK**: run them first on shuffled bars and against the matched control; no better than shuffled = closed.
5. **On-chain holders: a pilot only, after 1-3** (30 tokens, 2020-22, exchanges and bridges found causally by the number of counterparties; stop
   at < 40% coverage or if they make more than half of the changes). Target money minus the control, not the early share. Coverage by ERC-20 is
   about 37-50% of signals (reviewer's hand mapping).

Dropped: the 20% early criterion, new filters and exits on P6 before step 1, a full transfer download, another look at 2025 with P6 features.

## 4. Task for GPT (replaces section 8 of the depth spec)
```
Прежнее задание (накопление кошельками, критерий 20% ранних) отменено: доля ранних входов оказалась следствием покупки рядом с минимумом.

Шаг 1. Проверь B, D, D+QVK и B через D+RV двумя нулевыми контролями на данных до 2024 года.
  а) Перемешай 4-часовые свечи каждой монеты внутри блоков по 60 дней (относительные open/high/low/close вместе), не меньше 20 раз,
     и посчитай долю ранних входов и полных циклов. У P6: 15,5% на настоящих данных и 15,8% на перемешанных.
  б) Сравни с случайными свечами того же месяца, оборота, расстояния от последнего минимума (в сигмах), возраста минимума и волатильности,
     с тем же выходом. Интервал 95% по месяцам. Главная мера: деньги минус этот контроль; доля ранних только справочно.
  Модель, которая не лучше перемешанных данных и не лучше контроля по деньгам, закрывается.
Шаг 2. Пришли точные правила B, D, R и QVK текстом.
Шаг 3. Новых фильтров, выходов и источников до ответа на шаг 1 не добавляй. 2024-2026 для новых вариантов не открывай.
```
