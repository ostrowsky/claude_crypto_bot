# Patience as a rule: 8-ATR trail, at most 2 entries a day, 20 positions (2026-12-26)

- **Status:** pre-registered. Offline research in `trader/wide_hold.py`; nothing in the bot changes. **Operator, 2026-12-26:** «Да, проверить».
- **Origin, disclosed:** the 8-ATR trail was a benchmark in `hold-model-1226-spec.md` and beat exit B by +2.59 pp on unlimited ordinary entries of 2019-23. So **2019-23 is not new for it.** New here: the year 2018, a limited book, a turnover
  floor, money in absolute terms, 20 shuffled histories instead of 5. A pass is a reason to look at 2024-25, not proof. The same width was seen once on 2024-26 with random entries of selected months (+2.24% net, `recovery-exits-1217-spec.md`).
- **Level:** trial, 80% (`acceptance-levels-1225-spec.md`). **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. No width, share or limit is searched.

## 1. Rule
All pairs of the 15m archive incl. delisted, 4h bars, entries 2018-01 .. 2023-12, **2024-26 not used**. A coin may be entered when its mean daily turnover of 30 days is at least 1M USDT.
**Entry is random on purpose:** candidates are every 33rd bar of a pair; each day at most 2 of them, in random order, coin not held, a slot free (20). 100 books with different seeds. So the result belongs to the exit.
**Exit:** first 4h close 8 ATR below the highest close since the entry, sold at the next open; at most 90 days. Cost 0.30%. Every position is 1/20 of a constant capital.

## 2. Judgement
Trades of all books, months of the entry resampled in circular blocks of 3 months (a trade lasts up to 90 days), 20 000 draws. Money = net minus the equal-weight basket bought and sold at the same bars.
**Passes only if all hold:** (1) mean net trade above zero in 80% of the draws; (2) money above zero in 80%; (3) money minus exit B on the same entries above zero in 80%; (4) without the best year both the mean net trade and the money stay above zero;
(5) money above at least 80% of 20 shuffled histories.
Passed -> one look at 2024-25, the operator's decision. Failed -> the rule is closed on 2018-23.
Reported beside it: entries a day, days held, share won, years with the basket's own year, fall of the book from its peak (daily marks, constant capital), spread between books, result without the best 1% of the trades.

## 3. Tests before the code (`trader/test_wide_hold.py`)
At most 2 entries a day, 20 positions and one a coin; a slot is free again only after the sale; the daily marks of a trade add up to its net result; the draws use blocks; the verdict needs every condition.

## 4. Log
