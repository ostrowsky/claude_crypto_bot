# One goal, seven tasks: the best rule or model for each, then a cascade (2026-12-28)

- **Status:** registered before the first run. Offline research in `trader/task_ensemble.py`; nothing in the bot changes. Rollback: not needed.
- **Operator, 2026-12-28:** split the general task: early detection of a trend, removal of false signals, an exit that keeps the most profit, perhaps more tasks; find the most effective rules and models for each; then an ensemble or cascade.
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80% (`acceptance-levels-1225-spec.md`).
- **Disclosed:** 2020-23 was used by many earlier tests, START itself was already seen on 2020-26. Most ingredients are known; new is one bench, on START's own signals over all liquid coins, with a separate measure for every task. **2024-26 are not read here at all.**

## 1. Data
Every pair of the 15m archive incl. delisted, 4h bars, cut at 2024-01-01. Eligible as in the live bot: the 93 core coins, others at a 20-day turnover >= 1 M USDT a day. Fill at the next open, cost 0.30%.
Models as in the live bot: trained on the core, one model a year (2020..2023), rows end 120 days before the year; floor = 1.5 core coin-days a day over the previous 90 days. A coin is not bought while held.

## 2. Tasks, measures, candidates (all fixed now)
"Now" = the live rule. **Money** = net of the trade minus the mean of all eligible coins bought at the same bar with the same exit (tasks 1-2); net minus an equal purchase of all pairs over the same holding time (tasks 4-5).
1. **Early detection.** Gain = money per signal minus that of START. Beside it: signals a day, share early and its lift over all eligible bars, share of uptrends caught in the first third.
   Candidates: START (now) · BAG, mean of five START models with different seeds · MONEY · BOTH, mean of the ranks of BAG and MONEY inside a bar · P6 · A · D (`alert_cascade.detect`) · H20, first close above the 20-day high.
2. **False signals** of START. Gain = money of the kept minus money of all. Beside it: false signals removed next to all removed, share of the best tenth of trades kept.
   Candidates: STRICT, floor of 0.75 a day · AGREE, at least 4 of 5 seeds above their own floors · MPOS, MONEY score > 0 · NOTHOT, coin not in the highest fifth of the bar by 24h return · TOP3, only the three best scores of a bar ·
   LASTWIN, the previous closed signal of this coin (90 days) was not a loss · META, a second CatBoost model on the 26 features and the START score, target money, trained on earlier years' out-of-sample bars above a floor of 6 a day (2020: everything passes).
3. **The moment.** Gain = net of signals on open minus closed moments, inside years (each year weighted by its number of signals). Candidates: BTC200, BTC above its 200-day mean · OWN20, mean net of the last 20 closed signals > 0 · MASS3, at least 3 signals within the last 24 h including this bar.
4. **Exit** of START's trades. Gain = paired difference of (net minus market) to exit B. Beside it: share of the available rise kept (sum of net / sum of the best close within 30 days), days held.
   Candidates: B (now) · W6, W8, bare 6- and 8-ATR trails up to 90 days · HALF, half on B and half on W8 · TIGHT, 8 ATR, 4 ATR once the profit reached 8 daily volatilities · T14, 14 days without a stop · CUT3, B but sold after 3 days if below the purchase · MSELL, B or 6 closes in a row with a MONEY score below 0.
   Exits of different length are compared also as books (task 6).
5. **Return after a false exit.** After a trail sale of B: buy again at the first close above the peak of the sold trade within 30 days, at most twice. Gain = mean (net minus market) of the repeated trades; must be > 0.
6. **Size and number of positions.** Books, profit reinvested, one a year: 20 equal slots (now, for comparison) · 10 · 40 · VOL, size inverse to volatility · BAR3, at most 3 purchases a bar. Measure: yearly log growth minus the same exposure in the equal-weight market, and the deepest fall.
7. **Assembly**, below.

**Added 2026-12-28 after GPT's report on six modules, before any result of this bench was seen** (GPT's files are not read; these are my readings of the report):
- detection: UNION, a signal of P6, A, D, H20 or H48 · H48, close above the previous 48 h of closes (first bar);
- false signals: LOWVOL, daily volatility in the lowest fifth of the bar · WEEKUP, 7-day return > 0;
- exit: EARLY12, exit B, but sold when the close 12 h after the purchase is more than 1 ATR below it.
GPT's 6-ATR trail is W6 here, and exit B already widens from 4 to 6 ATR once a trade is confirmed. GPT's state model of an open trade is close to `hold-model-1226-spec.md` (failed) and is not repeated.

## 3. Decision for a task
A candidate replaces "now" when: P(gain > 0) >= 80% over draws of months; the gain is > 0 in at least 3 of 4 years; it is larger than in at least 4 of 5 fair histories (`fair_game`, worlds 1001-1005: same models, trained and judged there); mean net > 0.
Task 6: growth advantage better than now in at least 3 of 4 years and above 4 of 5 fair histories. Of several, the one with the largest gain. No one passes: "now" stays, and the task is named open.

About 32 candidates are judged: at 80% several pass by luck. Therefore the honest estimate of the cascade is **leave one year out**: for each year the winners are chosen on the other three (first two conditions and net > 0), and the assembled cascade is measured on that year.

## 4. Assembly
Winner of 1, filtered by the winner of 2, only at moments of 3, sold by 4, repeated by 5, in the book of 6. Compared with "now" per trade and as books, by year. The cascade is recommended for a look at 2024-26 (one, the operator's decision) only when leave-one-year-out gives more than "now" in money per trade and in book growth.

Details fixed before the run: money of the assembled rule and of tasks 4-5 is net minus an equal purchase of all pairs over the same holding time. With one year left out "3 of 4 years" becomes 2 of 3. VOL: median volatility of up to 200 earlier signals
divided by the coin's own, from 0.5 to 2. A repeated purchase is made only while the coin is eligible and not held. A signal counts as false when it is known not to be early.

## 5. The room in every task
With knowledge of the future: money per START signal if the filter kept the better half; if every trade were sold at its best close within 30 days; the money of the best tenth of the bar's coins. It tells where work can pay at all. It is not reachable and is not a result.

## 6. Tests before the code (`trader/test_task_ensemble.py`)
Data end before 2024; a held coin is not bought again; filters and moments use only closed trades and past bars; each exit on hand-made paths; HALF is the mean of its legs; re-entry only above the old peak and at most twice; the book: costs, slots, exposure benchmark; the choice needs every condition; the year left out does not influence its own choice.

## 7. Log
- 2026-12-28: control histories are built and judged in memory (disk D has 1.8 GB free); rules unchanged, no result seen.
- 2026-12-28, **first run (code c8b439a) void for tasks 4 and 5**: the market of the same holding time was carried across token exchanges (COCOS x3560, DREP x209), so long exits lost up to 63 pp to a "market" that nobody could hold. Found because the
  controls were as absurd (-50 pp). Fixed by ending every pair with its series; test added. Candidates and rules unchanged, everything is run again. The books per exit, promised in task 4, were missing and are added (description, no decision).
