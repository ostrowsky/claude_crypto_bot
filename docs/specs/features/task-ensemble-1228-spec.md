# One goal, seven tasks: the best rule or model for each, then a cascade (2026-12-28)

- **Status:** done on 2020-23: KEEP NOW, the assembled cascade is not better than START + exit B when its parts are chosen without the year they are judged on; 2024-26 not opened. Offline research in `trader/task_ensemble.py`; nothing in the bot changes. Rollback: not needed.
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

### 2026-12-28 - result on 2020-23 (code 6ede3a1, `TASK_ENSEMBLE.json`), 3 747 START signals, 2.56 a day: KEEP NOW
Gain against the live rule in pp a trade, [80%], and the number of fair histories (of 5) with a smaller gain.

| task | best candidates | the rest | decision |
|---|---|---|---|
| 1 detection | none: BAG -0.11, MONEY -0.43, BOTH -0.44 | P6 -0.89, A -1.39, D -1.48, UNION -1.56, H48 -1.61, H20 -1.68: each above 0 of 5 | START stays |
| 2 false signals | **STRICT +0.44 [0.17, 0.75], 5 of 5, 3 of 4 years**; AGREE +0.29 [0.00, 0.59], 5 of 5; META +0.25 [0.11, 0.40], 4 of 5 | NOTHOT +0.21, WEEKUP +0.17 (1 of 5), TOP3 +0.16, MPOS -0.10, LASTWIN -0.22, LOWVOL -1.44 | STRICT |
| 3 moment | none | MASS3 -1.41, BTC200 -2.35, OWN20 -2.56, all inside years | no rule |
| 4 exit | none: T14 -0.09 [-0.44, 0.25], W6 -0.14 [-1.10, 0.96], HALF -0.17, W8 -0.35 | EARLY12 -0.25 [-0.41, -0.11], CUT3 -0.37, TIGHT -0.55, MSELL -0.56 | exit B stays |
| 5 return | none: repeated trades -0.68 [-1.51, 0.17] against the market | | no return |
| 6 book | S10: +0.09 of yearly log growth over the market, 5 of 5, 3 of 4 years | VOL -0.04, S40 -0.05, BAR3 -0.09 | S10 |

- **Leave one year out: money 0.56 pp a trade against 0.96 now, yearly log growth +0.15 against +0.56.** The parts chosen without the judged year were not stable: MASS3 for 2021, the return for 2022, TOP3 for 2023 were picked and then lost. Only STRICT (3 of 4) and S10
  (4 of 4) were chosen steadily. By the registered rule no look at 2024-26 is recommended for the cascade.
- In sample, STRICT + S10 on the same years: money of the years -0.83 / +2.17 / +2.33 / +0.16 against -1.05 / +1.30 / +1.73 / +0.10 now. Chosen on these data, so not a proof.
- **No filter recognises false signals:** STRICT removes 37.1% of all and 37.1% of the false ones, AGREE 25.6 / 26.0%, TOP3 66.6 / 67.8%. The gain comes from larger trades, not from fewer false ones. Share early 19.5% -> 19.6%.
- UNION catches 57% of the starts with 18.9 signals a day, START 11% with 2.6; per signal the wide detectors are worse than ordinary coins of the bar (-0.6 pp).
- Longer exits keep more of the rise (W6 14.1%, B 5.5%) and earn more per trade (+4.69% against +1.84%), but so does the market in the longer time. As a book W6 grew by 3.07 in log over four years against 2.25, with a deepest fall of 61% against 44% and -0.01 against
  +0.46 over the same exposure in the market. It is more market, not more skill.
- Room with knowledge of the future: the better half of START's signals earns +11.3 pp, the best tenth of the coins of a bar +36 pp, sale at the best close +33%. The room is in choosing among signals and in the exit; price and turnover do not open it.
- Do not re-test these candidates on 2020-23. A separate question that needs the operator: the strict floor alone (0.75 instead of 1.5 coin-days a day), one look at 2024-26. It is the best of nine filters, and START itself was already seen there.
