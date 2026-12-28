# Championship: every entry with every exit on one bench (2026-12-28)

- **Status:** registered before the first run. Offline research in `trader/championship.py`; nothing in the bot changes. Rollback: not needed.
- **Operator, 2026-12-28:** «посмотри что предлагает GPT. нам тоже нужен такой чемпионат» (after "can you confirm that the present configuration is the best ever considered").
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%. **Only data before 2024 is read.**
- **Disclosed:** 2020-23 were used by almost every entrant's own test, so the table is a comparison, not a proof. New: exits were compared only on START's signals and entries only with exit B; here every pair is played, and choosing the best of many is paid for.

## 1. One bench for all
`task_ensemble.py`: all pairs of the archive incl. delisted, 4h bars, 2020-23; eligible = the 93 core coins, others at >= 1 M USDT a day; purchase at the next open, cost 0.30%; a coin is not bought while it is held **by the same pair of rules**.

## 2. Entrants
**Entries (20).** START (live) · BAG, five STARTs · STRICT, AGREE, META (filters of START) · MONEY · BOTH · P6 · P6C, P6 confirmed after 12 h by a higher close (GPT's production entry, as I read its report) · A · D · H20 · H48 · UNION · GB, GD, GD_QVK, GB_RV = GPT's models B, D, D+QVK, B via D+RV as in `gpt_models.py`
· REL, the ten best liquid coins of the day by the single coin model (`regime_cascade.py`) · QUIET, the quiet riser.
**Exits (12).** B (live) · X4, X6, X8, bare trails of 4 (GPT's base trail), 6, 8 ATR · HALF · TIGHT · CUT3 · EARLY12 · MSELL · H24, T7, T14 = 1, 7, 14 days. Definitions as in `task-ensemble-1228-spec.md`.
**Beside the table:** RANDOM, as many random eligible coins at START's bars (20 draws), exit B; CRASH, all eligible coins after a 4h bar in which half of at least 50 of them lost 10%, sold after 24 h: it says when, not which coin, so it cannot be measured against the coins of the same moment.

**Not on the bench, with the reason:** the bot's ordinary 15m / 1h rules (need the live gates; compared with START on 2026-03..12 in `picker-vs-bot-1227-spec.md`: -0.44% against +1.42% a trade) · mixes of `rules-revision-1225-spec.md` (chosen on these very years, failed on 2024-25) ·
SIG-01 (needs both journals) · GPT's F, C1, C+M, AW+S (futures data and GPT's files, which are not read) · order book, funding, news, holders, fees, spot demand (inputs for part of the coins or years; each failed its own test).

## 3. Measures
**Excess** = net of the trade minus the mean of all eligible coins of the same bar bought and sold at the same moments with the same cost. **Book** = 20 equal slots, a random choice when they are short, one a year: log growth minus the same exposure in the equal-weight market.
Beside them for every pair: signals a day, net, median, won, excess without the best 1%, excess by year, early share, share of the available 30-day rise kept, days held, deepest fall.

## 4. Who dethrones START + B
All must hold, against START + B:
1. excess a trade larger with P >= 80% (draws of whole months); 2. larger in at least 3 of 4 years; 3. net > 0; 4. excess without the best 1% not smaller; 5. book advantage larger on average and in at least 3 of 4 years; 6. at least 25 signals in every year;
7. **the price of choosing:** its z (gain / its spread over the draws) is larger than the best z of all challengers in at least 4 of 5 fair histories (1001-1005; every model trained there anew);
8. **leave one year out:** the pair with the best z on three years beats START + B on the left year, averaged over the four, in excess a trade.
Not eligible, because they already lost a look at later years: STRICT, P6, REL, MONEY (shown in the table all the same). Of several, the largest z.

**Answer to the operator's question,** always printed: how many pairs are better and how many worse than START + B at 80%, and in what share of the draws START + B is the best of all eligible pairs.
A winner = a proposal of one look at 2024-26 (the operator's decision). No winner = START + B stays as "not beaten", which is not "proven best".

## 5. Tests before the code (`trader/test_championship.py`)
A coin held by this pair is not bought again, and a shorter exit frees it earlier; confirmation uses only closed bars; fixed holding ends with the series; the benchmark sells at the same moments and pays the same cost; QUIET buys at the start of a day only; the chance of being the best sums to one; every condition is needed; an ineligible pair cannot win.

## 6. Log
