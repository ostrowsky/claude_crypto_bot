# A burst of news as a warning: leave a trend trade, or do not enter it (2026-12-25)

- **Status:** pre-registered before any outcome. Offline research in `trader/news_warning.py`; nothing in the bot changes.
- **Operator, 2026-12-25:** «проверь всплеск новостей как предупреждение о выходе». Origin: `outside-sources-1225-spec.md` section 8, where coins with a news burst did worse than others on 2018-23 (rank correlation -0.023, t -3.4, seen after
  the fact). So 2018-23 is **not blind** for this idea; 2024-25 is unopened for news.
- **Level:** trial (`acceptance-levels-1225-spec.md`), 80%. **Truth harness:** TH-01, TH-03, TH-04, TH-08, TH-10, TH-12, TH-13.

## 1. Trades
The bot's 93 coins, 4h bars. Entry: first bar with a new 5-day closing high (`HIGH5`), filled at the next open; exit B (6 ATR after the start); 0.30% costs; one position per coin, no daily cap. This is a plain multi-day trend trade: the
question is the warning, not the entry.

## 2. Warning
Headline counts and `z` of `outside-sources-1225-spec.md` section 8, read at 00:00 UTC for the day that just closed. `NEWS` = all headlines, `CAUSE` = event headlines without price words. A burst: z >= threshold and below it the day before.
- **LEAVE:** at the first burst while the trade is open, sell at the next open instead of waiting for exit B. Variants: source (2) x threshold 1.5 / 3 x always / only with at least +5% open profit = **8**.
- **SKIP:** no entry when z >= threshold at the last midnight. Source (2) x threshold (2) = **4**.

## 3. Measures
- LEAVE: per changed trade, result with the early sale minus result of exit B, in pp. Beside it: share of early sales within 24 h of the highest close of that trade; the change per trade over all trades; what happens to trades that end above +20%.
- SKIP: result against all covered coins at the same bar; mean of the kept entries minus mean of the skipped ones.
- Bootstrap over months. False histories: every coin's news series moved by its own number of days; the same warning then comes at arbitrary moments, which is the right comparison for "selling earlier".

## 4. Choice and look
- Choice 2018-2023: at least 100 changed / skipped trades, p >= 0.80 above zero, positive in at least 60% of the years, above at least 4 of 5 false histories. At most one LEAVE and one SKIP finalist, by z-score. None: STOP, 2024-25 stays closed.
- Look 2024-25 once: at least 40 changed trades, p >= 0.80, above at least 4 of 5 other false histories. 12 variants at 80%: a pass means a forward record, not proof.

## 5. Tests before the code (`trader/test_news_warning.py`)
A sale uses only news known at that bar and is filled at the next open; no sale before the entry or after exit B; the profit condition; the first burst only; the paired difference by hand; planted news before falls passes, noise does not; the skip
statistic by hand; the look refuses a second run.

## 6. Results
