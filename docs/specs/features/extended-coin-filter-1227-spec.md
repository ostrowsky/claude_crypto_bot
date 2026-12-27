# Not buying coins that already rose the most: what quality it gives and what it loses (2026-12-27)

- **Status:** done 2026-12-27: TRADE_OFF, not recommended. Offline research in `trader/extended_filter.py`; nothing in the bot changes. **Operator, 2026-12-27:** «не больше двух входов в день - не строгое требование. сигналов может быть больше приоритет - их качество».
- **Why:** the only robust line of the predictability map (2018-23) is negative: the highest risers of 24 h fall behind. 39% of the bot's signals are such coins. The danger: day leaders are risers by definition, a filter may cut the target itself.
- **Truth harness:** TH-01, TH-03, TH-04, TH-06, TH-08, TH-10, TH-11, TH-12, TH-13.
- **Disclosed:** money by fifth on these same signals is already known (`quiet-riser-1227-spec.md`: highest fifth -0.83 pp, 4th +0.34, the others -0.29..-1.16). 2026 was used many times. What is new here is the loss of leaders and of trend starts. The rule comes from 2018-23 and has no parameter chosen on 2026.

## 1. Population and rule
The bot's real signals 2026-03-01..2026-12-18. A signal is REMOVED when the coin's 24-hour return at the last 4h bar before it is in the highest fifth of the watchlist. Later signals the bot would send in place of a removed one are unknown, so losses are an upper estimate.

## 2. Measures, kept against removed
- **Money:** exit B, minus ordinary coins of the same bar; and net with the bot's own exit.
- **Precision:** share of signals that are an early purchase (first third) of a multi-day rise; share that hit a day leader (watchlist coin among the exchange's top 20 of that UTC day by the immutable label store).
- **Reach:** multi-day rises with at least one early signal; day leaders with any signal, and with an early one (price at most 2.5% above the day's open), before and after the filter.
- **Base:** the same number of signals removed at random inside every month, 1 000 times: how much reach is lost by chance.

## 3. Decision (all, trial level 80%)
The filter is worth a SHADOW record in the bot (operator's decision) if: money of kept minus removed > 0 in 80% of draws of months; the share of early trend purchases among kept is not below that of all signals;
the early day leaders lost are at most the median of random removal. If only the leaders condition fails, the filter trades day leaders for trends: a choice for the operator, not a pass.

## 4. Tests before the code (`trader/test_extended_filter.py`)
Top 20 is ranked on the whole exchange before the watchlist is applied, thin days give no leader; reach counts a rise once; random removal keeps the number per month; the decision needs every condition.

## 5. Log
### 2026-12-27 - the first run computed but could not write its file (a numpy number in JSON); nothing was printed, only the type was changed
### 2026-12-27 - result (`EXTENDED_FILTER.json`): TRADE_OFF, not recommended
7 072 signals, 2 776 removed (39%), 10 months.

| | kept | removed | gap, 80% |
|---|---|---|---|
| exit B minus ordinary coins of the bar | -0.27 pp | -0.83 | +0.57 [-0.03, +1.15], p 0.89 |
| net with the bot's exit | -0.42% | -0.47% | +0.05 [-0.06, +0.15] |
| early purchase of a multi-day rise | 9.9% | 9.8% | +0.1 [-2.0, +2.0] |
| hit a day leader | 6.3% | 17.4% | -11.1 [-12.3, -9.8] |

| reached | now | after | lost | lost by random removal (median, 10-90%) |
|---|---|---|---|---|
| multi-day rises, early (553 in all) | 288 | 235 | 53 | 66 (58-75) |
| day leaders, any signal (802 in all) | 551 | 247 | 304 | 177 (163-191) |
| day leaders, early | 154 | 94 | 60 | 59 (51-67) |

- The leaders condition fails by one coin-day of 60, which is chance; the verdict stays as written. The substance does not hang on it: the precision of early trend purchases does not grow at all, and the kept signals are still worse than ordinary coins and lose with the bot's exit.
- Fewer messages, not better ones. It is not worth a change of the bot.
