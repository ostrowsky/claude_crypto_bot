# Every Binance spot coin in the signals the reader receives (2026-12-28)

- **Operator, 2026-12-28:** «включи в watchlist все монеты доступные для покупки spot на Binance». This replaces the rule "93 coins, do not expand" of CLAUDE.md section 14.
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-07, TH-08, TH-10, TH-11, TH-12, TH-13.

## 1. The list
Pairs with USDT that trade on Binance spot (`exchangeInfo`: status TRADING, spot allowed). Left out by the official tag of the exchange: stock tokens (`bStocks`) and stablecoins (`stablecoin`, plus fiat).
On 2026-12-28: 541 pairs, 131 stock tokens. The list is refreshed every day, a coin that stops trading leaves it.

## 2. Check before switching (registered before the calculation)
`trader/trend_all_coins.py`, maximum-period backtest 2020-2026. The window was used before (`trend-wide-training-1227-spec.md`), and coins outside the list with a turnover of 1 M USDT a day or more are already judged there:
+0.87 pp a trade [+0.51, +1.24], HOLDS. New are the coins BELOW 1 M USDT a day, which that check left out and which are most of the added ones today.
- START model trained on the 93 coins, market features and floor of the 93 coins, exit B, costs 0.30%. Money = trade minus the mean of the same group of coins at the same bar.
- Groups by the 20-day turnover at the bar: 0.1-1 M USDT a day, and below 0.1 M.
- **A group is admitted** if money is above zero in 80% of draws of months and in at least 4 of 7 years, and also with costs of 0.60% the mean net is not below zero. Otherwise its coins are watched, but do not send signals.

## 3. The leader-of-the-day message on every coin (measured 2026-12-28, `trader/leader_all_coins.py`)
Same rule on 15m candles 2025-01..2026-11, 611 pairs, every message of the day (at most 3).

| list | messages a day | still in the top 3 at the close | in the global top 20 | median to the close |
|---|---|---|---|---|
| 93 coins, 2025 / 2026 | 1.67 / 1.88 | 68% / 70% | 74% / 74% | -0.7% / -0.8% |
| every coin, 2025 / 2026 | 2.98 / 3.00 | 37% / 32% | 76% / 71% | -3.7% / -5.0% |

On every coin the message comes at the top of a spike. It stays on the 93 coins.

## 4. Result of section 2 (`docs/audit/results/TREND_ALL_COINS.json`)
| 20-day turnover a day | signals 2020-26 | net a trade | against the same group at the same bar (80%) | probability | admitted |
|---|---|---|---|---|---|
| 1 M USDT and more | 4 286 | +1.93% | +0.87 pp [+0.51, +1.24] | 0.999 | yes |
| 0.1-1 M | 1 875 | +2.46% | +0.04 pp | 0.56 | **no** |
| below 0.1 M | 70 | +5.40% | -0.53 pp | 0.23 | **no** |

The gain of the first group rests on rare large trades (-0.03 pp without the best 1%); 2024-26 +0.30 pp (0.83).

## 5. What changes
- **The list.** `files/universe.py` writes `.runtime/universe/coins.json` once a day: every pair of section 1. A refresh that fails, or that would lose more than a fifth of the coins, leaves the old list. A pair without a tag record is left out until it has one.
- **Trend signals.** Every coin of the list is downloaded and scored every 4 h. Market features, floor and weekly learning stay on the 93 coins (training on all coins gave nothing, `trend-wide-training-1227-spec.md`).
  A coin outside the 93 is bought when its score passes the same floor AND its 20-day turnover is at least 1 M USDT a day (section 4). A held coin that leaves the list is followed until its sale.
- **Menu.** "Список монет" shows the whole list and says which rule watches what.
- **Stays on the 93 coins, on purpose:**
  - ordinary rules: they send nothing since 2026-12-27 and lose 0.44% a trade; on 396 coins they would fill the ten places with new coins, multiply the logs by four and spoil the open readouts and the North Star history;
  - leader of the day: section 3; crash message: the rule "half of the coins fell 10%" was tested on these coins;
  - models, labels, metrics: point in time, a coin added today is not a miss of last month.
  `files/watchlist.json` therefore remains the list of these 93 coins.
- **Repair on the way.** `config.WATCHLIST_FILE` was relative: a script started from the repository root silently used the built-in list of 91 coins (liveness check, readouts). Now absolute.

**Shadow / canary.** The signals are trial messages without a position. Coins outside the 93 carry `outside` in their events; readout TREND-SIGNALS keeps its registered population (the 93), the new readout TREND-SIGNALS-ALL judges the others.
**Rollback:** `TREND_ALL_COINS_ENABLED = False` (read at every step, no restart). Open signals are still followed to their sale.

**Dry run on a copy of the live state, 2026-12-28 11:42.** 396 coins; 177 scored (the 93 less young ones and 84+ others with enough turnover); scores of the 93 equal to the live step (ZIL 0.0734), floor 0.3587, no purchase.
A step takes 68 s; the first download of the new coins 9 minutes, done by hand before the switch.

## 6. Tests (`files/test_all_spot_coins_1228.py`)
Written before the code: selection by tags; failed and shrinking refresh; core first and without repeats; same scores of the 93 with and without the others; no purchase below the turnover; no purchase of a young coin; a held coin that left the list; benchmark and readouts keep their coins; flag off; non-ASCII name in the request; list text fits a message; path from another folder.
