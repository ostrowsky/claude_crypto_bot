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
