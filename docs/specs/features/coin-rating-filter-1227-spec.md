# The coin model as a filter of the bot's signals (2026-12-27)

- **Status:** registered before the calculation. Offline research in `trader/coin_rating_filter.py`; nothing in the bot changes. **Operator, 2026-12-27:** «Да, проверить».
- **Why:** the single model of `regime-cascade-1227-spec.md` ranks coins better than chance in 2020-23 and again in 2024-25 (+0.34 pp a week), but earns nothing as a purchase rule. The bot's purchases are 0.49 pp worse than ordinary coins of the same bar with exit B (`bot-signals-patient-exit-1227-spec.md`). Question: are the bad ones the coins the model rates low?
- **Truth harness:** TH-01, TH-03, TH-04, TH-06, TH-08, TH-10, TH-11, TH-12, TH-13.
- **Disclosed:** these signals were used many times; the filter by the 24-hour return on them gave +0.57 pp and was not recommended (`extended-coin-filter-1227-spec.md`). The rating has never been computed on 2026. A pass is therefore only a reason for a forward SHADOW record, never for switching a filter on.

## 1. Population and rule
- The bot's real signals 2026-03-01..2026-11-03: the archive of all pairs, which the ranks of the model need, ends on 2026-11-04. No substitute ranks are used for later signals.
- **Rating:** the model trained on everything whose 7 days ended before 2026-01-01, applied at 00 UTC of the day of the signal, so it is known before the signal. The coins of the bot's list are ordered by the forecast.
- **Removed:** a signal in a coin of the lower half of the list. A coin without a rating (turnover below 1 M, fewer than 20 rated coins) is kept. The half is the only share tested.

## 2. Measures
Those of `extended-coin-filter-1227-spec.md` section 2, by the same code: money with exit B minus ordinary coins of the same bar, net with the bot's own exit, share of early purchases of multi-day rises, day leaders and rises reached, against 1 000 random removals of the same number inside every month.

## 3. Decision, trial level 80%
**SHADOW_WORTH** when all hold: money of kept minus removed > 0 in 80% of the draws of months; net with the bot's own exit of kept minus removed > 0; positive money gap in at least two thirds of the months; the early share among kept is not below that of all signals; early day leaders lost are at most the median of random removal.
Only the leaders condition fails -> TRADE_OFF, the operator's choice. Otherwise NOT_PASSED and the rating is closed as a filter of these signals.

## 4. Printed, decides nothing
The five groups by rating; the money gap among signals outside the highest fifth by 24-hour return (is the rating more than the earlier filter); whether the kept signals beat ordinary coins and earn after costs.

## 5. Tests before the code (`trader/test_coin_rating_filter.py`)
The rating of a day does not change when later prices change and exists on the last days, where the 7-day result is unknown; the order is inside the list only; a coin without a rating is kept; the decision needs every condition; the earlier filter gives the same numbers after its code was split.
