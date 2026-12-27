# Each kind of entry of the bot against ordinary coins (2026-12-27)

- **Status:** registered before the calculation. Offline research in `trader/entry_kinds.py`; nothing in the bot changes. **Operator, 2026-12-27:** «Да, сравнить».
- **Why:** all signals together are worse than ordinary coins of the same bar (-0.49 pp, `bot-signals-patient-exit-1227-spec.md`) and filters by coin only bring them level (`coin-rating-filter-1227-spec.md`). Maybe one kind of entry works and the others pull the mean down.
- **Truth harness:** TH-01, TH-03, TH-04, TH-06, TH-08, TH-10, TH-11, TH-12, TH-13.
- **Disclosed:** these signals were used many times. Known by kind before: the own result of `impulse_speed` (paused by the bot when it loses) and of some others with the bot's exit; never the advantage over ordinary coins with exit B. A pass is a reason for a forward SHADOW, not for switching kinds off.
- **Counted before writing, no outcome:** of the seven kinds only four still fire. `retest`, `breakout` and `strong_trend` have no signal since the start of May. A paused `impulse_speed` is recorded by the bot as `trend`.

## 1. Kinds
Kind x timeframe as logged at the entry, with at least 50 signals in each period: expected 8 (alignment, impulse, impulse_speed, trend x 15m, 1h).
Spring = 2026-03-01..07-31, autumn = 2026-08-01..12-18.

## 2. Measures
Money = exit B from the next 4h bar minus the mean of the watchlist coins bought at the same bar with the same exit. Net = the bot's own entry and exit after costs. Draws take half-months, because signals of one time are not independent.

## 3. Decision, trial level 80%
Chosen = kinds with money > 0 in spring. **SHADOW_WORTH** when, for the signals of the chosen kinds in autumn together:
1. money > 0 in 80% of the draws;
2. money above 80% of 1 000 histories in which the names of the kinds are mixed inside every month and the same choice is made;
3. net with the bot's own exit > 0.
1 and 2 without 3 -> PART: the kinds choose better coins, but not with the present exit. Nothing chosen or 1 or 2 fails -> NOT_PASSED: no kind is a working one, a new source of entries is needed.

## 4. Printed, decides nothing
Every kind in both periods; the correlation of the order of the kinds between the periods; the choice in the other direction (autumn chooses, spring judges); early purchases of multi-day rises and day leaders by kind; what the bot would lose of early leaders in autumn with the chosen kinds only.

## 5. Tests before the code (`trader/test_entry_kinds.py`)
A planted good kind is chosen in spring and passes in autumn; a kind good only in spring fails; equal kinds pass in about the share the level allows, not more; mixing keeps the number of every kind in every month; rare kinds are left out.
