# Each kind of entry of the bot against ordinary coins (2026-12-27)

- **Status:** done 2026-12-27: NOT_PASSED, no kind is a working one; one kind, `impulse` 15m, is reliably bad (section 6, exploratory). Offline research in `trader/entry_kinds.py`; nothing in the bot changes. **Operator, 2026-12-27:** «Да, сравнить».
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

## 6. Log
### 2026-12-27 - result (code 2a20dc0, `ENTRY_KINDS.json`): NOT_PASSED
7 072 signals. `trend` 1h had too few signals in autumn (at least 50 are needed), so 7 kinds. Money in pp against ordinary coins of the same bar, 80% intervals by half-months; net in % with the bot's exit.

| kind | signals spring / autumn | money spring | money autumn | net spring / autumn |
|---|---|---|---|---|
| alignment 1h | 125 / 102 | **+0.83 [-0.56, +2.08]** | **-1.16 [-2.28, -0.21]** | -0.52 / -0.28 |
| trend 15m | 420 / 551 | -0.06 | -0.40 | -0.39 / -0.47 |
| impulse 1h | 89 / 85 | -0.12 | -0.80 | -0.57 / -0.36 |
| alignment 15m | 773 / 658 | -0.21 | -0.16 | -0.35 / -0.44 |
| impulse_speed 1h | 402 / 427 | -0.50 | +0.36 [-0.48, +0.90] | -0.39 / -0.58 |
| impulse_speed 15m | 1 108 / 1 054 | -1.13 | -0.01 | -0.35 / -0.45 |
| **impulse 15m** | 203 / 327 | **-2.59 [-4.15, -1.40]** | **-1.69 [-2.06, -1.27]** | -0.52 / -0.85 |

- The only kind chosen in spring, alignment 1h, was among the worst in autumn. The other way round (impulse_speed 1h by autumn) fails in spring. The order of the kinds does not repeat, correlation -0.18.
- With the bot's own exit every kind loses in both periods.

**Exploratory, found in the table and not registered: `impulse` 15m is the only place that repeats, and it is bad.** 530 signals (7.5%) against the rest:

| | impulse 15m | the rest |
|---|---|---|
| exit B minus ordinary coins | -2.04 pp | -0.36; gap 1.67 [1.23, 2.15] |
| net with the bot's exit | -0.73% | -0.42%; gap 0.31 [0.13, 0.51] |
| early purchase of a multi-day rise | 5.3% | 10.2% |
| hit a day leader | 8.1% | 10.9% |

- Money is negative in 8 of 10 months; without its 5 worst signals -1.68. It is not the known effect of the highest 24-hour risers: only 20% of these signals are such coins.
- Mixed names of the kinds give some kind as bad in both periods in 6% of 1 000 histories, so the search among seven kinds does not explain it well.
- **Price of switching it off:** 7 of 288 early trends (11 by random removal), 24 of 551 day leaders (34), but 16 of 154 **early** day leaders (11 by chance, 90% bound 16).
- It makes the rest a little less bad (-0.49 -> -0.36), not good. **Next (operator's decision):** switch `impulse` 15m off behind a flag, with its signals recorded in shadow for a readout.
