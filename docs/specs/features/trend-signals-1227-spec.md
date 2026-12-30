# Trial signals of multi-day trends, impulse 15m off, weekly learning (2026-12-27)

- **Status:** live since 2026-12-27, trial. **Operator, 2026-12-27:** «нужно заместить текущую [конфигурацию] лучшей, даже если она не идеальная. бот должен сегодня начать с более лучшей стартовой позиции и непрерывно совершенствоваться, например с использованием RL».
- **Files:** `files/trend_core.py` (a copy of the research rule), `files/trend_signals.py` (step, learning, messages), wiring in `files/monitor.py`, `files/botlog.py`, `files/config.py`, readouts in `files/readouts.py`.
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-06, TH-07, TH-08, TH-10, TH-11, TH-12, TH-13.

## 1. Evidence, and what it does not show
Maximum-period backtest of the rule used here (`trend-picker-1225-spec.md`, `trend-picker-2026-1226-spec.md`), 93 coins, 4h bars, exit B, cost 0.30%:
| period | signals | net a trade | against all coins at the same bar (80%) |
|---|---|---|---|
| 2020-2026, a new model every year | 1 009 | +1.70% | +0.36 pp [-0.19, 0.93] |
| 2024-25 | 254 | +0.84% | +0.86 pp [-0.08, 1.84] |
| 2026, the single look | 120 | +0.99% | **-0.17 pp [-0.89, 0.63]: NOT_PASSED** |

- On the bot's own days (`picker-vs-bot-1227-spec.md`): +1.42% a trade against -0.44% for the present signals, early purchases 26.5% against 9.8%, a book of 20 places x1.07 against x0.22. By the rule of that comparison the bot's signals stay (less growth for a day in the market).
- **No advantage over other coins of the same moment is proven.** The gain over the bot comes from fewer and calmer moments and a patient exit. In 2026 about 35% of the trades were won; the mean rests on rare large moves.
- This is the operator's decision against two registered verdicts (NOT_PASSED, KEEP); hence "trial" in every message, no position of the bot, no order.
- `impulse` on 15m (`entry-kinds-1227-spec.md`): 530 signals, -2.59 and -1.69 pp against ordinary coins in the two halves of 2026, 5.3% early purchases against 10.2%. Cost of switching off: 16 of 154 early day leaders, 7 of 288 early multi-day trends. Exploratory, chosen after seeing the table.

## 2. The signal (`TREND_SIGNALS_ENABLED`)
1. A minute after every closed 4h bar the bot starts a separate process: public candles, 26 features, score of the working model, floor of the last 90 days, every coin at or above the floor that is not held is bought; **no limit on the number** (operator, 2026-12-27: quality matters, not quantity).
2. Purchase price = open of the new bar. If more than 45 minutes have passed (the bot was off), nothing is bought at that bar. Fewer than 80% of the coins fresh: nothing is decided.
3. Sale by exit B after every closed bar; the message gives the net and an equal purchase of all coins over the same time.
4. Purchases of one bar come in one message. Every signal is sent once; a failed one waits for the next bar. A broken state file stops the step and never resets the positions.
5. State, candles, models, journal: `.runtime/trend/`. Events `trend_signal_buy`, `trend_signal_sell`.
6. Under an ordinary purchase message one line says that it is an observation of an active coin, not the start of a multi-day trend.

## 3. impulse 15m (`IMPULSE_15M_ENABLED = False`)
A candidate that passed all gates ends before the portfolio check and is recorded as `impulse_15m_shadow`.

## 4. Continuous learning
Two models work side by side on the same 26 features: `START` learns where the first third of a multi-day rise is, `MONEY` learns the result of the trade minus all coins. Once in 7 days:
1. Both are trained again on everything older than 120 days (an outcome needs its future).
2. A new model is compared with its predecessor on the last 120 days, which neither has seen: result (for START also the early share) of the five best coins of a bar minus all coins, weeks drawn at random. It takes over unless it is worse even at the upper 80% bound.
3. **The choice between the arms, the reinforcement part.** The reward of an arm is the mean result of its closed trades of the last 365 days minus all coins at the same bars, by models that had not seen those days. The better arm sends the signals. Fewer than 5 trades: the present arm stays.
The outcome of an arm is known for every bar whether or not its message was sent, so nothing has to be tried at random at the reader's cost. This is a learner with full information, not a network with its own exploration: at 0.35-0.5 signals a day there would be too few rewards for one (learned exits and the entry bandit failed here before).

**History 2020-2026** (`docs/audit/results/TREND_LEARNING.txt`; exploratory, several variants seen, not a passed test):
| rule | signals | net a trade | minus all coins (80%) | 2026 |
|---|---|---|---|---|
| START, new model every year / half-year | 1 009 / 1 060 | +1.70 / +1.50% | +0.36 [-0.19, 0.93] / -0.21 [-0.77, 0.35] | -0.12 / -0.85 |
| MONEY, every year / half-year | 1 181 / 1 096 | +3.66 / +4.52% | **+1.29 [0.74, 1.86]** / +1.72 [1.13, 2.32] | -0.73 / +0.37 |
| choice by the last 90 / 180 days | 926 / 977 | +3.22 / +3.15% | +0.36 / +0.91 | +0.16 / -0.29 |
| **choice by the last 365 days** | 990 | +4.40% | **+1.72 [1.10, 2.37]** | +0.37 |

- MONEY was dropped on 2026-12-25 for its low early share and because of shuffled histories that were found defective a day later; it was never judged again. On five fair histories it gives -0.58..+0.06 pp, on the real one +1.29, and +1.22 [0.63, 1.83] against the ten coins of the nearest volatility.
- **Limits.** Its advantage is mostly 2020-23 (+1.82); 2024-26 gives +0.42 [-0.31, 1.17] with yearly models. Without the best 1% of trades +0.35. Only 8% of its purchases are early (START 23-26%). The coin list is today's. Looking at 2024-26 for this arm used up those years for it.
- More frequent training is not proven to help: START got worse, MONEY better.

## 5. Readouts, fixed now
- `TREND-SIGNALS`, due 2027-06-27, at least 150 days and 40 sales. KEEP: lower 80% bound of net minus all coins > 0 and mean net > 0. ROLLBACK_SUGGESTED: upper bound < 0 or mean net < -1.5%. Otherwise inconclusive. At 0.35 signals a day only a large advantage can be shown by then. **Replaced 2026-12-30, before the first purchase, by the criteria of `start-random-twins-1230-spec.md`** (same for TREND-SIGNALS-ALL).
- `IMPULSE-15M-OFF`, due 2027-03-27, at least 60 days and 60 candidates: 24 h return minus all coins; the switch stays off while the upper 80% bound is below zero; ROLLBACK_SUGGESTED if the lower one is above.
Rollback: the two flags back + restart.

## 6. Tests before the code (`files/test_trend_signals.py`)
The copy gives the numbers of the research code; the table does not see the future; the live sale is the research exit at the same bar; a purchase once, never at an old price or for a coin that is behind; a worse model does not take over; messages once and after a network failure; the whole learning cycle on made-up coins; the choice of the arm; the readouts reach their verdicts; the impulse switch stands before the portfolio check.

A trade sent by one arm is sold by the same exit B after a change of the arm.

## 7. Log
### 2026-12-27: built, first models
The live table equals the research table on 546 bars x 93 coins x 26 features (0.005% of the values differ by more than 1%, only the volume features).
First learning, last 365 days, closed trades: START 154 trades, net +1.30%, early 26.3%, -0.15 pp against all coins; MONEY 182, +0.33%, early 6.1%, -0.30 pp. **START sends the signals.** Both are slightly behind the average coin of the same bars this year: the start is better than the ordinary signals of the bot (-0.44% a trade), not better than the market.

### 2026-12-27: the limit of 2 a day removed
Operator: «не ограничивай бота количеством сигналов. мне важно их качество а не количество». The limit was left in against the same decision made earlier that day. Check on 2020-2026, a new model every year, months drawn (80%), output in `TREND_NO_LIMIT.txt`:
| | signals | net a trade | minus all coins | 2024-26 minus all coins | book of 20, 2024-26 |
|---|---|---|---|---|---|
| START, 2 a day | 1 037 | +2.08% | +0.91 [0.40, 1.43] | +0.38 [-0.34, 1.14] | x1.17 |
| **START, no limit** | 2 237 | +1.65% | +0.66 [0.37, 0.94] | **+0.53 [0.27, 0.79]** | x1.33 |
| MONEY, 2 a day | 1 181 | +3.66% | +1.29 [0.74, 1.86] | +0.42 [-0.31, 1.17] | x1.22 |
| **MONEY, no limit** | 1 391 | +4.30% | +1.26 [0.74, 1.79] | **+1.18 [0.50, 1.91]** | x1.66 |

The floor (the score reached by 1.5 coin-days a day in the last 90 days) is the quality filter and stays: at 4 the advantage falls to +0.07 / +0.55 pp, at 0.25-0.5 it is not better in both arms. START then gives about 1 signal a day, up to 51 on one day, 35% won; such a day is one event of the market.
Limits: years already seen, no fair histories for the version without a limit, the total number of signals is not a number of independent trials. START has 1 009 signals in section 1 and 1 037 here: two separate runs of the training, the reason was not looked into.
The readout TREND-SIGNALS is unchanged; its weeks are drawn as whole groups.
Learning repeated without the limit, last 365 days: START 450 trades, net +1.91%, +0.69 pp, early 24.4%; MONEY 262, +1.32%, +0.22 pp. START keeps sending. Live since 17:58 UTC.

## 9. Only START sends (operator, 2026-12-27: «Да, запретить»)
TH-01, TH-03, TH-07, TH-08, TH-10, TH-12, TH-13.
**Reason.** The choice of section 2.3 compares the arms on the 93 coins that are alive today. On 493 coins outside the list the maximum-period backtest 2020-2026 (`trend-wide-training-1227-spec.md`) gives START +0.87 pp a trade [+0.51, +1.24] and MONEY -0.34 [-1.08, +0.37]: MONEY gains on pairs that still trade (+1.05) and loses on those delisted later (-1.97). The last year on the list can therefore prefer MONEY for a wrong reason.
**Change.** `TREND_SIGNALS_ARM = "START"`: the step and the learning use this arm whatever `model.json` or the last year says. Both arms are still trained weekly behind the guard and MONEY is still scored; the arm the old rule would choose is written as `best` in `model.json` and the journal, for observation only. A guard against a worse START model is unchanged, so the learning loop stays; only a choice measured on survivors is removed.
**Unknown value** stops the step instead of sending by an unintended model. **Rollback:** `TREND_SIGNALS_ARM = ""` returns the choice by the last year. The step and the learning run as their own processes and read the setting each time: no restart of the bot is needed.
**Tests:** the fixed arm wins over the file and over a better last year of MONEY; the empty value restores the old choice; a wrong name stops; the step reads the START model and its year.
