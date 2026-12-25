# Revision of the rejected rules at the 80% level, GPT's rules, and their combinations (2026-12-25)

- **Status:** pre-registered. Offline research in `trader/rule_lab.py`; nothing in the bot changes.
- **Operator, 2026-12-25:** «Проведи ревизию всех отвергнутых ранее правил при новом пороге. также используй эксперименты GPT. Комбинируй правила. Твоя задача - найти правило, сигнализирующее о начале
  устойчивого дневного или многодневного тренда и о выходе из него перед или сразу после начала разворота».
- **This changes `acceptance-levels-1225-spec.md`:** its line "nothing is re-judged afterwards" is lifted by the operator for TRIAL signals. Verdicts for money and live gates stay as they are.
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13.

## 1. Two parts of the revision
**A. On paper.** Every rejected record is listed (`already_tried_*.jsonl`, GPT's specs). A record is a candidate when it is a long spot signal of a start or an exit from a trend. For the rest
(carry, shorts, pairs, execution, gates of the live bot) the 80% trial level does not apply. Records that need data which is not on this machine (order book, wallets, fees, bot events) are judged from their
stored interval: passes when the share of draws above zero (normal reading of the interval) is >= 80% AND the net trade is > 0.
**B. On prices.** Every price rule that has an exact text is run again on one ruler (sections 2-4), then combined (section 5).

## 2. Data
The bot's 93 coins, Binance spot 4h klines from the public archive (S3 mirror), 2017-08 .. 2025-12. Gaps up to 12 bars are filled flat, longer ones cut the series. Survivors only: absolute results of
early years are too good; the shuffled histories have the same coins and the same drift. **2026 is not downloaded** until one frozen rule has passed section 5.
Disclosed: all these years were seen before, by us and by GPT. MDT and P6 were read on 2026 too.

## 3. Library
Decision at a 4h close, fill at the next open, 0.30% a round trip, one position a coin, **at most 2 signals a UTC day** (larger 30-day turnover first).
- **Triggers, ours:** `DON5 DON10 DON20 MA7_25 MA3_10 TURN2 TURN3 GRIND4 GRIND6` (216 grid), `P6`, `QUIET`, `SURGE`, `DIP` (-8% in 3 days above the 50-day mean), `VOLUP` (3x volume, rising day), `XSMOM` / `XSREV` (enters the
  top / bottom 5 of the 14-day / 7-day ranking).
- **Triggers, GPT's:** `G_B`, `G_HI24` (24h high), `G_RECOV`, `G_INDEP`, `G_CAPIT`, `G_CONT`, `G_RANGE` (swing-regimes, loose settings, the ones GPT selected), `G_REG` (4h base recovery, EMA / RSI / ADX as in GPT's config,
  re-created).
- **States (filters):** breadth above the 25-day mean >= 50%; breadth rising over 24h by >= 10 points; coin's 7-day return above the median; coin beats BTC over 24h; BTC above its 56-day mean; BTC +3.2% in 24h; sd <= 3%; sd <= 4%;
  turnover in the lowest 40%; taker buys > 52% of 24h volume; volume 24h > 1.5 of the previous 6 days; range 24h below that of the previous 6 days; smooth 48h rise R2 >= 0.65; close above the 99-day mean; close at most 2 sd
  above the 5-day low. Also "trigger X fired in the last 2 days" for every trigger.
- **Exits:** `TR2 TR3` (2 / 3 sd below the highest close), `EXB` (exit B), `CLX` (TR3, and sold into a climax: gain >= 4 sd and +2 sd in 24h), `DL5` (5-day low, with TR3), `MA10` (10-day mean, with TR3), `LOCK` (GPT: 3 ATR trail, 90% of
  the gain locked after max(6%, 3 sd)).
- Not re-run on prices and why: models (picker, DIR, D: they are models, judged in part A), AW + S (GPT's CatBoost with sizing; its own control earns the same with random coins at the same moments), rules on 15m / 1h.

## 4. Ruler
Hindsight labels: `p6_core.rises` (gain >= max(8%, 4 sd), >= 4 days, ended by a 2.5 sd fall).
- **net** — mean trade after costs. **good** — share of signals bought in the first third of such a rise and sold with at least half of the rise's log gain. This is the operator's goal in one number.
- **Shuffled histories:** 4h bars permuted inside 60-day calendar blocks, the same order for all coins (`gpt_models.shuffle`); 60 worlds. The whole library and search run in each world.
- **TRIAL in a window** needs all: (1) net > 0; (2) >= 80% of month draws above zero for net; (3) net above >= 80% of the worlds; (4) good above >= 80% of the worlds; (5) >= 60 trades a window.
- Revision of a single rule: TRIAL in both 2018-03..2022-11 and 2023-01..2025-12.
- **How many pass by luck** is measured, not assumed: each world is judged as if it were the real one against the others. The count on real data is shown next to that.

## 5. Combinations
All: trigger x (none, one state or recent trigger, two states) x exit.
- **Choice on 2018-03..2022-11:** among rules that are TRIAL there with >= 120 trades, the largest sum of the two z against the worlds (net and good). Its z is compared with the best z found by the same search in each world.
- **Confirmation on 2023-01..2025-12, once, for that one rule:** TRIAL conditions. Beside it, not a verdict: what share of the 50 best rules of the choice window are TRIAL in the confirmation window, against the same share in the worlds.
- **2026, once,** only if the confirmation passed: net > 0, net and good above >= 80% of the worlds. Then a trial in the bot is the operator's decision.
- Nothing chosen or confirmed -> NOT_FOUND, with the closest rule and its numbers.

## 6. Tests before the code (`trader/test_rule_lab.py`)
No look-ahead for every trigger, state and exit; the shuffle keeps the bars of a block and the order across coins; parity with `p6_core` (sd, ATR, swing, P6, rises) and `exit_b`; cap, one position, priority; `good` on a hand-made path; the judge.

## 7. Log
**2026-12-25, main run (24 192 rules, 60 worlds, commit 2e4a2ed).**
- Single rules: 0 of 168 are TRIAL in both windows (0.9 by luck).
- Combinations: the choice took `DON20|RS7&NOT_FAR|TR3` (20-day high, 7-day return above the median, close at most 2 sd above the 5-day low, sold 3 sd below the top). Confirmation 2023-25: 177 trades, net +4.05%, good 5.1% against 1.2% in the
  worlds, but only 78% of month draws are above zero (t 0.78, 80% needed). **NOT CONFIRMED.** By section 5 the answer is NOT_FOUND and 2026 stays closed.
- 1 212 combinations are TRIAL in both windows, 87 on average in the worlds, at least 1 212 in none of 60. Of the 50 best of the choice window 20% repeat, 5% in the worlds (7% of the worlds do as well).
- **CORRECTED the same day.** This place first said that the 60-day block shuffle weakens the bars after a rise by construction and is too easy a null. Measured afterwards on 12 worlds: the 10 days after a 20-day high are +0.20 pp (log)
  above the average bar [-1.42, +1.39], so no such defect is seen. In the real history they are +3.64 pp above it. What the worlds lack is the persistence of the whole market over weeks; the next line shows whose it is.
- Exploratory control "all other coins bought at the same bar with the same exit": the chosen rule 2023-25 is at -0.14 pp (t -0.07) and good 5.1% against 7.8%. Its money is the moment of the market, not the coin.

## 8. Amendment: one rule on coins that took no part in the choice (written before their prices were downloaded)
Exploratory choice on seen data: among the 311 rules that are TRIAL in both windows with >= 300 trades in each, the one with the largest smaller share of `good`: **`G_REG|BTC_UP3|TR3`**. Both parts are GPT's: a 4h recovery (EMA20 rising, RSI 50-70,
ADX >= 18, MACD improving) while BTC is up >= 3.2% in 24h; sold 3 sd below the highest close. On the 93 coins: good 10.4% / 10.2% against 8.3% / 6.5% for other coins at the same bar; net minus them +1.30 (t 0.87) / +0.89 pp (t 0.98).
- **Data:** every other USDT spot pair of the archive, delisted ones included, 2017-08..2025-12, without stablecoins, fiat, wrapped coins, gold and leveraged tokens. BTC is only the reference. Coins count from a 30-day turnover of 1M USDT a day.
  A trade alive when its coin disappears closes at the last close.
- **The rule is frozen.** Same cost, cap and position rule. Fills 2018-03..2025-12.
- **Control:** the mean over all other eligible coins of the same set, bought at the same bar with the same exit. It has the same moment of the market.
- **PASS needs all:** net > 0 over the whole period and in 2023-25; net minus control > 0 in >= 80% of month draws (t >= 0.84) over the whole period and > 0 in 2023-25; good minus control > 0 with t >= 0.84; >= 300 trades.
- The moments (BTC days) are the same as on the 93 coins, so this tests the choice of the coin; the moment is tested only by new time. PASS therefore opens the single 2026 look on both sets together: net > 0, net and good above the control.
  FAIL ends the search on prices.

**8a. Second frozen rule, added while the archive was still downloading, before any price of the other coins was read.** Part A found one stored record that passes the 80% level: the quiet-recovery detector (GPT's code, our test of 12-17,
`recovery-exits-1217-spec.md`): 1 288 signals 2024-26 on coins outside its design, early 19.0% against 12.3%, with the 8 ATR trail net +4.26% [-3.29, +14.24] (about 83% of draws above zero) and +2.03 pp [-0.06, +4.53] over random entries of the same
month (about 96%). Its flaw for this task is the exit: 0 of 48 trends sold near the top. On the 93 coins the same detector with the 3 sd trail gives good 12.3% in 2023-25 (8.6% in the worlds, 373 trades) and net +2.31%. Second rule: **`QUIET|-|TR3`**.
Not fully unseen: the detector (not this exit) was read on many of these coins.
- With two rules each must reach 90% instead of 80%: t >= 1.28 in both month-draw conditions of section 8. Everything else is unchanged.

## 9. Result (2026-12-25): NOT_FOUND
**Other coins, one look (453 pairs with their delisted ones, 1M USDT a day, 2018-03..2025-12). Both rules FAIL.**

| | trades | net per trade | same moment, other coins | difference | good | good of others | early |
|---|---:|---:|---:|---:|---:|---:|---:|
| `G_REG\|BTC_UP3\|TR3`, all | 1 033 | +5.90% | +5.25% | +0.65 pp (t 0.44) | 6.3% | 6.0% (t 0.40) | 18.6% |
| 2023-25 | 428 | -1.56% | -0.59% | -0.97 pp | 4.2% | 4.4% | 16.6% |
| `QUIET\|-\|TR3`, all | 437 | +1.58% | +1.79% | -0.21 pp (t -0.23) | **8.9%** | **4.7% (t 2.51)** | 21.5% |
| 2023-25 | 396 | +1.83% | +2.26% | -0.43 pp | 8.8% | 5.0% (t 2.11) | 22.0% |

- `QUIET|-|TR3` is the closest rule to the task: it is bought early and sold with at least half of the rise about twice as often as other coins at the same moment, on the 93 coins (12.3% against 8.6% in the worlds, 2023-25) and on the others. But that
  is 1 signal in 11, its trade earns no more than another coin at that hour, and it lost in 2022 (-2.4%) and 2025 (-2.6%). It buys only quiet coins (sd <= 3%), so part of the lead in `good` can be the smaller rise that such a coin needs.
- Common reading of all the tests: the money of a price rule on 4h bars is the moment of the whole market. Which coin the rule picks adds nothing that repeats.
- By section 8 this ends the search on prices of these years. 2026 was not opened.

**Part A, stored records at the 80% level** (normal reading of the stored interval; both the advantage and the net trade are needed).

| record | advantage over its control | net trade | at 80% |
|---|---|---|---|
| quiet recovery, 8 ATR trail (12-17) | +2.03 pp [-0.06, +4.53], ~96% | +4.26% [-3.29, +14.24], ~83% | **passes on paper**; 0 of 48 trends sold near the top; with the 3 sd exit it fails section 8 |
| trend picker, START (12-25) | +0.86 pp [-0.08, +1.84], ~96% | +0.84% | below 3 of 5 shuffled histories: no |
| CAP_W4_X50_H24 (11-04) | random p95 1.45% | +3.57% [-0.28, +7.21], ~97% | passes, but it is a 24-hour bounce, 50 events in 5 years, not a trend; its own shadow runs |
| P6 on coins never on Binance (12-18) | +0.95 pp [-0.81, +2.85], ~85% | +0.04% [-1.40, +1.63], ~52% | on the edge; against bars in the same position +0.12 pp, net negative 2024-25: no |
| multi-day grid of 216, winner (12-16) | early 36% against 37% | -0.71% | no |
| BTC 20-day high, exit B (12-25) | above 72% / 78% of the worlds | +1.41% | no |
| BTC rebound, wide trail (12-25) | caught 37% against 50% | +1.08% | no |
| fees as published (12-22) | +0.34 pp [-0.31, +1.07], ~83%; against the market -0.06 | not above the market | no |
| low-turnover coins (12-22) | +0.85 pp over the rest | -0.87% | no |
| TF-ENS top-20 (11-18) | below the random p95 | +0.010 %/day [-0.020, +0.043], ~73% | no |
| exchange outflow, own order book, book shift (12-20..22) | -0.38, -3.95 pp early, +0.07 (~58%) | | no |
| XSMOM, S1 reversal, MD, N8, DIR, DPOS, TM, RV | below their controls | | no |
| GPT: five swing regimes, breakouts, regime-start watch | own criteria failed, net < 0 | | no |
| GPT: AW + S | +1.62% a trade against +1.69% for random coins at the same moments | > 0 | no |
| GPT: D QVK / NVK on P6 | +0.38 pp [-0.58, +1.39], ~78% / +0.77% [-1.60, +2.65], ~76% in our re-run | | no |

Not in the table, because the trial level does not apply: carry, shorts, pairs, execution, options, gates and exits of the live bot (intraday entries).
Results: `docs/audit/results/RULE_REVISION.json`, `RULE_REVISION_OTHER_COINS.json`. The downloaded archive and the worlds lived in the cloud container and are not kept; `rule_lab.py` rebuilds the numbers from the public S3 archive.
