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
