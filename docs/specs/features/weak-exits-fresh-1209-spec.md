# RSI-divergence hold on fresh data, and how often the exit cuts day-leaders (2026-12-09)

- **Slug:** `weak-exits-fresh-1209`
- **Status:** research, no behaviour change. This is exploratory corroboration.
  The pre-registered confirmation is still readout `WEAK-HOLD-SHADOW`
  ([`weak-exit-shadow-1020`](weak-exit-shadow-1020-spec.md)), and this check
  neither replaces nor overrides it.
- **Trigger:** BTCUSDT 2026-12-09. The bot entered at 07:16 UTC at 48 224 (about
  24% into the day's move) and exited at 09:00 on "WEAK: RSI divergence" at
  +0.64%. The coin then rose to 50 995 (+5.7% from entry). The shadow logged
  `would_hold: true`.
- **Truth harness:** TH-01, TH-04, TH-06, TH-08, TH-10
- **Script:** `files/_backtest_weak_exits_fresh.py`. **Tests:** `files/test_weak_exits_fresh_1209.py`

## Fixed before the run

**Rule, unchanged.** `RSI_DIV | profit >= 0.5`: on a WEAK RSI-divergence exit
with a profit of at least +0.5% at that bar, hold on the trail. It was chosen on
2026-03..06 and accepted on 2026-07..10 (`weak-exits-1005-spec.md`).

**Engine and verdict, unchanged.** These come from `_backtest_weak_exits.py`
(`load_trades_with_reason`, `at_bar`, `hold_on_trail`, `stats`) and
`exit_validator.decide`:
- accept: rocket-day lower 95% > 0, all-trade lower 95% ≥ −0.10 pp, and at least
  60% of the months with ≥ 5 rocket-day trades are ≥ 0;
- the minimums stay as they are.

**Fresh slice.** Trades whose day is ≥ 2026-10-06, the day after the split
result was committed, through the last day of the 15m grid. Neither the choice
nor the test saw these days.

**Limit.** The offline engine is the plain trail (P-1) without the leader
switch. The live bot has had leader mode since 2026-09-28, and part of the
rocket-day gain may already be collected there. The shadow readout's primary
arm models that and this check does not.

**Also reported (descriptive, the whole period since 2026-03-01):**
- RSI-divergence exits on winner-days and rocket-days: counts, and the share of
  those days' exits;
- profit at the exit against hold-on-trail on those days;
- the live readout's accrual rate: changed rocket-day trades per day against its
  minimum of 40, and the projected time to reach it.

## Results (run 2026-12-09)

**Data.** 5 326 real 15m trades since 2026-03-01. Fresh slice 2026-10-06 ..
12-08: 987 trades, of which the rule changes 92.

**Fresh slice — the fixed rule is not corroborated** (plain P-1 engine,
unchanged `decide`):

| | n | Δ pp | 95% |
|---|---|---|---|
| rocket-days | 59 | +0.077 | [−0.029, +0.321] |
| winner-days | 111 | +0.058 | [−0.028, +0.171] |
| all trades | 987 | **−0.069** | **[−0.109, −0.027]** |

Months agree 2 of 3 (2026-10 −0.014 on 44 trades, 11 +0.515 on 10, 12 0.0 on 5).
**Verdict: reject.** The all-trade lower bound misses the −0.10 pp margin, and
the rocket-day gain is not shown.

The rule's earlier test-half result (rocket-days +0.89 pp [+0.27, +1.65],
Jul–Oct) does not repeat on unseen days. Part of the gap may be leader mode
(live since 09-28), which this engine does not model. This is exploratory and
does not change the shadow readout.

**How often the exit cuts leaders** (descriptive, whole period since 03-01):

| days | trades | RSI-div exits | share | rule-selected | at exit → held on trail |
|---|---|---|---|---|---|
| winner-days | 562 | 120 | 21.4% | 107 | +3.02% → **+5.29%** |
| rocket-days | 438 | 98 | 22.4% | 85 | +2.89% → **+5.64%** |

About one in five trades on leader days ends on this exit, and on those trades
holding roughly doubles the result. On ordinary days the same hold costs money,
which is what the fresh all-trade interval shows. The exit cannot tell a leader
from an ordinary coin at the moment it fires.

**The live readout cannot conclude.** WEAK-HOLD-SHADOW has accrued 3 changed
rocket-day trades in 47 days against a minimum of 40, so about 580 more days
are needed at that rate. Its population is too narrow: rocket-days, minus what
leader mode already holds. This is recorded, not acted on. A different
population or window would be a new registry entry with its own pre-registered
criteria; loosening this one is not allowed.
