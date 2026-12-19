# LH: the leaders' positions question answered on history

Date 2026-12-19. App: trader. Operator: «200 полных дней это слишком долго. ответ нужен раньше».
Same question and criteria as `leader-positions-lp-1218-spec.md`, on reconstructed past positions. Written before any outcome.
Correction: that spec says "only a forward record can answer". The exchange serves no past positions, but its fills carry the position
before each fill (`startPosition`), about the last 10 000+ fills per account, so the past can be rebuilt for accounts that trade slowly.

## 1. Cohort without look-ahead
The LP list is NOT used: it was picked by profit known in November 2026. For each month M from 2025-07 to 2026-10 accounts are ranked again
by all-time profit at the last point of their own profit history before the 1st of M (not older than 45 days).
- Pool: leaderboard accounts with all-time volume >= 100 M USD or |profit| >= 1 M USD (9 475).
- Winners: the first 100 covered accounts among the 200 with the largest profit > 0. Losers: the first 60 covered among the 120 with the
  largest loss. Covered in M: the first fill the exchange still serves is before the 1st of M, and the download reached the present.
- A month needs >= 30 winners and >= 15 losers, otherwise it is dropped.

## 2. Positions and prices
- Position in a coin at time t = `startPosition` of the first fill after t; no later fill: the position held now. Main perp dex only.
- Check before the look: positions rebuilt at the hour of an LP snapshot agree with the snapshot (coin and side) in >= 95% of cases.
- Prices: Binance spot 15m store (ends 2026-11-04), so only coins tradable on Binance. `kX` is `X`. A coin is mapped only if the median
  ratio of fill price to Binance price is within 3% of 1 (or of 1000 for `k`).

## 3. The look (once)
Code of the LP look unchanged (`scores`, `days`): signal 00:00 UTC, prices 01:00 to 01:00 next day, >= 5 holders, >= 20 coins,
daily IC, blocks of 10 days, cost 0.20%. The legs are built anew each month (costs counted). Verdicts as in LP §4, target 0.04; fewer
than 200 counted days = TOO_FEW. Expected ~480 days: an IC of ~0.025 is detectable at 80% with a daily sd of 0.2.
Beside, without a verdict: L alone, K alone, halves, and the IC left after removing the past 7-day return of the coin (ranks).

| verdict | next step |
|---|---|
| PROMISING / SIGNAL_ONLY | LP forward record becomes the confirmation; its length is recomputed from the found effect by a spec |
| NOT_CONFIRMED | the line is closed, the LP task is proposed for switch-off |
| INCONCLUSIVE / TOO_FEW | stated as such, LP continues |

## 3a. Amendment 2026-12-19, before any outcome
All 646 candidates are downloaded, 583 completely; rebuilt positions agree with the LP snapshot 192 of 192; 16 of 16 months have a cohort.
Only counts were computed: a median of 23 winners and 17 losers hold positions at a time, and **0 of 488 days** have 20 coins with 5 holders,
so the rule of §3 cannot give any answer. Changed, with no return seen: every covered account of the ranked 200 / 120 is used, and a coin
needs >= 3 holders. That gives 406 days with >= 20 coins (median 26). Nothing else changes.
Consequence: a score made of 3-5 holders is noisier than in the LP record (165 coins with 5 holders), which weakens a true effect.
So NOT_CONFIRMED closes the question for these slow accounts only; whether LP goes on is put to the operator, not decided by it.

## 4. Limits, known in advance
- Fast accounts (market makers, scalpers) fall out: the exchange serves only their last days. The answer concerns slow accounts.
- The pool is today's leaderboard: volume and profit filters use today's values; an account removed from it is invisible.
- Funding is not in the money figure.

## 5. Tests (before code) -- `trader/test_leader_history.py`
Position rule by hand; coverage; cohort uses only points before the month (later points changed: same cohort); price mapping refuses a
wrong ticker; planted effect found end to end; the look runs once; resumable download; truncated download is not covered.

## 6. Journal

**2026-12-19, the look (commit 96a01ea, `docs/audit/results/LH_LOOK.json`): NOT_CONFIRMED.** 406 days, median 27 coins.

| | mean | 95% interval |
|---|---|---|
| daily IC, leaders minus losers | -0.0024 | [-0.0223, +0.0184], upper bound < 0.04 |
| leaders alone / losers alone | -0.0003 / -0.0023 | [-0.018, +0.017] / [-0.024, +0.018] |
| IC without the past 7-day return | -0.0058 | [-0.0256, +0.0155] |
| top minus bottom fifth after costs, % a day | -0.061 | [-0.174, +0.058] |
| halves | +0.015 / -0.020 | both include 0 |

- No usable day from 2026-02-08 to 2026-04-30: too few coins with 3 holders.
- Disclosed: the look was started by a chained command although one unit test had failed. The failure was a wrong expected number in the
  test itself (151 winners in the fixture, not 150); the code is unchanged, the result stands.
- Method check on 40 noise worlds: mean IC +0.0006, no false PROMISING; a planted IC of 0.035 is recovered as 0.035.
