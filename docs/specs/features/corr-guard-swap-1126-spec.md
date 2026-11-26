# correlation_guard: who to let in and who to cut — H1 swap, H2 confirmed cluster, H3 prune choice (2026-11-26)

- **Slug:** `corr-guard-swap-1126`
- **Status:** research, pre-registered. No behaviour change.
- **Parents:** [`corr-guard-goal-1016`](corr-guard-goal-1016-spec.md),
  [`corr-guard-compromise-1016`](corr-guard-compromise-1016-spec.md),
  [`corr-cap3-live-1016`](corr-cap3-live-1016-spec.md) (cap 3 rolled back on 11-18: live it gained 0 of 37
  winner-days and deepened the tail by 68%).
- **Truth harness:** TH-01, TH-04, TH-06, TH-07, TH-08, TH-10, TH-11, TH-12, TH-13
- **Script:** `files/_backtest_corr_guard_swap.py`. **Tests:** `files/test_corr_guard_swap_1126.py`
- **Order (operator, 2026-11-26):** H1, then H2, then H3.

## Why

The rollback note says a new relaxation of this guard needs a hypothesis that explains the clustered
losses. Cap 3, the pre-crossing exemption and removing the guard are refuted and are not re-tested.
These three hypotheses change WHO the guard lets in or cuts, not HOW MANY positions a cluster may hold.

Trigger, SEIUSDT 2026-11-26:
- 00:32 UTC SEI (+1.0% on the day) was blocked: STRK, RENDER, ENS already open. ENS had entered at
  00:31. The guard admits first come, first served. ENS later exited +0.57%; SEI made +8.3% on the day.
- 05:02 SEI entered late (+5.2%). At 10:01 the prune of a 6-member cluster closed it at +1.89%. The
  prune ranks members by the ranker score frozen at entry and spares legs younger than 4 bars, so the
  oldest working leg was cut while four legs entered 09:14–09:34 stayed. The exit was labelled
  "ATR-трейл пробит" because the prune forces exit by moving the trail stop.

Facts verified in code before the run:
- `check_entry` counts open positions whose OWN rho to the candidate is >= the threshold;
  `prune_candidates` builds single-linkage (transitive) clusters. The two definitions differ, so a
  cluster can grow past the cap through entries and then be pruned.
- `get_bull_bear_flags` reads `state.bull_day` / `state.bear_day`, which nothing sets (the bot keeps
  the bull flag in `config._bull_day_active`). The live threshold is always `CORR_GUARD_THRESHOLD` =
  0.65; `_BULL` 0.60 and `_BEAR` 0.99 are dead. The replay uses 0.65.

## Data and period (fixed)

- Period: 2026-07-07 (guard enforced) .. 2026-11-23 inclusive. The 15m store ends 2026-11-25 08:15, so
  every trade in the period has its 24 h replay window; censored replays are counted and reported.
- The cap-3 window 2026-10-17 .. 2026-11-17 is live data with a different cap. H1 and H3 use it (a swap
  and a prune choice do not depend on the cap). H2 cannot be backtested there (size-2 candidates were
  admitted, not blocked); there it is checked on the live relaxed trades instead (below).
- Candidates: `correlation_guard` blocks from `bot_events.jsonl`, deduplicated per coin and bar
  (`goal_validator.bar_open`), as in the parents.
- Positions: `entry` / `exit` events (entry price, time, tf, mode, trail_k; exit time).
- Prices: 15m store (`_backtest_trend_start_detector.bars_15m`) and the merged 1h store
  (`_backtest_continuation_signal.bars`).

**Cluster reconstruction at time t** (the bot's own rule, recomputed):
- open positions at t = entries before t whose exit is after t (or no exit yet);
- rho = Pearson of log returns of the 47 closed 1h bars before t plus the last closed 15m close before
  t (the bot fetches 48 klines including the forming one);
- members = open positions with rho(candidate, m) >= 0.65.
- **Validity check (reported, TH-13):** share of blocked rows whose recomputed member count reaches the
  logged cap, and share whose logged member names (up to 3 in the reason) are all recomputed members.
  If either share is below 70%, the reconstruction is not trusted and every verdict is INVALID.

**State of a leg m at t:** u_m = unrealized P&L = last closed 15m close before t / entry price − 1;
r_x = day return = that close / the open of the first 15m bar of the UTC day − 1.

**Trades** are replayed with `goal_validator.live_trail` (P-1 calibrated trail, max 96 bars on 15m /
48 on 1h, the mode's trail floor), exactly as the parents; the current set is every bot entry replayed.
p = downstream pass rate after the guard (`_backtest_corr_guard_goal.p_after_guard(True)`), recomputed
on this period.

## H1 — swap inside the cluster

At a blocked row of candidate c at t, the **victim** v is the member with the lowest u_m among members
with u_m < 0 (a leg below its entry). If there is no such member, nothing happens.

| arm | swap when |
|---|---|
| `H1a` | a victim exists and r_c − r_v >= 0 |
| `H1b` | a victim exists and r_c − r_v >= +2.0 pp |

A swap closes v at t (its replayed trade is truncated at t: last 15m close before t / its replay entry
price − 1) and opens c on the bar (replayed). If v's replayed trade had already ended by t, the row is
skipped and counted.

**Sequential path.** Rows and bot entries are processed in time order with an overlay:
- swapped-out victims leave the open set until their real exit; swapped-in candidates join it until
  their replayed exit;
- a later blocked row whose overlay cluster is below the cap is admitted directly (an added trade);
- a later bot entry whose overlay cluster reaches the cap while the recomputed real cluster did not is
  removed (blocked by the counterfactual) — the cascade the parents approximated by p;
- one swap per candidate coin until its replayed exit plus `COOLDOWN_BARS`; the victim coin gets the
  same cooldown, and its real re-entries inside it are removed.

The path is simulated as if every swap happened; every resulting change (added, truncated, removed) is
then weighted by p.

## H2 — confirmed cluster

At a blocked row with logged cluster size n = 2 (exactly at the live cap), admit when every member has
u_m >= +1.0%. No eviction. Same sequential path and weighting as H1. Population: blocks outside the
cap-3 window.

**Live check in the cap-3 window.** A relaxed trade is an entry whose coin and tf logged
`corr_cap_relaxed` within 30 minutes before it (the CORR-CAP3 readout rule). Each relaxed trade is
classed by the H2 condition at its entry time (recomputed members). With realized `pnl_pct`, as in the
CORR-CAP3 readout: daily summed P&L of all trades without the relaxed ones vs plus the H2-kept relaxed
ones — max drawdown and worst day each no more than 10% deeper; per trade combined − without, 95%
lower bound >= −0.10 pp. H2 is **supported** only if both the backtest and this live check pass.

## H3 — prune choice

Population: enforced prunes logged as `corr_prune` (since 2026-10-16; earlier prunes were only in
stderr). The pruned leg's replayed trade is truncated at the prune time; the counterfactuals:

| arm | at each logged prune |
|---|---|
| `H3a` NOPRUNE | the pruned leg keeps its full replayed trade |
| `H3b` BYPNL | the leg cut is the one with the LOWEST u_m among the same eligibility (age >= `CORR_PRUNE_MIN_BARS` bars, u_m <= `CORR_PRUNE_PROFIT_PROTECT_PCT`) in the recomputed single-linkage cluster of the pruned leg; the logged leg keeps its full replayed trade |

H3 does not change entries, so its goal is goal 3 (exit only when the trend ends): **winner-day
capture** = sum of P&L change over trades whose coin-day is an immutable top-20 winner-day.

## Measurement and decision (per hypothesis; Bonferroni inside each: H1 and H3 two arms -> 97.5%
intervals, H2 one arm -> 95%; 2000 bootstrap resamples, seed 1126)

- **Goal (H1, H2).** Winner-days (immutable top-20 on the watchlist, bot up all day) entered before the
  +2.5% crossing; expected gain Σ(1−(1−p)^k) over k admitted/swapped-in bars before the crossing
  (parents). Days whose only early entry was REMOVED by the cascade count as lost.
  **Also reported for H1:** victims on winner-days and their capture lost (goal 3).
- **Per trade.** Mean P&L of the combined set minus the current set; resampling units are the
  current trades and the change units (a swap = candidate trade + victim change).
- **Tail.** Daily summed P&L (by entry day), current vs combined: max drawdown of the cumulative sum and
  the worst day; and per calendar month the worst day.

| verdict | condition |
|---|---|
| **supported** | goal Δ >= +0.5 pp AND lower bound > 0 (H3: winner-day capture Δ > 0 AND lower bound > 0) AND per-trade lower bound >= −0.10 pp AND max drawdown no more than 10% deeper AND worst day no more than 10% worse AND the monthly worst day within 10% in at least 2/3 of months |
| **refuted** | goal Δ <= 0 (H3: capture Δ <= 0), OR per-trade lower bound < −0.10 pp, OR any tail statistic more than 10% worse |
| **inconclusive** | otherwise, or fewer than 30 changed units |

A supported arm does NOT change behaviour. Next step is a SHADOW event (would-swap / would-admit /
would-prune-instead) with a pre-registered live readout; live behaviour only by operator decision.

## Known limits

- The path is simulated as if every change happened and then scaled by p; the true cascade under a
  1−p chance of the change not happening is approximated.
- Replay uses the calibrated trail, not the bot's full exit stack (WEAK exits, leader mode, prune of
  other legs).
- Recomputed rho uses spot/futures history from the stores; the bot fetches futures first. Validity is
  checked against the logged member names.
- The cap-3 window has been seen (readout CORR-CAP3); the H2 split by leg state has not.

## Results — pre-registered run (2026-11-26, after commit de6ccb8)

`docs/audit/results/CORR_SWAP_1126.json`. Period 07-07 .. 11-23: 3 061 bot trades (replayed; 50
prune-truncated; 0 censored), 2 773 guard-blocked bars, 50 logged prunes, p = 0.805. Current set: mean
−0.185%, max drawdown −986.5, worst day −94.8, 9.40% of 351 winner-days entered before the crossing.

**Reconstruction validity: OK.** The recomputed cluster reaches the cap on 92.2% of blocked bars; all
logged member names are recomputed members on 79.2% (bound 70%).

| arm | changes | added / swapped-in trades | goal Δ pp [CI] | per trade [CI] | max DD / worst day | verdict |
|---|---|---|---|---|---|---|
| H1a swap, margin 0 | 114 swaps, 22 overlay admits, 234 real trades removed by the path | +0.140% (n=136) | −0.13 [−1.56, +1.36] | −0.014 [−0.068, +0.040] | −931 (−6%) / −94.8 | **refuted** (goal ≤ 0) |
| H1b swap, margin +2 pp | 75 swaps, 16 admits, 159 removed | +0.049% (n=91) | −0.92 [−2.06, +0.00] | −0.009 [−0.048, +0.032] | −975 / −91.2 | **refuted** (goal ≤ 0) |
| H2 confirmed cluster | 58 admits, 105 removed | +0.407% (n=58) | −0.46 [−1.15, +0.00] | −0.039 [−0.089, +0.006] | −977 / −94.8 | **refuted** (goal ≤ 0; live check FAIL) |
| H3a no prune | 50 restored | — | capture +2.69 [−5.00, +15.75] | −0.017 [−0.026, −0.007] | −1031 (+4.5%) / −94.8 | inconclusive |
| H3b prune by P&L | 16 switched (25 same leg) | — | capture +2.69 [−5.00, +14.08] | −0.002 [−0.010, +0.009] | −986 / −94.8 | inconclusive (16 < 30 units) |

Intervals: H1, H3 97.5%; H2 95%. Victims on winner-days: H1a 1 (−4.8 pp), H1b 3 (−31.1 pp).

**H2 live check (cap-3 window, realized P&L): FAIL.** Of 132 relaxed trades the H2 rule keeps 11
(mean −1.40%) and drops 121 (mean −0.77%); rest −0.64%. Worst day −29.6 vs −26.8 (+10.4%, bound 10%).
A cluster whose members are in profit does NOT pick the better extra entries — the opposite on this
(small) sample. **H2 is refuted and does not explain the clustered losses.**

**H3.** Restoring the pruned legs to their full replayed trades loses −52.1 pp over 50 prunes
(−1.04 pp per prune; per trade −0.017 [−0.026, −0.007]): on average the prune cuts legs that would have
given back more. Picking the lowest-P&L leg instead changes 16 prunes and nothing measurable. Prune is
kept as is; the SEI 11-26 cut is not typical.

**Defect of the instrument found after the run (TH-13, disclosed).** The replay holds a position a
median 7.7 h (mean 13.4 h) against the bot's real 2.5 h (mean 3.9 h); 65% of replays hold longer. A
counterfactual position therefore occupies its cluster slot ~3x longer than the bot would, and the
cascade (real entries blocked by it: 175 in H1a) is inflated. The goal Δ of H1 and H2 is biased DOWN.
The pre-registered verdicts stand; the sensitivity below is post-hoc and cannot overturn them.

## Sensitivity — post-hoc, after the run (`--occupancy median|none`)

`CORR_SWAP_1126_sens_median.json`, `CORR_SWAP_1126_sens_none.json`. A counterfactual position holds its
slot for the bot's median real hold (15m 2.0 h, 1h 5.0 h), or there is no cascade at all (the parents'
p-only model, an upper bound for the goal).

| arm | occupancy | goal Δ pp [CI] | reach: winner-days with an eligible bar before the crossing | per trade | victims on winner-days (capture) | would-be verdict |
|---|---|---|---|---|---|---|
| H1a | median | +0.78 [+0.00, +1.87] | **3 of 351** | −0.029 [−0.089, +0.023] | 5 (−102.8 pp) | inconclusive |
| H1a | none | +0.78 [+0.00, +1.87] | 3 of 351 | −0.001 [−0.049, +0.041] | 3 (−76.6 pp) | inconclusive |
| H1b | median / none | +0.00 | **0** | −0.002 / −0.001 | 3 (−24.4 pp) | refuted |
| H2 | median / none | +0.00 | **0** | −0.025 / +0.012 | — | refuted |

**Reading.**
- The occupancy bias moves the sign of H1a's goal, not the conclusion: at best +0.78 pp from 3 days,
  lower bound 0, while the swaps cut 3–5 legs that were themselves on winner-days (−77 to −103 pp of
  capture, goal 3). Swapped-in trades are better than the average trade (+0.24 to +0.36% vs −0.185%), so
  the swap is a mild P&L idea, not a goal idea.
- H1b and H2 never reach a winner-day before its crossing. A blocked early winner is rarely stronger on
  the day than a losing leg by 2 pp, and its cluster is rarely in profit: the early winners the guard
  blocks look like the rest at the moment of the block.
- **Conclusion.** Re-choosing WHO the guard admits or cuts, with the state available at the block
  (leg P&L, day return), does not recover the early winner-days the guard costs (+2.8 pp with the guard
  off). The cost is the same detection problem as the late entries (`late-entry-0930`): at the moment of
  the block, nothing in price separates the early winner from the others. Do not re-test swap /
  confirmed-cluster / prune-choice variants on price state; the prune stays as is (it saves ~1 pp per
  pruned leg).

## Open defects (not fixed here, no behaviour change)

Update 2026-11-26: defects 1 and 2 are fixed in [`forced-exit-label-1126`](forced-exit-label-1126-spec.md); defect 3 stays open.

1. Dead thresholds: `CORR_GUARD_THRESHOLD_BULL` / `_BEAR` never apply (flags read from `state`, set in
   `config._bull_day_active`). Live = 0.65 always.
2. A prune exit is reported as "ATR-трейл пробит" in Telegram and in the `exit` event, and EX1
   (`_backtest_ex1_realized_potential.py`) counts it as `atr_trail` — 50 such exits in this period.
3. Entry counts direct neighbours, prune counts single-linkage clusters; a cluster can grow past the cap
   through entries (6 members on 2026-11-26) and is then pruned.
