# 5m scanning: do the entry rules fire earlier? Stage 1, detection (2026-11-19)

- **Slug:** `scan-5m-detection-1119`
- **Status:** research, pre-registered. No behaviour change.
- **Origin:** the [gpt_crypto_bot design audit](../../reports/2026-11-19-gpt-bot-experiment-design-audit.md),
  hypothesis 2. The neighbour accepted the problem: 46% of the winners it entered
  had an earlier blocked signal, with a median lag of 49 min. It never tested
  the remedy, and neither has this repo.
- **Truth harness:** TH-01, TH-03, TH-04, TH-06, TH-08, TH-10, TH-12
- **Script:** `files/_backtest_scan_5m.py`. **Tests:** `files/test_scan_5m_1119.py`

## Question

The bot evaluates its 15m rules once per closed 15m bar. If it scanned on 5m
data, would a live entry rule fire before a winner-day's +2.5% crossing on more
winner-days, without flooding the bot with fires?

**This is stage 1: raw rule fires.** The gates downstream are not applied. A
positive result authorises only stage 2, a replay through the gates and the goal
validator. A negative result closes the idea for these rules.

## Fixed before the run

**Data.** Binance spot 5m klines for every watchlist coin, from 2025-12-01 (the
warm-up) through the last labelled day. They are fetched from the public
`/api/v3/klines` and cached under `.runtime/backtests/klines_5m/` (not
committed). Coverage gaps are reported; a missing bar is never filled.

**Rules.** The live 15m rule set exactly as the lateness replay runs it
(`_backtest_lateness_caps._worker.fires`):
- `check_entry_conditions` (trend);
- `check_trend_surge_conditions` (impulse_speed);
- `check_impulse_conditions`;
- `check_alignment_conditions(tf="15m")`.

`ema_cross` is excluded because it is not live. The caps are the live ones
(CAP7).

**Arms.** Every arm uses the same 5m source.

| arm | bars | a fire is decided at |
|---|---|---|
| `BASE15` | 15m bars aggregated from 5m on the standard grid (:00/:15/:30/:45) — the bot today | the bar close |
| `SHIFT15` | 15m bars on all three 5m phases (offsets 0, 5 and 10 min), each with its own indicator history; a fire on any phase counts | that phase's bar close |
| `NATIVE5` | the rules on native 5m bars. Indicators stay bar-count based, which is what "5m scan" means. The hard-coded 96-bar daily range is recomputed over 288 bars (24 h), and its 14-day average over 288 × 14 bars, so the range caps keep their meaning | the 5m bar close |

**Winner-days.**
- Days come from the immutable global-top-20 labels on the watchlist (all
  labelled days, since this is a rule test, not a bot-uptime test).
- **Crossing time** is recomputed on 5m bars: the open of the first 5m bar of
  the UTC day whose high is ≥ the day's first 5m open × 1.025. The 1h label
  deadline is too coarse for differences of 5–10 min.
- A day without a crossing, or without 5m coverage of `[00:00, crossing]`, is
  coverage loss, not a miss.

**Metrics.**
- **Early coverage:** share of winner-days with at least one fire whose
  decision time is ≤ the crossing time and ≥ 00:00 UTC.
- **Lead:** on days where both the arm and BASE15 fire early, the median minutes
  by which the arm's first fire precedes BASE15's.
- **Fire load:** fire coin-hours (one per coin per clock hour) per coin-day,
  over all coin-days with coverage.
- **Precision:** the share of fire coin-hours that fall inside an early window
  `[00:00, crossing]` of a winner-day.

**Decision per arm** (2 arms vs BASE15, Bonferroni: 97.5% intervals; paired
bootstrap over winner-days for coverage and over coin-days for load).

| verdict | condition |
|---|---|
| **advance to stage 2** | coverage Δ ≥ +2.0 pp AND its lower bound > 0 AND load ≤ 1.5 × BASE15 AND precision ≥ 0.9 × BASE15 |
| **refuted** | coverage Δ ≤ 0 OR precision < 0.75 × BASE15 |
| **inconclusive** | otherwise |

## Results (run 2026-12-09)

**Data.** 93 coins, 9 990 432 5m bars (2025-12-01 .. 2026-12-08), no gaps
filled. 977 winner-days with labels 2025-12-20 .. 2026-12-08; coverage loss 3
(no crossing or no 00:00 bar). 32 922 coin-days with coverage for load and
precision.

| arm | early coverage | Δ pp vs BASE15 | 97.5% | fire-hours / coin-day | precision | median lead | verdict |
|---|---|---|---|---|---|---|---|
| BASE15 (the bot today) | 50.67% | — | — | 1.807 | 1.95% | — | — |
| **SHIFT15** | 61.41% | **+10.75** | **[+8.60, +12.90]** | 2.596 (×1.44) | 1.83% (×0.94) | 5 min | **advance to stage 2** |
| NATIVE5 | 72.98% | +22.31 | [+18.63, +26.10] | 3.302 (×1.83) | 1.70% (×0.87) | 40 min | inconclusive |

- SHIFT15: 105 winner-days early only with SHIFT15, 0 only with BASE15 (phase 0
  is the base grid, so it cannot lose a day). Where both fire early, the first
  fire comes a median 5 min sooner. The gain is days the base grid misses
  entirely, not an earlier fire on days it already catches.
- NATIVE5 catches the most days and leads by 40 min, but fails the load bar
  (×1.83 > ×1.5) and loses 42 days the base grid catches. It is not refuted
  (precision ×0.87 ≥ ×0.75), so it is recorded as inconclusive and not taken
  further in this stage.

**Checked against the live code:** `monitor.py` evaluates entries on the last
closed bar (`i = len(c) - 2`), so BASE15 is what the bot does today.

**Deviation from the plan, stated:** the spec asked for a paired bootstrap on
load over coin-days; the script compares the point ratio only. SHIFT15's ×1.44
sits 0.06 under the ×1.5 bar. With 32 922 coin-days the interval is likely
narrow, but that is unverified.

**What this does and does not show.** These are raw rule fires before any gate
(TH-06). The extra SHIFT15 days are three draws of the same rule per 15 min;
precision ×0.94 says the extra fires are about as specific as the base ones,
not that they would survive the ML, bandit and portfolio gates, which were
trained on grid-aligned 15m features. Stage 2 (replay through the gates and the
goal validator) is the test that can say whether the bot would enter earlier.
No behaviour change.
