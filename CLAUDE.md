# CLAUDE.md — Guide for Claude working in this repo

Auto-injected into Claude Code's system prompt. Read first, trust it, don't re-discover.
**Companion:** `PROJECT_CONTEXT.md` — the long-form project dossier. Keep both in sync: when architecture, filters, schedules, or known issues change, update BOTH files.
**Map:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — one page covering all four planes, what is built vs designed vs broken, and the spec index.

---

## 0. Founding principle — continuous learning is P0

**The bot's trading algorithms must continuously learn from data in order to
improve the bot's purpose metrics (see §1). If the data needed to learn is
missing, collecting it is part of the work, not a separate effort.**

Continuous self-improvement of the algorithms is the project's **first-priority
task**. Every subsequent change — config tweaks, refactors, new features —
**must be validated for alignment with this priority before merging**. The
specific question to ask before any change:

| Question | Verdict |
|----------|---------|
| Does this change improve the bot's ability to learn from data? | ✅ preferred |
| Does this change leave the learning loop unchanged? | 🟡 allowed |
| Does this change reduce, slow, or fragment learning? | 🚨 must justify or refactor |

Concrete consequences:

1. **A change blocked by missing logging is a logging-fix-first task.** Don't
   speculate from incomplete state; instrument the bot.
2. **Bypassing the pipeline (manual config edits without an approved
   hypothesis, model retrains decoupled from pipeline decisions, ad-hoc
   filter tweaks) weakens the loop.** Do it only with documented justification.
3. **Training metrics that diverge from deployment metrics are the most
   important diagnostic.** Never collapse them into a single number; never
   hide the gap.
4. **Memory is mandatory.** What was tried, what was approved, what was
   rolled back — these go in `decisions.jsonl` and `already_tried.jsonl`.
   Skipping the write is a regression.

Two documents cover the improvement loop, and they have different jobs:

- **As-built / legacy:** [`auto-improvement-loop-spec.md`](docs/specs/features/auto-improvement-loop-spec.md)
  — what is wired up today and how each piece was validated. Still living: every
  PR touching a loop component updates its status row and the North Star table.
  Its RM-4/RM-5/RM-18 auto-execution and canary items are **retired**.
- **Target architecture:** [`continuous-improvement-agent-spec.md`](docs/specs/features/continuous-improvement-agent-spec.md)
  — what to build toward. **Where the two disagree, the target wins.**

One-page map of the whole system: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## 0a. Truth harness — how to not fool ourselves

Every number in this project has at some point looked good and meant nothing.
These rules exist because each was violated and cost real time. **A change is not
done until it answers them.**

### The rules

1. **A ratio without its base rate is not evidence.** `recall@20 = 100%` was
   celebrated for months; the bandit reaches it by firing ENTER on **73% of
   everything** — lift 1.36. Always publish base rate and lift next to any
   recall / coverage / hit-rate.
2. **Name the features that already contain the answer.** `top_gainer_model`
   scores AUC 0.99 while `tg_return_since_open` is an input and the label is "was
   the day's return top-20". That model confirms a move in progress; it does not
   predict one. If a feature could encode the label, say so in the same breath as
   the score.
3. **In-sample numbers are never an achievement.** Report holdout only, split by
   TIME, never at random — rows of the same day leak into each other.
4. **Compare only comparable windows.** A 5-working-day window against a 10-day
   one produced a fake "СТАЛО ХУЖЕ" after the outage. Endpoints must match in
   sample size, or the answer is "рано судить".
5. **A metric must know what it does not know.** Days the bot was down counted as
   misses until 2026-08-05 — an outage read as a performance collapse. Absence of
   data is not evidence of failure.
6. **Validate a gate on the bot's OWN entries, not on the market.** The
   weak-extension filter was strong across all market episodes and worthless on
   the bot's entries: the gates upstream mean it never samples that population.
7. **Behaviour changes ship behind a flag with a stated rollback**, and are
   measured in SHADOW first whenever the shadow can answer the question.
8. **Negative results are committed**, with the numbers that killed them. Nine
   hypotheses in this repo were refuted; re-testing them is waste.
9. **Every claim in this file must be machine-checkable.** `_audit_md_vs_config.py`
   verifies flags and dataset sizes; a claim that cannot be checked should be
   phrased so it can be.
10. **A report may not state a conclusion the data does not support.** "Рано
    судить" is a valid answer and is preferred over an invented trend.
11. **Proxy is not the business outcome.** Training recall/AUC cannot answer
    whether the bot catches moves or earns money; per-mode P&L cannot replace
    canonical portfolio alpha.
12. **Every change is traceable to evidence.** Spec, focused tests, validation
    result and applicable `TH-01`…`TH-12` IDs must travel together.

13. **Never assert without proof — verify, then speak.** A claim about what
    is running, what a flag does, or why something behaves as it does is not
    knowledge until it has been checked against the system itself. Three
    failures on 2026-08-20 alone: "the version banner is just stale git
    metadata" (asserted twice before checking process start time against file
    mtime — it was stale, but only proving it made the answer worth anything),
    "segment routing is now off" (the flag was set in a function the live path
    never reaches; the live median proba had not moved), and a top-40 ranking
    computed on the futures universe and presented as the operator's spot
    screen. The cost of checking is a single command; the cost of not checking
    is a wrong diagnosis acted on. If a check is impossible, say the claim is
    unverified rather than stating it flat.

### Enforcement

- `pyembed\python.exe files\truth_harness.py full` — full current-state audit;
  `_harness_check.py` remains an additional MD/config/live-state checker.
- `.githooks/pre-commit` runs `truth_harness.py change --staged` plus
  `git diff --cached --check`. Enable it with
  `git config core.hooksPath .githooks` in every worktree.
- Project skill: `skills/crypto-bot-truth-harness/SKILL.md`; use it for the
  judgment checks that cannot be established by static code. The lighter
  `.claude/skills/md-compliance/SKILL.md` remains available for MD-only audits.
- Normative contract: `docs/specs/features/truth-harness-spec.md`.
- Every PR/commit touching behaviour or metrics states which rule it satisfies
  (usually 1, 3, 6, 7).
- When a rule is violated on purpose, say so in the commit message with the
  reason — silence is the failure mode this section exists to prevent.

---

## 1. Purpose & success metric

Telegram bot scanning Binance Futures/Spot in real time, generating early BUY signals on coins that will be in the daily top gainers by EOD.

**Main metric (North Star):** earliest possible BUY on a coin that ends up in
the immutable later-EOD top-20 daily gainers, before the main move.

`EarlyCapture@top20 = mean(coverage × realized_capture × time_lead)` over
winner-days in `watchlist ∩ global-top20`; target **0.40**, acceptable floor
**0.25**. The older binary `watchlist_top_early_capture_pct` from critic reports
is a separate deployment diagnostic, not the North Star. Until immutable
later-EOD labels replace the current rolling-24h same-snapshot labels, the
computed North Star must be marked **provisional** and cannot prove progress.

Since 2026-08-14 the metric is also published on immutable later-EOD labels from
exchange klines (`NS_IMMUTABLE_LABELS_ENABLED`, `files/immutable_labels.py`) —
**beside** the old value, never instead of it. Between 08-14 and 08-17 it carried
`immutable_comparable_to_primary = False`, because the store held only watchlist
symbols and the two values had different denominators. That is no longer the case
— see the update below. The remaining condition for lifting `provisional` was
that `train_top_gainer` also stop using the snapshot label; that flag went **ON
2026-08-17**, so the condition is met: the primary metric is now
`NS_EarlyCapture_top20_v2` on immutable labels and the paragraph above describes
history, not the current state.

**Since 2027-01-02 the primary metric is `NS_EarlyCapture_top20_v5`** (v6 = the move clock, v7 = the morning report): the same
value with the day's leaders ranked among COINS only. Tokenized shares and stablecoins (145 of 539 pairs) had taken places since
June 2026: 29 leaders instead of 36 on 12-18..12-31. v2 travels beside it as `all_pairs_*`; earlier windows are recounted in
`history`. See §7 "Leaders are ranked among coins only".

**The primary metric was `NS_EarlyCapture_top20_v2` from 2026-08-17 to 2027-01-01** — computed
on immutable later-EOD labels, `label_provenance = immutable_later_eod_klines`,
denominator `global_top20_intersect_watchlist_from_label_store`. It is
**versioned, not redefined**: the old value keeps travelling in the same payload
as `legacy_early_capture` / `legacy_n` so the historical series stays
reconstructable (TH-04). Current 30d reading: **v2 = 0.129 (n=28, cov 0.82)**
against legacy 0.072 (n=38, cov 0.58). Rollback: `NS_IMMUTABLE_LABELS_ENABLED=False`
restores the old value as primary.

**Updated 2026-08-17.** The label store now covers the **global** USDT universe
(734 pairs fetched, 530 resolved, ~497/day over 240 days; `build_global_labels.py`),
so `watchlist ∩ global-top20` is reproducible from exchange klines and the two
North Star values are comparable. `immutable_comparable_to_primary = True`.
Maximum period (109 days): leaky **0.0727** (cov 0.62) vs immutable **0.1041**
(cov 0.75); last 30d 0.072 vs 0.129. The honest number is HIGHER because the old
label ranked a rolling 24h window and counted overnight spikes — moves the bot
could not catch — as misses. Still far from the 0.40 target; what changed is that
it can be trusted. Delisted pairs remain unrecoverable (TH-05).

### Goal update: multi-day uptrends (operator, 2026-12-16)

"Catch a multi-day uptrend at its start and leave at its end — this is the signal bot's goal", even if
shorter fluctuations go unnoticed. Trigger: TRX +10% over 12-05..16. The North Star still scores
day-leaders and does not measure this goal. First test (`multiday-trend-signals-1216-spec.md`): 216
price rules with a trend exit, chosen on 2018–2023. The winner (5-day high, half of the coins above
MA25, 3σ trailing exit) was **REJECTED on its single 2024–2026 look**: net −0.71% per trade
[−5.45, +4.25], early coverage 36% against 37% of time in position. Corrected the same day (GPT review, label
bug fixed, verdict unchanged): its fresh entries do hit trend starts more often than delayed ones (12.6% vs
8.4%, post hoc), but that does not pay; entry near the start AND exit within 24 h of the peak happens in only
5.7% of trends. GPT's 24-hour breakout with an ATR trail shows no edge either (2026, −0.9..−1.6% per trade, same
as delayed entries). Do not re-test this grid on these years. The bot itself captures 6.7% of such trends (median hold 2.1 h). Nothing deployed.

**Quiet-recovery detector, exits (2026-12-17, `recovery-exits-1217-spec.md`): NOT_SHOWN.** GPT's detector, frozen, on
554 coins it was not designed on. It finds trend starts better than random entries of the same month (2024-26: 19.0% vs
12.3% early), but no exit turns that into proven money. 12 exits chosen before 2024; the pick (8 ATR trail) on its
single 2024-26 look: excess +2.03 pp [-0.06, +4.53], net +4.26% [-3.29, +14.24], 0 sales near the peak. With its own exit
-0.45% per trade. Do not re-test this grid. Research only, nothing deployed.

**P6 on new data (2026-12-18, `p6-new-data-1218-spec.md`).** The price-only entry rule P6 is frozen in `trader/p6_core.py`.
Stage 0 on our archive (697 pairs, 24 282 signals): early entries 15.7% vs 9.0% for the same coin 7-60 days later and 8.5% for
random coins of the same month (+7.2 pp [+5.4, +9.2]); net +0.07% per trade [-1.20, +1.48], not shown. Forward journal:
task `CryptoBot_TraderP6Journal` (every 30 min, works once per 4h bar, public GET, no order, flag `P6_JOURNAL_ENABLED`),
store `trader/runtime/p6_journal/`; one look at >= 4 300 resolved signals and >= 40 weeks (~autumn 2027). Do not peek at outcomes.
- **Other coins (145 on OKX / Bybit, never on Binance), one look: PARTIAL.** Early 15.3% vs 7.9% (+7.4 pp [+4.4, +10.8]); net
  +0.95 pp [-0.81, +2.85]. The entry is a market property, not a fit to Binance coins; money is not shown.
- **New information, one look each on 2024-25: 0 of 3 pass.** Selected minus rest: Coinbase / Upbit demand -0.38 pp, futures
  positioning -0.91, taker-buy share -0.05; against random picks of the same month and volatility -0.12 / -0.05 / +0.13 pp.
- **Entry selection for P6 is closed (stop rule).** Do not re-test these features or another price filter on it. 2026 not opened.
- **Where P6 loses the result (2026-12-20, `docs/reports/2026-12-20-p6-where-the-result-is-lost.md`).** Measured minus an equal-weight
  market over the same hours the interval is ~6 times narrower: 2018-25 -0.17 pp [-0.40, +0.07], so P6's money is the market's. Use this
  measure for every next test. 2024-25: early 15.1%, 36% of the remaining move kept; break-even at 17.7% early or 44% kept.
  13 exits, one look: NOT_CONFIRMED. A 6-ATR trail (+16% full cycles before 2024) is the next one to test; own-coin book depth after it.
- **Early cut of P6 trades (2026-12-20, `docs/reports/2026-12-20-review-gpt-adaptive-exits.md`): NOT_CONFIRMED.** Even perfect knowledge at
  the cut leaves 2024-25 at -0.10 minus market. GPT's exit B (6 ATR after three rising closes and +2 ATR) repeats: +9% full cycles in both
  periods, neutral to the market. Do not search exits further; +1 pp of early share is worth +0.21 pp a trade. The market benchmark must be
  stated (rebalanced -0.28, buy-and-hold -0.03 on the same trades).
- **Own-coin order book and exit B (2026-12-20, `p6-own-depth-1220-spec.md`).** Exit B (6-ATR trail after three rising closes and +2 ATR):
  +9..13% full cycles in every period and better on both market measures, not proven above zero after 2024; the P6 journal logs it as
  `exit_b`. Depth model (6 features of the coin's own futures book, 77 000 day files) on its one 2025 look: NOT_PASSED, the selected third
  is worse (early 11.3% vs 15.2%). Post hoc only: a one-day shift of the book towards bids has the same sign in 2023-25.
- **CORRECTION (2026-12-21, `docs/reports/2026-12-21-independent-review-p6-plan.md`): P6's early share is geometry, not prediction.** On shuffled
  bars P6 has 15.8% early entries, on real ones 15.5%; against random bars at the same distance from the low -0.02 pp [-2.73, +2.21]. Stage 0
  and the other-coins result above do not show prediction; do not use the early share as a target or "+0.21 pp per pp". Every entry rule must first
  beat shuffled bars and random bars of the same position. Next: this control on 2024-25, then low-turnover coins (+1.99 pp [+1.12, +2.84] over
  the rest for random entries, 2018-23, exploratory, weak in 2023).
- **P6 DROPPED as a base of selection (2026-12-21, `p6-matched-control-1221-spec.md`).** 2024-25 against bars in the same position (`trader/p6_null.py`):
  +0.12 pp a trade [-0.31, +0.59], early +2.3 pp [-0.4, +5.0]. No further filter, exit or source on P6 signals. The P6 journal's look now
  needs both controls (amended at 0 resolved signals). Every new entry rule goes through `p6_null` first.
- **Low-turnover coins (2026-12-22, `low-turnover-coins-1222-spec.md`): NOT_PASSED on 2024-25.** Lowest 40% by turnover minus the rest, multi-day
  long trades, real costs: +0.85 pp [+0.44, +1.29], both years. But against the market +0.15 [-0.16, +0.48], without the best 1% -0.53, net
  -0.87%: liquid coins are worse, quiet ones do not earn. Not a trend detector. Do not re-test turnover thresholds on 2024-25.
- **Large token holders on-chain, pilot (2026-12-22, `holders-pilot-1222-spec.md`): STOP, by a hair.** 30 middle-activity ERC-20 tokens, 2020-22: exchange-like
  hubs and contracts make 50.3% of the weekly changes among the top 100 holders (limit 50%; over tokens [46.7, 54.1]), and exchange cold wallets hide in
  the rest. Coverage 44% of entries, with a hand list. Feasibility stop: no price outcome was computed, accumulation is not refuted. Transfers
  2017-07..2022-12 stay in `trader/runtime/holders/` (220 MB).
- **Exchange outflows of tokens (2026-12-22, `exchange-flows-1222-spec.md`): NOT_PASSED, one look at 2021-22.** Multi-day trades after a week of unusually
  strong outflow from exchanges (239 addresses found causally, 30 ERC-20 tokens) minus the other weeks: -0.38 pp a trade [-1.47, +0.65]; against bars in the
  same position -0.42 [-1.53, +0.66]. A gain above ~0.65 pp is ruled out for these tokens. Do not re-test with another window or threshold.
- **GPT's models B, D, D+QVK, B via D+RV (2026-12-22, `gpt-models-null-1222-spec.md`): all four CLOSED, data before 2024.** D is a re-creation (its
  score features are partly ours). Early share on real / shuffled bars: B 13.2 / 14.1%, D 20.1 / 20.4%, D+QVK 23.1 / 21.8, B via D+RV 21.1 / 23.7. Money
  minus same-position bars: +0.08 [-0.22, +0.41], +0.10 [-0.26, +0.44], -1.39 [-3.47, +0.17], +0.03 [-0.65, +0.60] pp a trade. Do not build filters, exits or
  sources on them. Shuffle all coins in the same order (`gpt_models.shuffle`), otherwise correlation filters have no valid null.
- **One-day order-book shift towards bids (2026-12-22, `book-shift-1222-spec.md`): CLOSED.** The post hoc leftover of the depth look, by money, exit B,
  2023-25. Selected third minus the rest: P6 signals +0.07 pp [-0.56, +0.79], ordinary bars of 30 liquid perps -0.13 [-0.51, +0.23]. Do not re-test
  its windows, levels or thresholds on these years.
- **Protocol fees (DefiLlama) as a source, feasibility (2026-12-22, `protocol-fees-feasibility-1222-spec.md`): STOP on today's history.** 165 coins, enough power
  (0.44 pp), but the history is rewritten: against 47 archived snapshots the rank correlation of fee growth is 0.80 (limit 0.85) and 67% of the coins were
  present that day (limit 70%). Do not backtest on today's DefiLlama history. No price outcome was computed. Data in `trader/runtime/protocol_fees/`.
- **Growth of protocol fees as published that day (2026-12-22, `fees-as-published-1222-spec.md`): NOT_PASSED, one look, not refuted.** 42 archived snapshots
  2023-05..2025-04, 105 coins, entries of the next 7 days, exit B: top third minus the rest +0.34 pp [-0.31, +1.07], against same-position bars +0.24
  [-0.46, +0.94], against the market -0.06. Only a gain above ~1.1 pp is ruled out. Do not re-test another window, share or ratio on these snapshots.
- **BTC surge of 2026-12-22 (`btc-early-signs-1222-spec.md`): why the bot was silent, early signs.** At 20:30 UTC BTC fired `surge` and `impulse`; surge wins, becomes
  `impulse_speed`, which is paused, so it is renamed `trend` and hits the RSI cap 72 (BTC 78.7). Letting such bars in is NOT supported: 2018-25 -0.35 pp a trade
  [-0.50, -0.18], all 8 years negative, same as the impulse entries the bot takes. A market-wide rise before BTC: +0.13 pp over 4 h [+0.03, +0.23], below costs, and it does not
  announce surges (4.5% vs 4.8% of ordinary hours). In this one case Zcash jumped 35 minutes earlier, on news. Do not re-test these rules.
- **A separate BTC trend signal (2026-12-25, `btc-trend-signal-1225-spec.md`): NOT_PASSED on 2023-26.** Trigger: 264 BTC blocks and no entry from 12-22 to 12-25; at 47 577 the correlation guard blocked
  it for ETH and BCH. Of 4 entries x 2 long exits the choice on 2018-22 was a rebound of 2 sd with a 2.5-sd trail: catches 37% of the trends at one third (shuffled bars 50%), 59% of the signals false,
  net +1.08% a trade (shuffled +0.92). It keeps 71% of the rises by being in the market 66% of the time. Second look, a 20-day high with exit B:
  NOT_PASSED, not shown: catches 18% against 15%, net +1.41% against +0.83 (78% of the worlds below, 97.5% needed). Price entries on BTC alone are finished on 2023-26; do not re-test.
- **Two acceptance levels (operator, 2026-12-25, `acceptance-levels-1225-spec.md`).** Trial signals (logged or marked "trial"; the limit of 2 a day was dropped by the operator on 12-27: quality of signals comes first, volume is only reported): 80%, mean net > 0, and ahead of 4 of 5 shuffled histories. Money and live
  gates: unchanged. Finished and running tests are not re-judged.
- **Trend picker (2026-12-25, `trend-picker-1225-spec.md`): passes 80% on 2024-25, NOT recommended.** One CatBoost model ranks the 93 coins every 4h, at most 2 signals a day, exit B, target = first third of a multi-day
  uptrend. 254 signals (0.35 a day), early 22.5%, net +0.84% a trade, against all coins at the same bar +0.86 pp [-0.08, 1.84] (80%). But three of five shuffled histories give more (+0.93..+1.03), and without the 5 best trades net
  is -0.02%. The early lead is geometry again. 2026 not opened. Do not re-test its features, targets or caps.
- **Revision of all rejected price rules at 80%, with GPT's rules and combinations (2026-12-25, `rules-revision-1225-spec.md`): 0 of 3 pass.** 29 triggers x 16 filters (one, two, or a second trigger) x 5 exits = 21 841
  combinations, at most 2 signals a day. 518 qualified on 2018-23, but 1 185-1 663 did on shuffled histories. Finalists on 2024-25, money against the same bar: +0.31 [-0.50, 1.17], +0.16 [-0.48, 0.80], -0.86 (80%). The best 5% of 2018-23
  (+2.00 pp) give -0.19 pp in 2024-25, rank correlation -0.07: past advantage of a price rule does not carry over. Do not re-test this library or its mixes. At 80% only CAP_W4_X50_H24 and SIG-01 stand; both run forward.
- **New free data sources (2026-12-25, `outside-sources-1225-spec.md`): none starts a trade in time.** Network use (Coin Metrics), Wikipedia readers, Bitfinex margin longs, 121 464 news headlines; 13 candidates, exit B, at most 2 signals a day.
  Growth of coin holders repeated its money advantage on 2024-25 (+1.16 pp [0.55, 1.79], 80%) but was NOT_CONFIRMED on 32 other coins (+0.15 [-0.89, 1.20], early -3.7). Active addresses: -0.63 on 2024-25. News: 0 of 3 qualified
  on 2018-23, and the sign is reversed (daily rank correlation -0.023, t -3.4): a burst of news comes late. Do not re-test these on these years.
- **News burst as a warning (2026-12-25, `news-warning-1225-spec.md`): 0 of 12 variants qualify on 2018-23, 2024-25 stays unopened for news.** On 5 837 trend trades (new 5-day high, exit B) selling at a burst costs -1.41 pp a changed trade
  [-2.54, -0.21] (80%): better than a sale at a random moment, but it cuts the big winners (-22.6 pp each). Skipping entries gives nothing. Only a strong burst (z >= 3) at +5% profit is above zero, +2.73 [-2.01, 7.97], on 38 cases: an observation.
- **Two-stage alerts, GPT's wide detector and a CatBoost filter (2026-12-26, `alert-cascade-1226-spec.md`): all five questions failed on 2020-23, 2024-26 not opened.** 77 alerts a day catch 76.5% of the trend starts, but 77-80% on shuffled bars. The filter
  beats random thinning (+8.0 pp of starts; full-cycle target +17.8 pp of cycles), yet does so better on every shuffled history (+21..+26; +22..+24). Best 0-2 a day: ahead of 0 (start target) and 2 (cycle target) of 5 shuffled histories. Breakouts after a correction are worse than ordinary
  bars of the month: -0.81 pp [-1.17, -0.45] (80%). Do not re-test shares, bypasses or thresholds. Always print "false alerts removed" next to "all alerts removed".
- **On which days to enter, from the state of the whole market (2026-12-26, `market-open-1226-spec.md`): passed its rule on 2019-23, look at 2024-25 NOT recommended.** Ordinary entries on open minus closed days +2.20 pp [-0.52, 4.91] (80%), above 18 of 20
  shuffled histories. But it is all 2021: +0.52 without that year, -0.29 [-2.82, 2.32] inside years. A rule about WHEN must also hold inside years. Do not re-test these four features (breadth, volatility, spread, BTC 30 days) on 2019-23.
- **Ensemble step 1, a hold-or-sell model every 4 h (2026-12-26, `hold-model-1226-spec.md`): NOT_PASSED on 2019-23, 2024-26 not opened.** On 65 551 ordinary entries, minus the market: -0.20 pp against exit B [-0.38, -0.02] (80%), below all five shuffled
  histories; it sells 55% of the trades within a day. Do not re-test this target and features. Post hoc only: a bare 8-ATR trail held up to 90 days is +2.59 pp over exit B (shuffled -0.93..+0.10), nearly all from 2020-21, net -5.6% in 2022; it needs its own test with
  a limited book. Benchmark rule: compare alerts with the SAME BAR, not the same day (the first two alerts of a day look good without any model).
- **Patience as a rule, 8-ATR trail, random entries, 2 a day, 20 positions (2026-12-26, `wide-hold-1226-spec.md`): PASSED on 2018-23 (window partly seen), 2024-26 not opened.** Money minus the market +2.26 pp a trade [-0.14, 5.16] (80%), above 20 of 20 shuffled histories:
  rises last longer than chance allows. But with the profit reinvested it equals exit B (both x4.0) with a deeper fall (-85% against -61%), and equals an 85% invested basket. Exit B stays. Compare exits of different length as portfolios, not per trade.
- **CORRECTION: the shuffled-history control was predictable (2026-12-26, `shuffle-defect-1226-spec.md`).** Single 4h bars moved about inside 60 days tear a move from its rebound; a model "earned" +6.4..+8.0 pp a trade there. New control: `trader/fair_game.py` (real sizes, random signs, worlds >= 1001), checked:
  a model earns -0.01 pp on it. Judged again: **trend picker above 5 of 5, its objection is withdrawn** (2024-25 +0.86 pp, p 0.88; without the 5 best of 254 trades nothing is left; the look at 2026 then failed, next line). Cascade still failed, wide hold still 20 of 20. Every control must first show that a model earns nothing on it.
- **Trend picker, the single look at 2026 (2026-12-26, `trend-picker-2026-1226-spec.md`): NOT_PASSED, closed.** 120 signals, 0.33 a day, net +0.99% a trade, but all coins at the same bars give +1.16%: money -0.17 pp [-0.89, 0.63], p 0.39, above 3 of 5 fair histories. Early lead +11 pp is geometry. Do not re-test.
- **Ensemble step 2, entry model, daily top 2 (2026-12-26, `entry-model-1226-spec.md`): NOT_PASSED on 2019-23, 2024-26 not opened.** Edge over the day's candidates +0.25 pp [-0.25, 0.78], p 0.73, -0.30 without 2022; early share 10.9% against 11.1%. Do not re-test these features with a same-day money target.
- **Patient exit on the bot's own signals (2026-12-27, `bot-signals-patient-exit-1227-spec.md`): NO, twice.** 2 140 signals since 2026-03 held on exit B: net -1.66% a trade (bot's own exit -0.40%), book x0.40 against x0.22, basket of all coins x0.72. Against ordinary coins at the
  same bar with the same exit -0.49 pp [-0.73, -0.28] (80%), below all 200 books of random coins. An exit cannot repair entries that are worse than random. No "trend ended" message; do not re-test trails on these entries.
- **Own line: predictability map and the "quiet riser" (2026-12-27, `predictability-map-1227-spec.md`, `quiet-riser-1227-spec.md`): NOT_PASSED, 2024-25 not opened.** 13 daily price/turnover features x 5 horizons x 5 groups on 2018-23, judged as one family against 100 fair histories: 5 weak places
  (moderate risers of yesterday, moderate laggards of 60 days: +0.30..+0.66 pp before costs, fading by 2023). The strongest line is negative: yesterday's highest risers lose 0.28 pp in a day, below all 100. The signal from the places: +0.29 pp a trade [+0.04, +0.53] (80%), above 19 of 20, but 3 of 5 years, and x1.85 against
  x4.6 for a basket of all coins. The bot's signals: 39% are in the highest fifth by 24h return and lose 0.83 pp to ordinary coins of the same bar. Do not re-test coin choice by daily price and turnover on 2018-23.
- **The bot's signals without the highest 24h risers (2026-12-27, `extended-coin-filter-1227-spec.md`): TRADE_OFF, not recommended.** 39% fewer signals and +0.57 pp [-0.03, +1.15] (80%) for exit B, but early trend purchases stay at 9.9%, the net with the bot's exit at -0.42%, and 304 of 551 day leaders are lost (early ones 60 of 154, as by random removal).
- **Buying after a market-wide crash (2026-12-27, `crash-hold-1227-spec.md`): the best signal so far.** Half of the top 100 down 10% in 4 h, 55 events 2020-23. Holding on exit B passes its rule (+6.40% an event against +3.73% for 24 h, p 0.83), but the gain is all 2021 (without it -0.1 pp, 2022 -3.08%): keep 24 h.
  The third of the coins that fell most, 24 h: net +5.09% [+3.25, +6.93] (80%), 75% won, positive in all four years, chosen on these events. It is a rebound of a day, not a trend start (early share 6.8% against 10.6%).
  **Look at 2024-25: PASSED at 80%.** 14 events, whole basket +6.45% [+3.02, +10.40], +3.70 without 2025-10-10; the third beats the basket only through that event, so the basket is taken. On the bot's 93 coins bought an hour later +3.34 [+1.66, +5.12]. Trial message live in the bot, see §7.
  CAP-SHADOW was dead 12-15..12-27 (empty cache file) and had a false -50% (candles not downloaded yet, taken for delistings): both fixed; the event of 12-04 is +0.13%. The daily trader report now names silent records.
- **A cascade "market regime -> its own model" (2026-12-27, `regime-cascade-1227-spec.md`): regimes do NOT help, 2024-25 not opened.** Four regimes (30-day market up/down x volatility), ridge on ranks of the 13 daily features, 7 days, tested 2020-23. Coins chosen by the cascade +0.61 pp over the coins of the day, by one model without regimes
  +0.54 [+0.32, +0.78] (80%), above 50 of 50 fair histories, 4 of 4 years; the difference +0.06 [-0.15, +0.28] fails. Strengths of a regime do not repeat (0.09). The market after the same regime: +11.5% in 2021, -6.0% in 2022. The single model is a candidate for baskets of 10+ coins (93 coins, best 10: +0.49 [+0.18, +0.81], 2023 only +0.06),
  not for single signals. Do not re-test regimes on these features and years.
  **Look at 2024-25 for the single model (best 10 of the 93, 7 days): NOT_PASSED.** The advantage repeated, +0.34 pp [+0.07, +0.61], above 98% of fair histories, both years (+0.49, +0.19), but +0.04 without 5 coins, and net is -0.15% a week (2025 -1.98): the list itself lost 0.19%. A relative rating, not a purchase signal; do not re-test as one.
- **The coin model as a filter of the bot's signals (2026-12-27, `coin-rating-filter-1227-spec.md`): NOT_PASSED.** Removing coins of the lower half by the rating (42% of 6 178 signals): +0.21 pp [-0.24, +0.71] (80%) for exit B, 5 of 9 months, +0.006 with the bot's exit, 73 of 145 early day leaders lost (62 by chance).
  Together with the 24h filter the signals only become equal to ordinary coins (-0.02 pp, post hoc). Do not look for further filters by coin properties on these signals.
- **Each kind of entry against ordinary coins (2026-12-27, `entry-kinds-1227-spec.md`): NOT_PASSED.** Chosen on March-July, judged on August-December, 7 072 signals: the only good kind of spring (alignment 1h +0.83 pp) gave -1.16 in autumn, order of the kinds repeats at -0.18, every kind loses with the bot's exit. A new source of entries is needed.
  Exploratory: `impulse` 15m is reliably bad (-2.59 and -1.69 pp, 530 signals, 5% early trends against 10%); switching it off costs 16 of 154 early day leaders. Operator's decision.
- **GPT's "mass confirmation" (10+ P6 signals on one bar), exploratory check on data before 2024 (`docs/reports/2026-12-27-review-gpt-mass-signals.md`).** +0.55 pp over ordinary coins of the same bar, above 19 of 20 fair histories, but -0.11 without 5 of the 206 groups and no growth
  with group size; the moment itself gives nothing (ordinary coins +0.73% at those bars, +0.91% at others). Judge groups as one event each and with common market signs, never by independently shuffled coins.
- **The ML goal gate ran on the OLD rule for 3.5 h on 2026-12-22: the nightly run took 24.7 h (FIXED 2026-12-23, `goal-model-order-1223-spec.md`).** The goal model was trained
  last, after rl_memory; now it comes right after ml_signal. Open: the run itself is slow on a loaded machine, and over 24 h it makes the next night's run be skipped.
- **Public leaders (Hyperliquid, 2026-12-18, `docs/reports/2026-12-18-leader-strategies.md`).** Top-100 accounts earn by slow
  directional positions (1 638 M USD, 44 accounts) and by holding spot (917 M, 36); market makers are 3 accounts. Against 60 losers: no
  common entry rule; leaders gained when BTC fell (net short), losers were long. Descriptive, selected on outcome.
- **LP, hourly record of those accounts' positions (`leader-positions-lp-1218-spec.md`): OFF since 2026-12-19 (operator, after LH below).**
  Flag `LEADER_POSITIONS_ENABLED = False`, task disabled, no look was made; the snapshots stay. It was: task
  `CryptoBot_TraderLeaderPositions` (every 15 min, works once per UTC hour; flag `LEADER_POSITIONS_ENABLED`; public data, no order),
  store `trader/runtime/leader_positions/`, frozen list `trader/leader_cohort.json` (100 winners, 60 losers). One look at >= 200 counted
  days (~July 2027): does winners minus losers net position rank coins over the next day. Do not peek at outcomes.
- **LH, the same question on history (2026-12-19, one look, `leader-positions-history-lh-1219-spec.md`): NOT_CONFIRMED.** Positions rebuilt
  from fills, cohorts chosen each month by profit known then, 406 days 2025-07..2026-11: IC -0.0024 [-0.0223, +0.0184], net -0.061 %/day
  [-0.174, +0.058]. Covers slow accounts only (fast ones have no deep history). Do not re-test on these days.
- **AS, long BTC / short alt basket (`altshort-as-1218-spec.md`): STOP on 2023-25, not refuted.** +0.093 %/day [-0.001, +0.175]
  equal weight, +0.080 [-0.002, +0.151] beta-neutral, in a window that favours it. Power on 2020-22 is 13%; not opened.

### Goal update: daily revenue — in a separate trader app (operator, 2026-10-10)

The operator's next phase: a bot that trades a Binance **demo** account by itself (buy,
exchange-side TP/SL, sell) with **daily revenue** as its target metric. It is built as a
**separate application, `trader/`**, and must not modify this signal bot (operator,
2026-10-10). This bot's metrics and its North Star are unchanged. Baseline that frames the
trader's work (`trader/_backtest_daily_revenue_baseline.py`, 5 753 real signals of this bot,
03-03..10-10): trading them as-is loses −0.83%/day after 0.20% fees, all 8 months negative; the
E1 equity replay with 8 bps/side costs gives −1.17%/day on Jul–Oct. Roadmap:
`docs/specs/features/autonomous-trading-roadmap-1010-spec.md`.

### Goal update: leaders only (operator, 2026-09-27)

"Catch one, at most three day-leaders and hold them as long as it takes,
collecting their rise; no more junk signals." Measurable form: at most 3
entries a day, each into a coin that ends the day among the leaders, share of
the leader's move captured (entry to exit vs day open to peak). The literal 97%
is not reachable by any rule (it needs the day's low and high in hindsight);
it is recorded as the direction. First test (`leader-mode-spec.md`): entering
the CURRENT day-leader and holding it on a wide trail gives ~1 trade a day,
38-50% of them real leaders, median trade -2.7..-3.9%, not ready.

### The target segment: rockets (operator, 2026-09-26)

**A rocket is the bot's real target, not an exception.** Definition: a watchlist
coin that rises >= +10% from the UTC open within the day AND holds it — the day
closes at >= 60% of that rise. Examples: FIL 2026-09-26 (+16.8%, close +15.8%),
QNT 09-24 (+29.3% / +27.5%), STRK 09-18 (+56.2% / +52.6%). All three gave
hours between the first +2.5% and +10%. The bot must catch these early, hold
them while the trend lasts, and not raise false alarms.

What the data says so far (`docs/specs/features/rocket-segment-spec.md`, 455
days, 101 coins, split by time): 1 321 rockets, ~3.1 a day; at a coin's first
+2.5% close only **7.7%** of such days become rockets. Ten hypotheses (R-1..R-10:
timing, relative volume, volatility, compression, breakouts, decoupling,
momentum history, the path after +2.5%, a model over all of them, taker flow)
reach at most ~13% precision at +2.5% on the holdout (2x the base), and no rule
survives the time split (train 36-42% -> test 10-14%). With price, volume,
time and taker flow a rocket is **not** separable early without false alarms,
and alerts are not profitable either. The route left is new data (derivatives
positioning is being recorded by `positioning_recorder.py`) — and, on the exit
side, a wide trail: on rockets an 8% floor keeps +9.6% vs +2.6% for k=2.

- Project root: `D:\Projects\claude_crypto_bot\`
- **DO NOT TOUCH** `D:\Projects\gpt_crypto_bot\` — separate bot, separate Telegram token, independent process. Always check cmdline before killing any python PID.

---

## 2. Architecture

### Signal pipeline
```
Binance API -> Indicators -> Strategy (7 entry modes)
    -> ML gating (CatBoost)
    -> Ranker (candidate score)
    -> Contextual Bandit (enter/skip)
    -> Guards (trend quality, impulse speed, ranker veto, correlation guard)
    -> Portfolio rotation (ML-gated weak-leg eviction)
    -> Entry signal -> Telegram
```

### Monitored set — the ENTIRE watchlist (2026-08-12)

`MONITOR_FULL_WATCHLIST = True`: every watchlist coin is polled, so "the coin was
not being watched" is no longer a possible cause of a miss.

Before this the set was curated and `bot.py::_update_hot_coins` **rewrote**
`state.hot_coins` on every auto-reanalyze (30 min), wiping every promotion
(discovery / decoupling / soft). Observed: 18 coins -> 9 within 11 minutes, and
POL went 15 days without a single scan. The scan already analyses the whole
watchlist (`in_play + skipped` = all coins), so keeping them all costs no extra
request; symbols the scan lost to a transient `fetch_klines` None are re-added as
stub `CoinReport`s (`_poll_coin` fetches its own klines).

Cost is bounded by ROTATION, not by set size: `MAX_POLL_PER_CYCLE = 45` coins per
60s tick -> full sweep of ~105 in ~3 cycles (~3 min). **Coins with an open
position are polled every cycle** regardless of rotation — trailing stops cannot
wait. Rollback: `MONITOR_FULL_WATCHLIST = False`.

Superseded by this and disabled to avoid dead work: `SOFT_PROMOTE_ENABLED=False`,
decoupling promote-to-scan skipped (decoupling scoring/shadow logging untouched).

### 7 entry modes
`trend` (15m) · `strong_trend` (1h) · `retest` (1h) · `alignment` (1h MTF) · `impulse` (15m) · `impulse_speed` (1h) · `breakout`

### Key source files

| File | Role |
|------|------|
| `files/bot.py` | Telegram UI, entry point. `_sorted_position_items()` L469–506 = 10-field portfolio sort. |
| `files/monitor.py` | Main live loop. Rotation wiring ~L4072. |
| `files/strategy.py` | All 7 entry modes. |
| `files/config.py` | 300+ tunables. Single source of truth. Edit → restart. |
| `files/rotation.py` | ML-gated weak-leg eviction. `should_rotate`, `find_weakest_leg`, `evict_position` (`trail_stop = price*1.001`). |
| `files/correlation_guard.py` | Pearson log-return clustering (Union-Find). |
| `files/trend_scout_rules.py` | Scout `BlockRule` registry. New gates go here. |
| `files/contextual_bandit.py` | LinUCB bandit (entry + trail_k). |
| `files/offline_rl.py` | Offline bandit training. |
| `files/daily_learning.py` | Daily learning orchestrator. |
| `files/rl_headless_worker.py` | Background RL worker (ranker training). |
| `files/ml_candidate_ranker.py` | CatBoost ranker. Model blob: `ml_candidate_ranker.json`. |
| `files/ml_signal_model.py` | Signal classifier. Trains logistic, MLP and CatBoost and keeps whichever wins on validation — **not** CatBoost-only, as this line said until 2026-08-20. Currently MLP wins. |
| `files/top_gainer_critic.py` | Evaluates quality of top-gainer predictions. |
| `files/train_top_gainer.py` | Trains `top_gainer_model`. |
| `files/indicators.py` | Technical indicators. |
| `files/report_rl_daily.py` | Daily RL + bandit metrics report. |

### Runtime files

| File | Role |
|------|------|
| `.runtime/bot_bg.json` | Bot PID |
| `.runtime/rl_worker_bg.json` | RL worker PID |
| `.runtime/tg_send_dedup.json` | Telegram dedup state |
| `.runtime/learning_progress.jsonl` | Daily learning metrics history |
| `files/top_gainer_dataset.jsonl` (~147 MB) | Features of ALL watchlist coins × N daily snapshots |
| `files/critic_dataset.jsonl` (~185 MB) | Bot signals with outcomes (nested: `decision.action`, `decision.reason_code`, `labels.ret_5`, `labels.label_5`) |
| `files/bot_events.jsonl` (~150 MB) | All bot events (entry / blocked / exit) |
| `files/ml_dataset.jsonl` (~115 MB) | Raw ML training data |

### Tests / backtests
- `files/test_rotation.py` — 21 unit tests for rotation.
- `files/backtest_portfolio_rotation.py` — scenario sweep.
- `files/backtest_portfolio_rotation_grid.py` — Pareto grid (score × ml_proba). **Reuse this pattern** for any new gate sweep.

---

## 3. DO NOT read these directly

Large jsonls, model blobs, logs, and `pyembed/` are **blocked at the harness level** via `.claude/settings.local.json` deny-rules. Paths denied include:
`ml_dataset.jsonl`, `critic_dataset.jsonl`, `top_gainer_dataset.jsonl`, `bot_events.jsonl`, `ml_candidate_ranker.json`, `top_gainer_model.json`, `pyembed/**`.

To analyze them: **write a small Python script** that streams/aggregates and prints only the summary. Mirror the style of `backtest_portfolio_rotation_grid.py`.

Rule of thumb: if a file is >1 MB or lives in `.runtime/`, use scripted aggregation, not `Read`.

---

## 4. ML / RL system

### Contextual Bandit (LinUCB)
- **Entry bandit** — 2 arms: SKIP=0, ENTER=1 (main gate). Alpha=2.0 (aggressive exploration).
- **Trail bandit** — 5 arms, picks `trail_k` + `max_hold` after ENTER.
- Context: `slope_pct, adx, rsi, vol_x, ml_proba, daily_range, macd_hist, btc_vs_ema50, is_bull_day, mode, tf`.

### Asymmetric reward scheme

"Worth entering" = the row is in its day's top-`BANDIT_FORWARD_TOP_N` by the
move **still ahead of the snapshot** AND that move clears
`BANDIT_FORWARD_MIN_PCT`. See "Training-label leak fix" below for why it is no
longer "the coin was a top-20 gainer".

| Situation | Reward |
|-----------|--------|
| ENTER + worth entering | +1.0 |
| SKIP + worth entering | **-0.8** (miss penalty) |
| SKIP + nothing left to catch | +0.10 |
| ENTER + nothing left to catch | -0.12 |
| ENTER + fast reversal (≤3 bars, P&L < -0.5%) | **-0.6** (planned, see § 4a) |
| SKIP + fast reversal | **+0.30** (planned) |

### Training-label leak fix (2026-08-13) — TH-01/TH-03/TH-04

The bandit was paid +1.0 for ENTER whenever a row carried `label_top20`, and
`use_earliest_snapshot=True` picks the earliest record of a calendar day — which
is the 00 UTC one, i.e. the EOD resolution of a day already **over** (41% of
trained rows). Measured on the rows it trained on: 34.8% had
`|eod_return − return_since_open| < 0.5%` (nothing left to decide) and the median
move still ahead was **+1.75%**. A fresh bandit trained on that label scored
**lift 0.65×** on a temporal holdout — worse than random. That, not skill, is
where "recall@20 = 100%" (§0a rule 1) came from.

Two defects in the same path had to go with it:
- `_load_top_gainer_dataset` read the **first** 50k of 118 625 lines, freezing
  the training window at 2026-06-05 for 69 days. Now reads the tail.
- `train_entry_bandit` did `batch_update` onto the saved state every run: 8.39M
  updates from ~44.6k unique samples (~188× re-ingestion), which baked the old
  label into `A/b` and shrank the exploration bonus without new evidence — so
  "UCB separation growing" measured nothing either. Now rebuilds from scratch.

Label comparison (309 days, split by time, holdout 9765 rows; target = the coin
still has ≥ +3% ahead, base rate 2.0%) — `files/_backtest_bandit_leak_fix.py`:

| training label | ENTER | caught | precision | lift |
|---|---|---|---|---|
| old `label_top20` | 80.3% | 52% | 1.3% | **0.65×** |
| rank top-20, no floor | 98.0% | 100% | 2.1% | 1.02× |
| rank top-20 + floor +3% | 43.5% | 99% | 4.6% | 2.28× |
| **rank top-10 + floor +3%** | **24.3%** | **99%** | **8.3%** | **4.07×** |
| floor +3%, no rank | 80.0% | 100% | 2.5% | 1.25× |

The floor is load-bearing: a pure rank label mints exactly N winners a day
whatever the market does and collapses to "ENTER on everything" (1.02×).

Deployed: label + rebuild + tail window, state rebuilt (37 144 updates,
window 2026-06-23..08-13, base rate 7.5%, 6 289 already-decided rows dropped).
Old state kept at `files/bandit_entry_state.pre_leakfix.json`.
Rollback = `BANDIT_FORWARD_REWARD_ENABLED=False` + restore that file.

Caveat (§0a rule 6): measured on the dataset population — every watchlist coin
at a daily snapshot. Live, the bandit judges candidates that already passed the
upstream gates, so the live effect must be read off decision logs, not assumed.

### 4a. Anti-fast-reversal training requirement (2026-04-25)

The model must **avoid emitting BUY when a quick SELL is likely**. Currently 53.7% of `alignment` entries close within 3 bars at avg P&L -0.348% — these are unactionable for a human reader of the Telegram channel.

**Required pieces:**
1. **Label**: `label_fast_reversal` in `critic_dataset.jsonl` and `top_gainer_dataset.jsonl` — `1` if next 3 bars after entry hit `entry × (1 - ATR_pct × trail_k)`.
2. **Model output**: `proba_fast_reversal ∈ [0,1]` (separate head or new CatBoost classifier).
3. **Guard**: `_fast_reversal_guard_reason()` in `monitor.py`. Block if `proba_fast_reversal > FAST_REVERSAL_PROBA_MAX` (default `0.55`). Reason code: `fast_reversal_risk`.
4. **Bandit context**: add `proba_fast_reversal` to LinUCB context vector.
5. **Reward update**: see table above.

Implementation order: label → train → backtest (60d) → wire guard. Do NOT enable guard before backtest confirms recall@top20 stays ≥ current.

### Training sources (entry bandit)
1. **Primary:** `top_gainer_dataset.jsonl` — ALL ~105 watchlist coins × N daily
   snapshots. Read as the TAIL (`BANDIT_TG_MAX_RECORDS`), graded by
   `offline_rl._build_universal_rows` — the same helper the evaluation uses, so
   training and grading cannot drift apart.
2. **Secondary:** `critic_dataset.jsonl` — real bot signals with outcomes.
   Still labelled by per-day rank of `ret_10` (8.4% of records marked positive);
   rank-only labelling has the base-rate-by-construction weakness described
   above, so this source is the next one to re-examine.

### Top Gainer Model (CatBoost)
Tier classifiers: top5 / top10 / top20 / top50. Retrained daily via `daily_learning.py`. Metrics: AUC, recall@0.3.

**The reported AUC of ~0.99 is leakage, not skill.** The tier labels are written
from the same rolling-24h snapshot that produces the features, so
`tg_return_since_open` is an input and very nearly the answer (TH-03). Trained on
immutable later-EOD labels instead, the same features score **0.83** — that is
the honest level (`files/_backtest_immutable_training_labels.py`, 120 088 rows).

**`TRAIN_IMMUTABLE_LABELS_ENABLED` and `TRAIN_DAY_GROUPED_SPLIT_ENABLED` are ON
since 2026-08-17**, together, so one measurable change is attributable. Live AUC
0.925/0.921/0.898/0.837, `evaluation_scope = day_grouped_holdout_immutable_later_eod_label`.
Rollback: flip either flag and restore `files/top_gainer_model.pre_immutable.json`.

**`top_gainer_model.json` does NOT feed the ranker hard veto** — an earlier
version of this file said it did. `ranker_top_gainer_prob` comes from a
top-gainer model trained inside `ml_candidate_ranker.py` and serialised into
`ml_candidate_ranker.json`. `top_gainer_model.json` is loaded by
`enhanced_signals` and becomes `top_gainer_bonus`, added to the entry score.
(Over 24h `ranker_hard_veto` fired 0 times in 2 573 blocks — the four gates above
it take everything.)

**The bonus ladder is calibrated per model since 2026-08-17.** `score_bonus` used
fixed cuts (0.3/0.3/0.35/0.4) implicitly tuned to the leaky model's peaked
probabilities; on the honest model those same cuts fired on 37.1% of candidates
instead of 12.2% — a 3× loosening of the entry gate that would have shipped
silently at the 02:30 retrain. `_compute_metrics` now emits a per-tier
`bonus_threshold` at the base-rate quantile and the ladder reads it. Net effect
+0.7pp. Evidence: `docs/specs/features/top-gainer-immutable-training-labels-spec.md`.

### Learning progress (rebased 2026-08-13)

Everything before this date was measured against `label_top20` and is **not
comparable** with what follows: those recall figures (99–100% from Apr 07 on),
the UCB-separation growth and the top20 AUC of 0.93 were produced by the leaky
label plus repeated re-ingestion of the same rows. They are kept out of this
table on purpose — deriving a trend across the label change would be exactly the
incomparable-windows failure of §0a rule 4.

Current, from an honest time holdout (`evaluate_bandit_accuracy` now fits a fresh
bandit on the earlier days and grades the last 7):

| Date | scope | recall | ENTER rate | base | lift |
|------|-------|--------|-----------|------|------|
| Aug 13 | out-of-sample, 45 train days / 7 eval | 74.2% | 35.3% | 8.1% | **2.10×** |
| Aug 13 | in-sample echo (same live bandit) | 85.5% | 57.8% | 8.1% | 1.48× |

The two rows exist to stay visible against each other: the in-sample echo reads
higher on recall and worse on lift, which is the signature §0 rule 3 asks never
to be collapsed into one number.

`bandit_n_signal` once hit a hard cap of `8000` and stuck → `BANDIT_CRITIC_MAX_RECORDS=25_000`
in `config.py`, wired into `offline_rl.py`.

### Pareto sweep of Scout gates (`files/analyze_blocked_gates.py`)
Key find: actual `take` entries avg_r5 = **-0.016%**, but multiple `blocked` buckets are positive:

| gate | n | avg_r5 | win% | verdict |
|------|---|--------|------|---------|
| `impulse_guard` | 550 | **+0.641%** | 40.0 | over-blocking HARD |
| `entry_score` | 1374 | +0.123% | 50.3 | over-blocking (largest n) |
| `ranker_hard_veto` | 787 | +0.128% | 46.3 | still over-blocking |
| `clone_signal_guard` | 475 | +0.128% | 51.4 | over-blocking |
| `trend_quality` | 433 | +0.127% | 46.7 | mild over-blocking |
| `ml_proba_zone` | 1340 | +0.009% | 44.1 | neutral (vs take -0.02%) |
| `open_cluster_cap` | 136 | -0.360% | 35.3 | **working correctly** |
| `mtf` | 227 | -0.208% | 37.0 | **working correctly** |

To re-run: `pyembed\python.exe files\analyze_blocked_gates.py` from repo root.

---

## 5. Scheduled tasks (Windows)

| Task | Time | Action |
|------|------|--------|
| `CryptoBot_DailyLearning_EOD` | 02:30 local (00:30 UTC) | Full cycle: snapshot → **refresh immutable label store** → train bandit → retrain model → report. The label store step was added 2026-09-21: it had been built once (2026-08-17), never extended, and the North Star's primary value plus `top_gainer` training both degraded silently (see `docs/specs/features/label-store-refresh-spec.md`). The old "resolve pending bandit decisions" step is gone. |
| `CryptoBot_IntradaySnapshot` | 08:30 / 14:30 / 20:30 local | Feature snapshot → `top_gainer_dataset` |
| `CryptoBot_KlinesBackfill_Daily` | 06:00 local | `history/<sym>_15m.csv` refresh (`--days 30 --tf 15m`) |
| `CryptoBot_KlinesBackfill_1h_Daily` | 06:20 local | `history/<sym>_1h.csv` refresh (`--days 60 --tf 1h`) — **added 2026-08-17** |
| `CryptoBot_EarlyRankingShadow_Daily` | 02:50 local | Shadow top-k for goals 1-2 from the 00 UTC snapshot; logs only — **added 2026-08-19** |
| `CryptoBot_BotAutostart` | at logon | `autostart_bot.ps1`: starts `bot.py` and the RL worker after a reboot if they are not running; never stops anything, no crash watchdog. Log `.runtime/autostart.log` — **added 2026-12-26** (`bot-autostart-1226-spec.md`) |


**Nothing refreshed 1h until 2026-08-17.** The 06:00 task runs `--tf 15m` only,
so `history/<sym>_1h.csv` froze at 2026-06-20 — 58 days stale — while the 15m
cache stayed current. Nothing errored: a task never asked to do 1h cannot fail at
it. The cost showed up two layers away, in EX1's canonical mode matching **0 of
136** trades on 1h, because no uptrend can overlap a trade happening two months
after the data ends. The freshness check itself is fine (`cache_covers_window`
re-fetches anything whose last bar is over 6h old), so `--skip-existing` will not
re-introduce staleness — the gap was purely that no schedule invoked it.

**Scheduler gotcha (fixed 2026-08-13):** every CryptoBot task was created with
`DisallowStartIfOnBatteries` / `StopIfGoingOnBatteries` = True, so on battery the
weekly pipeline simply never ran (`LastTaskResult 2147946720`) — the hypothesis
generator was silent 11 days and the morning report showed an empty queue with no
explanation. All tasks now have both flags off. If a task reports that code again,
check power settings before debugging the code.

---

## 6. Process / bot lifecycle

### Start / restart
```
restart_bot.bat          - full restart (bot + RL worker)
start_bot_bg.ps1         - bot only
start_rl_worker_bg.ps1   - RL worker only
```

### Stop
```
stop_bot_bg.ps1          - stop the bot only: pyembed python running bot.py, plus its bot_bg_runner.cmd wrapper
stop_rl_headless.bat     - stop RL worker (PID from .runtime/rl_worker_bg.json)
```
**Until 2026-11-26 `stop_bot_bg.ps1` stopped EVERY `pyembed\python.exe` process.** That included the
trader's tasks (executor, FC-DEMO in `run_shadow.cmd`, wide scan, recorder), the RL worker and the
pipeline, so `restart_bot.bat` could cut a two-leg demo order in half. Now it checks each command line,
and pid-file PIDs too, against `bot.py`, and never touches `gpt_crypto_bot`. It prints what it left
running. Spec: `docs/specs/features/stop-bot-scope-1126-spec.md`.

### Python / cwd
- Bot uses **embedded Python:** `pyembed\python.exe`.
- Working dir for bot: `files\`. All imports relative to it. Run Python scripts from `files\`, not repo root.
- Logs: `bot_stdout.log`, `bot_stderr.log` (repo root).
- Only ONE main bot instance at a time (Telegram token conflict).
- Windows logs are cp1251 — keep `.bat` and printed strings ASCII-only.

### Restarting from a Claude session: start detached (2026-09-28)
A bot started from a Claude Code tool call lives in the Claude desktop app's
process tree and dies with it: on 2026-09-28 Windows updated the app (20:19) and
the bot stopped at 20:18:48 with no traceback and no crash event, while the RL
worker (started from a user cmd window) survived. From a Claude session, start
the bot through the WMI service so it has no Claude ancestor:
`Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File D:\Projects\claude_crypto_bot\start_bot_detached.ps1'}`.
The script reads the token itself (runner file or `files\.env`), calls
`start_bot_bg.ps1`, logs to `.runtime\start_bot_detached.log`. Back up
`bot_stderr.log` first — `start_bot_bg.ps1` deletes it. `restart_bot.bat` from a
user cmd window stays the normal manual path.

---

## 7. Known issues & fixes

### Learning-progress analyzer compared incomparable points (2026-11-18, FIXED)

`files/analyze_learning_progress.py` feeds every "отчёт по обучению" (skill
`crypto-progress`). Its trends ran across label changes:
- NS `IMPROVING 0.0743 -> 0.1242`: the first point was an April legacy-label value.
- recall `DEGRADING 0.754 -> 0.133`: the first point predates the 08-16..09-21
  label-store freeze. During the freeze `phantom_filter` dropped bandit rows
  (11 110 -> 6 816).
- The UCB line printed a thirds-mean delta (−0.0887) beside the single endpoints
  0.0473 -> 0.1046.
- Q5 read the legacy RM matrix as the plan.

Now:
- only comparable rows count: same NS definition, a label store covering the
  window, bandit/model epoch from 2026-09-22;
- windows are disjoint and each carries n;
- the halves are pooled with a 95% CI. The verdicts are IMPROVING / DEGRADING /
  INCONCLUSIVE («рано судить») / INSUFFICIENT; UCB and AUC are DIAGNOSTIC only;
- Q5 reads `continuous-improvement-agent-spec.md` and the trader roadmap.

`daily_learning` logs the recall's n and eval span from 11-19. Live 11-18: NS 0.124
(n=14), change between disjoint windows −0.058 [−0.181, +0.065], INCONCLUSIVE.
Second fix the same day (spec §6): Q3/Q6 counted every `pending_manual_validation`
record and reported «5 decisions stuck». All five were May records: 2 superseded,
2 rejected, 1 deferred on `MODE_IMPULSE_SPEED_ENABLED`, a key never defined in
`config.py`. A blocker is now the latest record of its thread, with an open stage and a
key in `config.py`. The rest are listed by reason. Live: 0 blockers, «5 records, none
blocking». An unreadable config never lowers the count.
Spec: `docs/specs/features/learning-progress-comparable-1118-spec.md`.

### Positioning at the leader alert and at the crossing — no signal yet; one rule pre-registered (2026-10-20)

Scheduled test `crypto-bot-leader-positioning-test`. Positioning store: 60 days,
671 snapshots, 87 coins. Report: `docs/reports/2026-10-18-leader-positioning-readout.md`.

- **A. Leader continuation — too early.** 151 replayed alerts; replay = live 50/50.
  Base 0.261 on train, 0.205 on test, but only 9 test positives. Only `oi_1h` / `oi_4h`
  point the same way in both halves (AUC 0.62–0.70). Trading all test alerts on the
  k=3 / 8% trail: −3.44% [−5.21, −1.57].
- **B. Rockets earlier — REFUTED (R-11).** Positioning adds +0.022 AUC to R-9
  [−0.027, +0.064]; positioning alone scores 0.483. Do not re-test on less than ~6 months.
- **D. Crossing entry + positioning — too early.** Fourth look. The train rule gave
  test n = 27 < 60; it also fails the pnl bound and the reach.
- **C. Leader alert — readout ROLLBACK_SUGGESTED.** 53% vs 69%. The operator kept the
  alert (10-21); the message now quotes the live numbers (commit 8b50aca).

Next look: readout `LEADER-POSITIONING-OI`, due 2026-12-16, computed by
`_readout_leader_positioning_oi.py` (pipeline step before readouts). It tests ONE frozen
rule (`oi_1h >=` the 08-21..10-19 median) on days from 10-20 only. Spec:
`docs/specs/features/leader-positioning-oi-1021-spec.md`.

### metrics_daily went stale for 9 days; the report called it verified (2026-10-20, FIXED)

From 10-12 to 10-20 the orchestrator's `L0 metrics` step hit its 600 s timeout
on every run. The nine metric scripts ran in sequence (180 s each), and the row
was appended only at the end. They take 428 s when run alone, and the 07:00 run
shares the CPU with other jobs.

So `.runtime/metrics_daily.jsonl` stopped at 10-11. `run_step` printed nothing
on a timeout, and the morning report showed the 10-11 North Star as today's
with status `verified`.

What changed:
- `report_metrics_daily.py` runs everything inside one budget
  (`DEFAULT_BUDGET_SEC = 1500`). The North Star runs first, a script the budget
  does not reach is recorded `skipped_budget`, and the row is always written.
- `pipeline_run.L0_METRICS_TIMEOUT_SEC = 1800`, and timeouts are now printed.
- `bot_health_report`: any metrics_daily value older than 36 h
  (`METRICS_DAILY_MAX_AGE_HOURS`) gets status `stale` with its `as_of` date.
  The report then shows «ДАННЫЕ УСТАРЕЛИ», the P0 step `restore_metrics_daily`
  and the red flag `RF_metrics_daily_stale`.
- The truth harness checks `TH05_STALE_METRICS` and
  `TH05_METRICS_DAILY_NOT_REFRESHED`.

Spec: `docs/specs/features/metrics-daily-stale-1020-spec.md`.

### Decoupling signal — SHADOW (2026-05-07)
Validated (365d/1h, train/holdout, no lookahead): a watchlist coin that is
BOTH high-vol AND decoupled from the market (low trailing corr to the
equal-weight basket) is ~2× more likely to make a forward idiosyncratic
big move (top-gainer rocket). Vol-controlled lift +3.14pp (holdout
high-vol tercile); strict-rocket flag LIFT ×1.87 holdout, recall 22%,
precision ~10% (PRIORITY signal, ~8 misses/hit — NOT a detector). Cluster
lead-lag hypotheses were all NULL/marginal (one market); decoupling is the
only signal with a holdout-stable NS-relevant edge.
Helper `decoupling_signal.py` (pure `scores_from_rets` + self-test);
computed every `DECOUPLING_REFRESH_MIN` in `monitor.py` loop →
`config._decoupling_scores`; logged on entry events
(`decoupling_score/flag/corr` in `bot_events.jsonl`). SHADOW only — no
decision impact until shadow-replay confirms NS lift.
```python
DECOUPLING_SHADOW_ENABLED = True       # rollback = False
DECOUPLING_WINDOW_BARS = 168           # ~7d on 1h
DECOUPLING_VOL_PCTILE_MIN = 0.66
DECOUPLING_CORR_MAX = 0.60
DECOUPLING_GATE_ENABLED = False        # reserved; needs shadow-replay first
```
Specs/reports: `docs/specs/features/decoupling-signal-spec.md`,
`docs/reports/2026-05-07-decoupling-validation.md`,
`docs/reports/2026-05-07-cluster-lead-lag.md`,
`docs/reports/2026-05-07-universe-clusters.md`. Backtests:
`_backtest_decoupling.py`, `_backtest_decoupling_recall.py`,
`_backtest_cluster_lead_lag.py`, `_backtest_sector_lead_lag.py`,
`_backtest_btc_lead_15m.py`.

### impulse_speed regime curtailment + trail rollback (2026-06-05)

Live regression caught: the 8% trail widen (below) backtested +net on 35d but
live (5d, n=89) made impulse_speed LOSE (avg/trade +0.02->-0.62%, sum -54.9%) —
**rolled back** to 0.015 via a `rolled_back` decision (RM-4 runtime override
removed; `_config_runtime_overrides.py` reads decisions.jsonl, so logging a
decision auto-applies its `diff.to` as an in-memory override — rollback needs a
superseding `rolled_back` record, not just a config.py edit).

Root cause hunt (4 analyses, ALL negative — impulse_speed enters ~62% late):
1. lateness (zigzag, hindsight) separates outcomes but is tautological
   (late=near-peak=low remaining upside) — not real-time gateable.
2. extension static gate (close_vs_ema50>3 etc.) over-blocks: big movers are
   ALSO extended, recall 23-34% — fails the §7 over-block guard.
3. extension feature in the entry bandit: AUC 0.48, admitted set unchanged.
4. full multivariate logistic over 23 features: **train AUC 0.60, OOS 0.50** —
   no generalizing entry-time signal (the non-stationarity signature).

Conclusion: impulse_speed winners/losers are indistinguishable at entry with
available features; profitability is regime-driven (profitable Mar-early May,
negative mid-May-Jun). Lever is mode-level, not entry-level.

DEPLOYED — regime curtailment with auto-revive (`impulse_speed_curtail.py`):
pause the mode while its trailing-14d mean realized pnl < 0, auto-revive when
positive. Backtest (`_backtest_impulse_speed_curtail.py`, robust across
window/threshold grid): kept avg/trade +0.025 -> +0.162, ~-93 realized losses
removed, cost ~27% of late low-capture big-mover catches on bad-regime days.
`compute_and_write()` runs daily in `daily_learning.py` -> state file
`.runtime/impulse_speed_curtail.json`; live entry path calls `is_curtailed()`
in `_impulse_speed_entry_guard` (monitor.py), which FAILS OPEN.

**Hard-block was a live regression (2026-06-12), now FALLBACK-TO-TREND.**
Hard-block curtailment became the #1 block (266-813/day) and starved entries to
1-10/day during a broad altseason (distinct top-20/day 4-8 -> 25-32), because
`get_entry_mode` silently upgrades a fast trend (3-bar >=1.5%) to impulse_speed
and curtail hard-blocked those would-be-trend entries. Fix DEPLOYED same day:
when curtailed, **reclassify impulse_speed -> trend** (tighter stop, ENTER)
instead of blocking — `monitor.py` at the preview_mode block (~L3675) calls
`is_curtailed()` and downgrades to "trend"; the downstream curtail guard then
no-ops. Backtest (`_backtest_fallback_to_trend.py`, 25d, n=324): AS_TREND net
-0.221 beats AS_IMPULSE -0.290 with SAME big-mover coverage (13/13), vs BLOCK
0/13 — coverage-safe for altseason. Decisions: hard-block disabled via `rbcur1`
(rolled_back), re-enabled in fallback mode via `fbt001` (approved). Config:
```python
IMPULSE_SPEED_REGIME_CURTAIL_ENABLED = True       # rollback = False (off)
IMPULSE_SPEED_CURTAIL_FALLBACK_TO_TREND = True     # False = revert to hard-block
IMPULSE_SPEED_CURTAIL_WINDOW_DAYS = 14
IMPULSE_SPEED_CURTAIL_PNL_THRESHOLD = 0.0
IMPULSE_SPEED_CURTAIL_MIN_TRADES = 8
```
Known residual: auto-revive still self-freezes (fallback routes candidates to
trend, so no new impulse_speed realized pnl feeds the trailing window) — benign
now since fallback keeps coverage; a regime/shadow revive is the next refinement.

### EX1 capture fix — wider impulse_speed trail (2026-06-01)

Morning-report diagnosis: top-20 capture (NS sub-metric) stuck at ~0.15 —
binding leak is `atr_trail` prematurely stopping `impulse_speed` winners.
EX1 worst cases (DYDX -13.7%/+237%, LDO -9.1%/+445%, WIF -5.8%/+471%) all
exit at a LOSS on a deep retrace, then the coin runs without us.
`time_max_hold` exits captured ~20x more than `atr_trail` (EX1 +0.044 vs
-0.002).

Backtest (`_backtest_exit_policy_impulse.py`, 35d, 658 impulse_speed trades,
105 winners / 553 losers) replays the forward price path under exit policies.
Result is non-monotonic: tight 1.5% protects net but kills capture; mid
3-5% is worst of both (winners cut early, losers still bleed); **wide 8% is
the sweet spot** — winner mean pnl +0.94->+2.83%, capture +0.004->+0.015
(x4), and NET per-trade across ALL impulse_speed entries IMPROVES
-0.14->-0.06 (winner upside not paid by loser blow-ups). Pure HOLD_24h
helped winners but losers bled (net -0.25) — a stop is still needed, just
wide. PARTIAL_25/8 marginally best (net -0.05) but more complex; deferred.

Deploy: `TRAIL_MIN_BUFFER_PCT_IMPULSE_SPEED 0.015 -> 0.08` (live 2026-06-01,
bot restarted). Reversible = revert number. Honest caveat: capture still
~0.015 absolute (potential is +200..+470%) — meaningful step, not a silver
bullet. Watch EX1 atr_trail bucket over next 14d.

Also fixed: `pipeline_notify.py::build_next_step_block` crashed the morning
notify step (`TypeError: NoneType.__format__`) when an L3 counterfactual was
`available=True` but its numbers were `None`. Now requires all of
blocked/take/n before rich phrasing.

### RM-22 regime-conditional learned gating (2026-06-01)

Premise (operator): markets are non-stationary, so re-tuning *fixed* gate
thresholds is a losing game — the bot should LEARN to gate by market regime.
Three steps, each backtest-gated before deploy:

- **Step A (premise validation, `_backtest_regime_gate.py`)**: blocked-gate
  forward returns FLIP sign across regime cells (`bull/flat day × btc up/dn`).
  `entry_score` blocked pool: bull_day/btc_dn **+0.473** (Sharpe 2.88),
  bull_day/btc_up +0.093, flat_day/btc_dn +0.033, flat_day/btc_up -0.075
  (gate correct only here). Spread 0.548pp → premise confirmed.
- **Step B (regime interaction features, `contextual_bandit.py`)**: added
  `regime_bull_btc_up`, `regime_bull_btc_dn` (N_FEATURES 18→20) behind
  `BANDIT_REGIME_INTERACTION_ENABLED`. Backtest NEUTRAL (delta AUC +0.0005,
  critic_dataset) — the bull/btc_dn cell is too rare yet. **Held OFF**
  (`= False`). Bandit `load()` now dim-migrates saved A/b (identity/zero pad)
  so the 2.6M prior updates survive the dimension bump. Revisit once Step C
  populates the cell.
- **Step C (soft gate, DEPLOYED `= True` 2026-06-01)**: when
  `REGIME_SOFT_GATE_ENABLED`, an `entry_score`-below-floor candidate is no
  longer hard-blocked — it logs `entry_score_soft_pass` and falls through to
  the downstream regime-aware entry bandit (`should_enter` ~L5078), which
  decides enter/skip. Backtest (`_backtest_soft_gate.py`, temporal split):
  top-gainer coverage **17.7%→20.6% (+2.9pp)**, 32 admitted entries avg_r5
  **+0.274** / win 46.9% / Sharpe 0.90 — selective (RELAX-all additions were
  -0.031). POSITIVE → operator-approved deploy. Rollback = flag False.
  Wired in `monitor.py` entry_score floor block (~L4191) as an `elif` before
  the hard-block `else`.

Spec: `docs/specs/features/auto-improvement-loop-spec.md` (Sprint 0, RM-22).

### Event-loop freeze + self-inflicted death (2026-08-04)

Two stacked bugs made the bot die silently and stay dead (07-23: 8 days, zero
signals; 08-04: 7 hours, surfaced by /menu timing out).

1. **Label writes froze the loop.** `_fill_trade_outcome_labels` /
   `_fill_forward_labels` (monitor.py ~L3078) called `fill_labels` /
   `fill_forward_label`, and each of those rewrites the ENTIRE dataset file
   (`critic_dataset.jsonl` ~128 MB, `ml_dataset.jsonl` ~114 MB) inline in the
   asyncio loop → stalls of 130-300s, Telegram UI timeouts, WS reconnect storms.
   Fix: both helpers now enqueue onto a single-worker `_LABEL_EXECUTOR` thread
   (serialised, so no concurrent 128 MB passes; backlog warns at 25/100/250).
   Measured: 130-300s stalls every few minutes → **0 lag warnings**.
   Real fix still open: stop rewriting whole files (append-only patch +
   periodic compaction) — rewrite cost grows with the datasets.

2. **UI watchdog force-exited into nothing.** On a stall it called `os._exit(2)`
   "so the wrapper restarts" — but `.runtime/bot_bg_runner.cmd` runs python ONCE
   with no restart loop, so every force-exit was permanent.
   Fix: `UI_WATCHDOG_FORCE_EXIT_AFTER_WARNS 3 → 0` (disabled) plus a
   `force_exit_after_warns > 0` guard — without it 0 meant "exit on the FIRST
   warning" (`warn_count >= 0`), the opposite of disabling.
   Re-enable ONLY together with a real restart wrapper.

### Hypothesis pipeline produces unusable proposals (2026-08-05, OPEN)

All 16 pending L2 hypotheses reference `config_key`s that **do not exist** in
`config.py` (`MAX_LATENESS_PCT_IMPULSE_SPEED`, `ML_PROBA_MIN_IMPULSE_SPEED`,
`ENTRY_SCORE_MIN_5M`, ...), and two propose position sizing, which this bot does
not have (it is an alert system). None has a registered validator, so L3 cannot
check them either. The morning report still advertises the "best" one with a
ready-to-run `pipeline_approve.py` command — **do not run it**, it would target a
nonexistent parameter.

Consequence: no decision has come through the pipeline since 2026-06-17; every
change applied since then came from manual analysis. Minimum fix: validate
`config_key` against `config.py` at generation time and drop hypotheses whose key
is unknown. Status report: `docs/reports/2026-08-05-roadmap-status.md`.

### RSI-divergence hold — SHADOW, readout WEAK-HOLD-SHADOW (2026-10-21)

Operator-approved after X-9c = KEEP. The rule accepted on the Jul–Oct half (below): a 15m
exit on "WEAK: RSI дивергенция" with profit >= +0.5% at the signal (FIXED for all modes, not
the H5 per-mode thresholds) would be held on the trail. `RSI_DIV_HOLD_SHADOW_ENABLED = True`:
the bot still exits; `monitor._rsi_div_hold_decision` + event `weak_exit_shadow` record the
would-hold decision. No live hold flag exists yet. Readout `readouts.readout_weak_exit_shadow`:
window from 2026-10-06 (unseen by the replay), due 2026-11-30, >= 42 days and >= 40 changed
rocket-day trades; the hold arm is the offline P-1 trail plus the live leader-mode switch,
unresolved holds are pending, criterion = `exit_validator.decide` unchanged. Leader-mode
positions never reach the RSI exit (an event with `leader_mode=True` is an ANOMALY).
Rollback: False + restart. Spec: `docs/specs/features/weak-exit-shadow-1020-spec.md`.

### Weakness exits vs holding on the trail — REJECTED by the margin (2026-10-05)

Replay of 4 313 trades since 03-01: replacing WEAK RSI divergence / RSI overbought / quality
recheck / EMA fan / volume exhaustion exits (1 049 trades changed) by holding on the P-1 trail
gives **rocket-days +1.10 pp [+0.62, +1.63], 8/8 months positive, winners +1.04 pp**, but all
trades −0.035 pp [−0.105, +0.039] — the non-inferiority bound misses −0.10 by 0.005, so the
pre-registered rule rejects it and the margin is not relaxed. This is where rocket capture
leaks. **Time split (same day): of 12 narrowings chosen on Mar–Jun, only "WEAK RSI divergence
with profit at the signal ≥ +0.5% (fixed, all modes) → hold on the trail" passed; on Jul–Oct it
is ACCEPTED: rocket-days +0.89 pp [+0.27, +1.65], all trades +0.011 [−0.075, +0.105], 4/4
months.** The candidate grid was written after seeing the full-period table (disclosed), so the
clean confirmation is a shadow readout after X-9c (10-12). Live H5 thresholds are per mode
(0.3/0.5/0.7%) — the tested rule is a fixed 0.5%. Spec: `docs/specs/features/weak-exits-1005-spec.md`.

### Leader exit across the UTC day reset — REFUTED (2026-10-05)

The lost-lead exit ranks by return since the UTC open, so ranks are noise right after
midnight: in the replay since 03-01, **428 of 1 038** lost-lead exits fall in the 00 UTC
hour (live 09-29..10-04: 13 of 48). Removing it does not pay: skipping the check for the
first 2 h of the day — rocket-days −0.01 pp [−0.29, +0.30]; ranking on the trailing 24 h —
−0.33 pp [−0.82, +0.24]; all trades ~0; months agree 38%. A leader's move is mostly done by
midnight. Do not re-test day-reset variants of the lost-lead rule. X-9c readout (6/14 days on
10-05: rocket-day trades +0.74% [−0.85, +2.22], n=21) continues to 10-12. Spec:
`docs/specs/features/leader-midnight-1005-spec.md`.

### Model health in the morning report (2026-10-05)

`pipeline_drift.py` said "drift_detected" on 164 of 166 daily runs since May (KS on model
outputs), never had a single `ranker_proba` row (not logged in critic_dataset) and fed nothing.
`files/model_health.py` (flag `MODEL_HEALTH_ENABLED`, reporting only) adds: AUC of `ml_proba`
against its OWN target (peak ≥ 2% within 5 bars) — **0.72–0.75 over 15 days since 09-21, base
17–21%**; input-feature drift by PSI, alert only after 3 days (`btc_vs_ema50` = regime, never
alerts) — 40 of 139 backfilled days, four volatility-regime episodes; one run manifest per
nightly retrain. Reference only: IC of `ml_proba` with the forward 10-bar return is **−0.14
[−0.21, −0.08]** — the gate picks big upside excursions that end worse 2.5 h later (ties to the
weak capture factor). Spec: `docs/specs/features/model-health-1005-spec.md`.

### Demo trader — a SEPARATE application in `trader/` (2026-10-10)

The demo-account trader does not touch the signal bot: no import from `files/`, no
`config.py` flag, no runtime file of the bot. It READS three bot things only:
`files/bot_events.jsonl`, `history/*.csv`, `files/.env` (the two `BINANCE_DEMO_*` variables);
it writes only `trader/runtime/`. Its own brief is `trader/README.md`, its config
`trader/trader_config.py`, its tests `trader/run_tests.py` (a trader test asserts that no
bot file imports a trader module). Scheduled task `CryptoBot_MicrostructureRecorder` runs
`trader/run_recorder.cmd` every 5 min (read-only + public data). Do not add trading code to `files/`.
Since 2026-10-12 a second task, `CryptoBot_TraderShadow`, runs `trader/run_shadow.cmd`
every 5 min: E7 paper portfolios P0 (bot exits) vs P4 (X4, 8% trail), readout no earlier than 2026-11-09
(`docs/specs/features/e7-shadow-portfolio-1012-spec.md`).
Audit (2026-10-12): every Binance request of the trader and every trader decision (enter/skip with a
reason code, exits, day marks) go to `trader/runtime/audit/{exchange,decisions}/YYYY-MM-DD.jsonl`,
append-only, no secrets; summary `trader/audit_report.py` (`docs/specs/features/trader-audit-log-1012-spec.md`).
Phase D (2026-10-13): task `CryptoBot_TraderDaily` (02:20 local) runs `trader/run_daily.cmd`: ledger of demo fills
(myTrades), the day's revenue from equity marks with ledger reconciliation and the USDC drift split off, benchmarks,
report `trader/runtime/reports/YYYY-MM-DD.txt`; Claude task `crypto-trader-daily-report` posts it to the chat at 09:00.
No Telegram. Direction words need ≥ 10 counted days (`daily_revenue.MIN_DAYS_DIRECTION`)
(`docs/specs/features/demo-ledger-d-1013-spec.md`).
Since 2026-10-29 the report also carries block «6. Демо против бумаги» (`trader/parity.py`, measurement only).
- Per executor trade, d = demo ret − paper ret of the same key, split into entry vs the model's 8 bp, fees
  (BNB 0.075% vs 0.10%) and exit-and-rest.
- It also shows coverage (skips, paper exits without a position, exchange stops) and 7/30/all windows.
- First reading: +0.05 pp per trade over 8 days, too early (`docs/specs/features/demo-paper-parity-1029-spec.md`).
W1 (2026-10-28) — the trader must see ALL Binance spot coins (operator decision #2). Until W1, the executor and E7 read only
the bot's 93 coins. Task `CryptoBot_TraderWideScan` runs `trader/run_wide_scan.cmd` every 5 min, limit 10 min, IgnoreNew.
It calls `wide_scan.py step` (flag `WIDE_SCAN_ENABLED`; public GET only, no order). On every closed 15m bar it:
- evaluates every pair of the universe — 508 on 10-28;
- keeps their candles in `runtime/scan/bars/`;
- writes `wide_gen` (the bot's entry rules) and `leader` / `surge` flags, the flags for measurement only;
- runs the paper book `x4_wide` on the `wide_gen` entries;
- appends learning rows to `runtime/learning/wide_candidates.jsonl`.
The executor still trades the bot's 93 coins (operator, 10-28). Readout W-SHADOW no earlier than 2026-12-01: `x4_wide`
vs E7 `x4_floor8` (`docs/specs/features/wide-scan-shadow-w1-1028-spec.md`).
LA (2026-10-28) — exchange announcements as information that comes before the price move.
- Task `CryptoBot_TraderAnnouncements` runs `trader/run_announcements.cmd` every 5 min (limit 5 min) and calls
  `announcements.py step` (flag `ANNOUNCEMENTS_ENABLED`; public read-only GET, no order).
- Sources: Binance CMS catalogs 48 and 161, OKX new listings, Bybit new_crypto. Store: `runtime/announcements/`.
- History since 2023-01 is downloaded: Binance 1 606, OKX 988, Bybit 1 724.
- Labelling passed a control audit: 8% errors on 50 events.
- **The money test is REJECTED on train, 0 of 40; the 2026 test is not opened.**
  - Announcements FOLLOW the move: Binance new-perp coins are +14.7% in the 24 h before the announcement, 51% >= +2.5%.
  - After the announcement they fall.
  - Do not re-test longs on these announcement types (`docs/specs/features/listing-announcements-la-1028-spec.md` §8).
Phase C (2026-10-13): `trader/executor.py` executes the E7 book X4 at `TRADING_SCALE` 0.02 with a
catastrophe stop 3% below the policy stop on the exchange; task `CryptoBot_TraderExecutor` (every 5 min,
IgnoreNew) keeps it running. **C2 ON since 2026-10-20** (`TRADING_ENABLED = True`, `TRADING_MODE = "demo"`, operator): real orders on the DEMO account only; gate C after 7 days (>= 10-27). **PAUSE 2026-10-29..11-03** (operator); **X4 entries resumed 2026-11-03 12:00 UTC** (operator). **X4 entries PAUSED again 2026-11-05 15:25 UTC** after H4 (no edge in the bot's entries); exits are still managed. A kill switch had also tripped on 10-30 09:26: the long-running executor was still on pre-fix code (b72810d) when FC-DEMO bought its spot legs. **After any executor code change, restart the executor process.** Rollback: `TRADING_ENABLED = False`. Control by files in
`trader/runtime/executor/control/` (PAUSE, FLATTEN, RESET_NOTED). C0 smoke and C2 demo need the operator
(`docs/specs/features/demo-execution-c-1013-spec.md`).

XSMOM (2026-10-21, `docs/specs/features/xsmom-daily-money-1021-spec.md`): daily/weekly cross-sectional momentum on the
top-100 liquid spot pairs (2023-03..2025-12, 668 pairs incl. delisted, 24 candidates, money as E1) is **REJECTED on
train, test half never opened**: 0 of 24 admitted; best MF_L14_H7_K5 −0.014 %/day, vs the equal-weight market
+0.016 [−0.114, +0.151] with years −/+/−; pure momentum loses 0.10–0.29 %/day to the market and in 9 of 12 is worse
than ≥ 88% of matched-turnover random portfolios — a train-only observation that looks like 1–4 week reversal. The
first run was invalid (at 10k USDT the market benchmark stopped buying under the 10 USDT minimum); all arms now run
at 1M. Do not re-test this momentum grid; the 2026 window is still unopened for momentum AND reversal.

S1 reversal (2026-10-21, `docs/specs/features/s1-reversal-universe-1021-spec.md`, one spec replacing the S1 draft):
buying the K = 10 WORST pairs over 1/7/14/28 days (16 candidates, pair age >= 60 days) is **REJECTED on train, test
never opened**: 0 of 16; all lose 0.09–0.54 %/day to the equal-weight market and rank 0–1 of 50 matched-turnover random
portfolios. With XSMOM: BOTH extremes of past return lose to random picks (train-only observation, possibly a volatility
effect). Reference on 2023–2025: BTC buy-and-hold +0.158 %/day (+278%) while the equal-weight alt market lost 51% —
hindsight, not a strategy. The 2026 window for ranking by past return is still unopened.

FC funding carry (2026-10-22, `docs/specs/features/carry-funding-money-1021-spec.md`, spot long + perp short, L = 1):
on train (2023-03..2025-12) **passive BTC+ETH carry is the first trader hypothesis with a positive CI**: +0.0111 %/day
[+0.0095, +0.0131], ~4 %/yr, max DD −0.17 %, 0 liquidations, but declining (2025: +0.0067). Selecting pairs by trailing
funding is REJECTED (0 of 8: all worse than passive, liquidations in 7 of 8). **2026 test (opened once 2026-10-22, k = 1):
FC_PASSIVE ACCEPTED — +0.0024 %/day [+0.0015, +0.0038], ~0.9 %/yr, max DD −0.19 %, 0 liquidations; Feb–Apr negative.**
The first trader hypothesis profitable on its test, but small (train ~4 %/yr). Demo funding differs from live, so demo
money is a mechanics check only. **Next step (operator-approved 2026-10-22, `fc-passive-next-1022-spec.md`):**
`trader/fc_shadow.py` runs a paper FC_PASSIVE book on live public data as a step of `run_shadow.cmd` after E7
(`FC_SHADOW_ENABLED`, own log `runtime/fc_shadow/fc_shadow.log`), recomputing `carry.simulate` on [S, today) every
step; started 2026-10-22, S = 2026-10-23; readout FC-SHADOW (`READOUT_FC.json`) gives no verdict before 2027-01-21. **F0 = GO on 2026-10-22** (`_smoke_demo_futures.py --go`,
order/test only, never a position; run by Claude at the operator's request): futures wallet 5 000 USDT, BTCUSDT/ETHUSDT
ISOLATED + leverage 1, one-way; demo taker 0.04% (model 0.05%, kept); demo funding is the flat 0.0001, not live. `experiment_fc.judge` computes the interval at 1 − α.
**FC-DEMO (2026-10-30, operator 10-29 «все»; `fc-demo-execution-1030-spec.md`).** `trader/fc_demo.py` runs
FC_PASSIVE on the demo account: spot BTC+ETH long + USD-M perp short, L = 1 isolated, N = 2 500 per pair.
- Margin stop every cycle; a failed second leg unwinds the first; PAUSE / FLATTEN / kill switch.
- It runs as a step of `run_shadow.cmd`, log `runtime/fc_demo/fc_demo.log`.
- It skips the pre-registered KEEP of FC-SHADOW; the deviation is disclosed. Demo funding is not live funding, so
  demo money checks mechanics only.
- **DEMO MODE LIVE since 2026-10-30 09:26 UTC** (`FC_DEMO_MODE = "demo"`, N = 2 400 per pair):
  - BTC spot +0.030849 against perp −0.0308 at 77 694.8;
  - ETH spot +1.077521 against perp −1.077 at 2 224.98.
- Blockers fixed with tests before the switch:
  - X4 cannot trade FC pairs (`fc_reserved`), because it sells the free balance of a coin;
  - the X4 kill switch excludes the FC spot value;
  - daily revenue books the FC spot leg outside the policy revenue, and both FC legs as `R_fc_pct`;
  - a step lock prevents a double entry.
- **Fifth blocker, found live 2026-11-03 (fixed, c331db2).** From 10-30 to 11-03, X4 reconcile took the FC spot legs
  for orphan balances.
  - Every ~5 min it put a STOP_LOSS on the whole leg at −11 % and cancelled it on the next cycle.
  - It never triggered. Now `reconcile.run(reserved=...)` leaves FC pairs alone.
- **Sixth defect, found 2026-11-18 (fixed).** From day 11-04 the daily revenue booked the FC spot leg as policy revenue.
  - Cause: the FC spot quantity was rebuilt from the decision journals of the last 5 days *from now*, and the 10-30
    `fc_entry` rows fell out of that window. Now `daily_revenue.load_fc_rows` reads every journal.
  - An unsizable FC leg makes the day UNKNOWN (`fc_spot_qty_unknown`), never policy revenue.
  - 30-day policy window on 11-17: −0.211 → −0.022 %/day [−0.035, −0.006]; total −5.05 → −0.52 %.
  - The 105 `reconcile_error` alarms of 11-17 were the demo spot host returning 502, not a mismatch. Those of
    11-15/16 were a local DNS outage.
- **Incident at the first demo step (09:18 UTC).** The demo `fut_order` RESULT has no `avgPrice`, and the code
  read the filled perp as rejected. It unwound the spot legs and left naked shorts.
  - Claude closed both shorts by hand the same minute (reduceOnly).
  - Fix: price comes from `GET /fapi/v1/order`; a failed second leg now checks and closes the real perp position.
  - Realized −1.69 USDT.
- `exchange_client.fut_order` / `fut_get_order` / `fut_positions` exist since then.

Hypotheses of 2026-10-28 (`docs/specs/features/trader-hypotheses-1028-spec.md` §5), all checked on train 2023-03..2025-12
only; the 2026 window was not opened for any of them:
- **Verdict audit 2026-10-30** (`docs/reports/2026-10-30-verdict-audit.md`).
  - Price-only tests used 2023–2025 only, though Binance data goes back to 2017-08 (spot) and 2020-01 (futures and
    funding). That breaks the max-period rule.
  - A daily series of ~828 days cannot detect effects below ~0.11 %/day.
  - **Not shown, NOT refuted:** DIR 1d, DPOS 1d, TM, N8, RV. Their CI reaches +0.06..+0.29 %/day. "Do not re-test"
    does not apply to them; their frozen rules go to the unseen 2019–2022 backward holdout.
  - **Refuted for real:** DIR 4h, DPOS 4h, QB_T0 (vs FC), EX-RL1 A1.
  - **Rejected on other grounds:** XSMOM (random control), SN (liquidations), RB (theoretical ceiling).
- **BH19, backward holdout 2018–2022** (`backward-holdout-bh19-1030-spec.md`): frozen rules, one look, α = 0.01;
  418 spot pairs downloaded, stablecoins and fiat excluded as in the live universe.
  - **FC_PASSIVE CONFIRMED** on 2020-02..2022-12: +0.0247 %/day, 99% CI [+0.0187, +0.0318] (the [+0.0196, +0.0303] quoted until 11-05 was the 95% interval), 0 liquidations, max DD −0.36 %.
    It is now positive on three separate periods, but shrinking: 2022 +0.002, 2026 +0.0024.
    **Not robust to the block length (2026-11-05):** on the 2026 test the 95% CI is [+0.0008, +0.0043] at 20-day
    blocks and [−0.0001, +0.0048] at 60-day blocks (only ~5 blocks). Train and BH19 stay > 0 at any block. The
    acceptance is not revoked automatically; that is the operator's call (`FC_BLOCKS.json`).
  - **DIR_1d, TM, N8, RV NOT confirmed. Their verdict is final: REJECTED, do not re-test.** Each has R > 0 in the
    2019–2021 market, none beats its benchmark:
    - TM vs constant exposure: +0.071 [−0.053, +0.181];
    - N8 vs equal weight: −0.083;
    - RV vs 50/50: +0.019, and it is below the random p95;
    - DIR_1d top decile: −0.082 [−0.429, +0.270], AUC 0.538.
- **LQ, buying spot after a long-liquidation flush (OI 1h −5/−10% and price 1h −3/−6%, hold 4/24 h): REJECTED on train,
  0 of 8** (`liquidation-flush-lq-1030-spec.md`; 351 perps, 2023-03..2025-12).
  - No candidate beats the same price drop without the OI flush, so the OI drop adds no information.
  - The best mean trades, +1.04 / +2.18 %, have a lower bound > 0, but 72–74 % of their sum comes from 5 crash days.
  - In a 10-slot book they make −0.09..+0.015 %/day, max DD down to −74 %.
  - Run 1 used the mean of daily means instead of the mean trade; disclosed. Do not re-test.
- **CAP, buying an equal-weight top-100 spot basket after a market-wide crash: REJECTED by the pre-registration, 0 of 8**
  (`capitulation-basket-cap-1104-spec.md`). Decision window 2018–2022, where 2018–19 is nearly empty (< 50 USDT pairs);
  PBO 0.27. 2022 is negative for most candidates.
  - **Not shown, NOT refuted: CAP_W4_X50_H24** (half the market −10 % in 4 h, hold 24 h).
    - +3.57 % per event [−0.28, +7.21], n = 50; random p95 1.45; book +0.10 %/day, DD −28 %.
    - Exploratory 2023–25: +5.65 [+0.61, +14.11], n = 17.
    - Only this frozen rule may be re-tested, by operator decision.
    - **2026 single look (operator 11-04): TOO_FEW.** Only 2 events: 01-19 +1.20 %, 02-06 +16.26 %.
    - **CAP-SHADOW live since 2026-11-04** (`cap-shadow-1104-spec.md`, `trader/cap_shadow.py`, flag `CAP_SHADOW_ENABLED`).
      It is a paper step of `run_shadow.cmd` on the W1 scanner candles. KEEP / REJECT at ≥ 15 events; review on 2027-11-04.
- **FC accounting fix (2026-12-15, `fc-accounting-fix-1215-spec.md`), operator-approved after GPT's P0 audit.**
  - The FC-SHADOW interval was biased up: the bootstrap was not circular, so the first day (the whole entry cost) was
    underweighted, and the exit cost was in neither the series nor the criterion. It could have given a false KEEP.
  - Now `daily_revenue.aggregate_net` subtracts entry and exit once from every draw. The thresholds are unchanged; the old
    numbers stay as `agg_legacy`. Payments use the exchange mark at their own minute; the perp fee is reserved.
  - Shadow, 53 days: +0.0020 [+0.0007, +0.0067] -> **+0.0003 [-0.0015, +0.0023]**. 2026 test: +0.0024 ->
    **+0.0019 [+0.0008, +0.0030]**, zero inside at 30- and 60-day blocks. Train and BH19 stay > 0 at every block.
  - FC-DEMO: a failed funding read no longer loses payments (a cursor per pair), one price snapshot per mark,
    `fc_demo.py reconcile` (read-only) compares the book with the exchange.
- **SIG-01, double Impulse Speed of both bots (2026-12-15, `sig01-double-impulse-shadow-1215-spec.md`): forward SHADOW.**
  - Signal: both bots log an `impulse_speed` entry on one coin within 60 min. The pair was picked after 41 variants.
  - History 04..12-09, n = 318: sustained 4 h rise 37.4% vs 27.3% for five matched coins, +10.1 pp [+5.7, +14.0].
    Money is not shown: +32.5 bp net [-17, +74]; 24 h shows nothing.
  - `trader/sig01.py` is the last step of `run_shadow.cmd` (flag `SIG01_SHADOW_ENABLED`). It only reads both bots'
    journals; no key, no order. Ledger with a hash chain in `runtime/sig01/`.
  - Outcomes stay blind until 200 resolved signals. Looks at 200 / 400 / 800, z 3.96 / 2.80 / 1.98; futility at 400.
  - About 0.9 eligible signals a day since 12-03, so 400 take ~15 months. Review 2027-12-15.
- **FC-W, passive carry on the N = 4/6/10 most liquid pairs: REJECTED on train, 0 of 3** (`fc-wide-carry-fcw-1104-spec.md`).
  - Every alt beyond BTC/ETH lowers R and adds squeezes. N10 vs FC_PASSIVE: −0.0069 [−0.0130, −0.0021], 1–2 liquidations.
  - The holdout was not opened. Keep FC on BTC+ETH.
- **PX, market-neutral pairs (long spot of the cheap leg / short perp of the rich one): REJECTED on train, 0 of 4**
  (`pairs-trading-px-1104-spec.md`; PBO 0.61).
  - R is −0.004..−0.023 %/day, below random pairs, with 1–4 liquidations in every candidate.
  - By price alone the mean trade is ≈ 0 or negative before costs. Converged pairs make +3.4..+7.1 %, but time and stop
    exits lose as much. Costs are −0.31 %, funding +0.1 %.
  - The holdout was not opened.
- **OB, futures order-book depth imbalance (public `bookDepth` archive, 30 perps 2023–2025): step 1 STOP, 0 of 10**
  (`orderbook-depth-ob-1105-spec.md`). Data: hourly summaries in `trader/runtime/bookdepth/` (`trader/bookdepth.py`).
  - No imbalance feature has a positive IC.
  - The reverse sign shows at 24 h (imb_5 −0.032 [−0.053, −0.006]), but it was not pre-registered. Its top-bottom
    quintile is at most −0.15 %, below the 0.36 % round trip.
  - The ±0.2 % level exists only from 2026-01-15. Do not re-test.
- **Cost calibration on the MAIN market (2026-11-05, measurement, `cost-calibration-mainnet-1105-spec.md`).**
  The recorder book (live, 10-10..11-04, 510 pairs) gives this cost per side for a 1 000 USDT market order, as the
  median of pair medians:
  - BTC/ETH 0.01 bp;
  - ranks 3–20: 0.6 bp;
  - ranks 21–100: 3.3 bp;
  - ranks 101+: 11.4 bp (24 bp at 5 000 USDT).
  The model's flat 8 bp is a B3/B4 mix. It overcharges BTC/ETH by ~8 bp and undercharges the tail. Demo book
  medians equal live ones within 0.3 bp. No verdict changes sign: X4 −0.009 pp per trade, FC_PASSIVE 2026
  +0.0026 vs +0.0024, CAP_W4_X50_H24 −0.09 pp per event. A per-bucket `fill_model` is an operator decision. Results
  sized above 1 000 USDT per position are not valid without a size term.
- **Protocol fixes after the external review (2026-11-05, `protocol-fixes-1105-spec.md`).** Changes:
  - Results carry `provenance` (git state, events digest, grid digest).
  - The E1 replay flags trades cut by the grid end (`censored`, `n_censored`): the grid stops at the last full
    UTC day, so results near the data edge depend on the run date.
  - `daily_revenue.aggregate` reports `ci_level` / `ci_method`. It uses a normal bound with a block-bootstrap SE
    when fewer than 20 draws lie beyond a bound, gives no interval below 10 days, and takes `block` (>= 20 for
    carry).
  - PBO counts a tie as half and vetoes only with >= 6 distinct candidates (`pbo.applicable`).
  - CAP also writes a marked book.
  - Every held-out look is listed in `docs/audit/alpha_ledger.json`. There are 17; only FC_PASSIVE survives 0.05/17.
  The H3 test half rerun (-0.157 vs -0.2485 %/day recorded) is only partly explained by the grid edge, and the rest
  is unknown.
- **H4, the X4 book on the bot's entries (2026-11-05, `bot-beta-h4-1105-spec.md`): NO SKILL, and the loss is not beta.**
  - Beta regression: R_d = a + b_alt * ALT + b_btc * BTC, Mar–Jun: a = −0.32 %/day [−0.59, −0.02], b_alt +0.95.
    a is net of ~0.3 %/day costs against a cost-free index, so it cannot tell no skill from anti-skill. The first
    "anti-skill" wording was withdrawn after the second review.
  - Control RC3, pre-registered (same coin and time of day, entry 1–7 days after the signal, 50 seeds), main window
    Mar–Jun: the bot ranks 40 of 50, gross per trade −0.186 vs −0.186. Verdict: no skill.
  - Two earlier controls looked ahead and were withdrawn: RC (same day) and RC2 (±7 days).
  - Reference Jul–Oct, a window used many times: the bot ranks 1 of 50 (gross +0.20 vs +0.49 entering later). This
    is an observation only.
  - Close "trade the bot's signals": the entries have no edge to pay their costs. X4 demo entries are PAUSED since
    2026-11-05 15:25 UTC (`runtime/executor/control/PAUSE`); exits are still managed.
- **H1 step 0, shorting after perp-listing announcements (2026-11-05, `la-short-feasibility-1105-spec.md`): all three types OUT.**
  No returns were computed: the test only asks whether a Binance USD-M perp was trading at t_pub. The pre-registered
  bound is 30% of events unshortable.
  - BN_PERP_NEW: 0 of 106 live; the perp starts a median 5.2 h later.
  - OKX_PERP_NEW: 41% unavailable.
  - BYBIT_PERP_NEW: 49% unavailable.
  A narrow version (only events with a live Binance perp, 133 of 248) would be a new hypothesis for the unopened 2026
  window only; that is the operator's call.
- **H1 step 1-train, the narrow version (2026-11-05): STOP, 0 of 6.** It shorts only OKX/BYBIT perp-listing events
  whose coin already had a live Binance perp (133 train events; funding and liquidation counted).
  - Mean short trades: OKX 4 h −2.39 [−6.71, +2.79], 24 h −3.65, with 2 liquidations; BYBIT −0.76..+0.60. None beats
    its control.
  - Whether the post-announcement fall came from coins without a Binance perp: it holds on OKX only (12 events), not on
    Bybit (sign check, `fourth-review-1105-spec.md`).
  - 2026 has 20 + 2 such events, so a look has 1–8% power and the window stays closed. The announcement-short line is
    closed.
- **Hype-short family H-A / H-B (2026-11-05, `hype-short-family-1105-spec.md`): exploration 2023–25 shows nothing worth the decisive window.**
  - H-A shorts the top-10 past-return perps against an equal-weight perp long. L=1: -0.010 %/day; L=7: -0.019. Random-name shorts give the same median, −0.010.
  - H-B shorts the 2–60 day new-perp cohort against a BTC hedge: +0.084 [-0.042, +0.212]. That is above random p95, but mostly from 2025, and the worst month is −29.6%, which breaks its own −25% bound.
  - Decisive power 2020–22: H-A MDE 0.07–0.10 against an estimate ≤ 0; H-B power ~20%.
  - The 2020–22 window is NOT opened; that is the operator's call.
- **Fourth review (2026-11-05, `fourth-review-1105-spec.md`).** Corrections and checks:
  - RC3 says nothing for or against shorting leaders: random +0.49 per trade is market drift (alts +0.503 %/day).
  - Funding by leg, checked on the book and independently: pumped coins had NEGATIVE funding (next-day leaders −0.061..−0.088
    %/day, universe −0.004), so shorts pay it.
  - H-B vs its random cohort control, day by day: +0.048 [−0.050, +0.148], sd 1.80. Power is 6% at 180 days and 7% at 309;
    80% needs ~9 100 days. H-B stays not shown and cannot be proven in a useful time.
  - `provenance.require_clean` refuses a run on uncommitted trader code.
  - Frozen forward rules, computed once from the archive, no live recorder: HB-F (not before 2027-05-05), HC-F (not before
    2027-11-05). H-E is dropped. H-D still needs a mainnet read-only key.
- **G1 / G2 / G3b, stage 0 on bars already on disk (2026-11-05, exploration 2023-25, `funding-premium-g1g2-1105-spec.md`).**
  - G1, funding harvest around the event: STOP. Causal row after costs: −0.036 [−0.126, +0.064] at 0.10%, −0.026 [−0.204, +0.153] at 0.30%. Even the look-ahead upper bound has lower bound < 0. Price takes 58–84% of the rate; trade sd 2.3–2.8%.
  - G2, premium convergence: first run invalid (PEPE tick rounding, mismatched pairs like STRAX, RAY). G2-v2 causal 15m: −0.153 [−0.746, +0.618], ~75 signals a year. The zero-latency ceiling +1.62 is carried by single events (2025-10-10); below a 3% premium +0.30 at zero latency.
  - G3b, FC at L = 2: +0.0008 [−0.0007, +0.0021] over L = 1 on train, margin stops 11 vs 5.
  - G3a (COIN-M) and the 1m G2 refinement wait for a download decision. G4 needs a mainnet read-only key.
- **G3a, COIN-M carry on BTC+ETH (2026-11-05, train 2023-03..2025-12, `coinm-carry-g3a-1105-spec.md`): passes its pre-registered criterion.**
  - R +0.0216 %/day [+0.0172, +0.0287] vs FC_PASSIVE +0.0111; paired +0.0105 [+0.0080, +0.0148], 3 of 3 years, also at 60-day blocks. No margin stops.
  - The gain is mechanical: COIN-M and USD-M rates are nearly equal (BTC −0.0007 [−0.0022, +0.0010]), and notional = capital instead of half.
  - New risk: the position is effectively USD, not USDT. Basis reached +0.74% in the USDC crisis (2023-03), worst day −0.565%, max DD −1.3% (FC −0.17%); Sharpe 8.1 vs 11.2.
  - Next by the rule: one 2026 look, the operator's call. Its power is ~10% (~181 days of archive funding). Expect ~1.8 %/yr at 2026 rates, not 7.9. The demo account's COIN-M access is unverified.
  - **2026 look (operator 2026-11-18, once, window 2026-01..06 = the funding archive on disk, k = 1): gain NOT SHOWN.** COIN-M +0.0010 %/day [−0.0027, +0.0098] vs FC_PASSIVE +0.0002 [−0.0012, +0.0027] on the same 181 days; paired +0.0008 [−0.0021, +0.0077], 3 of 6 months positive. No thin margin, DD −0.47%.
  - On half a year the entry/exit costs (0.62% of capital) nearly match the funding (0.95%). COIN-M rates were ABOVE USD-M in 2026 (BTC +0.0035 [+0.0008, +0.0062]), so this is too few days, not a refutation. No second look at history; a further check would only be a forward shadow book (operator's call). Result `docs/audit/results/G3A_TEST.json`.
- **E4, scale-out on X4 (2026-11-18, `e4-scale-out-1118-spec.md`): STOP on train, test not opened.** Half off at +8/15/25%, runner on the X4 trail, 926 X4 trades 03..06. Paired vs X4 +0.044 [−0.019, +0.121] (117 changed) / +0.046 [+0.003, +0.083] (42 changed, below the 100 required) / +0.030 [−0.003, +0.066] (12). The book stays at about −0.37 %/day vs X4 −0.42: it trims the loss, creates no profit.
- **H1, BNB fee on demo (2026-11-18): verified.** 122 demo fills paid the fee in BNB since 10-26, median 0.0749% vs 0.100% in USDT.
- **TF-ENS, Donchian trend ensemble on the top-20 spot pairs (2026-11-18, `tf-ensemble-tfens-1118-spec.md`): STOP on train 2024-25, test not opened.** R +0.0099 [−0.0204, +0.0427] / +0.0085 %/day; below random-timing p95 (0.012–0.013), paired vs always-in −0.007 / −0.004, 2024 negative. Timing cuts drawdown (−8.6% vs −19.1%) but adds no return; mean exposure ~10% (spot, no borrowing). Rule from the published description (Zarattini et al. 2025, details from the CXO summary only).
- **Not runnable now (2026-11-18):** F3 (needs >= 30 days of C2 fills; X4 entries paused since 11-05), F4 (E7 books both losing), E6/H7 sizing (needs a positive policy), E1b (no concrete rule). Recorded in `already_tried_trader.jsonl`.
- **N2, quoting a USDC perp at zero maker with a taker hedge on the USDT perp (2026-11-06, `n2-1106-spec.md`): REJECTED by the pilot stop.** 3 days of mainnet tape, 3 pairs (BTC, ETH, SOL), strictly-through fills.
  - All 8 latency × width cells earn −6.2..−7.0 bp per fill, every pair negative; stop cell (θ = 3 bp, 250/250 ms) −6.31.
  - The quote sits 6–8 bp from fair, but only 0–1 bp is captured at the fill, and the hedge costs 5 bp more. 88–99% of fills follow a > 2 bp move of the USDT perp in the previous second.
  - No exploration or forward run, no download above 2 GB. A maker hedge or sub-250 ms reaction would be a new hypothesis.
- **N3 stage 1, variance ratio of top-20 USDT perps (2026-11-06, `n3-1106-spec.md`): not testable at the preset δ; not refuted.** Exploration 2023–25: VR − 1 is −0.046 [−0.078, −0.020] at 1 h to −0.119 [−0.189, −0.054] at 24 h, weakening each year, far from a random-sign control (≈ 0).
  - Power at δ = 0.02, α = 0.01 needs 151–822 months; the 2020–22 window has 30. By the design it stays closed, and the grid book (stage 2) is not run.
  - A larger δ would be the operator's decision, since the agent has seen the effect.
- **N1-A/B/C, USDC perps (2026-11-06, `n1-1106-spec.md`), descriptive.** USDC − USDT funding %/day: pool +0.0027 [−0.0005, +0.0051], BTC +0.0001 [−0.0017, +0.0018], ETH −0.0019 [−0.0042, −0.00004]; moving carry is not forbidden. 15 coins pass the 20 M USDC/day bar. USDC/USDT median deviation 3 bp, max 950 bp (2023-03).
- **N1-D, carry with the coin as USD-M collateral, G3b (2026-11-06, `n1d-1106-spec.md`), history only: its criterion passes, but 71% of the gain is the price rise.** Costs equal to FC_PASSIVE.
  - G3b-USDT: R +0.0415 %/day, paired vs FC +0.0304 [+0.0220, +0.0435]; G3b-USDC (from 2024-02): +0.0321, paired +0.0213 [+0.0154, +0.0311]. No auto-exchange, margin room ≥ 24×.
  - The hedge by coin count grows the notional and the funding with price (BTC ×3.82 in the window). With the notional fixed at Q·P₀ the same engine gives R +0.0198, paired **+0.0087 [+0.0067, +0.0124]**: only this part is mechanical. The rest will not repeat on a flat or falling market.
  - Forward at δ = 0.003 needs 25 731 days: not testable. Multi-Assets on the demo would change the margin mode of FC-DEMO: operator's decision.
- **N5, BVOL against realized volatility (2026-11-06, `n5-1106-spec.md`), descriptive, 2023-06..2025-12: the stop did not fire, which is not a return estimate.** IV − RV: BTC +6.72 vol points (SE 1.46), ETH +3.32 (SE 1.81); round trip ~1.7 points. ETH is within noise, and in 2025 it is below the cost.
  - Worst windows −20 and −32 points. The spread is known for 2023-05..10 only; no option fee, margin or liquidation is modelled, and the index starts after the 2022 crash. Options trading is a separate operator decision.
- **N4, G1 funding harvest and G2 premium convergence (2026-11-06, `n4-1106-spec.md`), exploration 2023–25: not testable at the preset δ; the 2020–22 window stays closed and no α is spent.**
  - G1, taker, c = 0.10%: −4.78 bp [−14.43, +4.78], n = 7 912; c = 0.30%: −0.15 [−23.86, +23.30], n = 2 218. Price takes 72–81% of the rate, costs the rest. Forecast sign match 91%. Needs n_eff 126 481 and 221 944 against 17 211 and 2 229 available.
  - G2, USDT: −30.76 bp [−83.00, +84.08], n = 614, median −36.9, 9% positive; needs 32 584 against ≤ 4 075. The upper bound rests on the 2025-10-10 wicks. On USDC: 55 trades, no decisive window exists.
  - Formula: the Binance page divides the whole rate by 8/N, which differs from the design for intervals other than 8 h; the page is used.
  - Reference only, no interval: a maker entry on G1 gives +1.3 and +20.2 bp. Testing it needs its own spec.
- **FC-STK, WBETH instead of spot ETH in FC_PASSIVE (2026-11-18, `fc-stk-staking-leg-1110-spec.md`), train 2024–2025: STOP on the drawdown criterion.**
  - Paired vs FC_PASSIVE +0.0017 %/day (≈ +0.6 %/yr), block 20 [+0.0006, +0.0029], block 60 [+0.0012, +0.0021], both years positive; 97% explained by the WBETH/ETH rate growth.
  - Max drawdown −0.750% vs −0.244% (the rule allowed 0.10 pp deeper): all of it is 2025-10-10, the WBETH depeg on Binance (close ratio 1.078 → 1.045 → 1.071). Intraday low reached −89.5% against ETH that day.
  - The bound is not relaxed. Accepting the depeg tail for +0.6 %/yr is the operator's call and would be a new pre-registration.
- **TM: BTC/ETH spot timing (trend, vol-managed, funding overheat) is REJECTED, 0 of 20.** None beats a circular-shift
  random timing of the same schedule, none beats buy-and-hold. Best vs constant exposure: T_sma_56 +0.027 [−0.039, +0.093]
  (`btc-eth-timing-tm-1028-spec.md`).
- **FS: FC carry switched on by funding is REJECTED, 0 of 9.** Every candidate is worse than always-on FC_PASSIVE; keep the
  carry on (`fc-switch-n4-1028-spec.md`).
- **N7: seasonality is REJECTED.** No hour or weekday survives a 74-window correction, and a 2026 test would have 3–7% power
  (`seasonality-n7-1028-spec.md`).
- **N8, low-volatility alts: REJECTED on its single 2026 look** (operator-approved, k = 1). R −0.065 [−0.261, +0.088];
  vs equal weight −0.037 (`lowvol-alts-n8-1028-spec.md`).
- **MD, multi-day spot holds (2–10 days): REJECTED on train in both rows** (`multiday-spot-md-1028-spec.md`).
  - Bot entries on the X4 book: 0 of 9, all R < 0. Best is the 8% trail held 10 days, −0.071 %/day against X4 −0.328.
  - Breakout / dip / volume events on the top-100 spot universe: 0 of 9, all worse than equal weight, PBO 0.97.
- **RV, BTC↔ETH rotation: REJECTED on its single 2026 look** (operator-approved 10-29, k = 1). It was admitted on train on the
  edge (1 of 6). On 2026 RV_mom_56 gives R +0.0066 [−0.318, +0.294] and +0.009 [−0.062, +0.083] vs 50/50; it is below the p95
  of random rotations (+0.063) (`btc-eth-rotation-rv-1028-spec.md` §7).
- Shorts and futures, allowed by the operator on 10-29 once spot was checked:
  - **QB, BTC/ETH quarterly basis: REJECTED.** On train it makes ~2.2 %/yr with CI > 0, but stops on PBO.
    The single 2026 look at QB_T0 gives +0.0004 %/day [−0.0039, +0.0046], below FC_PASSIVE (`quarterly-basis-qb-1029-spec.md`).
  - **N6 / SN, shorting new Binance perps after launch (L = 1, 1–30 days): REJECTED on train, 0 of 8, PBO 0.61.**
    - The median trade is +3..+17%, but 1–18% of new perps double within the hold and wipe out the margin.
    - The CI lower bound of R is < 0 for every candidate, and the short pays funding.
    - Do not re-test (`short-new-perps-n6-1029-spec.md`).
- **DIR, supervised direction forecast at 4h / 1d: REJECTED on train** (10-29, after the RL/analogues report found 15m/1h
  cannot pay fees).
  - CatBoost on 17 causal price / volume / BTC / market features, purged walk-forward, top-decile long on spot at 36 bp.
  - OOS AUC is 0.517 (4h) and 0.529 (1d), CI above 0.5, but accuracy barely beats "always down".
  - The selected longs rise only 49% / 48% of the time against the 61% / 55% needed. Net −0.195 % per 4h period, −0.257 %/day.
  - Not better than the universe; 2024–2025 negative (`direction-forecast-dir-1029-spec.md`).
- **DPOS, DIR plus derivatives positioning: REJECTED on train** (10-29).
  - Data: the public data.binance.vision USD-M metrics archive — 5-min OI, long/short, taker ratio — plus funding.
    361 perps, 2023–2025, stored in `trader/runtime/metrics_um/`.
  - The archive equals the live REST exactly (PIT-2b, 57 600 rows): archive time T is REST time T + 5 min, and REST
    ratios have 4 decimals.
  - Adding 10 positioning features lowers the 4h AUC: −0.0056 [−0.0094, −0.0015]. On 1d the change is
    −0.0035 [−0.015, +0.008].
  - The top decile still loses after costs. Do not re-test the 4h part; 1d is only "not shown" (verdict audit 10-30)
    (`dir-positioning-dpos-1029-spec.md`).
- **EX-RL1, entry execution (limit at the bid vs market), phase 0 on the aggTrades tape: not a profitability tool.**
  - The simulator is calibrated on 78 demo fills (median 9.5 bp). 1 964 X4 trades were replayed.
  - A limit with a market chase after 2 min loses 3.7 bp [−5.0, −2.7] per trade.
  - A 15-min limit without a chase gains +22.9 bp, but +21.8 of it comes from skipping 36% of a losing book. A random
    skip of the same share gives +18.4 (p95 +28.7), so the selection is no better than random. The price itself is
    worth only ~1–2 bp.
  - No phase 1, and no learned execution bandit (`execution-bandit-exrl1-1029-spec.md`).
- **RB, rebalancing BTC / ETH / USDT to fixed weights vs holding them: REJECTED on train, 0 of 6, PBO 0.57.**
  - Best: BTC/ETH weekly +0.0033 [−0.0241, +0.0392] %/day.
  - BTC/USDT is worse than holding by −0.02 %/day (`rebalancing-rb-1029-spec.md`).

### ML promotion at matched admission — SHADOW (2026-10-09)

The promotion gate kept the 10-01 ML model **7 nights running** (10-02..10-08), "clearly worse on
precision at the live floor". Each candidate was a logistic model with the SAME AUC (10-08: 0.655 vs
0.654) whose scores sit higher, so the fixed floor 0.15 admitted ~84% of rows instead of ~66%.
Offline on the trainer's test split (891 rows, 08-26..10-08): at an equal admitted share the
candidate is neither better nor worse (precision −0.5 pp [−2.3, +1.2], winner-day rows −1.6 pp
[−6.8, +3.3]). The freeze is a floor artifact and cost nothing measurable this week. A floor
chosen on the first half held the share on the second half within 2 pp. Recall and winner reach
there were −5 pp, intervals reaching −13 pp, hence SHADOW. Now every night the gate gives the
candidate its own `admission_floor` (the score at the incumbent's admitted share, bull/other
days), logs the matched decision, and logs how yesterday's candidate at its stored floor did on
rows newer than its holdout. Every candidate is now saved to `ml_signal_model.candidate.json`.
`ML_PROMOTION_MATCHED_ADMISSION_ENABLED = False`. True switches BOTH halves: the gate decides at
matched admission, and the bot's ML gate reads the model's `admission_floor` (ahead of
`ML_FLOOR_CALIBRATION_ENABLED`). Readout ML-ADMISSION-MATCH is due 2026-10-30. Promoting the
logistic at 0.15 instead (+5.8 pp winner rows, −3.8 pp precision) would loosen the gate, which is
an operator choice and not part of this change. Maximum-period walk-forward (5 939 rows, 03-24..10-08):
with a sensible anchor matched = fixed on the goal (27/41 winner-days both); anchored on a one-week model
the chain froze an 11% share and reached 10/42 vs 27/42 -- matching freezes the incumbent's operating
point, so the readout flags ANOMALY if that share leaves [0.50, 0.85]. Spec:
`docs/specs/features/ml-admission-match-1009-spec.md`.

### Volatility-forecast trail (σ̂ instead of ATR) — REFUTED (2026-10-05)

Baseline re-measured first: NS v2 0.122 (30d, n=122) / 0.100 (240d, n=558); coverage
0.73–0.81, **capture 0.22–0.25 is the weak factor**. Hypothesis: replace ATR in the trail
buffer by a HAR forecast of next-hour volatility (fit before 2026-03-01, width matched).
On 15m bars σ̂ predicts next-hour log volatility no better than ATR (OOS R² 0.330 vs
0.328; 4h 0.562 vs 0.546). Replay of 4 313 trades since 03-01 (exit_validator engine):
rocket-days −0.04 pp [−0.36, +0.25], all −0.044 pp [−0.082, −0.006], months agree 38% —
not accepted. Do not re-test σ̂/HAR/GARCH buffers on 15m data. Spec:
`docs/specs/features/sigma-trail-1005-spec.md`.

### correlation_guard: swap / confirmed cluster / prune choice — REFUTED (2026-11-26)

Trigger SEI 11-26: blocked at 00:32 because ENS took the cluster slot a minute earlier. At 10:01 the
prune of a 6-member cluster cut SEI at +1.89%; the exit message read "ATR-трейл пробит".
Pre-registered (commit de6ccb8), 07-07..11-23, 351 winner-days, 2 773 blocked bars. Cluster
reconstruction valid (92% reach the cap, 79% logged names match).
- **H1 swap** (the blocked candidate replaces the member furthest below entry if stronger on the day):
  goal −0.13 / −0.92 pp, refuted. Post-hoc (the replay holds 3× the bot's real hold, so the cascade
  was inflated): at best +0.78 [0.00, +1.87] from **3 of 351** days, and it cuts 3–5 winner-day legs.
- **H2 confirmed cluster** (admit a 3rd member when all members are ≥ +1%): reaches 0 winner-days. In
  the live cap-3 window it would keep 11 relaxed trades at −1.40% vs −0.77% dropped. Refuted.
- **H3 prune**: removing it loses ~1 pp per pruned leg (per trade −0.017 [−0.026, −0.007]); pruning
  the lowest-P&L leg changes nothing measurable. Prune kept.

The early winners the guard blocks look like the rest at the block. Do not re-test swap,
confirmed-cluster or prune-choice variants on price state.

Defects found here:
- **FIXED 11-26 (`forced-exit-label-1126-spec.md`, flag `FORCED_EXIT_LABEL_ENABLED`).** Prune and
  rotation exits were labelled "ATR-трейл пробит". Now `forced_exit.mark` records the real reason when
  the stop is raised; the SELL message, the `exit` event, EX1 (`corr_prune` / `rotation`) and
  `incident_analyst` use it. `rl_bootstrap` no longer scores these exits as "price moved against".
- **FIXED 11-26.** `CORR_GUARD_THRESHOLD_BULL` was dead: `get_bull_bear_flags` now reads
  `config._bull_day_active`. BULL is set to 0.65, the value that has always applied live, so the guard
  is unchanged; 0.60 would need a test. `_BEAR` has no source (the bot has no bear-day signal).
- Open: entry counts direct neighbours, while prune counts single-linkage clusters.
- Live only after a bot restart.

Spec: `docs/specs/features/corr-guard-swap-1126-spec.md`.

### correlation_guard cluster cap 2 → 3 — ROLLED BACK to 2 (2026-11-18)

Live 2026-10-16..11-18, operator-approved after the compromise test below. The cap
of 3 applied to entry AND prune; pruning was not in the backtest. Events (no
decision reads them):
- `corr_cap_relaxed`: a candidate the old cap would have blocked;
- `corr_prune`: an enforced prune.

**Readout `CORR-CAP3`, final 2026-11-17: ROLLBACK_SUGGESTED.** 21 days, 346 trades,
91 relaxed. It gained 0 of 37 winner-days. Per trade −0.117 pp [−0.281, +0.028].
Relaxed trades averaged −0.93% against −0.49% for the rest. Max drawdown −208 vs
−124, worst day −51.5 vs −23.4.

**Operator rolled back 2026-11-18:** `CORR_MAX_PER_CLUSTER = 2` (entry and prune),
live since a restart after 2026-11-22 20:49 UTC: that is the last `corr_cap_relaxed` event, none since (checked 2026-12-09 on `bot_events.jsonl`). A `rolled_back` decision supersedes `d-2026-10-16T133755Z-cap3`.
With cap 2 the prune again closes the weakest position of a cluster of 3 or more;
positions above the profit protect are never pruned. Do not re-test cap 3 on these
days. Spec: `docs/specs/features/corr-cap3-live-1016-spec.md`.

### correlation_guard re-judged by the goal — a trade-off, operator's call (2026-10-16)

Trigger: INJ 10-15. The guard blocked three early candidates (16% / 60% / 78%
into a +32.5% move), and the bot entered at 95%. Over the enforcement period
(07-07 .. 10-16, 293 winner-days), removing the guard gives:
- **+2.77 to +2.95 pp** of early winner-days (CI lower bound > +1.1), with the
  downstream p measured at 0.79–0.85;
- an unchanged mean trade (−0.003 pp [−0.089, +0.078]);
- clustered losing days: worst day −94.8% → −113.7% and max drawdown +30%
  (exploratory; the pre-registered tail test conditioned on the wrong days).

Validator defect: `validate_gate_off` reported p = 1.0 because blocks from the
portfolio limit (which runs after the guard) have no stage and fall out of the
population. Spec: `docs/specs/features/corr-guard-goal-1016-spec.md`.

Compromises (pre-registered, `corr-guard-compromise-1016-spec.md`):
- **cluster cap 3:** +1.08 pp [+0.27, +2.43], trades non-inferior, drawdown
  +9.9%. Supported, but marginal against the 10% bound.
- **pre-crossing exemption:** refuted. The drawdown is +25%: the candidates
  the guard blocks on shock days are exactly the early ones.

### 5m scanning, stage 1 — SHIFT15 advances, NATIVE5 inconclusive (2026-12-09)

Do the live 15m entry rules fire before a winner-day's +2.5% crossing on more
days if scanned on 5m data? Raw rule fires, no gates; 93 coins, 977 winner-days
(2025-12-20 .. 2026-12-08), crossing recomputed on 5m. The bot today (BASE15,
last closed 15m bar — checked in `monitor.py`) is early on 50.67%.

| arm | early coverage | Δ pp [97.5%] | load | precision | verdict |
|---|---|---|---|---|---|
| SHIFT15 (15m bars on all three 5m phases) | 61.41% | +10.75 [+8.60, +12.90] | ×1.44 | ×0.94 | advance to stage 2 |
| NATIVE5 (rules on 5m bars) | 72.98% | +22.31 [+18.63, +26.10] | ×1.83 | ×0.87 | inconclusive (load) |

SHIFT15's gain is days the base grid misses entirely (105 vs 0); where both
fire, it is only 5 min sooner. Load was compared as a point ratio, not
bootstrapped as the spec said — disclosed. Not a behaviour change: stage 2
(replay through the gates and the goal validator) decides whether the bot would
actually enter earlier. Spec `docs/specs/features/scan-5m-detection-1119-spec.md`,
script `files/_backtest_scan_5m.py`.

### RSI-divergence hold on fresh data — not corroborated (2026-12-09)

The WEAK-HOLD rule (hold an RSI-divergence exit at ≥ +0.5% on the trail) on
trades after 2026-10-06, unseen by its selection and test: rocket-days +0.077 pp
[−0.029, +0.321] (n 59), all trades −0.069 [−0.109, −0.027] (n 987) → reject.
Descriptively, on winner-days 21% of trades end on this exit and holding them
goes +3.02% → +5.29%, but on ordinary days the same hold costs money. The live
readout WEAK-HOLD-SHADOW has 3 of 40 changed rocket-day trades after 47 days
(~580 days to conclude); it is not loosened. Spec
`docs/specs/features/weak-exits-fresh-1209-spec.md`.

### Rotation when the portfolio is full — REFUTED; ML rotation threshold is stale (2026-11-19)

This came from the gpt_crypto_bot design audit
(`docs/reports/2026-11-19-gpt-bot-experiment-design-audit.md`). The audit found
six recurring design defects there: worse-rate gates on positive-skew policies,
fixed short horizons, underpowered portfolio gates, a label containing the
baseline, absolute thresholds, and selection on the test set.

**Rotation does not move the goal here.** Over 599 winner-days, evicting the
weakest leg for portfolio-blocked candidates gained **0 days**, in both arms.
- The ceiling is 2 days: only 3 winner-days ever had a blocked candidate before
  the crossing. The portfolio limit is not a cause of late entry in this bot.
- Per trade the change is neutral.

**ML-gated rotation is inert.** Its threshold `ROTATION_ML_PROBA_MIN = 0.62`
predates the 2026-09-07 ML scale change, so only 0–2% of blocked candidates
reach it. The config is unchanged. Spec:
`docs/specs/features/rotation-goal-1119-spec.md`.

### ML gate on the GOAL model — ON since 2026-12-03 (operator)

Readout `ML-GOAL-SHADOW` was final **KEEP** on 2026-11-23: early winner-days +5.25 pp
[+1.77, +8.81] on 67 days, 0 lost; per trade +0.201 pp [−0.02, +0.452]. Its admission was
matched per week after the fact. An exploratory rerun with a **causal** floor (previous 7
days at the old rule's share) gave the same goal gain (+5.18 [+1.82, +8.97]) and per
trade +0.201 [−0.038, +0.440], at 0.97× the old volume. But the daily volume ratio swings
0.34×..3.26×, because the nightly model moves the score scale.

`files/ml_goal_gate.py`:
- the nightly shadow run writes `files/ml_goal_gate_floor.json`;
- with `ML_GOAL_GATE_ENABLED` the ML hard block passes iff `goal_score >= floor`;
- with no score or no floor younger than 36 h, the old rule decides (`ml_fallback`);
- a goal block has reason code `ml_goal_gate`;
- `ml_goal_shadow` events keep `live_pass` as the OLD rule's decision and add `goal_floor`,
  `gate_source`, `gate_pass`.

**Switched on by the operator 2026-12-03** (readout code in `readouts.readout_ml_goal_gate`, 3cbbf52).
Readout `ML-GOAL-GATE`: window from 2026-12-04, due 2027-01-01, roles swapped against the shadow
readout (the old rule is the counterfactual). Rollback: False + restart.
Spec: `docs/specs/features/ml-goal-gate-1202-spec.md`.

### GOAL-label ML model in SHADOW (2026-10-12)

The next step after the two tests below: `ml_goal_shadow.py` trains the GOAL-label
model every night after the live retrain. `monitor.py` scores every candidate
that reaches the ML hard-block decision and logs `ml_goal_shadow` (shadow score,
live score, floor, live pass). No decision reads it.

Readout `ML-GOAL-SHADOW` runs on unseen days, due 2026-11-23, with these
criteria fixed in advance:
- the shadow admits the same weekly share as the live gate;
- KEEP if winner-days entered before the crossing gain ≥ +0.5 pp with a lower
  bound > 0, and the per-trade lower bound is ≥ −0.10 pp;
- ROLLBACK if the gain is ≤ 0.

Rollback: `ML_GOAL_SHADOW_ENABLED=False`. Spec:
`docs/specs/features/ml-goal-shadow-1012-spec.md`.

### ML gate label "size of the day's move" — REFUTED; goal label promising, not shown safe (2026-10-12)

Trigger: ICP 10-11. The gate scored 0.023 a candidate that then climbed +13% slowly.
`peak5_2.0` asks "+2% in 75 min", a volatility question. Walk-forward by month
over 57 588 bot candidates (03-24..10-12, 454 winner-days), with the same features
and CatBoost, at matched 60% admission:
- 24h-peak labels (≥5%, ≥10%, ≥2× the coin's usual daily range) change early
  winner-days by −0.2..−0.4 pp. They pick bigger later moves, not earlier entries.
- The goal label itself (early row of a top-20 winner-day) reaches **+7.05 pp
  [+3.52, +10.57]**, gaining in all 6 months. Its per-trade lower bound is −0.22,
  under −0.10, so by the pre-registered rule it is refuted.
- Ceiling: the downstream gates are ignored.

Do not re-test the 24h-move labels. Spec:
`docs/specs/features/goal-aligned-ml-label-1012-spec.md`.

Follow-ups the same day (`ml-label-followups-1012-spec.md`):
- **Exploratory, same data.** Counting trades the way the bot takes them (one
  position per coin plus the cooldown), the GOAL label's trade delta is +0.045 pp
  [−0.076, +0.154]. That is non-inferior, so the label is worth a forward SHADOW.
  This does not reverse the verdict above.
- **Pre-registered, refuted.** Training the live label on the bot's candidates
  instead of `ml_dataset.jsonl` gives −0.88 pp [−2.64, +0.66]. The training
  population is not the lever.

### "BTC leads SOL/ETH with a bigger move" — REFUTED (2026-10-03)

462 days, 93 coins: SOL/ETH beta to BTC 1.24–1.37 (not "several times"); they move
in the SAME 15m bar (corr 0.80/0.86, next-bar lead ~0). After a BTC +0.5% hour
(414 events) SOL had already made +1.08% inside it; 4h after: P(up) 55% vs base
50%; trend-end 55–57% vs 49–50%; buying at the event loses after fees; BTC event
days do not change which coins become top-20 winners. Do not re-test BTC-led
entries/exits on price data. Spec: `docs/specs/features/btc-leads-alts-1003-spec.md`.

### mode_range_quality gate OFF — operator decision (2026-10-01)

`MODE_RANGE_QUALITY_GUARD_ENABLED = False` (operator chose +3.43 pp early
winner-days over ~+6.6 msg/day at 1.1% precision). The guard still runs in shadow
and writes `mode_range_shadow`; readout MRQ-OFF (due 2026-10-16) compares the
added entries with the rest. Rollback: True + restart. Spec:
`docs/specs/features/mrq-off-1001-spec.md`.

### Gate locks re-verified by the goal (2026-12-09)

Trigger: `RF_gate_evidence_stale` was critical, 69 days against the 30-day budget. Re-run of
`_replay_locked_gates_goal.py --write` (gate removed entirely, maximum period, bot's own decisions):
- `trend_1h_chop` CONFIRMED: +0.78 pp goal, trades −0.868 pp [−2.393, +0.328] on 552 winner-days.
- `open_cluster_cap` CONFIRMED: +0.00 pp goal.
- `ml_proba_zone` UNSUPPORTED; the operator released it the same day as superseded by `ml_goal_gate` (`released`, no P1 step left): +5.25 pp goal (8.3% → 13.6% on 240 winner-days),
  trades −0.006 pp [−0.093, +0.081]. Its population is the OLD live-label ML gate (09-07..12-03).
  That gate stopped blocking on 12-03, when `ML_GOAL_GATE_ENABLED` took over (`ml_zone` 0 blocks/day
  since 12-05). Nothing live changes. Backup before the release: `.runtime/pipeline/do_not_touch.pre_mark_1209.json`.
- mtf and cooldown are still not replayable.

Backup: `.runtime/pipeline/do_not_touch.pre_1209.json`. Spec:
`docs/specs/features/gate-locks-goal-1209-spec.md`.

### Gate locks re-judged by the goal; alert budget refuted (2026-10-01)

`goal_validator.validate_gate_off` (gate removed entirely, L3 criterion): chop,
open_cluster_cap and ml_proba_zone (current model era, 09-07..) CONFIRMED;
**mode_range_quality UNSUPPORTED by the goal** (+3.43 pp early winner-days,
trades non-inferior) but removing it adds ~6.6 msg/day at 1.1% precision of new
coin-days -> moved to `contested`, left ON, operator decision (report P1). mtf and
cooldown never appear as blocked events -> not replayable. Alert-budget ranking
REFUTED: at 3/5/10 msg/day precision rises to 0.47/0.36/0.25 (vs 0.11) but early
winner catches drop to 0-1 of 18 -- the precise scores already contain the answer
(late). Spec: `docs/specs/features/valid-proposals-1001-spec.md`.

### Trend models trained on every coin of the archive: no gain; START holds on unseen coins, MONEY does not (2026-12-27, `trend-wide-training-1227-spec.md`)

Training on ~590 pairs incl. delisted instead of the bot's 93: START -0.19 pp a trade [-0.53, +0.14] (80%), MONEY -0.13 [-0.84, +0.60]: keep the present training. The present models on 493 coins outside the list, 2020-26, minus those coins at the same bar:
START **+0.87 [+0.51, +1.24]**, delisted +0.79, still traded +0.93, 5 of 7 years, 2024-26 +0.30; it rests on rare large trades (-0.03 without the best 1%). MONEY **-0.34**, delisted -1.97, still traded +1.05, 2024-26 -2.05: its advantage on the 93 coins is largely survivorship.
MONEY is no longer the best lead. CatBoost classifiers differ with the number of threads: fix it when comparing.

### Seven tasks of the trend signal on one bench: the cascade is not better, START + exit B stay (2026-12-28, `task-ensemble-1228-spec.md`)

34 candidates for detection, false signals, moment, exit, return, book size; all liquid coins, 2020-23, 3 747 START signals; 2024-26 not opened. Parts chosen without the judged year: money +0.56 pp a trade against +0.96 now.
Detection: nothing beats START (wide detectors -0.9..-1.7 pp, 57% of the starts at 19 signals a day). Exit: none of 8 beats B (a check after 12 h -0.25, bare 6 ATR -0.14 pp). Buying again and three WHEN rules fail. Low volatility -1.44 pp.
Passed one by one: a stricter floor of START (+0.44 pp [+0.17, +0.75] (80%), above 5 of 5 fair histories) and 10 slots instead of 20. No filter recognises false signals (37% of all and 37% of the false ones removed). Do not re-test these on 2020-23.
**The stricter floor, one look at 2024-26 (`strict-floor-1228-spec.md`): NOT_PASSED**, -0.14 pp a trade [-0.31, +0.03] (80%), P 0.15, years -0.10 / -0.28 / +0.14, above 0 of 5 fair histories: the live floor stays. The live rule there: +0.46 pp [+0.14, +0.79] over ordinary coins, net +1.05% a trade, -0.15 without the best 1%.
**Short, usual or long exit chosen 4-24 h after the purchase (`exit-choice-1228-spec.md`): NOT_PASSED on 2021-23**, -0.40 pp a trade against exit B [-0.89, +0.17] (80%), above 0 of 5 fair histories, though a perfect choice is worth +10 pp. Profit, fall and spot demand of the first day do not tell a trend from a false start. Do not re-test; B stays.
**Aggressive spot buying as 8 more inputs of START (`spot-demand-start-1228-spec.md`): NOT_PASSED on 2020-23, by one condition.** Gain +0.13 pp a trade [-0.10, +0.36] (80%), P 75% (80% needed), 3 of 4 years, above all fair histories (by 0.001 pp) and shifted demands; net +1.23% against +1.55%, false signals not fewer. Do not re-test on 2020-23.
**Futures positioning as 8 more inputs of START (`futures-start-1230-spec.md`): NOT_PASSED on 2022-10..2023-12, not refuted.** Open interest, funding, long / short and taker ratios: gain +0.31 pp a trade [-0.42, +1.07] (80%), P 67%, one quarter of five (2023 Q4), above 5 of 5 fair and 4 of 5 shifted histories; net +1.14% against +2.55%, 6.5% more false signals, early 18.7% against 22.4%. Do not re-test on these quarters. Archive days in `trader/runtime/futures_start/`.
**Championship, 20 entries x 12 exits on one bench, 2020-23 (`championship-1228-spec.md`): START + B NOT_BEATEN, which is not "proven best".** 21 pairs are better a trade at 80%, 164 worse. Wide trails (8 ATR) with QUIET / BOTH / GB_RV lead by +2.5..+3.6 pp, but on rare trades (excess without the best 1% -2.9..+0.1) and their books are not better. A pair chosen on three years gives -0.46 pp on the fourth; fair histories yield a best z of 1.3..3.3 by luck, the best real one is 1.86. Live pair: +1.30 pp a trade, 2020 negative, 6% of the available rise kept. Place every new rule on `trader/championship.py` first.
**Seven ideas of a separate author on the same bench (`idea-review-1229-spec.md`): 0 of 7 pass, START + B stays.** Best is skipping coins whose perp turnover outgrows spot, +0.13 pp a trade [-0.03, +0.29] (80%), but ratios from wrong dates do better (+0.19..+0.40). Own-move target -0.76, own-move trail -0.86, one vote per rise -0.88, choice inside a bar -1.18, absorption -0.16, peer confirmation +0.04. No filter recognises false signals (54 / 54, 28 / 28, 69 / 68% of all / false removed). Do not re-test on 2020-23. A filter that covers only some coins needs a shifted-data control: dropping weak groups at random already lifts the mean.
**Second round, other causes than price (same spec, sections 8-10): 0 of 2.** Holding a coin from Binance's notice of its network upgrade until deposits stop: 139 trades 2021-23, +0.44 pp over all coins [-0.42, +1.35] (80%), 2022 negative, -0.33 without three coins: NOT_PASSED, not refuted. Buying at the start of locked staking: refused on paper, 17 coins in 2020 and none in 2023. Do not re-test other lead times on these years. Dated Binance notices (5 220 titles 2017-26) are in `trader/runtime/notices/`; the list answers 429 at one page a second, 12 s works.
**Third round, from the missed rises themselves (`missed-rises-1229-spec.md`): NO RULE, 2022-23 not opened.** 2020-21: START caught 270 of 2 344 rises early; 58% of the 1 461 large missed ones began in a market wave. At the earliest causal moment (a third of the smallest rise above the low) 30% become rises, 36% are needed to equal the market: -2.06 pp against coins of the same bar. 17 lines (notices, headlines, funding, perp turnover, buying, wave, BTC, listing age): best z 1.62, needed 2.44; headlines again negative. Do not re-test them at that moment on 2020-21.
**Own posts of the projects before those alarms (`project-posts-1229-spec.md`, count without prices): NOT DECIDED, no sign of a use.** 18 official Telegram channels, 688 alarms of 2020-21: with a strong event (large listing, mainnet, money) in the 14 days before, 29% become a rise, without 32%; inside a coin -1.2 points [-8.3, +7.2] (80%), +6 needed. Do not re-test on these channels. Medium shuts out AI crawlers: do not fetch it.
**Buying a running trend after a pullback (`trend-continuation-1230-spec.md`, from the STRK rise of December): NOT_PASSED.** Among the strongest 20% by 14 days, a quarter of the leg given back, higher low, a close above the day before, bare 8 ATR; chosen of 16 on 2020-21 (+8.3 pp a trade over ordinary coins, -1.1 without the best 1%). Check on 2022-23: -0.40 pp [-1.43, +0.76] (80%), P 30%, 2022 -1.71, 2023 +0.82, net -0.57%, above 3 of 5 fair histories. All 8 variants with exit B lose to ordinary coins already on 2020-21. Strong coins without the pullback -1.65. START + B on 2022-23: +1.65. Do not re-test these 16 on 2020-23.
**A partner for START that works only while START is silent (`start-partner-1230-spec.md`): NOT USEFUL.** START catches market waves (64% of its signals on 10% of the days) and is silent 31% of the time, where it catches 3% of the rises of 30%+. Five models trained only on silence, 2 exits. Ensemble + 8 ATR: chosen on 2020-21 (+29 pp), 2022-23 -0.95 pp [-1.80, +0.03] (80%).
Cascade detector -> CatBoost + B: met its written conditions (+0.54 pp [+0.10, +0.97], above 5 of 5 fair histories), but 100 draws of random coins at the same bars give the same +0.54, and the common book is worse than START alone (2022: -0.26 against +0.44 log). START beats random coins there (+1.65 against +0.49, above 100 of 100). Do not re-test on 2020-23; compare every partner with random coins by draws, not by their mean.
**An hourly impulse as a warning for START (`impulse-warning-1230-spec.md`): NOT_PASSED on 2020-23.** Waiting until 24 h without an impulse +0.11 pp a trade [-0.06, +0.28] (80%), buying 72 h later +0.03; warned purchases are not worse (+1.73 against +1.22 pp), false signals removed 15% of 15%. Ordinary coins do lose after an impulse (-0.44 pp in 72 h, 95% [-0.64, -0.23]), START's do not. Do not re-test on 2020-23.
The market over a holding time must end with the series of a pair: token exchanges (COCOS x3560) had spoiled the first run.
**A lone riser in a calm market (`lone-riser-1231-spec.md`, from NEAR in December): NO RULE.** 11 rules on how a coin rises while START is silent (smoothness, strength on falling bars, turnover, buyers, open interest, crowd, breakout of the own path from a narrow range, a trained model). Chosen on 2020-21: the breakout + B; on 2022-23 -1.96 pp a trade against all coins [-2.28, -1.65] (80%), worse than 100 of 100 random draws. A visible lone rise goes back.
Three rules on a coin fallen against the calm market: none chosen on 2020-22, 2023 not opened. Do not lower START's floor for calm times; do not re-test these on 2020-23.
**Work on the code and talk of the users (`work-and-talk-1231-spec.md`): NOT_PASSED on 2022-23.** Weekly pull requests and issues of 313 coins on GitHub, topics of 57 forums; signal = two weeks at least 1.5 times the twelve before and in the highest tenth. Chosen on 2020-21 of 18: pull requests + 8 ATR (+14.8 pp).
Check: +0.29 pp a trade [-0.84, +1.50] (80%), P 60%, random coins +0.26, above 9 of 20 runs with moved counts, common book worse than START alone. These counts follow the price more than they lead it. Do not re-test on 2020-23; forums were never judged (too few before 2021). Counts in `trader/runtime/work_talk/`.
**A surge of trading on the Korean exchanges (`korea-surge-0101-spec.md`): NO RULE on 2020-21, 2022-23 not opened.** Hourly turnover in won, Upbit + Bithumb, 25-57 coins a bar. The price comes first: around a tenfold hour the coin is +2.0% in the 24 h before, +3.0% in the hour, -0.55% in the next 4 h (t -5.5), like a surge on Binance but weaker.
Four rules (surge, Korea ahead of Binance, crowd before the price, Koreans pay more) x 2 exits: at best above 68 of 100 random draws, 90 needed; B +0.25 / -0.77 / +0.04 / -2.73 pp. Do not re-test on 2020-23. Both exchanges delete the candles of closed markets: compare only with coins they still list.
**Events with a date known in advance (`dated-events-0101-spec.md`): 0 of 6 pass on 2019-23.** 164 Binance notices read by hand (sales and farming of new coins, airdrops, token swaps) and 39 scheduled Fed statements, each held to the date or with exit B, against all coins at the same moments and 50 moved calendars.
Holding to a deadline +0.56 pp a trade, on moved dates +0.51; swaps with exit B -3.64 [-6.55, -0.83] (80%); after the Fed +2.21 [-0.29, +4.77], without three meetings -0.24, not refuted. Do not re-test on 2019-23. An observation only: BNB before a sale or farming +1.63 pp [+0.21, +3.05], on moved dates +0.76.
**Its one look at 2024-26 (`bnb-launches-look-0101-spec.md`): passed the written rule, no signal.** 25 Launchpool notices, +1.61 pp a trade [+0.73, +2.38] (80%), above 50 of 50 moved calendars; but 2024 H1 +3.59, the 13 trades since August 2024 -0.22. On 2024-06-19 Binance began to pay BNB holders for past balances, so nobody has to buy on a notice; one launch in 2026. Closed.
**A token leaves the Coinbase wallets before Coinbase trades it; CAKE before PancakeSwap sales (`coinbase-wallets-0101-spec.md`, source found by a scout subagent): 0 of 3 on 2021-23.** To the opening +4.60 pp [-1.08, +10.29] (80%), -0.71 without one coin; exit B -2.99, 11% won; CAKE +0.02. The coins had gained +16.5 pp in the 24 h before the transfer: late too. Do not re-test, nor wallets of other exchanges.
**Published circulating supply (`supply-0101-spec.md`, second source of the scout, 335 coins, Coin Metrics, non-commercial licence): a filter of START PASSED on 2020-23, small.** Skipping coins whose supply grew >= 2% in 4 weeks: +0.11 pp a trade [+0.01, +0.21] (80%), all four years, above 88 of 100 swaps of supply between coins of the same age. Buying after a slowdown of the issue: NOT_PASSED (+1.81 [-2.30, +6.37]).
Seen afterwards: skipping every coin with any new supply (>= 0.05%) +0.78 [+0.55, +1.00], above 100 of 100 swaps, but +0.02 in 2023.
**Its look at 2024-26 (`supply-look-0101-spec.md`): NOT_PASSED, closed.** Any new supply (0.05%): -0.28 pp a trade [-0.50, -0.05] (80%), negative in all three years, above 7 of 100 swaps; 2%: -0.03 [-0.12, +0.07]. The sign turned over. Do not re-test thresholds, lags or the reversed rule. START's own advantage there is +0.20 pp over coins held for the same bars, +0.47 over coins each with its own exit B: name the benchmark.
**Coins borrowed in lending protocols (`lending-borrow-0101-spec.md`, third round of the scout, 7 protocols, 37-59 coins a year): 0 of 2 on 2020-23.** Buying when borrowing becomes dear: 76 trades, -3.13 pp against all coins [-6.84, +0.50] (80%), the same as other lent coins (-3.11). A sharp rise of the debt as a warning of a fall: -0.82 [-2.66, +1.07], others -0.98. Do not re-test.
**Coins that can no longer be borrowed on margin (`margin-removal-0102-spec.md`, fourth round of the scout): NOT_PASSED, notices of 2022-23.** A forced purchase with a date: 26 coins in 9 notices, bought after the notice, held 7 days: -0.97 pp against pairs of the same turnover [-2.41, +0.76] (80%), above 23 of 100 draws. A wide set (49 coins that left margin altogether) falls: -3.29 [-5.17, -1.71], seen afterwards. Do not re-test. The scout requested about 25 live-only sources (borrow quotas, wallet switches, staking queues, large Hyperliquid orders): none deserves a recorder.

### Waiting 4-12 h and buying only if the price is higher: not adopted (2026-12-27, `docs/reports/2026-12-27-review-gpt-confirmation.md`)

GPT's confirmation rule on our 93 coins, 2020-23, 8 h, minus all coins: P6 signals +0.45 pp [-0.07, +0.97], above 3 of 5 fair histories, the same at 4 and 12 h; ordinary coins -0.01; START signals: confirmed +0.88, refused +1.10.
Inside one bar the confirmed P6 coin is worse (-2.11 pp [-3.78, -0.57]). Do not re-test these waits on these years; 2024-26 not opened for it.

### Trial signals of multi-day trends, impulse 15m off, weekly learning (2026-12-27, operator)

`files/trend_signals.py` + `trend_core.py` (a copy of the research rule), `TREND_SIGNALS_ENABLED = True`: at every closed 4h bar a separate process ranks the 93 coins and buys every one above the floor (no daily limit, operator: quality, not quantity; without the limit 2024-26 is +0.53 pp [+0.27, +0.79] over all coins, with it +0.38),
exit B, messages marked "trial", no position. State in `.runtime/trend/`. Two models: START (early part of a rise) and MONEY (result minus all coins). Every 7 days both are retrained behind a guard. **Only START sends** (`TREND_SIGNALS_ARM = "START"`, operator, 2026-12-27; read by every step, no restart):
MONEY's advantage is survivorship; the arm the last 365 days would prefer is only logged as `best`. Rollback: "". Same days 2026-03..12 (`picker-vs-bot-1227-spec.md`, verdict KEEP): net +1.42% a trade against the bot's -0.44%, early 26.5% against 9.8%, but no edge over ordinary coins of the same moment.
MONEY had been dropped on defective shuffled histories: 2020-26 +1.29 pp [+0.74, +1.86] over all coins, above 5 of 5 fair histories, but 2024-26 only +0.42 [-0.31, +1.17] and 8% early.
`IMPULSE_15M_ENABLED = False`: candidates go to `impulse_15m_shadow`. Ordinary purchase messages carry the line "observation". Readouts TREND-SIGNALS (2027-06-27), IMPULSE-15M-OFF (2027-03-27).
Rollback: the two flags + restart. Spec: `docs/specs/features/trend-signals-1227-spec.md`.

### Every Binance spot coin in the trend signals (2026-12-28, operator)

`files/universe.py` keeps the list of all coins sold for USDT on Binance spot (396: no stock tokens, no stablecoins), refreshed daily in `.runtime/universe/coins.json`. The trend signals score all of them (`TREND_ALL_COINS_ENABLED = True`, read by every step);
model, market features and floor stay on the 93. A coin outside the 93 is bought only at a 20-day turnover >= 1 M USDT a day: START there +0.87 pp [+0.51, +1.24] over such coins in 2020-26 (2024-26 +0.30), at 0.1-1 M +0.04 and below -0.53: not admitted. About 84 of the 303 qualify today.
`files/watchlist.json` stays the 93: ordinary rules (silent, losing), crash alert, models and metrics. Leader of the day on all coins is worse (top 3 at the close 32-37% against 68-70%, median -5.0% to the close). `config.WATCHLIST_FILE` is absolute now: scripts started from the root used the built-in 91 coins.
Readout TREND-SIGNALS-ALL due 2027-06-28. Rollback: flag False, no restart. Spec: `docs/specs/features/all-spot-coins-1228-spec.md`.

### Morning report: 13 false or empty statements fixed (2026-12-28)

Profit is net of 0.2% a round trip (30 days: ordinary rules -23.9% against -15.7% for holding the list; gross was printed before), a block about trend signals, the gate that decided is named (`ml_goal_gate`), anomalies carry a reason,
the acting goal model is judged (AUC 0.755 [0.61, 0.87] on 10 days, 23 of 25 early candidates admitted), refuted steps and proposals on the replaced ML filter are gone, ML-ADMISSION-MATCH closed. Spec: `docs/specs/features/report-truth-1228-spec.md`.

### The live check of START against random coins (2026-12-30)

`files/random_twins.py`, called by the readouts TREND-SIGNALS and TREND-SIGNALS-ALL. Every purchase, also those still held, minus the mean of all eligible coins of the same bar and group with exit B (`edge`). Fixed before the first purchase, corrected the same day after an independent review.
KEEP: above zero in at least 80% of draws of weeks and mean net > 0. The gap over the core basket and the 100 random draws are description. Chance to show the advantage of 2024-26: core coins 52% after 6 months, 88% after 30; other coins 30% and 43%. An undecided look does not close the check: second and last look 2029-06 (`looks`), its numbers stay in the result file. A failed calculation is an ERROR and uses up no look.
Measurement only, no signal changes. Spec: `docs/specs/features/start-random-twins-1230-spec.md`.

### Morning report: one source of facts, no conclusion without an interval, self-check (2026-12-30)

`files/report_facts.py` counts the main block once, on the last 14 completed days (journal, label store, 15m candles). A verdict needs two disjoint windows and a 95% interval that leaves zero out: now 12.4 against 11.3, +1.2 [-7.6, +10.3], "not proven" (printed as "developing" before).
Share of the leaders' move to the peak 17%, losses included (26% before); score from the start of the move 2.2 of 100. The crossing of +2.5% is the first 15m close; the label store's deadline is the OPEN of the hour, up to an hour too early.
`report_check.py` reads the finished message; a contradiction is named at its top, and anomalies of the registered checks are added to the alarms. A zero month no longer agrees with a gain in `exit_validator`. The pause source of impulse_speed is NOT changed: reading the whole journal makes the rule worse on 3 141 trades. Spec: `docs/specs/features/report-facts-1230-spec.md`.

### Ordinary purchase and sale messages off (2026-12-27, operator)

`ORDINARY_TRADE_MESSAGES_ENABLED = False` (`files/trade_messages.py`): messages of `_poll_coin` are not sent. Entries, exits, events and learning are unchanged,
so entries in `bot_events.jsonl` and the North Star now describe the rules, not what the reader sees. A position whose purchase was sent still gets its sale (`announced`).
Reason: -0.44% a trade in 2026-03..12, no better than ordinary coins; cost: no messages about day leaders from these signals (551, 154 early). Still sent: trend signals, crash, leader of the day, reports.
Rollback: True + restart. Spec: `docs/specs/features/ordinary-messages-off-1227-spec.md`.
**Since 2026-12-28 the screen «Позиции» and all counters of open signals show trend signals only** (price, result, exit level from `.runtime/trend/state.json`); the ordinary positions are only counted in /test. Since 12-29 the screen also shows the floor of START and the five nearest coins (display only). Same flag. Spec: `docs/specs/features/portfolio-trend-only-1228-spec.md`.

### Notice: a coin rises for days against the market (2026-12-30, operator)

`files/multiday_notice.py`, `MULTIDAY_NOTICE_ENABLED = True`: a coin up 30% in 7 days while the median coin rose at most 5%, not in one jump, at most once in 14 days. Information, not a signal: no position, no gate reads it.
About 0.8 a day; STRK would have come on 12-20 at 0.0504. What followed 898 such cases in 2020-23 is printed in the message: higher after 14 days in 43%, median -5.5%, 6.8 pp worse than the other coins [-12.2, -1.9] (80%), -10% before +20% in 62%.
Computed in the step of `trend_signals.py`, own state `.runtime/trend/notices.json`, sent by the bot (needs one restart to begin). Rollback: False, no restart. Spec: `docs/specs/features/multiday-notice-1230-spec.md`.

### Leaders are ranked among coins only; the missed report is caught up (2027-01-02, operator)

Since June 2026 Binance lists tokenized shares; with stablecoins they were 145 of the 539 pairs ranked for the day's top 20 and hid every fifth leader.
`files/not_coins.py` keeps the list (Binance tags `bStocks` / `stablecoin`, fiat; seed `files/not_coins.json`, daily growth in `.runtime/universe/not_coins.json`; never a core coin; delisted coins stay).
`immutable_labels` leaves these pairs out before ranking, so every reader changes at once: 12-18..12-31 36 leaders (29 before), 12-04..12-17 40 (32), none lost, no change before June except one day.
The goal model learns on the corrected labels from the next night (`goal_early_top20_v2`); how far this moves the live entry filter is NOT measured. ML-GOAL-GATE: criteria unchanged, both label versions printed.
Flag `LABELS_COINS_ONLY_ENABLED` (rollback False, no restart). The task `CryptoBot_Pipeline_Daily` now starts after a missed time (`StartWhenAvailable`): on 2027-01-02 the computer was off at 08:00 and there was no report. It first waits for yesterday's leaders (`PIPELINE_WAIT_LABELS_MIN = 90`).
Spec: `docs/specs/features/leader-labels-coins-only-0102-spec.md`.

### Trial message at a market-wide crash (2026-12-27, operator)

`files/crash_alert.py`, `CRASH_ALERT_ENABLED = True`: when at least half of the watchlist (>= 50 coins with data) lost 10% (log) in 4 h at a
closed 15m bar, the bot sends a message marked "trial"; 24 h later a second one with the result. Information: nothing is opened, no gate reads it.
This rule on the bot's 93 coins, 2021-2025: 45 events, +4.23% in 24 h [+2.88, +5.94] (80%), median +3.5, 69% won, worst -21.7%; 2024-25 +7.18 on 13.
It is a rebound of a day, not a trend start. Events `crash_alert`, `crash_alert_result`; readout CRASH-ALERT due 2027-12-27 at >= 8 results.
Rollback: False + restart. Spec: `docs/specs/features/crash-alert-1227-spec.md`.

### Accepted proposals were hidden; leader floor 8% → 12% (2026-12-25)

L3 accepted eight proposals on four exit settings between 10-11 and 12-20 and the operator never saw them. L3 marks an
accept `validated`, while both reports listed only `pending_validation`. Now `pipeline_lib.awaiting_decision()` feeds the
next-step block and the health count, accepts are written to `already_tried.jsonl`, and L2 does not repeat a (key,
direction) that awaits a decision or was decided in the last 30 days. A stray `<` ("PSI < 0.25") had cost 18 of 28 sends
since 11-17 a message part (HTTP 400): it is escaped, with a plain-text fallback.

**`LEADER_EXIT_FLOOR_PCT = 0.12`** (operator). On trades after its first proposal: rocket-days +0.25 pp [+0.03, +0.53], all
trades −0.01 [−0.03, +0.01]. It holds leaders longer and is NOT shown to raise total profit. Readout `LEADER-FLOOR12`, due
2027-03-27. Rollback: 0.08 + restart. Deferred, not confirmed on later trades: `LEADER_EXIT_LOST_MIN_BARS` 8, alignment
trail 10%, `LEADER_EXIT_MIN_RET` 1.5%. Spec: `docs/specs/features/accepted-proposals-1225-spec.md`.

### Morning report: invalid statements removed (2026-10-01)

One status mismatch ("measured" written, "verified" checked) printed four false
statements daily: "МЕТРИКА ПРЕДВАРИТЕЛЬНАЯ", a rolling-24h ground truth, a critical
red flag and a P0 step to build labels that exist since 08-17. Also fixed: the
coverage funnel, signal precision and time-to-signal ran on the leaky
`label_top20` while printed as watchlist∩global-top20 -> v2 on immutable labels
(funnel 80% = North Star coverage; precision 13.6%; time-to-signal +3.5 h after
the +2.5% crossing, measured from the crossing instead of ~6-hourly snapshots),
legacy values kept as `legacy_*`; a decision with NO measured metric was reported
as "просело: realert_rate"; the training<->live gap compared the switched-off
bandit with live buys. The trend verdict uses immutable-label rows only. Spec:
`docs/specs/features/report-validity-1001-spec.md`.

### Late entry: anatomy, and the crossing-entry fix REFUTED (2026-09-30)

531 winner-days (03-01..09-28): early 11.3%, **late 55.6%**, never 26.2%, held 7%.
Late entries come 3.1 h after the +2.5% crossing with 46% of the move done (early:
30%); in 70% of late days NO entry rule fired before the crossing (detection, not
gates). Entering AT the crossing when the coin is rank <= 3 of the day doubles
precision (0.202 vs the bot's 0.102) and enters ~10 points of the move earlier,
but loses -0.37%/trade (every month but September); a leader-mode exit and a
regime filter chosen on Mar-Jun / judged on Jul-Sep were refuted too (three looks,
counted). Do not re-test crossing entries on price features; next lever is
positioning at the crossing (added to the 2026-10-18 test). Spec:
`docs/specs/features/late-entry-0930-spec.md`.

### Improvement agent sees cases and is judged by the goal (2026-09-29)

Before: L2 got aggregate red flags only and could propose nothing but "move a
threshold" (all 3 proposals of 09-29 rejected, one on a 4-month-old premise); L3
judged by a 4h-peak proxy; readouts of live changes lived in free-text one-off
tasks. Now (spec `docs/specs/features/agent-tasks-0929-spec.md`):
- `files/incident_analyst.py` (daily, before notify): for each of yesterday's
  immutable top-20 on the watchlist, the FIRST place the bot lost it (bot down /
  held / caught early / caught late / blocked + first gate / heartbeat stages) and
  the exit; LLM only groups cases with ids, no remedies. Morning block "Лидеры".
  First 4 days (09-25..28): 25 winner-days, caught before +2.5% 6 (24%), **late
  17 (68%)**, blocked 1 — the dominant loss is late entry, not a gate.
- `files/goal_validator.py` decides L3 for replayable keys: winner-days entered
  before the +2.5% crossing + per-trade non-inferiority (-0.10 pp), maximum period;
  the peak replay is kept beside it. Fixed in both validators: rows the gate never
  judged (blocked later by impulse_guard) were counted as admitted — 9 of 46 rows
  of the chop 22->20 hypothesis.
- `files/readouts.py` + `files/readout_registry.json`: E-4, X-9c, leader alert read
  out daily against pre-registered criteria (COLLECTING / TOO_EARLY / KEEP /
  ROLLBACK_SUGGESTED / INCONCLUSIVE; ANOMALY at once). P-2 and positioning stay
  Claude tasks.
- L2 receives `incidents_14d`, must cite case_ids, writes unreachable losses to
  `decisions/l2_gaps.jsonl`.
- `files/exit_validator.py` (task 3): L3 for `LEADER_EXIT_*` and
  `TRAIL_MIN_BUFFER_PCT_<MODE>`, replayed on every real 15m trade since 03-01
  (4 286); paired rocket-day difference > 0 + all-trade non-inferiority + months.
  Reproduces X-9c vs X-7b: +0.45 pp [+0.22, +0.73] on rocket-days (spec +0.42).
  L2 is now offered these keys.
- trend-scout (RL worker, every 4h) was the ONLY loop that edits `config.py` by
  itself, on a proxy (ret5 >= 0, win >= 40% over 4h); CLONE_SIGNAL_GUARD_MAX_SIMILAR
  drifted 4 -> 23 that way. `TREND_SCOUT_AUTO_APPLY_REQUIRES_L3`: it now applies
  only on an L3 `accept` (goal/exit validator, maximum period); unreplayable keys
  are held and logged. Takes effect after an RL-worker restart.
- `files/ml_promotion_gate.py` (`ML_PROMOTION_GATE_ENABLED`): the nightly ML model
  replaces the live one unless clearly worse (95% upper bound < 0) on AUC, recall
  or precision at the live floor, on the trainer's test rows. First run: AUC
  0.661 -> 0.673, but admitted 62% -> 82% (score scale moved against the fixed 0.15
  floor), precision 0.308 -> 0.271 -> incumbent kept. Precision was added after that
  run (stated in the spec). Open defect: the floor is not calibrated per model.
- Per-model ML floor, SHADOW (`ML_FLOOR_CALIBRATION_ENABLED = False`,
  `ML_FLOOR_TARGET_RECALL = 0.80`): walk-forward (4 folds, 5 800 rows) did NOT
  support it -- fixed 0.15 kept recall 0.80-0.86, calibrated floors missed their
  target by 10-14 pp, goal +1 winner-day of 27. The model now carries a
  `calibration` block, the bot logs `ml_floor_calibration` at load; readout
  ML-FLOOR-SHADOW (due 2026-10-21) decides.
- ML model hot reload (`ML_MODEL_HOT_RELOAD_ENABLED`, spec §8): until 2026-09-29
  the bot loaded the model once per process, so the nightly retrain reached the
  gate only at a restart. Now a changed, settled, complete `ml_signal_model.json`
  replaces the model in use (checked every 60 s); event `ml_model_reload`. Readout
  ML-HOT-RELOAD flags a blackout day (>= 85% of >= 50 candidates blocked by the ML
  gate -- 08-20 was 88.6%, no other day since June above 79.1%).
Flags: `L3_GOAL_VALIDATOR_ENABLED`, `INCIDENT_ANALYST_ENABLED`,
`INCIDENT_ANALYST_LLM_ENABLED`, `READOUTS_ENABLED`, `READOUTS_LLM_SUMMARY_ENABLED`.

### Morning report ignores downtime (2026-08-05, OPEN)

The North Star metric is a 14-day window with no notion of the bot being down, so
the 8-day outage (07-23..07-31) counted every top-20 of those days as a miss and
the report announced "СТАЛО ХУЖЕ ... ~2 из 100". Restricted to days the bot was
actually alive: coverage 67%, silent-miss 8% — the best figures on record. Mark
days without data as "no data" instead of misses before trusting trend claims.

### Critical bugs (fixed)

| Date | Problem | Fix |
|------|---------|-----|
| 2026-04-13 | `is_bull_day_now` used before definition in `monitor.py` (~L3125 vs L3296) → silent crash each cycle, 0 signals overnight | Defined before `_impulse_speed_entry_guard` call |
| 2026-04-06 | 0 entries despite 12 top gainers (+5–59%) — all blocked | See "Filter overtightening" below |

### Filter overtightening (2026-04-06) — ИСТОРИЧЕСКИЙ РАЗБОР

Значения ниже — то, что поставили ТОГДА. Часть с тех пор дотюнена (`ML_GENERAL_HARD_BLOCK_MIN` сейчас 0.28, `..._BULL_DAY_MIN` 0.22). Текущие значения всегда в `config.py`, здесь — причина правки.

All filters were blocking **100% of top gainers**. Corrected values:
```python
ML_GENERAL_HARD_BLOCK_MAX = 1.01                        # was 0.65 (!) — blocked high confidence
ML_GENERAL_HARD_BLOCK_MIN = 0.35                        # was 0.55
ML_GENERAL_HARD_BLOCK_BULL_DAY_MIN = 0.28
ML_CANDIDATE_RANKER_HARD_VETO_15M_FINAL_MAX = -2.50     # was -0.75
TREND_15M_QUALITY_RSI_MAX = 72.0                        # was 68.0
TREND_15M_QUALITY_RSI_MAX_BULL_DAY = 76.0
TREND_15M_QUALITY_PRICE_EDGE_MAX_PCT = 3.20             # was 2.40
TREND_15M_QUALITY_PRICE_EDGE_MAX_BULL_DAY_PCT = 4.00
```


**Rule:** If a filter blocks >80% of eventual top gainers — it's broken. Verify via `bot_events.jsonl`.

### Bull-day relaxation (2026-04-13)
```python
TREND_15M_QUALITY_DAILY_RANGE_MAX = 10.0
TREND_15M_QUALITY_DAILY_RANGE_MAX_BULL_DAY = 14.0       # TAO 12% was being blocked
ML_CANDIDATE_RANKER_HARD_VETO_1H_TOP_GAINER_MAX = 0.25  # veto only if final bad AND TG prob low
```

### H5 trailing-only after break-even (2026-05-02) · v2.8.0
Когда `pos.pnl >= 0.5 %`, soft EMA-pattern exits подавляются и
управление передаётся ATR-trail’у. Цель: атаковать главный leak
из EX1 baseline — exit_class `ema20_weakness` (median EX1 −0.010).
Backtest 30 d: 4/982 H5-eligible exits, на одном APEUSDT 04-30
оставлено +471 % potential на столе. Default НА МОМЕНТ ВНЕДРЕНИЯ: SHADOW=True, ENABLED=False.
**Сейчас в config: ENABLED=True, SHADOW=False** — см. «H5 ACTIVATED» ниже.
Acceptance перед flip → True: 7 d shadow с ≥3 events.
Helper: `monitor.py::_h5_should_suppress` (~ L1745).
Wired в exit-pipeline после WEAK / TREND_HOLD overrides (~ L5325).
Configs:
```python
H5_TRAILING_ONLY_AFTER_BREAK_EVEN_ENABLED = True    # активировано 2026-05-05
H5_TRAILING_ONLY_SHADOW = False                     # shadow снят там же
H5_BREAK_EVEN_PCT = 0.5
```
Spec: `docs/specs/features/h5-trailing-only-break-even-spec.md`.

### H5 ACTIVATED + hybrid skill→scout (2026-05-05) · v2.12.0
H5 переведён из shadow-only в production: подавление soft EMA-pattern
exits при `pnl ≥ 0.5 %`. Триггер: ICPUSDT 05-05 — бот вышел на +2.5 %
по WEAK RSI-divergence, цена пошла на +6.8 % (left +4.3 %).
```python
H5_TRAILING_ONLY_AFTER_BREAK_EVEN_ENABLED = True   # was False
H5_TRAILING_ONLY_SHADOW = False                    # was True
```
Гибрид skill↔scout: weekly evaluator пишет
`evaluation_output/skill_missed_trends.json` (335 trends за 7d на тесте),
trend_scout читает с `--source skill`, прогоняет через свой
backtest+auto-apply pipeline. На smoke-тесте: 5 proposals, 2 approve,
2 reject. CLI: `pyembed/python.exe files/trend_scout.py --source skill`.
Spec: `docs/specs/features/signal-evaluator-integration-spec.md` §8a.

### Skill integration Phase B+D (2026-05-04) · v2.10.0
ZigZag-labeler выделен в `files/zigzag_labeler.py` — bot-internal модуль
(не дублирует skill, тот же алгоритм). Используется EX1 backtest’ом
с `--use-zigzag` флагом для замены proxy-knowledge intraday-high
на честный `matched_uptrend.gain_pct`.
Wrapper `_run_signal_evaluator.py` поддерживает `--per-mode` —
запускает skill отдельно на каждом signal_mode (alignment, trend,
impulse_speed, …) с separate output dir. Видно сразу: `impulse_speed`
alpha +6.93 %, `alignment` −0.33 %, `impulse` −4.34 % за 3 d.
Phase C (verdict-reward для бандита) — drafted, не реализовано.

Canonical-metrics spec: `docs/specs/features/metrics-canonical-spec.md`
— один canonical metric per business question. Защита от metric-soup
после добавления skill (всего теперь 13 framework + 8 skill метрик).

### H3 trend-surge precedence (2026-05-02) · v2.7.0
Detector `check_trend_surge_conditions` существовал, но в основном
pipeline шёл ПОСЛЕ `entry_ok` — фактически dead-code. Добавлен
config-флаг `TREND_SURGE_PRECEDENCE_ENABLED` (default **False**).
Когда True: surge ловится ПЕРЕД entry_ok, новый `sig_mode = trend_surge`,
trail_k = `ATR_TRAIL_K_TREND_SURGE` (2.5).
TG-метка: 🌱 Старт тренда (slope-ускорение).
Acceptance перед flip → True: ≥5 reclassifications за 7 d shadow.
Spec: `docs/specs/features/trend-surge-precedence-spec.md`.

### EX1 realized-to-potential capture (2026-05-02) · v2.7.0
Первая exit-side метрика. Baseline median **+0.001** на top-20 winners
— практически ноль capture от potential. Худший exit-class:
`ema20_weakness` (median EX1 −0.010, worst cases −10 % pnl при +170+%
potential). Скрипт: `_backtest_ex1_realized_potential.py`. Интегрировано
в `report_metrics_daily.py`.
Spec: `docs/specs/features/ex1-realized-potential-spec.md`.

### Trend/1h chop-filter (2026-05-01) · v2.6.0
Reason of birth: live STRKUSDT signal at ADX 20.2 / slope +0.70 % /
vol_x 1.61 — pure chop-range, not a trend.
Guard: блокирует `trend/1h` candidates если
`(ADX<25) OR (slope_pct<1.2) OR (vol_x<1.3)`.
Backtest 30 d (`_validate_trend_chop_filter.py`):
- baseline trend/1h: precision 1.2 %, avg_pnl −0.17 %, FR_v1 22.6 %.
- after filter: precision **16.7 %** (+15.5 pp), recall 100 % (1/1
  top-20 winner сохранён), avg_pnl **+1.58 %**, FR 16.7 %.
- 80 of 86 entries cut → ~14× меньше шума на TG.
Helper: `monitor.py::_trend_1h_chop_guard_reason` (~ L1700).
Wired right after `trend_quality` guard в monitor pipeline.
Reason-code: `trend_1h_chop`.
Configs:
```python
TREND_1H_CHOP_FILTER_ENABLED = True
TREND_1H_CHOP_ADX_MIN   = 25.0
TREND_1H_CHOP_SLOPE_MIN = 0.7    # relaxed from 1.2 (slow-build trends were cut)
TREND_1H_CHOP_VOL_MIN   = 1.3
TREND_1H_CHOP_USE_BULL_DAY_RELAX = True   # ON since 2026-08-06 (see below)
TREND_1H_CHOP_ADX_MIN_BULL_DAY   = 22.0   # bull-day relax: validated, max period —
TREND_1H_CHOP_SLOPE_MIN_BULL_DAY = 1.0    # bull ADX22-25 band +0.097% & 3 recovered
TREND_1H_CHOP_VOL_MIN_BULL_DAY   = 1.2    # top-20; the SAME band is -0.822% off bull
```
Rollback: `TREND_1H_CHOP_FILTER_ENABLED=False`.
Spec: `docs/specs/features/trend-1h-chop-filter-spec.md`.

### Entry-event logger fix (2026-04-30)
Added ranker outputs to entry-event payload in `bot_events.jsonl`:
`ranker_top_gainer_prob`, `ranker_ev`, `ranker_quality_proba`,
`ranker_final_score`, `signal_mode`, `candidate_score`, `score_floor`.
Unblocks post-hoc validation of 1A (top_gainer_prob mega-trigger)
and 4A (precision-prune). All fields nullable, no schema break.
Patch sites: `botlog.py::log_entry`, `monitor.py` ~ L4605.
Spec: `docs/specs/features/entry-event-logger-fix-spec.md`.

### Trail-stop min buffer floor (2026-04-26)
Whipsaw exits on `impulse_speed`/`strong_trend`/`impulse` when bandit picks
`tight`/`very_tight` arm on high-volatility names (ALGOUSDT 04-22, 04-26).
Fix: `buffer = max(trail_k*ATR, min_pct(mode)*price)` at both init_trail
and trail-update sites in `monitor.py` (helpers `_trail_min_buffer_pct`,
`_compute_trail_buffer` ~ L1705). Defaults:
```python
TRAIL_MIN_BUFFER_PCT_ENABLED = True
TRAIL_MIN_BUFFER_PCT_IMPULSE_SPEED = 0.015   # 8% was ROLLED BACK 2026-06-05 (live regression)
TRAIL_MIN_BUFFER_PCT_STRONG_TREND  = 0.015
TRAIL_MIN_BUFFER_PCT_IMPULSE       = 0.012
# trend / alignment / retest / breakout / default = 0.0
```
Rollback: `TRAIL_MIN_BUFFER_PCT_ENABLED=False`.
Spec: `docs/specs/features/trail-min-buffer-spec.md`.

---

## 8. Portfolio rotation (2026-04-17)

Problem: portfolio stuck at 10/10 with weak legs (EV=-0.5), blocking 22 trending candidates. Naive MAX_OPEN+1 gave only avg_r5=+0.04%. ML-gated rotation gave **avg_r5=+0.241%, Sharpe=+2.75** (Pareto winner: `ml_proba >= 0.62`, no score filter, n=211).

Config params (all in `config.py`):
```python
ROTATION_ENABLED: bool = True
ROTATION_ML_PROBA_MIN: float = 0.62
ROTATION_WEAK_EV_MAX: float = -0.40
ROTATION_WEAK_BARS_MIN: int = 3
ROTATION_PROFIT_PROTECT_PCT: float = 0.5
ROTATION_MAX_PER_POLL: int = 1
COOLDOWN_BARS: int = 19   # was 24 (Scout APPROVE)
```

Eviction mechanism: `evict_position` sets `trail_stop = last_price * 1.001` so the next ATR poll closes naturally — no forced market sell.

---

## 9. Analysis patterns

- **Blocked-event diagnosis:** load `bot_events.jsonl` in Python, group by `decision.reason_code`, sort by count. Pattern in `backtest_portfolio_rotation_grid.py`.
- **Gate tuning:** reuse the Pareto grid script — swap the filter lambda, keep the Sharpe-proxy `avg_r5 / sd_r5 * sqrt(n)`.
- **Rotation decisions:** `should_rotate` returns `RotationDecision(allowed, weak_sym, reason)` — log `reason` for every non-entry.

---

## 10. Scout rule placement

New gates → `trend_scout_rules.py` as `BlockRule(name, predicate, reason_code)`. Threshold → `config.py` (`UPPER_SNAKE_CASE`). Never hardcode numbers in `monitor.py`.

Live rules include: `ranker_hard_veto`, `correlation_guard`, `ml_proba_zone`, `trend_quality`. **Re-tighten only after a Pareto sweep shows no over-blocking.** Historical lesson: three of these blocked 100% of top gainers simultaneously.

---

## 11. Config change workflow

1. Edit `config.py`. Default must match current live behavior.
2. Gate risky changes behind a boolean (`ROTATION_ENABLED`, `CORR_GUARD_ENABLED`, `BANDIT_ENABLED`) — rollback = flip flag.
3. Restart bot (section 6).
4. Watch first 30 min of events before walking away.

### Important flags
```python
BANDIT_ENABLED = False   # OFF since 2026-09-07: _backtest_gate_overblocking.py
                         # showed the entry bandit's REJECTS outperforming its
                         # own entries, and its LinUCB state is calibrated to the
                         # pre-peak-label ml_proba scale. Rollback = True, but not
                         # before the state is rebuilt on the new scale.
ML_GENERAL_HARD_BLOCK_MAX = 1.01              # 1.01 = no upper cap
TOP_GAINER_CRITIC_ENABLED = True
RL_TRAIN_TELEGRAM_REPORTS_ENABLED = False           # live: off
TOP_GAINER_CRITIC_TELEGRAM_REPORTS_ENABLED = False  # live: off
TREND_15M_QUALITY_GUARD_ENABLED = True
ML_CANDIDATE_RANKER_HARD_VETO_ENABLED = True
ROTATION_ENABLED = True
REGIME_SOFT_GATE_ENABLED = True               # RM-22 Step C (deployed 2026-06-01)
BANDIT_REGIME_INTERACTION_ENABLED = False     # RM-22 Step B (neutral, held OFF)
DECOUPLING_SHADOW_ENABLED = True              # decoupling shadow logging (2026-05-07)
DECOUPLING_GATE_ENABLED = False               # reserved; needs shadow-replay first
POLL_HEARTBEAT_ENABLED = True                 # per-coin per-bar poll log, logging only (2026-09-25)
TREND_15M_QUALITY_ZERO_FORECAST_AS_NO_DATA = True  # forecast 0.000 = no data, not a block (2026-09-25, p0-validation-0925)
LEADER_ALERT_ENABLED = True                   # info alert: coin held top-3 of the day 2h (backtest 69% end top-3, live 53% -> readout ROLLBACK_SUGGESTED, kept by operator 10-21 with live numbers in the text), not a buy (2026-09-27)
LEADER_EXIT_ENABLED = True                    # X-7b/X-9c: held coin top-5 of the day at +3% -> wide trail (12% since 2026-12-25), exit on losing top-10 (2026-09-28)
COOLDOWN_PERSIST_ENABLED = True               # post-exit cooldowns survive a restart (.runtime/cooldowns.json) (2026-09-28)
L3_GOAL_VALIDATOR_ENABLED = True              # L3 judged by the goal, not the 4h peak (goal_validator.py, 2026-09-29)
INCIDENT_ANALYST_ENABLED = True               # daily: where each winner was lost (incident_analyst.py, 2026-09-29)
READOUTS_ENABLED = True                       # pre-registered readouts of live changes (readouts.py, 2026-09-29)
L3_EXIT_VALIDATOR_ENABLED = True              # L3 can test exit / leader-mode keys (exit_validator.py, 2026-09-29)
TREND_SCOUT_AUTO_APPLY_REQUIRES_L3 = True     # scout edits config only on an L3 accept (2026-09-29)
TREND_SCOUT_TG_ONLY_ACTIONABLE = True         # scout writes to Telegram only for L3-backed changes (2026-10-02, scout-tg-actionable-1002-spec.md)
ML_GOAL_SHADOW_ENABLED = True                 # GOAL-label ML model scored in SHADOW at the ML gate, no decision reads it (2026-10-12, ml-goal-shadow-1012-spec.md)
ML_GOAL_GATE_ENABLED = True                  # ML hard block by the GOAL model at its nightly 7-day floor; ON since 2026-12-03 (operator), readout ML-GOAL-GATE due 2027-01-01 (ml-goal-gate-1202-spec.md)
ML_PROMOTION_GATE_ENABLED = True              # nightly ML model replaces the live one unless clearly worse (ml_promotion_gate.py, 2026-09-29)
ML_FLOOR_CALIBRATION_ENABLED = False          # per-model ML floor: SHADOW until readout ML-FLOOR-SHADOW (2026-09-29)
ML_MODEL_HOT_RELOAD_ENABLED = True            # retrained ML model picked up without a restart (2026-09-29)
MODE_RANGE_QUALITY_GUARD_ENABLED = False      # OFF by operator 2026-10-01; shadow-logged (mrq-off-1001-spec.md)
MODEL_HEALTH_ENABLED = True                   # morning-report model health: own-target AUC, input PSI, run manifests (2026-10-05, model-health-1005-spec.md)
ML_PROMOTION_MATCHED_ADMISSION_ENABLED = False  # SHADOW: ML promotion + live floor at the incumbent's admitted share (2026-10-09, ml-admission-match-1009-spec.md)
RSI_DIV_HOLD_SHADOW_ENABLED = True            # SHADOW: logs weak_exit_shadow when a 15m RSI-divergence exit has >= +0.5% (readout WEAK-HOLD-SHADOW 11-30, weak-exit-shadow-1020-spec.md)
ORDINARY_TRADE_MESSAGES_ENABLED = False       # ordinary purchase / sale messages not sent, trades still logged (2026-12-27, ordinary-messages-off-1227-spec.md)
TREND_SIGNALS_ARM = "START"                   # only this model sends trend signals; "" = choice by the last year (2026-12-27, trend-signals-1227-spec.md)
TREND_ALL_COINS_ENABLED = True                # trend signals score every Binance spot coin; outside the 93 only at >= 1 M USDT a day (2026-12-28, all-spot-coins-1228-spec.md)
TREND_SIGNALS_ENABLED = True                  # trial signals of multi-day trends with weekly learning, no position (2026-12-27, trend-signals-1227-spec.md)
IMPULSE_15M_ENABLED = False                   # impulse on 15m off, logged as impulse_15m_shadow (2026-12-27, trend-signals-1227-spec.md)
MULTIDAY_NOTICE_ENABLED = True               # information about a coin that rises for days against the market, not a buy (2026-12-30, multiday-notice-1230-spec.md)
LABELS_COINS_ONLY_ENABLED = True              # leaders of the day among coins only, without tokenized shares and stablecoins (2027-01-02, leader-labels-coins-only-0102-spec.md)
CRASH_ALERT_ENABLED = True                    # trial message when half of the watchlist lost 10% in 4 h, result after 24 h; not a buy (2026-12-27, crash-alert-1227-spec.md)
FORCED_EXIT_LABEL_ENABLED = True              # prune / rotation exits carry their real reason, not "ATR-трейл пробит" (2026-11-26, forced-exit-label-1126-spec.md)
```

---

## 12. Telegram dedup

File: `.runtime/tg_send_dedup.json`

| Report | Cooldown | Key |
|--------|----------|-----|
| RL train complete | 30 min | `train_session` |
| Top-gainer critic midday | 60 min | `top_gainer_midday_YYYY-MM-DD` |
| Top-gainer critic final | 60 min | `top_gainer_final_YYYY-MM-DD` |

Rationale: multiple worker instances were each sending independent reports.

---

## 13. Secrets

`TELEGRAM_BOT_TOKEN` and similar never go into committed files, settings, or scripts. `.claude/settings.local.json` has deny-rules matching known token prefixes as a safety rail. If a token leaks anywhere, rotate it in @BotFather immediately.

Runtime token storage: `.runtime\bot_bg_runner.cmd` (runtime-generated, gitignored).

---

## 14. Watchlist

**Since 2026-12-28 the bot watches every Binance spot coin** (operator: «включи в watchlist все монеты доступные для покупки spot»): the full list is `files/universe.py` -> `.runtime/universe/coins.json`, used by the trend signals and the menu.
The 93 coins below are the core.

Core: 93 Binance USDT coins. File: `files/watchlist.json`.

**Nine more delisted pairs removed 2026-10-01** (BAKE, SNT, MKR, LRC, MDT, OXT,
TRU, TON, PYR — status BREAK, dead 45-533 days; backup
`files/watchlist.pre_dead_cleanup_1001.json`); `DEFAULT_WATCHLIST` cleaned of them
and of RNDR/EOS/ACA. `files/watchlist_liveness.py` runs daily and puts a P1 step in
the morning report when a pair stops trading. Spec:
`docs/specs/features/watchlist-dead-1001-spec.md`.

**Delisted entries were removed 2026-08-19** (`RNDRUSDT`, `EOSUSDT`, `ACAUSDT`;
backup at `files/watchlist.pre_phantom_cleanup.json`). This is not an exception
to the rule above — the rule forbids **expanding**, and these three had not
printed a candle since 2024-07, 2025-05 and 2026-02. `RNDR` was renamed to
`RENDER` and both halves were listed, so the dead half cost a slot and nothing
else.

They were not inert. `/api/v3/ticker/24hr` **keeps answering for delisted pairs**
with a non-zero volume, so the snapshot built full feature rows for them:
`EOSUSDT` carried `tg_return_since_open = 6.79` with no candle since May 2025,
and the early ranking put it **first**. Three of ten picks were phantoms.
`phantom_filter.is_live()` now guards against the next rename — liveness comes
from the immutable label store, which is built from klines and cannot be faked
by a ticker. It fails OPEN: if more than 25% of the universe looks stale that is
a broken store, not a dead market, so the filter stands down and says so.

**The core is not expanded by hand** (metrics, models and ordinary rules are measured on it; the wider reach comes from the full list above). Until 2026-12-28 the rule read: IMMUTABLE — DO NOT EXPAND. These are the specific coins the user has access to for trading. Adding other symbols is pointless regardless of backtest results. If a top-gainer today is not in this list — that's expected and acceptable, not a bug to fix.

**Scope (operator decision #2, 2026-10-14):** this rule covers the SIGNAL BOT's watchlist only. The demo trader (`trader/`)
trades ALL pairs tradable on the Binance spot market. Its universe is `trader/runtime/trading/universe.json` (`trader/trading_universe.py`),
not `files/watchlist.json`. The signal bot's watchlist stays 93 coins and is not changed by this decision.

---

## 15. Session memory references

User's persistent memory tracks: project overview & metrics, Process Management (don't kill gpt_crypto_bot), Filter Overtightening lesson, Daily Learning Pipeline. Defer to those files for "why did we decide X" before proposing changes.

---

## 16. Maintenance of this file

**When anything in sections 2 / 4 / 5 / 7 / 8 / 11 changes — update BOTH `CLAUDE.md` and `PROJECT_CONTEXT.md` in the same commit.** They duplicate on purpose: `CLAUDE.md` is Claude's working brief, `PROJECT_CONTEXT.md` is the human-readable dossier.
