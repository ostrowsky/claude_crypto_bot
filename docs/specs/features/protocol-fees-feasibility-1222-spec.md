# Protocol fees as a source: is a money test possible at all? (2026-12-22)

Goal (operator, 2026-12-16): enter a multi-day rise at its start, leave at its end. Operator's "yes, check" of 2026-12-22 covers this feasibility
step only. **No relation between fees and prices or returns is computed here.** Thresholds written before coverage, revisions or power were seen
(the availability of the endpoints and the format of three archived files were looked at). No key, no order, no change of the bot.

## 1. Data
- DefiLlama, free public API: daily fees in USD of every protocol and chain (`/summary/fees/<slug>`), current list (`/overview/fees`).
- Old answers of `/overview/fees` kept by the Internet Archive, 2022-11..2026-12: each has the fees of 7 and 30 days as published THAT day.
- Value locked is not used: in USD it mostly repeats the token's price.

**Coin of a protocol:** the token id DefiLlama gives (the parent's for a version, the chain's for a chain); the same ticker on Binance (a 1000 / 1M
prefix is removed) AND the token's price at the coin's last bar within 10% of ours, which excludes namesakes. All fee sources of a token are summed.

**Feature (one, fixed):** growth = ln(mean daily fees of the last 7 full days / mean of the last 30 full days), both > 0.

## 2. Questions and limits
1. **Coverage.** Coins with a growth value: >= 60 in all, and on average >= 40 at once per week, 2023-01..2025-10.
2. **History rewritten?** Archived snapshots at least 7 days apart, growth as published then against growth recomputed from today's history for
   the same day (one common shift of 0-2 days, chosen by the smallest median difference, aligns the definitions of "last 7 days"):
   - then-top-third coins that are still in the top third: >= 80% (chance is 33%);
   - median rank correlation over snapshots: >= 0.85;
   - of the coins today's history shows for that day, present in the snapshot of that day: >= 70% (the rest was filled in later).
3. **Power.** A random third of coin-weeks among the covered coins (never the real growth), exit B, minus same-position bars (`p6_null`),
   months clustered: detectable effect (80% power, 95%) <= 1.0 pp, for the selected and for selected minus rest. Mean of 20 random draws.

**GO** = all limits hold: a money test may be proposed to the operator, with its own spec. **STOP** otherwise. A stop is about the source, not
about the idea. Limits are not moved after the run.

## 3. Results
(after the run)
Before the run: 209 Binance coins got a token and its fee sources, 28 candidates were refused by price (namesakes such as WIF, ALT, XAI). The first
download kept 3 of 50 archived snapshots because the archive sends them packed; fixed with a test, all 50 are on disk.
Run 1 was wrong and is replaced: chains had other numbers in the old snapshots, so BTC, ETH, SOL and about 15 more coins counted as absent, and
number 1 meant both Bitcoin and Uniswap. Chains are now matched by name (test `TestSource`). Limits unchanged. Run 1: top third kept 79%, rank
correlation 0.73, present then 54%.
