# TA on 1d / 1w / 1M — descriptive measurement (2026-12-11)

Status: DONE. Report `docs/reports/2026-12-11-ta-long-timeframes.md`, result `docs/audit/results/TF_LONG_DESCRIPTIVE.json`.

## 1. Question

Operator, 2026-12-11: on 15m, costs eat 56–64 % of the mean bar move and a rule must be right 78–82 % of the
time to break even. Is technical analysis applicable on daily, weekly and monthly bars?

## 2. Scope

This is a measurement, not a hypothesis test.
- It computes no strategy returns and spends no α (`docs/audit/alpha_ledger.json` unchanged).
- The 2026 test window is never read: the data end at 2025-12-31 (TH-03).
- Nothing in the trader's or the signal bot's behaviour changes. Only `trader/_research_tf_long.py` is added.
- Disclosure: the script was written before this spec and its test, in the same session; the pre-commit harness
  (TH-12) required both. The output was re-run after the refactor and is byte-identical.

## 3. Method (what the tests pin)

1. **Daily close.** The close of the last 15m bar of the UTC day. A day counts only with ≥ 90 of 96 bars, and
   bars at or after 2026-01-01 00:00 UTC are dropped.
2. **Periods.**
   - 1d: consecutive days.
   - 1w: Monday..Sunday, only complete weeks (7 days).
   - 1M: calendar month, only complete months.
   - A return is taken only between ADJACENT complete periods.
3. **Universe.** Every USDT spot pair in `runtime/history_bh` and `runtime/history`, delisted included (TH-05).
   - Excluded: stablecoins and fiat (`trading_universe.STABLE_BASES`) and UP/DOWN/BULL/BEAR tokens.
   - A pair needs ≥ 60 days of 15m bars.
   - Minimum periods per pair: 365 / 52 / 24.
4. **Liquidity buckets** by median daily quote volume: BTC/ETH, rank 3–20, 21–100, 101+.
5. **Costs.**
   - Round trip = 2 × (0.10 % fee + spread).
   - Spread per side 0.01 / 0.6 / 3.3 / 11.4 bp, from `cost-calibration-mainnet-1105-spec.md`.
6. **Metrics.**
   - Cost share = round trip / median over pairs of mean |r|.
   - Break-even hit rate = 0.5 + share/2. This is the worst case, a position flipped every bar.
   - Lag-1 autocorrelation over adjacent periods only.
   - MDE %/day = 2.8 σ / √n / days-per-period (α .05 two-sided, power .80).
   - Years needed for δ = (2.8 σ / (δ·dpp))² · dpp / 365.

## 4. Tests

`trader/test_research_tf_long.py` (9 cases):
- day close and the ≥ 90-bar rule;
- the 2026 cut;
- Monday weeks and complete weeks;
- complete calendar months (February 2024);
- a gap breaks the pair;
- round trip and break-even arithmetic;
- adjacency in the autocorrelation;
- MDE and years-needed consistency;
- bucket edges.

## 5. Result

See the report. In short:
- Costs are 1–10 % of the move on 1d+, and the break-even hit rate is 50.4–55 %.
- Lag-1 autocorrelation:
  - 1d BTC −0.047 (±0.037);
  - 1w BTC +0.095 (±0.104);
  - 1M is noise.
- On BTC the MDE is ≈ 0.18–0.20 %/day at every timeframe; 0.05 %/day needs 87–107 years.
- These numbers agree with the earlier 1d+ rejections (TM, TF-ENS, XSMOM, S1, MD, DIR 1d, RV, N8).
