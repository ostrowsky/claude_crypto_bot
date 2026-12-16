# Exits for the quiet-recovery detector (2026-12-17)

Pre-registered before any result of this study. Rules TH-01, TH-03, TH-04, TH-08, TH-12. Research only: no bot module
imports this code, no signal, no order.

## 1. Question

The quiet-recovery detector of gpt_crypto_bot (commit 0e1f9dc, `signals()`, the confirmed variant) finds trend starts
better than random entries of the same month on coins it was not designed on: early entries 18.6% vs 11-12% in
2024-2026. With its own exit the trades earn nothing over those random entries (-0.38% vs -0.36..-0.41%). Only 16% of
the early hits are held to the peak. **Does another fixed exit turn the early entry into money?**

Every exit is scored on ALL signals. Scoring only the trends that were caught is hindsight.

## 2. Data

- 15m archives `trader/runtime/history_bh` (2017-2022) and `history` (2023..2026-11-04), aggregated to 4h bars. A bar
  needs >= 12 of 16 quarters. A continuous run of bars is a segment; indicators restart at every gap.
- Ordinary USDT pairs outside the 105 pairs GPT designed on. Leveraged tokens, stablecoins, fiat, gold and wrapped
  coins excluded. Delisted pairs stay in; a trade alive at the segment's end closes at the last close (no haircut).
- Train: entries up to 2023-11-01 (60 days before 2024, so no train trade sees the test period).
  Test: entries 2024-01-01 .. 60 days before the end of data.

## 3. Detector, frozen

Daily sigma = std of 60 daily log returns, clipped to [1%, 12%]; ATR = Wilder 14 on 4h. Early bar: sigma <= 3%; fall
from the 7-day high to the 2-day low >= 3 sigma; bounce from that low 0.25-1.5 sigma; close above the last 3 closes;
higher low; first bar of its run. Signal: the next bar also has a higher low and a higher close. Fill at the next open.
Signals within 24 h of the previous kept signal of the coin are dropped. No parameter is tuned.

## 4. Exits: the current one and 12 candidates

Decided at a 4h close, filled at the next open, held at most 60 days. Trails follow the highest close since the entry;
sigma is fixed at the entry, ATR is current, floors never fall.

| name | rule |
|---|---|
| PATIENT | current: 4 ATR; after a gain of max(8%, 4 sigma) keeps 85% of it |
| A3, A6, A8 | trail of 3 / 6 / 8 ATR |
| S2, S3, S4, S5 | trail of 2 / 3 / 4 / 5 sigma |
| T5, T10, T20 | sell after 5 / 10 / 20 days; fixed stop 3 sigma under the entry |
| DL5 | close below the lowest close of the previous 5 days; fixed stop 3 sigma under the entry |
| CLX | 3 sigma trail, and sell once the gain is >= 4 sigma and the last 24 h add >= 2 sigma |

Cost 0.15% per side.

## 5. Control and measure

Control entries: bars of the same calendar month with sigma <= 3%, a higher low and a higher close, on the same pairs,
not signal bars; up to 1 500 per month, fixed seed. They use the same exit.
**Excess = mean over signals of (net of the trade - mean net of the control entries of that month).**
Intervals: bootstrap over months, 5 000 draws, 95%; also with 3-month blocks as a sensitivity.

Also reported: share of early entries and full cycles (trend >= 4 days, >= max(8%, 4 sigma), closed by a 2.5 sigma fall;
early = first third of the rise; full = sold within 24 h of the peak, keeping >= 80% of the rise, in profit), median,
win rate, days held.

## 6. Decision

1. Train: among the 12 candidates with mean net > 0 and excess > 0 take the one with the largest excess. If it is not
   above PATIENT, or none qualifies, STOP; the test stays closed.
2. Test: one look at that single candidate (k = 1), PATIENT beside it. The operator asked for this check on 2026-12-17.
   - ACCEPT: lower bounds of both the excess and the mean net > 0.
   - EDGE_ONLY: lower bound of the excess > 0, but not of the mean net. Better than random, profit not shown.
   - NOT_SHOWN: otherwise.
3. No second choice after the test. ACCEPT permits a forward shadow only.

## 7. Known limits

2024-2026 prices were seen for this detector with the PATIENT exit, and by many other studies. Signals cluster in 2023
and 2026. Coins move together, so the effective sample is nearer to the number of months than of trades. The archive
ends 2026-11-04. Rollback: delete the two research files.

## 8. Result (2026-12-17): NOT_SHOWN

Checks before the test: the detector equals GPT's code on every bar (3 015 flags, 0 differ); PATIENT equals its
"patient" exit on all 713 pre-2024 trades.

**Train**, 1 009 signals, 24 months, 182 pairs. All 12 candidates have net > 0 and excess > 0. Pick: A8, net +10.44%,
excess +4.34 pp [+0.17, +10.12] against +0.49 for PATIENT. October 2023 alone carries the pick (228 signals, +46% each).
A wider exit always earned more there: it collects the market rise that followed.

**Test**, 2024-01..2026-09-05, opened once, 1 288 signals, 32 months:

| exit | net per trade | random entries, same month | excess | median | win | early | full cycles |
|---|---:|---:|---:|---:|---:|---:|---:|
| PATIENT | -0.45% [-2.13, +1.56] | -0.28% | -0.17 pp [-0.87, +0.41] | -3.67% | 30% | 19.0% | 3.84% |
| **A8** | +4.26% [-3.29, +14.24] | +2.24% | **+2.03 pp [-0.06, +4.53]** | -6.31% | 31% | 19.0% | **0 of 48** |

The lower bound of the excess misses zero by 0.06 pp (0.40 with 3-month blocks), so the pre-registered verdict is
NOT_SHOWN. The bound is not relaxed. Half of the +4.26% is the market: random entries with the same exit make +2.24%.
11 of 32 months are positive; February, August, October, November 2024 and August 2026 carry the sum, and August 2025
to June 2026 loses every month.

A8 also works against the operator's goal: a trail of 8 ATR gives back the end of the rise, so no trade is sold within
24 h of the peak. On train the exit with most full cycles is CLX (7.4% vs 3.1% for PATIENT and 3.3% for random entries
with CLX). It was not opened on 2024-2026, and the rules allow no second choice.

Do not re-test this exit grid on these years. Forward proof of the A8 excess would need about 7 years at this spread,
so a money shadow of A8 is not proposed. What stays confirmed is the early detection (19.0% vs 12.3%).
Results: `docs/audit/results/RECOVERY_EXITS_TRAIN.json`, `RECOVERY_EXITS_TEST.json`.
