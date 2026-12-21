# P6 on data it has not seen (2026-12-18)

Pre-registered before any result of this study. Plan approved by the operator on 2026-12-18. Rules TH-01, TH-03, TH-04,
TH-05, TH-08, TH-12. Research and a paper journal only: no order, no Telegram, no change of the signal bot or the
executor. Nothing is read from or written to `gpt_crypto_bot`; the rule below is our own implementation.

## 1. Question

Operator's goal: enter a multi-day rise at its start, leave at its end. The P6 entry finds starts more often than entries
of the same coin shifted by 7-60 days (15.7% vs 9.1% in our review of 2026-12-18), but its mean trade is not positive,
and every price/volume filter on the same archive failed. So the rule is frozen and gets three kinds of new data: new
time (journal), new coins (never on Binance spot), new information (other venues, futures, aggressive buying).

## 2. The rule, frozen

4h UTC bars. Decision on closed bars, fill at the open of the next bar, cost 0.15% per side. `sd` = std of 60 daily log
returns (UTC closes), clipped to [1%, 12%], known from the daily close on. `atr` = Wilder 14.
For bar j: `bottom` = lowest of close j and the 11 closes before it; `drop` = ln(highest of the 42 closes that end 12
bars before j / bottom); `gain` = ln(close j / bottom); `higher` = low above the previous low;
`up` = higher and close above the 3 previous closes.

- **Quiet setup**: up, sd <= 3%, drop >= 3 sd, 0.25 sd <= gain <= 1.5 sd, first bar of its run; the next bar must have a
  higher low and a higher close. The watch starts after that next bar.
- **Turn / base setup**: up, gain <= 1.5 sd, and either (drop >= 2.5 sd and 0.4 sd <= gain <= 1.25 sd) or (close above
  the 12 previous closes, whose range is <= 1.5 sd); first bar of its run. The watch starts after this bar.
- **Watch**: one at a time per coin. Virtual buy at the next open, ended by the trail below; the next watch may start no
  earlier than 6 bars after this one started and 1 bar after it ended.
- **Confirmation** 3 bars after the watch start: at least 2 of the 3 closes, the last one included, above the virtual
  buy price, and the last low above the low two bars earlier. Signal = buy at that open. Otherwise the watch expires.
- **Exit**, first of:
  - trail: close below max(highest close since the buy - 4 atr; and, once that highest close reached
    buy x max(1.08, e^(4 sd at the buy)), buy + 85% of the rise). The floor never falls.
  - zone: the running rise (from the causal swing low, reset by a fall of 2.5 sd) is >= 24 bars old and
    >= max(8%, 4 sd of its low); the buy lies after that low and inside its first log-price third so far; the close keeps
    >= 80% of the rise and the sale is profitable after costs.
- A hole in the bars ends the segment: an open trade is closed at the last close (marked `cut`). A trade still open at
  the end of the data is excluded and counted.

Deviation from the approved plan, decided before any result: the "A" delay of the trail is left out. Its exact rule is
not in this repository, and in the review it changed the mean trade by -0.04 pp.

## 3. Measures and control

- **Rise (label, hindsight)**: swing low to highest close before a fall of 2.5 sd; >= 24 bars, >= max(8%, 4 sd).
- **Early**: the buy is after the low, inside the first third by time of crossing and by price. Signals after the last
  confirmed swing point are `unknown` and excluded.
- **Net**: after costs, all closed trades.
- **Delayed control**: the same coin, 5 entries at uniformly drawn 42-360 bars after the signal, the same exit. Draws
  come from a hash of the coin and the signal time, so they cannot be chosen later. A draw outside the segment is dropped.
- **Month control** (added after the first stage-0 run, before any journal or new-coin data): 5 random bars of other
  coins in the same calendar month, from a fixed pool (60 bars per coin and month, chosen by a hash), the same exit.
  The delayed control compares different market periods and its month-to-month noise is large; this one removes it.
- **Paired difference** = signal minus the mean of its controls. Interval: bootstrap of whole calendar months, 20 000
  draws (`n_common.cluster_ci`); the journal uses ISO weeks in blocks of 4.

## 4. Stage 0: own data

`trader/runtime/history_bh` + `history`, 15m to 4h (a bar needs >= 12 of 16 quarters), ordinary USDT pairs, delisted
included. These prices were seen in many studies, so this is an implementation check, not evidence.
**Gate:** the early share of signals minus controls has a 95% lower bound > 0. Otherwise stop. No parameter is tuned
toward the review's numbers.

## 5. Stage 1: new time (journal)

`trader/p6_journal.py`, flag `P6_JOURNAL_ENABLED`, every 4 hours, public GET only. All spot USDT pairs of the trader's
universe. Own append-only store of 4h bars per coin starting with 1 000 bars; signals are recomputed from the whole store
by the same code as stage 0, and a signal that was logged but no longer appears (or the reverse) is an ANOMALY. Ledger
with a hash chain: start, signal (with the observed lag and the raw stage-3 inputs at that time), exit, miss.
Status shows counts and health only. No return and no early share before the look.

**One look**, when all of these hold: >= 4 300 signals with a known outcome (section 8), >= 40 weeks since the start. A
signal counts as resolved once it is 360 bars old (the whole range of its delayed controls) and its label is known.
Main measure: early share minus the month control, pool built from the journal's own bars. CONFIRMED: lower 95% bound
> 0. NOT_CONFIRMED: not above zero, and the upper bound is below the stage-0 effect. INCONCLUSIVE: otherwise. Net, the
delayed control and their intervals are printed beside it; the look cannot call the rule profitable. Review 2027-12-18.

## 6. Stage 2: new coins

Coins with a live USDT spot market on OKX or Bybit whose ticker never had a Binance spot pair in any quote (archive
listing + exchangeInfo). Out: stablecoins, fiat, leveraged and wrapped tokens, gold, tokenised stocks and funds.
A multiplied ticker (1000CAT) counts as the same coin; a ticker with "USD" inside or ending in 3L / 5S is out.
Found in the downloaded list before the look and removed: STETH, METH, BBSOL, OKSOL, JITOSOL (staked), AEDZ, AUDM, BRL1,
USAT (pegged), NEIROCTO (Binance's NEIRO).
Venue = the larger 24h turnover on the day of the download. All 4h candles the venue serves, up to the download.
A signal (and a control) counts only if the mean daily turnover of the 30 days before it is >= 1 M USDT.
Delisted coins are not served: absolute returns are biased up, so the verdict uses only the paired difference.

**One look, nothing tuned.**
- CONFIRMED: lower 95% bounds of both the early-share and the net difference > 0.
- PARTIAL: only the early share. Stage 3 is allowed.
- NOT_CONFIRMED: otherwise. Stage 3 is not run.
- TOO_FEW replaces NOT_CONFIRMED while the upper bound of the early-share difference still includes the stage-0 effect
  (the data cannot tell "no effect" from "the same effect"). Stage 3 is allowed. The month control is printed beside.

## 7. Stage 3: new information

Does it tell the profitable P6 signals from the rest? Signals of stage 0. Three sources, one attempt each, order S1, S2,
S3. `t` = the fill time; only bars closed by `t` are read.

| source | features |
|---|---|
| S1 other venues (Coinbase USD hourly summed to 4h, Upbit KRW 4h) | Coinbase premium to Binance minus the same premium of BTC; its 1-day change; ln(Coinbase/Binance turnover, 24h) minus its 30-day mean; the same three for Upbit |
| S2 futures (Binance metrics + funding) | ln change of open interest over 1 and 3 days; mean funding over 3 days; 1-day ln change of the top-trader position ratio; ln account ratio minus its 7-day mean; mean ln taker ratio over 1 day |
| S3 aggressive buying (Binance spot 4h) | taker-buy share of turnover over 12 h, 1 day, 3 days, each minus 0.5; 1-day share minus its 14-day mean; that deviation when the day's return is <= 0, else 0; ln(trades per bar, 1 day / 14 days) |

A premium beyond 25% means another asset under the same ticker: missing. Metrics rows are used 5 minutes after their stamp (PIT finding of DPOS). A missing value inside a source becomes the
training mean; a signal with no feature of the source is outside the comparison, in both arms.

Model: one ridge regression per source, lambda 100, features standardised and clipped to +-5 on the training set, target
= net clipped to its training 1st-99th percentile. Training: trades closed before 2024-01-01 (S2 from 2021-12). Test:
signals of 2024-2025. Selected = score >= the training 2/3 quantile. Fewer than 500 training or 1 000 test signals:
TOO_FEW.

A source **passes** if all hold on the test:
1. net of the selected minus net of the others: lower bound > 0 at alpha 0.05/3;
2. net of the selected minus the expected net of a random choice of equal size from the same month and the same tercile
   of sd (training cuts): lower 95% bound > 0;
3. mean net of the selected > 0, and above all signals in 2024 and in 2025 separately;
4. share of selected signals whose rise from the buy to the peak is >= 30% (early ones) not below all signals.

A source that passes may get one look at 2026, only after a separate yes of the operator, then a forward shadow.
None passes: entry selection for P6 is closed, P6 stays an information signal, and a fourth source needs a new spec.

## 8. Power (fixed before the looks)

Stage 0 gives the variance, `p6_core.need` the count at alpha 5% and power 80%. With the delayed control the clustered
variance is 39 times the simple one (the two sides sit in different market periods): 10 700 signals for the stage-0
effect, 42 800 for half of it. With the month control, 2024-2026 only: 4 240 for the full effect of 7.2 pp, 17 000 for
half. The journal therefore uses the month control and the full effect; a much smaller effect ends INCONCLUSIVE.
(First draft: half of the effect, delayed control. Changed after the stage-0 variance, before any journal or new-coin
data.) Stage 3: the review measured an error of about 0.30 pp for "best third minus rest", so effects below ~1 pp
will usually be missed; "does not pass" is then "not shown", not "refuted".

## 9. Files, rollback

`trader/p6_core.py` (rule, labels, controls), `trader/p6_journal.py`, `trader/run_p6_journal.cmd`,
`trader/p6_newcoins.py`, `trader/p6_features.py`, `trader/experiment_p6_newdata.py`; tests `trader/test_p6_*.py`; results
`docs/audit/results/P6_*.json`. Data in `trader/runtime/`. Rollback: `P6_JOURNAL_ENABLED = False`; the rest never runs by
itself.

## 10. Results

### Stage 0 -- PASS (2026-12-18, `docs/audit/results/P6_STAGE0.json`)

697 pairs, 24 282 signals, 2018..2026-11.

| | signals | delayed control | month control |
|---|---|---|---|
| early share | 15.7% | 9.0% (+6.7 pp [+3.6, +10.1]) | 8.5% (+7.2 pp [+5.4, +9.2]) |
| net per trade | +0.07% [-1.20, +1.48] | -0.19% (+0.27 pp [-1.17, +1.86]) | +0.45 pp [-0.05, +0.93] |

Full cycles 3.1% vs 1.7%. Median trade -4.5%, 33% positive. Since 2024: early 15.1%, net -0.62% [-2.36, +1.38]. The
numbers match the review of 2026-12-18 without any tuning. The rule finds starts; money is not shown on either control.

### Stage 2 -- PARTIAL (one look, 2026-12-18, `P6_NEWCOINS.json`, reproduced)

145 OKX / Bybit coins, 108 with signals, 1 321 signals (1 101 of them since 2024).

| | signals | same coin later | month control |
|---|---|---|---|
| early share | 15.3% | 7.9% (+7.4 pp [+4.4, +10.8]) | +6.6 pp [+4.7, +8.5] |
| net per trade | +0.04% [-1.40, +1.63] | +0.95 pp [-0.81, +2.85] | +0.48 pp [-0.80, +1.73] |

The entry is a property of the market, not a fit to Binance coins: the effect has the same size as at home. Money is not
shown. Only coins still listed are served, so the absolute net is biased up.

### Stage 3 -- 0 of 3 sources pass (one look each, 2026-12-18, `P6_S1/S2/S3.json`, reproduced)

Test 2024-2025; selected = score above the training top-third cut.

| source | train / test / selected | net selected | net all | selected minus rest (98.3%) | minus random, same month and sd |
|---|---|---|---|---|---|
| S1 Coinbase, Upbit | 4 637 / 5 754 / 2 037 | -0.79% | -0.55% | -0.38 pp [-1.38, +0.81] | -0.12 pp [-0.60, +0.40] |
| S2 futures | 4 028 / 8 052 / 2 604 | -1.08% | -0.46% | -0.91 pp [-2.82, +0.79] | -0.05 pp [-0.61, +0.42] |
| S3 aggressive buying | 9 367 / 10 090 / 3 030 | -0.52% | -0.49% | -0.05 pp [-1.69, +1.77] | +0.13 pp [-0.61, +0.89] |

No source is better in both years, no selected group has a positive mean. Against a random choice in the same month and
volatility the upper bounds are +0.4, +0.4 and +0.9 pp: an effect of the size that would cover the losses is excluded
for S1 and S2, a small one is not. 2026 stays closed for all three.
Known weakness, found before the look and left as registered: `buy_divergence` is always 0, because a P6 signal never
follows a falling day, so S3 had five working features.

**Decision by the stop rule:** entry selection for P6 is closed. The journal runs to its look; P6 stays an information
signal. A fourth source needs a new spec and the operator's decision.

**Correction 2026-12-21:** the early share of stages 0 and 2 is explained by P6 buying near a recent low (15.8% on shuffled bars);
see `docs/reports/2026-12-21-independent-review-p6-plan.md`. The numbers stand, the reading "finds starts" does not.
