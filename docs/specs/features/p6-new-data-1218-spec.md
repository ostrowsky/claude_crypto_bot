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

**One look**, when all of these hold: >= 1 500 signals with a known outcome, >= the number from the power rule
(section 8), >= 26 weeks. CONFIRMED: lower 95% bound of the early-share difference > 0. NOT_CONFIRMED otherwise. Net and
its interval are printed beside it; the look cannot call the rule profitable. Review date 2027-12-18.

## 6. Stage 2: new coins

Coins with a live USDT spot market on OKX or Bybit whose ticker never had a Binance spot pair in any quote (archive
listing + exchangeInfo). Out: stablecoins, fiat, leveraged and wrapped tokens, gold, tokenised stocks and funds.
Venue = the larger 24h turnover on the day of the download. All 4h candles the venue serves, up to the download.
A signal (and a control) counts only if the mean daily turnover of the 30 days before it is >= 1 M USDT.
Delisted coins are not served: absolute returns are biased up, so the verdict uses only the paired difference.

**One look, nothing tuned.**
- CONFIRMED: lower 95% bounds of both the early-share and the net difference > 0.
- PARTIAL: only the early share. Stage 3 is allowed.
- NOT_CONFIRMED: otherwise. Stage 3 is not run.
- TOO_FEW replaces NOT_CONFIRMED when there are fewer signals than the power rule (section 8). Stage 3 is allowed.
  (Clarified before the download: a lower bound above zero does not need a minimum count, a failure to see one does.)

## 7. Stage 3: new information

Does it tell the profitable P6 signals from the rest? Signals of stage 0. Three sources, one attempt each, order S1, S2,
S3. `t` = the fill time; only bars closed by `t` are read.

| source | features |
|---|---|
| S1 other venues (hourly Coinbase USD, Upbit KRW) | Coinbase premium to Binance minus the same premium of BTC; its 1-day change; ln(Coinbase/Binance turnover, 24h) minus its 30-day mean; the same three for Upbit |
| S2 futures (Binance metrics + funding) | ln change of open interest over 1 and 3 days; mean funding over 3 days; 1-day ln change of the top-trader position ratio; ln account ratio minus its 7-day mean; mean ln taker ratio over 1 day |
| S3 aggressive buying (Binance spot 4h) | taker-buy share of turnover over 12 h, 1 day, 3 days, each minus 0.5; 1-day share minus its 14-day mean; that deviation when the day's return is <= 0, else 0; ln(trades per bar, 1 day / 14 days) |

Metrics rows are used 5 minutes after their stamp (PIT finding of DPOS). A missing value inside a source becomes the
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

## 8. Power rule (fixed before the looks)

n = required signals for the early-share difference: effect = half of the stage-0 difference, alpha 5%, power 80%, with
the stage-0 ratio of the month-clustered to the simple variance as the design effect (`n_common.required_n` for the
simple part). Stage 3: the review measured an error of about 0.30 pp for "best third minus rest", so effects below ~1 pp
will usually be missed; "does not pass" is then "not shown", not "refuted".

## 9. Files, rollback

`trader/p6_core.py` (rule, labels, controls), `trader/p6_journal.py`, `trader/run_p6_journal.cmd`,
`trader/p6_newcoins.py`, `trader/p6_features.py`, `trader/experiment_p6_newdata.py`; tests `trader/test_p6_*.py`; results
`docs/audit/results/P6_*.json`. Data in `trader/runtime/`. Rollback: `P6_JOURNAL_ENABLED = False`; the rest never runs by
itself.

## 10. Results
