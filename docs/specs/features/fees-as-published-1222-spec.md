# Growth of protocol fees as published that day: multi-day trades against same-position bars (2026-12-22)

Goal (operator, 2026-12-16): enter a multi-day rise at its start, leave at its end. Operator's "yes, check" of 2026-12-22 covers one money look
on the archived snapshots. Written before any relation between fees and prices was computed. No order, no key, no download, no change of the bot.

## 1. Why the archived snapshots only
Today's DefiLlama history is rewritten (`protocol-fees-feasibility-1222-spec.md`). Copies of `/overview/fees` kept by the Internet Archive cannot be:
each holds the fees of the last 7 and 30 days as shown on that day. 42 of them, 2023-05-25..2025-04-28, precede ordinary bars we have.

## 2. Rule (one, fixed)
- growth = ln((7-day fees / 7) / (30-day fees / 30)) from the snapshot, both sums > 0; all fee sources of a coin are added.
- **Selected** = the top third of the coins of that snapshot by growth; the **rest** = its other coins.
- Entries: ordinary bars (every 11th 4h bar, not within 6 bars after a P6 signal) from the next UTC day after the snapshot, for 7 days. A bar
  belongs to the latest snapshot. 7 days was chosen for freshness; the power of 7 and 14 days is the same. 14 days is printed beside and decides nothing.

## 3. Money and criterion
Exit B, costs 0.3% a trade, minus the held equal-weight market over the same bars; each entry minus the mean of its 20 nearest ordinary bars of the
same month and other coins by turnover, distance from the low, age and volatility (`p6_null`). 95% intervals, whole months resampled.
**PASSED** if all hold, otherwise **NOT_PASSED**:
1. selected minus same-position bars: lower bound > 0;
2. selected minus rest, each net of its same-position bars: lower bound > 0;
3. (1) keeps a positive mean when the 7-day return before the entry is added to the matching (fees in USD grow with the price);
4. selected and rest differ from their controls by at most 0.10 sd on each of the four variables.
Fewer than 1 000 entries or 12 months is a data fault, not a result.

## 4. Limits known before the run
- Detectable effect (80% power, random selection) 1.03 pp for the selected, 1.07 pp for selected minus rest: a smaller effect can be missed, so
  NOT_PASSED means "above the interval's upper bound is ruled out", not "refuted".
- The prices of 2023-2025 were read many times; only the fees are new. A pass is a reason to record fees forward and to ask for a further look,
  never a proof. 2026 is not read. After NOT_PASSED no other window, share, ratio or lag of this feature is tried on these snapshots.
- The link coin - fee source is today's: a protocol deleted since then is missing.

## 5. Results
