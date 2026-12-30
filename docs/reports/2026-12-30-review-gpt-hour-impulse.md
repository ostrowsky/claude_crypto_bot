# Review: GPT's ensemble P6 + ABCDE + H1 Impulse (2026-12-30)

Source: the two reports pasted by the operator. GPT's project, files and commits were not opened; everything below is arithmetic on the numbers of the reports, plus a replay of the described rule on public 1h candles of one coin (TH-01, TH-08, TH-10, TH-12, TH-13).

**Verdict: H1 is not a useful detector yet. Its added catch is the number of purchases, and its own filters so far thin the signals out as chance would.** GPT's decision not to deploy is right; its headline ("ensembling makes sense") is not supported.

| From the reports | signals added to P6 | early share of the added ones | full cycles per 1 000 | extra cycles | share of H1's signals kept | share of H1's extra cycles kept |
|---|---|---|---|---|---|---|
| P6 + ABCDE | - | 16.1% | 28.9 | - | - | - |
| H1 | 41 828 | 10.3% | 17.9 | 517 | 100% | 100% |
| H1 confirmed after 2 h | 16 202 | 9.6% | 15.8 | 180 | 38.7% | 34.8% |
| H1 only after a P6 observation | 5 435 | - | - | 66 | 13.0% | 12.8% |

Derived: early share and cycles of the added signals = (ensemble total - P6 total) / added signals, so rounded.

1. **No random baseline for the catch.** +204% signals give +90% cycles. In our test of the same day (`start-partner-1230-spec.md`) random coins in place of the partner raised the catch of START from 18% to 26%, the model to 29%. GPT itself notes that the gain was not controlled.
2. **Both filters are chance thinning.** See the last two columns. Confirmation does not raise the quality, it lowers the number.
3. **H1 is worse than ordinary coins of the same hour:** -0.66 pp in 72 h, 95% interval below zero, 0 of 20 histories. This is a stable negative property, not noise to be filtered.
4. **The target needs 2.7 times more extra cycles per signal** (414 / 12 550 against 517 / 41 828). None of our filters removed more false signals than all signals (54 / 54, 28 / 28, 69 / 68, 37 / 37%).
5. **STRK is described wrongly.** The rise began on 12-13 at 0.0364. At 0.0571 on 12-29 the coin was 57% above the low. The same rule as I read it fires on STRK at least 8 times from 12-03 on, among them 12-14 19:00 at 0.0419 (then +2% in 72 h) and 12-15 at 0.0468 (then -12%). "25 hours before P6" is about the last leg only.
6. **P6 + ABCDE itself loses since 2024: -0.74% a trade.** ABCDE +2.18% rests on part of 312 trades and 6 full cycles; without an interval and a comparison with the coins of the same hour it is not evidence.
7. 2024-26 has now been read for H1, so these years can no longer be its final test.

## Task for GPT
1. **Baseline first.** Replace H1's signals by the same number of (a) other eligible coins at the same hour, (b) the same coin 7-60 days later; 100 draws each. Report the gain of starts and full cycles of P6 + H1 against P6 + random. Go on with H1 as an entry only if it is above at least 80 of 100 in both, in 2020-21 and in 2022-23 separately.
2. **One split fixed beforehand:** the first H1 signal of a rise (no H1 in the 14 days before, price at most 20% above the 30-day low) against all later ones. This is the only place where H1 could be early.
3. **H1 as a warning.** It is reliably worse than the market for 72 h: compare P6 signals with an H1 impulse in the last 24 h against the other P6 signals, and a purchase put off by 72 h. Choose on 2020-21, check on 2022-23.
4. **Rule for any filter:** false signals removed minus all signals removed >= 15 points, and cycles kept above random thinning of the same size in 80 of 100 draws. Without it do not train the third model further.
5. Correct the STRK case: all H1 signals since 12-01, not one.

**Correction, 2026-12-30:** the threshold of 15 points in item 4 of the task was my error: with 10% early signals even a perfect filter that removes 70% of them gains 8 points. Use the share of what a perfect filter of the same size could reach (at least 25%) and random removal of the same months.
