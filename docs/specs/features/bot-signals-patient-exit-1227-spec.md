# The patient exit on the bot's own signals (2026-12-27)

- **Status:** done 2026-12-27: EXIT no, SIGNAL no. Offline research in `trader/patient_exit.py`; nothing in the bot changes. **Operator, 2026-12-27:** «Да, проверить».
- **Why:** the bot sells after a median of 2.1 hours and keeps 6.7% of the multi-day rises. Holding is the only regularity confirmed so far (`wide-hold-1226-spec.md`). Would the bot's signals pay if held to the end of the rise?
- **Level:** trial, 80%. **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-06, TH-08, TH-10, TH-11, TH-12, TH-13.
- **Known before, disclosed:** `multiday-spot-md-1028-spec.md` held the bot's entries of 03-01..06-20 for 3-10 days on another trail: the loss shrank from -0.33 to -0.07 %/day, never a profit. H4: the bot's entries have no skill.
  The 2026 trades were used many times, so a pass is a reason for a forward record, not a proof. Shuffled histories are impossible: the bot's signals exist only on the real one.

## 1. Data
Real entries paired with their real exits (`execution_replay.load_events`), 2026-03-01 .. 2026-12-18, both time frames; 4h bars to 2026-12-26 00:00. Cost 0.30% a round trip for every arm. A trade still open at the end is valued at the last close.

## 2. Arms
- **CURRENT:** bought at the bot's price, sold at the bot's real exit price and time.
- **PATIENT:** bought at the same price; `p6_depth.exit_b` runs from the first 4h bar that opens at or after the signal; sold at the open it gives. While a coin is held, its later signals are skipped.
- **ORDINARY:** every coin of the present watchlist bought at the open of that same 4h bar, exit B. For this comparison the signal is also bought at that open.

## 3. Books
20 positions, each 1/20 of the capital at the moment of purchase, profit reinvested, first come first served, one position a coin. Marked at every 4h open.
Random books: the times of the patient book's purchases, a random coin that is not held, exit B, 200 draws. Basket: all watchlist coins, rebalanced, with the same mean invested share.

## 4. Two questions, two answers
**EXIT: is the patient exit better than the bot's?** All of: mean net of a patient trade > 0; the patient book grows more than the current one in at least 80% of 20 000 draws of months (paired 4h log returns); its deepest fall is not more than 10 points deeper.
**SIGNAL: do the bot's signals add anything under this exit?** Both of: signal minus ORDINARY > 0 in at least 80% of draws of months; the patient book ends above at least 80% of the random books.
- EXIT yes -> offer the operator a separate message "the trend has ended", behind a flag, with a forward record. EXIT no -> this exit is not added to the bot.
- SIGNAL no -> the gain, if any, comes from holding any coin and is said so.
Reported beside it: months, median, share of winners, without the best 2% of trades, days held, share of a multi-day rise (`p6_core.labels`) kept by each arm, entries early in a rise, growth against the basket.

## 5. Tests before the code (`trader/test_patient_exit.py`)
The first bar is never before the signal; later signals of a held coin are skipped; the book pays for each position once, keeps the money when prices stand still minus costs, never exceeds the slots; the kept share of a rise is 1 for a full hold and 0 outside; answers need every condition.

## 6. Log
### 2026-12-27 — a reporting line was wrong, found after the first run
The kept share of a rise gave a trade the whole 4h bar in which it was bought, with the jump before the purchase (26% for the bot). Reproduced by a test, fixed: a purchase or a sale counts at its own price. No condition of section 4 uses it.

### 2026-12-27 — result (code c4f2f7d, `PATIENT_EXIT.json`): EXIT no, SIGNAL no
7 072 signals, 2 140 after skipping coins still held; 38 trades open at the end. The market fell: the basket of all watchlist coins ends at x0.72.

| | bot's exit | patient exit |
|---|---|---|
| net a trade, same 2 140 signals | -0.40% | **-1.66%** [-3.65, 0.33] (80%) |
| 20 positions, profit reinvested, final capital | x0.22 (6 997 trades) | **x0.40** (766 trades) |
| deepest fall | 79% | 69% |
| basket with the same invested share | x0.97 (17%) | x0.76 (87%) |
| share of the multi-day rises kept (553 rises) | 5.8% | 63.9% |

- **EXIT: no.** The patient book loses less (better in 85% of draws, needed 80%), but a trade loses money: median -5.7%, 26% of winners, three good months of ten (April, August, September), -2.80% without the best 2%.
- **SIGNAL: no, and the signals are worse than ordinary coins.** Same bar, same exit: -0.49 pp [-0.73, -0.28] (80%), negative in 8 months of 10; the book is below all 200 books of random coins (their median x0.53).
  Entries early in a rise 10.9% against 8.8%: the lead does not turn into money.
- **Reading.** Most of the loss is the falling market, the rest is the choice of coins. Holding keeps ten times more of each rise and all of the falls between them. An exit cannot repair entries that are worse than random.
- **Decision:** no "the trend has ended" message on these signals. Do not re-test other trails on the bot's entries of 2026: X4F, MD and this test agree.
