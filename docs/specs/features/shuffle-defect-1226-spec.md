# The shuffled-history control was predictable; a fair one, and the verdicts it touched (2026-12-26)

- **Status:** pre-registered re-judgement. Offline research in `trader/fair_game.py`; nothing in the bot changes. **Truth harness:** TH-01, TH-03, TH-04, TH-08, TH-10, TH-11, TH-12, TH-13.
- **Trigger:** in `entry-model-1226-spec.md` a model trained and tested on shuffled histories "earned" +6.4..+8.0 pp a trade over the same day's coins in all ten. Nothing should be predictable there. So the control was wrong, not the market generous.

## 1. The defect
`gpt_models.shuffle` permutes single 4h bars inside 60-day blocks. In real prices a move is partly undone by the next bars, within hours. After the permutation the move and its undoing lie days apart, so a coin that fell "without its rebound" later gets the rebound. The model buys exactly these coins: volatile, fallen in the last week.
Measured on 4 925 coin-blocks of 2019-23, returns minus the block mean: two halves of a block made of random bars correlate at **-0.21**; of random days -0.12; of random 5-day pieces -0.03. The first and the second half in the true order: +0.02. Not a matter of rare spikes (without bars above 20%: -0.22).

## 2. The fair history
Log return of a bar = market (equal-weight mean of all pairs at that bar) + own part. Each part gets a random sign: one sign a bar for the market, common to all coins; one a coin and bar for the own part. Then ln cosh of both parts is subtracted, so the expected simple return of every bar is exactly zero given the past.
Sizes of moves, volatility clusters, turnover, listing dates and the common market stay real. Highs and lows keep the wicks of the bar (mirrored when its direction changes). Worlds 1001, 1002, ... of `gpt_models.shuffle`.
On such a history no rule has an expected gain before costs, so a money advantage over the same bar has expectation zero.

## 3. What is judged again, fixed before the numbers
No new look at real data: real results are the recorded ones; only the control is replaced.
1. **Check of the control:** the entry model (REAL_only arm, trained and tested on the fair history), 5 worlds: mean edge within 2 standard errors of zero. If not, the control is not used and section 3 stops.
2. **`trend-picker-1225`**, 2024-25, START arm: the objection "three of five shuffled histories give more money" is withdrawn if the real +0.86 pp is above at least 4 of 5 fair ones. The other objection (without the 5 best trades nothing is left) stands in any case.
3. **`alert-cascade-1226`**, 2020-23: Q1 and Q3 by their own rules against 5 fair histories. Q2, Q4, Q5 did not hang on the control alone.
4. **`wide-hold-1226`**, 2018-23: rank of the money against 20 fair histories, limit 80%.
A withdrawn objection does not make a rule accepted. It goes back to the operator as "open", with what is still against it.

## 4. Tests before the code (`trader/test_fair_game.py`)
World 0 is untouched; the same world repeats; the mean simple return over many worlds is zero; random halves of a block do not correlate even when the source bounces; the size of moves stays; the market sign is common to all coins; high >= open, close >= low.

## 5. Log
