# LP: forward record of public leaders' positions

Date 2026-12-18. App: trader (`trader/`). Operator: «Да, запустить» (record of leader positions, no orders).
Background: `docs/reports/2026-12-18-leader-strategies.md`. Written before the first snapshot.

## 1. Question
Does the difference between the positions of past winners and past losers in a coin predict that coin against other coins over the
next day? The exchange serves no past positions, so only a forward record can answer.

## 2. Cohort (frozen)
`trader/leader_cohort.json`: 100 accounts with the largest and 60 with the smallest profit before the last month, snapshot
2026-12-18, rule of the report. Addresses only, no names. Never changed; an account that stops trading stays in the list.
**Known bias:** chosen by past profit, mostly made while BTC fell. That is no look-ahead for days after the freeze.

## 3. Recorder `trader/leader_positions.py`
- Task `CryptoBot_TraderLeaderPositions` every 15 minutes, works once per UTC hour. Flag `LEADER_POSITIONS_ENABLED`. Public
  Hyperliquid `info` requests only: no key, no order, no Telegram.
- One line per hour in `runtime/leader_positions/YYYY-MM-DD.jsonl.gz`: per account equity and positions (coin, signed size, value,
  entry, leverage); then mark, funding, open interest of every coin of the main perp dex.
- An account that did not answer is null, never "no positions". A snapshot with < 90% of the accounts answering, or without prices, is
  not written; the next run of the same hour tries again. A missed hour is never filled later.
- The cohort digest is in every snapshot; a changed cohort file stops the recorder.

## 4. The test (one look)
- Day d counts if the snapshots of hours 00, 01 of d and 01 of d+1 exist and >= 20 coins are eligible.
- For a coin, L = (leaders long - leaders short) / leaders with any position; K = the same for losers; **S = L - K** at hour 00.
  Eligible: held by >= 5 accounts of the cohort, price at both ends.
- Return: mark at 01:00 of d to mark at 01:00 of d+1 (one hour of delay). Daily IC = Spearman(S, return) across coins.
- **Primary:** mean daily IC, 95% interval, blocks of 10 days. Target effect 0.04: with an assumed daily sd of 0.2 it needs 196 days.
- **Money:** top fifth minus bottom fifth, equal weight, per unit of gross 2, minus 0.20% times the share of names replaced on each
  leg. Funding is not in it (disclosed).
- **One look at >= 200 counted days**, about July 2027; review 2027-12-18 whatever the count. Before it only counts and health show.

| verdict | condition |
|---|---|
| PROMISING | IC lower bound > 0 and money lower bound > 0 |
| SIGNAL_ONLY | only the IC lower bound > 0 |
| NOT_CONFIRMED | IC upper bound < 0.04 |
| INCONCLUSIVE | otherwise |

PROMISING leads to a paper book by a new spec, not to orders. Expectation is modest: arXiv 2608.04373 finds identity predicts
price over seconds. Reported beside, without a verdict: L alone, K alone.

## 5. Tests (before code) -- `trader/test_leader_positions.py`
1. Parsing keeps sign and size. 2. One line per hour; a repeat does nothing. 3. Failed accounts are null; under 90% nothing is
written and a later run of the hour succeeds. 4. A changed cohort stops. 5. S, eligibility and ties by hand. 6. The return starts
one hour after the signal; a missing hour drops the day. 7. Before 200 days no outcome is shown. 8. A planted effect is found,
noise is not. 9. The look is made once. 10. The file runs as a script.

## 6. Rollback
`LEADER_POSITIONS_ENABLED = False` or disable the task. Nothing else reads the store.

## 7. Journal

**2026-12-18, live.** Task registered 22:48 UTC. Snapshots of hours 22 and 23 UTC written by the task: 160 of 160 accounts, 235 coins with
prices, 116-139 s each; 65 winners and 36 losers hold positions, 165 coins are eligible. A fresh request for every eighth account with positions
gave the same coin and side for 549 of 549 positions. 1 187 trader tests green. No outcome was computed.

**2026-12-19, switched off by the operator** after the same question was answered on history (LH, NOT_CONFIRMED,
`leader-positions-history-lh-1219-spec.md`). Task disabled, flag False. No outcome was ever computed on this record; the snapshots are kept.
