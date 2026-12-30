# Ideas of a separate author, judged on the championship bench (2026-12-29)

- **Status: ROUNDS 1 AND 2 CLOSED, NONE_PASSED (2026-12-29)**: 0 of 7 and 0 of 2. Rules written while the author was still working, before any idea was read. Offline research in `trader/`; nothing in the bot changes. Rollback: not needed.
- **Operator, 2026-12-29:** «запусти субагента генерирующего новые идеи, с учетом проверенных ранее и пропускай их через этот стенд как независимый ревьюер».
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%. **Only data before 2024 is read.**

## 1. Roles
**Author** (subagent): invents and specifies ideas from the record of closed tests; runs no test, computes no outcome. **Reviewer** (main session): accepts or refuses every idea in writing before any result, writes tests and code, runs and judges. The author gets no results before the round is closed.
Limit of the independence: both are the same model and both know the summary of the championship on 2020-23. A pass is therefore a reason for a look at new data, never a proof.

## 2. Review on paper, before the code
An idea is refused if any answer is no; the reason is recorded.
1. Is everything known at the close of the signal bar, publication delays included?
2. Is it more than another threshold, window or mix of a closed line?
3. Is there a cause that could outlive a 0.30% round trip?
4. Is it one exact variant? An unclear detail is settled by the reviewer before the run and written down.
5. Is the data on disk, with delisted coins, for all of 2020-23? A shorter or narrower source is accepted only if at least 3 of the 4 years and 25 signals in each of them remain; START + B is then taken on the same coins and dates.
6. Can the control histories test it? If not, a control that can is named before the run.

## 3. Bench and judgement
As in `championship-1228-spec.md`: same coins, cost 0.30%, purchase at the next open, 2020-23, excess over all eligible coins at the same moments, 20-slot books. A new entry, filter or training target is played with exit B, a new exit with START: **one pair for each idea**.
A pass against START + B needs all of: 1. P(gain > 0) >= 80%; 2. larger in at least 3 of 4 years; 3. net > 0; 4. excess without the best 1% not smaller; 5. the book better on average and in at least 3 of 4 years; 6. at least 25 signals a year; 7. z larger than the best z among **all ideas of the round** in at least 4 of 5 fair histories (1001-1005);
8. the gain stays positive without its best year (in place of the choice by three years: nothing is chosen here). With 3 years of data: 2 and 5 need all three.
Every idea run counts in condition 7, those of later rounds too. For a filter also: all signals removed next to false signals removed.
A pass = a proposal of one look at 2024-26, the operator's decision. No tuning after a result, no second variant of a failed idea on these years.

## 4. Decisions on paper
Seven ideas came; all seven answer yes to the six questions of section 2 and are run together. Facts about the data were checked by the reviewer (638 perp files, day turnover in USDT, same day boundaries as spot; 52 of 258 perp files have missing days).
**An error of the author, found before the run:** the +0.40 pp of random coins at START's bars is already minus the market of the same moments, so it is not "pay for guessing the market"; it comes from the coin-specific sale of exit B. The "+11.3 pp of the better half" is hindsight. The expected sizes of OWNRISE and WITHIN are therefore too high; the ideas stay testable.

`g` = the coin's own bar return = log return minus `mc`, the log of one plus the mean clipped return of all eligible coins; `u` = its running sum.

| Idea | Kind | Rule as run | Settled by the reviewer |
|---|---|---|---|
| OWNRISE | training target | START's target (first third of a rise) on the own path instead of the USDT price; market = the core coins, five or more | the fill is the close of `j` on that path |
| OWNTRAIL | exit | trail on `u`: width 4 then 6 (after three rising values and +2 widths) times ATR / price times `rho` = sd(g) / sd(return) over 180 bars, within 0.3-1.5; safety 8 ATR below the highest USDT close; 540 bars | the wider step is applied before the sale check of the same bar |
| ABSORB | filter | return = a + b * net aggressive buying + d * market over 180 bars ending 18 bars ago; keep if the sum of the last 18 residuals is above zero | no demand data: passes |
| SPOTLED | filter | skip if the 3-day ratio of perp to spot turnover is above its ratio of the 30 days before; closed UTC days only | a day is missing only if it has no bar; missing: passes |
| WITHIN | loss | QuerySoftMax inside a bar, 20 coin-specific inputs, score minus the log mean of the bar | bars below ten coins give no signal; plain boosting with 10 leaf steps (default 100 is 7 times slower; correlation 0.987 on artificial data) |
| ONEVOTE | weights | one rise = one vote, 24 bars without a start = one vote, every quarter equal | blocks are cut by the calendar inside a stretch |
| PEERCONF | filter | keep if the median own 18-bar strength of the ten most correlated coins is above zero | fewer than five peers: passes |

Models: mean of five seeds, floor by the live formula, everything else as START.

**Conditions added for single ideas (all needed for a pass).**
- OWNRISE, WITHIN, ONEVOTE: the mean excess also above BAG + B, else the five seeds are the reason and not the idea.
- ABSORB, SPOTLED: the gain above at least 4 of 5 runs with the coin's own turnover data moved in a circle by 180 days or more (real prices). SPOTLED can do nothing in fair histories, so this is its real control.
- PEERCONF: the gain above at least 4 of 5 runs with ten random coins as peers; fair histories have no themes.

Reported, not judged: core and other coins, coins that ended before 2024 and coins that did not; for filters the mean excess of kept and skipped signals.
**Check of the bench:** in every history START + B must equal the card of the championship to 1e-6, otherwise the run stops.

## 5. Tests before the code
`trader/test_idea_round.py`: own returns are zero for a coin that moves with the market and never cross a gap; the own label ignores a common rise and finds an own one; OWNTRAIL holds through a common fall, sells on an own fall, obeys the 8-ATR safety and the time limit, and reads no later bar; ABSORB, SPOTLED and PEERCONF do not change when later data change, pass without data, and answer correctly in a built example; votes sum to one for a rise and are equal for quarters; WITHIN scores do not depend on a shift common to a bar; the verdict needs every condition.

## 6. Log
- 2026-12-29: rules committed (413b8f9) before the list was read. List received, decisions written, no result known.
- 2026-12-29: before any result: a wrong path would have left SPOTLED without data and silent; found by a data check, fixed, the run now stops if no turnover data is found.
- 2026-12-29: single run on code 0ad9bd7, real history and five fair ones; START + B equal to the championship card in all six.

## 7. Result of round 1
2020-23, pp a trade, 80% intervals. START + B: excess +1.30, without the best 1% +0.38, net +1.84%. File `docs/audit/results/IDEA_ROUND_1.json`.

| Idea | gain over START + B | years better | without the best 1% | net | book, log a year | own control | verdict |
|---|---|---|---|---|---|---|---|
| SPOTLED | +0.13 [-0.03, +0.29], P 85% | 4 of 4 | +0.42 | +2.34% | +0.077 | below 5 of 5 shifted (+0.19..+0.40) | fails: control, fair 1 of 5 |
| PEERCONF | +0.04 [-0.32, +0.49], P 55% | 1 of 4 | +0.50 | +1.44% | +0.029 | above 1 of 5 random peers | fails |
| ABSORB | -0.16 [-0.41, +0.13] | 1 of 4 | +0.17 | +1.04% | -0.018 | above 5 of 5, all negative | fails |
| OWNRISE | -0.76 [-1.50, -0.05] | 2 of 4 | -0.53 | +2.15% | -0.103 | below BAG | fails |
| OWNTRAIL | -0.86 [-1.38, -0.25] | 2 of 4 | -1.02 | +1.16% | +0.014 | | fails |
| ONEVOTE | -0.88 [-1.30, -0.46] | 1 of 4 | -0.51 | +0.93% | -0.189 | below BAG | fails |
| WITHIN | -1.18 [-2.20, -0.17] | 1 of 4 | -1.07 | +3.39% | -0.229 | below BAG | fails |

- Best z of the round 1.06 (SPOTLED); best in the fair histories 1.12, 2.29, 1.22, 1.22, 0.79.
- **SPOTLED is not a signal.** It met every general condition except the fair histories, and its own control shows why: turnover ratios from the wrong dates do better. Inside START the signals it keeps are worse than those it skips (+0.27 against +0.68). It can only skip coins with a perpetual, whose START signals average +0.49, against +2.20 for coins without one; dropping some of them at random lifts the mean by itself.
- **No filter recognises false signals:** all / false signals removed: ABSORB 54.3 / 54.0%, SPOTLED 28.2 / 27.5%, PEERCONF 68.5 / 68.4%. In all three the skipped signals were better than the kept ones.
- **The three ways to teach the model differently are worse** than START and than the plain five-seed mean (BAG -0.15). WITHIN has the highest net but almost no excess (+0.12): it signals more in rising markets, it does not choose better coins.
- Post hoc, not judged: OWNTRAIL gives +1.40 against +0.39 on the core coins and -0.01 against +1.69 on the others. Not to be re-cut on 2020-23.
- No look at 2024-26 is proposed; the bot does not change. These seven count in condition 7 of every later round and are not to be re-tested on 2020-23.

## 8. Round 2: rules, written before its ideas were read (2026-12-29)
**Operator:** «Да, второй круг». The author now knows the results of round 1 and is asked for other causes of a rise and other data, not for more filters, targets or trails on START. Sections 1-3 hold unless changed here; still only data before 2024.

A new source of signals can be useful **beside** START without being better than it, and section 3 cannot see that. So each idea is assigned, on paper and before its run, to one of two questions; it cannot change the question later.
- **A. Instead of START:** all conditions of section 3.
- **B. Beside START** (only a new entry rule with its own cause), exit B unless the cause dictates another end. All needed:
  1. excess over all eligible coins at the same moments: P(> 0) >= 80%, positive in at least 3 of 4 years and without its best year;
  2. the same against **ordinary coins bought at the same bars with the same exit** (exit B alone gives random coins about +0.40): P >= 80%, at least 3 of 4 years;
  3. net > 0; excess without the best 1% of trades > 0;
  4. at least 25 signals in each counted year, and less than half of them within 3 days of a START signal of the same coin;
  5. the idea's own control, named before the run;
  6. luck: the smaller z of conditions 1 and 2 above the best z in at least 4 of 5 fair histories. The best is taken over all ideas of both rounds, each with its own question.
- Signals of one bar are one event; the draws keep months together, as on the bench.
- Where fair histories cannot carry the data of an idea (it reads no price), its data are moved in time as one block for all coins instead, five times; the reviewer names this per idea before the run.
- The two questions are two chances, and this is why both share one luck pool. Question B does not lower the bar: it adds the comparison with ordinary coins.
- "Refused on paper" and "no good idea" are valid ends of the round. A pass is a proposal of one look at 2024-26 by the operator.

## 9. Round 2: decisions on paper (2026-12-29, before any price was joined)
The author sent two ideas for question B, both from dated Binance notices (public list, catalogs 49 and 157, 5 220 titles, data in `trader/runtime/notices/`), and gave up seven other classes with reasons: a new Coinbase / Upbit market, the Korean premium of a coin, a perp on an older coin, trapped shorts by funding, airdrops / halvings / swaps, tokens locked in contracts, trading contests.

**LOCKUP (buy when Binance opens locked staking of a coin): REFUSED on paper, no price read.** Its own stop needs 25 first events in each of 2020-22, section 3 needs three years of 25. The exact title rule names 17 coins in 2020 and none in 2023; before 2020-07-31 that staking had no lock, so the cause was absent. Not to be saved by wider titles.

**UPGRADE (hold a coin from the notice of its network upgrade until deposits stop): RUN, question B.**
- Paper stop of the author: refuse if the median time from purchase to the stop is under 48 h. Over all 277 coin events it is 35 h, over those the rule may buy (24 h or more) 72 h. The rule buys only the latter, so it stays; the first number is stated because a reader may expect it.
- Rule: titles "Binance will support ... network upgrade / hard fork"; purchase at the first 4h open at least 5 minutes after the release, if the deposit suspension is at least 24 h after that open; sale at the last 4h open at or before the suspension; no trail. Cost 0.30%.
- Settled by the reviewer: ETH, BNB and BTC out (whole notices when fetched by title); distributions, migrations and swaps out; notices marked as updated later out, since their time may not be the first one; a coin without its own clear time out; purchase and sale before 2024. A coin held already is not bought again.
- Counted years 2021-23 (61, 46 and 55 events before the eligibility test); 2020 has 7 and is not counted. All three years must be positive.
- **Condition 1** compares with all eligible coins at the same bars and hours. As the end is fixed by the calendar, this already is "ordinary coins with the same exit", so **condition 2** is made stricter: the 20 eligible coins nearest by places in 7-day return, 30-day deviation of 4h returns and 30-day turnover.
- **Own controls:** the calendar moved by -28, -14, +14, +28, +42 days as one block, the real excess above at least 4 of 5; excess above zero without the three best coins.
- **Luck:** the rule reads no price, so the same five moves stand for the five fair histories: z above the larger of the moved calendar's z and the best z of round 1, in at least 4 of 5.
- The reviewer's view before the run: the hold is about three days and the cause is weak; an effect below about 0.7-1.0 pp a trade cannot be seen.

Tests, `trader/test_idea_round2.py`: every coin gets its own time, unclear ones none; older 12-hour clocks; what is left out; purchase and sale bars; no sale beyond the data and no second purchase of a held coin; neighbours; features read no later bar; every condition of the judgement can fail the idea alone.

## 10. Result of round 2
**UPGRADE: NOT_PASSED, not refuted.** Single run on code 2029e62, `docs/audit/results/IDEA_ROUND_2.json`. 139 trades on 123 bars, median hold 76 h, 47% won, net +0.25%, median trade -0.38%.

| Condition | Result | |
|---|---|---|
| Excess over all coins of the same hours | +0.44 pp [-0.42, +1.35], P 74%; 2021 +1.45, 2022 -0.53, 2023 +0.33 | fails |
| Excess over the 20 nearest coins | +0.94 pp [+0.03, +1.91], P 91%; +2.33, -0.07, +0.51 | fails by 2022 |
| Net > 0; without the best 1% | +0.25%; +0.27 pp | passes |
| Signals a year; near a START signal | 54, 39, 46; 6% | passes |
| Calendar moved by five shifts | -0.17, +0.09, +0.36, +0.39, +0.32: real dates above 5 of 5 | passes |
| Without the three best coins | -0.33 pp | fails |
| Luck, z 0.64 | needed above 1.12, 2.29, 1.22, 1.22, 0.79 | fails |

- The real dates are the best of six, but the lead over the +28 day calendar is 0.05 pp and three coins make all of it. The interval still allows up to about +1.3 pp.
- The signals are really new to START (6% overlap), but short: about three days, 45 a year.
- Do not re-test other lead times, holds or coin groups on 2021-23. No look at 2024-26 is proposed. The bot does not change.
- LOCKUP stays refused for lack of events; its price outcome was never computed, so the cause is untested, not refuted.
- Both rounds together: nine ideas, eight run, none passed.

## 11. Round 3 of the author: rules, written before its ideas were read (2026-12-30)
**Operator:** «передай результаты субагенту пусть примет их во внимание и выдвинет новые с учетом результатоы». The author gets the results of rounds 1 and 2 and of every test since (missed rises, project posts, futures inputs, continuation, partner of START, hourly impulse). Sections 1-3 and 8 hold unless changed here. TH-01, TH-03, TH-05, TH-08, TH-10, TH-12.
- **2020-23 is nearly used up** (nine ideas of the author, 240 pairs of the championship, dozens of rules). So each idea names its place of proof first: **N** = data nobody here has looked at with this question (coins of OKX / Bybit never on Binance, a source not yet joined with prices, a journal that starts today), or **O** = the old years, only with a cause and a source not tried before. N is preferred.
- Question A or B as in section 8. For B the comparison with ordinary coins is by 100 draws of random eligible coins at the same bars with the same exit: the excess above at least 80 of them, in the whole and in at least 3 of 4 years (all, if there are three).
- For a filter: the mean of the removed trades below the mean of the kept ones, and false signals removed at least 10 points more than all removed.
- The luck pool counts all earlier ideas. 2024-26 stays closed.
- At most five ideas; "no good idea" is a valid end. This round ends with the review on paper; a run needs the operator.

## 12. Round 3 of the author: decision on paper (2026-12-30)
**No idea for a purchase signal.** One idea of another kind was sent, six classes were given up (votes for buybacks, stablecoins arriving on a chain, OKX borrow rates, on-chain buybacks, year-end tax selling, attention lists), and START on OKX / Bybit coins would be too few signals.

**SUPPLY (do not buy a coin with 5% or more of its released supply unlocking in the next 30 days): NOT RUN, waits for the operator.** Source: three public copies of DefiLlama's once open schedule files. The cause is sound and dated, and it is new data here. Against it:
- it cannot find a rise; about 3% of START's signals would be touched (the author's rough guess), so the bench cannot see a gain;
- the original is closed and its interface is paid now, the copies state no licence: whether to use them is the operator's decision;
- files were written from late 2022 on for projects alive then; 44 coins, 168 heavy coin-months in 2021-23 before the turnover test.

**The author's criticism, checked by own calculation. It is right in five points:**
1. *The filter condition of section 11 cannot be met by most filters.* START is early in 19.5% of cases: a perfect filter that removes 15% of the signals gains 3.6 points, 10 points need more than 40% removed without a mistake. **Replaced** (before any use): the share of the possible gap, (false removed - all removed) / (what a perfect filter of the same size reaches), at least 25%, and above random removal of the same months in 80% of draws. The hourly impulse reaches 0.3 of 3.6 points: 9%, its verdict stands. The advice of 15 points to GPT was an error and is withdrawn.
2. *"Above zero without the best 1%" punishes every skewed result.* Random coins at START's bars have -0.45 where START has +0.38. **Replaced:** above the random coins of the same bars cut in the same way.
3. *All conditions together are much stricter than 80%.* Simulation: an effect that alone passes P >= 80% in 80% of cases passes all four main conditions in 46%, mostly because of the pool of nine ideas in the fair histories; 87% need three standard errors. So nine failures do not show that nothing exists below about 1 pp. The conditions stay (the years are worn out), but **every verdict states the effect it could have seen**.
4. *Futures inputs, UPGRADE and the rare lines of the missed rises* could not see an effect below about 1 pp: "not shown", not "refuted".
5. *The live check of START has too little power.* With the +0.46 pp of 2024-26 it shows the advantage at 80% in 46% of cases after 6 months, 58% after 12, 79% after 30. An undecided readout in June 2027 is the likely result and no failure of the rule.

No old verdict is changed by the new wording; closed rules are not judged again.
