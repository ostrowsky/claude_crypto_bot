# Ideas of a separate author, judged on the championship bench (2026-12-29)

- **Status:** rules written while the author was still working, before any idea was read. Offline research in `trader/`; nothing in the bot changes. Rollback: not needed.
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

## 5. Tests before the code

## 6. Log
