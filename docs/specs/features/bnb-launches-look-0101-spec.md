# BNB before a Launchpool, one look at 2024-26 (2027-01-01)

- **Status: registered before any of these dates was joined with a price.** Research in `trader/bnb_launches.py`; the bot does not change. No shadow or canary is needed. Rollback: not needed.
- **Operator, 2027-01-01:** «Да, проверить», to one look at 2024-26 for the observation of `dated-events-0101-spec.md` section 5: BNB bought after the notice of a launch and sold at the deadline gave +1.63 pp a trade [+0.21, +3.05] in 2019-23, seen after the main result had failed.
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%.

## 1. Events
All Binance notices of 2024-26 were searched by title, the 36 that fit were read. **30 launches on Launchpool**, committed as `trader/bnb_launches.json`; in each BNB had to be staked, and the start of farming is stated twice in the same text. Four notices say they were updated later; none of these notes moves the start of farming. Left out by the rules of 2019-23:
- HODLer Airdrops (73 titles): the balances that count lie **before** the notice, so there is nothing to buy for. From 2024-06 on they also pay for holding BNB at all times, which weakens the cause;
- Megadrop (3 launches): a different product, a lock for months;
- there was no Launchpad sale with a balance period in these years.

## 2. Rule, unchanged
Purchase at the first 4h open at least five minutes after the notice; sale at the last open at or before the start of farming; at least 12 h between them; a held coin is not bought again; cost of the bench. **One candidate only**: exit B is not computed.
From the dates alone: 25 purchases, 12 in the first half of 2024, 7 in the second, 6 in 2025, **none in 2026** (its single launch left less than 12 h).

## 3. Judgement
- **Excess** = net minus the mean of all eligible coins bought and sold at the same moments; control = the same calendar moved by -26..-2 and +2..+26 weeks, 50 times.
- **PASSED** needs all: P(excess > 0) >= 80% by draws of months; net > 0; excess positive in at least two of the three parts (2024 H1, 2024 H2, 2025); excess above zero without the best trade; z above at least 40 of the 50 moved calendars.
- Changed against 2019-23, because there are 25 trades and not 94: parts instead of years with 8 trades, one best trade left out instead of three (the same share of the 61 BNB trades). Written down before any price.
- **What can be seen.** Most of these purchases last 12-40 h. In 2019-23 the 28 BNB trades of that length gave +0.96 pp with a spread of 3.0 (the long ones +2.2, spread 11). With 25 trades an effect of about 1.0-1.3 pp can be seen, the expected one only about every second time. A failure is therefore not a refutation.
- **What a pass is worth.** Launches have almost stopped: 20 in 2024, 9 in 2025, 1 in 2026. A pass shows that such a cause exists; it gives the bot hardly a signal a year. It is not a start of a trend either.
- After this look the question is closed: there are no other years.

## 4. Tests before the code (`trader/test_bnb_launches.py`)
A clear gain passes, the same gain on moved dates does not; one trade cannot carry it; two parts of three; a loss after costs fails; 40 of 50; the years of the older module are put back; one look only and not before parity; the table holds 30 different launches with the deadline after the notice; the number of purchases from the dates alone.
**Parity:** the light price table (opens and eligibility only) must give the 61 published BNB trades of 2019-23 before the look.
