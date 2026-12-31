# Work of the developers and talk of the users as a new source (2026-12-31)

- **Status: NOT_PASSED on 2022-23 (section 7); registered before any count was joined with a price.** Offline research in `trader/work_talk.py`; nothing in the bot changes. No shadow or canary is needed. Rollback: not needed.
- **Operator, 2026-12-31:** «ищи другой источник данных», after 14 rules for a lone riser in a calm market failed (`lone-riser-1231-spec.md`).
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%.
- **Data:** bench of `championship-1228-spec.md`, 2020-23, the maximum period of the bench, delisted coins included. **2024-26 prices are not read.**

## 1. Cause
The press names causes that no price series holds: NEAR in late December, a record month of its Intents service; STRK, the move to a chain of its own. Such things are built and discussed for weeks before they are announced. So: does the work on the code, or the talk of the people who use it, grow before the coin does?
Not repeated here: headlines, Wikipedia, addresses, holders, fees, notices of Binance, announcements in Telegram, releases on GitHub (`outside-sources-1225`, `project-posts-1229`). A release is the end of the work; the counts below are the work itself.

**Seen before this text:** for these two coins only, weekly counts of August to December 2026. Pull requests of `near` rose from about 100 to 190 a week in October and November and fell to 110 in December; those of STRK's developers did not grow. So neither case is a clean example, and no expectation is taken from them.

## 2. Sources
| Name | Count | Where, free |
|---|---|---|
| WORK | pull requests opened in all public repositories of the project | GitHub search, time of creation set by GitHub |
| USERS | issues opened there: faults and wishes of those who build on it | the same |
| FORUM | topics opened in the project's own forum | public list of a Discourse forum |
| REDDIT | posts in the project's own subreddit | public archive of Reddit, only if it answers within its limits |

- Which project belongs to a coin: links on its CoinGecko page, for every coin eligible in 2020-23. Pages with a wrong coin, links to a foreign organisation (an exchange, a list of tokens) and links shared with a fork are taken out by hand **before** prices are joined; the list is committed (`trader/work_talk_links.json`).
- Corrections made on 2026-12-31, before any count was joined with a price: 23 pages belonged to another coin that now uses the ticker, or could not be confirmed (ALPHA, ANT, BEAM, BTG, CHESS, DATA, KEY, LIT, LUNA, MOB, PNT and others); a second coin of one team is left out (GAS, ONG, VTHO, TFUEL, SLP, KSM, MOVR) and so are lists of foreign tokens (TWT, SFP). Where the page had no code or no forum, the known owner or forum was added from memory and kept only if it answers today. An old and a new ticker of one coin keep the same place: they never trade together.
- **Bias (TH-05):** links are of today; dead coins without a page or code are not covered, so every comparison is made among covered coins only. A repository opened to the public later shows its old work as if it had been visible; removed and moved ones are missing. A pass would need counts recorded forward.
- **REDDIT is dropped (2026-12-31, before any count was joined with a price).** Of the two public archives one answers with a fault on every request, the other gave 400 posts in 110 seconds: days for 165 subreddits. Three sources and at most 18 candidates are left.
- A source with fewer than 20 covered coins in a week gives no signal in that week. A source that covers fewer than 40 coins in all is dropped and named.

## 3. Number and rule
Weeks from Monday to Sunday, UTC. `g = ln((S / 2 + 1) / (m + 1))`: S = sum of the last two closed weeks, m = mean of the 12 weeks before. A coin is covered in a week if m >= 1 and its first count is at least 14 weeks old.
**Signal:** g >= ln 1.5 and in the highest tenth of the covered eligible coins of that week, and not so in the two weeks before. Decision at the close of the first 4h bar of Monday (four hours to collect the counts), purchase at the next open.

| Form | Condition added |
|---|---|
| ANY | none |
| CALM | START is silent (`start_partner.silent`) |
| UNSEEN | the coin's own return of 14 days, market removed, is at or below zero: the work has grown, the price has not |

Exits B (live) and X8 (bare 8 ATR). Up to 4 x 3 x 2 = 24 candidates.

## 4. Choice on 2020-21, check on 2022-23
Excess, random draws and the conditions of choice are those of `lone-riser-1231-spec.md` section 4 (at least 25 trades a year, net > 0, excess > 0 in each year, P >= 80%, above 90 of 100 draws of random **covered** coins of the same bars, better than the draws without the best 1%). At most **one** candidate per source goes to its single check. With 24 candidates about two pass the draws by luck, so the choice is no evidence.

**PASSED** in the check: P >= 80%; excess > 0 in both years; net > 0; above 80 of 100 draws; without the best 1% better than the draws; above at least 16 of 20 runs with the counts of every coin moved in a circle by 26 weeks or more; the common book with START grows more than START alone.
The moved counts replace the fair histories: the rule reads no price except in the forms CALM and UNSEEN, and moved counts leave these as they are.
The effect the check could have seen is printed beside every verdict. 2022-23 has been used by many tests, so a pass leads to a forward record of the counts and, by the operator's decision, one look at 2024-26. A failure closes these counts and forms on 2020-23.

## 5. Description, decides nothing
2020-21, by source: rank correlation of g with the return of the next 7, 14 and 28 days inside the week, mean of months with t; the same with the return of the 14 days before. The second shows whether work and talk lead the price or follow it.

## 6. Tests before the code (`trader/test_work_talk.py`)
A week is known only after it closed; later counts change nothing; a new project and a sleeping one are not covered; the highest tenth needs 20 coins; a signal is the first in three weeks; UNSEEN and CALM only remove signals; moved counts keep their values; a planted link is found and noise is not; the choice sends one candidate per source; the check needs every condition and does not run without a choice; a user name in a link gives the owner of the code; a forum page is read to its last topic. A forum that gives the same page again is an error, not a count (found on 2026-12-31: the old address of 0x drops the page number when it redirects; the collection hung there, no wrong count was written).

## 7. Result (2026-12-31): NOT_PASSED, 2022-23 used once, 2024-26 not read
Covered coins that were ever eligible: WORK 257 (median 129 a week), USERS 200 (85), FORUM 55 (30, but no usable week in 2020, so its candidates could not qualify).

**Description, 2020-21.** Rank correlation inside the week, mean of months (t):

| Source | return of the 14 days before | next 7 | next 14 | next 28 |
|---|---|---|---|---|
| WORK | +0.056 (3.3) | +0.032 (2.0) | +0.025 (1.7) | +0.022 (1.3) |
| USERS | +0.049 (3.2) | +0.021 (1.7) | +0.025 (1.5) | +0.035 (1.7) |
| FORUM, 10 months | +0.058 (2.0) | -0.025 (-1.3) | -0.045 (-1.7) | -0.057 (-1.7) |

Work and talk follow the price more clearly than they lead it.

**Choice, 2020-21.** Of 18 candidates one qualified: WORK, ANY, X8: +14.8 pp a trade over all coins, above 94 of 100 draws. With exit B every form of WORK and USERS lost to all coins.

**Check, 2022-23.** 637 trades: +0.29 pp a trade [-0.84, +1.50] (80%), P 60%; 2022 -0.70, 2023 +1.38; net +0.34%; above 55 of 100 draws of random covered coins, whose mean is +0.26; above 9 of 20 runs with moved counts. Without the best 1% -1.53 against -1.51 of the draws. Early purchases 5.6% against 6.7% of ordinary ones. The common book with START falls (log growth -0.18 against +0.70 of START alone).
The check could have seen an advantage of about 1.5 pp a trade; a smaller one is not refuted, but the counts chose coins no better than chance.

**Closed on 2020-23:** these three counts, the growth of two weeks against twelve, the three forms, both exits. No forward record, no look at 2024-26. FORUM was never judged: too few forums before 2021.
**Next source, counted without prices:** stablecoins held on a coin's own chain (DefiLlama): 2, 12, 50 and 62 chains above 1 M USD in July of 2020, 2021, 2022, 2023, so there is no history to choose a rule on. Not started.
