# Own posts of the projects before missed rises: a count without prices (2026-12-29)

- **Status: rules written before any post was counted.** Offline research in `trader/`; nothing in the bot changes. Rollback: not needed.
- **Operator, 2026-12-29:** «Да, собрать» (section 8 of `missed-rises-1229-spec.md`).
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80%.
- **Data:** the 80 cases of 2020-21 and the other alarms of the same coins in 2020-21. 2022-26 is not touched. No return is computed, only whether the alarm became a rise.

**Seen before this text:** the 80 cases, the success share of all alarms (30.1%) and the share needed to equal the market (35.6%). No post was read beside a case.

## 1. Sources
- **Used:** public web feeds of the projects' Telegram announcement channels (`t.me/s/...`), with the minute of each post; releases of the projects' repositories on GitHub (`published_at`). Channels come from the links on CoinGecko, or from the usual names of such channels, and are taken only if the title names the project.
- **Not used:** Medium, where many of these blogs live. Its robots.txt shuts the site to AI crawlers, ClaudeBot among them, so it was dropped after a few probe requests; its copies in the Wayback Machine are not used to get round that, and the Wayback Machine itself answered 429. X needs an account.
- **Channels taken (titles, subscribers and dates seen, no text read; at least 100 subscribers and a history through the cases), 20 coins:** WRX, CHR, ONE, STMX, XVS, IOTX, SOL, ERD, BAND, HBAR, CTSI, HOT, FTT, ROSE, DIA, DOT, CTK, ONT, ALGO (two), WAVES. 47 other coins of the cases have no open channel with that history (closed groups, wiped channels, copies with a few readers); football clubs post matches and are left out.
- **GitHub:** the main repository of the protocol, one or two a coin, for 41 coins. Releases have their own line and their own coverage (same rule).
- With these channels 12 rises and 14 failures of the 80 cases are covered: question 1 is only an illustration.
- One request in 2 seconds; the collection stops at the first 429.
- **Bias (TH-05):** only channels alive today are seen, and deleted posts are not. A post can be edited later; its time cannot.

## 2. What counts
- **Covered case:** the feed has a post at least 14 days before the alarm and at least one in the 90 days before it. All other cases are "no data", never "no event" (TH-05).
- **Kind** by words of the text, the first that fits: listing, launch (mainnet, upgrade, hard fork, product live), money (raise, investment, buyback, burn, grant), partner, programme (staking, farming, airdrop, contest). Everything else is talk.
- **Strong event** (changed after the collection and before any count beside an outcome; seen were the numbers of posts by kind, 110 random posts without coin dates, and the share of ordinary weeks with an event): the first draft, listing or launch or money, was in almost every fortnight of a busy channel and separates nothing. Now only what is named in the first 200 signs: a listing on a named large exchange; a mainnet, hard fork or major upgrade going live; money raised, buyback or burn. Digests, contests and campaigns are left out. On a weekly grid such an event is in the last 14 days in 0-70% of the weeks, median about 20%. In a sample of 40 about 7 of 10 were what the name says.
- **WRX and FTT are left out:** these are channels of exchanges and tell of other coins. 18 coins stay, with 11 rises and 12 failures of the 80 cases.
- A post counts only if published before the close of the alarm bar.

## 3. Questions
1. **The 80 cases.** Share of covered rises and of covered failures with a strong event in the 14 days before the alarm. Also 3 days, each kind, any post, and releases on GitHub.
   With 12-14 covered cases a side only a difference near 45 points could be shown, so this count alone can neither prove nor close anything. It is printed with its interval.
2. **All alarms of the covered coins in 2020-21**, same rule. Main line: strong event within 14 days. Success share with an event minus without, inside each coin, coins weighted by the flagged alarms; interval from draws of whole calendar months; luck: posts of all coins moved by one common shift of 30-335 days round the two years, 200 times.
   The coins were picked by outcome, therefore only differences inside a coin are used.

## 4. Verdict, on question 2
- **WORTH A TEST BY MONEY:** difference > 0 with P >= 80%, positive in both years, above 80% of the shifted histories, at least 100 flagged alarms.
- **CLOSED:** the upper end of the 80% interval is below +6 points, the gap between 30% and the 36% needed: even the best case would not pay.
- **NOT DECIDED:** anything else.
The other lines are printed and decide nothing.

Tests, `trader/test_project_posts.py`: a page is parsed into number, time and text; kinds; nothing after the close counts; no feed is "no data"; a planted difference inside coins is found and a difference between coins is not; the three verdicts.
