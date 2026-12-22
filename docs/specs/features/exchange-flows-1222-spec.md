# Exchange inflows and outflows of tokens (2026-12-22)

New hypothesis after the STOP of `holders-pilot-1222-spec.md`, started by the operator on 2026-12-22. Code `trader/flows.py`. Research only: no order, no
key, no change of the signal bot. Data: the transfers already on disk (30 tokens, 2017-07..2022-12).

## 1. Question
Does a multi-day long trade earn more after a week in which unusually many tokens left the exchanges? Mechanism: tokens withdrawn are not for sale soon.

## 2. Rules (before any link between flows and prices is computed)
- **Exchange address, known at the end of week w:** at least 50 counterparties within 4 weeks in one of the 30 tokens at some time up to w, AND has moved
  at least 2 of the 30 tokens up to w (5 until the amendment below) (a team or airdrop wallet moves one), AND no contract code. Once an exchange, always an exchange.
- **Satellite:** an address whose counterparties so far are all exchanges and which has both received from and sent to them (cold wallet, or a trader who
  only moves between exchanges). Its transfers are left out. A new cold wallet that has only received still looks like an outflow: known noise.
- **Flow of a token-week:** received by exchanges from others minus sent to others, without exchange-to-exchange, satellites, mints and burns.
- **Score:** minus the flow of week w, divided by the standard deviation of the token's flows in the 26 weeks before (at least 12 needed).
- **Selected:** the third of the tokens with the highest score in the same week; weeks with fewer than 9 scored tokens are left out.
- **Trade:** buy at the open 4 hours after the end of the week, exit B, costs by turnover and the delisting loss as in
  `low-turnover-coins-1222-spec.md`. Weeks of 2020-2022. Measure: net minus the basket of all pairs held over the same hours; 95% by months.

## 3. Gate: what can be seen at all
Trades of all token-weeks are computed without the flows. 2 000 times a random third of every week is "selected"; the smallest effect seen with 80% power
is 2.8 x the standard deviation of the random difference. **If it is above 2.0 pp a trade, STOP: flows are not joined with prices.** The bound: the largest
selection effect of this project was +1.84 pp before 2024 and halved on new data. The same number is given for all 96 eligible tokens, so that a
larger download can be judged. The estimate is optimistic (no clustering in months).

## 4. Test, only if the gate is open: one look at 2020-22
**PASSED** needs all: (1) lower bound of selected minus the rest > 0; (2) selected minus the 20 nearest bars of other coins (same month, turnover, distance
from the low, age, volatility; `p6_null`) > 0; (3) selected minus the basket > 0; (4) selected minus the rest > 0 in at least 2 of 3 years.
After PASSED: transfers of 2023-25 and one confirming look. This window is exploration, never a confirmation.

## 4a. Before the look (prices and flows not joined yet)
- Gate (`FLOWS_GATE.json`): **OPEN**, 1.84 pp for the 30 tokens (2 089 trades), 1.13 pp for all 96. The margin to 2.0 is thin and the estimate is optimistic.
- Only 93 of 156 weeks have a trade: Binance maintenance gaps split the bars and the volatility needs 60 days again. Independent of the flows.
- **Amendment:** the exchange rule was checked on publicly known wallets. With 5 tokens, large wallets of Huobi (3 of the 30 tokens) and Coinbase (2) were
  missed; Binance and OKX were found. The limit is 2 tokens now: a team or airdrop wallet still moves one. A Binance cold wallet is not found, as expected.
- A crash on transfers of the unfinished last week was fixed with a test.

## 5. Result
**NOT_PASSED** (one look, `FLOWS_LOOK.json`, reproduced). 239 exchange addresses, 1 896 trades in 19 months of 2021-22 (605 selected).

| Percentage points a trade | After a strong outflow | Other weeks |
|---|---|---|
| minus the basket | +0.29 [-0.53, +1.13] | +0.67 [-0.09, +1.57] |
| minus the 20 nearest bars of other coins | -0.42 [-1.53, +0.66] | -0.05 [-0.62, +0.64] |
| net, % | +0.19 [-2.33, +2.85] | +1.05 [-1.49, +3.80] |

Selected minus the rest **-0.38 [-1.47, +0.65]**; 2021 -1.73, 2022 +0.01. Only condition 3 holds. 2020 has no week with 9 scored tokens that can be traded.
- The mean has the wrong sign, and the interval leaves no room for a gain above about 0.65 pp a trade. A larger download would only measure a small
  effect more precisely, so the other 66 tokens are not downloaded.
- Limits: 30 tokens of middle activity, one selection rule, Ethereum only; a move to a new cold wallet still looks like an outflow and dilutes a true
  effect. The reverse sign was not a hypothesis and is not a finding.
- Do not re-test exchange flows on these tokens and years with another window, threshold or score.
