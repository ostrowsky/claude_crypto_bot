# Revision of the rejected rules at the 80% level, and their combinations (2026-12-25)

- **Status:** pre-registered. Offline research in `trader/rule_mix.py`; nothing in the bot changes.
- **Operator, 2026-12-25:** «Проведи ревизию всех отвергнутых ранее правил при новом пороге. также используй эксперименты GPT. Комбинируй правила. Твоя задача - найти правило, сигнализирующее о начале устойчивого
  дневного или многодневного тренда и о выходе из него перед или сразу после начала разворота».
- This lifts, for this study only, the "do not re-test" notes on price entries. GPT's reports in `gpt_crypto_bot/docs` were **read** for the rule definitions; nothing there was run, imported or changed.
- **Level:** trial signal (`acceptance-levels-1225-spec.md`). **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13.

## 1. Recorded results re-read at 80%
p = normal approximation from the recorded 95% interval. A pass needs p >= 0.80 AND a positive mean after costs AND the rule's own control.

| rule | recorded | p | at 80% |
|---|---|---|---|
| market crash, buy the basket for 24 h (CAP_W4_X50_H24) | +3.57% [-0.28, 7.21], random p95 1.45 | 0.97 | **passes**; rare (50 events in 5 years); already in shadow |
| both bots' Impulse Speed within 60 min (SIG-01) | +32.5 bp [-17, 74] | 0.92 | **passes**; already in blind forward shadow; logs exist only for 2026 |
| BTC/ETH trend timing, 2019-22 (TM) | +0.071 [-0.053, 0.181] | 0.88 | below random timing: fails its control; used here as a filter |
| P6 on OKX/Bybit coins | +0.95 [-0.81, 2.85] | 0.85 | control was broken by geometry; P6 against same-position bars 0.70: fails |
| protocol fees as published | +0.24 [-0.46, 0.94] | 0.75 | fails |
| BTC 20-day high | above 72-78% of shuffled worlds | 0.72-0.78 | fails |
| quiet coins | +0.85 [0.44, 1.29], net -0.87 | 1.00 | fails: loses money; used here as a filter |
| order book shift, exchange outflows, own-coin depth, GPT's B, D, D+QVK | around zero or negative | < 0.7 | fail |
| long BTC / short alts (AS) | +0.093 [-0.001, 0.175] | 0.97 | not a trend signal (needs shorts) |

Rules that need data absent before 2023 or on few coins (depth, OI, flows, fees, announcements) stay as recorded. All price, volume and funding rules are replayed together below.

## 2. The library
4h bars of the bot's 93 coins, decision at a close, fill at the next open, cost 0.30%. sd = the coin's daily volatility. GPT's rules are re-creations from the text.

- **Triggers, ours (18):** `HIGH5 HIGH10 HIGH20` new closing high of N days; `MA7_25 MA3_10` average crossings; `TURN2 TURN3` +2 / +3 sd above the 20-day low; `GRIND4 GRIND6` steady climb; `SURGE` new high after a 2.5-sd jump;
  `DIP` -8% in 3 days above the 50-day average; `VOL3` 3x volume on a rising day; `DAY25` first +2.5% from the day's open; `P6`; `WORST` -3 sd in 7 days, then a rising bar; `CRASH` half of the market -10% in one bar; `MOM56`
  56-day return turns positive; `REB2` +2 sd above the causal swing low.
- **Triggers, GPT (11):** `HIGH1` 24-hour high; `REG48` smooth 48 h climb; `RECOV` market breadth turn; `INDEP` rise while BTC is flat; `CAPIT` capitulation reversal; `CONT` continuation above the 25-day average; `RANGE` breakout from a narrow
  week; `ACCUM` accumulation; `QUIET` quiet recovery; `TURNG` turn from a 48 h low; `BREC` recovery B.
- **Filters (16):** `BRHI/BRLO` at least / less than half of the coins above their 25-day average; `BTCUP/BTCDN` BTC above and rising / below its 25-day average; `STR7` 7-day return above the median; `IND1` 24 h return above BTC and the median;
  `SQZ` 5-day range <= 40% of the 20-day range; `VOLUP` day volume >= 1.5x of 20 days; `CALM` sd <= 3%; `THIN/LIQ` turnover below / above the median; `LUP/LDN` above / below the 99-day average; `FNEG` 3-day funding < 0;
  `UPV` >= 60% of the day's volume on rising bars; `LOWPOS` <= 1.5 sd above the swing low.
- **Combinations:** trigger; trigger + 1 filter; trigger + 2 filters; trigger confirmed by another trigger within the previous 3 days.
- **Exits (5):** `B` (6 ATR); `SD15`, `SD25` fall of 1.5 / 2.5 sd from the highest close; `MA10` close below the 10-day average or a 3-sd fall; `LOCK` GPT's 3 ATR with 90% of the gain kept after max(6%, 3 sd).
- **Selection of signals:** a trigger fires on its first bar; at most 2 signals a UTC day, the more liquid coin first inside a bar; one position per coin.

## 3. The target
- **Start:** the fill lies in the first third of a rise, by price and time. Two scales, either counts: multi-day (>= 4 days, >= max(8%, 4 sd), ended by a 2.5-sd fall) and day (>= 1 day, >= max(5%, 2.5 sd), ended by a 1.5-sd fall).
- **Timely exit:** an early entry sold within 24 h of that rise's peak. **Money:** net result.
- Control for all three: the mean of all coins entered at the same bar with the same exit.

## 4. Choice, 2018-2023
A combination qualifies when: >= 150 signals; mean net > 0; p(early) >= 0.80 and p(money) >= 0.80 (months resampled); money difference > 0 in at least 4 of 6 years; both differences larger than those of the same
combination on at least 4 of 5 shuffled histories (bars permuted inside 60-day blocks, the same order for all coins). Ranked by z = money difference / its monthly standard error.
**Finalists:** the best 3 with different main triggers. None -> STOP.
**How much of it is search luck:** each shuffled history is judged the same way against the other four and the real one; the number of qualified combinations and the best z are reported beside the real ones. If the real best z is not above at least
4 of 5 shuffled best z, the finalists carry the mark "search luck not excluded".

## 5. Look, 2024-2025, once, 3 rules
Each finalist: >= 40 signals, net > 0, p(early) >= 0.80, p(money) >= 0.80, both differences above at least 4 of 5 new shuffled histories -> **TRIAL**. Otherwise NOT_PASSED. With 3 finalists about one useless rule in ten passes at least one of
the correlated conditions sets; the number of tries is stated. These years were seen by other rules (216 grid, P6, the picker). A pass is then replayed on the Binance pairs outside the 93.
**2026 is not opened;** it is offered to the operator for a passed rule.

## 6. Tests before the code (`trader/test_rule_mix.py`)
No look-ahead in triggers, states and market states; day-scale and multi-day labels on a hand-made path; each vector exit against a plain loop; cap, liquid first, one position; first bar of a trigger; control difference; the
qualification rule; finalists have different triggers; the look opens once and only with finalists.

## 7. Log
### 2026-12-25 — code, before any result
`trader/rule_mix.py`, 13 tests. Details left open above: inside the grid p comes from the normal curve of z (months as clusters), the finalists and the look use 20 000 resampled draws; liquidity = mean turnover of 30 days;
`FNEG` exists from 2020 (perpetuals); opposite filters are not paired; a shuffled history moves funding together with the bars.

### 2026-12-25 — choice on 2018-2023, before the look
`RULE_MIX_CHOOSE.json`, code 325a023. 21 841 combinations; 518 qualified on the real history and 1 185-1 663 on each of the five shuffled ones. Best z 5.15 against 4.37-5.60: **search luck is not excluded** (above 2 of 5). At the 80% level
qualifying by itself means nothing in a search of this size.

| finalist | signals (a day) | early minus control | money minus control [80%] | same on shuffled | net |
|---|---|---|---|---|---|
| `RANGE` + above the 99-day average + 7-day return above the median, exit `LOCK` | 724 (0.33) | +1.3 pp | **+2.35 pp [1.76, 2.94]**, 6/6 years | -0.62 .. +0.58 | +3.13% |
| `MA7_25` + BTC up + thin coin, exit `MA10` | 1 176 (0.54) | +4.6 pp | +1.20 pp [0.69, 1.71], 6/6 years | -0.39 .. -0.07 | +3.39% |
| `MA3_10` + weak market + BTC up, exit `LOCK` | 452 (0.21) | +3.6 pp | +1.19 pp [0.69, 1.71], 5/6 years | +0.01 .. +0.34 | +0.66% |

One thing is not typical of luck: 23 of the 25 best combinations share one trigger, `RANGE` (GPT's breakout from a narrow week on volume), over all five exits and many filters.

### 2026-12-25 — the single look, 2024-2025: NOT_PASSED, 0 of 3
`RULE_MIX_LOOK.json`, code 325a023.

| finalist | signals | early minus control | money minus control [80%] | p early / money | net | without the 5 best |
|---|---|---|---|---|---|---|
| `RANGE` + above 99-day average + strong week, `LOCK` | 346 | -2.5 pp | +0.31 pp [-0.50, 1.17] | 0.05 / 0.69 | -0.45% | -1.33% |
| `MA7_25` + BTC up + thin, `MA10` | 550 | +1.5 pp | +0.16 pp [-0.48, 0.80] | 0.77 / 0.59 | +0.36% | -0.66% |
| `MA3_10` + weak market + BTC up, `LOCK` | 280 | +0.4 pp | -0.86 pp [-1.40, -0.35] | 0.65 / 0.01 | -1.52% | -2.16% |

**Added after the look, descriptive, never used for a choice:** the whole library is scored on 2024-25 to see whether an advantage of 2018-23 carries over at all (`persistence`), on the real and on shuffled histories.

### 2026-12-25 — does an advantage carry over? (descriptive, `RULE_MIX_PERSISTENCE.json`)
19 590 combinations with enough signals in both windows (heavily overlapping, so no interval is given).

| money minus the same-bar mean | best 5% of 2018-23, there | the same combinations, 2024-25 | all combinations, 2024-25 | rank correlation |
|---|---|---|---|---|
| real history | +2.00 pp | **-0.19 pp** | 0.00 | **-0.07** |
| shuffled histories (three pairs) | +3.08 .. +4.48 | +0.90 .. +1.49 | +0.40 .. +0.52 | +0.24 .. +0.29 |

- A money advantage of 2018-23 says nothing about 2024-25. Shuffled histories do carry something over: there the coin, the volatility and the drift of a block decide, and they last.
- The early share does carry over (rank correlation 0.85), and just as well on shuffled bars (0.85-0.90): it is the geometry of the rule.
- 2024-25: 26% of the combinations have a positive mean net (shuffled 34% and 42%). Of the 29 plain triggers with exit `B` two are not negative: `QUIET` +0.54% and `VOL3` +0.01%; `QUIET` was the worst by money on 2018-23 among the common ones (-1.21 pp).
- Exits: an early entry sold within a day of the peak happens in 6-7% of the signals of 2024-25 with `B`, `SD15` and `LOCK` (4.6-5.7% on shuffled bars), 4.5% with `SD25`, 1.8% with `MA10`. No exit makes the average entry pay.
- **Verdict: no rule or combination on prices, volume and funding passes the 80% level out of sample. Closed: this library, its filters, pairs, confirmations and exits on 2018-25.** 2026 stays closed.
- At 80% two earlier results stand (section 1): `CAP_W4_X50_H24` and SIG-01. Both already run forward; their registered criteria do not change.
