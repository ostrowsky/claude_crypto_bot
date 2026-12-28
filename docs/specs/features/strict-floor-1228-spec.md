# A stricter floor of the trend signals, one look at 2024-26 (2026-12-28)

- **Status:** NOT_PASSED, the live floor stays; the look is spent. Offline research in `trader/strict_floor.py`; the bot is not changed by it. Rollback: not needed.
- **Operator, 2026-12-28:** «Да, проверить» to one look at 2024-26 for the strict floor alone.
- **Truth harness:** TH-01, TH-03, TH-04, TH-05, TH-08, TH-10, TH-11, TH-12, TH-13. Level: trial, 80% (`acceptance-levels-1225-spec.md`).
- **Disclosed:** the floor was the best of nine filters on 2020-23 (+0.44 pp [0.17, 0.75], `task-ensemble-1228-spec.md`), so a smaller gain is expected. The signals of START on 2024-26 were already seen in total, without this floor.

## Rule
START as in the live bot: core of 93 coins and every other pair of the archive at a 20-day turnover >= 1 M USDT, model trained on the core, one a year (2024, 2025, 2026), exit B, cost 0.30%, no limit of signals. Now: floor = 1.5 core coin-days a day over the last 90 days.
**Strict: 0.75.** Nothing else differs, no other value is tried. Core data to 2026-12-25, other pairs to 2026-10-25.

## Judgement, once
Money = net of a trade minus the mean of all eligible coins bought at the same bar with the same exit. Gain = money per trade, strict minus now, draws of whole months. **Strict passes when all hold:** P(gain > 0) >= 80%; gain > 0 in at least 2 of 3 years;
gain above at least 4 of 5 fair histories (worlds 1001-1005, trained and judged there, computed before the look); money of the strict signals > 0 with P >= 80%; their mean net > 0. Beside it: signals a day, share early, median, false signals removed next to all removed,
result without the best 1%, core and other pairs apart. A pass allows a proposal to change the live floor (the operator's decision). A failure closes the floor on this window.

## Tests before the code (`trader/test_strict_floor.py`)
The strict signals come from the same scores; a coin below the turnover is not eligible; every condition is needed; the look cannot be taken twice nor before the five fair histories.

## Log

### 2026-12-28 - the look (code 2a55722, `STRICT_FLOOR.json`): NOT_PASSED
- **Gain of the strict floor: -0.14 pp a trade [-0.31, +0.03] (80%), P 0.15, years -0.10 / -0.28 / +0.14, above 0 of 5 fair histories.** The +0.44 pp of 2020-23 did not repeat: the best of nine filters was luck of the choice.
- Strict: 1 870 signals, money +0.32 [0.00, 0.66], net +1.02%, median -4.5%, early 19.7%. Now: 3 059 signals (2.8 a day), money +0.46 [0.14, 0.79], net +1.05% (2024 +2.31, 2025 -0.74, 2026 +1.76), early 19.5%.
- It removes 38.9% of all signals and 38.9% of the false ones: again no recognition.
- The live rule itself keeps its advantage over ordinary coins of the same bar in all three years (+0.14 / +0.65 / +0.75), mostly on the 93 core coins (+0.80; other pairs +0.26). Without the best 1% of trades it is -0.15. These years were seen before, so this is a
  description. Do not re-test the floor on 2024-26.
