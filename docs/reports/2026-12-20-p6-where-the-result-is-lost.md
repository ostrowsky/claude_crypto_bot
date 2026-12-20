# P6: where the result is lost, and the next task for GPT (2026-12-20)

Operator: keep working towards the goal (enter a multi-day rise at its start, leave at its end) and direct GPT to it. Own data, our P6
signals, 2018..2025; **2026 was not read**. Scripts: `D:\Projects\claude_crypto_bot\trader\runtime\review_1220\leak.py`, `exits.py`.

## 1. The measuring tool was the first obstacle
Trades of one month move together with the market, so the mean trade has a 95% half-width of ~1.5-2.4 pp and almost nothing can be proven.
Result minus an equal-weight basket of all coins over the same hours:

| P6, closed trades | mean trade | minus market |
|---|---|---|
| 2018-21, n 2 050 | +1.90 [-1.02, +5.83] | -0.32 [-1.10, +0.45] |
| 2022-23, n 7 370 | +1.21 [-0.59, +3.20] | +0.05 [-0.31, +0.45] |
| 2024-25, n 10 024 | -0.56 [-2.81, +2.08] | -0.29 [-0.61, +0.03] |
| all, n 19 444 | +0.37 [-1.07, +1.98] | **-0.17 [-0.40, +0.07]** |

The interval is ~6 times narrower. Reading: P6 finds starts twice as often as chance, but its money so far is the market's money.
(The trade pays 0.30% round trip, the basket is free of costs.)

## 2. What has to change, in numbers (2024-25)
Early entries 15.1%, +17.1% a trade, 36% of the move left to the peak is kept; the rest -3.68% a trade. Break-even needs ONE of:
early share 17.7%; or 44% of the remaining move kept; or the other trades at -3.02% instead of -3.68%.
Break-even is not an edge: the market-relative result must be above 0 as well. Calm coins (sd <= 4%, post hoc): early 20.0%, break-even
13.8%, +0.86%, but +0.08 [-0.41, +0.60] against the market.

## 3. The exit levers
13 exits on the same entries, rule written in the script before the run: choice before 2024 by the lower bound of the paired
market-relative gain, one look on 2024-25. Chosen: 3-ATR first stop; 2024-25: +0.00 [-0.04, +0.03], **NOT_CONFIRMED**.
The choice rule was poor: it prefers variants that change almost nothing. Before 2024 (choice data only):
- wider trail of 6 ATR: kept 42% instead of 36%, full cycles 376 instead of 325 (+16%), market-relative +0.12 [-0.10, +0.34];
- closing losers after 1-3 days: worse, it cuts 8-13 points of the early trades;
- no sale zone and no profit lock: raw profit grows, market-relative falls by 0.9-1.4: that profit is only a longer stay in the market.
The 6-ATR trail was NOT looked at on 2024-25.

## 4. Review of the GPT report of 2026-12-20 (books, on-chain flows; text only)
- Right: point-in-time check of on-chain data, honest "not confirmed", calendar-shift control.
- The main defect: BTC / ETH books are one number for the whole market, so they can only choose WHEN, never WHICH coin. The number of
  independent cases is the number of book regimes, not 6 096 trades. B: +0.99% in 2024-25, -1.10% in 2026, +1.93% with BTC rising.
- D + QVK with books: +2.19% against +2.04% of the control: the gain is +0.15, i.e. the calendar, not the model.
- Direction 1 (profitable Hyperliquid traders) was tested here on 406 days: IC -0.002 [-0.022, +0.018]
  (`leader-positions-history-lh-1219-spec.md`). Liquidation flushes by an OI proxy: 0 of 8. Both go to the end of the queue.

## 5. Task for GPT (to paste)
```
Цель: войти в многодневный рост монеты в его начале и выйти в конце. Работай до измеримого продвижения к ней.

Новая главная мера. Для каждой сделки: результат после издержек минус доход равновзвешенной корзины всех монет за те же часы.
Интервал 95% по месяцам. Рядом: доля ранних входов, доля удержанного движения у ранних входов, число полных циклов, охват трендов.
Почему: на P6 такой интервал в 6 раз уже обычного, и он показывает выбор монеты, а не рост рынка.

Точка отсчёта (P6, 2024-2025): ранних входов 15,1%; удержано 36% оставшегося движения; прочие сделки -3,68%;
минус рынок -0,29 [-0,61; +0,03]. Безубыточность: 17,7% ранних ИЛИ 44% удержания ИЛИ прочие -3,02%.

Шаг 1 (данные есть). Пересчитай этой мерой D, D+QVK, P6+HRQV, B+NVK, B через D+RV и B со стаканами. Новых правил не добавляй.
  Отдай таблицу: до 2024, 2024-2025, 2026. Дальше идут только модели, у которых среднее выше 0 в каждом периоде.
Шаг 2 (данные есть). Выход на тех же входах: стоп 4 ATR, трейл 6 ATR вместо 4, зона продажи и защита прибыли прежние.
  Один просмотр 2024-2025, парное сравнение. Успех: полных циклов больше на 10% и более, удержание выше, минус рынок не хуже -0,20 п.п.
  по нижней границе. Другие варианты выхода не перебирай.
Шаг 3 (новые данные). Стакан САМОЙ монеты вокруг сигнала: публичный архив bookDepth фьючерсов Binance с 2023 года. Не больше 6 признаков:
  изменение глубины покупки и продажи за 1 и 3 дня относительно нормы монеты, перекос, восстановление глубины после падения.
  Одна модель, цель: результат минус рынок. Обучение 2023-2024, один просмотр 2025, затем 2026. Сначала расчёт мощности.
  Успех: отобранная треть лучше остальных, нижняя граница выше 0, и ранних входов не меньше 17,7%.
Шаг 4 (начать сразу, параллельно). Теневой журнал B, D и D+QVK с записью до результата. P6 уже пишется в claude_crypto_bot.

Не повторяй: позиции лидеров Hyperliquid как ежедневный рейтинг монет, общие показатели BTC/ETH, закрытие убыточных через 1-3 дня,
открытый интерес, фандинг, taker и премию Coinbase/Upbit как фильтр P6. Всё это уже проверено.
Если шаг не проходит, назови, какая из трёх величин не сдвинулась, и выбери следующий источник под неё.
```

The -0.20 pp bound of step 2 follows from the paired half-width seen before 2024 (+/-0.22): at -0.10 a true gain of +0.12 would pass only
half of the time.
