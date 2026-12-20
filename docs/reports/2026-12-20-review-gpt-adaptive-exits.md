# Review of GPT's adaptive exits (2026-12-20) and the next task

Text of the report only. Own replay: P6 signals 2018..2025, 2026 not read, script
`D:\Projects\claude_crypto_bot\trader\runtime\review_1220\cut.py`. "Minus market" = trade minus an equal-weight basket over the same hours.

## 1. What holds
**B (6-ATR trail after three rising closes and +2 ATR) repeats on our data.** Full cycles 325 -> 354 before 2024 (+8.9%), 265 -> 289 in
2024-25 (+9.1%); GPT has +6..+9%. Minus market, paired: +0.07 [-0.02, +0.17] and +0.02 [-0.07, +0.12]. It catches more ends of trends and
costs nothing against the market. It does not make money by itself.

## 2. The proposed next stage cannot reach the goal
GPT wants to tell a dip of a good trend from a wrong entry at the early cut (A). From its own numbers: 4 443 wrong trades x +1.89 pp over
14 961 trades = **+0.56 pp even with perfect knowledge**, and the mean trade is -0.76. Our replay, 2024-25:

| minus market | 2024-25 | before 2024 |
|---|---|---|
| base exit | -0.28 [-0.60, +0.04] | -0.03 [-0.37, +0.30] |
| A, always cut | -0.27 [-0.55, +0.04] | -0.06 |
| **perfect knowledge at the cut** (hindsight, impossible) | -0.10 [-0.42, +0.24] | +0.16 |
| perfect knowledge + B | -0.06 [-0.38, +0.28] | +0.26 |

A real model was tried: 13 features known at the cut (coin against the market, structure low, depth of the fall, recovery from the low,
volume, volatility), five models, choice on 2022-07..2023-12, one look on 2024-25. AUC for the early trends 0.634 on the choice period,
**0.584** on the look; 99 of 199 early trades saved, 1 711 of 2 969 wrong ones cut; gain over the base exit **+0.00 [-0.08, +0.09]**.
Directions 1, 3 and 4 of the report are covered by this; 2 (absorption of sales) is not, but it is under the same ceiling.
The "313 trades" are defined by hindsight (they are the ones that rose), so a large loss from cutting them is partly by construction.

## 3. The benchmark must be fixed first
The same trades give -0.28 against a basket rebalanced every 4 h and **-0.03 [-0.37, +0.32]** against a basket bought once and held. The
definition moves the answer by 0.25 pp, as much as any effect under study; the ceilings above would move up by about as much. GPT's -0.79
(2024-26) and our -0.28 (2024-25) cannot be compared until it is fixed. Both versions must be shown.

## 4. The lever that is large enough
In 2024-25 an early trade earns +17.1%, the others -3.68%: **every +1 pp of early share adds +0.21 pp per trade.** Perfect cutting adds 0.18.
From 15% to 20% of early entries adds about +1.0 pp. So the work moves from the exit back to the choice of the coin, with new data.
Power: with ~6 000 signals on perps in 2024-25, one third selected, an effect of ~1.0 pp is detectable at 80%.

## 5. Task for GPT (to paste)
```
Цель прежняя: войти в многодневный рост в его начале и выйти в конце.

Решение по выходам. Вариант B принимаем как выход по умолчанию для исследований P6: он дал +6..+9% полных циклов у тебя и +9% на независимом
повторе. Сопровождение больше не перебираем. Идеальная отсечка ошибок добавила бы только +0,56 п.п. при средней сделке -0,76%; модель
распознавания просадки (13 признаков) на 2024-2025 дала прибавку +0,00 [-0,08; +0,09]. Пять предложенных направлений по просадке не начинай.

Шаг 1. Зафиксируй меру «минус рынок» в двух видах: корзина с перебалансировкой каждые 4 часа и корзина «купил и держи» за часы сделки.
  Покажи обе для P6 отдельно за 2024-2025 и 2026. Наш ориентир за 2024-2025: -0,28 и -0,03.
Шаг 2. Этой мерой пересчитай с выходом B: D, D+QVK, P6+HRQV, B+NVK, B через D+RV. Без новых правил.
Шаг 3, главный. Подними долю ранних входов. Каждый +1 п.п. даёт +0,21 п.п. на сделку; цель: с 15% до 20% в отобранной трети.
  Данные: стакан САМОЙ монеты, публичный архив bookDepth фьючерсов Binance с 2023 года.
  До 6 признаков, известных к моменту входа: глубина покупки и продажи к норме монеты за 30 дней, их изменение за 1 и 3 дня, перекос,
  скорость восстановления глубины после падения. Одна модель. Обучение 2023, выбор 2024, один просмотр 2025; 2026 отдельно, после решения оператора.
  Сначала число сигналов с данными и расчёт мощности.
  Успех: ранних входов в отобранной трети не меньше 20% и выше остальных (нижняя граница > 0); минус рынок > 0 в обоих видах корзины.
Шаг 4. Запусти теневой журнал сегодня: P6, B, D, D+QVK, для каждого оба выхода, исходный и B. Запись до результата.

Если шаг 3 не проходит, следующий источник под ту же величину: накопление монеты крупными кошельками, только со своей записью с
сегодняшнего дня, потому что история таких данных пересматривается.
```
