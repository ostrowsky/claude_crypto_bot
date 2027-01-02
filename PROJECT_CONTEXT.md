# Claude Crypto Bot — Project Context

## Назначение

Telegram-бот для сканирования Binance Futures/Spot в режиме реального времени и генерации ранних сигналов BUY на монеты, которые к концу дня окажутся в топе по росту (top gainers).

**Главная метрика успеха (North Star):** максимально ранний BUY на монеты,
которые войдут в неизменяемый later-EOD top-20 по дневному росту:
`EarlyCapture@top20 = mean(coverage × realized_capture × time_lead)` по
winner-days из `watchlist ∩ global-top20`. Цель — **0.40**, минимально
приемлемо — **0.25**. Старый бинарный
`watchlist_top_early_capture_pct` из critic-отчётов — отдельная deployment
диагностика. Пока ground truth строится из rolling-24h snapshot того же момента,
North Star обязан называться **предварительным** и не доказывает прогресс.

С 2026-08-14 метрика публикуется вторым числом — на неизменяемых later-EOD
метках из биржевых klines (`NS_IMMUTABLE_LABELS_ENABLED`,
`files/immutable_labels.py`). Именно **рядом**, а не вместо. С 08-14 по 08-17 в JSON стояло
`immutable_comparable_to_primary = False`: хранилище содержало только вотчлист, и
у двух чисел были разные знаменатели. Это больше не так — см. обновление ниже. Оставшееся условие для снятия «предварительного» — чтобы на
снапшотную метку перестал опираться и `train_top_gainer`; этот флаг включён
**2026-08-17**, вместе с `TRAIN_DAY_GROUPED_SPLIT_ENABLED`.

**Важная поправка.** `top_gainer_model.json` **не** кормит hard veto ранкера,
как утверждалось раньше в этом файле. `ranker_top_gainer_prob` берётся из
top-gainer модели, обучаемой внутри `ml_candidate_ranker.py`. Файл
`top_gainer_model.json` читает `enhanced_signals` и превращает в
`top_gainer_bonus` — прибавку к entry-score. За сутки `ranker_hard_veto` не
сработал ни разу из 2 573 блокировок. Лестница бонуса теперь калибруется под
каждую модель (`bonus_threshold` на квантиле базовой ставки): на зашитых порогах
честная модель давала бонус 37.1% кандидатов вместо 12.2%, после калибровки —
12.9%.

**С 2027-01-02 первичная метрика — `NS_EarlyCapture_top20_v5`** (v6 — от начала роста, v7 — утренний отчёт): то же значение,
но лидеры дня выбираются только среди МОНЕТ. Токены акций и стейблкоины (145 из 539 пар) с июня 2026 занимали места: 29 лидеров
вместо 36 за 18–31.12. Значение v2 идёт рядом как `all_pairs_*`, прошлые окна пересчитаны в поле `history`.

**С 2026-08-17 по 2027-01-01 первичной была `NS_EarlyCapture_top20_v2`.** Считается на
неизменяемых later-EOD метках, `label_provenance = immutable_later_eod_klines`,
знаменатель `global_top20_intersect_watchlist_from_label_store`. Метрика
**версионирована, а не переопределена**: старое значение едет в том же payload
как `legacy_early_capture` / `legacy_n`, чтобы историческую серию можно было
восстановить (TH-04). Текущее чтение за 30 дней: **v2 = 0.129 (n=28, cov 0.82)**
против legacy 0.072 (n=38, cov 0.58). Откат — `NS_IMMUTABLE_LABELS_ENABLED=False`.

**Обновлено 2026-08-17.** Хранилище меток расширено на **глобальный** универсум
USDT (734 пары запрошено, 530 отдали данные, ~497/день за 240 дней;
`build_global_labels.py`), поэтому `watchlist ∩ global-top20` воспроизводится из
биржевых klines и два значения North Star стали сопоставимыми
(`immutable_comparable_to_primary = True`). Максимальный период (109 дней):
протекшая **0.0727** (cov 0.62) против неизменяемой **0.1041** (cov 0.75); за
30 дней 0.072 против 0.129. Честное число ВЫШЕ, потому что старая метка
ранжировала скользящие 24 часа и засчитывала как промахи ночные взлёты, которые
бот поймать не мог. До цели 0.40 по-прежнему далеко; изменилось то, что числу
теперь можно верить. Делистнутые пары невосстановимы (TH-05).

### Цель: многодневный рост (оператор, 2026-12-16)

«Ловить в начале многодневный возрастающий тренд и выходить из него в конце тренда — это цель сигнального
бота», даже если короткие колебания пройдут незамеченными. Повод: TRX +10% за 05–16.12. Главная метрика
по-прежнему считает лидеров дня и эту цель не измеряет. Первая проверка
(`multiday-trend-signals-1216-spec.md`): 216 ценовых правил с выходом по слому тренда, выбор на 2018–2023.
Победитель (максимум за 5 дней, половина монет выше MA25, выход на 3σ от максимума) **ОТВЕРГНУТ на единственном
взгляде 2024–2026**: −0.71% на сделку [−5.45, +4.25]; ранних входов 36% при 37% времени в позиции.
Уточнено в тот же день (проверка GPT, ошибка разметки исправлена, вердикт прежний): новые входы попадают в начало
тренда чаще сдвинутых (12.6% против 8.4%, подсчёт задним числом), но это не окупается; вход у начала И выход в
пределах суток от вершины — лишь 5.7% трендов. Правило GPT (максимум за 24 часа, выход по ATR) тоже без
преимущества (2026: −0.9..−1.6% на сделку, как у сдвинутых входов). Эту сетку на этих годах не перепроверять. Сам бот забирает 6.7% таких трендов (медиана
удержания 2.1 ч). В бота ничего не внедрено.

**Quiet-recovery detector, exits (2026-12-17, `recovery-exits-1217-spec.md`): NOT_SHOWN.** GPT's detector, frozen, on
554 coins it was not designed on. It finds trend starts better than random entries of the same month (2024-26: 19.0% vs
12.3% early), but no exit turns that into proven money. 12 exits chosen before 2024; the pick (8 ATR trail) on its
single 2024-26 look: excess +2.03 pp [-0.06, +4.53], net +4.26% [-3.29, +14.24], 0 sales near the peak. With its own exit
-0.45% per trade. Do not re-test this grid. Research only, nothing deployed.

**P6 on new data (2026-12-18, `p6-new-data-1218-spec.md`).** The price-only entry rule P6 is frozen in `trader/p6_core.py`.
Stage 0 on our archive (697 pairs, 24 282 signals): early entries 15.7% vs 9.0% for the same coin 7-60 days later and 8.5% for
random coins of the same month (+7.2 pp [+5.4, +9.2]); net +0.07% per trade [-1.20, +1.48], not shown. Forward journal:
task `CryptoBot_TraderP6Journal` (every 30 min, works once per 4h bar, public GET, no order, flag `P6_JOURNAL_ENABLED`),
store `trader/runtime/p6_journal/`; one look at >= 4 300 resolved signals and >= 40 weeks (~autumn 2027). Do not peek at outcomes.
- **Other coins (145 on OKX / Bybit, never on Binance), one look: PARTIAL.** Early 15.3% vs 7.9% (+7.4 pp [+4.4, +10.8]); net
  +0.95 pp [-0.81, +2.85]. The entry is a market property, not a fit to Binance coins; money is not shown.
- **New information, one look each on 2024-25: 0 of 3 pass.** Selected minus rest: Coinbase / Upbit demand -0.38 pp, futures
  positioning -0.91, taker-buy share -0.05; against random picks of the same month and volatility -0.12 / -0.05 / +0.13 pp.
- **Entry selection for P6 is closed (stop rule).** Do not re-test these features or another price filter on it. 2026 not opened.
- **Where P6 loses the result (2026-12-20, `docs/reports/2026-12-20-p6-where-the-result-is-lost.md`).** Measured minus an equal-weight
  market over the same hours the interval is ~6 times narrower: 2018-25 -0.17 pp [-0.40, +0.07], so P6's money is the market's. Use this
  measure for every next test. 2024-25: early 15.1%, 36% of the remaining move kept; break-even at 17.7% early or 44% kept.
  13 exits, one look: NOT_CONFIRMED. A 6-ATR trail (+16% full cycles before 2024) is the next one to test; own-coin book depth after it.
- **Early cut of P6 trades (2026-12-20, `docs/reports/2026-12-20-review-gpt-adaptive-exits.md`): NOT_CONFIRMED.** Even perfect knowledge at
  the cut leaves 2024-25 at -0.10 minus market. GPT's exit B (6 ATR after three rising closes and +2 ATR) repeats: +9% full cycles in both
  periods, neutral to the market. Do not search exits further; +1 pp of early share is worth +0.21 pp a trade. The market benchmark must be
  stated (rebalanced -0.28, buy-and-hold -0.03 on the same trades).
- **Own-coin order book and exit B (2026-12-20, `p6-own-depth-1220-spec.md`).** Exit B (6-ATR trail after three rising closes and +2 ATR):
  +9..13% full cycles in every period and better on both market measures, not proven above zero after 2024; the P6 journal logs it as
  `exit_b`. Depth model (6 features of the coin's own futures book, 77 000 day files) on its one 2025 look: NOT_PASSED, the selected third
  is worse (early 11.3% vs 15.2%). Post hoc only: a one-day shift of the book towards bids has the same sign in 2023-25.
- **CORRECTION (2026-12-21, `docs/reports/2026-12-21-independent-review-p6-plan.md`): P6's early share is geometry, not prediction.** On shuffled
  bars P6 has 15.8% early entries, on real ones 15.5%; against random bars at the same distance from the low -0.02 pp [-2.73, +2.21]. Stage 0
  and the other-coins result above do not show prediction; do not use the early share as a target or "+0.21 pp per pp". Every entry rule must first
  beat shuffled bars and random bars of the same position. Next: this control on 2024-25, then low-turnover coins (+1.99 pp [+1.12, +2.84] over
  the rest for random entries, 2018-23, exploratory, weak in 2023).
- **P6 DROPPED as a base of selection (2026-12-21, `p6-matched-control-1221-spec.md`).** 2024-25 against bars in the same position (`trader/p6_null.py`):
  +0.12 pp a trade [-0.31, +0.59], early +2.3 pp [-0.4, +5.0]. No further filter, exit or source on P6 signals. The P6 journal's look now
  needs both controls (amended at 0 resolved signals). Every new entry rule goes through `p6_null` first.
- **Low-turnover coins (2026-12-22, `low-turnover-coins-1222-spec.md`): NOT_PASSED on 2024-25.** Lowest 40% by turnover minus the rest, multi-day
  long trades, real costs: +0.85 pp [+0.44, +1.29], both years. But against the market +0.15 [-0.16, +0.48], without the best 1% -0.53, net
  -0.87%: liquid coins are worse, quiet ones do not earn. Not a trend detector. Do not re-test turnover thresholds on 2024-25.
- **Large token holders on-chain, pilot (2026-12-22, `holders-pilot-1222-spec.md`): STOP, by a hair.** 30 middle-activity ERC-20 tokens, 2020-22: exchange-like
  hubs and contracts make 50.3% of the weekly changes among the top 100 holders (limit 50%; over tokens [46.7, 54.1]), and exchange cold wallets hide in
  the rest. Coverage 44% of entries, with a hand list. Feasibility stop: no price outcome was computed, accumulation is not refuted. Transfers
  2017-07..2022-12 stay in `trader/runtime/holders/` (220 MB).
- **Exchange outflows of tokens (2026-12-22, `exchange-flows-1222-spec.md`): NOT_PASSED, one look at 2021-22.** Multi-day trades after a week of unusually
  strong outflow from exchanges (239 addresses found causally, 30 ERC-20 tokens) minus the other weeks: -0.38 pp a trade [-1.47, +0.65]; against bars in the
  same position -0.42 [-1.53, +0.66]. A gain above ~0.65 pp is ruled out for these tokens. Do not re-test with another window or threshold.
- **GPT's models B, D, D+QVK, B via D+RV (2026-12-22, `gpt-models-null-1222-spec.md`): all four CLOSED, data before 2024.** D is a re-creation (its
  score features are partly ours). Early share on real / shuffled bars: B 13.2 / 14.1%, D 20.1 / 20.4%, D+QVK 23.1 / 21.8, B via D+RV 21.1 / 23.7. Money
  minus same-position bars: +0.08 [-0.22, +0.41], +0.10 [-0.26, +0.44], -1.39 [-3.47, +0.17], +0.03 [-0.65, +0.60] pp a trade. Do not build filters, exits or
  sources on them. Shuffle all coins in the same order (`gpt_models.shuffle`), otherwise correlation filters have no valid null.
- **One-day order-book shift towards bids (2026-12-22, `book-shift-1222-spec.md`): CLOSED.** The post hoc leftover of the depth look, by money, exit B,
  2023-25. Selected third minus the rest: P6 signals +0.07 pp [-0.56, +0.79], ordinary bars of 30 liquid perps -0.13 [-0.51, +0.23]. Do not re-test
  its windows, levels or thresholds on these years.
- **Protocol fees (DefiLlama) as a source, feasibility (2026-12-22, `protocol-fees-feasibility-1222-spec.md`): STOP on today's history.** 165 coins, enough power
  (0.44 pp), but the history is rewritten: against 47 archived snapshots the rank correlation of fee growth is 0.80 (limit 0.85) and 67% of the coins were
  present that day (limit 70%). Do not backtest on today's DefiLlama history. No price outcome was computed. Data in `trader/runtime/protocol_fees/`.
- **Growth of protocol fees as published that day (2026-12-22, `fees-as-published-1222-spec.md`): NOT_PASSED, one look, not refuted.** 42 archived snapshots
  2023-05..2025-04, 105 coins, entries of the next 7 days, exit B: top third minus the rest +0.34 pp [-0.31, +1.07], against same-position bars +0.24
  [-0.46, +0.94], against the market -0.06. Only a gain above ~1.1 pp is ruled out. Do not re-test another window, share or ratio on these snapshots.
- **BTC surge of 2026-12-22 (`btc-early-signs-1222-spec.md`): why the bot was silent, early signs.** At 20:30 UTC BTC fired `surge` and `impulse`; surge wins, becomes
  `impulse_speed`, which is paused, so it is renamed `trend` and hits the RSI cap 72 (BTC 78.7). Letting such bars in is NOT supported: 2018-25 -0.35 pp a trade
  [-0.50, -0.18], all 8 years negative, same as the impulse entries the bot takes. A market-wide rise before BTC: +0.13 pp over 4 h [+0.03, +0.23], below costs, and it does not
  announce surges (4.5% vs 4.8% of ordinary hours). In this one case Zcash jumped 35 minutes earlier, on news. Do not re-test these rules.
- **A separate BTC trend signal (2026-12-25, `btc-trend-signal-1225-spec.md`): NOT_PASSED on 2023-26.** Trigger: 264 BTC blocks and no entry from 12-22 to 12-25; at 47 577 the correlation guard blocked
  it for ETH and BCH. Of 4 entries x 2 long exits the choice on 2018-22 was a rebound of 2 sd with a 2.5-sd trail: catches 37% of the trends at one third (shuffled bars 50%), 59% of the signals false,
  net +1.08% a trade (shuffled +0.92). It keeps 71% of the rises by being in the market 66% of the time. Second look, a 20-day high with exit B:
  NOT_PASSED, not shown: catches 18% against 15%, net +1.41% against +0.83 (78% of the worlds below, 97.5% needed). Price entries on BTC alone are finished on 2023-26; do not re-test.
- **Two acceptance levels (operator, 2026-12-25, `acceptance-levels-1225-spec.md`).** Trial signals (logged or marked "trial", at most 2 a day): 80%, mean net > 0, and ahead of 4 of 5 shuffled histories. Money and live
  gates: unchanged. Finished and running tests are not re-judged.
- **Trend picker (2026-12-25, `trend-picker-1225-spec.md`): passes 80% on 2024-25, NOT recommended.** One CatBoost model ranks the 93 coins every 4h, at most 2 signals a day, exit B, target = first third of a multi-day
  uptrend. 254 signals (0.35 a day), early 22.5%, net +0.84% a trade, against all coins at the same bar +0.86 pp [-0.08, 1.84] (80%). But three of five shuffled histories give more (+0.93..+1.03), and without the 5 best trades net
  is -0.02%. The early lead is geometry again. 2026 not opened. Do not re-test its features, targets or caps.
- **Revision of all rejected price rules at 80%, with GPT's rules and combinations (2026-12-25, `rules-revision-1225-spec.md`): 0 of 3 pass.** 29 triggers x 16 filters (one, two, or a second trigger) x 5 exits = 21 841
  combinations, at most 2 signals a day. 518 qualified on 2018-23, but 1 185-1 663 did on shuffled histories. Finalists on 2024-25, money against the same bar: +0.31 [-0.50, 1.17], +0.16 [-0.48, 0.80], -0.86 (80%). The best 5% of 2018-23
  (+2.00 pp) give -0.19 pp in 2024-25, rank correlation -0.07: past advantage of a price rule does not carry over. Do not re-test this library or its mixes. At 80% only CAP_W4_X50_H24 and SIG-01 stand; both run forward.
- **New free data sources (2026-12-25, `outside-sources-1225-spec.md`): none starts a trade in time.** Network use (Coin Metrics), Wikipedia readers, Bitfinex margin longs, 121 464 news headlines; 13 candidates, exit B, at most 2 signals a day.
  Growth of coin holders repeated its money advantage on 2024-25 (+1.16 pp [0.55, 1.79], 80%) but was NOT_CONFIRMED on 32 other coins (+0.15 [-0.89, 1.20], early -3.7). Active addresses: -0.63 on 2024-25. News: 0 of 3 qualified
  on 2018-23, and the sign is reversed (daily rank correlation -0.023, t -3.4): a burst of news comes late. Do not re-test these on these years.
- **News burst as a warning (2026-12-25, `news-warning-1225-spec.md`): 0 of 12 variants qualify on 2018-23, 2024-25 stays unopened for news.** On 5 837 trend trades (new 5-day high, exit B) selling at a burst costs -1.41 pp a changed trade
  [-2.54, -0.21] (80%): better than a sale at a random moment, but it cuts the big winners (-22.6 pp each). Skipping entries gives nothing. Only a strong burst (z >= 3) at +5% profit is above zero, +2.73 [-2.01, 7.97], on 38 cases: an observation.
- **Двухступенчатые сигналы: широкий детектор GPT и фильтр CatBoost (26.12.2026, `alert-cascade-1226-spec.md`): все пять вопросов не пройдены на 2020–2023, 2024–2026 не открывались.** 77 сигналов в день находят 76,5% начал трендов, но на
  перемешанной истории 77–80%. Фильтр лучше случайного отбора (+8,0 п.п. начал; при цели «полный цикл» +17,8 п.п. циклов), но на каждой перемешанной истории выигрыш больше (+21..+26; +22..+24). Лучшие 0–2 в день: впереди 0 (цель «начало») и 2 (цель «цикл») из 5 перемешанных историй.
  Пробой после коррекции хуже обычных баров месяца: −0,81 п.п. [−1,17, −0,45] (80%). Доли, обходы фильтра и пороги повторно не проверять. «Убрано ложных» показывать только рядом с «убрано всех сигналов».
- **В какие дни входить, по состоянию всего рынка (26.12.2026, `market-open-1226-spec.md`): правило зачёта на 2019–2023 пройдено, но открывать 2024–2025 не рекомендуется.** Обычные входы в открытые дни минус закрытые: +2,20 п.п. [−0,52, 4,91] (80%), выше 18 из 20
  перемешанных историй. Но всё это 2021 год: без него +0,52, внутри года −0,29 [−2,82, 2,32]. Правило «когда» обязано работать и внутри года. Эти четыре признака (доля растущих монет, волатильность, разброс, BTC за 30 дней) на 2019–2023 повторно не проверять.
- **Ансамбль, шаг 1: модель «держать или продать» каждые 4 часа (26.12.2026, `hold-model-1226-spec.md`): НЕ ПРОШЛА на 2019–2023, 2024–2026 не открывались.** 65 551 обычный вход, за вычетом рынка: −0,20 п.п. к выходу B [−0,38, −0,02] (80%), ниже всех пяти
  перемешанных историй; 55% сделок продаёт в первые сутки. Эту цель и признаки повторно не проверять. Только задним числом: простой стоп 8 ATR до 90 дней даёт +2,59 п.п. к выходу B (перемешанные −0,93..+0,10), почти всё из 2020–21, в 2022 году −5,6%; нужна
  отдельная проверка с ограниченным портфелем. Сигналы сравнивать с ТЕМ ЖЕ БАРОМ, а не с тем же днём (первые два сигнала дня выглядят хорошо и без модели).
- **Терпение как правило: стоп 8 ATR, случайные входы, 2 в день, 20 позиций (26.12.2026, `wide-hold-1226-spec.md`): зачёт ПРОЙДЕН на 2018–2023 (окно частично уже видели), 2024–2026 не открывались.** За вычетом рынка +2,26 п.п. на сделку [−0,14, 5,16] (80%), выше 20 из 20
  перемешанных историй: рост длится дольше, чем при случайном порядке. Но с реинвестированием результат как у выхода B (оба ×4,0) при более глубоком падении (−85% против −61%) и как у корзины с 85% капитала. Остаётся выход B. Выходы разной длины сравнивать портфелями, а не по сделкам.
- **ИСПРАВЛЕНИЕ: контроль на перемешанных историях был предсказуем (26.12.2026, `shuffle-defect-1226-spec.md`).** Перестановка отдельных 4-часовых свечей внутри 60 дней отрывает движение от его отката, и модель «зарабатывала» там +6,4..+8,0 п.п. на сделку. Новый контроль: `trader/fair_game.py` (настоящие размеры движений, случайные знаки, миры >= 1001), проверен:
  модель получает на нём −0,01 п.п. Пересмотр: **модель выбора монет (trend picker) выше 5 из 5, возражение снято** (2024–2025 +0,86 п.п., p 0,88; без 5 лучших из 254 сделок ничего не остаётся; взгляд на 2026 затем не прошёл, см. ниже). Каскад по-прежнему не прошёл, широкий стоп по-прежнему 20 из 20. Любой контроль сначала должен показать, что модель на нём ничего не зарабатывает.
- **Модель выбора монет, единственный взгляд на 2026 (26.12.2026, `trend-picker-2026-1226-spec.md`): НЕ ПРОШЛА, закрыта.** 120 сигналов, 0,33 в день, +0,99% на сделку, но все монеты в те же моменты дают +1,16%: разница −0,17 п.п. [−0,89, 0,63], p 0,39, выше 3 из 5 честных случайных историй. Ранние входы (+11 п.п.) — геометрия. Не перепроверять.
- **Шаг 2 ансамбля, модель входа, 2 лучшие монеты в день (26.12.2026, `entry-model-1226-spec.md`): НЕ ПРОШЛА на 2019–2023, 2024–2026 не открывались.** Преимущество над монетами того же дня +0,25 п.п. [−0,25, 0,78], p 0,73, без 2022 года −0,30; ранних входов 10,9% против 11,1%. Не перепроверять эти признаки с целью «лучше монет того же дня».
- **Терпеливый выход на сигналах самого бота (27.12.2026, `bot-signals-patient-exit-1227-spec.md`): НЕТ по обоим вопросам.** 2 140 сигналов с марта 2026 с выходом B: −1,66% на сделку (с выходом бота −0,40%), портфель ×0,40 против ×0,22, корзина всех монет ×0,72. Против обычных монет в том же баре
  с тем же выходом −0,49 п.п. [−0,73, −0,28] (80%), хуже всех 200 портфелей из случайных монет. Выход не исправляет входы, которые хуже случайных. Сообщение «тренд закончился» не добавляется; другие стопы на этих входах не перепроверять.
- **Собственная ветка: карта предсказуемости и сигнал «тихий рост» (27.12.2026, `predictability-map-1227-spec.md`, `quiet-riser-1227-spec.md`): НЕ ПРОШЁЛ, 2024–2025 не открывались.** 325 сочетаний дневных признаков цены и оборота, срока и группы на 2018–2023 годах, единая поправка по 100 честным случайным историям: 5 слабых мест
  (умеренно выросшие вчера, умеренно отстававшие 60 дней: от +0,30 до +0,66 п.п. до комиссий, к 2023 году почти исчезают). Самая сильная закономерность отрицательная: вчерашние лидеры роста теряют 0,28 п.п. за день. Сигнал: +0,29 п.п. на сделку [+0,04; +0,53] (80%), выше 19 из 20 историй, но плюс лишь в 3 годах из 5 и ×1,85 против
  ×4,6 у корзины всех монет. У бота 39% сигналов приходятся на сильнейшую пятую часть по росту за 24 часа и отстают от обычных монет на 0,83 п.п. Выбор монет по дневным ценам и обороту на 2018–2023 не перепроверять.
- **Сигналы бота без сильнее всего выросших за 24 часа монет (27.12.2026, `extended-coin-filter-1227-spec.md`): РАЗМЕН, не рекомендуется.** Сигналов на 39% меньше, с выходом B лучше на 0,57 п.п. [−0,03; +1,15] (80%), но доля ранних покупок тренда та же (9,9%), с выходом бота −0,42% на сделку, и теряются 304 из 551 лидера дня (ранних 60 из 154, как при случайном удалении).
- **Лимит двух сигналов в день снят оператором 27.12.2026:** «сигналов может быть больше приоритет - их качество». Новые проверки судятся по качеству, число сигналов только сообщается; законченные не пересматриваются.
- **Покупка после обвала всего рынка (27.12.2026, `crash-hold-1227-spec.md`): лучший сигнал на сегодня.** Половина из 100 ликвидных монет упала на 10% за 4 часа, 55 событий за 2020–2023. Удержание с выходом B прошло по правилу (+6,40% на событие против +3,73% за 24 часа, p 0,83), но весь выигрыш даёт 2021 год (без него −0,1 п.п., 2022 −3,08%): остаются 24 часа.
  Треть монет, упавших сильнее всего, на 24 часа: +5,09% [+3,25; +6,93] (80%), 75% событий в плюсе, плюс во все четыре года, но треть выбрана на этих же событиях. Это отскок на день, а не начало тренда (ранних входов 6,8% против 10,6%).
  **Взгляд на 2024–2025: ПРОШЁЛ на уровне 80%.** 14 событий, вся корзина +6,45% [+3,02; +10,40], без 10.10.2025 +3,70; треть лучше корзины только за счёт этого события, поэтому берётся вся корзина. На 93 монетах бота при покупке через час +3,34% [+1,66; +5,12]. Пробное сообщение работает в боте, см. §7.
  CAP-SHADOW стояла с 15.12 по 27.12 (пустой файл кэша) и имела ложные −50% (нескачанные свечи приняты за снятие с торгов): оба дефекта исправлены, событие 04.12 = +0,13%. Ежедневный отчёт трейдера теперь называет остановившиеся записи.
- **Каскад «режим рынка → своя модель» (2026-12-27, `regime-cascade-1227-spec.md`): режимы НЕ помогают, 2024–2025 не открывались.** Четыре режима (рынок за 30 дней вверх/вниз × волатильность), модель по рангам 13 дневных признаков, 7 дней, проверка 2020–2023. Каскад выбирает монеты на +0,61 п.п. лучше монет того же дня, одна модель без режимов
  на +0,54 [+0,32; +0,78] (80%), выше 50 из 50 честных историй, 4 года из 4; разница +0,06 [−0,15; +0,28] не проходит. Сильные стороны режима не повторяются (0,09). Рынок после одного и того же режима: +11,5% в 2021 и −6,0% в 2022. Одна модель годится как кандидат для корзины от 10 монет (93 монеты, лучшие 10: +0,49 [+0,18; +0,81], в 2023 только +0,06),
  не для отдельных сигналов. Режимы на этих признаках и годах заново не проверять.
  **Взгляд на 2024–2025 для одной модели (10 лучших из 93, 7 дней): НЕ ПРОЙДЕН.** Преимущество повторилось: +0,34 п.п. [+0,07; +0,61], выше 98% честных историй, оба года (+0,49 и +0,19), но без 5 монет остаётся +0,04, а чистый результат −0,15% за неделю (2025: −1,98): сам список терял 0,19%. Это относительная оценка монет, а не сигнал к покупке; как сигнал заново не проверять.
- **Оценка монет как фильтр сигналов бота (2026-12-27, `coin-rating-filter-1227-spec.md`): НЕ ПРОЙДЕНО.** Убрать монеты нижней половины по оценке (42% из 6 178 сигналов): +0,21 п.п. [−0,24; +0,71] (80%) на выходе B, 5 месяцев из 9, +0,006 с выходом бота, потеряно 73 из 145 ранних лидеров дня (случайно было бы 62).
  Вместе с фильтром по росту за сутки сигналы лишь сравниваются с обычными монетами (−0,02 п.п., посмотрено задним числом). Других фильтров по свойствам монеты на этих сигналах не искать.
- **Каждый вид входа против обычных монет (2026-12-27, `entry-kinds-1227-spec.md`): НЕ ПРОЙДЕНО.** Отбор на марте–июле, оценка на августе–декабре, 7 072 сигнала: единственный хороший вид весны (alignment 1h, +0,83 п.п.) дал осенью −1,16, порядок видов не повторяется (−0,18), с выходом бота теряет каждый вид. Нужен новый источник входов.
  Разведочно: `impulse` 15m устойчиво плох (−2,59 и −1,69 п.п., 530 сигналов, 5% ранних трендов против 10%); отключение стоит 16 из 154 ранних лидеров дня. Решает оператор.
- **«Массовое подтверждение» GPT (от 10 сигналов P6 на одном баре), разведочная проверка на данных до 2024 года (`docs/reports/2026-12-27-review-gpt-mass-signals.md`).** +0,55 п.п. к обычным монетам того же бара, выше 19 из 20 честных случайных историй, но −0,11 без 5 групп из 206, и с размером группы не растёт.
  Сам момент ничего не даёт (обычные монеты +0,73% в эти бары, +0,91% в остальные). Группа — одно событие; случайная история должна иметь общий для монет знак рынка, перемешивать монеты порознь нельзя.
- **The ML goal gate ran on the OLD rule for 3.5 h on 2026-12-22: the nightly run took 24.7 h (FIXED 2026-12-23, `goal-model-order-1223-spec.md`).** The goal model was trained
  last, after rl_memory; now it comes right after ml_signal. Open: the run itself is slow on a loaded machine, and over 24 h it makes the next night's run be skipped.
- **Public leaders (Hyperliquid, 2026-12-18, `docs/reports/2026-12-18-leader-strategies.md`).** Top-100 accounts earn by slow
  directional positions (1 638 M USD, 44 accounts) and by holding spot (917 M, 36); market makers are 3 accounts. Against 60 losers: no
  common entry rule; leaders gained when BTC fell (net short), losers were long. Descriptive, selected on outcome.
- **LP, hourly record of those accounts' positions (`leader-positions-lp-1218-spec.md`): OFF since 2026-12-19 (operator, after LH below).**
  Flag `LEADER_POSITIONS_ENABLED = False`, task disabled, no look was made; the snapshots stay. It was: task
  `CryptoBot_TraderLeaderPositions` (every 15 min, works once per UTC hour; flag `LEADER_POSITIONS_ENABLED`; public data, no order),
  store `trader/runtime/leader_positions/`, frozen list `trader/leader_cohort.json` (100 winners, 60 losers). One look at >= 200 counted
  days (~July 2027): does winners minus losers net position rank coins over the next day. Do not peek at outcomes.
- **LH, the same question on history (2026-12-19, one look, `leader-positions-history-lh-1219-spec.md`): NOT_CONFIRMED.** Positions rebuilt
  from fills, cohorts chosen each month by profit known then, 406 days 2025-07..2026-11: IC -0.0024 [-0.0223, +0.0184], net -0.061 %/day
  [-0.174, +0.058]. Covers slow accounts only (fast ones have no deep history). Do not re-test on these days.
- **AS, long BTC / short alt basket (`altshort-as-1218-spec.md`): STOP on 2023-25, not refuted.** +0.093 %/day [-0.001, +0.175]
  equal weight, +0.080 [-0.002, +0.151] beta-neutral, in a window that favours it. Power on 2020-22 is 13%; not opened.

### Новая цель — дневная выручка, в отдельном приложении-трейдере (оператор, 2026-10-10)

Следующая фаза оператора — бот, который сам торгует на **демо**-счёте Binance (покупка, TP/SL на
бирже, продажа) с целевой метрикой **дневная выручка**. Он строится как **отдельное приложение
`trader/`** и не меняет этого сигнального бота (оператор, 2026-10-10). Метрики и North Star этого
бота не меняются.

Базовая линия для работы трейдера (`trader/_backtest_daily_revenue_baseline.py`, 5 753 реальных
сигнала бота, 03-03..10-10): торговля ими как есть теряет −0.83%/день после комиссии 0.20%, все 8
месяцев в минусе. Реплей E1 с капиталом и издержками 8 б.п. на сторону даёт −1.17%/день на
июле–октябре. Дорожная карта: `docs/specs/features/autonomous-trading-roadmap-1010-spec.md`.

### Уточнение цели: только лидеры (оператор, 2026-09-27)

«Ловить одного, максимум трёх лидеров дня и держать столько, сколько нужно,
собирая их рост; мусорные сигналы не нужны.» Измеримо: не больше 3 входов в
день, каждый — в монету, которая закончит день среди лидеров; доля движения
лидера, забранная сделкой (вход→выход против открытие→пик). Буквальные 97%
недостижимы никаким правилом (нужны минимум и максимум дня задним числом) и
записаны как направление. Первая проверка (`leader-mode-spec.md`): вход в
ТЕКУЩЕГО лидера дня и удержание широким трейлом — ~1 сделка в день, 38–50%
настоящих лидеров, медиана сделки −2.7…−3.9%, не готово.

### Целевой сегмент — «ракеты» (оператор, 2026-09-26)

**Ракета — настоящая цель бота, а не исключение.** Определение: монета вотчлиста
за сутки поднимается на ≥ +10% от открытия UTC и удерживает рост — закрытие дня
не ниже 60% от этого подъёма. Примеры: FIL 26.09 (+16.8%, закрытие +15.8%), QNT
24.09 (+29.3% / +27.5%), STRK 18.09 (+56.2% / +52.6%). Во всех трёх от первых
+2.5% до +10% прошли часы. Бот должен ловить такие монеты заранее, держать, пока
идёт тренд, и не давать ложных тревог.

Что показали данные (`docs/specs/features/rocket-segment-spec.md`, 455 дней, 101
монета, деление по времени): 1 321 ракета, ~3.1 в день; в момент первого закрытия
на +2.5% ракетой становится лишь **7.7%** монет. Десять гипотез (R-1..R-10:
время суток, относительный объём, волатильность, сжатие, пробои, отрыв от рынка,
история прошлых ракет, траектория после +2.5%, модель по всем признакам, поток
агрессивных покупок) дают на отложенных данных максимум ~13% точности на +2.5%
(вдвое выше базы); ни одно правило не пережило деление по времени (обучение
36–42% → проверка 10–14%). По цене, объёму, времени и потоку ракету рано без
ложных тревог **не отличить**, и сигналы не окупаются. Оставшийся путь — новые
данные (позиционирование деривативов пишет `positioning_recorder.py`) и, на
стороне выхода, широкий трейл: на ракетах пол 8% сохраняет +9.6% против +2.6% при k=2.

**Проект:** `D:\Projects\claude_crypto_bot\`  
**Второй бот (НЕ ТРОГАТЬ):** `D:\Projects\gpt_crypto_bot\` — работает независимо на другом Telegram токене.

**Перезапуск из сессии Claude — только отвязанно (2026-09-28).** Бот, запущенный
из инструмента Claude Code, живёт в дереве процессов приложения Claude и умирает
вместе с ним: 28.09 Windows обновляла приложение (20:19), бот остановился в
20:18:48 без ошибки. Из сессии Claude запускать через службу WMI:
`Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File D:\Projects\claude_crypto_bot\start_bot_detached.ps1'}`
— скрипт сам читает токен и вызывает `start_bot_bg.ps1` (лог
`.runtime\start_bot_detached.log`). Вручную — как раньше, `restart_bot.bat`.

---

## P0 — Непрерывное обучение алгоритмов

**Торговые алгоритмы бота должны непрерывно обучаться на необходимых данных для улучшения метрик назначения (North Star). Если данных для этого обучения не хватает — их сбор является частью работы, а не отдельной задачей.**

Непрерывное совершенствование алгоритмов — **задача первого приоритета** проекта. Любые последующие изменения (config-параметры, рефакторинг, новые фичи) **должны валидироваться на сонаправленность с этим приоритетом до мёрджа**.

| Вопрос перед изменением | Вердикт |
|-------------------------|---------|
| Улучшает ли это способность бота учиться на данных? | ✅ предпочтительно |
| Оставляет ли loop обучения без изменений? | 🟡 допустимо |
| Уменьшает / замедляет / фрагментирует обучение? | 🚨 нужно обоснование или рефакторинг |

Практические следствия:

1. **Изменение, заблокированное отсутствием логирования, — это в первую очередь задача о добавлении логирования.** Не спекулируем по неполному state'у — инструментируем бота.
2. **Обход pipeline (ручные правки `config.py` без approved hypothesis, переобучение модели вне pipeline, ad-hoc tuning фильтров) ослабляет loop.** Делать только с документированным обоснованием.
3. **Разрыв между training-метриками и deployment-метриками — самый важный диагностический сигнал.** Не сводим в одну цифру, не прячем.
4. **Память обязательна.** Что пробовали, что approved, что rolled back — пишется в `decisions.jsonl` и `already_tried.jsonl`. Пропуск записи — регрессия.

Два документа описывают контур улучшения, и роли у них разные:

- **Как построено (legacy):** [`docs/specs/features/auto-improvement-loop-spec.md`](docs/specs/features/auto-improvement-loop-spec.md)
  — что реально подключено и как каждая часть валидировалась. Остаётся живым:
  каждый PR по компоненту loop'а обновляет строку статуса и таблицу North Star.
  Пункты RM-4/RM-5/RM-18 (автоисполнение и канарейка по сделкам) **отозваны**.
- **Целевая архитектура:** [`docs/specs/features/continuous-improvement-agent-spec.md`](docs/specs/features/continuous-improvement-agent-spec.md)
  — то, к чему строим. **При расхождении побеждает целевая.**

Одностраничная карта системы: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

**Канал рантайм-оверрайдов (2026-08-14).** `decisions.jsonl` — одновременно
память и исполняемый канал: `_config_runtime_overrides.apply_overrides`
применяет `diff.to` при каждом `import config`. Выключатель —
`AUTO_APPLY_OVERRIDES_ENABLED` (сейчас `True`), и **не** `PIPELINE_AUTO_APPLY`,
который гасит лишь авторестарт. Сам выключатель, вотчлист и токен внесены в
`_NEVER_OVERRIDABLE`; активные оверрайды логируются на WARNING при каждом старте.
Пока четыре хранилища не разделены физически, LLM-плоскость — `NO-GO`.

---

## Харнесс достоверности — как не обманывать себя

Каждое число в этом проекте когда-то выглядело хорошо и ничего не значило.
Правила ниже написаны по фактам нарушений, каждое стоило времени.
**Изменение не считается законченным, пока на них не ответили.**

1. **Доля без базовой ставки — не доказательство.** «recall@20 = 100%» месяцами
   считался достижением; бандит достигает его тем, что говорит ENTER **73% всего
   подряд** — лифт 1.36. Рядом с любой долей публиковать базу и лифт.
2. **Называть признаки, которые уже содержат ответ.** У `top_gainer_model`
   AUC 0.99, при этом на входе `tg_return_since_open`, а метка — «дневной рост
   попал в топ-20». Такая модель подтверждает уже идущее движение, а не
   предсказывает его.
3. **In-sample числа — не достижение.** Только holdout и только разбиение
   ПО ВРЕМЕНИ (строки одного дня протекают друг в друга).
4. **Сравнивать только сопоставимые окна.** 5 рабочих дней против 10 дали ложное
   «стало хуже» после простоя. Иначе честный ответ — «рано судить».
5. **Метрика обязана знать, чего она не знает.** До 2026-08-05 дни простоя
   считались промахами — сбой читался как деградация.
6. **Гейт проверять на СОБСТВЕННЫХ входах бота, а не на рынке.** Фильтр слабого
   отрыва работал на рыночных эпизодах и оказался бесполезен на входах бота:
   верхние гейты не пускают его в эту популяцию.
7. **Изменения поведения — за флагом, с откатом, сначала в shadow**, если shadow
   способен ответить на вопрос.
8. **Отрицательные результаты коммитить** вместе с числами, которые их убили.
   В репозитории 9 отвергнутых гипотез; перепроверять их — трата.
9. **Каждое утверждение MD должно проверяться машинно.**
10. **Отчёт не должен утверждать больше, чем показывают данные.**
11. **Proxy не заменяет бизнес-результат.** Training recall/AUC не доказывают
    live capture или доходность; P&L режима не заменяет portfolio alpha.
12. **Каждая доработка трассируется до evidence:** spec, focused tests,
    verification и применимые `TH-01`…`TH-12`.

**Проверка:** `pyembed\python.exe files\truth_harness.py full` для полного
аудита; `.githooks/pre-commit` запускает профиль `change --staged` и
`git diff --cached --check`. Скилл
`skills/crypto-bot-truth-harness/SKILL.md` выполняет judgment-проверки.
`files/_harness_check.py` и `.claude/skills/md-compliance/SKILL.md` остаются
дополнительными MD/config/live-state проверками.
Нормативная спека: `docs/specs/features/truth-harness-spec.md`.

---

## Архитектура

### Слои сигналов (pipeline)

```
Binance API → Indicators → Strategy (7 entry modes)
    → ML gating (CatBoost)
    → Ranker (candidate score)
    → Contextual Bandit (enter/skip gate)
    → Guards (trend quality, impulse speed, ranker veto)
    → Entry signal → Telegram
```

### Наблюдаемый набор — ВЕСЬ watchlist (2026-08-12)

`MONITOR_FULL_WATCHLIST = True`: опрашиваются все монеты списка, поэтому «монета
не была в наблюдении» больше не может быть причиной пропуска.

Раньше набор был выборочным, и `bot.py::_update_hot_coins` каждые 30 минут
(auto-reanalyze) **полностью перезаписывал** `state.hot_coins`, стирая все
промоуты (discovery / decoupling / soft). Наблюдалось: 18 монет → 9 за 11 минут,
POL не сканировался 15 дней. Скан и так анализирует весь watchlist
(`in_play + skipped` = все монеты), поэтому полный охват не стоит ни одного
лишнего запроса; символы, потерянные сканом из-за разового сбоя загрузки,
добираются заглушкой `CoinReport` (свечи `_poll_coin` грузит сам).

Стоимость ограничена РОТАЦИЕЙ, а не размером набора: `MAX_POLL_PER_CYCLE = 45`
монет за 60-секундный цикл → полный обход ~105 монет за ~3 цикла (~3 минуты).
**Монеты с открытой позицией опрашиваются каждый цикл** независимо от ротации —
трейлинг-стоп ждать не может. Откат: `MONITOR_FULL_WATCHLIST = False`.

Отключено как ставшее лишним: `SOFT_PROMOTE_ENABLED=False`, промоут через
decoupling (сам расчёт декоплинга и shadow-логирование сохранены).

### 7 режимов входа (entry modes)
- `trend` — 15m тренд
- `strong_trend` — 1h сильный тренд
- `retest` — 1h ретест уровня
- `alignment` — 1h мультитаймфреймное выравнивание
- `impulse` — 15m импульс
- `impulse_speed` — 1h импульс скорости
- `breakout` — пробой

### Ключевые файлы

| Файл | Назначение |
|------|-----------|
| `files/bot.py` | Telegram UI, точка входа |
| `files/monitor.py` | Основной цикл мониторинга (live loop) |
| `files/strategy.py` | Логика сигналов, все 7 режимов входа |
| `files/config.py` | 300+ параметров конфигурации |
| `files/contextual_bandit.py` | LinUCB бандит (enter/skip + trail_k) |
| `files/offline_rl.py` | Offline обучение бандита |
| `files/daily_learning.py` | Оркестратор ежедневного обучения |
| `files/rl_headless_worker.py` | Фоновый RL worker (обучение ранкера) |
| `files/ml_candidate_ranker.py` | CatBoost ранкер кандидатов |
| `files/ml_signal_model.py` | Signal classifier. Trains logistic, MLP and CatBoost and keeps whichever wins on validation — **not** CatBoost-only, as this line said until 2026-08-20. Currently MLP wins. |
| `files/top_gainer_critic.py` | Оценка качества предсказания top gainers |
| `files/train_top_gainer.py` | Обучение top_gainer_model |
| `files/indicators.py` | Технические индикаторы |
| `files/report_rl_daily.py` | Ежедневный отчёт RL + bandit метрики |

### Runtime файлы

| Файл | Назначение |
|------|-----------|
| `.runtime/bot_bg.json` | PID бота |
| `.runtime/rl_worker_bg.json` | PID RL worker |
| `.runtime/tg_send_dedup.json` | Дедупликация Telegram отчётов |
| `.runtime/learning_progress.jsonl` | История метрик обучения (daily) |
| `files/top_gainer_dataset.jsonl` (~147 МБ) | Фичи ВСЕХ монет из watchlist × N снимков в день |
| `files/critic_dataset.jsonl` (~139 МБ) | Сигналы бота с результатами (source: signal-originated) |
| `files/bot_events.jsonl` (~98 МБ) | Все события бота (entry, blocked, exit) |
| `files/ml_dataset.jsonl` (~115 МБ) | Сырые данные для обучения ML |

**Размеры растут:** любая операция «пройти по всему файлу» стоит секунды и
масштабируется с размером. Проверять актуальность цифр:
`pyembed\python.exe files\_audit_md_vs_config.py` (сверяет заявленное в
CLAUDE.md с фактическим config и размерами файлов, exit=1 при расхождении).

---

## Известные проблемы и исправления

### Зависание event loop + самоубийство бота (2026-08-04)

Две наложившиеся ошибки: бот тихо умирал и не поднимался (23.07 — 8 дней без
сигналов; 04.08 — 7 часов, обнаружено по таймауту /menu).

1. Проставка меток (`_fill_trade_outcome_labels`, `_fill_forward_labels` в
   monitor.py) вызывала полную перезапись датасетов (critic ~128 МБ, ml ~114 МБ)
   прямо в asyncio-цикле → заморозки на 130-300 с, таймауты Telegram-интерфейса,
   переподключения WS. Исправлено: запись вынесена в отдельный поток
   (`_LABEL_EXECUTOR`, один воркер — перезаписи не идут параллельно).
   Замер: заморозки каждые несколько минут → 0 предупреждений о лаге.
   Осталось: перестать переписывать файлы целиком (append-only + компакция).

2. UI-watchdog при зависании делал `os._exit(2)` в расчёте на wrapper, которого
   нет (`bot_bg_runner.cmd` запускает python один раз). Исправлено:
   `UI_WATCHDOG_FORCE_EXIT_AFTER_WARNS 3 → 0` + защита `> 0` (иначе 0 означал бы
   выход по ПЕРВОМУ предупреждению). Включать только вместе с wrapper'ом.

## ML / RL система

### Contextual Bandit (LinUCB)

- **Entry Bandit** (2 arms: SKIP=0, ENTER=1) — главный gate
- **Trail Bandit** (5 arms) — выбор trail_k и max_hold после решения ENTER
- Контекст: `slope_pct, adx, rsi, vol_x, ml_proba, daily_range, macd_hist, btc_vs_ema50, is_bull_day, mode, tf`
- Alpha = 2.0 для entry bandit (более агрессивное исследование)

### Награды (reward scheme, asymmetric)

«Стоило входить» = строка попала в top-`BANDIT_FORWARD_TOP_N` своего дня по
движению, которое **остаётся впереди после снимка**, и это движение превышает
`BANDIT_FORWARD_MIN_PCT`. Раньше условием было «монета в top-20 по доходности
дня» — см. «Утечка в обучении бандита» ниже.

| Ситуация | Награда |
|----------|---------|
| ENTER + стоило входить | +1.0 |
| SKIP + стоило входить | -0.8 (штраф за пропуск!) |
| SKIP + ловить нечего | +0.10 |
| ENTER + ловить нечего | -0.12 |

### Утечка в обучении бандита (исправлена 2026-08-13) — TH-01/TH-03/TH-04

Награду платили за `label_top20`, а `use_earliest_snapshot=True` берёт самую
раннюю запись календарного дня — то есть снимок 00 UTC, EOD-разрешение уже
**закрытого** дня (41% обучающих строк). У 34.8% строк
`|eod_return − return_since_open| < 0.5%` — решать нечего; у строк, за которые
платили +1.0, впереди оставалась медиана **+1.75%**. Свежий бандит на этой метке
даёт **лифт 0.65×** на временном holdout — хуже случайного выбора. Отсюда и
бралось «recall@20 = 100%».

Вместе с меткой чинились два дефекта того же тракта:
- `_load_top_gainer_dataset` читал **первые** 50k строк из 118 625 — окно
  обучения было заморожено на 2026-06-05 на 69 дней. Теперь читается хвост.
- `train_entry_bandit` каждый запуск дообучался поверх сохранённого состояния:
  8.39M обновлений из ~44.6k уникальных примеров (~188-кратное переваривание).
  Это вшивало старую метку в `A/b` и раздувало уверенность без новой информации —
  поэтому «рост UCB-разделения» тоже ничего не измерял. Теперь состояние
  пересобирается с нуля.

Сравнение разметок (309 дней, сплит по времени, holdout 9765 строк; цель — у
монеты остаётся ≥ +3% хода, базовая ставка 2.0%), скрипт
`files/_backtest_bandit_leak_fix.py`:

| разметка обучения | ENTER | поймано | точность | лифт |
|---|---|---|---|---|
| старая `label_top20` | 80.3% | 52% | 1.3% | **0.65×** |
| ранг top-20, без пола | 98.0% | 100% | 2.1% | 1.02× |
| ранг top-20 + пол +3% | 43.5% | 99% | 4.6% | 2.28× |
| **ранг top-10 + пол +3%** | **24.3%** | **99%** | **8.3%** | **4.07×** |
| пол +3% без ранга | 80.0% | 100% | 2.5% | 1.25× |

Пол обязателен: чистый ранг штампует ровно N победителей в день независимо от
рынка и скатывается к «ENTER на всё» (1.02×).

Выкачено: метка + пересборка + хвост окна; состояние пересобрано (37 144
обновления, окно 2026-06-23..08-13, база позитивов 7.5%, отброшено 6 289
уже-решённых строк). Старое состояние сохранено в
`files/bandit_entry_state.pre_leakfix.json`.
Откат = `BANDIT_FORWARD_REWARD_ENABLED=False` + вернуть этот файл.

Оговорка (§0a правило 6): измерено на популяции датасета — все монеты вотчлиста
на дневном снимке. Живьём бандит судит кандидатов, уже прошедших верхние
фильтры, поэтому живой эффект читается по логам решений, а не предполагается.

### Источники обучения (train_entry_bandit)

1. **Primary:** `top_gainer_dataset.jsonl` — ВСЕ ~105 монет watchlist × N снимков
   в день. Читается ХВОСТ (`BANDIT_TG_MAX_RECORDS`), разметка — общий хелпер
   `offline_rl._build_universal_rows`, тот же, что использует оценка, чтобы
   обучение и проверка не разъезжались.
2. **Secondary:** `critic_dataset.jsonl` — сигналы бота с реальными результатами.
   Размечается рангом `ret_10` внутри дня (8.4% записей позитивны); у ранговой
   метки та же слабость фиксированной базы, поэтому этот источник — следующий
   на пересмотр.

### Top Gainer Model (CatBoost)
- Тир-классификаторы: top5 / top10 / top20 / top50
- Переобучается ежедневно в рамках `daily_learning.py`
- Метрики: AUC, recall@0.3 (threshold)

**AUC ~0.99 — это утечка, а не качество.** Тир-метки пишутся из того же
rolling-24h снимка, что и признаки, поэтому `tg_return_since_open` одновременно
вход и почти ответ (TH-03). На неизменяемых later-EOD метках те же признаки дают
**0.83** — честный уровень (`files/_backtest_immutable_training_labels.py`,
120 088 строк, окно 2025-10-07..2026-08-14).

Неизменяемый путь выкачен под флагом `TRAIN_IMMUTABLE_LABELS_ENABLED` (**False**)
с порогом `TRAIN_IMMUTABLE_LABEL_MIN_PCT = 5.0`. **Не включать, не решив сначала
судьбу тиров:** хранилище меток содержит только вотчлист, поэтому тир становится
«top-N внутри вотчлиста», и под полом +5% `top20` и `top50` на holdout
**побайтово совпадают** (`top10` отличается на 0.05% строк). Лестница в
`top_gainer_model.py` стоит на фиксированных порогах 0.3/0.3/0.35/0.4,
откалиброванных под базовые ставки 1.49/3.15/6.31/15.34% — четыре одинаковые
головы с базой ~3% ломают все ступени разом. Варианты и доказательства:
`docs/specs/features/top-gainer-immutable-training-labels-spec.md`.

### Метрики прогресса обучения — полная история

Источник: `.runtime/learning_progress.jsonl` (обновляется ежедневно в ~00:30 UTC).  
Каждая строка — результат ночного цикла за предыдущий торговый день.

| Дата | Recall@20 | UCB Sep | AUC top20 | Bandit updates | n_signal |
|------|-----------|---------|-----------|----------------|----------|
| 2026-04-07 | 99.0% | 0.047 | 0.610 | 130,336 | 5,889 |
| 2026-04-08 | 98.5% | 0.017 | 0.642 | 175,383 | 6,017 |
| 2026-04-09 | 100.0% | 0.046 | 0.637 | 223,088 | 6,337 |
| 2026-04-10 | 100.0% | 0.014 | 0.635 | 269,378 | 6,751 |
| 2026-04-11 | 100.0% | 0.091 | 0.635 | 316,635 | 7,052 |
| 2026-04-12 | 100.0% | 0.112 | 0.646 | 362,594 | 7,167 |
| 2026-04-13 | 100.0% | 0.118 | 0.654 | 409,189 | 7,579 |
| 2026-04-14 | 100.0% | 0.115 | 0.682 | 456,228 | 7,800 |
| 2026-04-15 | 100.0% | 0.130 | 0.886 | 503,661 | 8,000 ← cap hit |
| 2026-04-16 | 100.0% | 0.136 | **0.932** | 551,329 | 8,000 ← cap hit |
| 2026-04-17 | 100.0% | 0.144 | 0.978 | 601,326 | 10,040 (cap raised) |
| 2026-04-18 | 100.0% | **0.162** | 0.982 | 651,616 | 10,212 |
| 2026-04-19 | 100.0% | 0.153 | **0.991** | 702,286 | 10,439 |

**Вся таблица выше получена на протекшей метке `label_top20` и на повторно
переваренных строках — 2026-08-13 она закрыта как историческая.** Recall 99–100%,
рост UCB-разделения и AUC 0.99 измеряли прошлое, а не предсказание. Сравнивать их
с числами после исправления нельзя (§0a правило 4: несопоставимые окна).

**Что осталось верным из ключевых событий:**
- **Apr 15**: `bandit_n_signal` упёрся в cap=8000. Фикс: `BANDIT_CRITIC_MAX_RECORDS=25_000`.

**Новая база отсчёта (2026-08-13, честный временной holdout —
`evaluate_bandit_accuracy` обучает свежий бандит на ранних днях и судит по
последним 7):**

| Дата | scope | recall | доля ENTER | база | лифт |
|------|-------|--------|-----------|------|------|
| Aug 13 | out-of-sample, 45 дней train / 7 eval | 74.2% | 35.3% | 8.1% | **2.10×** |
| Aug 13 | in-sample эхо (тот же живой бандит) | 85.5% | 57.8% | 8.1% | 1.48× |

Обе строки печатаются рядом намеренно: in-sample эхо выше по recall и хуже по
лифту — ровно тот разрыв, который §0 правило 3 запрещает схлопывать в одно число.

### Операционные метрики скаута (precision / recall по top-20 gainers)

Источник: `bot_events.jsonl` (входы) × `top_gainer_dataset.jsonl` (метки top20).  
Скрипт: `files/_diag_precision_recall.py`.  
**Важно:** до апреля знаменатель recall = top-20 внутри watchlist (~20/день); в апреле = глобальный top-20 ∩ watchlist (0–5/день) — методологии несопоставимы напрямую.

| Период | Входов/день | Precision | Recall | Примечание |
|--------|-------------|-----------|--------|------------|
| Март 2026 (avg) | 28–60 | 27–70% | 35–85% | top20 из watchlist-относительного рейтинга |
| 6–13 апр | 1–45 | 0–10% | 0–100% | кризис over-фильтрации + восстановление |
| 14–20 апр | 14–68 | 5–15% | 33–87% | после фиксов |
| **Последние 7д** | — | **6.7%** | **54.3%** | TP=19 из 35 возможностей |
| **Последние 14д** | — | **6.4%** | **41.7%** | TP=25 из 60 |
| **Последние 30д** | — | **20.7%** | **51.0%** | TP=174 из 341 |

**Per-mode precision (последние 14 дней, апрель 2026):**

| Режим | TF | Входов | TP | Precision |
|-------|----|--------|-----|-----------|
| impulse_speed | 15m | 99 | 21 | **21.2%** |
| impulse | 15m | 4 | 1 | 25.0% |
| strong_trend | 15m | 6 | 1 | 16.7% |
| retest | 15m | 32 | 2 | 6.2% |
| trend | 15m | 33 | 2 | 6.1% |
| alignment | 15m | 114 | 4 | 3.5% |
| impulse_speed | 1h | 62 | 1 | **1.6%** ← вето добавлено 2026-04-20 |
| alignment | 1h | 19 | 0 | 0% |
| прочие 1h | — | ~15 | 0 | 0% |

**Актуальные данные (2026-04-24, last 14d):**

| Режим | TF | Входов | TP | Precision |
|-------|----|--------|-----|-----------|
| impulse_speed | 15m | 185 | 45 | **24.3%** |
| impulse | 15m | 10 | 3 | 30.0% |
| impulse | 1h | 5 | 1 | 20.0% |
| impulse_speed | 1h | 90 | 4 | 4.4% |
| retest | 15m | 30 | 2 | 6.7% |
| trend | 15m | 49 | 2 | 4.1% |
| alignment | 15m | 179 | 6 | 3.4% |
| alignment | 1h | 20 | 0 | 0% |
| trend | 1h | 56 | 0 | 0% |
| breakout | 15m | 20 | 0 | 0% |

**Диагноз (2026-04-24):** режимный сдвиг — последние 14 дней тихий рынок (daily_range 3-4%). В 60-дневном окне все режимы работают (precision 14-49%). Главный дискриминатор TP vs FP — `daily_range` (TP avg = 12.5% vs FP avg = 6.5% для impulse_speed/15m).

**Исправление 2026-04-24:** добавлен гейт `_mode_daily_range_guard_reason`:
| Режим/TF | Условие блока | Prec 60d до→после | Прирост |
|-----------|---------------|-------------------|---------|
| alignment/15m | daily_range < 4.0% | 23.0% → 28.9% | +5.9pp |
| trend/15m | daily_range < 4.0% | 29.9% → 47.0% | +17.1pp |
| alignment/1h | daily_range < 5.0% | 30.9% → 38.9% | +8.0pp |
| trend/1h | slope < 0.50% | 14.1% → 18.8% | +4.6pp |
| impulse_speed/1h | daily_range < 7.0% | 16.5% → 19.8% | +3.3pp |

Параметры в config.py: `MODE_RANGE_QUALITY_GUARD_ENABLED`, `ALIGNMENT_15M_RANGE_MIN`, `TREND_15M_RANGE_MIN`, `ALIGNMENT_1H_RANGE_MIN`, `TREND_1H_SLOPE_MIN`, `IMPULSE_SPEED_1H_RANGE_MIN`. Reason code: `mode_range_quality`.

**Выводы по скауту:**
- `impulse_speed 1h` — главный источник мусора (62 входа, 1 TP, 1.6%). Исправлено 2026-04-20.
- `alignment` — много входов, низкая точность (3%). G1+G4 добавлены 2026-04-20.
- Macro-ограничение: в апреле топ-гейнеры уходят за пределы watchlist → потолок recall ограничен рынком.
- `ml_proba` НЕ различает TP от FP (TP proba ≈ FP proba = 0.467 для alignment/15m). Не использовать как основной фильтр.

**Диагностика alignment fast exits (баров ≤ 3):**

| Группа | n | win% | avg P&L | Sharpe |
|--------|---|------|---------|--------|
| fast (≤3 бара) | 127 | 31.5% | -0.348% | -3.56 |
| slow (>3 баров) | 154 | 52.6% | +0.576% | +3.18 |
| **дельта** | | | **+0.924%** | |

Перелом на баре 4. Fast exit share: 45.2% история, **53.7% последние 14 дней** — ухудшается.  
Grace period backtest (2026-04-20): не помогает — проблема в качестве входа, не в стопе.  
Корневая причина части fast exits: **Correlation Guard prune** без min-age (исправлено 2026-04-20).

### Pareto sweep Scout-гейтов (`files/analyze_blocked_gates.py`)

Реальные `take`-входы дают avg_r5 = **-0.016%**, но ряд `blocked`-гейтов имеет положительный avg_r5 — значит они блокируют прибыльные сигналы:

| gate | n | avg_r5 | win% | вердикт |
|------|---|--------|------|---------|
| `impulse_guard` | 550 | **+0.641%** | 40.0 | сильное over-blocking |
| `entry_score` | 1374 | +0.123% | 50.3 | over-blocking (наибольший объём) |
| `ranker_hard_veto` | 787 | +0.128% | 46.3 | всё ещё over-blocking |
| `clone_signal_guard` | 475 | +0.128% | 51.4 | over-blocking |
| `trend_quality` | 433 | +0.127% | 46.7 | лёгкое over-blocking |
| `ml_proba_zone` | 1340 | +0.009% | 44.1 | нейтрально |
| `open_cluster_cap` | 136 | -0.360% | 35.3 | **работает правильно** |
| `mtf` | 227 | -0.208% | 37.0 | **работает правильно** |

Отчёт `report_rl_daily.py` теперь содержит колонку AUC и алерты:
- просадка AUC ≥10% от пика последних 5 дней;
- `bandit_n_signal` стагнирует 3 дня подряд.

---

## Требования к обучению модели — anti-fast-reversal

**Цель (2026-04-25):** модель должна **избегать BUY-сигнала, если есть признаки скорого SELL-сигнала** (быстрый разворот ≤3 баров после входа).

**Мотивация:** 53.7% всех `alignment` входов в последние 14 дней закрываются в течение 3 баров со средним P&L = -0.348%. Каждый такой сигнал — это публикация в Telegram, которую пользователь не успевает обработать осмысленно (см. кейс C98USDT 2026-04-25 15:17 → 16:04, 3 бара, -2.22%).

**Конкретные требования:**
1. **Новая метка `label_fast_reversal`** в обучающем датасете (`critic_dataset.jsonl` + `top_gainer_dataset.jsonl`):
   - `1`, если за следующие 3 бара после входа цена опустилась ниже стоп-уровня (`entry × (1 - ATR_pct × trail_k)`)
   - `0` иначе
2. **Новый таргет для CatBoost-классификатора** или multitask-голова к существующему `ml_signal_model`:
   - выход `proba_fast_reversal ∈ [0,1]`
   - порог-блокировки `FAST_REVERSAL_PROBA_MAX` в `config.py` (default 0.55)
3. **Новый guard в `monitor.py`:** `_fast_reversal_guard_reason(...)` — блок, если `proba_fast_reversal > MAX`. Reason code: `fast_reversal_risk`.
4. **Обновление reward-схемы entry-бандита:**
   - ENTER + fast_reversal (≤3 бара exit с P&L < -0.5%) → reward = **-0.6** (между ENTER+top20 и ENTER+miss)
   - SKIP + fast_reversal → reward = **+0.30** (поощрение пропуска)
5. **Контекстная фича для бандита:** добавить `proba_fast_reversal` в context vector LinUCB.

**Ожидаемый эффект:**
- Снижение fast-exit share с 53.7% → ~30%
- Рост precision (меньше -2% сигналов в Telegram)
- Сохранение recall@top20 (TP-сигналы редко быстро разворачиваются)

**Признаки fast reversal (для feature engineering):**
- RSI > 75 (перекупленность на момент входа)
- price_edge от EMA20 > 2.5% (далеко ушла, риск отката)
- vol_x > 5.0 + ADX < 22 (объёмный спайк без устойчивого тренда)
- Близость к N-баровому high (G4-фича уже добавлена для alignment)
- daily_range < 4% AND ADX > 28 (поздняя стадия движения)

**Реализация:** в очереди после успешного релиза `_mode_daily_range_guard` (2026-04-25). Шаги:
1. Добавить разметку `label_fast_reversal` в `train_top_gainer.py` и резолвер критика.
2. Тренировать отдельную голову или совместную модель.
3. Бэктест на 60-дневном окне (по аналогии с `_backtest_mode_filters.py`) — порог + влияние на recall.
4. Подключить guard и reward-update только после положительного бэктеста.

---

## Telegram UI (главное меню) — спецификация

**Принцип (2026-04-25):** действия, которые пользователь выполняет ЧАСТО, должны быть в **первом ряду** главного меню. Текущая боль: чтобы посмотреть `Позиции [N/M]` нужно несколько нажатий → нужно вынести на первый экран.

**Целевая структура главного меню (3-ряда reply-keyboard):**

```
[ ▶ Анализ + Мониторинг (N монет) ]
[ 🔍 Только анализ ]   [ 📊 Позиции [open/max] ]
[ 📋 Список монет [N] ] [ ⚙ Настройки ]
```

`Позиции [N]` — счётчик открытых сигналов трендов в самой кнопке (до 28.12.2026 было `[open/max]` обычных правил), обновляется при каждом входе/выходе.

**Производительность кнопок:**
- Симптом: «кнопки реагируют медленно».
- Корень: `bot.py` обрабатывает callback в одном event-loop с тяжёлыми операциями (загрузка watchlist, чтение JSONL, ML-вызовы).
- Фикс: каждая кнопка должна сразу отдавать `answer_callback_query` (ack ≤300ms), а тяжёлая работа — в `asyncio.create_task` без блокировки.

---

## Расписание задач (Windows Scheduled Tasks)

| Задача | Время | Действие |
|--------|-------|----------|
| `CryptoBot_DailyLearning_EOD` | 02:30 local (00:30 UTC) | Полный цикл обучения: snapshot → **обновление хранилища неизменяемых меток** → train bandit → retrain model → report. Шаг с метками добавлен 2026-09-21: хранилище собрали один раз (2026-08-17) и не продлевали, из-за чего первичная метрика North Star и обучение `top_gainer` молча деградировали (см. `docs/specs/features/label-store-refresh-spec.md`). Шага «resolve pending bandit decisions» больше нет. |
| `CryptoBot_IntradaySnapshot` | 08:30, 14:30, 20:30 local | Сбор фич для top_gainer_dataset (intraday snapshot) |
| `CryptoBot_KlinesBackfill_Daily` | 06:00 local | Обновление `history/<sym>_15m.csv` (`--days 30 --tf 15m`) |
| `CryptoBot_KlinesBackfill_1h_Daily` | 06:20 local | Обновление `history/<sym>_1h.csv` (`--days 60 --tf 1h`) — **добавлена 2026-08-17** |
| `CryptoBot_EarlyRankingShadow_Daily` | 02:50 local | Теневой top-k по целям 1-2 из снимка 00 UTC; только журнал — **добавлена 2026-08-19** |
| `CryptoBot_BotAutostart` | при входе в Windows | `autostart_bot.ps1`: после перезагрузки запускает `bot.py` и RL-воркер, если они не работают; ничего не останавливает, за сбоями не следит. Журнал `.runtime/autostart.log` — **добавлено 2026-12-26** (`bot-autostart-1226-spec.md`) |

**До 2026-08-17 часовые klines не обновлял никто.** Задача в 06:00 идёт только с
`--tf 15m`, поэтому `history/<sym>_1h.csv` замёрзли на 2026-06-20 (58 дней), а 15m
оставались свежими. Ошибок не было: задача, которую не просили делать 1h, не может
на этом упасть. Цена вскрылась через два слоя — канонический режим EX1 сопоставил
**0 из 136** сделок на 1h. Проверка свежести исправна (`cache_covers_window`
перекачивает всё старше 6 часов), так что `--skip-existing` устаревание не вернёт.

**Подвох планировщика (исправлено 2026-08-13):** все задачи CryptoBot были созданы
с `DisallowStartIfOnBatteries` / `StopIfGoingOnBatteries` = True, поэтому на
батарее недельный pipeline просто не запускался (`LastTaskResult 2147946720`) —
генератор гипотез молчал 11 дней, а в утреннем отчёте очередь была пуста без
объяснения. Оба флага сняты со всех задач. Если код ошибки появится снова —
сначала проверять настройки питания, а не код.

---

## Управление процессами

### Запуск / перезапуск
```
restart_bot.bat          — полный перезапуск (бот + RL worker)
start_bot_bg.ps1         — запуск только бота
start_rl_worker_bg.ps1   — запуск только RL worker
```

### Остановка
```
stop_bot_bg.ps1          — остановка только бота: pyembed python с bot.py и его обёртка bot_bg_runner.cmd
stop_rl_headless.bat     — остановка RL worker (по PID из .runtime/rl_worker_bg.json)
```
**До 26.11.2026 `stop_bot_bg.ps1` останавливал ВСЕ процессы `pyembed\python.exe`.** В их числе были
задачи трейдера (executor, FC-DEMO в `run_shadow.cmd`, wide scan, recorder), RL worker и пайплайн, так что
`restart_bot.bat` мог оборвать двуногий ордер на демо-счёте посередине. Теперь скрипт сверяет командную
строку каждого процесса, включая PID из pid-файла, с `bot.py` и никогда не трогает `gpt_crypto_bot`. В
конце он печатает, что оставил работать. Спека: `docs/specs/features/stop-bot-scope-1126-spec.md`.

### Python
- Бот использует **встроенный Python:** `pyembed\python.exe`
- Рабочая директория для бота: `files\`
- Логи: `bot_stdout.log`, `bot_stderr.log` (в корне проекта)

---

## Известные проблемы и фиксы

### Все монеты Binance spot в сигналах трендов (28.12.2026, оператор)

`files/universe.py` ведёт список всех монет, продающихся за USDT на Binance spot (396: без токенов акций и стейблкоинов), обновление раз в сутки, `.runtime/universe/coins.json`. Сигналы трендов оценивают их все (`TREND_ALL_COINS_ENABLED = True`, читается на каждом шаге);
модель, признаки рынка и порог остаются на 93. Монета вне 93 покупается только при среднем обороте за 20 дней от 1 млн USDT в сутки: там START лучше таких же монет на +0.87 п. [+0.51, +1.24] за 2020–26 (2024–26 +0.30), при 0.1–1 млн +0.04, ниже −0.53 — не допущены. Сегодня проходят около 84 из 303.
`files/watchlist.json` остаётся списком 93: обычные правила (молчат, убыточны), обвал рынка, модели и метрики. «Лидер дня» по всем монетам хуже (в тройке к закрытию 32–37% против 68–70%). `config.WATCHLIST_FILE` теперь абсолютный: скрипты из корня брали встроенный список из 91 монеты.
Проверка TREND-SIGNALS-ALL до 28.06.2027. Откат: флаг False без перезапуска. Спецификация: `docs/specs/features/all-spot-coins-1228-spec.md`.

### Утренний отчёт: исправлено 13 неверных или пустых утверждений (28.12.2026)

Прибыль после комиссий 0.2% за сделку (30 дней: обычные правила −23.9% против −15.7% у удержания), блок о сигналах трендов, назван решивший фильтр (`ml_goal_gate`), у аномалий есть причина, оценивается действующая модель (AUC 0.755 [0.61, 0.87] за 10 дней),
опровергнутые шаги и предложения по заменённому фильтру убраны, ML-ADMISSION-MATCH закрыта. Спецификация: `docs/specs/features/report-truth-1228-spec.md`.

### Живая проверка START на случайных монетах (2026-12-30)

`files/random_twins.py`, вызывают проверки TREND-SIGNALS и TREND-SIGNALS-ALL. Каждая покупка, в том числе ещё открытая, минус среднее всех допустимых монет того же бара и той же группы с выходом B (`edge`). Правило записано до первой покупки и в тот же день исправлено после независимого ревью.
KEEP: выше нуля не меньше чем в 80% перевыборок по неделям и средняя сделка в плюсе. Разница с корзиной основных монет и 100 случайных наборов — только описание. Шанс показать преимущество 2024–2026 годов: основные монеты 52% за 6 месяцев и 88% за 30, остальные 30% и 43%. Нерешённый взгляд проверку не закрывает: второй и последний в июне 2029 года (`looks`), его числа остаются в файле результата. Сбой расчёта даёт ERROR и взгляд не расходует.
Только измерение, сигналы не меняются. Спека: `docs/specs/features/start-random-twins-1230-spec.md`.

### Утренний отчёт: один источник чисел, вывод только с интервалом, самопроверка (2026-12-30)

`files/report_facts.py` один раз считает главный блок за 14 завершённых дней (журнал, хранилище меток, свечи 15m). Вывод о прогрессе — только по двум непересекающимся окнам и интервалу 95% без нуля: сейчас 12.4 против 11.3, +1.2 [-7.6; +10.3], «не доказано» (раньше печаталось «развивается»).
Доля роста лидеров до пика 17% с учётом убытков (раньше 26%); показатель с раннестью от начала роста — 2.2 из 100. Переход +2.5% — первое закрытие 15m; срок в хранилище меток — начало часа, до часа раньше настоящего.
`report_check.py` читает готовое сообщение и пишет о противоречии первой строкой; аномалии проверок изменений попадают в тревоги. Нулевой месяц в `exit_validator` больше не считается за выигрыш. Источник паузы impulse_speed НЕ менялся: по полному журналу правило хуже (3 141 сделка). Спецификация: `docs/specs/features/report-facts-1230-spec.md`.

### Обучение моделей тренда на всех монетах архива: пользы нет (2026-12-27)

Обучение на ~590 парах вместо 93: START −0.19 п. [−0.53, +0.14], MONEY −0.13 [−0.84, +0.60], оставляем нынешнее. Нынешние модели на 493 монетах вне списка: START +0.87 п. [+0.51, +1.24], держится и на снятых с торгов монетах, но опирается на редкие крупные сделки; MONEY −0.34 (снятые с торгов −1.97, торгуемые +1.05): её преимущество на 93 монетах в основном след выживших монет. Спека `docs/specs/features/trend-wide-training-1227-spec.md`.
По решению оператора (2026-12-27) сигналы шлёт только START: `TREND_SIGNALS_ARM = "START"`; MONEY обучается и считается для наблюдения. Откат: пустая строка, перезапуск не нужен.
Сообщения об обычных покупках и продажах выключены (оператор, 2026-12-27): `ORDINARY_TRADE_MESSAGES_ENABLED = False`. Правила торгуют и пишутся в журнал как раньше, обучение не меняется; входы в журнале и North Star описывают правила, а не то, что видит читатель. Позиция, о покупке которой сообщили, получает и сообщение о продаже. Откат: True + перезапуск. Спека `docs/specs/features/ordinary-messages-off-1227-spec.md`. С 28.12.2026 экран «Позиции» и счётчики показывают только сигналы трендов (цена, итог, уровень выхода); обычные правила — одной строкой в /test. С 29.12 там же порог START и пять ближайших к нему монет (только показ). Спека `docs/specs/features/portfolio-trend-only-1228-spec.md`.

### Семь задач трендового сигнала на одном стенде: каскад не лучше, остаются START и выход B (2026-12-28)

34 кандидата по задачам: обнаружение, ложные сигналы, момент, выход, повторный вход, размер. Все ликвидные монеты, 2020–23, 3 747 сигналов START, 2024–26 не открыты. Каскад, части которого выбраны без проверяемого года: +0.56 п. за сделку против +0.96 сейчас.
Обнаружение: START никто не обошёл (широкие детекторы ловят 57% начал при 19 сигналах в день, но на 0.9–1.7 п. хуже). Выход: ни один из 8 не лучше B. Повторный вход и три правила «когда» не помогли.
По отдельности прошли: более строгий порог START (+0.44 п. [+0.17, +0.75], 80%, выше 5 из 5 честных историй) и 10 мест вместо 20. Ложные сигналы не распознаёт ни один фильтр (убрано 37% всех и 37% ложных).
Строгий порог на 2024–26, один взгляд: НЕ ПРОШЁЛ, -0.14 п. за сделку [-0.31, +0.03] (80%), P 0.15, годы -0.10 / -0.28 / +0.14, выше 0 из 5 честных историй; порог бота не меняем (`docs/specs/features/strict-floor-1228-spec.md`).
Выбор короткого, обычного или длинного выхода через 4-24 ч после покупки: НЕ ПРОШЁЛ на 2021-23, -0.40 п. за сделку к выходу B [-0.89, +0.17] (80%), выше 0 из 5 честных историй; первые сутки не отличают тренд от ложного старта (`docs/specs/features/exit-choice-1228-spec.md`). Спека: `docs/specs/features/task-ensemble-1228-spec.md`.
Доля агрессивных покупок на споте как 8 новых входов START (`spot-demand-start-1228-spec.md`): НЕ ПРОШЛА на 2020-23 по одному условию. Прибавка +0.13 п. за сделку [-0.10, +0.36] (80%), вероятность 75% при нужных 80%, 3 года из 4; чистый итог +1.23% против +1.55%, ложных сигналов не меньше. На 2020-23 не перепроверять.
Данные фьючерсов как 8 новых входов START (`futures-start-1230-spec.md`): НЕ ПРОШЛИ на 2022-10..2023-12, но не опровергнуты. Открытый интерес, финансирование, доли лонгов и активных покупок: прибавка +0.31 п. за сделку [-0.42, +1.07] (80%), вероятность 67%, один квартал из пяти; чистый итог +1.14% против +2.55%, ложных сигналов на 6.5% больше, ранних входов 18.7% против 22.4%. На этих кварталах не перепроверять.
Чемпионат, 20 входов x 12 выходов на одном стенде, 2020-23 (`championship-1228-spec.md`): START с выходом B НЕ ПОБЕЖДЁН, но это не «доказано лучший». По средней сделке на уровне 80% лучше 21 пара, хуже 164. Широкие трейлы (8 ATR) с QUIET / BOTH / GB_RV впереди на +2.5..+3.6 п., но за счёт редких сделок (без лучшего 1% -2.9..+0.1), портфели не лучше. Пара, выбранная по трём годам, на четвёртом даёт -0.46 п.; на случайных историях лучший z по везению 1.3..3.3, у лучшей настоящей 1.86. Действующая пара: +1.30 п. за сделку, 2020 год в минусе, сохраняется 6% доступного роста. Любое новое правило сначала ставить на `trader/championship.py`.
Семь идей отдельного автора на том же стенде (`idea-review-1229-spec.md`): прошло 0 из 7, START с выходом B остаётся. Лучшая — пропускать монеты, у которых оборот фьючерса растёт быстрее спота: +0.13 п. за сделку [-0.03, +0.29] (80%), но данные с чужих дат дают больше (+0.19..+0.40). Цель по собственному движению монеты -0.76, трейл по собственному движению -0.86, один голос на рост -0.88, выбор внутри бара -1.18, поглощение продаж -0.16, подтверждение родственными монетами +0.04. Ни один фильтр не узнаёт ложные сигналы (54 / 54, 28 / 28, 69 / 68% всех / ложных убрано). Не проверять повторно на 2020-23.
Второй круг, причины помимо цены (та же спека, разделы 8-10): прошло 0 из 2. Держать монету от объявления Binance об обновлении её сети до остановки вводов: 139 сделок 2021-23, +0.44 п. к обычным монетам [-0.42, +1.35] (80%), 2022 год в минусе, без трёх монет -0.33: не прошло, но и не опровергнуто. Покупка при открытии стейкинга с блокировкой отклонена на бумаге: 17 монет в 2020 году, ни одной в 2023. Не проверять другие сроки на этих годах. Датированные объявления Binance (5 220 заголовков) лежат в `trader/runtime/notices/`.
Третий круг, от самих пропущенных ростов (`missed-rises-1229-spec.md`): правило не сложилось, 2022-23 не открывались. 2020-21: START рано поймал 270 ростов из 2 344; 58% из 1 461 крупных пропущенных начались общей волной рынка. В самый ранний честный момент ростом становятся 30% случаев, а чтобы сравняться с рынком, нужно 36%: -2.06 п. к монетам того же момента. 17 признаков (объявления, новости, фандинг, обороты, покупки, волна, BTC, возраст листинга): лучший z 1.62 при нужных 2.44, новости снова в минус. Не проверять их в этот момент на 2020-21.
Собственные посты проектов перед этими моментами (`project-posts-1229-spec.md`, подсчёт без цен): не решено, признаков пользы нет. 18 официальных каналов Telegram, 688 моментов 2020-21: с крупным событием (большой листинг, основная сеть, деньги) за 14 дней ростом становятся 29%, без него 32%; внутри монеты -1.2 п. [-8.3, +7.2] (80%), нужно +6. На этих каналах не перепроверять. Medium закрыт для ИИ-краулеров: не обращаться.
Покупка уже идущего тренда после отката (`trend-continuation-1230-spec.md`, по росту STRK в декабре): НЕ ПРОШЛА. Выбор из 16 вариантов на 2020-21 дал +8.3 п. за сделку (без 1% лучших -1.1), проверка на 2022-23: -0.40 п. [-1.43; +0.76], после комиссий -0.57%, выше 3 из 5 честных историй. С выходом B все 8 вариантов хуже обычных монет. Не повторять на 2020-23.
Напарник для START, работающий только в её тишине (`start-partner-1230-spec.md`): ПОЛЬЗЫ НЕТ. START ловит волны рынка и молчит 31% времени. Ансамбль трёх моделей на 2022-23: -0.95 п. за сделку. Каскад «детектор -> модель» формально прошёл (+0.54 п. [+0.10; +0.97]), но случайные монеты в те же моменты дают столько же, а общий портфель хуже одной START. Сама START случайные монеты обгоняет (+1.65 против +0.49). Не повторять на 2020-23.
Часовой импульс как предупреждение для START (`impulse-warning-1230-spec.md`): не прошёл на 2020-23. Подождать сутки без импульса: +0.11 п. на сделку [-0.06, +0.28] (80%), купить через 72 ч: +0.03. Покупки с импульсом не хуже остальных (+1.73 против +1.22 п.), хотя обычные монеты после импульса отстают на 0.44 п. за 72 ч. На этих годах не перепроверять.
**Рост одной монеты на спокойном рынке (`lone-riser-1231-spec.md`, повод — NEAR в декабре): ПРАВИЛА НЕТ.** 11 правил о том, как растёт монета, пока START молчит (ровность, сила на падениях рынка, оборот, покупатели, открытый интерес, толпа, выход собственного движения из узкого коридора, обученная модель). На 2020–21 выбран выход из коридора + B; на 2022–23 он хуже всех монет на 1,96 п. за сделку [−2,28, −1,65] (80%), хуже 100 из 100 случайных наборов. Заметный одиночный рост откатывается.
Три правила для монеты, упавшей против спокойного рынка: на 2020–22 не выбрано ни одно, 2023 не открывали. Порог START для спокойного рынка не снижать; на 2020–23 не перепроверять.
**Работа программистов и разговоры пользователей (`work-and-talk-1231-spec.md`): проверку на 2022–23 НЕ ПРОШЛИ.** Недельное число предложений изменений в коде и обращений на GitHub (313 монет) и тем на 57 форумах; сигнал — две недели минимум в 1,5 раза выше двенадцати предыдущих и верхняя десятая часть. На 2020–21 из 18 вариантов выбраны изменения в коде + 8 ATR (+14,8 п.).
Проверка: +0,29 п. за сделку [−0,84, +1,50] (80%), вероятность 60%, случайные монеты +0,26, лучше 9 из 20 прогонов со сдвинутыми счётчиками, общий портфель хуже одной START. Счётчики скорее идут за ценой, чем впереди неё. На 2020–23 не перепроверять; форумы не оценены (до 2021 их слишком мало).
**Всплеск торговли на корейских биржах (`korea-surge-0101-spec.md`): правила на 2020–21 НЕТ, 2022–23 не открывали.** Часовой оборот в вонах, Upbit + Bithumb, 25–57 монет на баре. Первой идёт цена: вокруг часа с десятикратным оборотом монета прибавляет 2,0% за сутки до него и 3,0% за сам час, а за следующие 4 часа отстаёт на 0,55% (t −5,5); на Binance то же, только сильнее.
Четыре правила (всплеск, Корея впереди Binance, толпа раньше цены, переплата корейцев) × 2 выхода: лучшее обогнало 68 из 100 случайных наборов, нужно 90; с выходом B +0,25 / −0,77 / +0,04 / −2,73 п. На 2020–23 не перепроверять. Обе биржи удаляют историю закрытых рынков: сравнивать только с монетами, которые там ещё торгуются.
**События с заранее известной датой (`dated-events-0101-spec.md`): на 2019–23 не прошёл ни один из 6 вариантов.** Вручную прочитаны 164 объявления Binance (продажи и раздачи новых монет, раздачи владельцам, обмены токенов), плюс 39 плановых решений ФРС. Держим до даты или с выходом B; сравнение со всеми монетами в те же моменты и с 50 сдвинутыми календарями.
Удержание до срока +0,56 п. за сделку, на сдвинутых датах +0,51; обмены токенов с выходом B −3,64 [−6,55, −0,83] (80%); после решения ФРС +2,21 [−0,29, +4,77], без трёх заседаний −0,24, не опровергнуто. На 2019–23 не перепроверять. Только наблюдение: BNB перед продажей или раздачей +1,63 п. [+0,21, +3,05], на сдвинутых датах +0,76.
**Один просмотр BNB на 2024–26 (`bnb-launches-look-0101-spec.md`): записанное правило выполнено, сигнала нет.** 25 объявлений Launchpool, +1,61 п. за сделку [+0,73, +2,38] (80%), выше 50 из 50 сдвинутых календарей; но первая половина 2024 года дала +3,59, а 13 сделок с августа 2024 года −0,22. С 19.06.2024 Binance награждает владельцев BNB за прошлые остатки, и покупать к дате незачем; в 2026 году был один запуск. Вопрос закрыт.
**Монета уходит с кошельков Coinbase до открытия торгов; CAKE перед распродажами PancakeSwap (`coinbase-wallets-0101-spec.md`, источник нашёл субагент-разведчик): 0 из 3 на 2021–23.** До открытия торгов +4,60 п. [−1,08, +10,29] (80%), без одной монеты −0,71; с выходом B −2,99, прибыльны 11%; CAKE +0,02. За сутки до перевода монеты уже выросли на 16,5 п. сильнее остальных: след тоже запаздывает. Не перепроверять, кошельки других бирж тоже.
**Опубликованное число монет в обращении (`supply-0101-spec.md`, второй источник разведчика, 335 монет, Coin Metrics, некоммерческая лицензия): фильтр для START ПРОШЁЛ на 2020–23, эффект маленький.** Если не покупать монеты, чьё число выросло за 4 недели на 2% и больше: +0,11 п. за сделку [+0,01, +0,21] (80%), плюс во всех четырёх годах, выше 88 из 100 перестановок выпуска между монетами одного возраста. Покупка после замедления выпуска: не прошла (+1,81 [−2,30, +6,37]).
Увидено после расчёта: если пропускать любые монеты с новым выпуском (от 0,05%), +0,78 [+0,55, +1,00], выше 100 из 100 перестановок, но в 2023 году +0,02.
**Просмотр 2024–26 (`supply-look-0101-spec.md`): НЕ ПРОШЁЛ, закрыто.** Любой новый выпуск (0,05%): −0,28 п. за сделку [−0,50, −0,05] (80%), минус во всех трёх годах, выше 7 из 100 перестановок; порог 2%: −0,03 [−0,12, +0,07]. Знак перевернулся. Не перепроверять другие пороги, задержки и обратное правило. Преимущество самой START там +0,20 п. над монетами, которые держали те же часы, и +0,47 над монетами со своим выходом B: всегда называть, с чем сравниваем.
**Монеты, взятые в долг в кредитных протоколах (`lending-borrow-0101-spec.md`, третий круг разведчика, 7 протоколов, 37–59 монет в год): 0 из 2 на 2020–23.** Покупка, когда занимать монету стало дорого: 76 сделок, −3,13 п. к рынку [−6,84, +0,50] (80%), столько же, сколько у других монет из этих протоколов (−3,11). Резкий рост долга как предупреждение о падении: −0,82 [−2,66, +1,07], у других −0,98. Не перепроверять.
**Монеты, которые больше нельзя занять под маржу (`margin-removal-0102-spec.md`, четвёртый круг разведчика): NOT_PASSED, уведомления 2022–23 годов.** Вынужденная покупка к сроку: 26 монет в 9 уведомлениях, покупка после уведомления, 7 дней: −0,97 п. к парам того же оборота [−2,41, +0,76] (80%), выше 23 из 100 случайных выборов. Широкий набор (49 монет, совсем ушедших с маржи) падает: −3,29 [−5,17, −1,71], замечено после расчёта. Не перепроверять. Разведчик запросил около 25 источников без архива (лимиты займов, закрытые кошельки, очереди стейкинга, крупные заявки Hyperliquid): записывать нечего.
Справка «растёт против рынка» (`files/multiday_notice.py`, `MULTIDAY_NOTICE_ENABLED = True`, `multiday-notice-1230-spec.md`): монета прибавила 30% за 7 дней, а средняя не больше 5%. Это не сигнал: в 2020-23 через 14 дней выше были 43% таких монет, медиана -5.5%, на 6.8 п. хуже остальных. Около 0.8 сообщения в день. Начнёт приходить после перезапуска бота. Откат: False, без перезапуска.

### Подтверждение сигнала через 4–12 часов: не вводим (2026-12-27)

Правило GPT на наших 93 монетах, 2020–23, 8 часов, минус все монеты: сигналы P6 +0.45 п. [−0.07, 0.97], лучше 3 из 5 честных историй; любые монеты −0.01; модель START: подтверждённые +0.88, отклонённые +1.10. Подробности: `docs/reports/2026-12-27-review-gpt-confirmation.md`.

### Пробные сигналы многодневных трендов, impulse 15m выключен, еженедельное обучение (2026-12-27, решение оператора)

`TREND_SIGNALS_ENABLED = True` (`files/trend_signals.py`, `files/trend_core.py`): после каждого закрытого 4-часового бара отдельный процесс оценивает 93 монеты и берёт все, что выше порога оценки (числом сигналы не ограничены: оператору важно качество; без ограничения 2024–26 даёт +0.53 п. [0.27, 0.79] к среднему по списку, с ним было +0.38), выход B, сообщения с пометкой «пробный», позиция бота не открывается. Две модели: START (раннее начало роста) и MONEY (результат минус все монеты). Раз в 7 дней обе переобучаются с защитой от ухудшения, сигналы шлёт та, чьи закрытые сделки за 365 дней лучше (сейчас START).
На тех же днях (март–декабрь 2026): +1.42% на сделку против −0.44% у бота, ранних покупок 26.5% против 9.8%; преимущества перед обычными монетами того же момента нет. MONEY за 2020–26: +1.29 п. [0.74, 1.86], выше 5 из 5 честных историй, но 2024–26 лишь +0.42 [−0.31, 1.17].
`IMPULSE_15M_ENABLED = False`: кандидаты пишутся в `impulse_15m_shadow`. Обычные сигналы покупки помечены как наблюдение. Проверки: TREND-SIGNALS (27.06.2027), IMPULSE-15M-OFF (27.03.2027). Откат: два флага и перезапуск. Спека: `docs/specs/features/trend-signals-1227-spec.md`.

### Лидеры дня — только среди монет; пропущенный отчёт догоняется (2027-01-02, решение оператора)

С июня 2026 на Binance торгуются токены акций; вместе со стейблкоинами это 145 из 539 пар, из которых выбиралась двадцатка дня. Они прятали каждого пятого лидера.
Список хранит `files/not_coins.py` (метки Binance `bStocks` и `stablecoin`, фиат; основа `files/not_coins.json`, пополнение раз в день в `.runtime/universe/not_coins.json`; основные 93 монеты туда не попадают, снятые с торгов монеты остаются).
`immutable_labels` убирает эти пары до ранжирования, поэтому меняются сразу все читатели: за 18–31.12 36 лидеров (было 29), за 04–17.12 40 (было 32), ни один не потерян, до июня отличие в один день.
Модель цели учится на исправленных метках со следующей ночи (`goal_early_top20_v2`); насколько это сдвинет живой фильтр входа, НЕ измерено. Проверка ML-GOAL-GATE: критерии прежние, печатаются оба варианта меток.
Флаг `LABELS_COINS_ONLY_ENABLED` (откат False, без перезапуска). Задача `CryptoBot_Pipeline_Daily` теперь запускается и после пропуска (`StartWhenAvailable`): 02.01.2027 компьютер был выключен в 08:00, и отчёта не было. Сначала она ждёт лидеров за вчера (`PIPELINE_WAIT_LABELS_MIN = 90`).
Спека: `docs/specs/features/leader-labels-coins-only-0102-spec.md`.

### Пробное сообщение об обвале всего рынка (2026-12-27, оператор)

`files/crash_alert.py`, `CRASH_ALERT_ENABLED = True`: если на закрытом 15-минутном баре не меньше половины вотчлиста (минимум 50 монет с данными) упали на 10%
(логарифм) за 4 часа, бот шлёт сообщение с пометкой «пробный», а через 24 часа второе, с итогом. Это информация: ничего не открывается, ни один фильтр её не читает.
Это правило на 93 монетах бота, 2021–2025: 45 событий, +4,23% за сутки [+2,88; +5,94] (80%), медиана +3,5, в плюсе 69%, худшее −21,7%; 2024–2025: +7,18 на 13.
Это отскок на день, а не начало тренда. События `crash_alert`, `crash_alert_result`; проверка CRASH-ALERT 2027-12-27 при ≥ 8 итогах.
Откат: False + перезапуск. Спека: `docs/specs/features/crash-alert-1227-spec.md`.

### Принятые предложения были скрыты; откат лидера 8% → 12% (2026-12-25, ИСПРАВЛЕНО)

С 10-11 по 12-20 проверка L3 приняла восемь предложений по четырём настройкам выхода, оператор их не увидел: принятое
получает статус `validated`, а оба отчёта искали только `pending_validation`. Теперь `pipeline_lib.awaiting_decision()`
питает блок «Что дальше» и счётчик решений; принятые пишутся в `already_tried.jsonl`; L2 не повторяет (настройку,
направление), которые ждут решения или решены за последние 30 дней. Знак `<` в «PSI < 0.25» стоил 18 из 28 отправок с
11-17 части сообщения (HTTP 400): он экранируется, есть запасная отправка простым текстом.

**`LEADER_EXIT_FLOOR_PCT = 0.12`** (оператор). На сделках после первого предложения: дни-ракеты +0.25 п.п. [+0.03,
+0.53], все сделки −0.01 [−0.03, +0.01]. Лидера держим дольше; рост общей прибыли НЕ доказан. Readout `LEADER-FLOOR12`,
срок 2027-03-27. Откат: 0.08 + перезапуск. Отложены, на поздних сделках не подтвердились: `LEADER_EXIT_LOST_MIN_BARS` 8,
трейл alignment 10%, `LEADER_EXIT_MIN_RET` 1.5%. Спека: `docs/specs/features/accepted-proposals-1225-spec.md`.

### Анализатор прогресса обучения сравнивал несравнимые точки (2026-11-18, ИСПРАВЛЕНО)

`files/analyze_learning_progress.py` питает каждый «отчёт по обучению» (скилл
`crypto-progress`). Его тренды шли через смены меток:
- NS `IMPROVING 0.0743 -> 0.1242`: первая точка — апрельское значение на старой метке.
- recall `DEGRADING 0.754 -> 0.133`: первая точка — до заморозки хранилища меток
  08-16..09-21. Во время заморозки `phantom_filter` выбрасывал строки бандита
  (11 110 -> 6 816).
- Строка UCB печатала разницу средних по третям (−0.0887) рядом с концами
  0.0473 -> 0.1046.
- Q5 читал legacy-матрицу RM как план.

Теперь:
- считаются только сравнимые строки: то же определение NS, хранилище меток
  покрывает окно, эпоха бандита и модели с 2026-09-22;
- окна не пересекаются, у каждого есть n;
- половины объединяются, к разнице считается 95% CI. Вердикты: IMPROVING /
  DEGRADING / INCONCLUSIVE («рано судить») / INSUFFICIENT; UCB и AUC — только
  DIAGNOSTIC;
- Q5 читает `continuous-improvement-agent-spec.md` и дорожную карту трейдера.

`daily_learning` пишет n и окно оценки recall с 11-19. Живые данные 11-18: NS 0.124
(n=14), изменение между непересекающимися окнами −0.058 [−0.181, +0.065],
INCONCLUSIVE.

Вторая правка в тот же день (спека §6). Q3/Q6 считали каждую запись
`pending_manual_validation` и писали «5 decisions stuck». Все пять — майские записи:
2 вытеснены более поздними, 2 отклонены, 1 отложена по ключу `MODE_IMPULSE_SPEED_ENABLED`,
которого в `config.py` никогда не было. Блокер теперь — последняя запись своей гипотезы,
с открытым этапом и ключом из `config.py`. Остальные перечисляются с причиной. Живые
данные: 0 блокеров, «5 records, none blocking». Если `config.py` не читается, счёт не
снижается. Спека: `docs/specs/features/learning-progress-comparable-1118-spec.md`.

### Позиционирование у алерта лидера и на пересечении — сигнала пока нет; одно правило предрегистрировано (2026-10-20)

Задача `crypto-bot-leader-positioning-test`. Данные позиционирования: 60 дней,
671 снимок, 87 монет. Отчёт: `docs/reports/2026-10-18-leader-positioning-readout.md`.

- **A. Продолжит ли лидер рост — рано судить.** 151 алерт воспроизведён; replay совпал
  с живыми алертами 50/50. Доля продолжений: 0.261 на train, 0.205 на тесте, но в тесте
  всего 9 продолжений. В обеих половинах в одну сторону смотрят только `oi_1h` / `oi_4h`
  (AUC 0.62–0.70). Если торговать все алерты теста (трейл k=3 / 8 %): −3.44 % [−5.21, −1.57].
- **B. Ракеты раньше — ОПРОВЕРГНУТА (R-11).** Позиционирование добавляет к R-9 +0.022 AUC
  [−0.027, +0.064]; само по себе даёт 0.483. Не перепроверять, пока данных меньше ~6 месяцев.
- **D. Вход на пересечении + позиционирование — рано судить.** Четвёртый заход.
  Правило с train дало на тесте 27 входов при нужных 60; к тому же не проходит ни по
  границе pnl, ни по охвату.
- **C. Алерт лидера — readout ROLLBACK_SUGGESTED.** 53 % против 69 %. Оператор алерт
  оставил (10-21); в тексте теперь живые цифры (коммит 8b50aca).

Следующая проверка: readout `LEADER-POSITIONING-OI`, срок 2026-12-16. Считает
`_readout_leader_positioning_oi.py` (шаг пайплайна перед readouts). Проверяется ОДНО
зафиксированное правило (`oi_1h >=` медианы окна 08-21..10-19) и только на днях с 10-20.
Спека: `docs/specs/features/leader-positioning-oi-1021-spec.md`.

### metrics_daily не обновлялся 9 дней, отчёт называл значение проверенным (2026-10-20, ИСПРАВЛЕНО)

С 10-12 по 10-20 шаг оркестратора `L0 metrics` каждый раз упирался в таймаут
600 с. Девять скриптов метрик шли подряд (по 180 с каждый), а строка писалась
только в конце. Без конкуренции за CPU скрипты идут 428 с, но в 07:00
параллельно работают другие задачи.

`.runtime/metrics_daily.jsonl` остановился на 10-11. `run_step` таймаут не
печатал, и отчёт показывал North Star от 10-11 как сегодняшний, со статусом
`verified`.

Что изменено:
- `report_metrics_daily.py` укладывает все скрипты в один бюджет (1500 с).
  North Star идёт первым, недошедший скрипт записывается как `skipped_budget`,
  строка пишется всегда.
- Таймаут шага поднят до 1800 с (`L0_METRICS_TIMEOUT_SEC`) и теперь печатается.
- `bot_health_report`: значение metrics_daily старше 36 ч получает статус
  `stale` с датой `as_of`. В отчёте тогда «ДАННЫЕ УСТАРЕЛИ», шаг P0
  `restore_metrics_daily` и флаг `RF_metrics_daily_stale`.
- Харнесс проверяет `TH05_STALE_METRICS` и `TH05_METRICS_DAILY_NOT_REFRESHED`.

Спека: `docs/specs/features/metrics-daily-stale-1020-spec.md`.

### Удержание при RSI-дивергенции — SHADOW, readout WEAK-HOLD-SHADOW (2026-10-21)

Одобрено оператором после вердикта X-9c = KEEP. Правило, принятое на июле–октябре (ниже):
выход 15m по «WEAK: RSI дивергенция» при прибыли в момент сигнала ≥ +0.5% (единый порог для
всех режимов, не пороги H5) заменяется удержанием на трейле. `RSI_DIV_HOLD_SHADOW_ENABLED = True`:
бот по-прежнему выходит, `monitor._rsi_div_hold_decision` пишет событие `weak_exit_shadow` с
решением «держал бы». Живого флага удержания пока нет. Readout `readout_weak_exit_shadow`: окно с
2026-10-06 (replay этих дней не видел), срок 2026-11-30, ≥ 42 дня и ≥ 40 изменённых сделок дней-ракет;
вариант «держать» — офлайн-трейл P-1 плюс живое переключение в режим лидера, незакрытые удержания
не считаются (pending), критерий — `exit_validator.decide` без изменений. Позиции в режиме лидера
до RSI-выхода не доходят (событие с `leader_mode=True` — ANOMALY). Откат: False + перезапуск.
Спека: `docs/specs/features/weak-exit-shadow-1020-spec.md`.

### Выходы по слабости против удержания на трейле — ОТКЛОНЕНО по допуску (2026-10-05)

Replay 4 313 сделок с 03-01: если вместо выходов по WEAK-дивергенции RSI, перекупленности RSI,
перепроверке качества, сжатию EMA-веера и объёмному истощению (изменилось 1 049 сделок)
держать позицию на трейле P-1, то **дни-ракеты +1.10 п.п. [+0.62; +1.63], все 8 месяцев в
плюсе, дни-победители +1.04 п.п.**, но все сделки −0.035 п.п. [−0.105; +0.039] — граница
не-хуже промахивается мимо −0.10 на 0.005, заранее заданное правило отклоняет, допуск задним
числом не ослабляется. Именно здесь утекает захват ракет. **Деление по времени (тот же день):
из 12 сужений, выбираемых на марте–июне, прошло только «WEAK-дивергенция RSI при прибыли в
момент сигнала ≥ +0.5% (фиксировано для всех режимов) → держать на трейле»; на июле–октябре
ПРИНЯТО: дни-ракеты +0.89 п.п. [+0.27; +1.65], все сделки +0.011 [−0.075; +0.105], 4 из 4
месяцев.** Сетка кандидатов составлена после просмотра таблицы за весь период (раскрыто), поэтому
чистое подтверждение — shadow-readout после X-9c (10-12). Пороги живого H5 зависят от режима
(0.3/0.5/0.7%), проверено единое 0.5%. Спека: `docs/specs/features/weak-exits-1005-spec.md`.

### Выход лидера через смену UTC-суток — ОПРОВЕРГНУТО (2026-10-05)

Условие «выпала из топ-10» ранжирует по доходности от открытия UTC-суток, поэтому сразу
после полуночи ранг случаен: в replay с 03-01 **428 из 1 038** таких выходов приходятся на
час 00 UTC (вживую 09-29…10-04 — 13 из 48). Убирать это невыгодно: пауза проверки в первые
2 ч суток — дни-ракеты −0.01 п.п. [−0.29; +0.30]; ранг за скользящие 24 ч — −0.33 п.п.
[−0.82; +0.24]; все сделки ≈0; месяцы согласны 38%. К полуночи движение лидера в основном
пройдено. Варианты сброса суток для этого условия больше не проверять. Readout X-9c (на 10-05:
6 из 14 дней, сделки дней-ракет +0.74% [−0.85; +2.22], n=21) продолжается до 10-12. Спека:
`docs/specs/features/leader-midnight-1005-spec.md`.

### Демо-трейдер — ОТДЕЛЬНОЕ приложение в `trader/` (2026-10-10)

Трейдер демо-счёта не затрагивает сигнального бота:
- ничего не импортирует из `files/`;
- не заводит флагов в `config.py`;
- не трогает runtime-файлы бота.

Он только ЧИТАЕТ `files/bot_events.jsonl`, `history/*.csv` и `files/.env` (две переменные
`BINANCE_DEMO_*`), а пишет только в `trader/runtime/`.

Справка — `trader/README.md`, конфиг — `trader/trader_config.py`, тесты — `trader/run_tests.py`.
Тест проверяет, что ни один файл бота не импортирует модуль трейдера. Задача планировщика
`CryptoBot_MicrostructureRecorder` каждые 5 минут запускает `trader/run_recorder.cmd` (только
чтение и публичные данные). Торговый код в `files/` не добавлять.
С 2026-10-12 вторая задача, `CryptoBot_TraderShadow`, каждые 5 минут запускает `trader/run_shadow.cmd`:
бумажные портфели E7 — P0 (выходы бота) и P4 (X4, трейл 8%). Разбор не раньше 2026-11-09
(`docs/specs/features/e7-shadow-portfolio-1012-spec.md`).
Журнал аудита (2026-10-12): каждый запрос трейдера к Binance и каждое его решение (вход или пропуск с кодом
причины, выходы, отметки капитала) пишутся в `trader/runtime/audit/{exchange,decisions}/YYYY-MM-DD.jsonl`,
только дозаписью, без секретов; сводка — `trader/audit_report.py` (`docs/specs/features/trader-audit-log-1012-spec.md`).
Этап D (2026-10-13): задача `CryptoBot_TraderDaily` (02:20 по местному) запускает `trader/run_daily.cmd`: учёт исполнений
демо-счёта (myTrades), выручка дня по отметкам капитала со сверкой по учёту и отдельным вкладом USDC, бенчмарки,
отчёт `trader/runtime/reports/YYYY-MM-DD.txt`; задача Claude `crypto-trader-daily-report` присылает его в чат в 09:00.
Telegram не используется. Направление («выше/ниже нуля») — только при ≥ 10 засчитанных днях
(`docs/specs/features/demo-ledger-d-1013-spec.md`).
С 2026-10-29 в отчёте есть блок «6. Демо против бумаги» (`trader/parity.py`, только измерение).
- По каждой сделке исполнителя d = доходность демо − бумажная доходность того же ключа. Разница делится на вход
  против модельных 8 б.п., комиссии (BNB 0.075% против 0.10%) и выход с прочим.
- Там же покрытие (пропуски, бумажные выходы без позиции, биржевые стопы) и окна 7/30/всё.
- Первые цифры: +0.05 п.п. на сделку за 8 дней, рано судить (`docs/specs/features/demo-paper-parity-1029-spec.md`).
W1 (2026-10-28) — трейдер должен видеть ВСЕ монеты спота Binance (решение оператора №2). До W1 исполнитель и E7 читали
только 93 монеты бота. Задача `CryptoBot_TraderWideScan` каждые 5 мин запускает `trader/run_wide_scan.cmd`
(лимит 10 мин, IgnoreNew). Скрипт вызывает `wide_scan.py step` — флаг `WIDE_SCAN_ENABLED`, только публичные GET, без
ордеров. На каждом закрытом 15m-баре шаг:
- оценивает все пары универсума (508 на 10-28);
- хранит их свечи в `runtime/scan/bars/`;
- пишет события `wide_gen` (правила входа бота) и метки `leader` / `surge` — метки только для измерения;
- ведёт теневую книгу `x4_wide` на входах `wide_gen`;
- дописывает строки обучения в `runtime/learning/wide_candidates.jsonl`.
Исполнитель по-прежнему торгует 93 монеты бота (оператор, 10-28). Разбор W-SHADOW не раньше 2026-12-01: `x4_wide`
против E7 `x4_floor8` (`docs/specs/features/wide-scan-shadow-w1-1028-spec.md`).
LA (2026-10-28) — объявления бирж как информация, которая приходит раньше движения цены.
- Задача `CryptoBot_TraderAnnouncements` каждые 5 мин (лимит 5 мин) запускает `trader/run_announcements.cmd`, а тот
  вызывает `announcements.py step` (флаг `ANNOUNCEMENTS_ENABLED`; только публичные GET на чтение, без ордеров).
- Источники: Binance CMS, разделы 48 и 161; новые листинги OKX; new_crypto Bybit. Хранилище: `runtime/announcements/`.
- История с 2023-01 выгружена: Binance 1 606, OKX 988, Bybit 1 724.
- Разметка прошла контрольную сверку: 8% ошибок на 50 событиях.
- **Проверка в деньгах ОТВЕРГНУТА на трейне, 0 из 40; тест 2026 не открыт.**
  - Объявление идёт ЗА движением: монеты новых перпов Binance выросли на +14.7% за 24 ч до объявления, 51% — на +2.5% и больше.
  - После объявления они падают.
  - Лонги по этим типам объявлений повторно не проверять (`docs/specs/features/listing-announcements-la-1028-spec.md` §8).
Этап C (2026-10-13): `trader/executor.py` исполняет книгу X4 из E7 в масштабе `TRADING_SCALE` 0.02, аварийный стоп
на бирже на 3% ниже стопа стратегии; задача `CryptoBot_TraderExecutor` (каждые 5 мин, второй экземпляр не
запускается) держит его запущенным. **C2 включён 2026-10-20** (оператор): `TRADING_ENABLED = True`, `TRADING_MODE = "demo"` — реальные ордера только на демо-счёте; гейт C после 7 дней (не раньше 10-27). **PAUSE 2026-10-29..11-03** (оператор); **входы X4 возобновлены 2026-11-03 в 12:00 UTC** (оператор). **Входы X4 снова на ПАУЗЕ с 2026-11-05 15:25 UTC** после H4 (у входов бота нет перевеса); выходы ведутся. 10-30 в 09:26 сработал ещё и аварийный выключатель: долгоживущий исполнитель работал на коде до правки (b72810d), когда FC-DEMO купил спотовые ноги. **После любой правки кода исполнителя процесс надо перезапускать.** Откат: `TRADING_ENABLED = False`. Управление —
файлами в `trader/runtime/executor/control/` (PAUSE, FLATTEN, RESET_NOTED). Пробный прогон C0 и демо C2 — по
решению оператора (`docs/specs/features/demo-execution-c-1013-spec.md`).

XSMOM (2026-10-21, `docs/specs/features/xsmom-daily-money-1021-spec.md`): дневной/недельный кросс-секционный моментум по
100 самым ликвидным спотовым парам (2023-03..2025-12, 668 пар с делистнутыми, 24 кандидата, деньги как в E1) **отвергнут на
обучении, проверка не открывалась**: допущено 0 из 24; лучший MF_L14_H7_K5 −0.014 %/день, парно к рынку с равными весами
+0.016 [−0.114, +0.151], по годам −/+/−; чистый моментум хуже рынка на 0.10–0.29 %/день и в 9 из 12 хуже ≥ 88% случайных
портфелей того же оборота — наблюдение на обучении, похожее на разворот 1–4 недели. Первый прогон был недействителен (при
10 000 USDT эталон «рынок» переставал покупать из-за минимума 10 USDT); теперь все ряды считаются при 1 000 000. Эту сетку
моментума не перепроверять; окно 2026 года не открыто ни для моментума, ни для разворота.

S1, разворот (2026-10-21, `docs/specs/features/s1-reversal-universe-1021-spec.md`, единая спека вместо черновика S1):
покупка 10 ХУДШИХ пар за 1/7/14/28 дней (16 кандидатов, возраст пары ≥ 60 дней) **отвергнута на обучении, проверка не
открывалась**: 0 из 16; все хуже рынка с равными весами на 0.09–0.54 %/день и на местах 0–1 из 50 случайных портфелей того
же оборота. Вместе с XSMOM: хуже случайного выбора ОБА края прошлой доходности (наблюдение на обучении, возможно — эффект
волатильности). Справочно за 2023–2025: BTC купить и держать +0.158 %/день (+278%), рынок альткоинов с равными весами −51% —
взгляд задним числом, не стратегия. Окно 2026 года для ранжирования по прошлой доходности не открывалось.

FC, кэрри фандинга (2026-10-22, `docs/specs/features/carry-funding-money-1021-spec.md`, спот в лонг + perp в шорт, плечо 1):
на обучении (2023-03..2025-12) **пассивное кэрри BTC+ETH — первая гипотеза трейдера с интервалом выше нуля**:
+0.0111 %/день [+0.0095, +0.0131], ≈ 4% годовых, просадка −0.17%, 0 ликвидаций, но доход снижается (2025: +0.0067).
Отбор пар по прошлому фандингу отвергнут (0 из 8: все хуже пассива, ликвидации в 7 из 8). **Проверка 2026 года (открыта
один раз 2026-10-22, k = 1): FC_PASSIVE ACCEPTED — +0.0024 %/день [+0.0015, +0.0038], ≈ 0.9% годовых, просадка −0.19%,
0 ликвидаций; февраль–апрель в минусе.** Первая гипотеза трейдера, прибыльная на проверке, но доход мал (на обучении
≈ 4% годовых). Фандинг демо отличается от живого, демо проверяет только механику. **Следующий шаг (одобрен оператором
2026-10-22, `fc-passive-next-1022-spec.md`):** `trader/fc_shadow.py` ведёт бумажную книгу FC_PASSIVE на живых публичных
данных как шаг `run_shadow.cmd` после E7 (`FC_SHADOW_ENABLED`, свой лог `runtime/fc_shadow/fc_shadow.log`) и на каждом
шаге заново считает `carry.simulate` на [S, сегодня); запущена 2026-10-22, S = 2026-10-23; разбор FC-SHADOW
(`READOUT_FC.json`) не даёт вердикта раньше 2027-01-21. **F0 = GO 2026-10-22** (`_smoke_demo_futures.py --go`, только `order/test`, без позиций; запустил Claude по просьбе
оператора): на фьючерсах 5 000 USDT, BTCUSDT/ETHUSDT в ISOLATED с плечом 1, режим one-way; комиссия демо 0.04% (в модели
0.05%, не меняется); фандинг демо — ровные 0.0001, не живой.
`experiment_fc.judge` считает интервал на уровне 1 − α.
**FC-DEMO (2026-10-30, оператор 10-29 «все»; `fc-demo-execution-1030-spec.md`).** `trader/fc_demo.py` исполняет
FC_PASSIVE на демо-счёте: спот BTC+ETH в лонг + перп USD-M в шорт, L = 1, изолированная маржа, N = 2 500 на пару.
- Маржинальный стоп проверяется каждый цикл; неудачная вторая нога откатывает первую; есть PAUSE / FLATTEN и
  аварийный выключатель.
- Работает шагом `run_shadow.cmd`, лог `runtime/fc_demo/fc_demo.log`.
- Заранее заданный вердикт KEEP теневой книги FC-SHADOW пропущен, отступление раскрыто. Демо-фандинг не равен
  живому, поэтому демо-деньги проверяют только механику.
- **ДЕМО-РЕЖИМ ВКЛЮЧЁН с 2026-10-30 09:26 UTC** (`FC_DEMO_MODE = "demo"`, N = 2 400 на пару):
  - BTC: спот +0.030849, перп −0.0308 по 77 694.8;
  - ETH: спот +1.077521, перп −1.077 по 2 224.98.
- Блокеры исправлены с тестами до переключения:
  - X4 не торгует пары FC (`fc_reserved`), потому что продаёт свободный остаток монеты;
  - выключатель X4 не учитывает стоимость спот-ноги FC;
  - дневная выручка выносит спот-ногу FC из выручки политики, а обе ноги FC показывает как `R_fc_pct`;
  - блокировка шага не даёт войти дважды.
- **Пятый блокер, найден в работе 2026-11-03 (исправлен, c331db2).** С 10-30 по 11-03 сверка X4 принимала спотовые ноги
  FC за осиротевший остаток.
  - Раз в ~5 мин она ставила STOP_LOSS на всю ногу по −11 % и снимала его на следующем цикле.
  - Стоп ни разу не сработал. Теперь `reconcile.run(reserved=...)` не трогает пары FC.
- **Шестой дефект, найден 2026-11-18 (исправлен).** С дня 11-04 дневная выручка записывала спот-ногу FC в выручку политики.
  - Причина: количество спот-ноги восстанавливалось по журналам решений за 5 дней *от текущего момента*, и строки
    `fc_entry` от 10-30 выпали из окна. Теперь `daily_revenue.load_fc_rows` читает все журналы.
  - Если ногу FC нельзя оценить, день получает UNKNOWN (`fc_spot_qty_unknown`), а не выручку политики.
  - Окно политики 30 дн на 11-17: −0.211 → −0.022 %/день [−0.035, −0.006]; итог −5.05 → −0.52 %.
  - 105 тревог `reconcile_error` за 11-17 — это 502 спотового демо-хоста, а не расхождение. Тревоги 11-15/16 — сбой
    DNS на машине.
- **Сбой на первом демо-шаге (09:18 UTC).** Ответ демо `fut_order` (RESULT) без `avgPrice`, и код принял
  исполненный перп за отказ. Он откатил спот-ноги и оставил голые шорты.
  - Claude закрыл оба шорта вручную в ту же минуту (reduceOnly).
  - Исправление: цена берётся из `GET /fapi/v1/order`; при сбое второй ноги проверяется и закрывается реальная
    позиция на фьючерсах.
  - Реализовано −1.69 USDT.
- С тех пор есть `exchange_client.fut_order`, `fut_get_order` и `fut_positions`.

Гипотезы 2026-10-28 (`docs/specs/features/trader-hypotheses-1028-spec.md` §5). Все проверены только на трейне 2023-03..2025-12,
окно 2026 не открывалось ни для одной:
- **Аудит вердиктов 2026-10-30** (`docs/reports/2026-10-30-verdict-audit.md`).
  - Ценовые тесты шли только на 2023–2025, хотя данные Binance есть с 2017-08 (спот) и с 2020-01 (фьючерсы и фандинг).
    Это нарушение правила максимального периода.
  - Дневной ряд ~828 дней не различает эффекты меньше ~0.11 %/день.
  - **Не доказаны, НЕ опровергнуты:** DIR 1d, DPOS 1d, TM, N8, RV. Их ДИ доходит до +0.06..+0.29 %/день. «Не
    проверять» к ним не относится; их замороженные правила идут на невиданный отложенный период 2019–2022.
  - **Опровергнуты по-настоящему:** DIR 4h, DPOS 4h, QB_T0 (против FC), EX-RL1 A1.
  - **Отказ по другим критериям:** XSMOM (случайный контроль), SN (ликвидации), RB (теоретический потолок).
- **BH19, отложенный период 2018–2022** (`backward-holdout-bh19-1030-spec.md`): замороженные правила, один взгляд,
  α = 0.01; загружено 418 спотовых пар, стейблкоины и фиат исключены, как в живой вселенной.
  - **FC_PASSIVE ПОДТВЕРЖДЁН** на 2020-02..2022-12: +0.0247 %/день, 99% ДИ [+0.0187, +0.0318] (до 11-05 здесь стоял 95% интервал [+0.0196, +0.0303]), 0 ликвидаций, max DD −0.36 %.
    Теперь он положителен на трёх отдельных периодах, но доходность падает: 2022 +0.002, 2026 +0.0024.
    **Не устойчив к длине блока (2026-11-05):** на тесте 2026 95% ДИ при блоках 20 дней [+0.0008, +0.0043],
    при блоках 60 дней [−0.0001, +0.0048] (всего ~5 блоков). Train и BH19 > 0 при любом блоке. Принятие
    автоматически не отзывается — решение оператора (`FC_BLOCKS.json`).
  - **DIR_1d, TM, N8, RV НЕ подтверждены. Вердикт окончательный: ОТВЕРГНУТЫ, повторно не проверять.** У каждого R > 0
    на рынке 2019–2021, но ни одно не обгоняет свой бенчмарк:
    - TM против постоянной экспозиции: +0.071 [−0.053, +0.181];
    - N8 против равных весов: −0.083;
    - RV против 50/50: +0.019, и ниже p95 случайных;
    - DIR_1d, топ-дециль: −0.082 [−0.429, +0.270], AUC 0.538.
- **LQ, покупка спота после каскада ликвидаций лонгов (OI за 1 ч −5/−10% и цена за 1 ч −3/−6%, удержание 4/24 ч):
  ОТВЕРГНУТ на трейне, 0 из 8** (`liquidation-flush-lq-1030-spec.md`; 351 перп, 2023-03..2025-12).
  - Ни один кандидат не лучше такого же падения цены без сброса OI, так что сброс OI не несёт информации.
  - У лучших средних сделок, +1.04 / +2.18 %, нижняя граница > 0, но 72–74 % их суммы дают 5 дней каскадов.
  - В книге на 10 слотов они дают −0.09..+0.015 %/день, max DD до −74 %.
  - Прогон 1 считал среднее дневных средних вместо средней сделки; раскрыто. Повторно не проверять.
- **CAP, покупка корзины топ-100 спота с равными весами после всеобщего обвала: ОТВЕРГНУТ по предрегистрации, 0 из 8**
  (`capitulation-basket-cap-1104-spec.md`). Решающее окно 2018–2022, в нём 2018–19 почти пуст (< 50 USDT-пар); PBO 0.27.
  У большинства кандидатов 2022 отрицательный.
  - **Не доказан, НЕ опровергнут: CAP_W4_X50_H24** (половина рынка −10 % за 4 ч, держим 24 ч).
    - +3.57 % на событие [−0.28, +7.21], n = 50; p95 случайных 1.45; книга +0.10 %/день, просадка −28 %.
    - Исследовательски на 2023–25: +5.65 [+0.61, +14.11], n = 17.
    - Повторно проверять можно только это замороженное правило и только решением оператора.
    - **Один взгляд на 2026 (оператор, 11-04): TOO_FEW.** Всего 2 события: 01-19 +1.20 %, 02-06 +16.26 %.
    - **CAP-SHADOW работает с 2026-11-04** (`cap-shadow-1104-spec.md`, `trader/cap_shadow.py`, флаг `CAP_SHADOW_ENABLED`).
      Это бумажный шаг `run_shadow.cmd` на свечах сканера W1. KEEP / REJECT при ≥ 15 событиях; пересмотр 2027-11-04.
- **Исправлен учёт FC (2026-12-15, `fc-accounting-fix-1215-spec.md`), одобрено оператором после аудита P0 проекта GPT.**
  - Интервал FC-SHADOW был завышен: первый день (весь вход) выбирался реже, а выход не учитывался. Это могло дать ложный KEEP.
  - Теперь вход и выход вычитаются из каждой выборки один раз (`daily_revenue.aggregate_net`). Пороги прежние, старые
    числа остаются в `agg_legacy`. Выплаты считаются по цене биржи в свою минуту, комиссия фьючерса резервируется.
  - Теневая книга, 53 дня: +0.0020 [+0.0007, +0.0067] -> **+0.0003 [-0.0015, +0.0023]**. Тест 2026: +0.0024 ->
    **+0.0019 [+0.0008, +0.0030]**, при блоках 30 и 60 дней ноль внутри. Train и BH19 > 0 при любом блоке.
  - FC-DEMO: ошибка чтения не теряет выплаты (своя отметка у каждой пары), один снимок цен на оценку,
    `fc_demo.py reconcile` (только чтение) сверяет книгу с биржей.
- **SIG-01, двойной Impulse Speed обоих ботов (2026-12-15, `sig01-double-impulse-shadow-1215-spec.md`): теневая запись вперёд.**
  - Сигнал: оба бота записали вход `impulse_speed` по одной монете в пределах 60 минут. Пара выбрана после 41 варианта.
  - История 04..12-09, n = 318: устойчивый рост за 4 ч 37,4% против 27,3% у пяти похожих монет, +10,1 п.п. [+5,7; +14,0].
    Деньги не доказаны: +32,5 б.п. [−17; +74]; на 24 ч эффекта не видно.
  - `trader/sig01.py` — последний шаг `run_shadow.cmd` (флаг `SIG01_SHADOW_ENABLED`). Журналы обоих ботов только читаются,
    ключей и ордеров нет. Журнал с цепочкой хешей в `runtime/sig01/`.
  - До 200 исходов результаты скрыты. Проверки на 200 / 400 / 800, z 3,96 / 2,80 / 1,98; остановка за бесперспективность на 400.
  - С 12-03 около 0,9 пригодного сигнала в день, 400 наберутся примерно за 15 месяцев. Пересмотр 2027-12-15.
- **FC-W, пассивный FC на N = 4/6/10 самых ликвидных парах: ОТВЕРГНУТ на трейне, 0 из 3** (`fc-wide-carry-fcw-1104-spec.md`).
  - Каждый альт сверх BTC/ETH снижает R и добавляет сквизы. N10 против FC_PASSIVE: −0.0069 [−0.0130, −0.0021], 1–2 ликвидации.
  - Отложенный период не открывался. FC оставляем на BTC+ETH.
- **PX, рыночно-нейтральные пары (лонг спота дешёвой ноги, шорт перпа дорогой): ОТВЕРГНУТ на трейне, 0 из 4**
  (`pairs-trading-px-1104-spec.md`; PBO 0.61).
  - R −0.004..−0.023 %/день, ниже случайных пар, ликвидации (1–4) у каждого кандидата.
  - По одним ценам средняя сделка ≈ 0 или минус ещё до издержек. Сошедшиеся пары дают +3.4..+7.1 %, но выходы по
    времени и стопу забирают столько же. Издержки −0.31 %, фандинг +0.1 %.
  - Отложенный период не открывался.
- **OB, перекос стакана фьючерсов (публичный архив `bookDepth`, 30 перпов, 2023–2025): шаг 1 STOP, 0 из 10**
  (`orderbook-depth-ob-1105-spec.md`). Данные — часовые сводки в `trader/runtime/bookdepth/` (`trader/bookdepth.py`).
  - Ни у одного признака перекоса нет положительного IC.
  - На 24 ч виден обратный знак (imb_5 −0.032 [−0.053, −0.006]), но он не был предрегистрирован. Разница квинтилей
    самое большее −0.15 %, меньше круга 0.36 %.
  - Уровень ±0.2 % есть только с 2026-01-15. Повторно не проверять.
- **Калибровка издержек по основному рынку (2026-11-05, измерение, `cost-calibration-mainnet-1105-spec.md`).**
  Стакан регистратора (live, 10-10..11-04, 510 пар) даёт такую стоимость стороны для рыночного ордера на 1 000 USDT,
  медиана медиан по парам:
  - BTC/ETH 0.01 б.п.;
  - ранги 3–20: 0.6 б.п.;
  - ранги 21–100: 3.3 б.п.;
  - ранги 101+: 11.4 б.п. (24 б.п. на 5 000 USDT).
  Модельные 8 б.п. — смесь B3/B4: они завышают издержки BTC/ETH примерно на 8 б.п. и занижают хвост. Медианы
  демо-стакана совпадают с основным рынком в пределах 0.3 б.п. Знак выводов не меняется: X4 −0.009 п.п. на сделку,
  FC_PASSIVE на 2026 +0.0026 против +0.0024, CAP_W4_X50_H24 −0.09 п.п. на событие. Издержки по корзинам в `fill_model`
  — решение оператора. Результаты при позиции больше 1 000 USDT без члена размера недостоверны.
- **Исправления протокола после внешней ревизии (2026-11-05, `protocol-fixes-1105-spec.md`).** Что изменилось:
  - Результаты пишут `provenance`: состояние git, отпечатки событий и сетки.
  - Реплей E1 помечает сделки, обрезанные краем сетки (`censored`, `n_censored`). Сетка кончается последним
    полным днём UTC, поэтому результаты у края данных зависят от даты запуска.
  - `daily_revenue.aggregate` пишет `ci_level` и `ci_method`. Если за границей меньше 20 повторов, он берёт
    нормальную границу с бутстрап-SE. При n < 10 интервала нет. Длина блока задаётся параметром `block` (для carry ≥ 20).
  - PBO считает ничью за половину и работает как вето только при ≥ 6 различных кандидатах (`pbo.applicable`).
  - CAP пишет и книгу с переоценкой.
  - Все взгляды на отложенные окна внесены в `docs/audit/alpha_ledger.json`. Их 17; поправку 0.05/17 выдерживает
    только FC_PASSIVE.
  Расхождение перезапуска test H3 (−0.157 против записанных −0.2485 %/день) обрезкой у края объясняется лишь
  частично, остальное не установлено.
- **H4, книга X4 на входах бота (2026-11-05, `bot-beta-h4-1105-spec.md`): УМЕНИЯ НЕТ, и убыток не бета.**
  - Регрессия на бету, март–июнь: α = −0.32 %/день [−0.59, −0.02], β_alt +0.95. Но α посчитана после издержек ≈ 0.3
    %/день против индекса без издержек, поэтому «нет умения» от «антиумения» она не отличает. Первая формулировка
    («антиумение») снята после второй ревизии.
  - Предрегистрированный контроль RC3: та же монета, то же время суток, вход через 1–7 дней после сигнала, 50 повторов.
    На основном окне бот на 40-м месте из 50, сделка до издержек −0.186 против −0.186. Итог: умения нет.
  - Два прежних контроля заглядывали вперёд и сняты: RC (тот же день) и RC2 (±7 дней).
  - Справочно, июль–октябрь (окно использовано многократно): бот на 1-м месте из 50 снизу, до издержек +0.20 против
    +0.49 при входе позже. Это только наблюдение.
  - Торговлю сигналами бота закрыть: у входов нет перевеса, который окупил бы издержки. Новые входы X4 на демо на
    ПАУЗЕ с 2026-11-05 15:25 UTC (`runtime/executor/control/PAUSE`); выходы ведутся.
- **H1, шаг 0, шорт после анонсов перп-листингов (2026-11-05, `la-short-feasibility-1105-spec.md`): все три типа ВЫБЫВАЮТ.**
  Доходности не считались: проверялось только, торговался ли перп Binance в момент анонса. Порог задан заранее: 30%
  событий без возможности шорта.
  - BN_PERP_NEW: перп торговался в 0 из 106 событий; запуск в среднем через 5.2 ч.
  - OKX_PERP_NEW: шорт недоступен в 41% событий.
  - BYBIT_PERP_NEW: шорт недоступен в 49% событий.
  Узкая версия (только события с уже торгующимся перпом, 133 из 248) — это новая гипотеза, и проверять её можно
  только на неоткрытом 2026. Решает оператор.
- **H1, шаг 1-train, узкая версия (2026-11-05): СТОП, 0 из 6.** Шорт только тех событий перп-листинга на OKX и
  Bybit, где у монеты уже торговался перп Binance (133 события train; фандинг и ликвидации учтены).
  - Средняя сделка шорта: OKX 4 ч −2.39 [−6.71, +2.79], 24 ч −3.65, 2 ликвидации; Bybit от −0.76 до +0.60. Ни один
    вариант не лучше своего контроля.
  - Шло ли падение после анонса от монет без перпа на Binance: держится только на OKX (12 событий), на Bybit нет (сверка
    знака, `fourth-review-1105-spec.md`).
  - В 2026 таких событий 20 + 2, мощность взгляда 1–8%, поэтому окно не открывается. Линия «шорт после анонса»
    закрыта.
- **Семейство «шорт хайпа» H-A / H-B (2026-11-05, `hype-short-family-1105-spec.md`): разведка 2023–25 не оправдывает траты решающего окна.**
  - H-A — шорт топ-10 перпов по прошлой доходности против равновзвешенного лонга. L = 1: -0.010 %/день; L = 7: -0.019. Шорт случайных имён даёт ту же медиану, −0.010.
  - H-B — шорт когорты новых перпов (2–60 дней) против BTC: +0.084 [-0.042, +0.212]. Выше p95 случайных, но в основном за счёт 2025; худший месяц −29.6% нарушает собственный порог −25%.
  - Мощность решающего окна 2020–22: у H-A MDE 0.07–0.10 при оценке ≤ 0; у H-B ~20%.
  - Окно 2020–22 НЕ открыто, решение за оператором.
- **Четвёртая ревизия (2026-11-05, `fourth-review-1105-spec.md`).** Поправки и проверки:
  - RC3 не говорит ни за шорт лидеров, ни против: случайные +0.49 на сделку — это дрейф рынка (альты +0.503 %/день).
  - Фандинг по ногам, проверен на книге и независимо: у пампанутых монет он ОТРИЦАТЕЛЬНЫЙ (лидеры на следующий день
    −0.061..−0.088 %/день, вселенная −0.004), шорт его платит.
  - H-B против случайных когорт, день в день: +0.048 [−0.050, +0.148], σ 1.80. Мощность 6% за 180 дней и 7% за 309; для 80%
    нужно ~9 100 дней. H-B остаётся «не доказана», за разумный срок её не проверить.
  - `provenance.require_clean` не даёт считать на незакоммиченном коде трейдера.
  - Замороженные правила вперёд, считаются один раз по архиву, без живой записи: HB-F (не раньше 2027-05-05), HC-F (не раньше
    2027-11-05). H-E не делается. H-D по-прежнему ждёт ключ основного рынка только для чтения.
- **G1 / G2 / G3b, этап 0 на уже скачанных свечах (2026-11-05, разведка 2023–25, `funding-premium-g1g2-1105-spec.md`).**
  - G1, сбор фандинга вокруг начисления: СТОП. Причинная строка после издержек: −0.036 [−0.126, +0.064] при 0.10%, −0.026 [−0.204, +0.153] при 0.30%. Даже верхняя оценка с заглядыванием вперёд имеет нижнюю границу < 0. Цена забирает 58–84% ставки; σ сделки 2.3–2.8%.
  - G2, схождение премии: первый прогон недействителен (округление PEPE, разные активы вроде STRAX, RAY). G2-v2 причинно на 15m: −0.153 [−0.746, +0.618], ~75 сигналов в год. Потолок с нулевой задержкой +1.62 держат единичные события (2025-10-10); при премии < 3% +0.30 при нулевой задержке.
  - G3b, FC с плечом 2: +0.0008 [−0.0007, +0.0021] к L = 1 на train, маржинальных стопов 11 против 5.
  - G3a (COIN-M) и уточнение G2 на 1m ждут решения о загрузке. G4 нужен ключ основного рынка только для чтения.
- **G3a, carry на COIN-M на BTC+ETH (2026-11-05, train 2023-03..2025-12, `coinm-carry-g3a-1105-spec.md`): предрегистрированный критерий пройден.**
  - R +0.0216 %/день [+0.0172, +0.0287] против FC_PASSIVE +0.0111; парно +0.0105 [+0.0080, +0.0148], 3 года из 3, и при блоках 60 дней тоже. Маржинальных стопов нет.
  - Прирост механический: ставки COIN-M и USDⓈ-M почти равны (BTC −0.0007 [−0.0022, +0.0010]), а номинал равен капиталу, а не половине.
  - Новый риск: позиция, по сути, в USD, а не в USDT. Базис доходил до +0.74% в кризис USDC (2023-03), худший день −0.565%, просадка −1.3% (у FC −0.17%); Sharpe 8.1 против 11.2.
  - Следующий шаг по правилу — один взгляд на 2026, решение оператора. Мощность ~10% (~181 день фандинга в архиве). Ожидать стоит ~1.8 % в год при ставках 2026, а не 7.9. Доступ демо-счёта к COIN-M не проверен.
  - **Взгляд на 2026 (оператор 2026-11-18, один раз, окно 2026-01..06 = архив фандинга на диске, k = 1): прирост НЕ ПОКАЗАН.** COIN-M +0.0010 %/день [−0.0027, +0.0098] против FC_PASSIVE +0.0002 [−0.0012, +0.0027] на тех же 181 днях; парно +0.0008 [−0.0021, +0.0077], положительно в 3 месяцах из 6. Маржа не истончалась, просадка −0.47%.
  - На полугодии издержки входа и выхода (0.62% капитала) почти равны фандингу (0.95%). Ставки COIN-M в 2026 были ВЫШЕ USDⓈ-M (BTC +0.0035 [+0.0008, +0.0062]), так что это нехватка дней, а не опровержение. Второго взгляда на историю нет; дальнейшая проверка — только теневая книга вперёд (решение оператора). Результат `docs/audit/results/G3A_TEST.json`.
- **E4, частичная фиксация поверх X4 (2026-11-18, `e4-scale-out-1118-spec.md`): СТОП на train, test не открывался.** Половина позиции на +8/15/25%, остаток на трейле X4, 926 сделок X4 за 03..06. Парно к X4 +0.044 [−0.019, +0.121] (117 изменённых) / +0.046 [+0.003, +0.083] (42, меньше обязательных 100) / +0.030 [−0.003, +0.066] (12). Книга остаётся около −0.37 %/день против −0.42 у X4: убыток меньше, прибыли нет.
- **H1, комиссия в BNB на демо (2026-11-18): проверено.** 122 сделки демо с 10-26 платили комиссию в BNB, медиана 0.0749% против 0.100% в USDT.
- **TF-ENS, ансамбль каналов Дончиана на 20 ликвидных парах (2026-11-18, `tf-ensemble-tfens-1118-spec.md`): СТОП на train 2024–2025, test не открывался.** R +0.0099 [−0.0204, +0.0427] / +0.0085 %/день; ниже p95 случайного тайминга (0.012–0.013), парно к «всегда в позиции» −0.007 / −0.004, 2024 в минусе. Тайминг режет просадку (−8.6% против −19.1%), но доходности не добавляет; средняя экспозиция ~10% (спот без займа). Правило — по опубликованному описанию (Zarattini и др., 2025; детали только из пересказа CXO).
- **Сейчас не запускаются (2026-11-18):** F3 (нужно ≥ 30 дней сделок C2, а входы X4 на паузе с 11-05), F4 (обе книги E7 убыточны), размер E6/H7 (нужна прибыльная политика), E1b (нет конкретного правила). Записано в `already_tried_trader.jsonl`.
- **N2, котировка на USDC-перпе с нулевым мейкером и хеджем тейкером на USDT-перпе (2026-11-06, `n2-1106-spec.md`): отклонена по стопу пилота.** 3 дня ленты основного рынка, 3 пары (BTC, ETH, SOL), исполнение строго сквозь цену.
  - Все 8 ячеек задержка × ширина дают −6.2..−7.0 б.п. на исполнение, каждая пара отрицательна; ячейка стопа (θ = 3 б.п., 250/250 мс) −6.31.
  - Котировка стоит на 6–8 б.п. от справедливой цены, но при исполнении захвачено 0–1 б.п., а хедж стоит ещё 5 б.п. У 88–99% исполнений USDT-перп за предыдущую секунду сдвинулся больше чем на 2 б.п.
  - Разведки и окна вперёд нет, загрузки больше 2 ГБ не нужно. Мейкерский хедж или реакция быстрее 250 мс — уже новая гипотеза.
- **N3, этап 1, отношение дисперсий топ-20 USDT-перпов (2026-11-06, `n3-1106-spec.md`): при заданном δ не проверяемо; не опровергнуто.** Разведка 2023–25: VR − 1 от −0.046 [−0.078, −0.020] на 1 ч до −0.119 [−0.189, −0.054] на 24 ч, слабеет с каждым годом, контроль со случайными знаками ≈ 0.
  - При δ = 0.02, α = 0.01 нужно 151–822 месяца, в окне 2020–22 их 30. По дизайну окно остаётся закрытым, книга сеток (этап 2) не считается.
  - Больший δ — решение оператора, так как агент уже видел эффект.
- **N1-A/B/C, USDC-перпы (2026-11-06, `n1-1106-spec.md`), описательно.** Разность фандинга USDC − USDT, %/день: пул +0.0027 [−0.0005, +0.0051], BTC +0.0001 [−0.0017, +0.0018], ETH −0.0019 [−0.0042, −0.00004]; перенос carry не запрещён. Порог 20 млн USDC/день проходят 15 монет. Курс USDC/USDT: медиана отклонения 3 б.п., максимум 950 б.п. (2023-03).
- **N1-D, carry с монетой в залоге USD-M, G3b (2026-11-06, `n1d-1106-spec.md`), только история: критерий пройден, но 71% прироста — рост цены.** Издержки равны FC_PASSIVE.
  - G3b-USDT: R +0.0415 %/день, парно к FC +0.0304 [+0.0220, +0.0435]; G3b-USDC (с 2024-02): +0.0321, парно +0.0213 [+0.0154, +0.0311]. Автообменов нет, запас маржи ≥ 24×.
  - Хедж по количеству монет увеличивает номинал и фандинг вместе с ценой (BTC ×3.82 за окно). При номинале, зафиксированном на Q·P₀, тот же движок даёт R +0.0198, парно **+0.0087 [+0.0067, +0.0124]**: механическая только эта часть. Остальное на плоском или падающем рынке не повторится.
  - Вперёд при δ = 0.003 нужно 25 731 день: не проверяемо. Multi-Assets на демо поменяет режим маржи у FC-DEMO: решение оператора.
- **N5, BVOL против реализованной волатильности (2026-11-06, `n5-1106-spec.md`), описательно, 2023-06..2025-12: стоп не сработал, но это не оценка дохода.** IV − RV: BTC +6.72 пункта (SE 1.46), ETH +3.32 (SE 1.81); стоимость круга ~1.7 пункта. ETH в пределах шума, а в 2025 ниже стоимости.
  - Худшие окна −20 и −32 пункта. Спред известен только за 2023-05..10; комиссия опционов, маржа и ликвидации не смоделированы, индекс начинается после краха 2022. Торговля опционами — отдельное решение оператора.
- **N4, G1 сбор фандинга и G2 схождение премии (2026-11-06, `n4-1106-spec.md`), разведка 2023–25: при заданном δ не проверяемо; окно 2020–22 закрыто, α не потрачен.**
  - G1, тейкер, c = 0.10%: −4.78 б.п. [−14.43, +4.78], n = 7 912; c = 0.30%: −0.15 [−23.86, +23.30], n = 2 218. Цена забирает 72–81% ставки, остальное — издержки. Знак прогноза совпал в 91%. Нужно n_eff 126 481 и 221 944 при доступных 17 211 и 2 229.
  - G2, USDT: −30.76 б.п. [−83.00, +84.08], n = 614, медиана −36.9, положительных 9%; нужно 32 584 при ≤ 4 075. Верхняя граница держится на провалах 2025-10-10. На USDC 55 сделок, решающего окна не существует.
  - Формула: страница Binance делит всю ставку на 8/N, это расходится с дизайном при интервалах не 8 ч; использована страница.
  - Только справочно, без интервала: мейкерский вход в G1 даёт +1.3 и +20.2 б.п. Для проверки нужна своя спека.
- **TM, тайминг BTC/ETH на споте (тренд, объём обратно волатильности, перегрев по фандингу): ОТВЕРГНУТ, 0 из 20.**
  Ни один кандидат не обгоняет случайный сдвиг того же расписания и «купи и держи». Лучший против постоянной доли —
  T_sma_56: +0.027 [−0.039, +0.093] (`btc-eth-timing-tm-1028-spec.md`).
- **FS, кэрри с включением по фандингу: ОТВЕРГНУТ, 0 из 9.** Все кандидаты хуже постоянного FC_PASSIVE, кэрри держать
  включённым (`fc-switch-n4-1028-spec.md`).
- **N7, сезонность: ОТВЕРГНУТА.** С поправкой на 74 окна ни одно не отличимо от нуля; мощность теста 2026 — 3–7%
  (`seasonality-n7-1028-spec.md`).
- **N8, альты с низкой волатильностью: ОТВЕРГНУТА на единственном взгляде на 2026** (разрешение оператора, k = 1).
  R −0.065 [−0.261, +0.088]; против EW −0.037 (`lowvol-alts-n8-1028-spec.md`).
- **MD, многодневные удержания на споте (2–10 дней): ОТВЕРГНУТЫ на трейне в обоих рядах** (`multiday-spot-md-1028-spec.md`).
  - Входы бота на книге X4: 0 из 9, у всех R < 0. Лучший — трейл 8% и удержание 10 дней: −0.071 %/день против −0.328 у X4.
  - События на топ-100 спота (пробой, откат, всплеск объёма): 0 из 9, все хуже EW, PBO 0.97.
- **RV, ротация BTC↔ETH: ОТВЕРГНУТА на единственном взгляде на 2026** (разрешение оператора 10-29, k = 1). На трейне допущен
  на грани (1 из 6). На 2026 RV_mom_56: R +0.0066 [−0.318, +0.294], против 50/50 +0.009 [−0.062, +0.083], ниже p95
  случайной ротации +0.063 (`btc-eth-rotation-rv-1028-spec.md` §7).
- Шорт и фьючерсы (разрешение оператора 10-29, после проверки спота):
  - **QB, квартальный базис BTC/ETH: ОТВЕРГНУТ.** На трейне ~2.2 %/год с ДИ > 0, но STOP по PBO. Один взгляд на 2026 для
    QB_T0: +0.0004 %/день [−0.0039, +0.0046], ниже FC_PASSIVE (`quarterly-basis-qb-1029-spec.md`).
  - **N6 / SN, шорт новых перпов Binance после запуска (L = 1, 1–30 дней): ОТВЕРГНУТ на трейне, 0 из 8, PBO 0.61.**
    - Медиана сделки +3..+17%, но 1–18% новых перпов удваиваются за срок удержания и съедают маржу.
    - Нижняя граница ДИ R < 0 у всех кандидатов, шорт платит фандинг.
    - Повторно не проверять (`short-new-perps-n6-1029-spec.md`).
- **DIR, прогноз направления на 4h / 1d моделью с учителем: ОТВЕРГНУТ на трейне** (10-29, после отчёта об аналогах и RL,
  где 15m/1h не окупают комиссии).
  - CatBoost на 17 признаках цены / объёма / BTC / рынка, purged walk-forward, лонг топ-дециля на споте при 36 б.п.
  - AUC вне выборки 0.517 (4h) и 0.529 (1d), ДИ выше 0.5, но точность едва лучше «всегда вниз».
  - Отобранные растут в 49% / 48% случаев при нужных 61% / 55%. Итог −0.195 % за 4h-период, −0.257 %/день.
  - Не лучше вселенной; 2024–2025 отрицательны (`direction-forecast-dir-1029-spec.md`).
- **DPOS, DIR плюс позиционирование деривативов: ОТВЕРГНУТ на трейне** (10-29).
  - Данные: публичный архив метрик USD-M с data.binance.vision — OI, long/short, taker-ratio с шагом 5 минут — и
    фандинг. 361 перп, 2023–2025, хранится в `trader/runtime/metrics_um/`.
  - Архив точно совпадает с живым REST (PIT-2b, 57 600 строк): время T архива равно времени T + 5 мин в REST,
    соотношения REST округлены до 4 знаков.
  - 10 признаков позиционирования ухудшают AUC на 4h: −0.0056 [−0.0094, −0.0015]. На 1d изменение
    −0.0035 [−0.015, +0.008].
  - Топ-дециль после издержек по-прежнему убыточен. Не проверять повторно часть 4h; 1d только «не доказана» (аудит 10-30)
    (`dir-positioning-dpos-1029-spec.md`).
- **EX-RL1, исполнение входа (лимит у бида против рыночного), фаза 0 на ленте aggTrades: не инструмент прибыли.**
  - Симулятор откалиброван на 78 демо-исполнениях (медиана 9.5 б.п.). Воспроизведено 1 964 сделки X4.
  - Лимит с догоном рынком через 2 мин теряет 3.7 б.п. [−5.0, −2.7] на сделку.
  - Лимит на 15 мин без догона даёт +22.9 б.п., но +21.8 из них — пропуск 36% сделок убыточной книги. Случайный
    пропуск той же доли даёт +18.4 (p95 +28.7), так что отбор не лучше случайного. Сама цена даёт лишь ~1–2 б.п.
  - Фазы 1 нет, обучаемого бандита исполнения нет (`execution-bandit-exrl1-1029-spec.md`).
- **RB, ребалансировка BTC / ETH / USDT к фиксированным весам против их удержания: ОТВЕРГНУТА на трейне, 0 из 6, PBO 0.57.**
  - Лучшая: BTC/ETH раз в неделю, +0.0033 [−0.0241, +0.0392] %/день.
  - BTC/USDT хуже удержания на −0.02 %/день (`rebalancing-rb-1029-spec.md`).

### Промоушен ML-модели на равной доле пропуска — SHADOW (2026-10-09)

Ворота промоушена **7 ночей подряд** (10-02..10-08) оставляли модель от 10-01 с причиной «явно
хуже по точности на живом пороге». Каждый кандидат был логистической моделью с ТЕМ ЖЕ AUC (10-08:
0.655 против 0.654), но с более высокими оценками. Поэтому фиксированный порог 0.15 пропускал ~84%
строк вместо ~66%. Офлайн на тестовой части обучения (891 строка, 08-26..10-08): на равной доле
пропуска кандидат не лучше и не хуже (точность −0.5 п.п. [−2.3; +1.2], строки дней-победителей
−1.6 п.п. [−6.8; +3.3]). Заморозка — артефакт порога, и за неделю она ничего измеримого не стоила.
Порог, выбранный на первой половине, удержал долю на второй в пределах 2 п.п. Полнота и
досягаемость победителей там −5 п.п., интервалы до −13 п.п., поэтому SHADOW. Теперь ворота каждую
ночь дают кандидату свой `admission_floor` (оценка на доле пропуска действующей модели, отдельно
для бычьих и прочих дней). Они пишут в лог решение при равной доле и то, как вчерашний кандидат
на своём пороге отработал на строках новее его отложенной выборки. Кандидат теперь сохраняется в
`ml_signal_model.candidate.json` каждую ночь. `ML_PROMOTION_MATCHED_ADMISSION_ENABLED = False`.
True включает ОБЕ половины: ворота решают на равной доле, а ML-фильтр бота читает
`admission_floor` модели (раньше `ML_FLOOR_CALIBRATION_ENABLED`). Readout ML-ADMISSION-MATCH,
срок 2026-10-30. Пустить логистическую модель на 0.15 (+5.8 п.п. победителей, −3.8 п.п. точности)
значило бы ослабить фильтр. Это выбор оператора, и в это изменение он не входит. Walk-forward за
максимальный период (5 939 строк, 03-24..10-08): при разумной стартовой модели равная доля = фиксированный
порог по цели (27/41 дней-победителей у обоих). При старте с модели на одной неделе цепочка закрепила
долю 11% и дошла до 10/42 против 27/42. Равная доля замораживает рабочую точку действующей модели,
поэтому разбор поднимает ANOMALY, если эта доля выйдет из [0.50; 0.85]. Спека:
`docs/specs/features/ml-admission-match-1009-spec.md`.

### Здоровье моделей в утреннем отчёте (2026-10-05)

`pipeline_drift.py` с мая ответил «drift_detected» в 164 из 166 запусков (KS по выходам
моделей), ни разу не получил `ranker_proba` (в critic_dataset не логируется) и никуда не
выводился. `files/model_health.py` (флаг `MODEL_HEALTH_ENABLED`, только отчёт): AUC `ml_proba`
против её СОБСТВЕННОЙ цели (пик ≥ 2% за 5 баров) — **0.72–0.75 за 15 дней с 09-21, база
17–21%**; дрейф входных признаков по PSI, тревога только после 3 дней подряд (`btc_vs_ema50` —
индикатор режима, тревоги не даёт) — 40 из 139 дней истории, четыре эпизода смены режима
волатильности; манифест каждого ночного переобучения. Справочно: IC `ml_proba` с доходностью
следующих 10 баров **−0.14 [−0.21; −0.08]** — фильтр выбирает большие всплески, которые через
2.5 ч в среднем хуже (связано со слабым захватом движения). Спека:
`docs/specs/features/model-health-1005-spec.md`.

### Трейл от прогноза волатильности (σ̂ вместо ATR) — ОПРОВЕРГНУТО (2026-10-05)

Сначала перемерена база: NS v2 0.122 (30 дней, n=122) / 0.100 (240 дней, n=558);
покрытие 0.73–0.81, **слабый множитель — захват движения 0.22–0.25**. Гипотеза: в буфере
трейла заменить ATR прогнозом волатильности на час (HAR, обучен до 2026-03-01, ширина
выровнена). На 15m-барах σ̂ предсказывает волатильность следующего часа не лучше ATR
(R² вне выборки 0.330 против 0.328; на 4 ч 0.562 против 0.546). Replay 4 313 сделок с 03-01
(движок exit_validator): дни-ракеты −0.04 п.п. [−0.36; +0.25], все сделки −0.044 п.п.
[−0.082; −0.006], месяцы согласны 38% — не принято. Больше не проверять буферы от
σ̂/HAR/GARCH на 15m-данных. Спека: `docs/specs/features/sigma-trail-1005-spec.md`.

### correlation_guard: замена, «подтверждённый кластер», выбор для прунинга — ОПРОВЕРГНУТЫ (2026-11-26)

Повод: SEI 26.11. В 00:32 его заблокировали, потому что место в кластере минутой раньше занял ENS. В 10:01
прунинг кластера из 6 закрыл SEI на +1.89%, а сообщение о выходе написало «ATR-трейл пробит».
Предрегистрация (коммит de6ccb8), 07.07–23.11: 351 день-победитель, 2 773 заблокированных бара.
Реконструкция кластеров валидна: в 92% блоков кластер достигает лимита, в 79% совпадают имена.
- **H1, замена** (заблокированный кандидат вытесняет участника, сильнее всего ушедшего ниже входа,
  если кандидат сильнее за день): цель −0.13 / −0.92 пп, опровергнута. После прогона выяснилось, что
  replay держит позицию в 3 раза дольше бота, и каскад завышен. Но даже без каскада это максимум
  +0.78 [0.00, +1.87] за счёт **3 дней из 351**, а замена режет 3–5 позиций, которые сами были в
  днях-победителях.
- **H2, подтверждённый кластер** (пускать третьего, если все участники кластера ≥ +1%): не достаёт ни
  одного дня-победителя. В лайв-окне лимита 3 правило оставило бы 11 сделок со средним −1.40% против
  −0.77% у отброшенных. Опровергнута.
- **H3, прунинг**: без него теряется около 1 пп на каждую обрезанную позицию (на сделку −0.017
  [−0.026, −0.007]). Выбор позиции по худшему P&L ничего измеримого не меняет. Прунинг оставлен.

Ранние победители, которых блокирует гард, в момент блока выглядят как остальные кандидаты. Варианты
замены, подтверждённого кластера и выбора для прунинга на ценовом состоянии больше не проверять.

Найденные здесь дефекты:
- **ИСПРАВЛЕНО 26.11 (`forced-exit-label-1126-spec.md`, флаг `FORCED_EXIT_LABEL_ENABLED`).** Выходы по
  прунингу и ротации были подписаны «ATR-трейл пробит». Теперь `forced_exit.mark` запоминает настоящую
  причину в момент подъёма стопа. Её используют SELL-сообщение, событие `exit`, EX1 (`corr_prune` /
  `rotation`) и `incident_analyst`. `rl_bootstrap` больше не оценивает такие выходы как «цена пошла против».
- **ИСПРАВЛЕНО 26.11.** Порог `CORR_GUARD_THRESHOLD_BULL` был мёртвым: `get_bull_bear_flags` теперь
  читает `config._bull_day_active`. Значение 0.65 совпадает с тем, что реально работало, поэтому гард не
  изменился; 0.60 требует отдельного теста. У `_BEAR` источника нет: признака медвежьего дня в боте нет.
- Открыто: на входе кластер считается по прямым соседям, а в прунинге по цепочке (single-linkage).
- Вступает в силу после перезапуска бота.

Спека: `docs/specs/features/corr-guard-swap-1126-spec.md`.

### correlation_guard: лимит кластера 2 → 3 — ОТКАЧЕН на 2 (2026-11-18)

Работал 16.10–18.11, одобрен оператором после проверки компромиссов (ниже). Лимит
3 действовал и на вход, и на прунинг; прунинг в бэктесте не моделировался.
События (решения их не читают):
- `corr_cap_relaxed`: кандидат, которого заблокировал бы старый лимит;
- `corr_prune`: сработавший прунинг.

**Readout `CORR-CAP3`, итог 17.11: ROLLBACK_SUGGESTED.** 21 день, 346 сделок, из них
91 по новому лимиту. Новых дней-победителей 0 из 37. На сделку −0.117 пп
[−0.281, +0.028]. Сделки по новому лимиту в среднем −0.93% против −0.49% у
остальных. Просадка −208 против −124, худший день −51.5 против −23.4.

**Оператор откатил 18.11:** `CORR_MAX_PER_CLUSTER = 2` (вход и прунинг),
действует с перезапуска после 2026-11-22 20:49 UTC: это последнее событие `corr_cap_relaxed`, после него ни одного (проверено 2026-12-09 по `bot_events.jsonl`). Запись `rolled_back` заменяет `d-2026-10-16T133755Z-cap3`. При
лимите 2 прунинг снова закрывает слабейшую позицию в кластере из 3 и больше;
позиции в прибыли выше защиты не трогаются. Не перепроверять лимит 3 на этих
днях. Спека: `docs/specs/features/corr-cap3-live-1016-spec.md`.

### correlation_guard по критерию цели: компромисс, решает оператор (2026-10-16)

Повод: INJ 15.10. Гард заблокировал три ранних сигнала (16% / 60% / 78% движения
+32.5%), и бот вошёл на 95% движения. За период работы гарда (07.07–16.10,
293 дня-победителя) его отключение даёт:
- **+2.77…+2.95 п.п.** ранних дней-победителей (нижняя граница > +1.1) при
  измеренном p 0.79–0.85;
- средняя сделка не меняется (−0.003 п.п. [−0.089, +0.078]);
- зато появляются кластерные убыточные дни: худший день −94.8% → −113.7%,
  максимальная просадка +30% (разведочно: заранее зафиксированный тест хвоста
  смотрел не на те дни).

Дефект валидатора: `validate_gate_off` дал p = 1.0, потому что блоки
портфельного лимита идут после гарда, не имеют стадии и выпадают из выборки.
Спека: `docs/specs/features/corr-guard-goal-1016-spec.md`.

Компромиссы (заранее зафиксированный тест, `corr-guard-compromise-1016-spec.md`):
- **лимит кластера 3:** +1.08 п.п. [+0.27, +2.43], сделки не хуже, просадка
  +9.9%. Поддержан, но на грани порога 10%.
- **исключение до пересечения +2.5%:** опровергнуто. Просадка +25%: в шоковые
  дни гард блокирует как раз ранних кандидатов.

### 5m-сканирование, этап 1 — SHIFT15 проходит, NATIVE5 не определён (2026-12-09)

Срабатывают ли живые 15m-правила входа до пересечения +2.5% на большем числе
дней-победителей, если сканировать на 5m? Сырые срабатывания без гейтов; 93
монеты, 977 дней-победителей (2025-12-20 .. 2026-12-08). Бот сегодня (BASE15,
последний закрытый 15m-бар — проверено в `monitor.py`) рано входит в 50.67%.

| вариант | ранний охват | Δ п.п. [97.5%] | нагрузка | точность | вердикт |
|---|---|---|---|---|---|
| SHIFT15 (15m-бары на трёх 5m-фазах) | 61.41% | +10.75 [+8.60, +12.90] | ×1.44 | ×0.94 | на этап 2 |
| NATIVE5 (правила на 5m-барах) | 72.98% | +22.31 [+18.63, +26.10] | ×1.83 | ×0.87 | не определено (нагрузка) |

Выигрыш SHIFT15 — дни, которые базовая сетка пропускает целиком (105 против 0);
где срабатывают обе, SHIFT15 раньше лишь на 5 мин. Нагрузка сравнена точечно, а
не бутстрепом, как требовала спека — раскрыто. Поведение не меняется: этап 2
(прогон через гейты и goal validator) решает, вошёл бы бот раньше на деле.
Спека `docs/specs/features/scan-5m-detection-1119-spec.md`.

### Удержание при RSI-дивергенции на свежих данных — не подтвердилось (2026-12-09)

Правило WEAK-HOLD на сделках после 2026-10-06: дни-ракеты +0.077 п.п.
[−0.029, +0.321] (n 59), все сделки −0.069 [−0.109, −0.027] (n 987) → отвергнуто.
На днях-победителях этим выходом кончается 21% сделок, удержание даёт
+3.02% → +5.29%, но на обычных днях то же удержание стоит денег. Readout
WEAK-HOLD-SHADOW: 3 из 40 сделок за 47 дней (~580 дней до решения); не
ослабляется. Спека `docs/specs/features/weak-exits-fresh-1209-spec.md`.

### Ротация при полном портфеле — ОПРОВЕРГНУТО; порог ML-ротации устарел (2026-11-19)

Гипотеза пришла из аудита экспериментов gpt_crypto_bot
(`docs/reports/2026-11-19-gpt-bot-experiment-design-audit.md`). Аудит нашёл
там шесть повторяющихся ошибок дизайна: гейты по доле ухудшений для политик с
положительной асимметрией, фиксированные короткие горизонты, гейты на уровне
портфеля без мощности, метку, содержащую базовую линию, абсолютные пороги и
выбор варианта на тесте.

**Ротация здесь не двигает цель.** На 599 днях-победителях вытеснение
слабейшей позиции ради заблокированного лимитом кандидата выиграло **0 дней**
в обоих вариантах.
- Потолок — 2 дня: заблокированный кандидат до пересечения был только в
  3 днях-победителях. Портфельный лимит в этом боте не причина позднего входа.
- На сделках изменение нейтральное.

**ML-ротация фактически не работает.** Её порог `ROTATION_ML_PROBA_MIN = 0.62`
задан на шкале ML до 07.09, и после смены шкалы его проходят только 0–2%
заблокированных кандидатов. Конфиг не менялся. Спека:
`docs/specs/features/rotation-goal-1119-spec.md`.

### ML-гейт на модели цели — ВКЛЮЧЁН оператором 2026-12-03

Readout `ML-GOAL-SHADOW` 23.11 дал итоговый **KEEP**: ранних дней-победителей +5.25 п.п.
[+1.77, +8.81] на 67 днях, ни одного потерянного; на сделку +0.201 п.п. [−0.02, +0.452].
Там допуск подбирался по неделе задним числом. Разведочный пересчёт с причинным порогом
(прошлые 7 дней на доле старого правила) дал тот же прирост (+5.18 [+1.82, +8.97]) и на сделку
+0.201 [−0.038, +0.440] при 0.97× прежнего объёма. Но по дням объём гуляет 0.34×..3.26×:
ночное переобучение сдвигает масштаб оценок.

`files/ml_goal_gate.py`:
- ночной запуск тени пишет `files/ml_goal_gate_floor.json`;
- при `ML_GOAL_GATE_ENABLED` ML-блок пропускает, если `goal_score >= floor`;
- без оценки или без порога моложе 36 ч решает старое правило (`ml_fallback`);
- блок по цели пишется с кодом `ml_goal_gate`;
- в событиях `ml_goal_shadow` поле `live_pass` по-прежнему означает решение СТАРОГО правила,
  добавлены `goal_floor`, `gate_source`, `gate_pass`.

**Включён оператором 2026-12-03** (код readout — `readouts.readout_ml_goal_gate`, 3cbbf52).
Readout `ML-GOAL-GATE`: окно с 2026-12-04, срок 2027-01-01, роли переставлены относительно
теневого readout (старое правило — контрфактическое). Откат: False + перезапуск.
Спека: `docs/specs/features/ml-goal-gate-1202-spec.md`.

### Модель ML с меткой цели — в ТЕНИ (2026-10-12)

Следующий шаг после двух проверок ниже. `ml_goal_shadow.py` каждую ночь, после
живого переобучения, обучает модель с меткой цели. `monitor.py` оценивает ею
каждого кандидата, дошедшего до решения ML-гейта, и пишет событие
`ml_goal_shadow`: теневая оценка, живая оценка, порог, пропустил ли живой гейт.
Решения бота эту оценку не читают.

Readout `ML-GOAL-SHADOW` считается на новых, ещё не виденных днях; срок —
23.11.2026. Критерии зафиксированы заранее:
- тень пропускает ту же недельную долю кандидатов, что и живой гейт;
- KEEP — если прирост дней-победителей с входом до пересечения ≥ +0.5 п.п. и его
  нижняя граница > 0, а нижняя граница по сделке ≥ −0.10 п.п.;
- ROLLBACK — если прирост ≤ 0.

Откат: `ML_GOAL_SHADOW_ENABLED=False`. Спека:
`docs/specs/features/ml-goal-shadow-1012-spec.md`.

### Метка ML-гейта «размер движения за день» — ОПРОВЕРГНУТА; метка цели перспективна, безопасность не доказана (2026-10-12)

Повод: ICP 11.10. Гейт дал 0.023 кандидату, который затем медленно вырос на +13%.
Метка `peak5_2.0` спрашивает «+2% за 75 мин» — это вопрос о волатильности.
Проверка walk-forward по месяцам на 57 588 кандидатах бота (24.03–12.10,
454 дня-победителя), с теми же признаками и CatBoost, при одинаковых 60% пропуска:
- Метки по пику за 24 ч (≥5%, ≥10%, ≥2× обычного дневного размаха монеты) дают
  −0.2…−0.4 п.п. ранних дней-победителей. Они выбирают более крупные поздние
  движения, а не ранние входы.
- Метка самой цели (ранняя строка дня top-20) даёт **+7.05 п.п. [+3.52, +10.57]**,
  прирост во всех 6 месяцах. Но нижняя граница по сделке −0.22 ниже −0.10, поэтому
  по заранее зафиксированному правилу метка опровергнута.
- Это потолок: нижестоящие гейты не учтены.

Метки движения за 24 ч больше не проверять. Спека:
`docs/specs/features/goal-aligned-ml-label-1012-spec.md`.

Дополнительные проверки в тот же день (`ml-label-followups-1012-spec.md`):
- **Разведочно, на тех же данных.** Если считать сделки так, как их берёт бот
  (одна позиция на монету плюс кулдаун), разница по сделке у метки цели
  +0.045 п.п. [−0.076, +0.154]. Это не хуже контроля, поэтому метка заслуживает
  теневой проверки на новых данных. Вердикт выше это не отменяет.
- **Заранее зафиксированный тест, опровергнуто.** Обучение живой метки на
  кандидатах бота вместо `ml_dataset.jsonl` даёт −0.88 п.п. [−2.64, +0.66].
  Источник обучающих данных — не рычаг.

### «BTC ведёт SOL/ETH с бо́льшим движением» — ОПРОВЕРГНУТО (2026-10-03)

462 дня, 93 монеты: бета SOL/ETH к BTC 1.24–1.37 (не «в разы»); движутся в ТОМ ЖЕ
15m-баре (корреляция 0.80/0.86, опережения ~0). После часа BTC +0.5% (414 событий)
SOL уже прошёл +1.08% внутри него; за 4 ч после — рост в 55% случаев против базовых
50%; окончание тренда 55–57% против 49–50%; покупка по событию убыточна с комиссией;
дни роста BTC не меняют, какие монеты станут top-20. Больше не проверять входы/выходы
по BTC на ценовых данных. Спека: `docs/specs/features/btc-leads-alts-1003-spec.md`.

### Фильтр mode_range_quality выключен — решение оператора (2026-10-01)

`MODE_RANGE_QUALITY_GUARD_ENABLED = False` (оператор выбрал +3.43 п.п. ранних
дней-победителей ценой ~+6.6 сообщ./день с точностью 1.1%). Фильтр продолжает
считаться в тени и пишет `mode_range_shadow`; проверка MRQ-OFF (срок 16.10) сравнивает
добавленные входы с остальными. Откат: True + перезапуск. Спека:
`docs/specs/features/mrq-off-1001-spec.md`.

### Блокировки фильтров перепроверены по цели (2026-12-09)

Повод: тревога `RF_gate_evidence_stale` была критической — доказательствам 69 дней при сроке 30.
Повторный прогон `_replay_locked_gates_goal.py --write` (фильтр убран целиком, максимальный период,
решения самого бота):
- `trend_1h_chop` ПОДТВЕРЖДЁН: цель +0.78 п.п., сделки −0.868 п.п. [−2.393, +0.328] на 552 днях-победителях.
- `open_cluster_cap` ПОДТВЕРЖДЁН: цель +0.00 п.п.
- `ml_proba_zone` цель НЕ подтверждает; оператор в тот же день снял замок как заменённый `ml_goal_gate` (`released`, шага P1 больше нет): цель +5.25 п.п. (8.3% → 13.6% на 240
  днях), сделки −0.006 п.п. [−0.093, +0.081]. Это популяция СТАРОГО ML-гейта (07.09–03.12). С 03.12
  блокировку решает `ML_GOAL_GATE_ENABLED`, и `ml_zone` с 05.12 не блокирует ничего. В работе бота
  ничего не меняется. Копия до снятия: `.runtime/pipeline/do_not_touch.pre_mark_1209.json`.
- mtf и cooldown по-прежнему невоспроизводимы.

Резервная копия: `.runtime/pipeline/do_not_touch.pre_1209.json`. Спека:
`docs/specs/features/gate-locks-goal-1209-spec.md`.

### Блокировки фильтров перепроверены по цели; бюджет сообщений опровергнут (2026-10-01)

`goal_validator.validate_gate_off` (фильтр убран целиком, критерий L3): chop,
open_cluster_cap и ml_proba_zone (эпоха текущей модели, с 07.09) ПОДТВЕРЖДЕНЫ;
**mode_range_quality цель НЕ подтверждает** (+3.43 п.п. ранних дней-победителей,
сделки не хуже), но снятие даёт ~+6.6 сообщ./день с точностью 1.1% среди новых
монето-дней → перенесён в `contested`, остаётся включённым, решение оператора (P1 в
отчёте). mtf и cooldown не пишутся как блокировки — невоспроизводимы. Ранжирование с
бюджетом ОПРОВЕРГНУТО: при 3/5/10 сообщ./день точность 0.47/0.36/0.25 (против 0.11),
но ранних попаданий 0–1 из 18 — точные оценки уже содержат ответ (поздно). Спека:
`docs/specs/features/valid-proposals-1001-spec.md`.

### Утренний отчёт: убраны неверные утверждения (2026-10-01)

Одно несовпадение статуса (писали «measured», проверяли «verified») ежедневно давало
четыре ложных утверждения: «МЕТРИКА ПРЕДВАРИТЕЛЬНАЯ», ground truth на rolling-24h,
критический сигнал тревоги и шаг P0 построить метки, которые есть с 17.08. Ещё:
воронка покрытия, точность сигналов и время до сигнала считались на протекающей
`label_top20`, а подписаны как watchlist∩global-top20 → v2 на неизменных метках
(воронка 80% = покрытие North Star; точность 13.6%; время до сигнала +3.5 ч после
пересечения +2.5% — от пересечения, а не от снимков раз в ~6 ч), прежние значения —
`legacy_*`; решение без единой измеренной метрики выдавалось как «просело:
realert_rate»; разрыв обучение↔живое сравнивал выключенный бандит с живыми покупками.
Вердикт тренда — только по строкам на неизменных метках. Спека:
`docs/specs/features/report-validity-1001-spec.md`.

### Поздний вход: анатомия и вход на пересечении — ОПРОВЕРГНУТ (2026-09-30)

531 день-победитель (01.03–28.09): рано 11.3%, **поздно 55.6%**, не вошли 26.2%,
держали 7%. Поздний вход — через 3.1 ч после пересечения +2.5%, пройдено 46% хода
(у ранних — 30%); в 70% поздних дней до пересечения не сработало ни одно правило
(распознавание, не фильтры). Вход НА пересечении для монеты №1–3 дня вдвое точнее
(0.202 против 0.102 у бота) и на ~10 пунктов хода раньше, но −0.37% на сделку (все
месяцы, кроме сентября); выход режима лидера и фильтр режима (выбор на мар–июн,
оценка на июл–сен) тоже опровергнуты (три взгляда, учтены). Больше не проверять вход
на пересечении по ценовым признакам; следующий рычаг — позиционирование на
пересечении (добавлено в проверку 18.10). Спека: `docs/specs/features/late-entry-0930-spec.md`.

### Агент видит случаи и судится по цели (2026-09-29)

Раньше L2 видел только агрегаты флагов и мог предложить лишь «сдвинуть порог»,
L3 судил по пику 4 ч, а проверки живых изменений жили в тексте разовых задач.
Теперь (спека `docs/specs/features/agent-tasks-0929-spec.md`):
- `files/incident_analyst.py` — ежедневно по каждому победителю вчерашнего дня
  (неизменный top-20 в watchlist) первое место потери: бот не работал / держали /
  взяли до +2.5% / после / заблокировал фильтр / стадии журнала опроса; выход.
  LLM только группирует случаи с id. Блок «Лидеры» в утреннем сообщении. Первые
  4 дня (25–28.09): 25 дней-победителей, до +2.5% — 6 (24%), **поздно — 17
  (68%)**, блок — 1: главная потеря — поздний вход, не фильтр.
- `files/goal_validator.py` — вердикт L3 по цели (вход до +2.5% на днях-победителях
  + неухудшение сделки −0.10 п.п., максимальный период), пиковый рядом. Исправлено в
  обоих валидаторах: строки, которые фильтр не судил (заблокированы позже
  impulse_guard), считались пропущенными новым порогом — 9 из 46 для chop 22→20.
- `files/readouts.py` + `files/readout_registry.json` — E-4, X-9c, алерт лидера
  читаются ежедневно по заранее записанным критериям; аномалия — сразу.
- L2 получает `incidents_14d`, ссылается на case_ids, пишет недостижимые потери в
  `decisions/l2_gaps.jsonl`.
- `files/exit_validator.py` (задача 3): L3 для `LEADER_EXIT_*` и
  `TRAIL_MIN_BUFFER_PCT_<MODE>` на всех реальных 15m-сделках с 01.03 (4 286);
  парная разница на ракетных днях > 0 + неухудшение по всем + месяцы.
  Воспроизводит X-9c против X-7b: +0.45 п.п. [+0.22, +0.73] (спека +0.42). L2
  теперь может предлагать эти ключи.
- trend-scout (RL-воркер, каждые 4 ч) был единственным контуром, который сам правит
  `config.py`, по прокси (ret5 ≥ 0, win ≥ 40% за 4 ч); так CLONE_SIGNAL_GUARD_MAX_SIMILAR
  дошёл 4 → 23. `TREND_SCOUT_AUTO_APPLY_REQUIRES_L3`: теперь только по `accept` L3
  (валидатор цели/выхода, максимальный период); остальное — в журнал. Действует после
  перезапуска RL-воркера.
- `files/ml_promotion_gate.py` (`ML_PROMOTION_GATE_ENABLED`): ночная ML-модель заменяет
  живую, если не явно хуже по AUC, полноте и точности на живом пороге. Первый прогон:
  AUC 0.661 → 0.673, но пропуск 62% → 82% (шкала сдвинулась при фиксированном пороге
  0.15), точность 0.308 → 0.271 → оставлена прежняя. Критерий точности добавлен после
  этого прогона (сказано в спеке). Открыто: порог не калибруется под модель.
- Порог ML под модель — SHADOW (`ML_FLOOR_CALIBRATION_ENABLED = False`,
  `ML_FLOOR_TARGET_RECALL = 0.80`): walk-forward (4 среза, 5 800 строк) посылку НЕ
  подтвердил — фиксированный 0.15 держал полноту 0.80–0.86, калиброванные промахивались
  на 10–14 п.п., цель +1 день из 27. Модель несёт блок `calibration`, бот пишет
  `ml_floor_calibration` при загрузке; решает проверка ML-FLOOR-SHADOW (21.10).
- Перечитывание ML-модели без перезапуска (`ML_MODEL_HOT_RELOAD_ENABLED`, спека §8): до
  29.09 модель читалась один раз на процесс. Теперь изменённый, дописанный и полный
  `ml_signal_model.json` заменяет модель в работе (проверка раз в 60 с); событие
  `ml_model_reload`. Проверка ML-HOT-RELOAD отмечает день-блэкаут (≥ 85% из ≥ 50
  кандидатов заблокировано ML-фильтром; 20.08 — 88.6%, остальные дни с июня ≤ 79.1%).

### Критические баги (исправлены)

| Дата | Проблема | Фикс |
|------|----------|------|
| 2026-04-13 | `is_bull_day_now` использовалась до определения в monitor.py (~3125 vs ~3296) → silently crash каждого цикла, 0 сигналов overnight | Добавлено определение перед вызовом `_impulse_speed_entry_guard` |
| 2026-04-06 | 0 входов несмотря на 12 top gainers (+5-59%) — все заблокированы | См. раздел "Фильтры" ниже |

### Переобученные/перетянутые фильтры (2026-04-06)

Все фильтры были слишком жёсткими и блокировали 100% top gainers:

```python
ML_GENERAL_HARD_BLOCK_MAX = 1.01        # было 0.65 — блокировал высокую уверенность!
ML_GENERAL_HARD_BLOCK_MIN = 0.35        # было 0.55
ML_GENERAL_HARD_BLOCK_BULL_DAY_MIN = 0.28
ML_CANDIDATE_RANKER_HARD_VETO_15M_FINAL_MAX = -2.50   # было -0.75
TREND_15M_QUALITY_RSI_MAX = 72.0        # было 68.0
TREND_15M_QUALITY_RSI_MAX_BULL_DAY = 76.0
TREND_15M_QUALITY_PRICE_EDGE_MAX_PCT = 3.20            # было 2.40
TREND_15M_QUALITY_PRICE_EDGE_MAX_BULL_DAY_PCT = 4.00
```

**Правило:** Если фильтр блокирует >80% eventual top gainers — он сломан. Проверять по `bot_events.jsonl`.

### Фильтры с bull-day relaxation (2026-04-13)

```python
# trend_quality_guard — добавлено:
TREND_15M_QUALITY_DAILY_RANGE_MAX = 10.0           # обычный день
TREND_15M_QUALITY_DAILY_RANGE_MAX_BULL_DAY = 14.0  # bull day (TAO 12% был заблокирован)

# ranker hard veto 1h — добавлено TG condition:
ML_CANDIDATE_RANKER_HARD_VETO_1H_TOP_GAINER_MAX = 0.25  # вето только если И final плохой И TG prob низкий
```

### Trail-stop minimum buffer (2026-04-26)

Whipsaw-выходы на `impulse_speed` / `strong_trend` / `impulse`, когда
бандит выбирал `tight`/`very_tight` arm на волатильных монетах
(ALGOUSDT 04-22 и 04-26: ATR-trail hit на −0.4…−0.6 % за 30–50 мин,
далее цена шла вверх).

Фикс: пол на буфер trail-stop в долях от цены, применяется и при
init_trail, и при per-bar обновлении:

```
buffer = max(trail_k * ATR, min_pct(mode) * price)
trail  = price - buffer
```

```python
TRAIL_MIN_BUFFER_PCT_ENABLED = True
TRAIL_MIN_BUFFER_PCT_IMPULSE_SPEED = 0.08   # 8 % (было 1.5 %) — EX1 capture fix 2026-06-01
TRAIL_MIN_BUFFER_PCT_STRONG_TREND  = 0.015
TRAIL_MIN_BUFFER_PCT_IMPULSE       = 0.012
# trend / alignment / retest / breakout / default = 0.0
```

Откат: `TRAIL_MIN_BUFFER_PCT_ENABLED = False` + рестарт.
Хелперы в `monitor.py` ~ L1705: `_trail_min_buffer_pct`,
`_compute_trail_buffer`. Полная спецификация:
`docs/specs/features/trail-min-buffer-spec.md`.

### Decoupling signal — SHADOW (2026-05-07)

Провалидировано (365d/1h, train/holdout, без подглядывания вперёд):
монета из watchlist, которая ОДНОВРЕМЕННО высоковолатильна И оторвана от
рынка (низкая trailing-корреляция к равновзвешенной корзине), в ~2 раза
чаще даёт идиосинкразический рывок в top-gainers. Vol-controlled lift
+3.14pp (holdout, high-vol терциль); флаг строгих ракет LIFT ×1.87
holdout, recall 22%, precision ~10% (PRIORITY-сигнал, ~8 промахов на
попадание — НЕ детектор). Все гипотезы cluster lead-lag оказались
NULL/маргинальными (рынок единый) — decoupling единственный с устойчивым
на holdout NS-релевантным эффектом.

Хелпер `decoupling_signal.py` (чистый `scores_from_rets` + self-test);
считается раз в `DECOUPLING_REFRESH_MIN` мин в цикле `monitor.py` →
`config._decoupling_scores`; пишется в entry-события
(`decoupling_score/flag/corr` в `bot_events.jsonl`). SHADOW — на решения
не влияет, пока shadow-replay бандита не подтвердит прирост NS.
```python
DECOUPLING_SHADOW_ENABLED = True       # откат = False
DECOUPLING_WINDOW_BARS = 168           # ~7d на 1h
DECOUPLING_VOL_PCTILE_MIN = 0.66
DECOUPLING_CORR_MAX = 0.60
DECOUPLING_GATE_ENABLED = False        # зарезервировано; нужен shadow-replay
```
Спека/отчёты: `docs/specs/features/decoupling-signal-spec.md`,
`docs/reports/2026-05-07-decoupling-validation.md`,
`docs/reports/2026-05-07-cluster-lead-lag.md`,
`docs/reports/2026-05-07-universe-clusters.md`.

### RM-22 regime-conditional learned gating (2026-06-01)

Тезис оператора: рынок нестационарен, поэтому бесконечно подбирать
*фиксированные* пороги фильтров бессмысленно — бот должен УЧИТЬСЯ
гейтить в зависимости от режима рынка. Три шага, каждый — через бэктест:

- **Step A** (`_backtest_regime_gate.py`): forward-доход заблокированных
  кандидатов МЕНЯЕТ ЗНАК по режимным ячейкам (`bull/flat day × btc up/dn`).
  `entry_score`: bull_day/btc_dn **+0.473** (Sharpe 2.88), flat_day/btc_up
  −0.075. Премиса подтверждена.
- **Step B** (`contextual_bandit.py`): фичи `regime_bull_btc_up`,
  `regime_bull_btc_dn` (N_FEATURES 18→20) за флагом
  `BANDIT_REGIME_INTERACTION_ENABLED`. Бэктест НЕЙТРАЛЬНЫЙ (ΔAUC +0.0005)
  → **держим OFF**. `LinUCBBandit.load()` теперь dim-мигрирует сохранённые
  A/b (identity/zero pad), чтобы 2.6M прошлых апдейтов пережили рост
  размерности.
- **Step C** (DEPLOYED `= True`): при `REGIME_SOFT_GATE_ENABLED` кандидат
  ниже порога `entry_score` не hard-блокируется, а логируется как
  `entry_score_soft_pass` и проваливается на downstream entry-бандит
  (`should_enter` ~L5078), который сам решает enter/skip. Бэктест
  (`_backtest_soft_gate.py`): top-gainer coverage **17.7%→20.6% (+2.9pp)**,
  32 доп. входа avg_r5 **+0.274** / win 46.9% / Sharpe 0.90 (RELAX-all
  даёт −0.031 — soft gate селективнее). POSITIVE → деплой одобрен.
  Откат = флаг False. Врезка в `monitor.py` ~L4191.

Спецификация: `docs/specs/features/auto-improvement-loop-spec.md`
(Sprint 0, RM-22).

### Spec-first workflow (2026-04-26)

Проект перешёл на spec-first подход (вдохновлено
[ostrowsky/spec-first-bootstrap](https://github.com/ostrowsky/spec-first-bootstrap)):

- `AGENTS.md` — гайд процесса для AI-агентов.
- `docs/specs/templates/feature-spec.md` — шаблон для каждой фичи/фикса.
- `docs/specs/features/*.md` — по одной спецификации на изменение.
- `docs/specs/README.md` — индекс.

Любое нетривиальное изменение начинается с копии шаблона в
`docs/specs/features/<slug>-spec.md`, где фиксируются проблема,
scope, success metric, rollback и план верификации. В commit body
ссылка `Spec: docs/specs/features/<slug>-spec.md`.

---

## Дедупликация Telegram отчётов

Файл: `.runtime/tg_send_dedup.json`

| Отчёт | Cooldown | Ключ |
|-------|----------|------|
| RL train complete | 30 мин | `train_session` |
| Top gainer critic midday | 60 мин | `top_gainer_midday_YYYY-MM-DD` |
| Top gainer critic final | 60 мин | `top_gainer_final_YYYY-MM-DD` |

Причина: при нескольких запущенных экземплярах worker'а каждый отправлял свой отчёт независимо.

---

## Текущие блокировки (2026-04-13, исследуется)

| Монета | Причина | Статус |
|--------|---------|--------|
| COTI, RENDER | `BANDIT SKIP ucbs=[1.37, 1.18]` | Корректно — высокий RSI после уже случившегося движения |
| TAO | `trend_quality: daily_range 12.02% > 10.00%` | Исправлено (bull-day порог 14%) |
| XAI | `ranker hard veto: final -1.91 <= -1.50` | Исправлено (добавлен TG condition) |

---

## Конфигурационные флаги (важные)

```python
BANDIT_ENABLED = False                        # LinUCB gate on/off — OFF since
                                              # 2026-09-07, see CLAUDE.md section 11
ML_GENERAL_HARD_BLOCK_MAX = 1.01             # 1.01 = нет верхнего порога (снять верхний кап)
TOP_GAINER_CRITIC_ENABLED = True
RL_TRAIN_TELEGRAM_REPORTS_ENABLED = True
TOP_GAINER_CRITIC_TELEGRAM_REPORTS_ENABLED = True
TREND_15M_QUALITY_GUARD_ENABLED = True
ML_CANDIDATE_RANKER_HARD_VETO_ENABLED = True
REGIME_SOFT_GATE_ENABLED = True               # RM-22 Step C (deployed 2026-06-01)
BANDIT_REGIME_INTERACTION_ENABLED = False     # RM-22 Step B (neutral, OFF)
POLL_HEARTBEAT_ENABLED = True                 # журнал опроса монет по барам, только логирование (2026-09-25)
TREND_15M_QUALITY_ZERO_FORECAST_AS_NO_DATA = True  # прогноз 0.000 = нет данных, не блок (2026-09-25, p0-validation-0925)
LEADER_ALERT_ENABLED = True                   # инфо-алерт: монета 2 ч в топ-3 дня (бэктест 69% кончают день в топ-3, вживую 53% -> readout ROLLBACK_SUGGESTED, оператор оставил 10-21, в тексте живые цифры), не покупка (2026-09-27)
LEADER_EXIT_ENABLED = True                    # X-7b/X-9c: купленная монета в топ-5 дня при +3% -> широкий трейл 12% (с 2026-12-25), выход при потере топ-10 (2026-09-28)
COOLDOWN_PERSIST_ENABLED = True               # cooldown после выхода переживает перезапуск (.runtime/cooldowns.json) (2026-09-28)
L3_GOAL_VALIDATOR_ENABLED = True              # L3 судит по цели, а не по пику 4 ч (goal_validator.py, 2026-09-29)
INCIDENT_ANALYST_ENABLED = True               # ежедневно: где потерян каждый победитель (incident_analyst.py, 2026-09-29)
READOUTS_ENABLED = True                       # проверки живых изменений по заранее записанным критериям (readouts.py, 2026-09-29)
L3_EXIT_VALIDATOR_ENABLED = True              # L3 проверяет ключи выхода / режима лидера (exit_validator.py, 2026-09-29)
TREND_SCOUT_AUTO_APPLY_REQUIRES_L3 = True     # scout меняет конфиг только по accept L3 (2026-09-29)
TREND_SCOUT_TG_ONLY_ACTIONABLE = True         # scout пишет в Telegram только про изменения, принятые L3 (2026-10-02, scout-tg-actionable-1002-spec.md)
ML_GOAL_SHADOW_ENABLED = True                 # модель ML с меткой цели в ТЕНИ на ML-гейте, решения её не читают (2026-10-12, ml-goal-shadow-1012-spec.md)
ML_GOAL_GATE_ENABLED = True                  # ML-блок по модели цели на её ночном 7-дневном пороге; ВКЛ с 2026-12-03 (оператор), readout ML-GOAL-GATE к 2027-01-01 (ml-goal-gate-1202-spec.md)
ML_PROMOTION_GATE_ENABLED = True              # ночная ML-модель заменяет живую, если не явно хуже (ml_promotion_gate.py, 2026-09-29)
ML_FLOOR_CALIBRATION_ENABLED = False          # порог ML под модель: SHADOW до проверки ML-FLOOR-SHADOW (2026-09-29)
ML_MODEL_HOT_RELOAD_ENABLED = True            # переобученная ML-модель подхватывается без перезапуска (2026-09-29)
MODE_RANGE_QUALITY_GUARD_ENABLED = False      # выключен оператором 2026-10-01; тень пишется (mrq-off-1001-spec.md)
MODEL_HEALTH_ENABLED = True                   # здоровье моделей в утреннем отчёте: AUC против своей цели, PSI входов, манифесты (2026-10-05, model-health-1005-spec.md)
ML_PROMOTION_MATCHED_ADMISSION_ENABLED = False  # SHADOW: промоушен ML-модели и живой порог на доле пропуска действующей модели (2026-10-09, ml-admission-match-1009-spec.md)
RSI_DIV_HOLD_SHADOW_ENABLED = True            # SHADOW: событие weak_exit_shadow при RSI-дивергенции 15m с прибылью ≥ +0.5% (readout WEAK-HOLD-SHADOW 11-30, weak-exit-shadow-1020-spec.md)
TREND_ALL_COINS_ENABLED = True                # сигналы трендов по всем монетам Binance spot; вне 93 только при обороте от 1 млн USDT в сутки (2026-12-28, all-spot-coins-1228-spec.md)
LABELS_COINS_ONLY_ENABLED = True              # лидеры дня только среди монет, без токенов акций и стейблкоинов (02.01.2027, leader-labels-coins-only-0102-spec.md)
CRASH_ALERT_ENABLED = True                    # пробное сообщение, когда половина вотчлиста упала на 10% за 4 ч, итог через 24 ч; не покупка (2026-12-27, crash-alert-1227-spec.md)
FORCED_EXIT_LABEL_ENABLED = True              # выходы по прунингу и ротации подписаны настоящей причиной, а не «ATR-трейл пробит» (2026-11-26, forced-exit-label-1126-spec.md)
```

---

## Watchlist

**С 28.12.2026 бот следит за всеми монетами Binance spot** (решение оператора): полный список ведёт `files/universe.py` (`.runtime/universe/coins.json`), по нему работают сигналы трендов и меню.
Основа — 93 монеты в `files/watchlist.json`: на них измеряются обычные правила, модели и метрики; вручную этот список не расширяется.

**Область правила (решение оператора №2, 2026-10-14):** запрет на расширение относится только к вотчлисту СИГНАЛЬНОГО бота. Демо-трейдер
(`trader/`) торгует ВСЕ пары, доступные для торговли на споте Binance. Его универсум — `trader/runtime/trading/universe.json`
(`trader/trading_universe.py`), а не `files/watchlist.json`. Вотчлист сигнального бота остаётся 93 монеты, это решение его не меняет.

**Ещё девять делистнутых пар удалены 2026-10-01** (BAKE, SNT, MKR, LRC, MDT, OXT,
TRU, TON, PYR — статус BREAK, мертвы 45–533 дней; бэкап
`files/watchlist.pre_dead_cleanup_1001.json`), стало 93; `DEFAULT_WATCHLIST` очищен от
них и от RNDR/EOS/ACA. `files/watchlist_liveness.py` ежедневно проверяет живость и
ставит шаг P1 в утренний отчёт. Спека: `docs/specs/features/watchlist-dead-1001-spec.md`.

**Делистнутые записи удалены 2026-08-19** (`RNDRUSDT`, `EOSUSDT`, `ACAUSDT`; бэкап `files/watchlist.pre_phantom_cleanup.json`), стало 102. Это не исключение из правила: правило запрещает **расширять**, а эти три не печатали свечу с 2024-07, 2025-05 и 2026-02. `RNDR` переименован в `RENDER`, в списке лежали обе половины.

Они не были безобидными: `/api/v3/ticker/24hr` **продолжает отвечать по делистнутым парам** с ненулевым объёмом, поэтому снимок строил по ним полные строки признаков — у `EOSUSDT` `tg_return_since_open = 6.79` при последней свече в мае 2025, и ранний список ставил его **первым**. Три пика из десяти были фантомами. `phantom_filter.is_live()` страхует от следующего переименования: живость определяется по неизменяемому хранилищу меток, которое строится из klines и тикером не подделывается. Фильтр падает ОТКРЫТО — если устаревшими выглядят больше 25% универсума, это сломанное хранилище, а не мёртвый рынок.

---

## Заметки для разработки

- **Не трогать** `D:\Projects\gpt_crypto_bot\` — отдельный бот
- Рабочая директория кода — `files\`, все импорты относительно неё
- Bot token хранится в `.runtime\bot_bg_runner.cmd` (runtime-generated)
- При тестировании скриптов из Python запускать из `files\`, не из корня
- Unicode в логах — cp1251 на Windows, использовать ASCII-only в `.bat`

## Truth rule 13 — never assert without proof

13. **Never assert without proof — verify, then speak.** A claim about what
    is running, what a flag does, or why something behaves as it does is not
    knowledge until it has been checked against the system itself. Three
    failures on 2026-08-20 alone: "the version banner is just stale git
    metadata" (asserted twice before checking process start time against file
    mtime — it was stale, but only proving it made the answer worth anything),
    "segment routing is now off" (the flag was set in a function the live path
    never reaches; the live median proba had not moved), and a top-40 ranking
    computed on the futures universe and presented as the operator's spot
    screen. The cost of checking is a single command; the cost of not checking
    is a wrong diagnosis acted on. If a check is impossible, say the claim is
    unverified rather than stating it flat.
