# Two acceptance levels (2026-12-25, operator: «Yes, use 80%»)

- **Trial signal — 80%.** A signal that is only logged or sent with the mark "trial", at most 2 a day. It passes when, on data not used to choose it, (1) the advantage over its control is above
  zero in at least 80% of the bootstrap draws, for what it claims to do, and (2) the mean trade after costs is above zero. An end date and an off-switch are fixed before it starts.
- **Money, live gates and exits of the bot — unchanged** (95% intervals, corrected for the number of looks).
- 80% means that one useless rule in five passes by chance. So a trial pass is a reason to record it forward, never proof, and the number of tried rules is stated beside it.
- Tests that are finished or running keep the criteria they were registered with. Nothing is re-judged afterwards.
- Why: with an effect of the size seen on BTC (+0.58 pp, standard error 0.66) a 97.5% level finds it in 14% of cases, 80% in 51%. TH-01, TH-08, TH-10, TH-12.
- **Added 2026-12-25 after the trend picker, for tests registered from now on:** a trial signal must also have a larger money advantage than the same pipeline on at least four of five shuffled histories (80%). The
  picker passed the bootstrap at 88% and lost to three of five shuffled histories.

- **Correction 2026-12-26 (`shuffle-defect-1226-spec.md`):** "shuffled histories" now means the fair history of `trader/fair_game.py`. Bars permuted one by one were themselves predictable and made the test too strict for models that rank coins.

**Amended 2026-12-27 (operator: «не больше двух входов в день - не строгое требование. сигналов может быть больше приоритет - их качество»).** The limit of 2 signals a day is no longer a condition for new tests. Quality decides: every signal is counted, signals of one bar are one event, volume is reported beside it. Finished tests are not re-judged.
