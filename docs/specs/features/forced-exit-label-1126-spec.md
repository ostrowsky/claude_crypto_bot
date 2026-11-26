# Forced exits carry their real reason; the bull-day guard threshold is wired (2026-11-26)

- **Slug:** `forced-exit-label-1126`
- **Status:** fix, operator-approved in chat 2026-11-26 ("Yes, fix both"). No trading decision changes.
- **Parent:** [`corr-guard-swap-1126`](corr-guard-swap-1126-spec.md), section "Open defects" 1 and 2.
- **Truth harness:** TH-05, TH-07, TH-12, TH-13
- **Flag:** `FORCED_EXIT_LABEL_ENABLED = True`. Rollback: False (the old "ATR-трейл пробит" text) + restart.
- **Tests:** `files/test_forced_exit_label_1126.py` (written before the code).

## Defect 1 — forced exits are reported as ATR-trail exits

Both the correlation_guard prune (`monitor.py`, periodic block) and the ML rotation
(`rotation.evict_position`) close a position by raising `trail_stop` to `price × 1.001`; the next poll
exits through the ordinary ATR-trail branch. The Telegram SELL says "ATR-трейлинг пробит", the `exit`
event and `critic_dataset` say "ATR-трейл пробит". Verified on SEIUSDT 2026-11-26 10:03 (stop 0.0356756 =
0.03564 × 1.001, `corr_prune` logged at 10:01:54).

Who reads that text, and what the fix changes for each:

| reader | today | after the fix |
|---|---|---|
| Telegram SELL message | "ATR-трейлинг пробит" | the real reason (prune / rotation) |
| `_backtest_ex1_realized_potential.py` (EX1) | `atr_trail` | new classes `corr_prune`, `rotation` |
| `incident_analyst.exit_class` | "ATR trail" | "corr prune" / "portfolio rotation" |
| `rl_bootstrap` exit heuristic | −0.1 ("price moved against") | 0.0 (no rule matches) — the price did not move against the position |
| `offline_rl` terminal action | EXIT | EXIT (unchanged: both branches give EXIT) |
| `_cooldown_bars_after_exit` | reads only WEAK reasons | unchanged |

**Fix.**
- `OpenPosition` gets `forced_exit_kind`, `forced_exit_stop`, `forced_exit_detail`, persisted in
  `positions.json`.
- `files/forced_exit.py`:
  - `mark(pos, kind, detail)` records the kind (`corr_prune` / `rotation`), the forced stop and the
    detail. The prune block and the rotation call it right after raising the stop.
  - `exit_texts(pos)` returns (Telegram reason, log reason) when the flag is on, a kind is set, and
    `trail_stop` is still the forced stop (not ratcheted above it). Otherwise it returns None and the
    ATR text stays. If the price rose and the trail later moved above the forced stop, a later exit is a
    real trail exit.
- The texts never contain "atr", "трейл" or "trail", so no reader keyed on those words can take them
  for a trail exit.
- The Telegram text is Markdown-safe (added while coding): the bot sends with legacy Markdown and has no
  plain-text fallback, so an underscore outside a code span (`correlation_guard`, `corr_cluster_prune`)
  would make Telegram reject the SELL message. The detail goes inside backticks, backticks are removed
  from it, and the prefixes carry no underscores.

## Defect 2 — `CORR_GUARD_THRESHOLD_BULL` / `_BEAR` never apply

`correlation_guard.get_bull_bear_flags` reads `state.bull_day` / `state.bear_day`. Nothing sets them: the
bot keeps the bull flag in `config._bull_day_active`, and it has no bear-day flag at all. So the live
threshold has always been `CORR_GUARD_THRESHOLD` = 0.65, while config claimed 0.60 on bull days.

**Fix, without changing the live guard.**
- `get_bull_bear_flags` reads `config._bull_day_active` (state keys kept as a fallback).
- `CORR_GUARD_THRESHOLD_BULL` = **0.65**: the value that has actually been in force. Setting it to
  0.60 would make the guard stricter on bull days — an untested behaviour change that cuts more early
  candidates. Any other value needs a pre-registered test first.
- `CORR_GUARD_THRESHOLD_BEAR` stays, documented as having no source (no bear-day signal exists).

## Safety (TH-06 / TH-07)

- **Maximum-period backtest: not applicable.** No entry, exit, stop or cooldown decision changes: the
  prune and the rotation raise the stop exactly as before, and the guard threshold on every day stays
  0.65 (it was 0.65 on every day before, because the bull value never applied). What changes is the
  text of forced exits and the classes built from it. The maximum-period evidence for the prune itself
  is in `corr-guard-swap-1126` (H3: prune kept). Checked against HEAD modules: the existing suites
  fail on exactly the same tests before and after the change.
- **Shadow: not applicable.** The change is the label; a shadow would log the same text.
- **Rollback:** `FORCED_EXIT_LABEL_ENABLED = False` + restart restores the old text; the bull flag
  wiring has no effect while `CORR_GUARD_THRESHOLD_BULL` equals `CORR_GUARD_THRESHOLD`.
- **Learning loop (§0):** better. EX1 and `rl_bootstrap` stop treating forced exits as trail exits.
  `offline_rl` gives EXIT for both, so the terminal action is unchanged.

## Tests (before the code)

- `forced_exit.mark` / `exit_texts`: prune and rotation texts; None when the flag is off, when no kind
  is set, and when the trail ratcheted above the forced stop; the texts contain no trail words.
- `OpenPosition` round-trips the three fields through `_pos_to_dict` / `_pos_from_dict` (source check).
- `monitor.py` calls `forced_exit.exit_texts` in the ATR-exit branch, `mark(..., "corr_prune", ...)` in
  the prune block and `mark(..., "rotation", ...)` after `evict_position` (source checks).
- EX1 classifies the new texts as `corr_prune` / `rotation` and the old ATR text as `atr_trail`;
  `incident_analyst.exit_class` gives "corr prune" / "portfolio rotation".
- `get_bull_bear_flags({})` follows `config._bull_day_active`; config.py sets BULL = 0.65 =
  `CORR_GUARD_THRESHOLD` (read from the file, since other tests patch config at import).

## Live check after the restart

The first `corr_prune` or rotation eviction must be followed by an `exit` event whose reason starts
with "corr_guard prune" / "portfolio rotation", and its SELL message must show the same. Until the bot
is restarted, the old text continues.

**Result: PASS (2026-11-26).** Bot restarted 17:18:19 UTC (after the code files' mtime 12:57–12:58 UTC).
- CELRUSDT: `corr_prune` at 17:18:52 (cluster 0 size 4->2, P&L −2.1%).
- `exit` at 17:19:59 with reason "corr_guard prune: corr_cluster_prune: cluster 0 size 4->2, …".
- The operator received the Telegram SELL "Причина: Кластерный прунинг (гард корреляций): …
  (стоп 0.0019009)". The Markdown rendered and the message was not dropped.
- `positions.json` was rewritten with the `forced_exit_*` fields on all 4 open positions.
