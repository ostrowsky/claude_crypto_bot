# Autostart of the bot after a reboot (2026-12-26)

Operator-approved 2026-12-26. Truth-harness IDs: TH-05, TH-12, TH-13.

## Problem
The PC rebooted at 05:03 local on 2026-12-26. Scheduled tasks came back with the logon at 05:07; the bot and the RL worker
did not, because nothing starts them. No bot events from 03:54:40 to 09:35:58 UTC (5 h 41 min), until the operator ran
`restart_bot.bat`. Four open positions were closed only then.

## Requirements
- **R1.** After a logon, `CryptoBot_BotAutostart` runs `autostart_bot.ps1`, which starts `bot.py` and `rl_headless_worker.py`
  of THIS checkout if they are not running.
- **R2.** A component that already runs is left alone: no restart, no kill. A manual stop is respected: there is no periodic
  watchdog, only the logon trigger.
- **R3.** Processes are matched by this repo's root in the command line. `gpt_crypto_bot` never counts as ours and is never
  touched.
- **R4.** The script waits for the network (TCP to `api.telegram.org:443`, up to 10 min), then checks the processes again, so
  a manual start in between wins.
- **R5.** PID files from before the reboot are removed before a start: their numbers may now belong to other programs.
- **R6.** Both are started through the WMI service (`start_bot_detached.ps1`, `start_rl_worker_bg.ps1`), so they do not inherit the
  task's priority or lifetime. Up to 3 attempts, each checked by the live process.
- **R7.** The token never appears on a command line or in the log. Log: `.runtime/autostart.log`. The previous
  `bot_stderr.log` is kept as `.runtime/bot_stderr.before_autostart.log`.
- **R8.** `-DryRun` prints the plan and changes nothing.

## Limits
- It needs a Windows logon, like the other CryptoBot tasks. At the lock screen before the first logon nothing runs.
- It does not restart a bot that crashed without a reboot.

## Rollback
Disable or delete the task `CryptoBot_BotAutostart`. No trading behaviour changes; maximum-period backtest: not applicable.

Tests: `files/test_autostart_1226.py`.
