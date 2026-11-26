# stop_bot_bg.ps1 stops the bot only (2026-11-26)

- **Slug:** `stop-bot-scope-1126`
- **Status:** fix, operator-approved in chat 2026-11-26 ("Yes, fix it").
- **Truth harness:** TH-07, TH-12, TH-13
- **Tests:** `files/test_stop_bot_scope_1126.py` (written before the change).

## Defect

`stop_bot_bg.ps1` killed the PIDs in `.runtime/bot_bg.json`, then **every** process whose path is
`pyembed\python.exe`. The same interpreter runs the trader's scheduled tasks
(`trader/run_executor.cmd`, `run_shadow.cmd` with FC-DEMO, `run_wide_scan.cmd`, `run_recorder.cmd`,
`run_announcements.cmd`, `run_daily.cmd`), the RL worker, the daily pipeline and any backtest. A
restart through `restart_bot.bat` or `restart_full_stack.bat` could therefore kill FC-DEMO in the
middle of a two-leg demo order and leave the legs unbalanced. It could also kill the executor while
it manages exits, or abort a running pipeline step.

Two smaller defects in the same lines:
- the PIDs from the pid file were killed blindly, so after a reboot a reused PID could belong to any
  process;
- the stop path ignored a bot started by hand as `pyembed\python.exe bot.py` from `files\`, because
  the `Path` filter was the only one.

## Fix

A process is stopped only if:
- its executable is this project's `pyembed\python.exe`;
- its command line runs `bot.py` as the script, by its full path `files\bot.py` or as a relative
  `bot.py`;
- its command line does not mention `gpt_crypto_bot` (CLAUDE.md: never touch that bot).

The pattern is `$BotCmdPattern` and the exclusion is `$ExcludePattern`, both at the top of the
script. A wrapper PID from the pid file is stopped only if it is a `cmd.exe` running
`bot_bg_runner.cmd`. A `python_pid` from the pid file is stopped only if it passes the rule above.

Everything else is left running. The RL worker keeps its own stop path: `stop_rl_headless.bat`, which
both restart scripts call, and `start_rl_worker_bg.ps1`, which stops a running worker by its command
line before it starts a new one.

The script prints the stopped PIDs and, separately, the pyembed processes it left running (PID and
script name only), so a caller can see what survived.

**Rollback:** `git revert` of this change.

## Not changed

`start_bot_bg.ps1` already stops only processes whose command line contains `files\bot.py`. A
restart through `start_bot_detached.ps1` was safe before and is still safe.

`stop_rl_headless.bat` still kills its pid-file PIDs without a command-line check. A stale PID there
is the same class of defect. It is left for its own change.

## Tests (before the change)

Static, on the script text, since a test must not enumerate or stop processes:
- there is no blanket `Where-Object { $_.Path -eq $python }` stop;
- every `Stop-Process` is guarded by the bot rule or by the wrapper rule;
- `$BotCmdPattern` and `$ExcludePattern`, read from the file and applied with Python `re`
  (case-insensitive; the same syntax in .NET), give:
  - match: the runner's command line; `python.exe bot.py`; `python.exe "D:\...\files\bot.py"`;
  - no match: `rl_headless_worker.py`, `trader\executor.py`, `trader\fc_demo.py`, `test_bot.py`,
    `bot_status.py`, `pipeline_run.py`;
  - excluded: a `gpt_crypto_bot\...\bot.py` command line;
- the docs (CLAUDE.md §6, PROJECT_CONTEXT.md) describe the new scope.
