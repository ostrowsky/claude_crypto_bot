@echo off
REM Demo TRADER (separate app, trader/) -- P6 forward journal, every 30 minutes; works once per closed 4h bar.
REM p6-new-data-1218-spec.md section 5. Public GET only, no key, no order. Task CryptoBot_TraderP6Journal,
REM limit 25 min, IgnoreNew. Rollback: trader_config.P6_JOURNAL_ENABLED = False.

setlocal
set ROOT=D:\Projects\claude_crypto_bot
set PY=%ROOT%\pyembed\python.exe
set LOG=%ROOT%\trader\runtime\p6_journal\p6_journal.log

cd /d "%ROOT%\trader"
if not exist "%ROOT%\trader\runtime\p6_journal" mkdir "%ROOT%\trader\runtime\p6_journal"
echo ==== %DATE% %TIME% ==== >> "%LOG%"
"%PY%" p6_journal.py step >> "%LOG%" 2>&1
if errorlevel 1 (
    echo P6 JOURNAL STEP FAILED with errorlevel %errorlevel% >> "%LOG%"
    endlocal
    exit /b 1
)
endlocal
exit /b 0
