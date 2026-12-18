@echo off
REM Demo TRADER (separate app, trader/) -- positions of public leaders, every 15 minutes; works once per UTC hour.
REM leader-positions-lp-1218-spec.md. Public data only, no key, no order. Task CryptoBot_TraderLeaderPositions,
REM limit 10 min, IgnoreNew. Rollback: trader_config.LEADER_POSITIONS_ENABLED = False.

setlocal
set ROOT=D:\Projects\claude_crypto_bot
set PY=%ROOT%\pyembed\python.exe
set LOG=%ROOT%\trader\runtime\leader_positions\leader_positions.log

cd /d "%ROOT%\trader"
if not exist "%ROOT%\trader\runtime\leader_positions" mkdir "%ROOT%\trader\runtime\leader_positions"
echo ==== %DATE% %TIME% ==== >> "%LOG%"
"%PY%" leader_positions.py step >> "%LOG%" 2>&1
if errorlevel 1 (
    echo LEADER POSITIONS STEP FAILED with errorlevel %errorlevel% >> "%LOG%"
    endlocal
    exit /b 1
)
endlocal
exit /b 0
