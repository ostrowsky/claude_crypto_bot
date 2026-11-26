# Stop the signal bot ONLY (docs/specs/features/stop-bot-scope-1126-spec.md).
#
# Until 2026-11-26 this stopped EVERY pyembed\python.exe process: the trader's scheduled tasks
# (executor, FC-DEMO inside run_shadow.cmd, wide scan, recorder, announcements), the RL worker,
# the daily pipeline. A restart could cut FC-DEMO in the middle of a two-leg demo order.
# Now a process is stopped only if it is this project's python running bot.py (never anything
# of gpt_crypto_bot), or the cmd.exe wrapper running bot_bg_runner.cmd. PIDs from the pid file
# are checked the same way, so a PID reused after a reboot is never hit.
# The RL worker has its own path: stop_rl_headless.bat / start_rl_worker_bg.ps1.
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $root "pyembed\python.exe"
$runtimeDir = Join-Path $root ".runtime"
$pidFile = Join-Path $runtimeDir "bot_bg.json"

# bot.py as the script argument: full path (files\bot.py) or relative (python.exe bot.py)
$BotCmdPattern = '(^|[\s"\\/])bot\.py(?=["\s]|$)'
$ExcludePattern = 'gpt_crypto_bot'

$script:stopped = @()
$procs = @{}
try {
    Get-CimInstance Win32_Process -ErrorAction Stop | ForEach-Object { $procs[[int]$_.ProcessId] = $_ }
} catch {
    Write-Warning "stop_bot_bg: cannot list processes ($_); nothing stopped"
    exit 2
}

function Test-IsBot($p) {
    if (-not $p) { return $false }
    $cmd = [string]$p.CommandLine
    return ($p.ExecutablePath -eq $python) -and ($cmd -match $BotCmdPattern) -and -not ($cmd -match $ExcludePattern)
}

function Stop-IfBot($id) {
    if (-not $id) { return }
    $id = [int]$id
    if (Test-IsBot $procs[$id]) {
        Stop-Process -Id $id -Force -ErrorAction SilentlyContinue
        $script:stopped += $id
    }
}

function Stop-IfWrapper($id) {
    if (-not $id) { return }
    $id = [int]$id
    $p = $procs[$id]
    if ($p -and $p.Name -eq 'cmd.exe' -and ([string]$p.CommandLine -match 'bot_bg_runner\.cmd') -and -not ([string]$p.CommandLine -match $ExcludePattern)) {
        Stop-Process -Id $id -Force -ErrorAction SilentlyContinue
        $script:stopped += $id
    }
}

if (Test-Path $pidFile) {
    try {
        $state = Get-Content $pidFile -Raw | ConvertFrom-Json
        Stop-IfWrapper $state.wrapper_pid
        Stop-IfBot $state.python_pid
    } catch {
    }
    Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
}

# any other bot instance (e.g. started by hand from files\)
foreach ($p in @($procs.Values)) {
    if (Test-IsBot $p) { Stop-IfBot $p.ProcessId }
}

# what this script deliberately left running: PID and script name only (no command lines)
$left = @($procs.Values |
    Where-Object { $_.ExecutablePath -eq $python -and -not ($script:stopped -contains [int]$_.ProcessId) } |
    ForEach-Object {
        $m = [regex]::Match([string]$_.CommandLine, '[\w.-]+\.py')
        "{0} {1}" -f $_.ProcessId, $(if ($m.Success) { $m.Value } else { '?' })
    })

[pscustomobject]@{
    StoppedPids = @($script:stopped | Sort-Object -Unique)
    LeftRunning = $left
} | Format-List
