# Start the bot and the RL worker after a reboot (task CryptoBot_BotAutostart, trigger: logon).
# Spec: docs/specs/features/bot-autostart-1226-spec.md. Log: .runtime\autostart.log
# Starts only what is not running; never stops anything; never touches gpt_crypto_bot.
param([switch]$DryRun, [switch]$LibOnly)

function Get-AutostartPlan {
    param([object[]]$Processes, [string]$Root)
    $out = @()
    foreach ($c in @(@("bot", "bot.py"), @("rl_worker", "rl_headless_worker.py"))) {
        $pat = [regex]::Escape((Join-Path $Root "files")) + '[\\/]' + [regex]::Escape($c[1])
        $alive = @($Processes | Where-Object { $_ -and $_.Name -eq "python.exe" -and [string]$_.CommandLine -match $pat })
        if ($alive.Count -eq 0) { $out += $c[0] }
    }
    return $out
}

function Wait-Network {
    param([int]$Seconds)
    $end = (Get-Date).AddSeconds($Seconds)
    while ($true) {
        $tcp = New-Object System.Net.Sockets.TcpClient
        try { if ($tcp.ConnectAsync("api.telegram.org", 443).Wait(5000)) { return $true } } catch { } finally { $tcp.Close() }
        if ((Get-Date) -ge $end) { return $false }
        Start-Sleep -Seconds 10
    }
}

if ($LibOnly) { return }

$root = $PSScriptRoot
$rt = Join-Path $root ".runtime"
$log = Join-Path $rt "autostart.log"
$scripts = @{ bot = "start_bot_detached.ps1"; rl_worker = "start_rl_worker_bg.ps1" }
$pidFiles = @{ bot = "bot_bg.json"; rl_worker = "rl_worker_bg.json" }

function Get-Plan {
    # A failed process query must not read as "nothing is running".
    $p = @(Get-CimInstance Win32_Process -ErrorAction Stop | Select-Object ProcessId, Name, CommandLine)
    return @(Get-AutostartPlan -Processes $p -Root $root)
}
function Log([string]$m) { Add-Content -Path $log -Encoding UTF8 -Value "$(Get-Date -Format o) $m" }

if ($DryRun) { "plan: " + $(if ($x = Get-Plan) { $x -join ", " } else { "nothing to start" }); exit 0 }

try {
    $boot = (Get-CimInstance Win32_OperatingSystem).LastBootUpTime
    Log "autostart: boot $($boot.ToString('o'))"
    if (-not (Get-Plan)) { Log "everything is already running"; exit 0 }
    Log "network: $(Wait-Network -Seconds 600)"
    for ($i = 1; $i -le 3; $i++) {
        $plan = Get-Plan
        if (-not $plan) { break }
        foreach ($c in $plan) {
            # PIDs written before the reboot may belong to other programs now.
            Remove-Item (Join-Path $rt $pidFiles[$c]) -Force -ErrorAction SilentlyContinue
            if ($c -eq "bot" -and $i -eq 1) {
                Copy-Item (Join-Path $root "bot_stderr.log") (Join-Path $rt "bot_stderr.before_autostart.log") -Force -ErrorAction SilentlyContinue
            }
            $cl = "powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$(Join-Path $root $scripts[$c])`""
            $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cl; CurrentDirectory = $root }
            Log "attempt ${i}: $c launched, rc=$($r.ReturnValue)"
        }
        Start-Sleep -Seconds 90
    }
    $left = Get-Plan
    if ($left) { Log "FAILED: not running: $($left -join ', ')"; exit 1 }
    Log "OK: bot and RL worker are running"
} catch {
    Log "ERROR $_"
    exit 1
}
