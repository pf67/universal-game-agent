param(
    [ValidateSet("check-gpu", "bench-lumine2", "bench-qwen4", "bench-qwen4-base", "bench-airi-qwen4", "compare")]
    [string]$Action = "check-gpu",
    [string]$Scenarios = "",
    [string]$RunId = "",
    [int]$MaxSteps = 0,
    [string]$Model = "",
    [string[]]$Runs = @(),
    [string]$Out = ""
)

$ErrorActionPreference = "Stop"
$ServiceDir = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = $ServiceDir

function Get-ListeningPort([int]$Port) {
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    return $null -ne $conn
}

function Show-GpuStatus {
    $gpuRaw = & nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv,noheader 2>$null
    $p8000 = Get-ListeningPort 8000
    $p18080 = Get-ListeningPort 18080
    Write-Host "GPU: $gpuRaw"
    Write-Host "Port 8000  (Lumine 2 SASH): $(if ($p8000) { 'LISTENING' } else { 'STOPPED' })"
    Write-Host "Port 18080 (Qwen4 Basalt):  $(if ($p18080) { 'LISTENING' } else { 'STOPPED' })"
    return @{ Port8000 = $p8000; Port18080 = $p18080 }
}

$status = Show-GpuStatus

if ($Action -eq "check-gpu") {
    exit 0
}

if ($Action -eq "compare") {
    if (-not $Runs -or $Runs.Count -lt 1) {
        throw "Pass at least one benchmark directory to -Runs, e.g. -Runs dir1,dir2"
    }
    $cmd = @("-m", "flywheel", "compare-pokemon", "--runs") + $Runs
    if ($Out) { $cmd += @("--out", $Out) }
    python @cmd
    exit $LASTEXITCODE
}

if ($Action -eq "bench-lumine2") {
    if ($status.Port18080) {
        throw "Port 18080 (Qwen4) is active. Stop Qwen4/Basalt first to avoid 24GB VRAM collision, then start Lumine 2: G:\AI\Lumine2\start-lumine2-server.ps1 -MaxLen 32768"
    }
    if (-not $status.Port8000) {
        throw "Port 8000 (Lumine 2) is not listening. Start it first: G:\AI\Lumine2\start-lumine2-server.ps1 -MaxLen 32768"
    }
    $arm = "lumine2"
}
else {
    if ($status.Port8000) {
        throw "Port 8000 (Lumine 2) is active. Stop Lumine 2 first to free VRAM, then start Basalt Qwen4 on port 18080."
    }
    if (-not $status.Port18080) {
        throw "Port 18080 (Qwen4 Basalt) is not listening. Launch Qwen4-35B-A3B-AIRI-NVFP4.basalt (or base Qwen4) on 18080 first."
    }
    $arm = switch ($Action) {
        "bench-qwen4"      { "qwen4-finetuned" }
        "bench-airi-qwen4" { "airi-qwen4-base" }
        default            { "qwen4-base" }
    }
}

$argsList = @("-m", "flywheel", "bench-pokemon", "--arm", $arm)
if ($Scenarios) { $argsList += @("--scenarios", $Scenarios) }
if ($RunId) { $argsList += @("--run-id", $RunId) }
if ($MaxSteps -gt 0) { $argsList += @("--max-steps", $MaxSteps.ToString()) }
if ($Model) { $argsList += @("--model", $Model) }

python @argsList
exit $LASTEXITCODE
