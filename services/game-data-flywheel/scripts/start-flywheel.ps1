param(
    [ValidateSet("remote-mimo", "local-ninfer", "custom-openai", "dry-run")]
    [string]$Provider = "remote-mimo",
    [switch]$EnableRecorder,
    [switch]$EnableDino,
    [int]$ScanInterval = 60
)

$ServiceDir = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = $ServiceDir

$argsList = @(
    "-m", "flywheel", "daemon",
    "--provider", $Provider,
    "--scan-interval", $ScanInterval.ToString()
)
if ($EnableRecorder) { $argsList += "--enable-recorder" }
if ($EnableDino) { $argsList += "--enable-dino" }

Write-Host "Starting AIRI Game Data Flywheel Daemon (Provider=$Provider, Recorder=$EnableRecorder)..."
Write-Host "Status API: http://127.0.0.1:18095/status"
python @argsList
