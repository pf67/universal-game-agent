param(
    [string]$Games = ""
)

$ServiceDir = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = $ServiceDir

$argsList = @("-m", "flywheel", "record")
if ($Games) {
    $argsList += @("--games", $Games)
}

Write-Host "Starting non-intrusive Windows whitelist game recorder (Ctrl+C to stop)..."
python @argsList
