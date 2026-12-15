param(
    [ValidateSet("remote-mimo", "local-ninfer", "custom-openai", "dry-run")]
    [string]$Provider = "local-ninfer",
    [string]$Model = "",
    [switch]$Once,
    [switch]$EnableDino
)

$ServiceDir = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = $ServiceDir

$argsList = @("-m", "flywheel", "annotate", "--provider", $Provider)
if ($Model) { $argsList += @("--model", $Model) }
if ($Once) { $argsList += "--once" }
if ($EnableDino) { $argsList += "--enable-dino" }

Write-Host "Starting AIRI Game Data Annotator (Provider=$Provider)..."
python @argsList
