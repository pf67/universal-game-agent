[CmdletBinding()]
param(
    [string]$RuntimeRoot = $env:UGA_RUNTIME_ROOT,
    [string]$WalRoot = $env:UGA_WAL_ROOT
)
. "$PSScriptRoot\common.ps1"

$paths = Get-OpsPaths $RuntimeRoot $WalRoot
$state = Get-OpsState $paths (Read-Handoff $paths)
$state | ConvertTo-Json -Depth 4
if (!$state.ready) { exit 1 }
