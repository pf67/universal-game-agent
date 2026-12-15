[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('Astra','Gemini')][string]$Owner,
    [long]$ExpectedEpoch,
    [string]$RuntimeRoot = $env:UGA_RUNTIME_ROOT,
    [string]$WalRoot = $env:UGA_WAL_ROOT
)
. "$PSScriptRoot\common.ps1"

$paths = Get-OpsPaths $RuntimeRoot $WalRoot
$lock = Enter-OpsLock $paths
try {
    $handoff = Read-Handoff $paths
    $state = Get-OpsState $paths $handoff -Locked
    Assert-Ready $state
    if ($PSBoundParameters.ContainsKey('ExpectedEpoch') -and $state.epoch -ne $ExpectedEpoch) {
        throw 'HANDOFF epoch has changed. Recheck status.'
    }
    $next = [long]($state.epoch + 1)
    $controller = if ($Owner -eq 'Astra') { 'Astra' } else { 'Gemini' }
    $utc = [DateTime]::UtcNow.ToString('o')
    $header = $handoff.header -creplace '(?m)^epoch:[^\r\n]*', "epoch: $next"
    $header = $header -creplace '(?m)^controller:[^\r\n]*', "controller: $controller"
    $header = $header -creplace '(?m)^updated_at_utc:[^\r\n]*', "updated_at_utc: $utc"
    if ((Read-OpsText $paths.Handoff) -cne ($handoff.header + $handoff.body)) {
        throw 'HANDOFF changed outside the lock. Recheck status.'
    }
    Write-OpsText $paths.Handoff ($header + $handoff.body)
    "controller=$controller epoch=$next updated_at_utc=$utc"
} finally { $lock.Dispose() }
