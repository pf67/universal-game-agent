[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('Astra','Gemini')][string]$Owner,
    [Parameter(Mandatory)][string]$ScriptPath,
    [string[]]$ScriptArgs = @(),
    [string]$RuntimeRoot = $env:UGA_RUNTIME_ROOT,
    [string]$WalRoot = $env:UGA_WAL_ROOT
)
$ErrorActionPreference = 'Stop'
if ($env:UGA_EXCLUSIVE_RUNNER) { throw 'Nested exclusive runs are forbidden.' }
$file = Get-Item -LiteralPath $ScriptPath
if ($file -isnot [IO.FileInfo] -or $file.Extension -ne '.ps1') { throw 'Expected a PowerShell script.' }

# Pass data through the child's private environment, never as executable command text.
$start = [Diagnostics.ProcessStartInfo]::new()
$start.FileName = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
$start.Arguments = '-NoProfile -NonInteractive -File "' + $PSScriptRoot + '\runner.ps1"'
$start.WorkingDirectory = (Get-Location).ProviderPath
$start.UseShellExecute = $false
$start.CreateNoWindow = $true
$start.WindowStyle = 'Hidden'
$start.EnvironmentVariables['UGA_RUNTIME_ROOT'] = $RuntimeRoot
$start.EnvironmentVariables['UGA_WAL_ROOT'] = $WalRoot
$start.EnvironmentVariables['UGA_EXCLUSIVE_RUNNER'] = '1'
$start.EnvironmentVariables['UGA_RUN_REQUEST'] = ConvertTo-Json -Compress -InputObject @{
    owner = $Owner
    file = $file.FullName
    arguments = $ScriptArgs
}
$runner = [Diagnostics.Process]::Start($start)
try {
    $runner.WaitForExit()
    exit $runner.ExitCode
} finally { $runner.Dispose() }
