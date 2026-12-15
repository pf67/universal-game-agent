# Private child process. The lock, heartbeat and synchronous payload share one PID.
. "$PSScriptRoot\common.ps1"
$request = ConvertFrom-Json -InputObject $env:UGA_RUN_REQUEST
$env:UGA_RUN_REQUEST = $null
$paths = Get-OpsPaths $env:UGA_RUNTIME_ROOT $env:UGA_WAL_ROOT
$lock = Enter-OpsLock $paths
try {
    $state = Get-OpsState $paths (Read-Handoff $paths) -Locked
    Assert-Ready $state
    if ($request.owner -ne $state.owner -or $state.lane -notmatch '^(GPU\d*|real-run)\b') {
        throw 'The worktree is not assigned to this owner for exclusive runs.'
    }
    $lease = @{
        owner = $state.owner
        pid = $PID
        process_start_utc = [Diagnostics.Process]::GetCurrentProcess().StartTime.ToUniversalTime().ToString('o')
        heartbeat_utc = [DateTime]::UtcNow.ToString('o')
    }
    Write-OpsText $paths.Lease ($lease | ConvertTo-Json -Compress)
    $job = [PowerShell]::Create()
    try {
        [void]$job.AddScript({
            param($File, $Arguments)
            $ErrorActionPreference = 'Stop'
            $global:LASTEXITCODE = 0
            & $File @Arguments
            if ($LASTEXITCODE) { throw "Payload exited with code $LASTEXITCODE." }
        }).AddArgument($request.file).AddArgument($request.arguments)
        $pending = $job.BeginInvoke()
        try {
            while (!$pending.AsyncWaitHandle.WaitOne(2000)) {
                $lease.heartbeat_utc = [DateTime]::UtcNow.ToString('o')
                Write-OpsText $paths.Lease ($lease | ConvertTo-Json -Compress)
            }
        } finally {
            # A heartbeat I/O error must not release the lock under a running payload.
            [void]$pending.AsyncWaitHandle.WaitOne()
        }
        $job.EndInvoke($pending)
        if ($job.HadErrors) { throw $job.Streams.Error[0] }
    } finally {
        $job.Dispose()
        [IO.File]::Delete($paths.Lease)
    }
} finally { $lock.Dispose() }
