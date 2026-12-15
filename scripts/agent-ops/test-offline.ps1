# No external test dependencies. All child scripts, Git metadata and state are disposable.
#Requires -Version 5.1
. "$PSScriptRoot\common.ps1"

if ($env:GIT_DIR -or $env:GIT_WORK_TREE -or $env:GIT_INDEX_FILE -or $env:GIT_COMMON_DIR) {
    throw 'Run outside a Git hook.'
}
$temp = [IO.Path]::Combine([IO.Path]::GetTempPath(), "agent ops $([guid]::NewGuid().ToString('N'))")
$repo = Join-Path $temp 'repo'
$runtime = Join-Path $temp 'runtime'
$wal = Join-Path $runtime 'wal'
$handoff = Join-Path $runtime 'ops\HANDOFF.md'
$lease = Join-Path $runtime 'locks\real-run.lease.json'
$gate = Join-Path $runtime 'release'
$checks = 0
$children = [Collections.Generic.List[object]]::new()

function Assert-Test($Passed, $Name) {
    if (!$Passed) { throw "FAILED: $Name" }
    $script:checks++
    Write-Host "ok $script:checks - $Name"
}

function Invoke-FixtureGit {
    $output = & git -C $repo -c "core.hooksPath=$temp" -c commit.gpgSign=false @args
    if ($LASTEXITCODE) { throw 'Fixture Git command failed.' }
    return $output
}

function Start-Fixture($Script, $Arguments = '') {
    $start = [Diagnostics.ProcessStartInfo]::new()
    $start.FileName = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
    $start.Arguments = "-NoProfile -NonInteractive -File `"$repo\$Script.ps1`" $Arguments"
    $start.WorkingDirectory = $repo
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.WindowStyle = 'Hidden'
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $start.EnvironmentVariables['UGA_RUNTIME_ROOT'] = $runtime
    $start.EnvironmentVariables['UGA_WAL_ROOT'] = $wal
    $start.EnvironmentVariables['UGA_EXCLUSIVE_RUNNER'] = ''
    $process = [Diagnostics.Process]::Start($start)
    $child = @{
        process = $process
        stdout = $process.StandardOutput.ReadToEndAsync()
        stderr = $process.StandardError.ReadToEndAsync()
    }
    $children.Add($child)
    return $child
}

function Complete-Fixture($Child, [int]$Expected = 0) {
    if (!$Child.process.WaitForExit(30000)) { throw 'Fixture timed out.' }
    $code = $Child.process.ExitCode
    $out = $Child.stdout.Result
    $err = $Child.stderr.Result
    if ($code -ne $Expected) { throw "Exit $code, expected $Expected. $out $err" }
    return $out
}

function Get-FixtureStatus([int]$Expected = 0) {
    return (Complete-Fixture (Start-Fixture status) $Expected | ConvertFrom-Json)
}

function Set-FixtureLease($Started) {
    Write-OpsText $lease (@{
        pid = $PID
        owner = 'Astra'
        process_start_utc = $Started.ToString('o')
        heartbeat_utc = [DateTime]::UtcNow.AddHours(-1).ToString('o')
    } | ConvertTo-Json)
}

try {
    foreach ($dir in $repo, $wal, (Split-Path $handoff)) { [void][IO.Directory]::CreateDirectory($dir) }
    foreach ($name in 'common','status','takeover','run-exclusive','runner') {
        [IO.File]::Copy("$PSScriptRoot\$name.ps1", "$repo\$name.ps1")
    }
    # A synchronous mock runs inside the independent lock holder, never on the desktop.
    [IO.File]::WriteAllText("$repo\mock.ps1", @'
$mode = $args[0]
if ($mode -eq 'crash') { [Environment]::Exit(73) }
if ($mode -eq 'fail') { exit 7 }
if ($mode -eq 'hold') {
    try {
        & "$PSScriptRoot\run-exclusive.ps1" -Owner Astra -ScriptPath $PSCommandPath
        throw 'Nested run succeeded.'
    } catch {
        if ($_.Exception.Message -notlike 'Nested exclusive*') { throw }
    }
    [IO.File]::AppendAllText("$env:UGA_RUNTIME_ROOT\entered", "$PID`n")
    $limit = [DateTime]::UtcNow.AddSeconds(40)
    while (![IO.File]::Exists("$env:UGA_RUNTIME_ROOT\release")) {
        if ([DateTime]::UtcNow -gt $limit) { throw 'Gate timed out.' }
        Start-Sleep -Milliseconds 50
    }
}
'@, $utf8)
    Invoke-FixtureGit init -q -b main
    Invoke-FixtureGit config --local core.autocrlf false
    Invoke-FixtureGit add -- '*.ps1'
    Invoke-FixtureGit -c user.name=fixture -c user.email=fixture@example.invalid commit -qm fixture
    $sha = Invoke-FixtureGit rev-parse HEAD
    $row = '- `{0}` (`main`) -> Owner: Astra (real-run)' -f $repo
    $body = "## Worktrees & Exclusive Ownership`r`n$row`r`n`r`n## Notes`r`nepoch: 99`r`n$([char]0x6d4b)"
    $original = @(
        "$([char]0xfeff)# HANDOFF", 'epoch: 1', 'updated_at_utc: 2020-01-01T00:00:00Z',
        'controller: Gemini (fixture)', "upstream: $repo (main @ $($sha.Substring(0,7)))", '', $body
    ) -join "`r`n"
    Write-OpsText $handoff $original
    $indexTime = [IO.File]::GetLastWriteTimeUtc("$repo\.git\index")
    $status = Get-FixtureStatus
    Assert-Test ($status.ready -and $status.head -eq $sha -and $status.worktree -eq $repo -and
        $status.owner -eq 'Astra' -and $status.controller -eq 'Gemini') 'actual HEAD, worktree and distinct owners'
    Assert-Test (![IO.Directory]::Exists("$runtime\locks") -and (Read-OpsText $handoff) -ceq $original -and
        $indexTime -eq [IO.File]::GetLastWriteTimeUtc("$repo\.git\index")) 'read-only status, even before first lock'

    $take = '-Owner Astra -ExpectedEpoch 1'
    $run = '-Owner Astra -ScriptPath .\mock.ps1'
    $bad = $original.Replace("main @ $($sha.Substring(0,7))", 'main @ 0000000')
    Write-OpsText $handoff $bad
    Assert-Test ((Get-FixtureStatus 1).issues -contains 'upstream-mismatch') 'upstream drift'
    [void](Complete-Fixture (Start-Fixture takeover $take) 1)
    Assert-Test ((Read-OpsText $handoff) -ceq $bad) 'refuse takeover on drift'
    Write-OpsText $handoff ($original.Replace('`main`','`other`'))
    Assert-Test ((Get-FixtureStatus 1).issues -contains 'worktree-mismatch') 'branch mismatch'
    Write-OpsText $handoff ($original.Replace('epoch: 1',"epoch: 1`nepoch: 1"))
    [void](Complete-Fixture (Start-Fixture takeover $take) 1)
    Assert-Test ((Read-OpsText $handoff).Contains("epoch: 1`nepoch: 1")) 'duplicate epoch rejected'
    Write-OpsText $handoff $original
    Write-OpsText "$repo\dirty" 'fixture'
    Assert-Test ((Get-FixtureStatus 1).issues -contains 'dirty-worktree') 'dirty worktree'
    [IO.File]::Delete("$repo\dirty")

    $slot = Join-Path $wal 'ini-0000000000000000'
    [void][IO.Directory]::CreateDirectory($slot)
    $manifest = Join-Path $slot 'wal-manifest.json'
    Write-OpsText $manifest '{'
    Assert-Test ((Get-FixtureStatus 1).wal.invalid -eq 1) 'invalid WAL'
    $active = '{"kind":"ini","status":"ACTIVE","targetPath":"mock","existedBefore":false}'
    Write-OpsText $manifest $active
    $wrongRoot = Start-Fixture status "-WalRoot `"$slot`""
    Assert-Test ((Complete-Fixture $wrongRoot 1 | ConvertFrom-Json).wal.invalid -eq 1) 'reject a WAL slot used as root'
    [void](Complete-Fixture (Start-Fixture takeover $take) 1)
    [void](Complete-Fixture (Start-Fixture run-exclusive $run) 1)
    Assert-Test ((Get-FixtureStatus 1).wal.active -eq 1 -and (Read-OpsText $manifest) -ceq $active -and
        (Read-OpsText $handoff) -ceq $original) 'active WAL preserved, both writers blocked'
    Write-OpsText $manifest ($active.Replace('ACTIVE','COMMITTED_CLEAN'))

    $left = Start-Fixture takeover $take
    $right = Start-Fixture takeover '-Owner Gemini -ExpectedEpoch 1'
    foreach ($child in $left, $right) {
        if (!$child.process.WaitForExit(30000)) { throw 'Concurrent takeover timed out.' }
    }
    $codes = @($left.process.ExitCode, $right.process.ExitCode) | Sort-Object
    $now = Read-OpsText $handoff
    Assert-Test (($codes -join ',') -eq '0,1' -and (Get-FixtureStatus).epoch -eq 2) 'one winner for the same epoch'
    Assert-Test ($now.EndsWith($body) -and $now[0] -eq [char]0xfeff -and $now -cnotmatch '(?<!\r)\n') 'BOM, CRLF, Unicode and note fields preserved'
    [void](Complete-Fixture (Start-Fixture takeover $take) 1)
    [void](Complete-Fixture (Start-Fixture takeover '-Owner Astra -ExpectedEpoch 2'))
    $now = Read-OpsText $handoff
    Assert-Test ($now.Contains("controller: Astra`r`n") -and $now.Contains("epoch: 3`r`n") -and
        !$now.Contains('2020-01-01')) 'stale request refused and next takeover committed'

    Write-OpsText $lease 'not-json'
    Assert-Test ((Get-FixtureStatus 1).lease.state -eq 'invalid') 'malformed lease fails closed'
    $started = [Diagnostics.Process]::GetCurrentProcess().StartTime.ToUniversalTime()
    Set-FixtureLease $started
    Write-OpsText $lease ((Read-OpsText $lease).Replace($started.ToString('o'), $started.ToString('s')))
    Assert-Test ((Get-FixtureStatus 1).lease.state -eq 'invalid') 'ambiguous start time cannot prove PID reuse'
    Set-FixtureLease $started
    $live = Get-FixtureStatus 1
    [void](Complete-Fixture (Start-Fixture takeover '-Owner Gemini') 1)
    [void](Complete-Fixture (Start-Fixture run-exclusive $run) 1)
    Assert-Test ($live.lease.overdue -and $live.lease.state -eq 'live' -and (Read-OpsText $handoff) -ceq $now) 'old heartbeat never overrides live PID and start time'
    Set-FixtureLease $started.AddMinutes(-1)
    Assert-Test ((Get-FixtureStatus).lease.state -eq 'stale') 'same PID with different start time'
    $held = [IO.File]::Open("$runtime\locks\real-run.lock", 'Open', 'ReadWrite', 'None')
    try {
        [void](Complete-Fixture (Start-Fixture run-exclusive $run) 1)
        Assert-Test ((Get-FixtureStatus 1).lock -eq 'held') 'system handle wins over stale lease'
    } finally { $held.Dispose() }
    [void](Complete-Fixture (Start-Fixture run-exclusive $run))
    Assert-Test (![IO.File]::Exists($lease)) 'reclaim stale lease after acquiring handle'
    [void](Complete-Fixture (Start-Fixture run-exclusive ($run.Replace('Astra','Gemini'))) 1)
    Assert-Test (![IO.File]::Exists($lease)) 'wrong worktree owner blocked'
    Write-OpsText $handoff ($now.Replace('real-run','CPU only, no GPU'))
    [void](Complete-Fixture (Start-Fixture run-exclusive $run) 1)
    Assert-Test (![IO.File]::Exists($lease)) 'CPU-only assignment cannot run exclusive tasks'
    Write-OpsText $handoff $now

    $a = Start-Fixture run-exclusive "$run -ScriptArgs hold"
    $b = Start-Fixture run-exclusive "$run -ScriptArgs hold"
    $limit = [DateTime]::UtcNow.AddSeconds(20)
    while (![IO.File]::Exists("$runtime\entered") -or !($a.process.HasExited -or $b.process.HasExited)) {
        if ([DateTime]::UtcNow -gt $limit -or ($a.process.HasExited -and $b.process.HasExited)) {
            throw "Contention failed. $($a.stderr.Result) $($b.stderr.Result)"
        }
        Start-Sleep -Milliseconds 50
    }
    if ($a.process.HasExited) { $loser = $a; $winner = $b } else { $loser = $b; $winner = $a }
    [void](Complete-Fixture $loser 1)
    $first = Read-OpsText $lease | ConvertFrom-Json
    Assert-Test ((Read-OpsText "$runtime\entered") -eq "$($first.pid)`n" -and
        $first.pid -ne $winner.process.Id) 'two contenders, one independent payload PID, nested run refused'
    $busy = Get-FixtureStatus 1
    Assert-Test ($busy.lock -eq 'held' -and $busy.lease.state -eq 'live') 'read-only live status'
    [void](Complete-Fixture (Start-Fixture takeover '-Owner Gemini') 1)
    Start-Sleep -Milliseconds 2200
    $second = Read-OpsText $lease | ConvertFrom-Json
    Assert-Test ($second.heartbeat_utc -gt $first.heartbeat_utc -and $second.pid -eq $first.pid -and
        (Read-OpsText $handoff) -ceq $now) 'heartbeat advances and takeover leaves runner intact'
    Write-OpsText $gate 'done'
    [void](Complete-Fixture $winner)
    Assert-Test (![IO.File]::Exists($lease) -and (Get-FixtureStatus).ready) 'normal release'
    [void](Complete-Fixture (Start-Fixture run-exclusive "$run -ScriptArgs fail") 1)
    Assert-Test (![IO.File]::Exists($lease)) 'payload failure propagated and lease removed'
    [void](Complete-Fixture (Start-Fixture run-exclusive "$run -ScriptArgs crash") 73)
    $crashed = Get-FixtureStatus
    Assert-Test ($crashed.lock -eq 'free' -and $crashed.lease.state -eq 'stale') 'crash releases OS lock but leaves dead lease'
    [void](Complete-Fixture (Start-Fixture run-exclusive $run))
    Assert-Test (![IO.File]::Exists($lease) -and (Get-FixtureStatus).ready) 'restart after crash'
    Write-Host "PASS $checks offline checks on PowerShell $($PSVersionTable.PSVersion)"
} finally {
    if ([IO.Directory]::Exists($runtime)) { [IO.File]::WriteAllText($gate, 'done') }
    $finished = $true
    foreach ($child in $children) {
        if (!$child.process.WaitForExit(10000)) { $finished = $false }
        $child.process.Dispose()
    }
    if ($finished -and [IO.Path]::GetDirectoryName($temp) -eq [IO.Path]::GetTempPath().TrimEnd('\') -and
        [IO.Path]::GetFileName($temp) -match '^agent ops [0-9a-f]{32}$') {
        Remove-Item -LiteralPath $temp -Recurse -Force
    }
}
