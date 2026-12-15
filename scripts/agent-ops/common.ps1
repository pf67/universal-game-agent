# Shared by all entry points. Keep source ASCII for Windows PowerShell 5.1.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$utf8 = [Text.UTF8Encoding]::new($false, $true)

function Get-OpsPaths([string]$RuntimeRoot, [string]$WalRoot) {
    foreach ($root in @($RuntimeRoot, $WalRoot)) {
        if ($root -notmatch '^[A-Za-z]:[\\/]' -or ![IO.Directory]::Exists($root)) {
            throw 'Set RuntimeRoot and WalRoot to existing absolute local directories.'
        }
    }
    $locks = Join-Path $RuntimeRoot 'locks'
    return @{
        Handoff = Join-Path $RuntimeRoot 'ops\HANDOFF.md'
        Lock = Join-Path $locks 'real-run.lock'
        Lease = Join-Path $locks 'real-run.lease.json'
        Wal = $WalRoot
    }
}

function Read-OpsText($Path) {
    # Allow atomic replacement during read. Keep a UTF-8 BOM and all newlines intact.
    $stream = [IO.File]::Open($Path, 'Open', 'Read', 'ReadWrite, Delete')
    try {
        $reader = [IO.StreamReader]::new($stream, $utf8, $false)
        return $reader.ReadToEnd()
    } finally { $stream.Dispose() }
}

function Write-OpsText($Path, $Text) {
    $tmp = "$Path.$([guid]::NewGuid().ToString('N')).tmp"
    try {
        [IO.File]::WriteAllText($tmp, $Text, $utf8)
        if ([IO.File]::Exists($Path)) {
            [IO.File]::Replace($tmp, $Path, [NullString]::Value)
        } else {
            [IO.File]::Move($tmp, $Path)
        }
    } finally { [IO.File]::Delete($tmp) }
}

function Enter-OpsLock($Paths) {
    [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($Paths.Lock))
    # Never unlink or truncate the lock. Both writers use this one critical section.
    return [IO.File]::Open($Paths.Lock, 'OpenOrCreate', 'ReadWrite', 'None')
}

function Get-LockState($Paths) {
    try {
        $probe = [IO.File]::Open($Paths.Lock, 'Open', 'Read', 'ReadWrite, Delete')
        $probe.Dispose()
        return 'free'
    } catch [IO.FileNotFoundException], [IO.DirectoryNotFoundException] {
        return 'absent'
    } catch [IO.IOException] {
        if (($_.Exception.HResult -band 65535) -eq 32) { return 'held' }
        throw
    }
}

function Get-LeaseState($Paths) {
    try { $text = Read-OpsText $Paths.Lease }
    catch [IO.FileNotFoundException], [IO.DirectoryNotFoundException] { return @{ state = 'absent' } }
    try {
        $data = ConvertFrom-Json -InputObject $text.TrimStart([char]0xfeff)
        if ($data.pid -isnot [int64] -and $data.pid -isnot [int]) { throw 'Invalid PID' }
        $id = [int]$data.pid
        if ($id -le 0 -or $data.owner -cnotin 'Astra','Gemini') { throw 'Invalid lease' }
        # A truncated or local start time must not look like a reused PID.
        $style = [Globalization.DateTimeStyles]::RoundtripKind
        $started = [DateTime]::ParseExact($data.process_start_utc, 'o', [cultureinfo]::InvariantCulture, $style)
        $beat = [DateTime]::ParseExact($data.heartbeat_utc, 'o', [cultureinfo]::InvariantCulture, $style)
        if ($started.Kind -ne 'Utc' -or $beat.Kind -ne 'Utc') { throw 'Invalid UTC timestamp' }
    } catch { return @{ state = 'invalid' } }

    $info = @{
        state = 'unknown'
        owner = $data.owner
        pid = $id
        process_start_utc = $started.ToString('o')
        heartbeat_utc = $beat.ToString('o')
        overdue = ([DateTime]::UtcNow - $beat).TotalSeconds -gt 15
    }
    try {
        $process = [Diagnostics.Process]::GetProcessById($id)
        try {
            if ($process.StartTime.ToUniversalTime() -eq $started) { $info.state = 'live' }
            else { $info.state = 'stale' } # PID reused
        } finally { $process.Dispose() }
    } catch [ArgumentException] { $info.state = 'stale' } # no such PID
    catch { $info.state = 'unknown' } # access denied or indeterminate
    return $info
}

function Get-WalState($Root) {
    # Desktop isolation stores one manifest per slot. Never follow targetPath or open backups.
    $slots = @([IO.Directory]::GetDirectories($Root) | Where-Object {
        [IO.Path]::GetFileName($_) -match '^(ini|dir)-'
    })
    $active = 0
    # Pointing WalRoot at a single slot would otherwise look like an empty, safe root.
    $invalid = [IO.Directory]::GetFiles($Root, 'wal-manifest.json').Length
    foreach ($slot in $slots) {
        try {
            if ([IO.File]::GetAttributes($slot) -band [IO.FileAttributes]::ReparsePoint) {
                throw 'Unexpected WAL slot link.'
            }
            $manifest = Join-Path $slot 'wal-manifest.json'
            $record = ConvertFrom-Json -InputObject (Read-OpsText $manifest).TrimStart([char]0xfeff)
            if ($record.status -ceq 'ACTIVE') { $active++ }
            elseif ($record.status -cnotin 'COMMITTED_CLEAN','RECOVERED_ON_STARTUP' -or
                    $record.kind -cne ([IO.Path]::GetFileName($slot) -split '-')[0] -or
                    [string]::IsNullOrWhiteSpace($record.targetPath) -or $record.existedBefore -isnot [bool]) {
                $invalid++
            }
        } catch { $invalid++ }
    }
    return @{ slots = $slots.Count; active = $active; invalid = $invalid }
}

function Invoke-OpsGit {
    $output = & git --no-optional-locks -c core.quotePath=false -c core.fsmonitor=false -C $PSScriptRoot @args
    if ($LASTEXITCODE) { throw 'Cannot inspect Git worktree.' }
    return $output
}

function Get-RepositoryState {
    $root, $head = Invoke-OpsGit rev-parse --show-toplevel HEAD
    $branch = Invoke-OpsGit rev-parse --abbrev-ref HEAD
    $changes = @(Invoke-OpsGit status --porcelain=v1 --untracked-files=normal)
    $trees = @{}
    foreach ($line in (Invoke-OpsGit worktree list --porcelain)) {
        if ($line -cmatch '^worktree (.+)$') {
            $path = [IO.Path]::GetFullPath($Matches[1])
            $trees[$path] = @{ branch = $null; head = $null }
            if ($trees.Count -eq 1) { $upstream = $path }
        } elseif ($line -cmatch '^branch refs/heads/(.+)$') { $trees[$path].branch = $Matches[1] }
        elseif ($line -cmatch '^HEAD (.+)$') { $trees[$path].head = $Matches[1] }
    }
    return @{
        worktree = [IO.Path]::GetFullPath($root)
        head = $head
        branch = $branch
        changes = $changes.Count
        upstream = $upstream
        trees = $trees
    }
}

function Read-Handoff($Paths) {
    $text = Read-OpsText $Paths.Handoff
    $header, $body = $text -csplit '(?m)(?=^## )', 2
    $fields = @{}
    foreach ($name in 'epoch','controller','updated_at_utc','upstream') {
        $lines = [regex]::Matches($header, "(?m)^$name`:[ \t]*([^\r\n]*)")
        if ($lines.Count -ne 1) { throw "Missing or duplicate $name in HANDOFF." }
        $fields[$name] = $lines[0].Groups[1].Value.Trim()
    }
    if ($fields.epoch -cnotmatch '^\d+$' -or [long]$fields.epoch -lt 1 -or
        $fields.controller -cnotmatch '^(Astra|Gemini)(?:\s+\(.+\))?$') { throw 'Invalid epoch or controller.' }
    $fields.controller = $Matches[1]
    [void][DateTimeOffset]::Parse($fields.updated_at_utc)
    $section = [regex]::Match($body, '(?ms)^## Worktrees & Exclusive Ownership[ \t]*\r?\n(.*?)(?=^## |\z)')
    if (!$section.Success) { throw 'Missing worktree assignments.' }
    $fields.assignments = @($section.Groups[1].Value -split '\r?\n' | Where-Object { $_.Trim() })
    $fields.header = $header
    $fields.body = $body
    return $fields
}

function Get-OpsState($Paths, $Handoff, [switch]$Locked) {
    $repo = Get-RepositoryState
    $issues = @()
    $main = $repo.trees[$repo.upstream]
    if ($Handoff.upstream -cnotmatch '^(.+) \((\S+) @ ([a-f0-9]{7,40})\)$' -or
        [IO.Path]::GetFullPath($Matches[1]) -ne $repo.upstream -or
        $Matches[2] -cne $main.branch -or !$main.head.StartsWith($Matches[3])) {
        $issues += 'upstream-mismatch'
    } else {
        & git --no-optional-locks -C $PSScriptRoot merge-base --is-ancestor $main.head $repo.head
        if ($LASTEXITCODE) { $issues += 'head-diverged' }
    }
    $owner = $null
    $lane = $null
    $seen = @{}
    foreach ($row in $Handoff.assignments) {
        if ($row -cnotmatch '^- `([^`]+)` \(`([^`]+)`\) -> Owner: (Astra|Gemini) \((.+)\)$') {
            throw 'Invalid worktree assignment.'
        }
        $path = [IO.Path]::GetFullPath($Matches[1])
        if ($seen.ContainsKey($path) -or !$repo.trees.ContainsKey($path) -or
            $repo.trees[$path].branch -cne $Matches[2]) { $issues += 'worktree-mismatch' }
        $seen[$path] = $true
        if ($path -eq $repo.worktree) { $owner = $Matches[3]; $lane = $Matches[4] }
    }
    if (!$owner -or $repo.branch -ceq 'HEAD' -or $repo.trees[$repo.worktree].head -cne $repo.head -or
        $repo.trees[$repo.worktree].branch -cne $repo.branch) { $issues += 'unassigned-worktree' }
    if ($repo.changes) { $issues += 'dirty-worktree' }
    $lock = if ($Locked) { 'acquired' } else { Get-LockState $Paths }
    $lease = Get-LeaseState $Paths
    $wal = Get-WalState $Paths.Wal
    if ($lock -eq 'held') { $issues += 'lock-held' }
    if ($lease.state -notin 'absent','stale') { $issues += "lease-$($lease.state)" }
    if ($wal.active) { $issues += 'wal-active' }
    if ($wal.invalid) { $issues += 'wal-invalid' }
    return [ordered]@{
        ready = !$issues.Count
        issues = $issues
        worktree = $repo.worktree
        branch = $repo.branch
        head = $repo.head
        changes = $repo.changes
        owner = $owner
        lane = $lane
        epoch = [long]$Handoff.epoch
        controller = $Handoff.controller
        lock = $lock
        lease = $lease
        wal = $wal
    }
}

function Assert-Ready($State) {
    if (!$State.ready) { throw "Operation blocked: $($State.issues -join ', ')" }
}
