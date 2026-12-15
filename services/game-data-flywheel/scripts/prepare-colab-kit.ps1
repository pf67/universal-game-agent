param(
    [string]$DataRoot = "",
    [string]$OutDir = "",
    [string]$WslDistro = "Ubuntu-24.04",
    [string]$NinferRepoWsl = "/home/user/src/ninfer-pr107",
    [string]$BasaltRepoDir = "G:\AI\llama-server\basalt-qwen4\basalt",
    [int]$MaxShardMb = 512,
    [switch]$SkipNinferKit,
    [switch]$SkipBasaltKit,
    [switch]$RebuildLocal
)

$ErrorActionPreference = "Stop"

$ServiceDir = Split-Path -Parent $PSScriptRoot
$RepoRoot = Split-Path -Parent (Split-Path -Parent $ServiceDir)
if (-not $DataRoot) {
    $DataRoot = Join-Path $RepoRoot "tmp\game-data-flywheel"
}
if (-not $OutDir) {
    $OutDir = Join-Path $DataRoot "drive_upload"
}

$env:PYTHONPATH = $ServiceDir

New-Item -ItemType Directory -Force -Path (Join-Path $OutDir "code") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $OutDir "bundles\local") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $OutDir "db") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $OutDir "notebooks") | Out-Null

Write-Host "[1/5] Packing game_data_flywheel code bundle..."
$FlywheelCodeTar = Join-Path $OutDir "code\game_data_flywheel.tar"
$pyPackCode = @"
from pathlib import Path
import json
from flywheel.exporter.archive_sync import DEFAULT_EXCLUDES, pack_directory_to_tar

res = pack_directory_to_tar(
    src_dir=Path(r'$ServiceDir'),
    tar_path=Path(r'$FlywheelCodeTar'),
    exclude_names=DEFAULT_EXCLUDES + ('.env', '.env.local'),
)
print(json.dumps(res, ensure_ascii=False))
"@
python -c $pyPackCode
if ($LASTEXITCODE -ne 0) {
    throw "Failed to pack game_data_flywheel.tar"
}

if (-not $SkipNinferKit) {
    Write-Host "[2/5] Packing minimal NInfer converter kit from WSL ($WslDistro)..."
    $NinferKitTarWin = Join-Path $OutDir "code\ninfer_converter_kit.tar"
    $ResolvedDrive = ([System.IO.Path]::GetFullPath($NinferKitTarWin))
    $DriveLetter = $ResolvedDrive.Substring(0, 1).ToLowerInvariant()
    $RestPath = $ResolvedDrive.Substring(2).Replace("\", "/")
    $NinferKitTarWsl = "/mnt/$DriveLetter$RestPath"
    $NinferKitTmpWsl = "$NinferKitTarWsl.tmp"

    $wslCmd = @(
        "set -e",
        "rm -f '$NinferKitTmpWsl'",
        "tar --exclude='__pycache__' --exclude='*.pyc' -cf '$NinferKitTmpWsl' -C '$NinferRepoWsl' tools/artifact tools/convert/__init__.py tools/convert/common tools/convert/qwen3_6 tools/convert/qwen3_6_27b tools/convert/qwen3_8_27b tools/freq_corpus/fixtures/ranking/ranking.train.counts.i64",
        "mv -f '$NinferKitTmpWsl' '$NinferKitTarWsl'",
        "ls -lh '$NinferKitTarWsl'"
    ) -join " && "

    wsl.exe -d $WslDistro -- bash -lc $wslCmd
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to build ninfer_converter_kit.tar via WSL ($WslDistro)"
    }
} else {
    Write-Host "[2/5] Skipping NInfer converter kit (-SkipNinferKit set)."
}

if (-not $SkipBasaltKit) {
    Write-Host "[2b/5] Packing minimal Basalt converter kit from $BasaltRepoDir..."
    $BasaltToolsCheck = Join-Path $BasaltRepoDir "tools\convert\convert.py"
    if (-not (Test-Path $BasaltToolsCheck)) {
        throw "Basalt converter not found at $BasaltToolsCheck"
    }
    $BasaltKitTar = Join-Path $OutDir "code\basalt_converter_kit.tar"
    $pyPackBasalt = @"
from pathlib import Path
import os, tarfile

root = Path(r'$BasaltRepoDir')
out_tar = Path(r'$BasaltKitTar')
tmp_tar = out_tar.with_name(f'{out_tar.name}.tmp')
if tmp_tar.exists():
    tmp_tar.unlink()

files = [
    root / 'tools' / 'ggufq.py',
    root / 'tools' / 'gguf_reader.py',
    root / 'tools' / 'gguf_writer.py',
    root / 'tools' / 'model_file.py',
    root / 'tools' / 'tokenizer.py',
]
files.extend(
    sorted(p for p in (root / 'tools' / 'convert').glob('*.py') if not p.name.startswith('test_'))
)
files.extend(sorted((root / 'tools' / 'convert').glob('*.txt')))
files.extend(
    sorted(p for p in (root / 'tools' / 'convert' / 'arch').glob('*.py') if not p.name.startswith('test_'))
)
files.extend(sorted(p for p in (root / 'data' / 'draft-vocab').glob('*') if p.is_file()))
files.extend(sorted(p for p in (root / 'data' / 'profiles').glob('*') if p.is_file()))

with tarfile.open(tmp_tar, 'w') as tf:
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f'Missing Basalt converter file: {path}')
        rel = path.relative_to(root).as_posix()
        tf.add(path, arcname=rel, recursive=False)

os.replace(tmp_tar, out_tar)
print(f'Packed {len(files)} Basalt converter files -> {out_tar} ({out_tar.stat().st_size} bytes)')
"@
    python -c $pyPackBasalt
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to build basalt_converter_kit.tar from $BasaltRepoDir"
    }
} else {
    Write-Host "[2b/5] Skipping Basalt converter kit (-SkipBasaltKit set)."
}

Write-Host "[3/5] Packing local episodes to Drive-safe TAR shards..."
$packArgs = @(
    "-m", "flywheel",
    "--data-root", $DataRoot,
    "pack-episodes",
    "--out", (Join-Path $OutDir "bundles\local"),
    "--prefix", "local_episodes",
    "--max-shard-mb", $MaxShardMb.ToString()
)
if ($RebuildLocal) {
    $packArgs += "--no-skip-existing"
}
python @packArgs
if ($LASTEXITCODE -ne 0) {
    throw "Failed to pack local episodes"
}

Write-Host "[4/5] Creating WAL-free SQLite snapshot..."
$SnapshotOut = Join-Path $OutDir "db\local_flywheel_snapshot.db"
python -m flywheel --data-root $DataRoot backup-db --out $SnapshotOut
if ($LASTEXITCODE -ne 0) {
    throw "Failed to create SQLite snapshot"
}

Write-Host "[5/5] Copying Colab notebooks..."
Copy-Item -Force -Path (Join-Path $ServiceDir "colab\01_colab_cpu_harvest_to_drive.ipynb") -Destination (Join-Path $OutDir "notebooks\01_colab_cpu_harvest_to_drive.ipynb")
Copy-Item -Force -Path (Join-Path $ServiceDir "colab\02_colab_gpu_qlora_and_ninfer.ipynb") -Destination (Join-Path $OutDir "notebooks\02_colab_gpu_qlora_and_ninfer.ipynb")
Copy-Item -Force -Path (Join-Path $ServiceDir "colab\03_colab_gpu_qwen4_lora_and_basalt.ipynb") -Destination (Join-Path $OutDir "notebooks\03_colab_gpu_qwen4_lora_and_basalt.ipynb")

Write-Host ""
Write-Host "Prepared Colab upload kit at: $OutDir"
Get-ChildItem -Recurse -File $OutDir | Select-Object FullName, @{Name="MB";Expression={[math]::Round($_.Length / 1MB, 2)}} | Format-Table -AutoSize
