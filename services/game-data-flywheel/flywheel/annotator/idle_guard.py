"""Idle guard preventing local GPU annotation from interfering with active games."""

from __future__ import annotations

import csv
import io
import subprocess

from flywheel.config import GameProfile


def list_running_process_names() -> set[str]:
    """Return lowercased running executable names on Windows via tasklist."""
    try:
        proc = subprocess.run(
            ["tasklist", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=5,
            encoding="utf-8",
            errors="ignore",
        )
        if proc.returncode != 0:
            return set()
        names: set[str] = set()
        for row in csv.reader(io.StringIO(proc.stdout)):
            if row and row[0]:
                names.add(row[0].strip().lower())
        return names
    except Exception:  # noqa: BLE001
        return set()


def check_nvidia_gpu_load() -> tuple[float, float] | None:
    """Return (gpu_util_percent, vram_used_ratio) via nvidia-smi, or None if unavailable."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=4,
            encoding="utf-8",
            errors="ignore",
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 3:
            return None
        util = float(parts[0])
        used = float(parts[1])
        total = max(1.0, float(parts[2]))
        return util, used / total
    except Exception:  # noqa: BLE001
        return None


def check_local_gpu_idle(
    profiles: list[GameProfile],
    *,
    max_gpu_util: float = 25.0,
    max_vram_ratio: float = 0.90,
) -> tuple[bool, str]:
    """Check whether no whitelisted game is running and GPU compute load is low."""
    running = list_running_process_names()
    whitelist_exes = {
        exe.lower()
        for p in profiles
        for exe in p.process_names
        if exe and exe.lower() not in {"javaw.exe", "java.exe", "python.exe", "electron.exe"}
    }
    active_games = sorted(running & whitelist_exes)
    if active_games:
        return False, f"active_game_process:{','.join(active_games)}"

    gpu_load = check_nvidia_gpu_load()
    if gpu_load is not None:
        util, vram_ratio = gpu_load
        if util > max_gpu_util:
            return False, f"gpu_busy(util={util:.0f}%)"
        if vram_ratio > max_vram_ratio:
            return False, f"vram_high(ratio={vram_ratio:.2f})"
    return True, "idle"
