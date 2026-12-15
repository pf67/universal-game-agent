#!/usr/bin/env python3
"""Colab VM heartbeat & telemetry cell for V4.5 anti-preemption autopilot.

Pure observer + Jupyter kernel liveness ping: NEVER triggers exit/stop on job completion or error.
"""
from __future__ import annotations

import datetime
import json
import os
import socket
import subprocess
from pathlib import Path
from typing import Any

ACTIVE_RUN_MARKER = Path("/content/.airi_v4_active_run.json")


def _read_text_opt(path: Path) -> str:
    if not path.is_file():
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except Exception:
        return ""


def _read_json_opt(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {"value": data}
    except Exception:
        return None


def _resolve_active_run_config() -> dict[str, str]:
    """Resolve active run metadata preferring `/content/.airi_v4_active_run.json` over stale env/marker."""
    cfg = {
        "work_root": "",
        "lineage_id": "",
        "run_nonce": "",
        "run_pid_file": "/content/v4_5_run.pid",
        "run_rc_file": "/content/v4_5_run.rc",
        "run_log_file": "/content/v4_5_run.log",
        "sync_state_file": "/content/v4_5_gdrive_sync_state.json",
    }
    active = _read_json_opt(ACTIVE_RUN_MARKER)
    if isinstance(active, dict) and str(active.get("work_root") or "").strip():
        for k in tuple(cfg.keys()):
            val = str(active.get(k) or "").strip()
            if val:
                cfg[k] = val
        return cfg

    marker_wr = _read_text_opt(Path("/content/.airi_v4_work_root"))
    if marker_wr:
        cfg["work_root"] = marker_wr
    else:
        cfg["work_root"] = os.environ.get("AIRI_V4_WORK_ROOT", "").strip() or "/content/train_work_qwen4_v4_5"
    return cfg


_ACTIVE_CFG = _resolve_active_run_config()
WORK_ROOT = Path(_ACTIVE_CFG["work_root"])


def _is_pid_alive(pid: str) -> bool:
    if not pid or not pid.isdigit() or not Path(f"/proc/{pid}").is_dir():
        return False
    stat_p = Path(f"/proc/{pid}/stat")
    if stat_p.is_file():
        parts = stat_p.read_text(errors="replace").split()
        if len(parts) > 2 and parts[2] == "Z":
            return False
    return True


def _collect() -> dict[str, Any]:
    ts_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        gpu = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=10,
        ).strip()
    except Exception as exc:
        gpu = f"ERR:{exc}"

    try:
        disk_lines = subprocess.check_output(["df", "-h", "/content"], text=True, timeout=10).strip().splitlines()
        disk = disk_lines[-1] if disk_lines else ""
    except Exception as exc:
        disk = f"ERR:{exc}"

    pip_pid = _read_text_opt(Path("/content/pip_setup.pid"))
    pip_rc = _read_text_opt(Path("/content/pip_setup.rc"))
    hf_pid = _read_text_opt(Path("/content/hf_prestage.pid"))
    hf_rc = _read_text_opt(Path("/content/hf_prestage.rc"))
    v4_pid = _read_text_opt(Path(_ACTIVE_CFG["run_pid_file"]))
    v4_rc = _read_text_opt(Path(_ACTIVE_CFG["run_rc_file"]))

    v4_log = Path(_ACTIVE_CFG["run_log_file"])
    v4_log_bytes = 0
    v4_log_tail: list[str] = []
    if v4_log.is_file():
        try:
            v4_log_bytes = int(v4_log.stat().st_size)
            with v4_log.open("rb") as fh:
                if v4_log_bytes > 8192:
                    fh.seek(-8192, 2)
                raw = fh.read().decode("utf-8", "replace").replace("\r", "\n").splitlines()
            v4_log_tail = [ln.strip() for ln in raw if ln.strip()][-4:]
        except Exception as exc:
            v4_log_tail = [f"LOG_ERR:{exc}"]

    latest_jsonl = ""
    ckpt_root = WORK_ROOT / "checkpoints"
    if ckpt_root.is_dir():
        try:
            candidates = sorted(ckpt_root.rglob("logging.jsonl"), key=lambda p: p.stat().st_mtime)
            if candidates:
                lines = [
                    ln.strip()
                    for ln in candidates[-1].read_text(encoding="utf-8", errors="replace").splitlines()
                    if ln.strip()
                ]
                if lines:
                    latest_jsonl = lines[-1]
        except Exception as exc:
            latest_jsonl = f"JSONL_ERR:{exc}"

    sync_state = _read_json_opt(Path(_ACTIVE_CFG["sync_state_file"])) or {}
    return {
        "ts_utc": ts_utc,
        "hostname": socket.gethostname(),
        "work_root": str(WORK_ROOT),
        "lineage_id": _ACTIVE_CFG["lineage_id"],
        "run_nonce": _ACTIVE_CFG["run_nonce"],
        "gpu": gpu,
        "disk": disk,
        "drive_mounted": Path("/content/drive/MyDrive/airi_flywheel_30tb").is_dir(),
        "pip_pid": pip_pid,
        "pip_alive": _is_pid_alive(pip_pid),
        "pip_rc": pip_rc if pip_rc else ("RUNNING" if _is_pid_alive(pip_pid) else ""),
        "hf_pid": hf_pid,
        "hf_alive": _is_pid_alive(hf_pid),
        "hf_rc": hf_rc if hf_rc else ("RUNNING" if _is_pid_alive(hf_pid) else ""),
        "v4_pid": v4_pid,
        "v4_alive": _is_pid_alive(v4_pid),
        "v4_rc": v4_rc if v4_rc else ("RUNNING" if _is_pid_alive(v4_pid) else ""),
        "v4_log_bytes": v4_log_bytes,
        "v4_log_tail": v4_log_tail,
        "latest_jsonl": latest_jsonl,
        "ready_sft_merged": _read_json_opt(WORK_ROOT / "ready_sft_merged.json"),
        "sft_merged_ready": (WORK_ROOT / "ready_sft_merged.json").is_file()
        and (WORK_ROOT / "merged_sft_fp8" / "config.json").is_file(),
        "ready_adapter": _read_json_opt(WORK_ROOT / "ready_adapter.json"),
        "ready_basalt": _read_json_opt(WORK_ROOT / "ready_basalt.json"),
        "ready_eval": _read_json_opt(WORK_ROOT / "ready_eval.json"),
        "synced_sft_steps": sync_state.get("synced_sft_steps") or [],
        "synced_dpo_steps": sync_state.get("synced_dpo_steps") or [],
        "gdrive_uploaded": sync_state.get("uploaded") or {},
    }


if __name__ == "__main__":
    print("AUTOPILOT_HB:" + json.dumps(_collect(), ensure_ascii=False), flush=True)
