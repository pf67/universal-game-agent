#!/usr/bin/env python3
"""Autonomous WSL2 Colab G4 V4.5 (`v3.2`) Anti-Preemption & Checkpoint-Resume Autopilot Daemon.

Features:
- Version-controlled strictly inside `services/game-data-flywheel/colab/` (no /tmp-only scripts).
- Stable `lineage_id` across Colab preemptions (`gdrive_rw:airi_flywheel_30tb/v4_5/<lineage_id>/`).
- Every-100-step SFT & every-25-step DPO atomic Drive checkpoint backup via `v4_5_checkpoint_sync.py`
  with two-phase `_READY.json` commits and remote top-2 retention pruning.
- Automatic `404/401 VM_LOST_EXTERNALLY` detection -> cooldown -> G4 re-grab -> Drive discovery
  -> seamless `--sft-resume-checkpoint`, `sft_merged` `--skip-sft --reuse-sft-merged`, or
  `--dpo-resume-checkpoint` recovery.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Sequence

COLAB_DIR = Path(__file__).resolve().parent
SERVICE_DIR = COLAB_DIR.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from colab.gdrive_rest_client import extract_oauth_json_from_rclone_conf  # noqa: E402
from colab.v4_5_checkpoint_sync import (  # noqa: E402
    find_host_rclone,
    pull_completed_artifacts_from_gdrive,
)

COLAB_BIN = os.environ.get("COLAB_BIN", "/home/user/.local/bin/colab")
COLAB_VENV_PY = "/home/user/.local/share/uv/tools/google-colab-cli/bin/python"
RETRY_SH = str(COLAB_DIR / "colab_cli_retry.sh")
GRAB_SH = str(COLAB_DIR / "grab_colab_g4.sh")
SSH_KEY = "/home/user/.ssh/id_ed25519"

VM_HB_CELL = COLAB_DIR / "vm_v4_5_autopilot_cell.py"
VM_GDRIVE_SYNC = COLAB_DIR / "v4_5_checkpoint_sync.py"
VM_GDRIVE_REST = COLAB_DIR / "gdrive_rest_client.py"
VM_PIP_SCRIPT = COLAB_DIR / "vm_launch_pip.py"
PARALLEL_PULL_PY = COLAB_DIR / "pull_v4_basalt_parallel.py"
SAFE_COLAB_EXEC = COLAB_DIR / "safe_colab_exec.py"

DEFAULT_BUNDLE_TAR = Path("/mnt/g/AI/airi/tmp/game-data-flywheel/atomic_v4_5_bundle.tar")
DEFAULT_REMOTE_BUNDLE = "gdrive_rw:airi_flywheel_30tb/v4_5/bundles/atomic_v4_5_bundle.tar"
DEFAULT_REMOTE_BASE = "gdrive_rw:airi_flywheel_30tb/v4_5"
DEFAULT_WORK_ROOT = "/content/train_work_qwen4_v4_5"
LOCAL_BASALT_KIT_DIR = Path("/tmp/v3_g4_cutover/root/basalt_kit")
LOCAL_RCLONE_CONF = Path("/mnt/c/Users/<USER>/AppData/Roaming/rclone/rclone.conf")
EXPORTS_BASE = Path("/mnt/g/AI/airi/tmp/game-data-flywheel/v4_exports")

MIN_G_FREE_BYTES = 60 * (1 << 30)
MIN_BUNDLE_BYTES = 500 * (1 << 20)


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_sidecar_sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return text.split()[0].lower() if text else ""


def is_bundle_ready_with_sidecar(
    bundle_tar: Path,
    *,
    min_bytes: int = 10 * (1 << 20),
) -> tuple[bool, str]:
    """Return (True, sha256) only once bundle_tar and matching .sha256 sidecar are both valid."""
    if not bundle_tar.is_file():
        return False, "missing_bundle"
    try:
        size = bundle_tar.stat().st_size
    except OSError as exc:
        return False, f"stat_error:{exc}"
    if size < min_bytes:
        return False, f"too_small:{size}<{min_bytes}"
    sidecar = bundle_tar.with_name(bundle_tar.name + ".sha256")
    if not sidecar.is_file():
        return False, "missing_sidecar"
    expected = read_sidecar_sha256(sidecar)
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        return False, "invalid_sidecar_sha256"
    actual = sha256_file(bundle_tar)
    if actual != expected:
        return False, f"sha_mismatch:{actual[:12]}!={expected[:12]}"
    return True, actual


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def resolve_lineage_id(explicit_lineage: str | None, state_tag: str) -> str:
    cleaned = str(explicit_lineage or "").strip().strip("/")
    if cleaned:
        return cleaned
    now = datetime.datetime.now()
    return f"lineage_{state_tag}_{now:%Y%m%d_%H%M%S}_{now.microsecond:06d}_{uuid.uuid4().hex[:6]}"


def sanitize_lineage_slug(lineage_id: str) -> str:
    raw = str(lineage_id or "").strip() or "default"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    cleaned = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in raw)
    cleaned = cleaned.strip("_") or "default"
    return f"{cleaned[:55]}_{digest}"


def is_matching_run_heartbeat(
    hb: dict[str, Any] | None,
    *,
    work_root: str,
    lineage_id: str,
    run_nonce: str,
) -> bool:
    """Return True only when `hb` strictly matches non-empty work_root, lineage_id, and run_nonce."""
    if not isinstance(hb, dict) or not hb:
        return False
    exp_wr = str(work_root or "").strip()
    hb_wr = str(hb.get("work_root") or "").strip()
    if not exp_wr or not hb_wr or hb_wr != exp_wr:
        return False
    exp_lin = str(lineage_id or "").strip()
    hb_lin = str(hb.get("lineage_id") or "").strip()
    if not exp_lin or not hb_lin or hb_lin != exp_lin:
        return False
    exp_nonce = str(run_nonce or "").strip()
    hb_nonce = str(hb.get("run_nonce") or "").strip()
    if not exp_nonce or not hb_nonce or hb_nonce != exp_nonce:
        return False
    return True


def can_adopt_running_v4_job(
    hb: dict[str, Any] | None,
    *,
    work_root: str,
    lineage_id: str,
) -> tuple[bool, str]:
    """Return (True, run_nonce) iff heartbeat proves an identical-lineage V4 job is already running."""
    if not isinstance(hb, dict):
        return False, ""
    exp_root = str(work_root or "").rstrip("/")
    hb_root = str(hb.get("work_root") or "").rstrip("/")
    if not exp_root or not hb_root or hb_root != exp_root:
        return False, ""
    exp_lin = str(lineage_id or "").strip()
    hb_lin = str(hb.get("lineage_id") or "").strip()
    if not exp_lin or not hb_lin or hb_lin != exp_lin:
        return False, ""
    hb_nonce = str(hb.get("run_nonce") or "").strip()
    if not hb_nonce:
        return False, ""
    v4_pid = str(hb.get("v4_pid") or "").strip()
    v4_rc = str(hb.get("v4_rc") or "").strip()
    if not (hb.get("v4_alive") is True and v4_rc == "RUNNING" and v4_pid.isdigit()):
        return False, ""
    return True, hb_nonce


_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class ReattachSafetyError(RuntimeError):
    """Raised when live heartbeat verification or lineage ownership fails closed."""


def validate_run_id(run_id: str | None, *, base_dir: Path | None = None) -> str:
    """Validate `--run-id` against path traversal and directory-escape attacks."""
    raw = str(run_id if run_id is not None else "")
    stripped = raw.strip()
    if not stripped or ".." in stripped or "/" in stripped or "\\" in stripped or not _RUN_ID_RE.fullmatch(stripped):
        raise ValueError(
            f"Invalid --run-id {run_id!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,127}}$ without path traversal"
        )
    root = (base_dir or EXPORTS_BASE).resolve()
    target = (root / stripped).resolve()
    if target.parent != root:
        raise ValueError(f"Invalid --run-id {run_id!r}: resolved export dir {target} escapes {root}")
    return stripped


def evaluate_remote_reattach_state(
    hb: dict[str, Any] | None,
    *,
    work_root: str,
    lineage_id: str,
    strict_reattach: bool = False,
    require_adopt: bool = False,
) -> tuple[str, str]:
    """Classify initial VM heartbeat before running bootstrap/relaunch.

    Returns ``("adopt", run_nonce)`` when an identical-lineage V4 job is actively
    running, or ``("proceed", "")`` when bootstrap/restore may safely run.
    Raises ``ReattachSafetyError`` on active foreign-lineage jobs, ambiguous
    ``v4_alive`` types, or missing heartbeat when re-attaching.
    """
    has_hb = isinstance(hb, dict) and bool(hb)
    if not has_hb:
        if strict_reattach or require_adopt:
            raise ReattachSafetyError(
                "Fail-closed: timed out or received empty heartbeat while verifying remote VM during re-attach"
            )
        return "proceed", ""

    v4_alive = hb.get("v4_alive")
    if v4_alive is True:
        can_adopt, nonce = can_adopt_running_v4_job(hb, work_root=work_root, lineage_id=lineage_id)
        if can_adopt:
            return "adopt", nonce
        raise ReattachSafetyError(
            f"Fail-closed: refusing to overwrite active remote V4 job "
            f"(pid={hb.get('v4_pid')!r}, lineage_id={hb.get('lineage_id')!r}, "
            f"work_root={hb.get('work_root')!r}, run_nonce={hb.get('run_nonce')!r}) "
            f"for expected lineage={lineage_id!r}, work_root={work_root!r}"
        )

    if strict_reattach or require_adopt:
        if v4_alive is not False:
            raise ReattachSafetyError(
                f"Fail-closed: ambiguous v4_alive={v4_alive!r} in remote heartbeat during re-attach"
            )
        if require_adopt:
            raise ReattachSafetyError(
                "Fail-closed: --require-adopt specified, but remote heartbeat reports v4_alive is False"
            )
    return "proceed", ""


def seconds_to_wait_for_top_of_hour(now_dt: datetime.datetime | None = None) -> float:
    """Return seconds to sleep past the `:00:00~:00:22` hourly proxy/OAuth window."""
    cur = now_dt or datetime.datetime.now(datetime.timezone.utc)
    if cur.minute == 0 and 0 <= cur.second <= 22:
        return float(23 - cur.second)
    return 0.0


def evaluate_heartbeat_loss_signal(
    combined_output: str,
    *,
    session_name: str,
    lost_streak: int,
    rebind_fn: Callable[[], dict[str, Any]] | None = None,
    threshold: int = 4,
) -> dict[str, Any]:
    """Classify a failed heartbeat and confirm via server before marking VM lost."""
    low = (combined_output or "").lower()
    is_lost_sig = (
        ("appears to be lost" in low)
        or (f"session '{session_name.lower()}' not found" in low)
        or ("no active sessions found" in low)
    )
    if not is_lost_sig:
        return {
            "kind": "transient_error",
            "lost_streak": lost_streak,
            "vm_lost": False,
            "rebind_status": None,
        }

    if rebind_fn is not None:
        rebind_res = rebind_fn() or {}
        status = str(rebind_res.get("status") or "server_error")
        if status in ("rebound", "alive"):
            return {
                "kind": status,
                "lost_streak": 0,
                "vm_lost": False,
                "rebind_status": status,
                "rebind": rebind_res,
            }
        if status == "server_error":
            return {
                "kind": "server_error",
                "lost_streak": lost_streak,
                "vm_lost": False,
                "rebind_status": "server_error",
                "rebind": rebind_res,
            }
        new_streak = lost_streak + 1
        return {
            "kind": "confirmed_absent",
            "lost_streak": new_streak,
            "vm_lost": new_streak >= threshold,
            "rebind_status": status,
            "rebind": rebind_res,
        }

    new_streak = lost_streak + 1
    return {
        "kind": "lost_signal",
        "lost_streak": new_streak,
        "vm_lost": new_streak >= threshold,
        "rebind_status": None,
    }


def _is_transient_colab_cli_error(combined_output: str) -> bool:
    low = (combined_output or "").lower()
    transient_tokens = (
        "sslerror",
        "ssleoferror",
        "unexpected_eof_while_reading",
        "connectionerror",
        "remotedisconnected",
        "readtimeout",
        "proxyerror",
        "bad gateway",
        "http 502",
        "http 504",
        "502 bad gateway",
        "504 gateway",
        "connection reset",
        "connection refused",
        "connection aborted",
        "eof occurred",
        "websocketconnectionclosedexception",
    )
    if any(tok in low for tok in transient_tokens):
        return True
    if "/api/kernels" in low and any(tok in low for tok in ("eof", "timeout", "error", "closed")):
        return True
    return False


def should_auto_regrab_after_preemption(
    *,
    preemption_count: int,
    max_preemptions: int,
    stop_requested: bool,
    basalt_verified: bool,
    remote_completed: bool,
    run_completed: bool | None = None,
) -> bool:
    if stop_requested or remote_completed:
        return False
    if run_completed is not None:
        if run_completed:
            return False
    elif basalt_verified:
        return False
    return int(preemption_count) < int(max_preemptions)


def build_v4_5_launch_command(
    *,
    bundle_tar: str = "/content/atomic_v4_5_bundle.tar",
    work_root: str = DEFAULT_WORK_ROOT,
    basalt_kit_dir: str = "/content/basalt_kit",
    local_base_dir: str = "/content/hf_models/Qwen4-35B-A3B-FP8",
    local_dflash2_dir: str = "/content/hf_models/Qwen4-35B-A3B-Dflash2",
    save_steps: int = 100,
    save_total_limit: int = 2,
    dpo_save_steps: int = 25,
    dpo_eval_steps: int = 25,
    dpo_save_total_limit: int = 2,
    eval_max_samples: int = 24,
    model_name: str = "AIRI Qwen4-35B-A3B V4.5 Atomic v3.2 NVFP4",
    lineage_id: str | None = None,
    resume_plan: dict[str, Any] | None = None,
    python_exe: str = sys.executable,
) -> list[str]:
    """Construct the remote `run_qwen4_v4_atomic.py` command with SFT/DPO checkpoint resume args."""
    cmd = [
        python_exe,
        "-u",
        "/content/game_data_flywheel/colab/run_qwen4_v4_atomic.py",
        "--bundle-tar", bundle_tar,
        "--work-root", work_root,
        "--basalt-kit-dir", basalt_kit_dir,
        "--local-base-dir", local_base_dir,
        "--local-dflash2-dir", local_dflash2_dir,
        "--experts-impl", "auto",
        "--save-steps", str(int(save_steps)),
        "--save-total-limit", str(int(save_total_limit)),
        "--max-init-loss", "3.0",
        "--min-init-token-acc", "0.55",
        "--train-reasoning-effort", "low",
        "--skip-web-grounding",
        "--sash-replay-count", "0",
        "--general-replay-count", "0",
        "--enable-dpo",
        "--dpo-merge-sft-before-dpo",
        "--dpo-beta", "0.1",
        "--dpo-rpo-alpha", "0.2",
        "--dpo-lr", "2.5e-6",
        "--dpo-epochs", "1.0",
        "--dpo-lora-rank", "16",
        "--dpo-lora-alpha", "32",
        "--dpo-save-steps", str(int(dpo_save_steps)),
        "--dpo-eval-steps", str(int(dpo_eval_steps)),
        "--dpo-save-total-limit", str(int(dpo_save_total_limit)),
        "--dpo-load-best-model-at-end",
        "--max-init-dpo-abs-margin", "1.5",
        "--min-init-dpo-loss", "0.45",
        "--max-init-dpo-loss", "1.25",
        "--v3-merged-dir", f"{work_root.rstrip('/')}/merged_sft_fp8",
        "--basalt-ple-q", "iq4_nl",
        "--basalt-expert-device", "cuda",
        "--model-name", model_name,
        "--eval-max-samples", str(int(eval_max_samples)),
    ]
    if lineage_id:
        cmd.extend(["--lineage-id", str(lineage_id)])
    plan = dict(resume_plan or {})
    action = str(plan.get("action") or "fresh_start")
    if action == "resume_dpo":
        cmd.extend(["--skip-sft", "--reuse-sft-merged"])
        dpo_path = str(plan.get("dpo_resume_path") or "").strip()
        if dpo_path:
            cmd.extend(["--dpo-resume-checkpoint", dpo_path])
    elif action == "resume_sft":
        sft_path = str(plan.get("sft_resume_path") or "").strip()
        if sft_path:
            cmd.extend(["--sft-resume-checkpoint", sft_path])
    return cmd


def ssh_rsh(session: str) -> str:
    return (
        f"ssh -i {SSH_KEY} "
        "-o StrictHostKeyChecking=no "
        "-o UserKnownHostsFile=/dev/null "
        "-o ConnectTimeout=45 "
        "-o ServerAliveInterval=15 "
        "-o ServerAliveCountMax=4 "
        f"-o ProxyCommand='{COLAB_BIN} ssh --proxy-mode --force -s {session}'"
    )


def build_base_env(proxy_url: str = "") -> dict[str, str]:
    env = os.environ.copy()
    local_bin = os.path.expanduser("~/.local/bin")
    if local_bin not in env.get("PATH", "").split(":"):
        env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
    env["PYTHONUNBUFFERED"] = "1"
    env["COLAB_BIN"] = COLAB_BIN
    if proxy_url.strip():
        env["HTTP_PROXY"] = proxy_url.strip()
        env["HTTPS_PROXY"] = proxy_url.strip()
    return env


def run_preflight_checks(
    *,
    bundle_tar: Path = DEFAULT_BUNDLE_TAR,
    remote_drive_bundle: str = DEFAULT_REMOTE_BUNDLE,
    require_bundle: bool = True,
) -> dict[str, Any]:
    errors: list[str] = []
    bundle_sha = ""
    bundle_bytes = 0
    sha_sidecar = bundle_tar.with_name(bundle_tar.name + ".sha256")
    if bundle_tar.is_file():
        bundle_bytes = int(bundle_tar.stat().st_size)
        if bundle_bytes < MIN_BUNDLE_BYTES:
            errors.append(f"Bundle tar too small ({bundle_bytes}B < {MIN_BUNDLE_BYTES}B): {bundle_tar}")
        else:
            bundle_sha = sha256_file(bundle_tar)
            expected_sha = read_sidecar_sha256(sha_sidecar)
            if expected_sha and bundle_sha != expected_sha:
                errors.append(f"Bundle tar SHA-256 mismatch: got {bundle_sha}, expected {expected_sha}")
    elif require_bundle:
        errors.append(f"Missing bundle tar: {bundle_tar}")

    relay_py = COLAB_DIR / "run_qwen4_v4_atomic.py"
    if not relay_py.is_file():
        errors.append(f"Missing V4 atomic relay script: {relay_py}")
    else:
        relay_txt = relay_py.read_text(encoding="utf-8", errors="replace")
        for req_tok in ("--sft-resume-checkpoint", "--dpo-resume-checkpoint", "--reuse-sft-merged", "atomic_v4_5_dpo.jsonl"):
            if req_tok not in relay_txt:
                errors.append(f"Relay script missing V4.5 resume token {req_tok!r}: {relay_py}")

    for helper in (VM_HB_CELL, VM_GDRIVE_SYNC, VM_GDRIVE_REST, VM_PIP_SCRIPT, PARALLEL_PULL_PY, SAFE_COLAB_EXEC, Path(GRAB_SH), Path(RETRY_SH)):
        if not helper.is_file():
            errors.append(f"Missing helper file: {helper}")

    if not LOCAL_BASALT_KIT_DIR.joinpath("tools", "convert", "convert.py").is_file():
        errors.append(f"Missing Basalt convert.py under {LOCAL_BASALT_KIT_DIR}")

    for tool in ("rsync", "ssh", "bash"):
        if not shutil.which(tool):
            errors.append(f"Missing executable in PATH: {tool}")

    if not Path(COLAB_BIN).is_file():
        errors.append(f"Missing colab CLI: {COLAB_BIN}")

    g_usage = shutil.disk_usage("/mnt/g") if Path("/mnt/g").exists() else shutil.disk_usage("/")
    if g_usage.free < MIN_G_FREE_BYTES:
        errors.append(f"Insufficient free space: {g_usage.free / (1 << 30):.2f} GiB")

    if errors:
        raise RuntimeError("Pre-flight failed:\n  - " + "\n  - ".join(errors))

    return {
        "bundle_path": str(bundle_tar),
        "bundle_present": bundle_tar.is_file(),
        "bundle_bytes": bundle_bytes,
        "bundle_sha256": bundle_sha,
        "remote_drive_bundle": remote_drive_bundle,
        "has_rclone_conf": LOCAL_RCLONE_CONF.is_file(),
        "g_free_gib": round(g_usage.free / float(1 << 30), 2),
        "ok": True,
    }


def check_singleton_pid(pid_file: Path) -> None:
    if not pid_file.is_file():
        return
    try:
        old_pid = int(pid_file.read_text(encoding="utf-8").strip())
    except ValueError:
        return
    if old_pid <= 0 or old_pid == os.getpid():
        return
    proc_cmd = Path(f"/proc/{old_pid}/cmdline")
    if proc_cmd.is_file():
        cmdline = proc_cmd.read_bytes().decode("utf-8", errors="replace")
        if "v4_5_autopilot_daemon.py" in cmdline:
            raise RuntimeError(f"v4_5_autopilot_daemon.py is already running with PID {old_pid}")


class AutopilotRunner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.env = build_base_env(getattr(args, "proxy", ""))
        self.session = str(args.session).strip() or "g4_v45"
        raw_tag = str(args.state_tag or "v4_5_g4").strip()
        self.state_tag = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in raw_tag).strip("_") or "v4_5_g4"

        self.pid_file = Path(f"/tmp/v4_autopilot_{self.state_tag}.pid")
        self.state_file = Path(f"/tmp/v4_autopilot_{self.state_tag}_state.json")
        self.log_file = Path(f"/tmp/v4_autopilot_{self.state_tag}.log")
        self.stop_file = Path(f"/tmp/v4_autopilot_{self.state_tag}.stop")
        self.latest_ptr = EXPORTS_BASE / f"LATEST_RUN_{self.state_tag}.json"

        self.lineage_id = resolve_lineage_id(getattr(args, "lineage_id", None), self.state_tag)
        self.lineage_slug = sanitize_lineage_slug(self.lineage_id)
        explicit_run_id = getattr(args, "run_id", None)
        self._explicit_run_id = explicit_run_id is not None
        if self._explicit_run_id:
            self.run_id = validate_run_id(explicit_run_id, base_dir=EXPORTS_BASE)
        else:
            self.run_id = validate_run_id(
                datetime.datetime.now().strftime(f"run_{self.state_tag}_%Y%m%d_%H%M%S"),
                base_dir=EXPORTS_BASE,
            )
        self.adopted_existing_session = False
        self.export_dir = EXPORTS_BASE / self.run_id
        self.session_backup_path = self.export_dir / ".session_backup.json"
        self.remote_drive_run_dir = f"{str(args.remote_base).rstrip('/')}/{self.lineage_id}"
        self.bundle_tar = Path(args.bundle_tar)
        self.remote_drive_bundle = str(args.remote_bundle)
        self.work_root = str(getattr(args, "work_root", DEFAULT_WORK_ROOT) or DEFAULT_WORK_ROOT)
        self.model_name = str(
            getattr(args, "model_name", "AIRI Qwen4-35B-A3B V4.5 Atomic v3.2 NVFP4")
            or "AIRI Qwen4-35B-A3B V4.5 Atomic v3.2 NVFP4"
        )
        self.version_label = str(getattr(args, "version_label", "V4.5-v3.2") or "V4.5-v3.2")
        self.remote_bundle_path = f"/content/{self.bundle_tar.name}"
        self.vm_sync_pid = f"/content/v4_sync_{self.lineage_slug}.pid"
        self.vm_sync_log = f"/content/v4_sync_{self.lineage_slug}.log"
        self.vm_sync_state = f"/content/v4_sync_{self.lineage_slug}_state.json"
        self.vm_sync_stop = f"/content/v4_sync_{self.lineage_slug}.stop"
        self.vm_run_pid = f"/content/v4_run_{self.lineage_slug}.pid"
        self.vm_run_rc = f"/content/v4_run_{self.lineage_slug}.rc"
        self.vm_run_log = f"/content/v4_run_{self.lineage_slug}.log"
        self.run_nonce = ""

        self.state_lock = threading.Lock()
        self.log_lock = threading.Lock()
        self.exec_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.vm_lost_event = threading.Event()
        self.latest_hb: dict[str, Any] = {}
        self.hb_count = 0
        self.state: dict[str, Any] = {
            "run_id": self.run_id,
            "lineage_id": self.lineage_id,
            "version": self.version_label,
            "prompt_format_version": "v3.2",
            "pid": os.getpid(),
            "started_at_utc": utc_now(),
            "updated_at_utc": utc_now(),
            "phase": "INIT",
            "session": self.session,
            "state_tag": self.state_tag,
            "allow_native_fp8_sm120": bool(args.allow_native_fp8_sm120),
            "gpu_list": args.gpu_list,
            "interval_sec": args.interval,
            "max_attempts": args.max_attempts,
            "min_vram_mib": args.min_vram_mib,
            "preemption_count": 0,
            "max_preemptions": int(args.max_preemptions),
            "preemption_history": [],
            "resume_plan": None,
            "export_dir_wsl": str(self.export_dir),
            "export_dir_win": str(self.export_dir).replace("/mnt/g/", "G:\\").replace("/", "\\"),
            "remote_drive_run_dir": self.remote_drive_run_dir,
            "state_file_wsl": str(self.state_file),
            "latest_ptr_win": str(self.latest_ptr).replace("/mnt/g/", "G:\\").replace("/", "\\"),
            "log_file": str(self.log_file),
            "stop_file": str(self.stop_file),
            "grab_probe_count": 0,
            "last_grab_line": "",
            "acquired_at_utc": None,
            "gpu_info": None,
            "hostname": None,
            "hb_count": 0,
            "last_hb_utc": None,
            "last_hb": None,
            "pulled": self._fresh_pulled_state(),
            "eval_gate_passed": None,
            "quality_gate_status": None,
            "error": None,
        }

    @staticmethod
    def _fresh_pulled_state() -> dict[str, Any]:
        return {
            "adapter_verified": False,
            "adapter_path": None,
            "adapter_sha256": None,
            "basalt_verified": False,
            "basalt_path": None,
            "basalt_bytes": None,
            "basalt_sha256": None,
            "eval_pulled": False,
        }

    def _reset_pulled_state(self) -> None:
        """Clear per-run artifact verification flags and digests before a new VM run or resume attempt."""
        with self.state_lock:
            self.state["pulled"] = self._fresh_pulled_state()
            self.state["eval_gate_passed"] = None
            self.state["quality_gate_status"] = None

    def log(self, msg: str) -> None:
        line = f"[{utc_now()}] {msg}\n"
        with self.log_lock:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            with self.log_file.open("a", encoding="utf-8") as fh:
                fh.write(line)
            sys.stdout.write(line)
            sys.stdout.flush()

    def save_state(self, **updates: Any) -> None:
        with self.state_lock:
            for k, v in updates.items():
                self.state[k] = v
            self.state["updated_at_utc"] = utc_now()
            snap = json.loads(json.dumps(self.state))
        try:
            write_json_atomic(self.state_file, snap)
        except Exception as exc:
            self.log(f"[warn] Failed writing {self.state_file}: {exc}")
        try:
            EXPORTS_BASE.mkdir(parents=True, exist_ok=True)
            write_json_atomic(self.latest_ptr, snap)
            if self.export_dir.is_dir():
                write_json_atomic(self.export_dir / "autopilot_state.json", snap)
        except Exception as exc:
            self.log(f"[warn] Failed mirroring state to G:: {exc}")

    def mirror_log_to_export(self) -> None:
        try:
            if self.log_file.is_file():
                self.export_dir.mkdir(parents=True, exist_ok=True)
                dst = self.export_dir / "autopilot.log"
                tmp = dst.with_name(".autopilot.log.tmp")
                shutil.copy2(self.log_file, tmp)
                os.replace(tmp, dst)
        except Exception as exc:
            self.log(f"[warn] Failed mirroring autopilot.log: {exc}")

    def should_stop(self) -> bool:
        return self.stop_file.is_file() or self.stop_event.is_set()

    def _run_proc_pg(self, cmd: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
        proc = subprocess.Popen(
            cmd,
            env=self.env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.communicate()
            raise
        return subprocess.CompletedProcess(cmd, int(proc.returncode or 0), stdout, stderr)

    def _build_safe_exec_cmd(self, cli_args: list[str]) -> list[str]:
        if cli_args and cli_args[0] == "exec" and Path(COLAB_VENV_PY).is_file() and SAFE_COLAB_EXEC.is_file():
            return [COLAB_VENV_PY, str(SAFE_COLAB_EXEC), *cli_args]
        return [COLAB_BIN, *cli_args]

    def _backup_session_snapshot(self) -> bool:
        if not Path(COLAB_VENV_PY).is_file() or not SAFE_COLAB_EXEC.is_file():
            return False
        cmd = [
            COLAB_VENV_PY,
            str(SAFE_COLAB_EXEC),
            "--safe-mode",
            "backup-session",
            "--session",
            self.session,
            "--backup-path",
            str(self.session_backup_path),
        ]
        try:
            proc = self._run_proc_pg(cmd, timeout=20)
            return proc.returncode == 0
        except Exception as exc:
            self.log(f"[warn] Session backup failed: {exc}")
            return False

    def _verify_and_rebind_session_server(self) -> dict[str, Any]:
        if not Path(COLAB_VENV_PY).is_file() or not SAFE_COLAB_EXEC.is_file():
            return {"status": "server_error", "error": "missing_safe_colab_exec"}
        cmd = [
            COLAB_VENV_PY,
            str(SAFE_COLAB_EXEC),
            "--safe-mode",
            "check-and-rebind",
            "--session",
            self.session,
            "--backup-path",
            str(self.session_backup_path),
        ]
        try:
            proc = self._run_proc_pg(cmd, timeout=30)
            lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
            if lines:
                parsed = json.loads(lines[-1])
                if isinstance(parsed, dict):
                    return parsed
            return {
                "status": "server_error",
                "error": f"unparseable check-and-rebind rc={proc.returncode}: {(proc.stderr or '')[:200]}",
            }
        except Exception as exc:
            return {"status": "server_error", "error": f"{type(exc).__name__}: {exc}"}

    def run_colab_retry(
        self,
        cli_args: list[str],
        *,
        retries: int = 5,
        delay: int = 5,
        timeout: int = 120,
    ) -> subprocess.CompletedProcess[str]:
        if cli_args and cli_args[0] == "exec" and Path(COLAB_VENV_PY).is_file() and SAFE_COLAB_EXEC.is_file():
            cmd = self._build_safe_exec_cmd(cli_args)
            last_proc: subprocess.CompletedProcess[str] | None = None
            with self.exec_lock:
                for attempt in range(1, max(1, retries) + 1):
                    last_proc = self._run_proc_pg(cmd, timeout=timeout)
                    if last_proc.returncode == 0:
                        return last_proc
                    combined = (last_proc.stdout or "") + "\n" + (last_proc.stderr or "")
                    if attempt < retries and _is_transient_colab_cli_error(combined):
                        time.sleep(max(1, delay))
                        continue
                    return last_proc
            assert last_proc is not None
            return last_proc
        cmd = ["bash", RETRY_SH, "--retries", str(retries), "--delay", str(delay), "--", *cli_args]
        if cli_args and cli_args[0] == "exec":
            with self.exec_lock:
                return self._run_proc_pg(cmd, timeout=timeout)
        return self._run_proc_pg(cmd, timeout=timeout)

    def _cleanup_stale_session_store(self) -> None:
        if not Path(COLAB_VENV_PY).is_file():
            return
        code = (
            "from colab_cli.state import StateStore; "
            "st = StateStore(); "
            f"fn = getattr(st, 'remove', None) or getattr(st, 'delete', None); "
            f"fn({self.session!r}) if callable(fn) else None"
        )
        try:
            self._run_proc_pg([COLAB_VENV_PY, "-c", code], timeout=15)
        except Exception:
            pass

    def exec_vm_code(
        self,
        code: str,
        *,
        label: str,
        exec_timeout: int = 120,
        wall_timeout: int = 180,
        max_attempts: int = 5,
    ) -> str:
        tmp_py = Path(f"/tmp/v4_5_auto_vm_{label}_{os.getpid()}.py")
        tmp_py.write_text(code, encoding="utf-8")
        try:
            last_out = ""
            for attempt in range(1, max_attempts + 1):
                if self.should_stop():
                    raise RuntimeError("Stop file detected")
                try:
                    res = self.run_colab_retry(
                        ["exec", "-s", self.session, "--timeout", str(exec_timeout), "-f", str(tmp_py)],
                        retries=3,
                        delay=5,
                        timeout=wall_timeout,
                    )
                    combined = (res.stdout or "") + ("\n" + res.stderr if res.stderr else "")
                    last_out = combined
                    if res.returncode == 0:
                        return combined
                    _msg = combined.strip()
                    if len(_msg) > 400:
                        _msg = _msg[:160] + " ... " + _msg[-240:]
                    self.log(f"[vm:{label}] attempt={attempt}/{max_attempts} rc={res.returncode}: {_msg}")
                except subprocess.TimeoutExpired:
                    self.log(f"[vm:{label}] attempt={attempt}/{max_attempts} wall timeout={wall_timeout}s")
                if attempt < max_attempts:
                    time.sleep(6)
            raise RuntimeError(f"exec_vm_code({label}) failed after {max_attempts} attempts: {last_out[-400:]}")
        finally:
            tmp_py.unlink(missing_ok=True)

    def rsync_transfer(
        self,
        *,
        srcs: list[str],
        dst: str,
        label: str,
        extra_flags: list[str] | None = None,
        rsync_path: str | None = None,
        max_attempts: int = 10,
        io_timeout: int = 120,
        wall_timeout: int = 900,
    ) -> None:
        flags = ["rsync", "-a", "--partial", "--inplace", f"--timeout={io_timeout}", "--stats"]
        if rsync_path:
            flags.extend(["--rsync-path", rsync_path])
        if extra_flags:
            flags.extend(extra_flags)
        cmd = [*flags, "-e", ssh_rsh(self.session), *srcs, dst]
        for attempt in range(1, max_attempts + 1):
            if self.should_stop():
                raise RuntimeError(f"Stopped during rsync {label}")
            if self.vm_lost_event.is_set():
                raise RuntimeError(f"VM lost during rsync {label}")
            t0 = time.monotonic()
            proc = subprocess.run(
                cmd,
                env=self.env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=wall_timeout,
                check=False,
            )
            elapsed = time.monotonic() - t0
            if proc.returncode == 0:
                self.log(f"[rsync:{label}] OK in {elapsed:.1f}s")
                return
            tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip().splitlines()[-4:]
            self.log(f"[rsync:{label}] rc={proc.returncode} ({elapsed:.1f}s) | {' || '.join(tail)}")
            if attempt < max_attempts:
                time.sleep(min(20, 5 + attempt * 2))
        raise RuntimeError(f"rsync failed after {max_attempts} attempts for {label}")

    def check_existing_session(self) -> bool:
        try:
            res = self.run_colab_retry(["sessions"], retries=3, delay=5, timeout=60)
        except Exception as exc:
            self.log(f"[grab] pre-check sessions error: {exc}")
            return False
        out = (res.stdout or "") + "\n" + (res.stderr or "")
        if f"[{self.session.lower()}] " in out.lower():
            self.log(f"[grab] Adopting existing live session '{self.session}'")
            self._backup_session_snapshot()
            return True
        if self.session_backup_path.is_file():
            rebind = self._verify_and_rebind_session_server()
            if rebind.get("status") in ("rebound", "alive"):
                self.log(f"[grab] Rebound existing live session '{self.session}' from server assignment")
                return True
        return False

    def phase_grab_gpu(self) -> int:
        self.adopted_existing_session = False
        self.save_state(phase="GRABBING")
        if self.check_existing_session():
            self.adopted_existing_session = True
            self.save_state(acquired_at_utc=utc_now(), phase="ACQUIRED")
            return 0

        cmd = [
            "bash",
            GRAB_SH,
            "--session", self.session,
            "--gpu-list", str(self.args.gpu_list),
            "--interval", str(self.args.interval),
            "--max-attempts", str(self.args.max_attempts),
            "--min-vram-mib", str(self.args.min_vram_mib),
        ]
        self.log(f"[grab] Launching: {' '.join(cmd)}")
        proc = subprocess.Popen(
            cmd,
            env=self.env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
            start_new_session=True,
        )

        def _stop_watcher() -> None:
            while proc.poll() is None:
                if self.should_stop():
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                        time.sleep(3)
                        if proc.poll() is None:
                            os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        pass
                    return
                time.sleep(2)

        threading.Thread(target=_stop_watcher, daemon=True).start()
        assert proc.stdout is not None
        probe_count = 0
        for raw in proc.stdout:
            line = raw.rstrip("\r\n")
            if not line:
                continue
            self.log(f"[grab] {line}")
            updates: dict[str, Any] = {"last_grab_line": line}
            if "Attempt " in line and "requesting GPU=" in line:
                probe_count += 1
                updates["grab_probe_count"] = probe_count
            self.save_state(**updates)

        rc = proc.wait()
        if rc == 0:
            self._backup_session_snapshot()
            self.save_state(acquired_at_utc=utc_now(), phase="ACQUIRED")
            self.log("[grab] GPU acquired successfully!")
        elif self.should_stop():
            self.save_state(phase="STOPPED")
        else:
            self.save_state(phase=f"GRAB_ABORTED_RC_{rc}", error=f"grab_colab_g4.sh exited rc={rc}")
        return rc

    def _keepalive_loop(self) -> None:
        self.log(f"[keepalive] Started immortal heartbeat thread (interval={self.args.heartbeat_sec}s)")
        lost_streak = 0
        while not self.should_stop() and not self.vm_lost_event.is_set():
            guard_wait = seconds_to_wait_for_top_of_hour()
            if guard_wait > 0:
                self.log(f"[keepalive] Top-of-hour guard sleeping {guard_wait:.0f}s past :00:22")
                guard_until = time.monotonic() + guard_wait
                while time.monotonic() < guard_until and not self.should_stop() and not self.vm_lost_event.is_set():
                    time.sleep(min(1.0, max(0.1, guard_until - time.monotonic())))
                continue

            t0 = time.monotonic()
            cmd = self._build_safe_exec_cmd(["exec", "-s", self.session, "--timeout", "45", "-f", str(VM_HB_CELL)])
            if not self.exec_lock.acquire(timeout=2.0):
                time.sleep(10.0)
                continue
            try:
                try:
                    proc = self._run_proc_pg(cmd, timeout=75)
                    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
                except subprocess.TimeoutExpired:
                    combined = "KEEPALIVE_LOCAL_TIMEOUT"
                    proc = None
            finally:
                self.exec_lock.release()

            parsed_hb: dict[str, Any] | None = None
            for ln in combined.splitlines():
                if "AUTOPILOT_HB:" in ln:
                    try:
                        parsed_hb = json.loads(ln.split("AUTOPILOT_HB:", 1)[1].strip())
                    except json.JSONDecodeError:
                        pass

            if parsed_hb is not None:
                lost_streak = 0
                self.hb_count += 1
                self.latest_hb = parsed_hb
                self.save_state(
                    hb_count=self.hb_count,
                    last_hb_utc=parsed_hb.get("ts_utc") or utc_now(),
                    gpu_info=parsed_hb.get("gpu"),
                    hostname=parsed_hb.get("hostname"),
                    last_hb=parsed_hb,
                )
                self.log(
                    f"[hb #{self.hb_count}] gpu={parsed_hb.get('gpu')} | pip={parsed_hb.get('pip_rc')} "
                    f"hf={parsed_hb.get('hf_rc')} v4={parsed_hb.get('v4_rc')}(alive={parsed_hb.get('v4_alive')}) "
                    f"sft_sync={parsed_hb.get('synced_sft_steps')} dpo_sync={parsed_hb.get('synced_dpo_steps')} "
                    f"sft_merged={bool(parsed_hb.get('sft_merged_ready'))}"
                )
                self._export_colab_pull_auth()
                self._backup_session_snapshot()
            else:
                sig = evaluate_heartbeat_loss_signal(
                    combined,
                    session_name=self.session,
                    lost_streak=lost_streak,
                    rebind_fn=self._verify_and_rebind_session_server,
                    threshold=4,
                )
                lost_streak = int(sig["lost_streak"])
                kind = sig["kind"]
                if kind in ("rebound", "alive"):
                    self.log(f"[keepalive] Session verified/rebound from server assignment (status={kind})")
                elif kind == "server_error":
                    self.log(f"[keepalive] Exec lost signal but server assignment check erred; keeping lost_streak={lost_streak}")
                elif sig["vm_lost"]:
                    self.log(f"[keepalive] 4 consecutive confirmed_absent signals; marking VM_LOST_EXTERNALLY")
                    self.vm_lost_event.set()
                    self.save_state(phase="VM_LOST_EXTERNALLY", error="Colab runtime lost externally (4/4 confirmed)")
                    return
                elif kind in ("confirmed_absent", "lost_signal"):
                    self.log(f"[keepalive] Server confirmed session absent ({lost_streak}/4): {combined.strip()[:220]}")
                else:
                    self.log(f"[keepalive] Transient heartbeat error: {combined.strip()[:220]}")

            elapsed = time.monotonic() - t0
            end_at = time.monotonic() + max(5.0, float(self.args.heartbeat_sec) - elapsed)
            while time.monotonic() < end_at and not self.should_stop() and not self.vm_lost_event.is_set():
                time.sleep(min(2.0, max(0.2, end_at - time.monotonic())))

    def _export_colab_pull_auth(self) -> Path | None:
        auth_path = self.export_dir / ".colab_pull_auth.json"
        if not Path(COLAB_VENV_PY).is_file():
            return None
        py_code = (
            "import json; from colab_cli.state import StateStore; "
            f"s = StateStore().get({self.session!r}); "
            "assert s is not None and s.url and s.token; "
            "print(json.dumps({'base_url': s.url.rstrip('/'), 'token': s.token}))"
        )
        try:
            proc = subprocess.run(
                [COLAB_VENV_PY, "-c", py_code],
                env=self.env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return None
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
            auth_path.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(auth_path, payload)
            return auth_path
        except Exception:
            return None

    def _wait_for_first_hb(self, timeout_s: float = 120.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and not self.should_stop() and not self.vm_lost_event.is_set():
            if self.latest_hb:
                return
            time.sleep(2.0)

    def _launch_pip_on_vm(self) -> None:
        for attempt in range(1, 4):
            if self.should_stop() or self.vm_lost_event.is_set():
                raise RuntimeError("Stopped or VM lost during pip launch")
            res = self.run_colab_retry(
                ["exec", "-s", self.session, "--timeout", "60", "-f", str(VM_PIP_SCRIPT)],
                retries=5,
                delay=5,
                timeout=120,
            )
            if res.returncode == 0:
                return
            if attempt < 3:
                time.sleep(6)
        raise RuntimeError("Failed launching pip_setup on VM after 3 attempts")

    def _wait_for_pip(self) -> None:
        deadline = time.monotonic() + 1800.0
        while time.monotonic() < deadline and not self.should_stop() and not self.vm_lost_event.is_set():
            pip_rc = str(self.latest_hb.get("pip_rc") or "")
            pip_alive = bool(self.latest_hb.get("pip_alive"))
            if pip_rc == "0":
                return
            if pip_rc and pip_rc not in ("RUNNING", "0") and not pip_alive:
                raise RuntimeError(f"pip_setup failed rc={pip_rc}")
            time.sleep(15.0)
        raise RuntimeError("Timed out or lost VM waiting for pip_setup")

    def _push_code_and_tools_to_vm(self) -> None:
        self.rsync_transfer(
            srcs=[f"{SERVICE_DIR}/"],
            dst="root@colab-runtime:/content/game_data_flywheel/",
            label="push:code",
            rsync_path="mkdir -p /content/game_data_flywheel && rsync",
            extra_flags=["--exclude=__pycache__/", "--exclude=*.pyc", "--exclude=.pytest_cache/", "--exclude=data/", "--exclude=tmp/"],
        )
        self.rsync_transfer(
            srcs=[f"{LOCAL_BASALT_KIT_DIR}/"],
            dst="root@colab-runtime:/content/basalt_kit/",
            label="push:basalt_kit",
            rsync_path="mkdir -p /content/basalt_kit && rsync",
            extra_flags=["--exclude=__pycache__/", "--exclude=*.pyc"],
        )
        if LOCAL_RCLONE_CONF.is_file():
            creds = extract_oauth_json_from_rclone_conf(LOCAL_RCLONE_CONF, "gdrive_rw")
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".gdrive_oauth.json", delete=False) as tf:
                json.dump(creds, tf, indent=2)
                tmp_oauth = Path(tf.name)
            try:
                try:
                    os.chmod(tmp_oauth, 0o600)
                except OSError:
                    pass
                self.rsync_transfer(
                    srcs=[str(tmp_oauth)],
                    dst="root@colab-runtime:/content/.gdrive_oauth.json",
                    label="push:gdrive_oauth",
                    extra_flags=["--chmod=F600"],
                    max_attempts=6,
                )
            finally:
                tmp_oauth.unlink(missing_ok=True)

    def _launch_gpu_warmer_on_vm(self) -> None:
        warmer_code = r'''
import os, subprocess, sys
from pathlib import Path
pid_f = Path("/content/gpu_warmer.pid")
stop_f = Path("/content/gpu_warmer.stop")
stop_f.unlink(missing_ok=True)
if pid_f.is_file():
    old_p = pid_f.read_text().strip()
    if old_p.isdigit() and Path(f"/proc/{old_p}").is_dir():
        print(f"GPU_WARMER_ALREADY_RUNNING pid={old_p}", flush=True)
        raise SystemExit(0)
script = """#!/usr/bin/env python3
import time
from pathlib import Path
stop_f = Path("/content/gpu_warmer.stop")
try:
    import torch
    if torch.cuda.is_available():
        hold = torch.zeros((4096, 8192), dtype=torch.float16, device="cuda")
        a = torch.ones((256, 256), dtype=torch.float16, device="cuda")
        b = torch.ones((256, 256), dtype=torch.float16, device="cuda")
        t_end = time.monotonic() + 5400.0
        while not stop_f.is_file() and time.monotonic() < t_end:
            c = a @ b
            torch.cuda.synchronize()
            del c
            for _ in range(15):
                if stop_f.is_file():
                    break
                time.sleep(1.0)
        del hold, a, b
        torch.cuda.empty_cache()
except Exception as exc:
    print(f"GPU_WARMER_WARN:{exc}", flush=True)
"""
Path("/content/run_gpu_warmer.py").write_text(script)
lf = Path("/content/gpu_warmer.log").open("w")
proc = subprocess.Popen([sys.executable, "-u", "/content/run_gpu_warmer.py"], stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, cwd="/content")
pid_f.write_text(str(proc.pid))
print(f"LAUNCHED_GPU_WARMER pid={proc.pid}", flush=True)
'''
        try:
            out = self.exec_vm_code(warmer_code, label="launch_gpu_warmer", exec_timeout=45, wall_timeout=75, max_attempts=2)
            self.log(f"[bootstrap] {out.strip().splitlines()[-1] if out.strip() else 'GPU warmer started'}")
        except Exception as exc:
            self.log(f"[bootstrap] Non-fatal GPU warmer launch warning: {exc}")

    def _stop_gpu_warmer_on_vm(self) -> None:
        stop_code = r'''
import os, signal, time
from pathlib import Path
Path("/content/gpu_warmer.stop").write_text("stop")
pid_f = Path("/content/gpu_warmer.pid")
if pid_f.is_file():
    p = pid_f.read_text().strip()
    if p.isdigit():
        pid = int(p)
        for _ in range(16):
            if not Path(f"/proc/{pid}").is_dir():
                break
            time.sleep(0.5)
        if Path(f"/proc/{pid}").is_dir():
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
print("GPU_WARMER_STOPPED", flush=True)
'''
        try:
            self.exec_vm_code(stop_code, label="stop_gpu_warmer", exec_timeout=30, wall_timeout=50, max_attempts=2)
        except Exception as exc:
            self.log(f"[bootstrap] Non-fatal GPU warmer stop warning: {exc}")

    def _launch_parallel_bundle_pull_on_vm(self) -> None:
        if not self.bundle_tar.is_file() or not LOCAL_RCLONE_CONF.is_file():
            return
        exp_bytes = int(self.bundle_tar.stat().st_size)
        exp_sha = sha256_file(self.bundle_tar)
        bg_code = f"""
import os, subprocess, sys
from pathlib import Path
pid_f = Path("/content/bundle_pull.pid")
rc_f = Path("/content/bundle_pull.rc")
if pid_f.is_file():
    old_p = pid_f.read_text().strip()
    if old_p.isdigit() and Path(f"/proc/{{old_p}}").is_dir():
        print(f"BUNDLE_PULL_ALREADY_RUNNING pid={{old_p}}", flush=True)
        raise SystemExit(0)
rc_f.unlink(missing_ok=True)
runner = '''#!/usr/bin/env python3
import hashlib, os, sys, traceback
from pathlib import Path
rc_path = Path("/content/bundle_pull.rc")
rc = 1
try:
    sys.path.insert(0, "/content/game_data_flywheel")
    from colab.gdrive_rest_client import GDriveRestClient
    dst = Path({self.remote_bundle_path!r})
    def _sha(p):
        h = hashlib.sha256()
        with p.open("rb") as f:
            for b in iter(lambda: f.read(16 << 20), b""):
                h.update(b)
        return h.hexdigest()
    if dst.is_file() and dst.stat().st_size == {exp_bytes} and _sha(dst) == {exp_sha!r}:
        print("DRIVE_BUNDLE_ALREADY_PRESENT_VERIFIED", flush=True)
        rc = 0
    else:
        oauth_p = Path("/content/.gdrive_oauth.json")
        if oauth_p.is_file():
            os.chmod(oauth_p, 0o600)
        client = GDriveRestClient(oauth_p)
        client.download_file({self.remote_drive_bundle!r}, dst, expected_size={exp_bytes})
        got_sha = _sha(dst)
        assert dst.stat().st_size == {exp_bytes} and got_sha == {exp_sha!r}, f"Bundle verify mismatch sha={{got_sha}}"
        print("DRIVE_BUNDLE_PULL_OK", flush=True)
        rc = 0
except BaseException:
    traceback.print_exc()
    rc = 1
finally:
    rc_path.write_text(str(rc))
'''
Path("/content/run_bundle_pull.py").write_text(runner)
lf = Path("/content/bundle_pull.log").open("w")
proc = subprocess.Popen([sys.executable, "-u", "/content/run_bundle_pull.py"], stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, cwd="/content")
pid_f.write_text(str(proc.pid))
print(f"LAUNCHED_PARALLEL_BUNDLE_PULL pid={{proc.pid}}", flush=True)
"""
        try:
            out = self.exec_vm_code(bg_code, label="launch_parallel_bundle_pull", exec_timeout=60, wall_timeout=90, max_attempts=2)
            self.log(f"[bootstrap] {out.strip().splitlines()[-1] if out.strip() else 'Parallel bundle pull launched'}")
        except Exception as exc:
            self.log(f"[bootstrap] Non-fatal parallel bundle pull launch warning: {exc}")

    def _run_hf_prestage(self) -> None:
        hf_code = r'''
import os, subprocess, sys
from pathlib import Path
if Path("/content/hf_models/Qwen4-35B-A3B-FP8/config.json").is_file() and Path("/content/hf_models/Qwen4-35B-A3B-Dflash2/config.json").is_file() and Path("/content/hf_models/Qwen4-35B-A3B-dmtp/config.json").is_file():
    Path("/content/hf_prestage.rc").write_text("0")
    print("HF_PRESTAGE_ALREADY_DONE", flush=True)
    raise SystemExit(0)
dl = """import os
from pathlib import Path
from huggingface_hub import snapshot_download
os.environ["HF_HUB_DISABLE_XET"] = "1"
rc = 1
try:
    for repo, dst in (
        ("Qwen/Qwen4-35B-A3B-FP8", "/content/hf_models/Qwen4-35B-A3B-FP8"),
        ("RadixArk/Qwen4-35B-A3B-Dflash2", "/content/hf_models/Qwen4-35B-A3B-Dflash2"),
        ("Piggy12/Qwen4-35B-A3B-dmtp", "/content/hf_models/Qwen4-35B-A3B-dmtp"),
    ):
        Path(dst).mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=repo, local_dir=dst)
    rc = 0
finally:
    Path("/content/hf_prestage.rc").write_text(str(rc))
"""
Path("/content/run_hf_prestage.py").write_text(dl)
lf = Path("/content/hf_prestage.log").open("w")
proc = subprocess.Popen([sys.executable, "-u", "/content/run_hf_prestage.py"], stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, cwd="/content")
Path("/content/hf_prestage.pid").write_text(str(proc.pid))
print(f"LAUNCHED_HF_PRESTAGE pid={proc.pid}", flush=True)
'''
        out = self.exec_vm_code(hf_code, label="hf_prestage")
        if "HF_PRESTAGE_ALREADY_DONE" in out:
            return
        deadline = time.monotonic() + 2400.0
        while time.monotonic() < deadline and not self.should_stop() and not self.vm_lost_event.is_set():
            hf_rc = str(self.latest_hb.get("hf_rc") or "")
            hf_alive = bool(self.latest_hb.get("hf_alive"))
            if hf_rc == "0":
                return
            if hf_rc and hf_rc not in ("RUNNING", "0") and not hf_alive:
                raise RuntimeError(f"HF prestage exited rc={hf_rc}")
            time.sleep(20.0)
        raise RuntimeError("HF prestage interrupted or timed out")

    def _wait_for_bundle_ready(self, poll_sec: float = 15.0) -> None:
        ready, info = is_bundle_ready_with_sidecar(self.bundle_tar)
        if ready:
            return
        self.save_state(phase="WAITING_FOR_BUNDLE", waiting_bundle_path=str(self.bundle_tar))
        self.log(
            f"[bootstrap] VM pre-warmed; waiting for verified bundle + .sha256 at {self.bundle_tar} "
            f"(reason={info})"
        )
        last_mirror = time.monotonic()
        while not self.should_stop():
            if self.vm_lost_event.is_set():
                raise RuntimeError("VM lost while waiting for bundle")
            ready, info = is_bundle_ready_with_sidecar(self.bundle_tar)
            if ready:
                self.log(f"[bootstrap] Verified bundle + .sha256 ready ({info[:16]}...); proceeding to stage")
                return
            if time.monotonic() - last_mirror >= 300.0:
                self.mirror_log_to_export()
                last_mirror = time.monotonic()
            sleep_until = time.monotonic() + max(1.0, float(poll_sec))
            while time.monotonic() < sleep_until and not self.should_stop() and not self.vm_lost_event.is_set():
                time.sleep(min(2.0, max(0.1, sleep_until - time.monotonic())))
        if self.vm_lost_event.is_set():
            raise RuntimeError("VM lost while waiting for bundle")

    def _stage_bundle_and_restore_checkpoints(self) -> dict[str, Any]:
        exp_bytes = int(self.bundle_tar.stat().st_size)
        exp_sha = sha256_file(self.bundle_tar)
        drive_bundle_code = f"""
import hashlib, importlib, os, sys, time
from pathlib import Path
oauth_p = Path("/content/.gdrive_oauth.json")
if oauth_p.is_file():
    os.chmod(oauth_p, 0o600)
if "/content/game_data_flywheel" not in sys.path:
    sys.path.insert(0, "/content/game_data_flywheel")
for _mod_name in [m for m in list(sys.modules) if m == "colab" or m.startswith("colab.") or m == "flywheel" or m.startswith("flywheel.")]:
    sys.modules.pop(_mod_name, None)
importlib.invalidate_caches()
from colab.gdrive_rest_client import GDriveRestClient
dst_tar = Path({self.remote_bundle_path!r})
def _sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""):
            h.update(b)
    return h.hexdigest()
pid_f = Path("/content/bundle_pull.pid")
rc_f = Path("/content/bundle_pull.rc")
if pid_f.is_file():
    bp = pid_f.read_text().strip()
    if bp.isdigit() and Path(f"/proc/{{bp}}").is_dir():
        deadline = time.monotonic() + 720.0
        while Path(f"/proc/{{bp}}").is_dir() and not rc_f.is_file() and time.monotonic() < deadline:
            time.sleep(3.0)
if dst_tar.is_file() and dst_tar.stat().st_size == {exp_bytes} and _sha(dst_tar) == {exp_sha!r}:
    print("DRIVE_BUNDLE_ALREADY_PRESENT_VERIFIED", flush=True)
else:
    client = GDriveRestClient(oauth_p)
    client.download_file({self.remote_drive_bundle!r}, dst_tar, expected_size={exp_bytes})
    assert dst_tar.stat().st_size == {exp_bytes} and _sha(dst_tar) == {exp_sha!r}, "Remote bundle verification failed"
    print("DRIVE_BUNDLE_PULL_OK", flush=True)
"""
        drive_ok = False
        if LOCAL_RCLONE_CONF.is_file():
            try:
                dl_out = self.exec_vm_code(drive_bundle_code, label="drive_pull_bundle", exec_timeout=900, wall_timeout=1000, max_attempts=3)
                drive_ok = "DRIVE_BUNDLE_PULL_OK" in dl_out or "DRIVE_BUNDLE_ALREADY_PRESENT_VERIFIED" in dl_out
            except Exception as exc:
                self.log(f"[bootstrap] Fast Drive REST bundle pull failed ({exc}); falling back to rsync over SSH")

        if not drive_ok:
            self.rsync_transfer(
                srcs=[str(self.bundle_tar)],
                dst=f"root@colab-runtime:{self.remote_bundle_path}",
                label=f"push:{self.bundle_tar.name}",
                max_attempts=15,
                io_timeout=120,
                wall_timeout=900,
            )

        restore_code = f"""
import hashlib, importlib, json, os, shutil, signal, sys, time
from pathlib import Path

def _cmdline_has_sync(pid_s: str) -> bool:
    cp = Path(f"/proc/{{pid_s}}/cmdline")
    if not cp.is_file():
        return False
    try:
        return "v4_5_checkpoint_sync.py" in cp.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return False

def _kill_pid(pid_s: str, stop_file: Path | None = None) -> None:
    if not pid_s.isdigit():
        return
    if stop_file is not None:
        try:
            stop_file.write_text("lineage_handoff")
        except OSError:
            pass
    try:
        os.kill(int(pid_s), signal.SIGTERM)
    except ProcessLookupError:
        return
    except OSError as exc:
        if Path(f"/proc/{{pid_s}}").is_dir() and _cmdline_has_sync(pid_s):
            raise RuntimeError(f"Failed to terminate stale sync watcher pid={{pid_s}}: {{exc}}") from exc
        return
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and Path(f"/proc/{{pid_s}}").is_dir() and _cmdline_has_sync(pid_s):
        time.sleep(0.25)
    if Path(f"/proc/{{pid_s}}").is_dir() and _cmdline_has_sync(pid_s):
        try:
            os.kill(int(pid_s), signal.SIGKILL)
        except ProcessLookupError:
            return
        except OSError as exc:
            if Path(f"/proc/{{pid_s}}").is_dir() and _cmdline_has_sync(pid_s):
                raise RuntimeError(f"Failed to SIGKILL stale sync watcher pid={{pid_s}}: {{exc}}") from exc
            return
        kill_deadline = time.monotonic() + 3.0
        while time.monotonic() < kill_deadline and Path(f"/proc/{{pid_s}}").is_dir() and _cmdline_has_sync(pid_s):
            time.sleep(0.1)
    if Path(f"/proc/{{pid_s}}").is_dir() and _cmdline_has_sync(pid_s):
        raise RuntimeError(f"Failed to terminate stale sync watcher pid={{pid_s}}")

# P1-01: Stop and confirm exit of ANY stale/other-lineage watcher BEFORE cleaning work_root or restoring checkpoints!
target_pid_f = Path({self.vm_sync_pid!r})
state_f = Path({self.vm_sync_state!r})
stop_f = Path({self.vm_sync_stop!r})
for cand_pid_f in [Path("/content/v4_5_gdrive_sync.pid"), *sorted(Path("/content").glob("v4_sync_*.pid"))]:
    if not cand_pid_f.is_file() or cand_pid_f == target_pid_f:
        continue
    old_p = cand_pid_f.read_text().strip()
    if old_p.isdigit() and Path(f"/proc/{{old_p}}").is_dir() and _cmdline_has_sync(old_p):
        _kill_pid(old_p)
    cand_pid_f.unlink(missing_ok=True)
if target_pid_f.is_file():
    old_p = target_pid_f.read_text().strip()
    if old_p.isdigit() and Path(f"/proc/{{old_p}}").is_dir() and _cmdline_has_sync(old_p):
        st = {{}}
        if state_f.is_file():
            try:
                st = json.loads(state_f.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                st = {{}}
        if not (
            isinstance(st, dict)
            and int(st.get("pid") or -1) == int(old_p)
            and st.get("lineage_id") == {self.lineage_id!r}
            and st.get("work_root") == {self.work_root!r}
            and st.get("remote_dir") == {self.remote_drive_run_dir.rstrip("/")!r}
        ):
            _kill_pid(old_p, stop_f)
            state_f.unlink(missing_ok=True)
            target_pid_f.unlink(missing_ok=True)

active_cfg = {{
    "work_root": {self.work_root!r},
    "lineage_id": {self.lineage_id!r},
    "run_nonce": "",
    "run_pid_file": {self.vm_run_pid!r},
    "run_rc_file": {self.vm_run_rc!r},
    "run_log_file": {self.vm_run_log!r},
    "sync_state_file": {self.vm_sync_state!r},
}}
tmp_act = Path("/content/.airi_v4_active_run.json.tmp")
tmp_act.write_text(json.dumps(active_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
os.replace(tmp_act, Path("/content/.airi_v4_active_run.json"))
Path("/content/.airi_v4_work_root").write_text({self.work_root!r}, encoding="utf-8")
run_pid_p = Path({self.vm_run_pid!r})
run_pid = run_pid_p.read_text().strip() if run_pid_p.is_file() else ""
run_alive = run_pid.isdigit() and Path(f"/proc/{{run_pid}}").is_dir()
if not run_alive:
    Path({self.vm_run_rc!r}).unlink(missing_ok=True)
oauth_p = Path("/content/.gdrive_oauth.json")
if oauth_p.is_file():
    os.chmod(oauth_p, 0o600)
if "/content/game_data_flywheel" not in sys.path:
    sys.path.insert(0, "/content/game_data_flywheel")
for _mod_name in [m for m in list(sys.modules) if m == "colab" or m.startswith("colab.") or m == "flywheel" or m.startswith("flywheel.")]:
    sys.modules.pop(_mod_name, None)
importlib.invalidate_caches()
from colab.gdrive_rest_client import GOOGLE_DRIVE_REST_TOKEN, GDriveRestClient, make_gdrive_rest_runner
from colab.run_qwen4_v4_atomic import _purge_work_root_training_state
from colab.v4_5_checkpoint_sync import restore_remote_resume_plan, verify_or_bind_remote_lineage_bundle
work_root_p = Path({self.work_root!r})
work_root_p.mkdir(parents=True, exist_ok=True)
owner_p = work_root_p / ".lineage_owner.json"
existing_owner = None
if owner_p.is_file():
    try:
        odata = json.loads(owner_p.read_text(encoding="utf-8", errors="replace"))
        if isinstance(odata, dict):
            existing_owner = str(odata.get("lineage_id") or "").strip() or None
    except Exception:
        existing_owner = "__corrupt__"
if existing_owner != {self.lineage_id!r}:
    _purge_work_root_training_state(work_root_p)
bundle_p = Path({self.remote_bundle_path!r})
h = hashlib.sha256()
with bundle_p.open("rb") as f:
    for b in iter(lambda: f.read(16 << 20), b""):
        h.update(b)
assert bundle_p.stat().st_size == {exp_bytes}, f"Bundle size mismatch: {{bundle_p.stat().st_size}} != {exp_bytes}"
assert h.hexdigest() == {exp_sha!r}, f"Bundle SHA mismatch: {{h.hexdigest()}} != {exp_sha!r}"
client = GDriveRestClient(oauth_p)
rest_runner = make_gdrive_rest_runner(client)
verify_or_bind_remote_lineage_bundle(
    GOOGLE_DRIVE_REST_TOKEN,
    {self.remote_drive_run_dir!r},
    lineage_id={self.lineage_id!r},
    bundle_name={self.bundle_tar.name!r},
    bundle_sha256={exp_sha!r},
    bundle_bytes={exp_bytes},
    work_root={self.work_root!r},
    runner=rest_runner,
)
plan = restore_remote_resume_plan(
    GOOGLE_DRIVE_REST_TOKEN,
    {self.remote_drive_run_dir!r},
    work_root_p,
    runner=rest_runner,
)
if str(plan.get("action") or "") == "fresh_start":
    _purge_work_root_training_state(work_root_p)
elif str(plan.get("action") or "") != "already_completed":
    for _rf in ("ready_adapter.json", "ready_basalt.json", "ready_eval.json"):
        (work_root_p / _rf).unlink(missing_ok=True)
    (work_root_p / "eval" / "ready_eval.json").unlink(missing_ok=True)
    if str(plan.get("action") or "") != "resume_dpo" or not (work_root_p / "merged_sft_fp8" / "config.json").is_file():
        (work_root_p / "ready_sft_merged.json").unlink(missing_ok=True)
tmp_owner = owner_p.with_name(".lineage_owner.json.tmp")
tmp_owner.write_text(json.dumps({{"lineage_id": {self.lineage_id!r}, "bundle_sha256": {exp_sha!r}}}, ensure_ascii=False, indent=2), encoding="utf-8")
os.replace(tmp_owner, owner_p)
print("RESUME_PLAN:" + json.dumps(plan, ensure_ascii=False), flush=True)
"""
        out = self.exec_vm_code(restore_code, label="stage_and_restore", exec_timeout=1800, wall_timeout=1900, max_attempts=3)
        plan: dict[str, Any] = {"action": "fresh_start"}
        for ln in out.splitlines():
            if "RESUME_PLAN:" in ln:
                plan = json.loads(ln.split("RESUME_PLAN:", 1)[1].strip())
        self.save_state(resume_plan=plan)
        self.log(f"[resume] Resolved plan on VM: {json.dumps(plan, ensure_ascii=False)}")

        # Launch lineage-isolated atomic Drive sync watcher & verify binding before training
        sync_code = f"""
import json, os, signal, subprocess, sys, time
from pathlib import Path

def _cmdline_has_sync(pid_s: str) -> bool:
    cp = Path(f"/proc/{{pid_s}}/cmdline")
    if not cp.is_file():
        return False
    try:
        return "v4_5_checkpoint_sync.py" in cp.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return False

def _kill_pid(pid_s: str, stop_file: Path | None = None) -> None:
    if not pid_s.isdigit():
        return
    if stop_file is not None:
        try:
            stop_file.write_text("lineage_handoff")
        except OSError:
            pass
    try:
        os.kill(int(pid_s), signal.SIGTERM)
    except ProcessLookupError:
        return
    except OSError as exc:
        if Path(f"/proc/{{pid_s}}").is_dir() and _cmdline_has_sync(pid_s):
            raise RuntimeError(f"Failed to terminate stale sync watcher pid={{pid_s}}: {{exc}}") from exc
        return
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and Path(f"/proc/{{pid_s}}").is_dir() and _cmdline_has_sync(pid_s):
        time.sleep(0.25)
    if Path(f"/proc/{{pid_s}}").is_dir() and _cmdline_has_sync(pid_s):
        try:
            os.kill(int(pid_s), signal.SIGKILL)
        except ProcessLookupError:
            return
        except OSError as exc:
            if Path(f"/proc/{{pid_s}}").is_dir() and _cmdline_has_sync(pid_s):
                raise RuntimeError(f"Failed to SIGKILL stale sync watcher pid={{pid_s}}: {{exc}}") from exc
            return
        kill_deadline = time.monotonic() + 3.0
        while time.monotonic() < kill_deadline and Path(f"/proc/{{pid_s}}").is_dir() and _cmdline_has_sync(pid_s):
            time.sleep(0.1)
    if Path(f"/proc/{{pid_s}}").is_dir() and _cmdline_has_sync(pid_s):
        raise RuntimeError(f"Failed to terminate stale sync watcher pid={{pid_s}}")

# Stop any stale/legacy watchers from other lineages or work_roots
target_pid_f = Path({self.vm_sync_pid!r})
state_f = Path({self.vm_sync_state!r})
stop_f = Path({self.vm_sync_stop!r})
for cand_pid_f in [Path("/content/v4_5_gdrive_sync.pid"), *sorted(Path("/content").glob("v4_sync_*.pid"))]:
    if not cand_pid_f.is_file() or cand_pid_f == target_pid_f:
        continue
    old_p = cand_pid_f.read_text().strip()
    if old_p.isdigit() and Path(f"/proc/{{old_p}}").is_dir() and _cmdline_has_sync(old_p):
        _kill_pid(old_p)
    cand_pid_f.unlink(missing_ok=True)

alive = False
if target_pid_f.is_file():
    old_p = target_pid_f.read_text().strip()
    if old_p.isdigit() and Path(f"/proc/{{old_p}}").is_dir() and _cmdline_has_sync(old_p):
        st = {{}}
        if state_f.is_file():
            try:
                st = json.loads(state_f.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                st = {{}}
        if (
            isinstance(st, dict)
            and int(st.get("pid") or -1) == int(old_p)
            and st.get("lineage_id") == {self.lineage_id!r}
            and st.get("work_root") == {self.work_root!r}
            and st.get("remote_dir") == {self.remote_drive_run_dir.rstrip("/")!r}
        ):
            alive = True
        else:
            _kill_pid(old_p, stop_f)
            state_f.unlink(missing_ok=True)
            target_pid_f.unlink(missing_ok=True)

if not alive:
    stop_f.unlink(missing_ok=True)
    state_f.unlink(missing_ok=True)
    env = os.environ.copy()
    env["AIRI_V4_5_REMOTE_DIR"] = {self.remote_drive_run_dir!r}
    env["AIRI_V4_5_LINEAGE_ID"] = {self.lineage_id!r}
    env["AIRI_V4_WORK_ROOT"] = {self.work_root!r}
    env["AIRI_GDRIVE_OAUTH_JSON"] = "/content/.gdrive_oauth.json"
    lf = open({self.vm_sync_log!r}, "a")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "/content/game_data_flywheel/colab/v4_5_checkpoint_sync.py",
            "--mode", "watch",
            "--work-root", {self.work_root!r},
            "--remote-dir", {self.remote_drive_run_dir!r},
            "--lineage-id", {self.lineage_id!r},
            "--run-log", {self.vm_run_log!r},
            "--state-file", {self.vm_sync_state!r},
            "--stop-file", {self.vm_sync_stop!r},
        ],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    target_pid_f.write_text(str(proc.pid))
    ready_deadline = time.monotonic() + 20.0
    ready_ok = False
    while time.monotonic() < ready_deadline:
        assert Path(f"/proc/{{proc.pid}}").is_dir(), "Sync watcher exited prematurely"
        if state_f.is_file():
            try:
                st = json.loads(state_f.read_text(encoding="utf-8", errors="replace"))
                if (
                    isinstance(st, dict)
                    and int(st.get("pid") or -1) == int(proc.pid)
                    and st.get("lineage_id") == {self.lineage_id!r}
                    and st.get("work_root") == {self.work_root!r}
                    and st.get("remote_dir") == {self.remote_drive_run_dir.rstrip("/")!r}
                ):
                    ready_ok = True
                    break
            except Exception:
                pass
        time.sleep(0.5)
    assert ready_ok, f"Sync watcher did not initialize matching state at {{state_f}}"
    print(f"GDRIVE_SYNC_VERIFIED pid={{proc.pid}} lineage={self.lineage_id}", flush=True)
else:
    print(f"GDRIVE_SYNC_REUSED pid={{target_pid_f.read_text().strip()}} lineage={self.lineage_id}", flush=True)
"""
        self.exec_vm_code(sync_code, label="launch_gdrive_sync")
        return plan

    def phase_launch_v4(self, resume_plan: dict[str, Any]) -> None:
        self._reset_pulled_state()
        self.run_nonce = f"{self.run_id}_{uuid.uuid4().hex[:8]}"
        self.save_state(phase="TRAINING_AND_EXPORTING", run_nonce=self.run_nonce)
        cmd_list = build_v4_5_launch_command(
            bundle_tar=self.remote_bundle_path,
            work_root=self.work_root,
            eval_max_samples=int(self.args.eval_max_samples),
            model_name=self.model_name,
            lineage_id=self.lineage_id,
            resume_plan=resume_plan,
            python_exe="/usr/bin/python3",
        )
        native_line = (
            '    env["AIRI_QWEN4_ALLOW_NATIVE_FP8_SM120"] = "1"'
            if self.args.allow_native_fp8_sm120
            else ""
        )
        plan_action = str((resume_plan or {}).get("action") or "fresh_start")
        launch_code = f"""
import json, os, subprocess, sys, time
from pathlib import Path
work_root_p = Path({self.work_root!r})
for _rf in ("ready_adapter.json", "ready_basalt.json", "ready_eval.json"):
    (work_root_p / _rf).unlink(missing_ok=True)
(work_root_p / "eval" / "ready_eval.json").unlink(missing_ok=True)
if {plan_action != "resume_dpo"!r} or not (work_root_p / "merged_sft_fp8" / "config.json").is_file():
    (work_root_p / "ready_sft_merged.json").unlink(missing_ok=True)
active_cfg = {{
    "work_root": {self.work_root!r},
    "lineage_id": {self.lineage_id!r},
    "run_nonce": {self.run_nonce!r},
    "run_pid_file": {self.vm_run_pid!r},
    "run_rc_file": {self.vm_run_rc!r},
    "run_log_file": {self.vm_run_log!r},
    "sync_state_file": {self.vm_sync_state!r},
}}
tmp_act = Path("/content/.airi_v4_active_run.json.tmp")
tmp_act.write_text(json.dumps(active_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
os.replace(tmp_act, Path("/content/.airi_v4_active_run.json"))
pid_file = Path({self.vm_run_pid!r})
rc_file = Path({self.vm_run_rc!r})
log_file = Path({self.vm_run_log!r})
sup_file = Path({f"/content/run_v4_{self.lineage_slug}_job.py"!r})
if rc_file.is_file():
    rc_file.unlink()
sup_code = '''#!/usr/bin/env python3
import os, subprocess, sys, traceback
from pathlib import Path
RC_PATH = Path({self.vm_run_rc!r})
def main():
    env = os.environ.copy()
    env["HF_HUB_DISABLE_XET"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"
    env["AIRI_V4_WORK_ROOT"] = {self.work_root!r}
    env["AIRI_V4_5_LINEAGE_ID"] = {self.lineage_id!r}
    env["AIRI_V4_RUN_NONCE"] = {self.run_nonce!r}
{native_line}
    cmd = {json.dumps(cmd_list)}
    print("CMD:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, cwd="/content/game_data_flywheel", env=env, check=False)
    return int(res.returncode)
if __name__ == "__main__":
    rc = 1
    try:
        rc = main()
    except BaseException as exc:
        traceback.print_exc()
        rc = getattr(exc, "returncode", 1) or 1
    finally:
        RC_PATH.write_text(str(rc))
    raise SystemExit(rc)
'''
sup_file.write_text(sup_code)
with log_file.open("a", buffering=1) as lf:
    proc = subprocess.Popen([sys.executable, "-u", str(sup_file)], stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, cwd="/content")
pid_file.write_text(str(proc.pid))
print(f"LAUNCHED_V4_JOB pid={{proc.pid}} nonce={self.run_nonce}", flush=True)
"""
        out = self.exec_vm_code(launch_code, label="launch_v4_5")
        self.latest_hb = {}
        self.log(f"[v4_5] {out.strip().splitlines()[-1] if out.strip() else 'LAUNCHED'}")

    def _pull_adapter(self, sentinel: dict[str, Any]) -> None:
        remote_tar = str(sentinel.get("adapter_tar") or "")
        expected_bytes = int(sentinel.get("adapter_tar_bytes") or 0)
        expected_sha = str(sentinel.get("adapter_tar_sha256") or "")
        if not remote_tar:
            return
        self.export_dir.mkdir(parents=True, exist_ok=True)
        local_tar = self.export_dir / Path(remote_tar).name
        self.rsync_transfer(
            srcs=[f"root@colab-runtime:{remote_tar}", f":{self.work_root}/ready_adapter.json"],
            dst=f"{self.export_dir}/",
            label="pull:adapter",
            max_attempts=15,
            io_timeout=120,
            wall_timeout=900,
        )
        actual_bytes = local_tar.stat().st_size if local_tar.is_file() else -1
        actual_sha = sha256_file(local_tar) if local_tar.is_file() else ""
        if (expected_bytes > 0 and actual_bytes != expected_bytes) or (expected_sha and actual_sha != expected_sha):
            raise RuntimeError(f"Adapter verification failed: bytes={actual_bytes}/{expected_bytes}, sha={actual_sha}/{expected_sha}")
        with self.state_lock:
            self.state["pulled"]["adapter_verified"] = True
            self.state["pulled"]["adapter_path"] = str(local_tar)
            self.state["pulled"]["adapter_sha256"] = actual_sha
        self.save_state()

    def _pull_basalt(self, sentinel: dict[str, Any]) -> None:
        remote_basalt = str(sentinel.get("out_basalt") or "")
        expected_bytes = int(sentinel.get("bytes") or 0)
        expected_sha = str(sentinel.get("sha256") or "")
        if not remote_basalt:
            return
        self.export_dir.mkdir(parents=True, exist_ok=True)
        local_basalt = self.export_dir / Path(remote_basalt).name
        http_ok = False
        auth_path = self._export_colab_pull_auth()
        if auth_path is not None and PARALLEL_PULL_PY.is_file() and expected_bytes > 0 and expected_sha:
            cmd = [
                sys.executable, "-u", str(PARALLEL_PULL_PY),
                "--win-pull", "--workers", "16", "--chunk-size", "8388608",
                "--expected-bytes", str(expected_bytes), "--expected-sha", expected_sha,
                "--auth-file", str(auth_path), "--remote-path", remote_basalt.lstrip("/"),
                "--out", str(local_basalt), "--state", str(self.export_dir / ".basalt_pull_state.json"),
                "--log-file", str(self.export_dir / "parallel_pull.log"),
            ]
            proc = subprocess.Popen(cmd, env=self.env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
            assert proc.stdout is not None
            for raw in proc.stdout:
                if raw.strip():
                    self.log(f"[pull:http] {raw.rstrip()}")
            http_ok = proc.wait() == 0
            auth_path.unlink(missing_ok=True)
        if not http_ok:
            self.rsync_transfer(srcs=[f"root@colab-runtime:{remote_basalt}"], dst=f"{self.export_dir}/", label="pull:basalt", extra_flags=["--append"], max_attempts=30, io_timeout=180, wall_timeout=1800)
        actual_bytes = local_basalt.stat().st_size if local_basalt.is_file() else -1
        actual_sha = sha256_file(local_basalt) if local_basalt.is_file() else ""
        if (expected_bytes > 0 and actual_bytes != expected_bytes) or (expected_sha and actual_sha != expected_sha):
            raise RuntimeError(f".basalt verification failed: bytes={actual_bytes}/{expected_bytes}, sha={actual_sha}/{expected_sha}")
        with self.state_lock:
            self.state["pulled"]["basalt_verified"] = True
            self.state["pulled"]["basalt_path"] = str(local_basalt)
            self.state["pulled"]["basalt_bytes"] = actual_bytes
            self.state["pulled"]["basalt_sha256"] = actual_sha
        self.save_state()

    def _pull_eval_and_logs(self) -> bool:
        (self.export_dir / "eval").mkdir(parents=True, exist_ok=True)
        eval_sync_ok = True
        try:
            self.rsync_transfer(
                srcs=[f"root@colab-runtime:{self.work_root}/eval/"],
                dst=f"{self.export_dir / 'eval'}/",
                label="pull:eval_dir",
                max_attempts=6,
                io_timeout=120,
                wall_timeout=300,
            )
        except Exception as exc:
            eval_sync_ok = False
            self.log(f"[pull:eval] Warning pulling eval dir: {exc}")

        ready_eval_sync_ok = True
        try:
            self.rsync_transfer(
                srcs=[f"root@colab-runtime:{self.work_root}/ready_eval.json"],
                dst=f"{self.export_dir}/",
                label="pull:ready_eval",
                max_attempts=6,
                io_timeout=120,
                wall_timeout=300,
            )
        except Exception as exc:
            ready_eval_sync_ok = False
            self.log(f"[pull:eval] Warning pulling ready_eval.json: {exc}")

        for remote_file, label in (
            (self.vm_run_log, "pull:v4_run_log"),
            (self.vm_sync_state, "pull:gdrive_sync_state"),
        ):
            try:
                self.rsync_transfer(
                    srcs=[f"root@colab-runtime:{remote_file}"],
                    dst=f"{self.export_dir}/",
                    label=label,
                    max_attempts=6,
                    io_timeout=120,
                    wall_timeout=300,
                )
            except Exception as exc:
                self.log(f"[pull:eval] Warning pulling {remote_file}: {exc}")

        eval_verified = False
        ready_eval_local = self.export_dir / "ready_eval.json"
        if eval_sync_ok and ready_eval_sync_ok and ready_eval_local.is_file():
            try:
                ev_payload = json.loads(ready_eval_local.read_text(encoding="utf-8", errors="replace"))
                if isinstance(ev_payload, dict) and bool(str(ev_payload.get("status") or "").strip()):
                    ev_lin = str(ev_payload.get("lineage_id") or "").strip()
                    ev_nonce = str(ev_payload.get("run_nonce") or "").strip()
                    if (not ev_lin or ev_lin == self.lineage_id) and (
                        not ev_nonce or not self.run_nonce or ev_nonce == self.run_nonce
                    ):
                        summary_local = self.export_dir / "eval" / "qwen4_v4_relay_summary.json"
                        summary_ok = True
                        if summary_local.is_file():
                            try:
                                sdata = json.loads(summary_local.read_text(encoding="utf-8", errors="replace"))
                                s_lin = str(sdata.get("lineage_id") or "").strip() if isinstance(sdata, dict) else ""
                                if s_lin and s_lin != self.lineage_id:
                                    summary_ok = False
                            except Exception:
                                summary_ok = False
                        eval_verified = summary_ok
            except Exception as exc:
                self.log(f"[pull:eval] Invalid ready_eval.json ({exc}); keeping eval_pulled=False")
                eval_verified = False

        with self.state_lock:
            self.state["pulled"]["eval_pulled"] = bool(eval_verified)
        self.save_state()
        return eval_verified

    def _try_pull_completed_from_gdrive(self) -> bool:
        """Attempt direct host/WSL rclone recovery of completed Drive `.basalt` + adapter + `eval`."""
        rc_bin, rc_flags = find_host_rclone(LOCAL_RCLONE_CONF)
        if not rc_bin:
            self.log("[drive-pull] Neither 'rclone' nor 'rclone.exe' found on host; skipping Drive recovery check.")
            return False
        exp_bundle_sha = ""
        if self.bundle_tar.is_file():
            exp_bundle_sha = sha256_file(self.bundle_tar)
        if not exp_bundle_sha:
            preflight_payload = self.state.get("preflight")
            if isinstance(preflight_payload, dict):
                exp_bundle_sha = str(preflight_payload.get("bundle_sha256") or "").strip().lower()
        if not exp_bundle_sha:
            self.log("[drive-pull] Missing expected bundle SHA-256; refusing unverified Drive completion pull.")
            return False
        try:
            res = pull_completed_artifacts_from_gdrive(
                rc_bin,
                self.remote_drive_run_dir,
                self.export_dir,
                expected_bundle_sha256=exp_bundle_sha,
                expected_lineage_id=self.lineage_id,
                extra_flags=rc_flags,
                log_fn=self.log,
            )
        except Exception as exc:
            self.log(f"[drive-pull] Drive completion pull failed/incomplete: {exc}")
            return False
        if not res.get("pulled") or not res.get("basalt_verified"):
            return False
        with self.state_lock:
            self.state["pulled"]["basalt_verified"] = True
            self.state["pulled"]["basalt_path"] = res.get("basalt_path")
            self.state["pulled"]["basalt_bytes"] = res.get("basalt_bytes")
            self.state["pulled"]["basalt_sha256"] = res.get("basalt_sha256")
            if res.get("adapter_verified"):
                self.state["pulled"]["adapter_verified"] = True
                self.state["pulled"]["adapter_path"] = res.get("adapter_path")
                self.state["pulled"]["adapter_sha256"] = res.get("adapter_sha256")
            if res.get("eval_pulled"):
                self.state["pulled"]["eval_pulled"] = True
            if "eval_gate_passed" in res:
                self.state["eval_gate_passed"] = res.get("eval_gate_passed")
            if res.get("quality_gate_status"):
                self.state["quality_gate_status"] = res.get("quality_gate_status")
        self.save_state()
        self.log(
            f"[drive-pull] VERIFIED FROM DRIVE: {res.get('basalt_path')} "
            f"({res.get('basalt_bytes')}B, sha256={str(res.get('basalt_sha256') or '')[:16]}...)"
        )
        return True

    def phase_monitor_and_auto_pull(self) -> bool:
        self.save_state(phase="MONITOR_AND_AUTO_PULL")
        last_log_mirror = time.monotonic()
        while not self.should_stop() and not self.vm_lost_event.is_set():
            hb = dict(self.latest_hb)
            if not is_matching_run_heartbeat(
                hb,
                work_root=self.work_root,
                lineage_id=self.lineage_id,
                run_nonce=self.run_nonce,
            ):
                time.sleep(5.0)
                continue

            ready_adapter = hb.get("ready_adapter")
            ready_basalt = hb.get("ready_basalt")
            ready_eval = hb.get("ready_eval")
            v4_rc = str(hb.get("v4_rc") or "")
            v4_alive = bool(hb.get("v4_alive"))

            def _sentinel_matches_run(payload: Any) -> bool:
                if not isinstance(payload, dict):
                    return False
                s_lin = str(payload.get("lineage_id") or "").strip()
                if s_lin and s_lin != self.lineage_id:
                    return False
                s_nonce = str(payload.get("run_nonce") or "").strip()
                if s_nonce and self.run_nonce and s_nonce != self.run_nonce:
                    return False
                return True

            if _sentinel_matches_run(ready_adapter) and not self.state["pulled"]["adapter_verified"]:
                try:
                    self._pull_adapter(ready_adapter)
                except Exception as exc:
                    self.log(f"[pull:adapter] Retry on next poll: {exc}")

            if _sentinel_matches_run(ready_basalt) and not self.state["pulled"]["basalt_verified"]:
                try:
                    self._pull_basalt(ready_basalt)
                except Exception as exc:
                    self.log(f"[pull:basalt] Retry on next poll: {exc}")

            eval_sentinel_ready = _sentinel_matches_run(ready_eval)
            if eval_sentinel_ready or (bool(v4_rc) and v4_rc != "RUNNING" and not v4_alive):
                if _sentinel_matches_run(ready_adapter) and not self.state["pulled"]["adapter_verified"]:
                    self._pull_adapter(ready_adapter)
                if _sentinel_matches_run(ready_basalt) and not self.state["pulled"]["basalt_verified"]:
                    self._pull_basalt(ready_basalt)
                if eval_sentinel_ready and (v4_rc == "RUNNING" or v4_alive):
                    rc_wait_deadline = time.monotonic() + 15.0
                    while (
                        time.monotonic() < rc_wait_deadline
                        and not self.should_stop()
                        and not self.vm_lost_event.is_set()
                        and (v4_rc == "RUNNING" or v4_alive)
                    ):
                        time.sleep(1.0)
                        hb_next = dict(self.latest_hb)
                        if is_matching_run_heartbeat(
                            hb_next,
                            work_root=self.work_root,
                            lineage_id=self.lineage_id,
                            run_nonce=self.run_nonce,
                        ):
                            v4_rc = str(hb_next.get("v4_rc") or "")
                            v4_alive = bool(hb_next.get("v4_alive"))
                    if v4_rc == "RUNNING" and v4_alive:
                        continue
                eval_ok = self._pull_eval_and_logs()
                eval_gate_passed: bool | None = None
                if eval_sentinel_ready and "eval_gate_passed" in ready_eval:
                    raw_gp = ready_eval.get("eval_gate_passed")
                    eval_gate_passed = bool(raw_gp) if raw_gp is not None else None
                if eval_gate_passed is None and eval_ok:
                    re_local = self.export_dir / "ready_eval.json"
                    if re_local.is_file():
                        try:
                            re_data = json.loads(re_local.read_text(encoding="utf-8", errors="replace"))
                            if isinstance(re_data, dict) and "eval_gate_passed" in re_data and re_data.get("eval_gate_passed") is not None:
                                eval_gate_passed = bool(re_data.get("eval_gate_passed"))
                        except Exception:
                            pass
                quality_status = (
                    "PASSED"
                    if eval_gate_passed is True
                    else ("FAILED_QUALITY_GATE" if eval_gate_passed is False else "UNKNOWN")
                )
                with self.state_lock:
                    all_done = bool(
                        self.state["pulled"]["basalt_verified"]
                        and self.state["pulled"]["adapter_verified"]
                        and self.state["pulled"]["eval_pulled"]
                    )
                if all_done and v4_rc in ("0", ""):
                    self.save_state(
                        phase="COMPLETED_HOLD_ALIVE",
                        eval_gate_passed=eval_gate_passed,
                        quality_gate_status=quality_status,
                    )
                    return True
                self.save_state(
                    phase="FAILED_HOLD_ALIVE",
                    eval_gate_passed=eval_gate_passed,
                    quality_gate_status=quality_status,
                    error=f"v4_rc={v4_rc}, eval_pulled={eval_ok}",
                )
                return False

            if time.monotonic() - last_log_mirror >= 300.0:
                self.mirror_log_to_export()
                last_log_mirror = time.monotonic()
            time.sleep(20.0)
        return False

    def phase_hold_alive(self) -> None:
        self.log(f"[hold] Holding runtime alive until stop file appears: {self.stop_file}")
        last_mirror = time.monotonic()
        while not self.should_stop() and not self.vm_lost_event.is_set():
            if time.monotonic() - last_mirror >= 300.0:
                self.mirror_log_to_export()
                self.save_state()
                last_mirror = time.monotonic()
            time.sleep(5.0)

    def run(self) -> int:
        check_singleton_pid(self.pid_file)
        self.pid_file.write_text(str(os.getpid()), encoding="utf-8")
        self.log_file.write_text("", encoding="utf-8")

        def _handle_sig(signum: int, _frame: Any) -> None:
            self.log(f"[signal] Received {signum}; initiating clean stop")
            self.stop_event.set()

        signal.signal(signal.SIGTERM, _handle_sig)
        signal.signal(signal.SIGINT, _handle_sig)

        try:
            pf = run_preflight_checks(
                bundle_tar=self.bundle_tar,
                remote_drive_bundle=self.remote_drive_bundle,
                require_bundle=not bool(getattr(self.args, "wait_for_bundle", False)),
            )
            self.save_state(phase="PREFLIGHT_OK", preflight=pf)

            while not self.should_stop():
                self.vm_lost_event.clear()
                self.latest_hb = {}
                self.run_nonce = ""
                self._reset_pulled_state()
                grab_rc = self.phase_grab_gpu()
                if grab_rc != 0:
                    return grab_rc

                ka_thread = threading.Thread(target=self._keepalive_loop, name="immortal_keepalive", daemon=False)
                ka_thread.start()
                completed = False
                try:
                    self.save_state(phase="BOOTSTRAPPING")
                    self.export_dir.mkdir(parents=True, exist_ok=True)
                    strict_reattach = (
                        bool(getattr(self.args, "require_adopt", False))
                        or bool(self._explicit_run_id)
                        or bool(self.adopted_existing_session)
                    )
                    require_adopt = bool(getattr(self.args, "require_adopt", False))
                    for _hb_attempt in range(3):
                        self._wait_for_first_hb(timeout_s=120.0 if _hb_attempt == 0 else 30.0)
                        if self.latest_hb or not strict_reattach or self.should_stop() or self.vm_lost_event.is_set():
                            break
                    action, adopted_nonce = evaluate_remote_reattach_state(
                        self.latest_hb,
                        work_root=self.work_root,
                        lineage_id=self.lineage_id,
                        strict_reattach=strict_reattach,
                        require_adopt=require_adopt,
                    )
                    if action == "adopt":
                        self.run_nonce = adopted_nonce
                        self.save_state(phase="MONITOR_AND_AUTO_PULL", run_nonce=self.run_nonce, error=None)
                        self.log(
                            f"[adopt] Attached to already-running V4 job pid={self.latest_hb.get('v4_pid')} "
                            f"lineage={self.lineage_id} run_nonce={self.run_nonce} (skipping bootstrap & relaunch)"
                        )
                        completed = self.phase_monitor_and_auto_pull()
                    else:
                        self._launch_gpu_warmer_on_vm()
                        if str(self.latest_hb.get("pip_rc") or "") != "0":
                            self._launch_pip_on_vm()
                        self._push_code_and_tools_to_vm()
                        if not bool(getattr(self.args, "wait_for_bundle", False)):
                            self._launch_parallel_bundle_pull_on_vm()
                        self._wait_for_pip()
                        self._run_hf_prestage()
                        if bool(getattr(self.args, "wait_for_bundle", False)):
                            self._wait_for_bundle_ready()
                            if self.should_stop():
                                self._stop_gpu_warmer_on_vm()
                                break
                        resume_plan = self._stage_bundle_and_restore_checkpoints()
                        if resume_plan.get("action") == "already_completed":
                            self._stop_gpu_warmer_on_vm()
                            self.log("[resume] Remote Drive already contains verified completed artifacts!")
                            with self.state_lock:
                                all_done = bool(
                                    self.state["pulled"]["basalt_verified"]
                                    and self.state["pulled"]["adapter_verified"]
                                    and self.state["pulled"]["eval_pulled"]
                                )
                            if not all_done:
                                if not self._try_pull_completed_from_gdrive():
                                    raise RuntimeError(
                                        "Remote Drive reported already_completed, but pulling/verifying .basalt/adapter/eval failed"
                                    )
                                with self.state_lock:
                                    all_done = bool(
                                        self.state["pulled"]["basalt_verified"]
                                        and self.state["pulled"]["adapter_verified"]
                                        and self.state["pulled"]["eval_pulled"]
                                    )
                                if not all_done:
                                    raise RuntimeError(
                                        "Remote Drive reported already_completed, but required basalt/adapter/eval artifacts remain incomplete"
                                    )
                            self.save_state(phase="COMPLETED_HOLD_ALIVE")
                            self.phase_hold_alive()
                            return 0
                        self._stop_gpu_warmer_on_vm()
                        self.phase_launch_v4(resume_plan)
                        completed = self.phase_monitor_and_auto_pull()
                    if completed:
                        self.phase_hold_alive()
                        break
                    if not self.vm_lost_event.is_set():
                        self.phase_hold_alive()
                        if not self.vm_lost_event.is_set():
                            break
                        self.log("[autopilot] VM lost while holding incomplete run; switching to preemption re-grab loop")
                except ReattachSafetyError as exc:
                    self.log(f"[adopt] {exc}")
                    self.save_state(phase="FAILED_REATTACH_GUARD", error=str(exc))
                    self.stop_event.set()
                    raise
                except Exception as exc:
                    if not self.vm_lost_event.is_set():
                        self.log(f"[autopilot] Fatal pipeline error (holding GPU): {exc}")
                        self.save_state(phase="FAILED_HOLD_ALIVE", error=str(exc))
                        self.phase_hold_alive()
                        if not self.vm_lost_event.is_set():
                            break
                        self.log("[autopilot] VM confirmed lost after pipeline error; switching to preemption re-grab loop")
                finally:
                    was_preempted = self.vm_lost_event.is_set() and not completed and not self.should_stop()
                    # Wake keepalive thread cleanly without overwriting self.stop_event
                    self.vm_lost_event.set()
                    ka_thread.join(timeout=15)
                    self.mirror_log_to_export()

                if self.should_stop() or completed or not was_preempted:
                    break

                # External preemption recovery loop!
                with self.state_lock:
                    cur_pre = int(self.state.get("preemption_count") or 0) + 1
                    hist = list(self.state.get("preemption_history") or [])
                    hist.append({"attempt": cur_pre, "ts_utc": utc_now(), "hostname": self.state.get("hostname"), "hb_count": self.hb_count})
                    self.state["preemption_count"] = cur_pre
                    self.state["preemption_history"] = hist
                    basalt_ok = bool(self.state["pulled"]["basalt_verified"])
                    adapter_ok = bool(self.state["pulled"]["adapter_verified"])
                    eval_ok = bool(self.state["pulled"]["eval_pulled"])
                    all_artifacts_pulled = bool(basalt_ok and adapter_ok and eval_ok)
                self.save_state(phase="PREEMPTED_WAITING_REGRAB")

                # Call Site A: if .basalt/adapter/eval finished uploading to Drive right before preemption,
                # pull & verify directly from Drive and finish cleanly without re-grabbing G4!
                if not all_artifacts_pulled and self._try_pull_completed_from_gdrive():
                    with self.state_lock:
                        basalt_ok = bool(self.state["pulled"]["basalt_verified"])
                        adapter_ok = bool(self.state["pulled"]["adapter_verified"])
                        eval_ok = bool(self.state["pulled"]["eval_pulled"])
                        all_artifacts_pulled = bool(basalt_ok and adapter_ok and eval_ok)
                    if all_artifacts_pulled:
                        self.log(
                            f"[preempt #{cur_pre}] Completed artifacts verified directly from Google Drive; skipping G4 re-grab."
                        )
                        self.save_state(phase="COMPLETED_FROM_DRIVE")
                        self.mirror_log_to_export()
                        return 0

                if all_artifacts_pulled:
                    self.save_state(phase="COMPLETED_AFTER_PREEMPTION")
                    self.mirror_log_to_export()
                    return 0

                if not should_auto_regrab_after_preemption(
                    preemption_count=cur_pre,
                    max_preemptions=int(self.args.max_preemptions),
                    stop_requested=self.should_stop(),
                    basalt_verified=basalt_ok,
                    remote_completed=False,
                    run_completed=all_artifacts_pulled,
                ):
                    self.save_state(phase="STOPPED_MAX_PREEMPTIONS", error=f"Exceeded max_preemptions={self.args.max_preemptions}")
                    return 2

                self._cleanup_stale_session_store()
                self.log(f"[preempt #{cur_pre}] Sleeping {self.args.preempt_cooldown_sec}s before automatic G4 re-grab under lineage {self.lineage_id}...")
                time.sleep(max(5, int(self.args.preempt_cooldown_sec)))

            if self.should_stop():
                self.save_state(phase="STOPPED")
            return 0
        finally:
            if self.pid_file.is_file() and self.pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                self.pid_file.unlink(missing_ok=True)


def run_self_test(args: argparse.Namespace) -> int:
    pf = run_preflight_checks(
        bundle_tar=Path(args.bundle_tar),
        remote_drive_bundle=str(args.remote_bundle),
        require_bundle=False,
    )
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        p = tmp / "sample.bin"
        payload = b"AIRI-V4-5-ANTI-PREEMPTION-SELF-TEST" * 256
        p.write_bytes(payload)
        assert sha256_file(p) == hashlib.sha256(payload).hexdigest()
        cmd = build_v4_5_launch_command(
            resume_plan={"action": "resume_sft", "sft_resume_path": "/content/train_work_qwen4_v4_5/checkpoints/atomic_v4/checkpoint-200"}
        )
        assert "--sft-resume-checkpoint" in cmd
    print(json.dumps({"status": "SELF_TEST_OK", "preflight": pf}, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Autonomous Colab G4 V4.5 Anti-Preemption & Checkpoint-Resume Daemon")
    p.add_argument("--session", default="g4_v45")
    p.add_argument("--state-tag", default="v4_5_g4")
    p.add_argument("--lineage-id", default=None, help="Stable lineage folder under remote-base (auto-generated once if omitted)")
    p.add_argument("--run-id", default=None, help="Optional existing run_id to reuse export directory on re-attach")
    p.add_argument(
        "--require-adopt",
        action="store_true",
        help="Fail closed if remote VM heartbeat cannot be verified or no matching live V4 job can be adopted",
    )
    p.add_argument("--bundle-tar", default=str(DEFAULT_BUNDLE_TAR))
    p.add_argument("--remote-bundle", default=DEFAULT_REMOTE_BUNDLE)
    p.add_argument("--remote-base", default=DEFAULT_REMOTE_BASE)
    p.add_argument("--work-root", default=DEFAULT_WORK_ROOT)
    p.add_argument("--model-name", default="AIRI Qwen4-35B-A3B V4.5 Atomic v3.2 NVFP4")
    p.add_argument("--version-label", default="V4.5-v3.2")
    p.add_argument("--allow-native-fp8-sm120", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gpu-list", default="G4")
    p.add_argument("--interval", type=int, default=360)
    p.add_argument("--max-attempts", type=int, default=240)
    p.add_argument("--max-preemptions", type=int, default=20)
    p.add_argument("--preempt-cooldown-sec", type=int, default=30)
    p.add_argument("--min-vram-mib", type=int, default=70000)
    p.add_argument("--heartbeat-sec", type=int, default=60)
    p.add_argument("--eval-max-samples", type=int, default=24)
    p.add_argument("--proxy", default="")
    p.add_argument(
        "--wait-for-bundle",
        action="store_true",
        help="Grab G4 and pre-warm VM immediately, then wait for verified bundle_tar + .sha256 before training.",
    )
    p.add_argument("--self-test", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return run_self_test(args)
    return AutopilotRunner(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
