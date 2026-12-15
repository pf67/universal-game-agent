#!/usr/bin/env python3
"""Atomic Google Drive checkpoint backup, retention, discovery & resume helper for V4.5 Colab runs."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Sequence

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from colab.gdrive_rest_client import (  # noqa: E402
    GOOGLE_DRIVE_REST_TOKEN,
    GDriveRestClient,
    make_gdrive_rest_runner,
)

READY_FILENAME = "_READY.json"
CHECKPOINT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")
EXCLUDED_ADAPTER_FILES = {"optimizer.pt", "scheduler.pt"}
DEFAULT_REMOTE_BASE = "gdrive_rw:airi_flywheel_30tb/v4_5"
RCLONE_ZIP_URL = "https://downloads.rclone.org/rclone-current-linux-amd64.zip"
DEFAULT_POLL_SEC = 15.0
DEFAULT_KEEP_CHECKPOINTS = 2
DEFAULT_GDRIVE_OAUTH_JSON = Path(os.environ.get("AIRI_GDRIVE_OAUTH_JSON", "/content/.gdrive_oauth.json"))


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lineage_remote_dir(lineage_id: str, remote_base: str = DEFAULT_REMOTE_BASE) -> str:
    cleaned = str(lineage_id or "").strip().strip("/")
    if not cleaned:
        raise ValueError("lineage_id must be non-empty")
    return f"{remote_base.rstrip('/')}/{cleaned}"


def parse_checkpoint_step(name: str) -> int | None:
    m = CHECKPOINT_DIR_RE.match(str(name or "").strip())
    return int(m.group(1)) if m else None


def is_local_checkpoint_ready(
    ckpt_dir: Path,
    *,
    require_trainer_state: bool = True,
) -> tuple[bool, str]:
    """Check whether a local HuggingFace/ms-swift checkpoint directory finished flushing."""
    if not ckpt_dir.is_dir():
        return False, "directory missing"

    has_weights = (ckpt_dir / "adapter_model.safetensors").is_file() or (ckpt_dir / "adapter_model.bin").is_file()
    if not has_weights:
        return False, "missing adapter_model weights"

    has_cfg = (ckpt_dir / "adapter_config.json").is_file() or (ckpt_dir / "config.json").is_file()
    if not has_cfg:
        return False, "missing adapter_config.json or config.json"

    for item in ckpt_dir.rglob("*"):
        if ".tmp" in item.name or item.name.endswith(".tmp"):
            return False, f"temporary file present: {item.name}"

    if require_trainer_state:
        ts_path = ckpt_dir / "trainer_state.json"
        if not ts_path.is_file():
            return False, "missing trainer_state.json"
        try:
            data = json.loads(ts_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return False, "invalid trainer_state.json object"
        except Exception as exc:
            return False, f"unreadable trainer_state.json: {exc}"

    return True, "ok"


def is_local_sft_merged_ready(work_root: Path) -> bool:
    merged_dir = work_root / "merged_sft_fp8"
    sentinel = work_root / "ready_sft_merged.json"
    return (
        sentinel.is_file()
        and merged_dir.is_dir()
        and (merged_dir / "config.json").is_file()
        and (merged_dir / "model.safetensors.index.json").is_file()
    )


def _iter_manifest_files(src_dir: Path) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.name == READY_FILENAME or ".tmp" in p.name or p.name.endswith(".tmp"):
            continue
        rel = p.relative_to(src_dir).as_posix()
        rows.append((rel, int(p.stat().st_size)))
    return rows


def snapshot_dir_signature(src_dir: Path) -> list[tuple[str, int, int]]:
    sig: list[tuple[str, int, int]] = []
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.name == READY_FILENAME or ".tmp" in p.name or p.name.endswith(".tmp"):
            continue
        st = p.stat()
        sig.append((p.relative_to(src_dir).as_posix(), int(st.st_size), int(st.st_mtime_ns)))
    return sig


def wait_until_dir_quiescent(src_dir: Path, *, settle_sec: float = 1.5, polls: int = 3) -> bool:
    if not src_dir.is_dir():
        return False
    prev = snapshot_dir_signature(src_dir)
    if not prev:
        return False
    for _ in range(max(1, polls)):
        time.sleep(max(0.0, settle_sec))
        cur = snapshot_dir_signature(src_dir)
        if cur == prev:
            return True
        prev = cur
    return False


def build_checkpoint_manifest(
    src_dir: Path,
    *,
    stage: str,
    step: int | None,
    lineage_id: str,
) -> dict[str, Any]:
    files = [{"name": rel, "bytes": size} for rel, size in _iter_manifest_files(src_dir)]
    if not files:
        raise ValueError(f"Cannot build empty checkpoint manifest for {src_dir}")
    return {
        "status": "ready",
        "stage": str(stage),
        "step": int(step) if step is not None else None,
        "lineage_id": str(lineage_id),
        "file_count": len(files),
        "total_bytes": sum(int(item["bytes"]) for item in files),
        "files": files,
        "created_at_utc": utc_now(),
    }


def validate_ready_payload(
    payload: Any,
    *,
    expected_stage: str | None = None,
    expected_step: int | None = None,
) -> bool:
    if not isinstance(payload, dict):
        return False
    if str(payload.get("status") or "").strip().lower() != "ready":
        return False
    if expected_stage is not None and str(payload.get("stage") or "").strip() != expected_stage:
        return False
    if expected_step is not None:
        raw_step = payload.get("step")
        if raw_step is None or int(raw_step) != int(expected_step):
            return False
    files = payload.get("files")
    if not isinstance(files, list) or not files:
        return False
    for item in files:
        if not isinstance(item, dict):
            return False
        name = str(item.get("name") or "").strip()
        if not name or name.startswith("/") or ".." in Path(name).parts:
            return False
        try:
            size = int(item.get("bytes"))
        except (TypeError, ValueError):
            return False
        if size < 0:
            return False
    return True


def verify_remote_lsjson_against_manifest(
    remote_items: Any,
    manifest: dict[str, Any],
) -> tuple[bool, str]:
    if not validate_ready_payload(manifest):
        return False, "invalid manifest"
    if not isinstance(remote_items, list):
        return False, "remote listing is not a list"

    remote_sizes: dict[str, int] = {}
    for entry in remote_items:
        if not isinstance(entry, dict) or bool(entry.get("IsDir")):
            continue
        rel = str(entry.get("Path") or entry.get("Name") or "").replace("\\", "/").strip("/")
        if not rel:
            continue
        remote_sizes[rel] = int(entry.get("Size") or 0)

    for expected in manifest["files"]:
        rel = str(expected["name"]).replace("\\", "/").strip("/")
        exp_bytes = int(expected["bytes"])
        if rel not in remote_sizes:
            return False, f"missing remote file {rel}"
        if remote_sizes[rel] != exp_bytes:
            return False, f"size mismatch for {rel}: remote={remote_sizes[rel]} != expected={exp_bytes}"
    return True, "ok"


def select_latest_ready_checkpoint(candidates: dict[int, dict[str, Any] | None]) -> int | None:
    """Return highest step whose `_READY.json` payload is complete and valid."""
    valid_steps: list[int] = []
    for step, payload in candidates.items():
        if validate_ready_payload(payload, expected_step=step):
            valid_steps.append(int(step))
    return max(valid_steps) if valid_steps else None


def select_checkpoints_to_prune(verified_steps: Sequence[int], *, keep_latest: int = DEFAULT_KEEP_CHECKPOINTS) -> list[int]:
    """Return strictly older verified steps after guaranteeing `keep_latest` complete checkpoints stay intact."""
    ordered = sorted({int(s) for s in verified_steps})
    if keep_latest <= 0:
        return ordered
    if len(ordered) <= keep_latest:
        return []
    return ordered[:-keep_latest]


def resolve_remote_resume_plan(remote_state: dict[str, Any]) -> dict[str, Any]:
    """Choose the highest safe resume entry point from verified remote Drive state."""
    if bool(remote_state.get("basalt_ready")) and bool(remote_state.get("adapter_ready")) and bool(remote_state.get("eval_ready")):
        return {
            "action": "already_completed",
            "skip_sft": True,
            "reuse_sft_merged": True,
            "sft_resume_step": None,
            "dpo_resume_step": None,
        }

    sft_merged_payload = remote_state.get("sft_merged_ready")
    dpo_ckpts: dict[int, dict[str, Any] | None] = dict(remote_state.get("dpo_ckpts") or {})
    sft_ckpts: dict[int, dict[str, Any] | None] = dict(remote_state.get("sft_ckpts") or {})

    if validate_ready_payload(sft_merged_payload, expected_stage="sft_merged"):
        best_dpo = select_latest_ready_checkpoint(dpo_ckpts)
        return {
            "action": "resume_dpo",
            "skip_sft": True,
            "reuse_sft_merged": True,
            "sft_resume_step": None,
            "dpo_resume_step": best_dpo,
        }

    best_sft = select_latest_ready_checkpoint(sft_ckpts)
    if best_sft is not None:
        return {
            "action": "resume_sft",
            "skip_sft": False,
            "reuse_sft_merged": False,
            "sft_resume_step": best_sft,
            "dpo_resume_step": None,
        }

    return {
        "action": "fresh_start",
        "skip_sft": False,
        "reuse_sft_merged": False,
        "sft_resume_step": None,
        "dpo_resume_step": None,
    }


def _rclone_lsjson(
    rclone_bin: str,
    remote_target: str,
    *,
    recursive: bool = False,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[dict[str, Any]] | None:
    cmd = [rclone_bin, "lsjson", remote_target]
    if recursive:
        cmd.append("--recursive")
    res = runner(cmd, capture_output=True, text=True, timeout=120, check=False)
    if res.returncode != 0:
        return None
    try:
        data = json.loads(res.stdout)
        return data if isinstance(data, list) else None
    except json.JSONDecodeError:
        return None


def _rclone_lsjson_strict(
    rclone_bin: str,
    remote_target: str,
    *,
    recursive: bool = False,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[dict[str, Any]] | None:
    """List remote directory contents, returning None only when absent and raising on errors/corruption."""
    cmd = [rclone_bin, "lsjson", remote_target]
    if recursive:
        cmd.append("--recursive")
    res = runner(cmd, capture_output=True, text=True, timeout=120, check=False)
    if res.returncode != 0:
        if _is_rclone_missing_error(res):
            return None
        detail = (res.stderr or res.stdout or "").strip()[-300:]
        raise RuntimeError(f"Failed to list remote path {remote_target} (rc={res.returncode}): {detail}")
    raw = str(res.stdout or "").strip()
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Corrupt JSON from lsjson on {remote_target}: {exc}") from exc
    if not isinstance(data, list):
        raise RuntimeError(f"Expected JSON list from lsjson on {remote_target}, got {type(data).__name__}")
    return data


def _rclone_read_json(
    rclone_bin: str,
    remote_file: str,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any] | None:
    res = runner([rclone_bin, "cat", remote_file], capture_output=True, text=True, timeout=60, check=False)
    if res.returncode != 0 or not res.stdout.strip():
        return None
    try:
        data = json.loads(res.stdout)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def _rclone_lsjson_strict(
    rclone_bin: str,
    remote_target: str,
    *,
    recursive: bool = False,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[dict[str, Any]] | None:
    """List remote directory contents, returning None only when absent and raising on errors/corruption."""
    cmd = [rclone_bin, "lsjson", remote_target]
    if recursive:
        cmd.append("--recursive")
    res = runner(cmd, capture_output=True, text=True, timeout=120, check=False)
    if res.returncode != 0:
        if _is_rclone_missing_error(res):
            return None
        detail = (res.stderr or res.stdout or "").strip()[-300:]
        raise RuntimeError(f"Failed to list remote path {remote_target} (rc={res.returncode}): {detail}")
    raw = str(res.stdout or "").strip()
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Corrupt JSON from lsjson on {remote_target}: {exc}") from exc
    if not isinstance(data, list):
        raise RuntimeError(f"Expected JSON list from lsjson on {remote_target}, got {type(data).__name__}")
    return data


def _is_rclone_missing_error(res: subprocess.CompletedProcess[str]) -> bool:
    """Return True only when an rclone failure clearly indicates a missing remote file or folder."""
    msg = f"{res.stderr or ''}\n{res.stdout or ''}".lower()
    non_missing_tokens = (
        "401",
        "403",
        "429",
        "500",
        "502",
        "503",
        "504",
        "timeout",
        "timed out",
        "connection",
        "ssl",
        "eof",
        "network",
        "token",
        "unauthorized",
        "permission",
        "rate limit",
        "quota",
        "exceeded",
        "failed http",
    )
    if any(tok in msg for tok in non_missing_tokens):
        return False
    if res.returncode in (3, 4):
        return True
    missing_tokens = (
        "object not found",
        "directory not found",
        "file not found",
        "doesn't exist",
        "does not exist",
        "no such file",
        "not found:",
    )
    return any(tok in msg for tok in missing_tokens)


def _rclone_read_json_strict(
    rclone_bin: str,
    remote_file: str,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any] | None:
    """Read a remote JSON dict, returning None only on genuine not-found and raising on errors or corruption."""
    res = runner([rclone_bin, "cat", remote_file], capture_output=True, text=True, timeout=60, check=False)
    if res.returncode != 0:
        if _is_rclone_missing_error(res):
            return None
        detail = (res.stderr or res.stdout or "").strip()[-300:]
        raise RuntimeError(f"Failed to read remote JSON {remote_file} (rc={res.returncode}): {detail}")
    raw = str(res.stdout or "").strip()
    if not raw:
        raise RuntimeError(f"Remote JSON {remote_file} is empty")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Corrupt JSON in remote file {remote_file}: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"Expected JSON object in remote file {remote_file}, got {type(data).__name__}")
    return data


def _inspect_verified_checkpoint_map(
    rclone_bin: str,
    stage_remote_dir: str,
    *,
    expected_stage: str,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[int, dict[str, Any] | None]:
    dirs = _rclone_lsjson(rclone_bin, stage_remote_dir, recursive=False, runner=runner)
    if not dirs:
        return {}
    out: dict[int, dict[str, Any] | None] = {}
    for entry in dirs:
        if not isinstance(entry, dict) or not bool(entry.get("IsDir")):
            continue
        name = str(entry.get("Name") or "").strip()
        step = parse_checkpoint_step(name)
        if step is None:
            continue
        ckpt_remote = f"{stage_remote_dir.rstrip('/')}/{name}"
        payload = _rclone_read_json(rclone_bin, f"{ckpt_remote}/{READY_FILENAME}", runner=runner)
        if not validate_ready_payload(payload, expected_stage=expected_stage, expected_step=step):
            out[step] = None
            continue
        items = _rclone_lsjson(rclone_bin, ckpt_remote, recursive=True, runner=runner)
        ok, _ = verify_remote_lsjson_against_manifest(items, payload)  # type: ignore[arg-type]
        out[step] = payload if ok else None
    return out


def discover_remote_resume_plan(
    rclone_bin: str,
    remote_dir: str,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Inspect remote Drive `checkpoints/` and build a verified crash-safe resume plan."""
    base = remote_dir.rstrip("/")

    basalt_ready = False
    ready_basalt_payload: dict[str, Any] | None = None
    basalt_items = _rclone_lsjson(rclone_bin, f"{base}/basalt", recursive=False, runner=runner)
    if basalt_items:
        candidate_ready = _rclone_read_json(rclone_bin, f"{base}/basalt/ready_basalt.json", runner=runner)
        if isinstance(candidate_ready, dict) and str(candidate_ready.get("status") or "").strip().lower() == "ready":
            try:
                expected_basalt_bytes = int(candidate_ready.get("bytes") or 0)
            except (TypeError, ValueError):
                expected_basalt_bytes = 0
            expected_name = Path(str(candidate_ready.get("out_basalt") or "")).name
            if expected_basalt_bytes > 0:
                has_exact_basalt = any(
                    not bool(it.get("IsDir"))
                    and (
                        (expected_name and str(it.get("Name") or "") == expected_name)
                        or (not expected_name and str(it.get("Name") or "").endswith(".basalt"))
                    )
                    and int(it.get("Size") or 0) == expected_basalt_bytes
                    for it in basalt_items
                    if isinstance(it, dict)
                )
                if has_exact_basalt:
                    basalt_ready = True
                    ready_basalt_payload = candidate_ready

    adapter_ready = False
    ready_adapter_payload: dict[str, Any] | None = None
    dpo_stage_items = _rclone_lsjson(rclone_bin, f"{base}/stage2_dpo", recursive=False, runner=runner)
    if dpo_stage_items:
        candidate_adapter_ready = _rclone_read_json(rclone_bin, f"{base}/stage2_dpo/ready_adapter.json", runner=runner)
        if isinstance(candidate_adapter_ready, dict) and str(candidate_adapter_ready.get("status") or "").strip().lower() == "ready":
            try:
                expected_adapter_bytes = int(candidate_adapter_ready.get("adapter_tar_bytes") or 0)
            except (TypeError, ValueError):
                expected_adapter_bytes = 0
            expected_atar_name = Path(str(candidate_adapter_ready.get("adapter_tar") or "v4_adapter_final.tar")).name
            if expected_adapter_bytes > 0:
                has_exact_atar = any(
                    not bool(it.get("IsDir"))
                    and str(it.get("Name") or "") == expected_atar_name
                    and int(it.get("Size") or 0) == expected_adapter_bytes
                    for it in dpo_stage_items
                    if isinstance(it, dict)
                )
                if has_exact_atar:
                    adapter_ready = True
                    ready_adapter_payload = candidate_adapter_ready

    eval_ready = False
    ready_eval_payload: dict[str, Any] | None = None
    eval_items = _rclone_lsjson(rclone_bin, f"{base}/eval", recursive=False, runner=runner)
    if eval_items:
        candidate_eval_ready = _rclone_read_json(rclone_bin, f"{base}/eval/ready_eval.json", runner=runner)
        if isinstance(candidate_eval_ready, dict) and bool(str(candidate_eval_ready.get("status") or "").strip()):
            eval_ready = True
            ready_eval_payload = candidate_eval_ready

    sft_merged_remote = f"{base}/checkpoints/sft_merged"
    sft_merged_payload = _rclone_read_json(rclone_bin, f"{sft_merged_remote}/{READY_FILENAME}", runner=runner)
    if validate_ready_payload(sft_merged_payload, expected_stage="sft_merged"):
        merged_items = _rclone_lsjson(rclone_bin, sft_merged_remote, recursive=True, runner=runner)
        ok_m, _ = verify_remote_lsjson_against_manifest(merged_items, sft_merged_payload)  # type: ignore[arg-type]
        if not ok_m:
            sft_merged_payload = None
    else:
        sft_merged_payload = None

    sft_ckpts = _inspect_verified_checkpoint_map(
        rclone_bin, f"{base}/checkpoints/sft", expected_stage="sft", runner=runner
    )
    dpo_ckpts = _inspect_verified_checkpoint_map(
        rclone_bin, f"{base}/checkpoints/dpo", expected_stage="dpo", runner=runner
    )

    plan = resolve_remote_resume_plan(
        {
            "basalt_ready": basalt_ready,
            "adapter_ready": adapter_ready,
            "eval_ready": eval_ready,
            "sft_merged_ready": sft_merged_payload,
            "sft_ckpts": sft_ckpts,
            "dpo_ckpts": dpo_ckpts,
        }
    )
    plan["remote_dir"] = base
    plan["basalt_ready_payload"] = ready_basalt_payload
    plan["adapter_ready"] = adapter_ready
    plan["adapter_ready_payload"] = ready_adapter_payload
    plan["eval_ready"] = eval_ready
    plan["eval_ready_payload"] = ready_eval_payload
    plan["verified_sft_steps"] = sorted(s for s, p in sft_ckpts.items() if p is not None)
    plan["incomplete_sft_steps"] = sorted(s for s, p in sft_ckpts.items() if p is None)
    plan["verified_dpo_steps"] = sorted(s for s, p in dpo_ckpts.items() if p is not None)
    plan["incomplete_dpo_steps"] = sorted(s for s, p in dpo_ckpts.items() if p is None)
    return plan


def restore_remote_resume_plan(
    rclone_bin: str,
    remote_dir: str,
    work_root: Path,
    *,
    plan: dict[str, Any] | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Pull the resolved verified checkpoint (or `sft_merged` + DPO checkpoint) from Drive to VM disk."""
    resolved = dict(plan) if plan is not None else discover_remote_resume_plan(rclone_bin, remote_dir, runner=runner)
    base = remote_dir.rstrip("/")
    action = str(resolved.get("action") or "fresh_start")
    sft_resume_path: Path | None = None
    dpo_resume_path: Path | None = None

    def _copy_remote_dir(src_remote: str, dst_local: Path) -> None:
        dst_local.mkdir(parents=True, exist_ok=True)
        cmd = [
            rclone_bin,
            "copy",
            src_remote,
            str(dst_local),
            "--exclude",
            READY_FILENAME,
            "--transfers",
            "4",
            "--retries",
            "5",
            "--low-level-retries",
            "10",
        ]
        res = runner(cmd, capture_output=True, text=True, timeout=1800, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"rclone restore failed ({src_remote} -> {dst_local}): {res.stderr[-400:]}")
        ready_local = dst_local / READY_FILENAME
        if ready_local.is_file():
            ready_local.unlink()

    if action == "resume_dpo":
        sft_merged_local = work_root / "merged_sft_fp8"
        _copy_remote_dir(f"{base}/checkpoints/sft_merged", sft_merged_local)
        write_json_atomic(
            work_root / "ready_sft_merged.json",
            {"status": "ready", "merged_dir": str(sft_merged_local), "restored_from": f"{base}/checkpoints/sft_merged"},
        )
        dpo_step = resolved.get("dpo_resume_step")
        if dpo_step is not None:
            dpo_local = work_root / "checkpoints" / "atomic_v4_dpo" / f"checkpoint-{int(dpo_step)}"
            _copy_remote_dir(f"{base}/checkpoints/dpo/checkpoint-{int(dpo_step)}", dpo_local)
            ok, reason = is_local_checkpoint_ready(dpo_local, require_trainer_state=True)
            if not ok:
                raise RuntimeError(f"Restored DPO checkpoint-{dpo_step} failed local integrity check: {reason}")
            dpo_resume_path = dpo_local
    elif action == "resume_sft":
        sft_step = int(resolved["sft_resume_step"])
        sft_local = work_root / "checkpoints" / "atomic_v4" / f"checkpoint-{sft_step}"
        _copy_remote_dir(f"{base}/checkpoints/sft/checkpoint-{sft_step}", sft_local)
        ok, reason = is_local_checkpoint_ready(sft_local, require_trainer_state=True)
        if not ok:
            raise RuntimeError(f"Restored SFT checkpoint-{sft_step} failed local integrity check: {reason}")
        sft_resume_path = sft_local

    return {
        **resolved,
        "sft_resume_path": str(sft_resume_path) if sft_resume_path else None,
        "dpo_resume_path": str(dpo_resume_path) if dpo_resume_path else None,
    }


def resolve_vm_drive_backend(
    *,
    cred_path: Path | None = None,
    log_fn: Callable[[str], None] = print,
) -> tuple[str, Callable[..., subprocess.CompletedProcess[str]]]:
    """Prefer pure-Python Google Drive v3 REST backend on Colab VMs (zero rclone binary)."""
    oauth_path = cred_path or DEFAULT_GDRIVE_OAUTH_JSON
    if oauth_path.is_file():
        client = GDriveRestClient(oauth_path)
        return GOOGLE_DRIVE_REST_TOKEN, make_gdrive_rest_runner(client)
    return ensure_rclone(log_fn=log_fn), subprocess.run


def ensure_rclone(log_fn: Callable[[str], None] = print) -> str:
    existing = shutil.which("rclone")
    if existing:
        res = subprocess.run([existing, "version"], capture_output=True, text=True, check=False)
        if res.returncode == 0:
            return existing

    log_fn("[setup] rclone not found; installing from official linux-amd64 zip...")
    tmp_dir = Path(tempfile.mkdtemp(prefix="rclone_install_"))
    try:
        zip_path = tmp_dir / "rclone.zip"
        dl_ok = False
        curl_bin = shutil.which("curl")
        if curl_bin:
            proc = subprocess.run(
                [curl_bin, "-fsSL", "--retry", "3", "-o", str(zip_path), RCLONE_ZIP_URL],
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            dl_ok = proc.returncode == 0 and zip_path.is_file() and zip_path.stat().st_size > 1_000_000
        if not dl_ok:
            urllib.request.urlretrieve(RCLONE_ZIP_URL, str(zip_path))
            dl_ok = zip_path.is_file() and zip_path.stat().st_size > 1_000_000
        if dl_ok:
            extract_dir = tmp_dir / "unzipped"
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)
            found_bins = [p for p in extract_dir.rglob("rclone") if p.is_file()]
            if found_bins:
                target = Path("/usr/local/bin/rclone")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(found_bins[0], target)
                os.chmod(target, 0o755)
                ver = subprocess.run([str(target), "version"], capture_output=True, text=True, check=False)
                if ver.returncode == 0:
                    return str(target)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    subprocess.run(["apt-get", "update", "-qq"], check=True, timeout=180)
    subprocess.run(["apt-get", "install", "-y", "-qq", "rclone"], check=True, timeout=300)
    installed = shutil.which("rclone")
    if not installed:
        raise RuntimeError("Failed to install rclone via zip and apt-get")
    return installed


def _rclone_copy_verified(
    rclone_bin: str,
    local_path: Path,
    remote_target: str,
    *,
    is_dir: bool = False,
    log_fn: Callable[[str], None] = print,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> None:
    action = "copy" if is_dir else "copyto"
    cmd = [
        rclone_bin,
        action,
        str(local_path),
        remote_target,
        "--drive-chunk-size", "128M",
        "--transfers", "4" if is_dir else "2",
        "--tpslimit", "4",
        "--retries", "5",
        "--low-level-retries", "10",
    ]
    if is_dir:
        cmd.extend(["--exclude", READY_FILENAME, "--exclude", "*.tmp*", "--exclude", ".*tmp*"])

    last_err = ""
    for attempt in range(1, 4):
        proc = runner(cmd, capture_output=True, text=True, timeout=1800, check=False)
        if proc.returncode == 0:
            if not is_dir:
                items = _rclone_lsjson(rclone_bin, remote_target, recursive=False, runner=runner)
                exp_size = int(local_path.stat().st_size)
                if items and any(int(it.get("Size") or 0) == exp_size for it in items if isinstance(it, dict)):
                    return
                last_err = f"remote lsjson size mismatch for {remote_target}"
            else:
                return
        else:
            last_err = f"rc={proc.returncode}: {(proc.stderr or proc.stdout)[-300:]}"
        log_fn(f"[upload] Retry {attempt}/3 ({local_path} -> {remote_target}): {last_err}")
        if attempt < 3:
            time.sleep(min(15, attempt * 5))
    raise RuntimeError(f"rclone upload failed ({local_path} -> {remote_target}): {last_err}")


def sync_directory_atomic(
    rclone_bin: str,
    *,
    local_dir: Path,
    remote_target_dir: str,
    stage: str,
    step: int | None,
    lineage_id: str,
    settle_sec: float = 1.5,
    log_fn: Callable[[str], None] = print,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Two-phase atomic Drive upload: upload files, verify sizes via lsjson, then commit `_READY.json`."""
    if settle_sec > 0 and not wait_until_dir_quiescent(local_dir, settle_sec=settle_sec, polls=2):
        raise RuntimeError(f"Local directory {local_dir} is still changing; deferring upload")

    manifest = build_checkpoint_manifest(
        local_dir,
        stage=stage,
        step=step,
        lineage_id=lineage_id,
    )
    target = remote_target_dir.rstrip("/")
    _rclone_copy_verified(rclone_bin, local_dir, target, is_dir=True, log_fn=log_fn, runner=runner)

    items = _rclone_lsjson(rclone_bin, target, recursive=True, runner=runner)
    ok, reason = verify_remote_lsjson_against_manifest(items, manifest)
    if not ok:
        raise RuntimeError(f"Remote verification failed for {target} before _READY commit: {reason}")

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix="_READY.json", delete=False) as tf:
        json.dump(manifest, tf, ensure_ascii=False, indent=2)
        tmp_ready = Path(tf.name)
    try:
        _rclone_copy_verified(
            rclone_bin,
            tmp_ready,
            f"{target}/{READY_FILENAME}",
            is_dir=False,
            log_fn=log_fn,
            runner=runner,
        )
    finally:
        tmp_ready.unlink(missing_ok=True)
    log_fn(f"[ckpt-sync] COMMITTED {stage} step={step} ({manifest['file_count']} files, {manifest['total_bytes']}B) -> {target}/{READY_FILENAME}")
    return manifest


def prune_remote_old_checkpoints_async(
    rclone_bin: str,
    *,
    stage_remote_dir: str,
    expected_stage: str,
    keep_latest: int = DEFAULT_KEEP_CHECKPOINTS,
    log_fn: Callable[[str], None] = print,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> threading.Thread:
    """Prune verified remote checkpoints older than newest `keep_latest` in a non-blocking daemon thread."""

    def _worker() -> None:
        try:
            ckpt_map = _inspect_verified_checkpoint_map(
                rclone_bin,
                stage_remote_dir,
                expected_stage=expected_stage,
                runner=runner,
            )
            verified_steps = [s for s, payload in ckpt_map.items() if payload is not None]
            to_prune = select_checkpoints_to_prune(verified_steps, keep_latest=keep_latest)
            for step in to_prune:
                target = f"{stage_remote_dir.rstrip('/')}/checkpoint-{step}"
                res = runner([rclone_bin, "purge", target], capture_output=True, text=True, timeout=180, check=False)
                if res.returncode == 0:
                    log_fn(f"[prune] Removed older remote checkpoint: {target}")
                else:
                    log_fn(f"[prune] Non-fatal purge warning for {target}: {res.stderr.strip()[:200]}")
        except Exception as exc:
            log_fn(f"[prune] Non-fatal async prune warning for {stage_remote_dir}: {exc}")

    th = threading.Thread(target=_worker, name=f"prune_{expected_stage}", daemon=True)
    th.start()
    return th


def _tar_filter_adapter_only(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
    name = os.path.basename(tarinfo.name)
    if name in EXCLUDED_ADAPTER_FILES or (name.startswith("rng_state") and name.endswith(".pth")):
        return None
    return tarinfo


def _build_tar_and_sha256(src_dir: Path, tar_path: Path, *, adapter_only: bool) -> tuple[Path, Path, str]:
    tmp_tar = tar_path.with_name(f".{tar_path.name}.tmp.{os.getpid()}")
    sha_path = tar_path.with_name(tar_path.name + ".sha256")
    tar_filter = _tar_filter_adapter_only if adapter_only else None
    try:
        with tarfile.open(tmp_tar, "w") as tf:
            tf.add(src_dir, arcname=src_dir.name, filter=tar_filter)
        os.replace(tmp_tar, tar_path)
    finally:
        tmp_tar.unlink(missing_ok=True)
    digest = sha256_file(tar_path)
    sha_path.write_text(f"{digest}  {tar_path.name}\n", encoding="utf-8")
    return tar_path, sha_path, digest


def _to_rclone_local_arg(rclone_bin: str, local_path: Path) -> str:
    """Convert `/mnt/<drive>/...` WSL paths to `<DRIVE>:/...` when invoking Windows `rclone.exe`."""
    raw = str(local_path)
    if str(rclone_bin).lower().endswith(".exe"):
        m = re.match(r"^/mnt/([a-zA-Z])/(.*)$", raw)
        if m:
            return f"{m.group(1).upper()}:/{m.group(2)}"
    return raw


def find_host_rclone(explicit_conf: Path | None = None) -> tuple[str | None, list[str]]:
    """Resolve host `rclone` or WSL-interop `rclone.exe` and optional `--config` flags."""
    linux_bin = shutil.which("rclone")
    if linux_bin:
        cfg_flags = ["--config", str(explicit_conf)] if explicit_conf and explicit_conf.is_file() else []
        return linux_bin, cfg_flags
    win_bin = shutil.which("rclone.exe")
    if win_bin:
        return win_bin, []
    return None, []


def _rclone_pull_file(
    rclone_bin: str,
    remote_file: str,
    local_dst: Path,
    *,
    extra_flags: Sequence[str] = (),
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> None:
    local_dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        rclone_bin,
        *extra_flags,
        "copyto",
        remote_file,
        _to_rclone_local_arg(rclone_bin, local_dst),
        "--retries",
        "5",
        "--low-level-retries",
        "10",
    ]
    res = runner(cmd, capture_output=True, text=True, timeout=3600, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"rclone pull failed ({remote_file} -> {local_dst}): {(res.stderr or res.stdout)[-300:]}")


def pull_completed_artifacts_from_gdrive(
    rclone_bin: str,
    remote_dir: str,
    export_dir: Path,
    *,
    expected_bundle_sha256: str | None = None,
    expected_lineage_id: str | None = None,
    extra_flags: Sequence[str] = (),
    log_fn: Callable[[str], None] = print,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Pull verified completed `.basalt`, adapter, and `eval` artifacts from Google Drive to `export_dir`."""
    base = remote_dir.rstrip("/")
    cfg_cmd = [rclone_bin, *extra_flags]

    def _cfg_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if extra_flags and cmd and cmd[0] == rclone_bin:
            cmd = [*cfg_cmd, *cmd[1:]]
        return runner(cmd, **kwargs)

    norm_expected_sha = str(expected_bundle_sha256 or "").strip().lower()
    if norm_expected_sha:
        meta_remote = f"{base}/_LINEAGE_META.json"
        meta = _rclone_read_json_strict(rclone_bin, meta_remote, runner=_cfg_runner)
        if meta is None:
            raise RuntimeError(
                f"Remote lineage metadata missing at {meta_remote}; refusing unverified Drive completion pull."
            )
        stored_sha = str(meta.get("bundle_sha256") or "").strip().lower()
        if not stored_sha or stored_sha != norm_expected_sha:
            raise RuntimeError(
                f"Remote lineage metadata SHA-256 mismatch at {meta_remote}: "
                f"remote={stored_sha!r} != expected={norm_expected_sha!r}; refusing stale/cross-bundle pull."
            )
        if expected_lineage_id:
            stored_lin = str(meta.get("lineage_id") or "").strip()
            if stored_lin != str(expected_lineage_id).strip():
                raise RuntimeError(
                    f"Remote lineage metadata lineage_id mismatch at {meta_remote}: "
                    f"remote={stored_lin!r} != expected={str(expected_lineage_id).strip()!r}"
                )

    plan = discover_remote_resume_plan(rclone_bin, base, runner=_cfg_runner)
    ready_basalt = plan.get("basalt_ready_payload")
    if plan.get("action") != "already_completed" or not isinstance(ready_basalt, dict):
        return {"pulled": False, "reason": f"remote action={plan.get('action')}"}

    export_dir.mkdir(parents=True, exist_ok=True)
    expected_bytes = int(ready_basalt.get("bytes") or 0)
    expected_sha = str(ready_basalt.get("sha256") or "").strip().lower()
    basalt_name = Path(str(ready_basalt.get("out_basalt") or "Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt")).name
    conv_name = Path(str(ready_basalt.get("manifest_path") or f"{basalt_name}.conversion.json")).name

    # Pull basalt metadata + binary
    _rclone_pull_file(rclone_bin, f"{base}/basalt/ready_basalt.json", export_dir / "ready_basalt.json", extra_flags=extra_flags, runner=runner)
    basalt_items = _rclone_lsjson(rclone_bin, f"{base}/basalt", recursive=False, runner=_cfg_runner) or []
    basalt_names = {str(it.get("Name") or "") for it in basalt_items if isinstance(it, dict) and not it.get("IsDir")}
    for meta_name in (conv_name, f"{basalt_name}.sha256"):
        if meta_name in basalt_names:
            _rclone_pull_file(rclone_bin, f"{base}/basalt/{meta_name}", export_dir / meta_name, extra_flags=extra_flags, runner=runner)

    local_basalt = export_dir / basalt_name
    need_dl = True
    if local_basalt.is_file() and (expected_bytes <= 0 or local_basalt.stat().st_size == expected_bytes):
        if not expected_sha or sha256_file(local_basalt) == expected_sha:
            need_dl = False
    if need_dl:
        log_fn(f"[drive-pull] Pulling {base}/basalt/{basalt_name} -> {local_basalt}")
        _rclone_pull_file(rclone_bin, f"{base}/basalt/{basalt_name}", local_basalt, extra_flags=extra_flags, runner=runner)

    actual_bytes = local_basalt.stat().st_size if local_basalt.is_file() else -1
    actual_sha = sha256_file(local_basalt) if local_basalt.is_file() else ""
    if (expected_bytes > 0 and actual_bytes != expected_bytes) or (expected_sha and actual_sha != expected_sha):
        raise RuntimeError(
            f"Drive-pulled .basalt verification failed: bytes={actual_bytes}/{expected_bytes}, sha={actual_sha}/{expected_sha}"
        )

    # Pull stage2_dpo adapter if verified on Drive
    adapter_verified = False
    adapter_path_str: str | None = None
    adapter_sha: str | None = None
    ready_adapter = _rclone_read_json(rclone_bin, f"{base}/stage2_dpo/ready_adapter.json", runner=_cfg_runner)
    if isinstance(ready_adapter, dict) and str(ready_adapter.get("status") or "").lower() == "ready":
        _rclone_pull_file(rclone_bin, f"{base}/stage2_dpo/ready_adapter.json", export_dir / "ready_adapter.json", extra_flags=extra_flags, runner=runner)
        atar_name = Path(str(ready_adapter.get("adapter_tar") or "v4_adapter_final.tar")).name
        exp_ab = int(ready_adapter.get("adapter_tar_bytes") or 0)
        exp_asha = str(ready_adapter.get("adapter_tar_sha256") or "").strip().lower()
        dpo_items = _rclone_lsjson(rclone_bin, f"{base}/stage2_dpo", recursive=False, runner=_cfg_runner) or []
        dpo_names = {str(it.get("Name") or "") for it in dpo_items if isinstance(it, dict) and not it.get("IsDir")}
        if atar_name in dpo_names:
            local_atar = export_dir / atar_name
            _rclone_pull_file(rclone_bin, f"{base}/stage2_dpo/{atar_name}", local_atar, extra_flags=extra_flags, runner=runner)
            got_ab = local_atar.stat().st_size if local_atar.is_file() else -1
            got_asha = sha256_file(local_atar) if local_atar.is_file() else ""
            if (exp_ab <= 0 or got_ab == exp_ab) and (not exp_asha or got_asha == exp_asha):
                adapter_verified = True
                adapter_path_str = str(local_atar)
                adapter_sha = got_asha

    # Pull eval/ & logs if present on Drive; require verified ready_eval.json receipt
    eval_pulled = False
    eval_items = _rclone_lsjson(rclone_bin, f"{base}/eval", recursive=False, runner=_cfg_runner) or []
    eval_files = [str(it.get("Name") or "") for it in eval_items if isinstance(it, dict) and not it.get("IsDir")]
    if eval_files:
        eval_dir = export_dir / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        for fname in eval_files:
            if fname in ("ready_eval.json", "v4_5_run.log", "v4_5_gdrive_sync_state.json") or fname.startswith(("v4_run_", "v4_sync_")):
                _rclone_pull_file(rclone_bin, f"{base}/eval/{fname}", export_dir / fname, extra_flags=extra_flags, runner=runner)
            else:
                _rclone_pull_file(rclone_bin, f"{base}/eval/{fname}", eval_dir / fname, extra_flags=extra_flags, runner=runner)
        ready_eval_local = export_dir / "ready_eval.json"
        if ready_eval_local.is_file():
            try:
                ev_payload = json.loads(ready_eval_local.read_text(encoding="utf-8", errors="replace"))
                if isinstance(ev_payload, dict) and bool(str(ev_payload.get("status") or "").strip()):
                    eval_pulled = True
            except Exception:
                eval_pulled = False

    eval_gate_passed, quality_gate_status = _extract_eval_gate_result(export_dir)
    all_pulled = bool(adapter_verified and eval_pulled)

    return {
        "pulled": all_pulled,
        "basalt_verified": True,
        "basalt_path": str(local_basalt),
        "basalt_bytes": actual_bytes,
        "basalt_sha256": actual_sha,
        "adapter_verified": adapter_verified,
        "adapter_path": adapter_path_str,
        "adapter_sha256": adapter_sha,
        "eval_pulled": eval_pulled,
        "eval_gate_passed": eval_gate_passed,
        "quality_gate_status": quality_gate_status,
    }


def _extract_eval_gate_result(export_dir: Path) -> tuple[bool | None, str]:
    """Extract `(eval_gate_passed, quality_gate_status)` from pulled eval files in `export_dir`."""
    def _read_dict(p: Path) -> dict[str, Any] | None:
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    eval_gate_passed: bool | None = None
    for cand in (
        export_dir / "ready_eval.json",
        export_dir / "eval" / "qwen4_v4_relay_summary.json",
    ):
        data = _read_dict(cand)
        if data and "eval_gate_passed" in data and data.get("eval_gate_passed") is not None:
            eval_gate_passed = bool(data.get("eval_gate_passed"))
            break
    if eval_gate_passed is None:
        eval_rep = _read_dict(export_dir / "eval" / "qwen4_v4_atomic_eval.json")
        if eval_rep:
            if "gate_passed" in eval_rep and eval_rep.get("gate_passed") is not None:
                eval_gate_passed = bool(eval_rep.get("gate_passed"))
            else:
                models = eval_rep.get("models")
                cand_entries: list[dict[str, Any]] = []
                if isinstance(models, list):
                    cand_entries = [m for m in models if isinstance(m, dict)]
                elif isinstance(models, dict):
                    if isinstance(models.get("v4_atomic"), dict):
                        cand_entries = [models["v4_atomic"]]
                    else:
                        cand_entries = [m for m in models.values() if isinstance(m, dict)]
                for entry in reversed(cand_entries):
                    metrics = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else entry
                    if isinstance(metrics, dict) and "gate_passed" in metrics and metrics.get("gate_passed") is not None:
                        eval_gate_passed = bool(metrics.get("gate_passed"))
                        break

    quality_status = (
        "PASSED"
        if eval_gate_passed is True
        else ("FAILED_QUALITY_GATE" if eval_gate_passed is False else "UNKNOWN")
    )
    return eval_gate_passed, quality_status


def verify_or_bind_remote_lineage_bundle(
    rclone_bin: str,
    remote_dir: str,
    *,
    lineage_id: str,
    bundle_name: str,
    bundle_sha256: str,
    bundle_bytes: int,
    work_root: str,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Bind `lineage_id` on Drive to `bundle_sha256` on first run and reject mismatches or read errors on resume."""
    base = remote_dir.rstrip("/")
    meta_remote = f"{base}/_LINEAGE_META.json"
    existing = _rclone_read_json_strict(rclone_bin, meta_remote, runner=runner)
    norm_sha = str(bundle_sha256 or "").strip().lower()
    if existing is not None:
        stored_sha = str(existing.get("bundle_sha256") or "").strip().lower()
        if not stored_sha:
            raise RuntimeError(
                f"Remote lineage metadata {meta_remote} exists without bundle_sha256; refusing to overwrite."
            )
        if stored_sha != norm_sha:
            raise RuntimeError(
                f"Lineage '{lineage_id}' at {base} is already bound to bundle SHA-256 "
                f"{stored_sha}; refusing mismatched bundle {norm_sha} ({bundle_name})"
            )
        return existing

    ls_items = _rclone_lsjson_strict(rclone_bin, base, recursive=True, runner=runner)
    if ls_items is not None:
        non_empty = [
            it
            for it in ls_items
            if isinstance(it, dict) and str(it.get("Path") or it.get("Name") or "").strip() not in ("", "_LINEAGE_META.json")
        ]
        if non_empty:
            raise RuntimeError(
                f"Refusing to bind new bundle to non-empty legacy remote lineage directory without _LINEAGE_META.json: "
                f"{base} (found {len(non_empty)} existing item(s))"
            )

    mkdir_res = runner([rclone_bin, "mkdir", base], capture_output=True, text=True, timeout=60, check=False)
    if mkdir_res.returncode != 0:
        raise RuntimeError(f"Drive mkdir failed for {base}: {(mkdir_res.stderr or mkdir_res.stdout)[-300:]}")

    meta_payload = {
        "lineage_id": lineage_id,
        "bundle_name": bundle_name,
        "bundle_sha256": norm_sha,
        "bundle_bytes": int(bundle_bytes),
        "work_root": work_root,
        "bound_at_utc": utc_now(),
    }
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix="_LINEAGE_META.json", delete=False) as tf:
        json.dump(meta_payload, tf, ensure_ascii=False, indent=2)
        tmp_meta = Path(tf.name)
    try:
        _rclone_copy_verified(rclone_bin, tmp_meta, meta_remote, is_dir=False, runner=runner)
    finally:
        tmp_meta.unlink(missing_ok=True)
    return meta_payload


def upload_dpo_stage_artifacts(
    rclone_bin: str,
    work_root: Path,
    base_remote: str,
    *,
    log_fn: Callable[[str], None] = print,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> None:
    """Upload final DPO adapter archive & verify exact size BEFORE committing `ready_adapter.json`."""
    ready_adapter_p = work_root / "ready_adapter.json"
    sentinel = json.loads(ready_adapter_p.read_text(encoding="utf-8"))
    base = base_remote.rstrip("/")
    atar = Path(str(sentinel.get("adapter_tar") or ""))
    if atar.is_file():
        expected_bytes = int(sentinel.get("adapter_tar_bytes") or atar.stat().st_size)
        if int(atar.stat().st_size) != expected_bytes:
            raise RuntimeError(f"Local adapter_tar size {atar.stat().st_size} != expected {expected_bytes}")
        _rclone_copy_verified(rclone_bin, atar, f"{base}/stage2_dpo/{atar.name}", log_fn=log_fn, runner=runner)
    _rclone_copy_verified(rclone_bin, ready_adapter_p, f"{base}/stage2_dpo/ready_adapter.json", log_fn=log_fn, runner=runner)


def upload_basalt_stage_artifacts(
    rclone_bin: str,
    work_root: Path,
    base_remote: str,
    *,
    log_fn: Callable[[str], None] = print,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> None:
    """Upload 34GB `.basalt` + metadata and verify remote size BEFORE committing `ready_basalt.json`."""
    ready_basalt_p = work_root / "ready_basalt.json"
    sentinel = json.loads(ready_basalt_p.read_text(encoding="utf-8"))
    base = base_remote.rstrip("/")
    out_basalt = Path(str(sentinel.get("out_basalt") or work_root / "Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt"))
    conv_json = Path(str(sentinel.get("manifest_path") or f"{out_basalt}.conversion.json"))
    digest = str(sentinel.get("sha256") or "").strip() or (sha256_file(out_basalt) if out_basalt.is_file() else "")
    if out_basalt.is_file():
        expected_bytes = int(sentinel.get("bytes") or out_basalt.stat().st_size)
        if int(out_basalt.stat().st_size) != expected_bytes:
            raise RuntimeError(f"Local .basalt size {out_basalt.stat().st_size} != expected {expected_bytes}")
        _rclone_copy_verified(rclone_bin, out_basalt, f"{base}/basalt/{out_basalt.name}", log_fn=log_fn, runner=runner)
    if conv_json.is_file():
        _rclone_copy_verified(rclone_bin, conv_json, f"{base}/basalt/{conv_json.name}", log_fn=log_fn, runner=runner)
    if digest:
        sha_p = Path(f"/tmp/{out_basalt.name}.sha256")
        sha_p.write_text(f"{digest}  {out_basalt.name}\n", encoding="utf-8")
        try:
            _rclone_copy_verified(rclone_bin, sha_p, f"{base}/basalt/{sha_p.name}", log_fn=log_fn, runner=runner)
        finally:
            sha_p.unlink(missing_ok=True)
    # Commit sentinel strictly LAST after payload files are verified
    _rclone_copy_verified(rclone_bin, ready_basalt_p, f"{base}/basalt/ready_basalt.json", log_fn=log_fn, runner=runner)


def upload_eval_stage_artifacts(
    rclone_bin: str,
    work_root: Path,
    base_remote: str,
    *,
    run_log: Path,
    log_fn: Callable[[str], None] = print,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> None:
    """Upload eval outputs & run log BEFORE committing `ready_eval.json`."""
    ready_eval_p = work_root / "ready_eval.json"
    base = base_remote.rstrip("/")
    eval_dir = work_root / "eval"
    if eval_dir.is_dir():
        for p in sorted(eval_dir.iterdir()):
            if p.is_file():
                _rclone_copy_verified(rclone_bin, p, f"{base}/eval/{p.name}", log_fn=log_fn, runner=runner)
    if run_log.is_file():
        _rclone_copy_verified(rclone_bin, run_log, f"{base}/eval/{run_log.name}", log_fn=log_fn, runner=runner)
    _rclone_copy_verified(rclone_bin, ready_eval_p, f"{base}/eval/ready_eval.json", log_fn=log_fn, runner=runner)


def _find_local_checkpoints(ckpt_root: Path) -> list[tuple[int, Path]]:
    if not ckpt_root.is_dir():
        return []
    found: dict[int, tuple[float, Path]] = {}
    for p in ckpt_root.rglob("checkpoint-*"):
        if not p.is_dir():
            continue
        step = parse_checkpoint_step(p.name)
        if step is None:
            continue
        ok, _ = is_local_checkpoint_ready(p, require_trainer_state=True)
        if not ok:
            continue
        mtime = p.stat().st_mtime
        if step not in found or mtime > found[step][0]:
            found[step] = (mtime, p)
    return [(step, found[step][1]) for step in sorted(found.keys())]


def run_sync_watcher(
    *,
    work_root: Path,
    remote_dir: str,
    lineage_id: str,
    run_log: Path,
    state_file: Path,
    stop_file: Path,
    poll_sec: float = DEFAULT_POLL_SEC,
    keep_latest: int = DEFAULT_KEEP_CHECKPOINTS,
) -> int:
    def _log(msg: str) -> None:
        sys.stdout.write(f"[{utc_now()}] {msg}\n")
        sys.stdout.flush()

    rclone_bin, drive_runner = resolve_vm_drive_backend(log_fn=_log)
    base = remote_dir.rstrip("/")
    mkdir_res = drive_runner([rclone_bin, "mkdir", base], capture_output=True, text=True, timeout=60, check=False)
    if mkdir_res.returncode != 0:
        raise RuntimeError(f"Drive mkdir failed for {base}: {(mkdir_res.stderr or mkdir_res.stdout)[-300:]}")

    state: dict[str, Any] = {
        "version": "V4.5",
        "pid": os.getpid(),
        "lineage_id": lineage_id,
        "work_root": str(work_root),
        "remote_dir": base,
        "started_at_utc": utc_now(),
        "updated_at_utc": utc_now(),
        "synced_sft_steps": [],
        "synced_dpo_steps": [],
        "uploaded": {
            "sft_merged": False,
            "sft_final": False,
            "dpo_adapter": False,
            "basalt": False,
            "eval_and_logs": False,
        },
        "last_error": None,
    }
    if state_file.is_file():
        try:
            loaded = json.loads(state_file.read_text(encoding="utf-8", errors="replace"))
            if isinstance(loaded, dict) and loaded.get("lineage_id") == lineage_id:
                state.update(loaded)
        except Exception:
            pass
    state["pid"] = os.getpid()

    # Pre-seed already verified remote checkpoints so resume does not re-upload identically restored checkpoints
    try:
        plan = discover_remote_resume_plan(rclone_bin, base, runner=drive_runner)
        state["synced_sft_steps"] = sorted(set(state.get("synced_sft_steps") or []) | set(plan.get("verified_sft_steps") or []))
        state["synced_dpo_steps"] = sorted(set(state.get("synced_dpo_steps") or []) | set(plan.get("verified_dpo_steps") or []))
        if plan.get("action") == "resume_dpo":
            state["uploaded"]["sft_merged"] = True
    except Exception as exc:
        _log(f"[warn] Initial remote seed check warning: {exc}")

    def _save() -> None:
        state["pid"] = os.getpid()
        state["updated_at_utc"] = utc_now()
        write_json_atomic(state_file, state)

    _save()
    _log(f"GDRIVE_SYNC_READY remote={base}")

    while not stop_file.is_file():
        try:
            # 1) Periodic SFT checkpoints (checkpoint-100, 200, ...)
            for step, ckpt_dir in _find_local_checkpoints(work_root / "checkpoints" / "atomic_v4"):
                if step in state["synced_sft_steps"]:
                    continue
                sync_directory_atomic(
                    rclone_bin,
                    local_dir=ckpt_dir,
                    remote_target_dir=f"{base}/checkpoints/sft/checkpoint-{step}",
                    stage="sft",
                    step=step,
                    lineage_id=lineage_id,
                    log_fn=_log,
                    runner=drive_runner,
                )
                state["synced_sft_steps"] = sorted(set(state["synced_sft_steps"]) | {step})
                state["last_error"] = None
                _save()
                prune_remote_old_checkpoints_async(
                    rclone_bin,
                    stage_remote_dir=f"{base}/checkpoints/sft",
                    expected_stage="sft",
                    keep_latest=keep_latest,
                    log_fn=_log,
                    runner=drive_runner,
                )

            # 2) Stage-1 SFT merged checkpoint + final adapter archive
            if is_local_sft_merged_ready(work_root):
                if not state["uploaded"]["sft_merged"]:
                    sync_directory_atomic(
                        rclone_bin,
                        local_dir=work_root / "merged_sft_fp8",
                        remote_target_dir=f"{base}/checkpoints/sft_merged",
                        stage="sft_merged",
                        step=None,
                        lineage_id=lineage_id,
                        log_fn=_log,
                        runner=drive_runner,
                    )
                    state["uploaded"]["sft_merged"] = True
                    state["last_error"] = None
                    _save()

                if not state["uploaded"]["sft_final"]:
                    sft_ckpts = _find_local_checkpoints(work_root / "checkpoints" / "atomic_v4")
                    if sft_ckpts:
                        _, latest_sft = sft_ckpts[-1]
                        tmp_a, tmp_a_sha, _ = _build_tar_and_sha256(latest_sft, Path("/tmp/v4_5_sft_final_adapter.tar"), adapter_only=True)
                        try:
                            _rclone_copy_verified(rclone_bin, tmp_a, f"{base}/stage1_sft/{tmp_a.name}", log_fn=_log, runner=drive_runner)
                            _rclone_copy_verified(rclone_bin, tmp_a_sha, f"{base}/stage1_sft/{tmp_a_sha.name}", log_fn=_log, runner=drive_runner)
                        finally:
                            tmp_a.unlink(missing_ok=True)
                            tmp_a_sha.unlink(missing_ok=True)
                    state["uploaded"]["sft_final"] = True
                    _save()

            # 3) Periodic DPO checkpoints (checkpoint-25, 50, ...)
            for step, ckpt_dir in _find_local_checkpoints(work_root / "checkpoints" / "atomic_v4_dpo"):
                if step in state["synced_dpo_steps"]:
                    continue
                sync_directory_atomic(
                    rclone_bin,
                    local_dir=ckpt_dir,
                    remote_target_dir=f"{base}/checkpoints/dpo/checkpoint-{step}",
                    stage="dpo",
                    step=step,
                    lineage_id=lineage_id,
                    log_fn=_log,
                    runner=drive_runner,
                )
                state["synced_dpo_steps"] = sorted(set(state["synced_dpo_steps"]) | {step})
                state["last_error"] = None
                _save()
                prune_remote_old_checkpoints_async(
                    rclone_bin,
                    stage_remote_dir=f"{base}/checkpoints/dpo",
                    expected_stage="dpo",
                    keep_latest=keep_latest,
                    log_fn=_log,
                    runner=drive_runner,
                )

            # 4) Final Stage-2 DPO adapter archive (payload verified BEFORE ready_adapter.json)
            ready_adapter_p = work_root / "ready_adapter.json"
            if not state["uploaded"]["dpo_adapter"] and ready_adapter_p.is_file():
                upload_dpo_stage_artifacts(rclone_bin, work_root, base, log_fn=_log, runner=drive_runner)
                state["uploaded"]["dpo_adapter"] = True
                _save()

            # 5) Final NVFP4 .basalt (34GB binary verified BEFORE ready_basalt.json)
            ready_basalt_p = work_root / "ready_basalt.json"
            if not state["uploaded"]["basalt"] and ready_basalt_p.is_file():
                upload_basalt_stage_artifacts(rclone_bin, work_root, base, log_fn=_log, runner=drive_runner)
                state["uploaded"]["basalt"] = True
                _save()

            # 6) 3-way eval + logs (eval outputs verified BEFORE ready_eval.json)
            ready_eval_p = work_root / "ready_eval.json"
            if not state["uploaded"]["eval_and_logs"] and ready_eval_p.is_file():
                upload_eval_stage_artifacts(rclone_bin, work_root, base, run_log=run_log, log_fn=_log, runner=drive_runner)
                state["uploaded"]["eval_and_logs"] = True
                _save()
                _rclone_copy_verified(rclone_bin, state_file, f"{base}/eval/{state_file.name}", log_fn=_log, runner=drive_runner)

            if all(bool(state["uploaded"][k]) for k in ("sft_merged", "dpo_adapter", "basalt", "eval_and_logs")):
                _log("[done] All V4.5 checkpoints, basalt, and eval verified on Google Drive.")
                return 0
        except Exception as exc:
            state["last_error"] = f"{type(exc).__name__}: {exc}"
            _save()
            _log(f"[warn] Sync pass exception (will retry): {state['last_error']}")

        end_wait = time.monotonic() + poll_sec
        while time.monotonic() < end_wait and not stop_file.is_file():
            time.sleep(min(2.0, max(0.2, end_wait - time.monotonic())))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="V4.5 Atomic Google Drive Checkpoint Sync & Recovery")
    p.add_argument("--mode", choices=("watch", "discover", "restore"), default="watch")
    p.add_argument("--work-root", default=os.environ.get("AIRI_V4_WORK_ROOT", "/content/train_work_qwen4_v4_5"))
    p.add_argument("--remote-dir", default=os.environ.get("AIRI_V4_5_REMOTE_DIR", ""))
    p.add_argument("--lineage-id", default=os.environ.get("AIRI_V4_5_LINEAGE_ID", "default"))
    p.add_argument("--run-log", default="/content/v4_5_run.log")
    p.add_argument("--state-file", default="/content/v4_5_gdrive_sync_state.json")
    p.add_argument("--stop-file", default="/content/v4_5_gdrive_sync.stop")
    p.add_argument("--poll-sec", type=float, default=DEFAULT_POLL_SEC)
    p.add_argument("--keep-latest", type=int, default=DEFAULT_KEEP_CHECKPOINTS)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    remote_dir = args.remote_dir.strip() or lineage_remote_dir(args.lineage_id)
    work_root = Path(args.work_root)
    if args.mode == "discover":
        rc_bin, runner = resolve_vm_drive_backend()
        plan = discover_remote_resume_plan(rc_bin, remote_dir, runner=runner)
        print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
        return 0
    if args.mode == "restore":
        rc_bin, runner = resolve_vm_drive_backend()
        res = restore_remote_resume_plan(rc_bin, remote_dir, work_root, runner=runner)
        print("RESUME_PLAN:" + json.dumps(res, ensure_ascii=False), flush=True)
        return 0
    return run_sync_watcher(
        work_root=work_root,
        remote_dir=remote_dir,
        lineage_id=args.lineage_id,
        run_log=Path(args.run_log),
        state_file=Path(args.state_file),
        stop_file=Path(args.stop_file),
        poll_sec=float(args.poll_sec),
        keep_latest=int(args.keep_latest),
    )


if __name__ == "__main__":
    raise SystemExit(main())
