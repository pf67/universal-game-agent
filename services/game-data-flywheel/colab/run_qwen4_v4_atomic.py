#!/usr/bin/env python3
"""Colab G4 V4 Pure-Atomic Relay: bundle unpack -> replay mix -> LoRA -> .basalt -> Atomic Gate Eval."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path
from typing import Any, Sequence

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from colab.prepare_web_grounding_atomic import prepare_web_grounding_atomic  # noqa: E402
from colab.quantize_to_ninfer import _atomic_copy_file  # noqa: E402
from colab.train_qwen38_qlora import (  # noqa: E402
    _find_latest_checkpoint,
    _prepare_base_model,
    _probe_swift_supported_flags,
    _sync_dir_tar_to_drive,
)
from colab.train_qwen4_lora import (  # noqa: E402
    build_qwen4_swift_dpo_command,
    build_qwen4_swift_stage_command,
    merge_lora_into_qwen4_checkpoint,
)
from flywheel.exporter.atomic_sft_packer import convert_sash_jsonl_to_atomic  # noqa: E402


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_lineage_token(lineage_id: str | None) -> str:
    raw = str(lineage_id or "").strip()
    if not raw:
        return ""
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._") or "lineage"
    return f"{cleaned[:55]}_{digest}"


def _extract_atomic_version_tag(path: Path) -> str | None:
    """Extract canonical `v4_N` tag from an atomic JSONL filename when present."""
    m = re.search(r"atomic_(v4_\d+)_", path.name)
    return m.group(1) if m else None


def _purge_work_root_training_state(work_root: Path) -> None:
    """Remove mutable checkpoints, merged weights, evals, and `ready_*.json` sentinels in `work_root`."""
    for sentinel in work_root.glob("ready_*.json"):
        if sentinel.is_file() or sentinel.is_symlink():
            sentinel.unlink()
    for dname in ("checkpoints", "merged_sft_fp8", "merged_qwen4_fp8", "eval"):
        dpath = work_root / dname
        if dpath.is_dir():
            shutil.rmtree(dpath, ignore_errors=True)
        elif dpath.is_file() or dpath.is_symlink():
            dpath.unlink()


def _guard_work_root_lineage(
    work_root: Path,
    lineage_id: str | None,
    *,
    dry_run: bool,
    explicit_resume_paths: Sequence[Path],
) -> None:
    """Prevent stale checkpoints or sentinels from another lineage contaminating `work_root`."""
    if dry_run or not lineage_id:
        return
    owner_p = work_root / ".lineage_owner.json"
    existing_owner: str | None = None
    if owner_p.is_file():
        try:
            data = json.loads(owner_p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(data, dict):
                raw_owner = str(data.get("lineage_id") or "").strip()
                if raw_owner:
                    existing_owner = raw_owner
        except Exception:
            existing_owner = "__corrupt__"

    stale_paths = [
        *work_root.glob("ready_*.json"),
        work_root / "checkpoints",
        work_root / "merged_sft_fp8",
        work_root / "merged_qwen4_fp8",
        work_root / "eval",
    ]
    has_stale = any(p.exists() for p in stale_paths)
    if existing_owner is not None and existing_owner != lineage_id:
        resolved_root = work_root.resolve()
        for rp in explicit_resume_paths:
            try:
                rp.resolve().relative_to(resolved_root)
            except ValueError:
                continue
            raise RuntimeError(
                f"work_root {work_root} belongs to lineage '{existing_owner}', refusing explicit resume path {rp} under new lineage '{lineage_id}'"
            )
        _purge_work_root_training_state(work_root)
    elif existing_owner is None and has_stale and not explicit_resume_paths:
        _purge_work_root_training_state(work_root)

    _write_json_atomic(owner_p, {"lineage_id": lineage_id})


def resolve_effective_drive_root(
    explicit_drive_root: str | None = None,
    *,
    lineage_id: str | None = None,
) -> Path:
    """Return mounted Drive root or local fallback stage, isolated by `lineage_id` when given."""
    safe_lineage = _sanitize_lineage_token(lineage_id)
    if explicit_drive_root:
        base = Path(explicit_drive_root)
        cand = (base / safe_lineage) if (safe_lineage and base.name != safe_lineage) else base
        if cand.is_dir() or (str(cand).startswith("/content/drive") and Path("/content/drive/MyDrive").is_dir()) or not str(cand).startswith("/content/drive"):
            cand.mkdir(parents=True, exist_ok=True)
            return cand
    drive_mounted_root = Path("/content/drive/MyDrive/airi_flywheel_30tb")
    if drive_mounted_root.is_dir() or (os.path.ismount("/content/drive") and Path("/content/drive/MyDrive").is_dir()):
        cand = (drive_mounted_root / "runs" / safe_lineage) if safe_lineage else drive_mounted_root
        cand.mkdir(parents=True, exist_ok=True)
        return cand
    local_base = Path("/content/local_drive_stage")
    local_stage = (local_base / safe_lineage) if safe_lineage else local_base
    local_stage.mkdir(parents=True, exist_ok=True)
    return local_stage


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _find_best_or_latest_checkpoint(output_dir: Path) -> Path | None:
    """Resolve `best_model_checkpoint` from ms-swift/HF `trainer_state.json` or `logging.jsonl`, else latest."""
    if not output_dir.is_dir():
        return None

    def _is_valid_ckpt(cand: Path) -> bool:
        return cand.is_dir() and (
            (cand / "adapter_model.safetensors").is_file()
            or (cand / "adapter_config.json").is_file()
            or (cand / "config.json").is_file()
        )

    best_candidates: list[tuple[float, Path]] = []
    for state_p in output_dir.rglob("trainer_state.json"):
        try:
            st = json.loads(state_p.read_text(encoding="utf-8"))
            raw_best = st.get("best_model_checkpoint")
            if raw_best:
                p = Path(str(raw_best))
                if not p.is_dir():
                    p = state_p.parent.parent / p.name
                if _is_valid_ckpt(p):
                    best_candidates.append((state_p.stat().st_mtime, p))
        except Exception:
            continue

    for log_p in output_dir.rglob("logging.jsonl"):
        try:
            lines = [ln for ln in log_p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            for ln in reversed(lines):
                rec = json.loads(ln)
                raw_best = rec.get("best_model_checkpoint")
                if raw_best:
                    p = Path(str(raw_best))
                    if not p.is_dir():
                        p = log_p.parent / p.name
                    if _is_valid_ckpt(p):
                        best_candidates.append((log_p.stat().st_mtime, p))
                    break
        except Exception:
            continue

    if best_candidates:
        best_candidates.sort(key=lambda item: item[0], reverse=True)
        return best_candidates[0][1]
    return _find_latest_checkpoint(output_dir)


def _unpack_bundle_tar(bundle_tar: Path, target_dir: Path) -> None:
    if not bundle_tar.is_file():
        raise FileNotFoundError(f"V4 atomic bundle tar not found: {bundle_tar}")
    target_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale top-level atomic JSONLs from prior runs so hot-starts never mix bundle versions.
    for old_jsonl in target_dir.glob("atomic_v4*.jsonl"):
        if old_jsonl.is_file() or old_jsonl.is_symlink():
            old_jsonl.unlink()
    with tarfile.open(bundle_tar, "r") as tf:
        try:
            tf.extractall(target_dir, filter="data")
        except TypeError:
            tf.extractall(target_dir)


def resolve_atomic_dataset_files(
    atomic_dir: Path,
    *,
    explicit_dpo: str | None = None,
    explicit_dpo_val: str | None = None,
    enable_dpo: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Resolve strictly version-locked SFT train/val and DPO JSONLs with zero cross-version or generic mixing."""
    version_specs: list[tuple[str, str, str, str, str]] = [
        ("v4_7", "atomic_v4_7_train.jsonl", "atomic_v4_7_val.jsonl", "atomic_v4_7_dpo.jsonl", "atomic_v4_7_dpo_val.jsonl"),
        ("v4_6", "atomic_v4_6_train.jsonl", "atomic_v4_6_val.jsonl", "atomic_v4_6_dpo.jsonl", "atomic_v4_6_dpo_val.jsonl"),
        ("v4_5", "atomic_v4_5_train.jsonl", "atomic_v4_5_val.jsonl", "atomic_v4_5_dpo.jsonl", "atomic_v4_5_dpo_val.jsonl"),
    ]
    if not dry_run:
        present_vtrains = sorted(
            p.name for p in atomic_dir.iterdir() if p.is_file() and re.fullmatch(r"atomic_v4_\d+_train\.jsonl", p.name)
        )
        if len(present_vtrains) > 1:
            raise RuntimeError(f"Ambiguous multiple versioned SFT train files in {atomic_dir}: {present_vtrains}")

    dataset_version = "v4_generic"
    train_jsonl = atomic_dir / "atomic_v4_train.jsonl"
    val_jsonl = atomic_dir / "atomic_v4_val.jsonl"

    for ver, tr_name, val_name, _dpo_name, _dpo_val_name in version_specs:
        tr_p = atomic_dir / tr_name
        if tr_p.is_file():
            dataset_version = ver
            train_jsonl = tr_p
            chosen_val = atomic_dir / val_name
            val_jsonl = chosen_val
            if not dry_run and not chosen_val.is_file():
                mismatched_vals = sorted(
                    p.name
                    for p in atomic_dir.iterdir()
                    if p.is_file()
                    and p.name != val_name
                    and (p.name == "atomic_v4_val.jsonl" or re.fullmatch(r"atomic_v4_\d+_val\.jsonl", p.name))
                )
                if mismatched_vals:
                    raise RuntimeError(
                        f"Refusing to mix {ver} SFT ({train_jsonl.name}) with non-matching val file(s): "
                        f"{mismatched_vals} (expected {val_name})"
                    )
            break

    if dataset_version == "v4_generic" and not dry_run:
        versioned_vals = sorted(
            p.name for p in atomic_dir.iterdir() if p.is_file() and re.fullmatch(r"atomic_v4_\d+_val\.jsonl", p.name)
        )
        if versioned_vals:
            raise RuntimeError(
                f"Refusing to mix v4_generic SFT ({train_jsonl.name}) with versioned val file(s): {versioned_vals}"
            )

    dpo_jsonl_path: Path | None = None
    dpo_val_jsonl_path: Path | None = None

    if enable_dpo:
        if dataset_version in ("v4_7", "v4_6", "v4_5"):
            expected_dpo = f"atomic_{dataset_version}_dpo.jsonl"
            expected_dpo_val = f"atomic_{dataset_version}_dpo_val.jsonl"
            if explicit_dpo:
                cand = Path(explicit_dpo)
                if dry_run or (cand.is_file() and cand.stat().st_size > 0):
                    dpo_ver = _extract_atomic_version_tag(cand)
                    if dpo_ver != dataset_version:
                        raise RuntimeError(
                            f"Refusing to mix {dataset_version} SFT ({train_jsonl.name}) with "
                            f"explicit non-matching DPO file: {cand} (detected {dpo_ver!r}, expected {dataset_version!r})"
                        )
                    dpo_jsonl_path = cand
            else:
                cand = atomic_dir / expected_dpo
                if cand.is_file() and cand.stat().st_size > 0:
                    dpo_jsonl_path = cand
                elif dry_run:
                    dpo_jsonl_path = cand
                else:
                    other_dpo = sorted(
                        p.name
                        for p in atomic_dir.glob("atomic_v4*_dpo.jsonl")
                        if p.name != expected_dpo and p.is_file()
                    )
                    if other_dpo:
                        raise RuntimeError(
                            f"Refusing to mix {dataset_version} SFT ({train_jsonl.name}) with "
                            f"mismatched DPO file(s): {other_dpo} (expected {expected_dpo})"
                        )

            if explicit_dpo_val:
                vcand = Path(explicit_dpo_val)
                if dry_run or (vcand.is_file() and vcand.stat().st_size > 0):
                    dv_ver = _extract_atomic_version_tag(vcand)
                    if dv_ver != dataset_version:
                        raise RuntimeError(
                            f"Refusing to mix {dataset_version} DPO with explicit non-matching DPO val file: "
                            f"{vcand} (detected {dv_ver!r}, expected {dataset_version!r})"
                        )
                    dpo_val_jsonl_path = vcand
            else:
                vcand = atomic_dir / expected_dpo_val
                if vcand.is_file() and vcand.stat().st_size > 0:
                    dpo_val_jsonl_path = vcand
                elif not dry_run:
                    other_dpo_vals = sorted(
                        p.name
                        for p in atomic_dir.glob("atomic_v4*_dpo_val.jsonl")
                        if p.name != expected_dpo_val and p.is_file() and p.stat().st_size > 0
                    )
                    if other_dpo_vals:
                        raise RuntimeError(
                            f"Refusing to mix {dataset_version} DPO with mismatched DPO val file(s): "
                            f"{other_dpo_vals} (expected {expected_dpo_val})"
                        )
        else:
            # Strict v4_generic locking: only unversioned atomic_v4_dpo.jsonl & atomic_v4_dpo_val.jsonl allowed
            if explicit_dpo:
                cand = Path(explicit_dpo)
                if dry_run or (cand.is_file() and cand.stat().st_size > 0):
                    dpo_ver = _extract_atomic_version_tag(cand)
                    if dpo_ver is not None:
                        raise RuntimeError(
                            f"Refusing to mix v4_generic SFT ({train_jsonl.name}) with "
                            f"explicit versioned DPO file: {cand} (detected {dpo_ver})"
                        )
                    dpo_jsonl_path = cand
            else:
                cand = atomic_dir / "atomic_v4_dpo.jsonl"
                if cand.is_file() and cand.stat().st_size > 0:
                    dpo_jsonl_path = cand
                elif dry_run:
                    dpo_jsonl_path = cand
                else:
                    versioned_dpos = sorted(
                        p.name
                        for p in atomic_dir.glob("atomic_v4_*_dpo.jsonl")
                        if _extract_atomic_version_tag(p) is not None and p.is_file()
                    )
                    if versioned_dpos:
                        raise RuntimeError(
                            f"Refusing to mix v4_generic SFT ({train_jsonl.name}) with "
                            f"versioned DPO file(s): {versioned_dpos} (expected atomic_v4_dpo.jsonl)"
                        )

            if explicit_dpo_val:
                vcand = Path(explicit_dpo_val)
                if dry_run or (vcand.is_file() and vcand.stat().st_size > 0):
                    dv_ver = _extract_atomic_version_tag(vcand)
                    if dv_ver is not None:
                        raise RuntimeError(
                            f"Refusing to mix v4_generic DPO with explicit versioned DPO val file: "
                            f"{vcand} (detected {dv_ver})"
                        )
                    dpo_val_jsonl_path = vcand
            else:
                vcand = atomic_dir / "atomic_v4_dpo_val.jsonl"
                if vcand.is_file() and vcand.stat().st_size > 0:
                    dpo_val_jsonl_path = vcand
                elif not dry_run:
                    versioned_dpo_vals = sorted(
                        p.name
                        for p in atomic_dir.glob("atomic_v4_*_dpo_val.jsonl")
                        if _extract_atomic_version_tag(p) is not None and p.is_file() and p.stat().st_size > 0
                    )
                    if versioned_dpo_vals:
                        raise RuntimeError(
                            f"Refusing to mix v4_generic DPO with versioned DPO val file(s): "
                            f"{versioned_dpo_vals} (expected atomic_v4_dpo_val.jsonl)"
                        )

        if dpo_jsonl_path is None:
            raise RuntimeError(
                f"DPO is enabled (--enable-dpo) but matching {dataset_version} DPO dataset file is missing in {atomic_dir}"
            )
        if not dry_run and (not dpo_jsonl_path.is_file() or dpo_jsonl_path.stat().st_size == 0):
            raise RuntimeError(
                f"DPO is enabled (--enable-dpo) but DPO dataset file is missing or empty: {dpo_jsonl_path}"
            )

    return {
        "dataset_version": dataset_version,
        "train_jsonl": train_jsonl,
        "val_jsonl": val_jsonl,
        "dpo_jsonl": dpo_jsonl_path,
        "dpo_val_jsonl": dpo_val_jsonl_path,
    }


def _prepare_general_replay(
    *,
    src_jsonl: Path,
    src_image_root: Path,
    dst_dir: Path,
    max_count: int,
    seed: int,
) -> Path | None:
    if not src_jsonl.is_file() or max_count <= 0:
        return None
    rows = [json.loads(ln) for ln in src_jsonl.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    if not rows:
        return None
    rng = random.Random(seed)
    rng.shuffle(rows)
    selected: list[dict[str, Any]] = []
    for row in rows:
        if len(selected) >= int(max_count):
            break
        imgs = [str(x) for x in (row.get("images") or [])]
        ok = True
        for rel in imgs:
            src_img = src_image_root / rel
            if not src_img.is_file():
                ok = False
                break
            _link_or_copy(src_img, dst_dir / rel)
        if ok:
            selected.append(row)
    if not selected:
        return None
    out_jsonl = dst_dir / "general_replay_v4.jsonl"
    out_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in selected) + "\n",
        encoding="utf-8",
    )
    return out_jsonl


def _run_subprocess(cmd: list[str], *, env: dict[str, str], cwd: Path, dry_run: bool) -> None:
    print("CMD:", " ".join(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, env=env, cwd=str(cwd), check=True)


def run_v4_atomic_relay(args: argparse.Namespace) -> dict[str, Any]:
    """Execute V4 Pure-Atomic SFT -> Surgical FP8 Merge -> `.basalt` -> Atomic Gate Eval."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    work_root = Path(args.work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    lineage_id = str(getattr(args, "lineage_id", "") or "").strip() or None
    run_nonce = str(os.environ.get("AIRI_V4_RUN_NONCE") or "").strip() or None
    explicit_resume_paths: list[Path] = []
    if getattr(args, "sft_resume_checkpoint", None):
        explicit_resume_paths.append(Path(args.sft_resume_checkpoint))
    if getattr(args, "dpo_resume_checkpoint", None):
        explicit_resume_paths.append(Path(args.dpo_resume_checkpoint))
    if getattr(args, "reuse_sft_merged", False):
        explicit_resume_paths.append(work_root / "merged_sft_fp8")
    _guard_work_root_lineage(
        work_root,
        lineage_id,
        dry_run=bool(args.dry_run),
        explicit_resume_paths=explicit_resume_paths,
    )
    atomic_dir = work_root / "atomic_export"
    atomic_dir.mkdir(parents=True, exist_ok=True)
    drive_root = (
        resolve_effective_drive_root(args.drive_root, lineage_id=lineage_id)
        if args.drive_root
        else (
            resolve_effective_drive_root(str(work_root / "dry_drive"), lineage_id=lineage_id)
            if args.dry_run
            else resolve_effective_drive_root(None, lineage_id=lineage_id)
        )
    )

    if not args.dry_run and args.bundle_tar:
        _unpack_bundle_tar(Path(args.bundle_tar), atomic_dir)

    ds_info = resolve_atomic_dataset_files(
        atomic_dir,
        explicit_dpo=getattr(args, "dpo_jsonl", None),
        explicit_dpo_val=getattr(args, "dpo_val_jsonl", None),
        enable_dpo=bool(getattr(args, "enable_dpo", False)),
        dry_run=bool(args.dry_run),
    )
    dataset_version = str(ds_info["dataset_version"])
    train_jsonl: Path = ds_info["train_jsonl"]
    val_jsonl: Path = ds_info["val_jsonl"]
    if not args.dry_run and (not train_jsonl.is_file() or train_jsonl.stat().st_size == 0):
        raise RuntimeError(f"V4 atomic train JSONL missing or empty: {train_jsonl}")

    sash_dir = Path(args.sash_dir) if args.sash_dir else None
    sash_replay_jsonl: Path | None = None
    sash_replay_count_actual = 0
    if not args.dry_run and sash_dir and sash_dir.is_dir() and int(args.sash_replay_count) > 0:
        s2_path = sash_dir / "stage2_sash_train.jsonl"
        s1_path = sash_dir / "stage1_instant_train.jsonl"
        replay_rows: list[dict[str, Any]] = []
        target = int(args.sash_replay_count)
        if s2_path.is_file():
            replay_rows.extend(
                convert_sash_jsonl_to_atomic(
                    sash_jsonl=s2_path,
                    sash_root=sash_dir,
                    out_dir=atomic_dir,
                    max_samples=max(1, (target * 2) // 3),
                    seed=args.seed,
                )
            )
        if s1_path.is_file() and len(replay_rows) < target:
            replay_rows.extend(
                convert_sash_jsonl_to_atomic(
                    sash_jsonl=s1_path,
                    sash_root=sash_dir,
                    out_dir=atomic_dir,
                    max_samples=target - len(replay_rows),
                    seed=args.seed + 13,
                )
            )
        if replay_rows:
            sash_replay_jsonl = atomic_dir / "sash_replay_v4.jsonl"
            sash_replay_jsonl.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in replay_rows) + "\n",
                encoding="utf-8",
            )
            sash_replay_count_actual = len(replay_rows)
    elif args.dry_run and int(args.sash_replay_count) > 0:
        sash_replay_jsonl = atomic_dir / "sash_replay_v4.jsonl"

    general_src = (
        Path(args.general_mix_jsonl)
        if args.general_mix_jsonl
        else (sash_dir / "general_mix_stage2.jsonl" if sash_dir else None)
    )
    general_replay_jsonl: Path | None = None
    if not args.dry_run and general_src is not None and general_src.is_file():
        general_replay_jsonl = _prepare_general_replay(
            src_jsonl=general_src,
            src_image_root=general_src.parent,
            dst_dir=atomic_dir,
            max_count=int(args.general_replay_count),
            seed=args.seed,
        )
    elif args.dry_run and int(args.general_replay_count) > 0:
        general_replay_jsonl = atomic_dir / "general_replay_v4.jsonl"

    web_grounding_train_jsonl: Path | None = None
    web_grounding_val_jsonl: Path | None = None
    web_grounding_manifest: dict[str, Any] | None = None
    if not getattr(args, "skip_web_grounding", False) and int(getattr(args, "web_grounding_count", 0)) > 0:
        if not args.dry_run:
            last_wg_exc: Exception | None = None
            for wg_attempt in range(1, 4):
                try:
                    web_grounding_manifest = prepare_web_grounding_atomic(
                        out_dir=atomic_dir,
                        train_count=int(args.web_grounding_count),
                        val_count=int(getattr(args, "web_grounding_val_count", 24)),
                        seed=int(args.seed),
                    )
                    last_wg_exc = None
                    break
                except Exception as exc:
                    last_wg_exc = exc
                    print(
                        f"[v4-relay] prepare_web_grounding_atomic attempt {wg_attempt}/3 failed: {exc}",
                        flush=True,
                    )
                    if wg_attempt < 3:
                        time.sleep(15)
            if last_wg_exc is not None:
                raise last_wg_exc
            tr_cand = Path(web_grounding_manifest["train_jsonl"])
            val_cand = Path(web_grounding_manifest["val_jsonl"])
            if tr_cand.is_file() and tr_cand.stat().st_size > 0:
                web_grounding_train_jsonl = tr_cand
            if val_cand.is_file() and val_cand.stat().st_size > 0:
                web_grounding_val_jsonl = val_cand
        else:
            web_grounding_train_jsonl = atomic_dir / "web_grounding_atomic_train.jsonl"
            if int(getattr(args, "web_grounding_val_count", 0)) > 0:
                web_grounding_val_jsonl = atomic_dir / "web_grounding_atomic_val.jsonl"

    local_base_dir = _prepare_base_model(
        base_model=args.base_model,
        local_base_dir=Path(args.local_base_dir),
        drive_root=drive_root,
        cache_to_drive=False,
        dry_run=args.dry_run,
    )

    ckpt_out = work_root / "checkpoints" / "atomic_v4"
    merged_out = work_root / "merged_qwen4_fp8"
    explicit_sft_resume = Path(args.sft_resume_checkpoint) if getattr(args, "sft_resume_checkpoint", None) else None
    if not args.dry_run and explicit_sft_resume is not None and not explicit_sft_resume.is_dir():
        raise FileNotFoundError(f"Requested --sft-resume-checkpoint directory not found: {explicit_sft_resume}")
    resume_ckpt = explicit_sft_resume if explicit_sft_resume is not None else (_find_latest_checkpoint(ckpt_out) if not args.dry_run else None)
    init_adapter = Path(args.init_adapter) if args.init_adapter else None
    if not args.dry_run and init_adapter is not None and not init_adapter.is_dir():
        raise FileNotFoundError(f"Requested --init-adapter directory not found: {init_adapter}")

    env = os.environ.copy()
    env["ROOT_IMAGE_DIR"] = str(atomic_dir)
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    exp_arg = str(getattr(args, "experts_impl", "auto") or "auto").strip().lower()
    if exp_arg != "auto":
        env["AIRI_QWEN4_EXPERTS_IMPL"] = exp_arg
    env["AIRI_MAX_INIT_LOSS"] = str(float(getattr(args, "max_init_loss", 4.5)))
    env["AIRI_MIN_INIT_TOKEN_ACC"] = str(float(getattr(args, "min_init_token_acc", 0.35)))

    sft_flags = _probe_swift_supported_flags("sft") if not args.dry_run else None
    requested_train_effort = str(getattr(args, "train_reasoning_effort", "high") or "high").strip().lower()
    if requested_train_effort not in ("low", "high", "xhigh"):
        requested_train_effort = "high"
    # NOTICE: ms-swift's Qwen4MoeTemplate defaults to `Reasoning effort is set to high.` whenever
    # `--reasoning_effort` is absent from swift's CLI flags (verified in V4.6 G4 logs). Always align
    # eval's `--fast-concise-effort` to the effective effort actually rendered during SFT/DPO!
    swift_supports_effort = (sft_flags is not None) and ("--reasoning_effort" in sft_flags)
    if args.dry_run:
        effective_train_effort = requested_train_effort
    elif swift_supports_effort:
        effective_train_effort = requested_train_effort
    else:
        if requested_train_effort != "high":
            print(
                f"[v4-relay] NOTICE: ms-swift sft does not expose --reasoning_effort; Qwen4MoeTemplate renders "
                f"'high' during training. Aligning eval --fast-concise-effort to 'high' (requested {requested_train_effort!r}).",
                flush=True,
            )
        effective_train_effort = "high"
    extra_datasets_list = [
        str(p) for p in (sash_replay_jsonl, web_grounding_train_jsonl) if p is not None
    ]
    extra_datasets = extra_datasets_list or None
    train_cmd = build_qwen4_swift_stage_command(
        model_path=local_base_dir,
        train_jsonl=train_jsonl,
        val_jsonl=val_jsonl if (args.dry_run or (val_jsonl.is_file() and val_jsonl.stat().st_size > 0)) else None,
        output_dir=ckpt_out,
        lora_rank=int(args.lora_rank),
        lora_alpha=int(args.lora_alpha),
        num_epochs=float(args.epochs),
        learning_rate=float(args.lr),
        max_length=int(args.max_length),
        batch_size=1,
        grad_accum=16,
        save_steps=int(args.save_steps),
        save_total_limit=int(getattr(args, "save_total_limit", 2)),
        experts_impl=args.experts_impl,
        init_adapters=None if resume_ckpt is not None else init_adapter,
        resume_checkpoint=resume_ckpt,
        general_mix_dataset=str(general_replay_jsonl) if general_replay_jsonl is not None else None,
        extra_datasets=extra_datasets,
        supported_flags=sft_flags,
        reasoning_effort=effective_train_effort,
    )

    if not args.skip_train and not getattr(args, "skip_sft", False):
        _run_subprocess(train_cmd, env=env, cwd=SERVICE_DIR, dry_run=args.dry_run)

    sft_adapter = _find_latest_checkpoint(ckpt_out) or init_adapter or ckpt_out
    final_adapter = sft_adapter

    dpo_cmd: list[str] | None = None
    dpo_jsonl_path: Path | None = ds_info["dpo_jsonl"]
    dpo_val_jsonl_path: Path | None = ds_info["dpo_val_jsonl"]
    sft_merged_out = work_root / "merged_sft_fp8"
    dpo_used_merged_sft = False
    merge_base_for_final = local_base_dir
    if getattr(args, "enable_dpo", False):
        if dpo_jsonl_path is None:
            raise RuntimeError(
                f"DPO is enabled (--enable-dpo) but matching DPO dataset file is missing in {atomic_dir}"
            )
        if True:
            dpo_eval_steps = int(getattr(args, "dpo_eval_steps", 25))
            dpo_save_steps = int(getattr(args, "dpo_save_steps", 0) or dpo_eval_steps)
            if dpo_val_jsonl_path is not None and dpo_eval_steps > 0 and dpo_save_steps % dpo_eval_steps != 0:
                # Keep save_steps aligned to eval_steps so peak eval_loss checkpoints are always persisted!
                dpo_save_steps = dpo_eval_steps
            dpo_load_best = bool(dpo_val_jsonl_path is not None and getattr(args, "dpo_load_best_model_at_end", True))
            dpo_ckpt_out = work_root / "checkpoints" / "atomic_v4_dpo"
            explicit_dpo_resume = Path(args.dpo_resume_checkpoint) if getattr(args, "dpo_resume_checkpoint", None) else None
            if not args.dry_run and explicit_dpo_resume is not None and not explicit_dpo_resume.is_dir():
                raise FileNotFoundError(f"Requested --dpo-resume-checkpoint directory not found: {explicit_dpo_resume}")
            dpo_resume = (
                explicit_dpo_resume
                if explicit_dpo_resume is not None
                else (_find_latest_checkpoint(dpo_ckpt_out) if not args.dry_run else None)
            )
            rlhf_flags = _probe_swift_supported_flags("rlhf") if not args.dry_run else None
            merge_sft_first = bool(getattr(args, "dpo_merge_sft_before_dpo", True))
            if merge_sft_first:
                # Merge Stage-1 SFT LoRA into `merged_sft_fp8` so DPO's PEFT `disable_adapter()`
                # evaluates ref_model == exact Stage-1 SFT rather than un-finetuned Base!
                dpo_used_merged_sft = True
                sft_merged_sentinel = work_root / "ready_sft_merged.json"
                can_reuse_sft_merged = (
                    not args.dry_run
                    and (sft_merged_out / "config.json").is_file()
                    and (bool(getattr(args, "reuse_sft_merged", False)) or sft_merged_sentinel.is_file())
                )
                if not args.dry_run and not args.skip_train and not can_reuse_sft_merged:
                    merge_lora_into_qwen4_checkpoint(
                        base_model_dir=local_base_dir,
                        adapter_dir=sft_adapter,
                        merged_out_dir=sft_merged_out,
                    )
                    _write_json_atomic(
                        sft_merged_sentinel,
                        {
                            "status": "ready",
                            "lineage_id": lineage_id,
                            "run_nonce": run_nonce,
                            "merged_dir": str(sft_merged_out),
                            "sft_adapter": str(sft_adapter),
                        },
                    )
                dpo_model_path = sft_merged_out
                dpo_init_adapters: Path | None = None
                merge_base_for_final = sft_merged_out
            else:
                dpo_model_path = local_base_dir
                dpo_init_adapters = sft_adapter

            dpo_env = dict(env)
            dpo_env["AIRI_MAX_INIT_DPO_ABS_MARGIN"] = str(float(getattr(args, "max_init_dpo_abs_margin", 1.5)))
            dpo_env["AIRI_MIN_INIT_DPO_LOSS"] = str(float(getattr(args, "min_init_dpo_loss", 0.45)))
            dpo_env["AIRI_MAX_INIT_DPO_LOSS"] = str(float(getattr(args, "max_init_dpo_loss", 1.25)))

            dpo_cmd = build_qwen4_swift_dpo_command(
                model_path=dpo_model_path,
                dpo_jsonl=dpo_jsonl_path,
                init_adapters=dpo_init_adapters,
                val_jsonl=dpo_val_jsonl_path,
                output_dir=dpo_ckpt_out,
                lora_rank=int(getattr(args, "dpo_lora_rank", 16)),
                lora_alpha=int(getattr(args, "dpo_lora_alpha", 32)),
                beta=float(getattr(args, "dpo_beta", 0.1)),
                rpo_alpha=float(getattr(args, "dpo_rpo_alpha", 0.2)),
                num_epochs=float(getattr(args, "dpo_epochs", 1.0)),
                learning_rate=float(getattr(args, "dpo_lr", 2.5e-6)),
                max_length=int(args.max_length),
                save_steps=dpo_save_steps,
                save_total_limit=int(getattr(args, "dpo_save_total_limit", 2)),
                eval_steps=dpo_eval_steps,
                load_best_model_at_end=dpo_load_best,
                experts_impl=args.experts_impl,
                resume_checkpoint=dpo_resume,
                supported_flags=rlhf_flags,
                reasoning_effort=effective_train_effort,
            )
            if not args.skip_train:
                _run_subprocess(dpo_cmd, env=dpo_env, cwd=SERVICE_DIR, dry_run=args.dry_run)
                dpo_ckpt = (
                    _find_best_or_latest_checkpoint(dpo_ckpt_out)
                    if getattr(args, "dpo_load_best_model_at_end", True)
                    else _find_latest_checkpoint(dpo_ckpt_out)
                )
                if dpo_ckpt is not None:
                    final_adapter = dpo_ckpt

    drive_ckpt_dir = drive_root / "checkpoints" / "qwen4_atomic_v4"
    merge_res: dict[str, Any] = {"skipped": bool(args.skip_merge or args.dry_run)}
    if not args.dry_run:
        active_ckpt_root = (
            work_root / "checkpoints" / "atomic_v4_dpo"
            if dpo_cmd is not None and (work_root / "checkpoints" / "atomic_v4_dpo").is_dir()
            else ckpt_out
        )
        if active_ckpt_root.is_dir():
            ckpts_tar = drive_ckpt_dir / "v4_atomic_ckpts.tar"
            adapter_tar = drive_ckpt_dir / "v4_adapter_final.tar"
            _sync_dir_tar_to_drive(active_ckpt_root, ckpts_tar)
            _sync_dir_tar_to_drive(final_adapter, adapter_tar)
            if adapter_tar.is_file():
                _write_json_atomic(
                    work_root / "ready_adapter.json",
                    {
                        "status": "ready",
                        "lineage_id": lineage_id,
                        "run_nonce": run_nonce,
                        "adapter_tar": str(adapter_tar),
                        "adapter_tar_bytes": int(adapter_tar.stat().st_size),
                        "adapter_tar_sha256": _sha256_file(adapter_tar),
                        "ckpts_tar": str(ckpts_tar),
                        "adapter_dir": str(final_adapter),
                        "drive_root": str(drive_root),
                    },
                )
        if not args.skip_merge:
            merge_res = merge_lora_into_qwen4_checkpoint(
                base_model_dir=merge_base_for_final if (dpo_used_merged_sft and sft_merged_out.is_dir()) else local_base_dir,
                adapter_dir=final_adapter,
                merged_out_dir=merged_out,
            )

    out_basalt = work_root / "Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt"
    export_cmd = [
        sys.executable,
        "-u",
        str(SERVICE_DIR / "colab" / "export_qwen4_to_basalt.py"),
        "--drive-root",
        str(drive_root),
        "--work-root",
        str(work_root),
        "--merged-dir",
        str(merged_out),
        "--basalt-kit-dir",
        str(args.basalt_kit_dir),
        "--out-basalt",
        str(out_basalt),
        "--model-name",
        str(getattr(args, "model_name", "AIRI Qwen4-35B-A3B V4 Atomic NVFP4")),
        "--dflash2-repo",
        "RadixArk/Qwen4-35B-A3B-Dflash2",
        "--local-dflash2-dir",
        str(args.local_dflash2_dir),
        "--dmtp-repo",
        "Piggy12/Qwen4-35B-A3B-dmtp",
        "--local-dmtp-dir",
        str(getattr(args, "local_dmtp_dir", "/content/hf_models/Qwen4-35B-A3B-dmtp")),
        "--fast-one-copy",
        "--ple-q",
        str(args.basalt_ple_q),
        "--expert-device",
        str(args.basalt_expert_device),
    ]
    if not args.skip_export:
        _run_subprocess(export_cmd, env=env, cwd=SERVICE_DIR, dry_run=args.dry_run)
        if not args.dry_run and out_basalt.is_file():
            manifest_path = Path(f"{out_basalt}.conversion.json")
            sha256_hex: str | None = None
            if manifest_path.is_file():
                try:
                    conv_meta = json.loads(manifest_path.read_text(encoding="utf-8"))
                    raw_sha = (conv_meta.get("inspection") or {}).get("sha256")
                    if raw_sha:
                        sha256_hex = str(raw_sha)
                except Exception:
                    sha256_hex = None
            if not sha256_hex:
                sha256_hex = _sha256_file(out_basalt)
            _write_json_atomic(
                work_root / "ready_basalt.json",
                {
                    "status": "ready",
                    "lineage_id": lineage_id,
                    "run_nonce": run_nonce,
                    "out_basalt": str(out_basalt),
                    "manifest_path": str(manifest_path),
                    "bytes": int(out_basalt.stat().st_size),
                    "sha256": sha256_hex,
                    "drive_root": str(drive_root),
                },
            )

    eval_val_jsonl = val_jsonl
    if web_grounding_val_jsonl is not None:
        combined_val_jsonl = atomic_dir / "atomic_v4_combined_val.jsonl"
        if not args.dry_run:
            merged_val_lines: list[str] = []
            for vp in (web_grounding_val_jsonl, val_jsonl):
                if vp.is_file():
                    merged_val_lines.extend(
                        ln for ln in vp.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()
                    )
            if merged_val_lines:
                combined_val_jsonl.write_text("\n".join(merged_val_lines) + "\n", encoding="utf-8")
                eval_val_jsonl = combined_val_jsonl
        else:
            eval_val_jsonl = combined_val_jsonl

    eval_dir = work_root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_json = eval_dir / "qwen4_v4_atomic_eval.json"
    eval_md = eval_dir / "qwen4_v4_atomic_eval.md"
    eval_cmd = [
        sys.executable,
        "-u",
        str(SERVICE_DIR / "colab" / "eval_qwen4_atomic.py"),
        "--base-model-dir",
        str(local_base_dir),
        "--ft-model-dir",
        str(merged_out),
        "--atomic-val-jsonl",
        str(eval_val_jsonl),
        "--image-root",
        str(atomic_dir),
        "--out-json",
        str(eval_json),
        "--out-md",
        str(eval_md),
        "--max-samples",
        str(int(args.eval_max_samples)),
        "--fast-concise-effort",
        str(effective_train_effort),
        "--min-tier1-direct-rate",
        str(float(getattr(args, "eval_min_tier1_direct_rate", 0.98))),
        "--min-tier2-concise-rate",
        str(float(getattr(args, "eval_min_tier2_concise_rate", 0.80))),
    ]
    if args.v3_merged_dir:
        eval_cmd.extend(["--v3-model-dir", str(args.v3_merged_dir)])
    if dpo_used_merged_sft and (args.dry_run or sft_merged_out.is_dir()):
        # Evaluate BOTH Stage-1 merged SFT and Stage-2 merged DPO side-by-side to catch any SFT/DPO regression.
        eval_cmd.extend(["--sft-model-dir", str(sft_merged_out)])
    eval_status = "skipped" if args.skip_eval else "pending"
    eval_gate_passed: bool | None = None
    sft_eval_gate_passed: bool | None = None
    eval_error: str | None = None
    eval_archive_error: str | None = None
    eval_error_txt = eval_dir / "eval_error.txt"
    drive_eval_dir = drive_root / "exports" / "eval"
    if not args.skip_eval:
        try:
            _run_subprocess(eval_cmd, env=env, cwd=SERVICE_DIR, dry_run=args.dry_run)
            eval_status = "ok"
            if not args.dry_run and eval_json.is_file():
                try:
                    ev_rep = json.loads(eval_json.read_text(encoding="utf-8"))
                    if "sft_gate_passed" in ev_rep and ev_rep["sft_gate_passed"] is not None:
                        sft_eval_gate_passed = bool(ev_rep["sft_gate_passed"])
                    if "ft_gate_passed" in ev_rep and ev_rep["ft_gate_passed"] is not None:
                        eval_gate_passed = bool(ev_rep["ft_gate_passed"])
                    elif isinstance(ev_rep.get("models"), list) and ev_rep["models"]:
                        eval_gate_passed = bool((ev_rep["models"][-1].get("metrics") or {}).get("gate_passed"))
                    elif isinstance(ev_rep.get("metrics"), dict) and "gate_passed" in ev_rep["metrics"]:
                        eval_gate_passed = bool(ev_rep["metrics"]["gate_passed"])
                except Exception:
                    eval_gate_passed = None
        except Exception as exc:
            tb_text = traceback.format_exc()
            print(f"[v4-relay] Eval failed (isolated so exported .basalt remains intact):\n{tb_text}", flush=True)
            eval_error_txt.write_text(f"{exc}\n\n{tb_text}", encoding="utf-8")
            eval_status = "failed"
            eval_gate_passed = False
            eval_error = f"{type(exc).__name__}: {exc}"
            if not args.dry_run and eval_error_txt.is_file():
                try:
                    _atomic_copy_file(eval_error_txt, drive_eval_dir / eval_error_txt.name)
                except Exception as arch_exc:
                    eval_archive_error = f"{type(arch_exc).__name__}: {arch_exc}"
            if getattr(args, "fail_on_eval_error", False):
                raise
        if not args.dry_run and eval_status == "ok":
            try:
                for src in (eval_json, eval_md):
                    if src.is_file():
                        _atomic_copy_file(src, drive_eval_dir / src.name)
            except Exception as arch_exc:
                eval_archive_error = f"{type(arch_exc).__name__}: {arch_exc}"
                print(f"[v4-relay] Eval archive copy warning (eval result preserved): {eval_archive_error}", flush=True)

    summary = {
        "dry_run": bool(args.dry_run),
        "lineage_id": lineage_id,
        "dataset_version": dataset_version,
        "drive_root": str(drive_root),
        "work_root": str(work_root),
        "atomic_dir": str(atomic_dir),
        "init_adapter": str(init_adapter) if init_adapter else None,
        "sash_replay_count": sash_replay_count_actual,
        "general_replay_jsonl": str(general_replay_jsonl) if general_replay_jsonl else None,
        "web_grounding_train_jsonl": str(web_grounding_train_jsonl) if web_grounding_train_jsonl else None,
        "web_grounding_val_jsonl": str(web_grounding_val_jsonl) if web_grounding_val_jsonl else None,
        "web_grounding_manifest": web_grounding_manifest,
        "eval_val_jsonl": str(eval_val_jsonl),
        "effective_train_reasoning_effort": effective_train_effort,
        "train_cmd": train_cmd,
        "dpo_jsonl": str(dpo_jsonl_path) if dpo_jsonl_path is not None else None,
        "dpo_cmd": dpo_cmd,
        "sft_merged_dir": str(sft_merged_out) if dpo_used_merged_sft else None,
        "final_adapter_dir": str(final_adapter),
        "merged_dir": str(merged_out),
        "merge": merge_res,
        "out_basalt": str(out_basalt),
        "export_cmd": export_cmd,
        "eval_cmd": eval_cmd,
        "eval_status": eval_status,
        "sft_eval_gate_passed": sft_eval_gate_passed,
        "eval_gate_passed": eval_gate_passed,
        "eval_error": eval_error,
        "eval_archive_error": eval_archive_error,
        "eval_json": str(eval_json),
        "eval_md": str(eval_md),
    }
    summary_path = eval_dir / "qwen4_v4_relay_summary.json"
    _write_json_atomic(summary_path, summary)
    if not args.dry_run:
        _atomic_copy_file(summary_path, drive_eval_dir / summary_path.name)
        _write_json_atomic(
            work_root / "ready_eval.json",
            {
                "status": eval_status,
                "lineage_id": lineage_id,
                "run_nonce": run_nonce,
                "effective_train_reasoning_effort": effective_train_effort,
                "sft_eval_gate_passed": sft_eval_gate_passed,
                "eval_gate_passed": eval_gate_passed,
                "eval_error": eval_error,
                "eval_json": str(eval_json),
                "eval_md": str(eval_md),
                "summary_path": str(summary_path),
                "eval_error_txt": str(eval_error_txt) if eval_error else None,
            },
        )
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Colab G4 V4 Pure-Atomic LoRA + .basalt + Eval Relay")
    p.add_argument("--bundle-tar", default="/content/atomic_v4_bundle.tar")
    p.add_argument("--drive-root", default=None)
    p.add_argument("--lineage-id", default=None, help="Optional stable lineage ID used to isolate Drive & local_drive_stage exports")
    p.add_argument("--sash-dir", default="/content/train_work_qwen4_v3/sash_export")
    p.add_argument("--general-mix-jsonl", default=None)
    p.add_argument("--work-root", default="/content/train_work_qwen4_v4")
    p.add_argument("--base-model", default="Qwen/Qwen4-35B-A3B-FP8")
    p.add_argument("--local-base-dir", default="/content/hf_models/Qwen4-35B-A3B-FP8")
    p.add_argument("--local-dflash2-dir", default="/content/hf_models/Qwen4-35B-A3B-Dflash2")
    p.add_argument("--local-dmtp-dir", default="/content/hf_models/Qwen4-35B-A3B-dmtp")
    p.add_argument("--basalt-kit-dir", default="/content/basalt_kit")
    p.add_argument("--init-adapter", default=None, help="Optional V3 adapter checkpoint dir to continue from")
    p.add_argument("--v3-merged-dir", default=None, help="Optional V3 merged model dir for Base vs V3 vs V4 eval")
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2.5e-5)
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--save-total-limit", type=int, default=2, help="Local SFT checkpoint retention limit to prevent container disk exhaustion")
    p.add_argument("--sft-resume-checkpoint", default=None, help="Explicit SFT checkpoint-* dir for --resume_from_checkpoint")
    p.add_argument("--reuse-sft-merged", action="store_true", help="Reuse verified merged_sft_fp8 when resuming directly into DPO")
    p.add_argument("--experts-impl", default="auto", choices=("auto", "eager", "grouped_mm", "batched_mm", "none"))
    p.add_argument("--max-init-loss", type=float, default=4.5)
    p.add_argument("--min-init-token-acc", type=float, default=0.35)
    p.add_argument("--train-reasoning-effort", default="high")
    p.add_argument("--eval-min-tier1-direct-rate", type=float, default=0.98)
    p.add_argument("--eval-min-tier2-concise-rate", type=float, default=0.80)
    p.add_argument("--sash-replay-count", type=int, default=720)
    p.add_argument("--general-replay-count", type=int, default=200)
    p.add_argument("--web-grounding-count", type=int, default=320)
    p.add_argument("--web-grounding-val-count", type=int, default=24)
    p.add_argument("--skip-web-grounding", action="store_true")
    p.add_argument("--basalt-ple-q", choices=("iq4_nl", "q8_0"), default="iq4_nl")
    p.add_argument("--basalt-expert-device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--eval-max-samples", type=int, default=240)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-train", action="store_true")
    p.add_argument(
        "--skip-sft",
        action="store_true",
        help="Skip Stage-1 SFT and reuse --init-adapter (or latest checkpoint) for Stage-2 DPO / merge / export",
    )
    p.add_argument("--skip-merge", action="store_true")
    p.add_argument("--skip-export", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--enable-dpo", action="store_true")
    p.add_argument("--dpo-jsonl", default=None)
    p.add_argument("--dpo-val-jsonl", default=None)
    p.add_argument("--dpo-beta", type=float, default=0.1)
    p.add_argument("--dpo-rpo-alpha", type=float, default=0.2)
    p.add_argument("--dpo-lr", type=float, default=2.5e-6)
    p.add_argument("--dpo-epochs", type=float, default=1.0)
    p.add_argument("--dpo-lora-rank", type=int, default=16)
    p.add_argument("--dpo-lora-alpha", type=int, default=32)
    p.add_argument("--dpo-eval-steps", type=int, default=25)
    p.add_argument("--dpo-save-steps", type=int, default=0, help="DPO checkpoint save interval (0 = match --dpo-eval-steps)")
    p.add_argument("--dpo-save-total-limit", type=int, default=2, help="Local DPO checkpoint retention limit")
    p.add_argument("--dpo-resume-checkpoint", default=None, help="Explicit DPO checkpoint-* dir for --resume_from_checkpoint")
    p.add_argument(
        "--dpo-load-best-model-at-end",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Select best eval_loss DPO checkpoint automatically for merge/export when dpo_val_jsonl exists (default: True)",
    )
    p.add_argument(
        "--dpo-merge-sft-before-dpo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Merge Stage-1 SFT LoRA into merged_sft_fp8 before Stage-2 DPO so ref_model matches SFT (default: True)",
    )
    p.add_argument("--max-init-dpo-abs-margin", type=float, default=1.5)
    p.add_argument("--min-init-dpo-loss", type=float, default=0.45)
    p.add_argument("--max-init-dpo-loss", type=float, default=1.25)
    p.add_argument("--model-name", default="AIRI Qwen4-35B-A3B V4 Atomic NVFP4")
    p.add_argument("--fail-on-eval-error", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_v4_atomic_relay(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
