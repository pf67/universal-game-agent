#!/usr/bin/env python3
"""Colab 80GB GPU script: Drive TAR unpack -> SASH export -> 2-stage QLoRA -> LoRA merge.

Implements the Route A post-training curriculum:
  Stage 1 (`stage1_instant`): Short-window instant action supervision across genres.
  Stage 2 (`stage2_sash`): Two-timescale SASH supervision (`loss: False` on upper sash).
  Merge: `swift export --merge_lora true` back into full BF16 weights (`248,320` vocab
         preserved untouched so the NInfer 131K MTP draft head remains valid).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any, Sequence

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.annotator.teacher_client import create_teacher_client  # noqa: E402
from flywheel.annotator.worker import run_annotation_worker  # noqa: E402
from flywheel.config import resolve_config  # noqa: E402
from flywheel.db import FlywheelDB  # noqa: E402
from flywheel.exporter.archive_sync import pack_directory_to_tar, unpack_episode_tars  # noqa: E402
from flywheel.exporter.sash_packer import export_sash_dataset  # noqa: E402

EXPECTED_VOCAB_SIZE = 248320


def discover_drive_tars(drive_root: Path, explicit_dirs: Sequence[Path] | None = None) -> list[Path]:
    """Find all `.tar` episode shards under local, cloud, and annotated Drive bundle folders."""
    tars: list[Path] = []
    search_roots = list(explicit_dirs) if explicit_dirs else [
        drive_root / "bundles" / "local",
        drive_root / "bundles" / "cloud",
        drive_root / "bundles" / "annotated",
    ]
    for root in search_roots:
        if root.is_file() and root.suffix == ".tar":
            tars.append(root)
        elif root.is_dir():
            tars.extend(sorted(p for p in root.rglob("*.tar") if p.is_file()))
    dedup: list[Path] = []
    seen: set[Path] = set()
    for p in tars:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            dedup.append(p)
    return dedup


def _find_latest_checkpoint(stage_dir: Path) -> Path | None:
    if not stage_dir.is_dir():
        return None
    ckpts = [p for p in stage_dir.rglob("checkpoint-*") if p.is_dir()]
    if not ckpts:
        return None

    def _step_num(p: Path) -> int:
        tail = p.name.split("-")[-1]
        return int(tail) if tail.isdigit() else -1

    ckpts.sort(key=lambda p: (_step_num(p), p.stat().st_mtime))
    return ckpts[-1]


def _sync_dir_tar_to_drive(src_dir: Path, drive_tar: Path) -> dict[str, Any] | None:
    if not src_dir.is_dir():
        return None
    return pack_directory_to_tar(src_dir=src_dir, tar_path=drive_tar)


def _restore_dir_from_drive_tar(drive_tar: Path, dst_dir: Path) -> bool:
    if not drive_tar.is_file():
        return False
    dst_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(drive_tar, "r") as tf:
        tf.extractall(dst_dir)
    return True


def _drive_model_cache_name(base_model: str) -> str:
    """Resolve the Drive cache folder/tar stem for a Hugging Face model repo ID."""
    cleaned = base_model.strip()
    if cleaned == "Qwen/Qwen3.8-27B":
        return "Qwen3.8-27B-bf16"
    tail = cleaned.rstrip("/").split("/")[-1] or "model"
    return re.sub(r"[^A-Za-z0-9._-]", "_", tail)


def _prepare_base_model(
    *,
    base_model: str,
    local_base_dir: Path,
    drive_root: Path,
    cache_to_drive: bool,
    dry_run: bool,
) -> Path:
    cache_name = _drive_model_cache_name(base_model)
    drive_model_tar = drive_root / "models" / f"{cache_name}.tar"
    drive_model_dir = drive_root / "models" / cache_name

    if (local_base_dir / "config.json").is_file():
        return local_base_dir

    if dry_run:
        return local_base_dir

    if drive_model_dir.is_dir() and (drive_model_dir / "config.json").is_file():
        shutil.copytree(drive_model_dir, local_base_dir, dirs_exist_ok=True)
        return local_base_dir

    if drive_model_tar.is_file():
        local_base_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(drive_model_tar, "r") as tf:
            tf.extractall(local_base_dir)
        return local_base_dir

    from huggingface_hub import snapshot_download  # type: ignore[import-untyped]

    local_base_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=base_model,
        local_dir=str(local_base_dir),
        token=os.environ.get("HF_TOKEN") or None,
    )
    if cache_to_drive:
        pack_directory_to_tar(src_dir=local_base_dir, tar_path=drive_model_tar)
    return local_base_dir


def _verify_vocab_size_preserved(model_dir: Path) -> dict[str, Any]:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return {"checked": False, "reason": "config.json not present locally"}
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    vocab_size = text_cfg.get("vocab_size")
    if vocab_size is not None and int(vocab_size) != EXPECTED_VOCAB_SIZE:
        raise ValueError(
            f"Merged model vocab_size={vocab_size} != expected {EXPECTED_VOCAB_SIZE}; "
            "NInfer 131K draft head requires original vocabulary untouched."
        )
    return {"checked": True, "vocab_size": vocab_size}


def _probe_swift_supported_flags(subcommand: str) -> set[str]:
    """Inspect `swift <subcommand> --help` to handle ms-swift 3.x vs 4.x CLI flags."""
    try:
        proc = subprocess.run(
            ["swift", subcommand, "--help"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    return set(re.findall(r"--[A-Za-z0-9_-]+", combined))


def build_swift_stage_command(
    *,
    model_path: Path,
    train_jsonl: Path,
    val_jsonl: Path | None,
    output_dir: Path,
    lora_rank: int,
    lora_alpha: int,
    quant_bits: int,
    num_epochs: float,
    learning_rate: float,
    max_length: int,
    batch_size: int,
    grad_accum: int,
    save_steps: int,
    use_liger_kernel: bool,
    init_adapters: Path | None = None,
    resume_checkpoint: Path | None = None,
    general_mix_dataset: str | None = None,
    supported_flags: set[str] | None = None,
) -> list[str]:
    """Construct `swift sft` CLI arguments without adding new tokenizer special tokens."""
    tuner_flag = (
        "--train_type"
        if (supported_flags and "--train_type" in supported_flags and "--tuner_type" not in supported_flags)
        else "--tuner_type"
    )
    dtype_flag = (
        "--dtype"
        if (supported_flags and "--dtype" in supported_flags and "--torch_dtype" not in supported_flags)
        else "--torch_dtype"
    )
    bits_flag = (
        "--bits"
        if (supported_flags and "--bits" in supported_flags and "--quant_bits" not in supported_flags)
        else "--quant_bits"
    )
    liger_flag = (
        "--use_liger"
        if (supported_flags and "--use_liger" in supported_flags and "--use_liger_kernel" not in supported_flags)
        else "--use_liger_kernel"
    )

    cmd = [
        "swift",
        "sft",
        "--model",
        str(model_path),
        "--dataset",
        str(train_jsonl),
    ]
    if general_mix_dataset:
        cmd.append(general_mix_dataset)
    if val_jsonl is not None and val_jsonl.is_file() and val_jsonl.stat().st_size > 0:
        cmd.extend(["--val_dataset", str(val_jsonl)])

    cmd.extend(
        [
            tuner_flag,
            "lora",
            "--target_modules",
            "all-linear",
            "--lora_rank",
            str(lora_rank),
            "--lora_alpha",
            str(lora_alpha),
            dtype_flag,
            "bfloat16",
            "--freeze_vit",
            "true",
            "--freeze_aligner",
            "false",
            "--num_train_epochs",
            str(num_epochs),
            "--per_device_train_batch_size",
            str(batch_size),
            "--gradient_accumulation_steps",
            str(grad_accum),
            "--learning_rate",
            str(learning_rate),
            "--lr_scheduler_type",
            "cosine",
            "--warmup_ratio",
            "0.05",
            "--max_length",
            str(max_length),
            "--gradient_checkpointing",
            "true",
            "--save_steps",
            str(save_steps),
            "--save_total_limit",
            "3",
            "--logging_steps",
            "10",
            "--output_dir",
            str(output_dir),
        ]
    )
    if quant_bits == 4:
        cmd.extend(["--quant_method", "bnb", bits_flag, "4"])
    if use_liger_kernel:
        cmd.extend([liger_flag, "true"])
    if init_adapters is not None:
        cmd.extend(["--adapters", str(init_adapters)])
    if resume_checkpoint is not None:
        cmd.extend(["--resume_from_checkpoint", str(resume_checkpoint)])
    return cmd


def build_swift_merge_command(
    *,
    model_path: Path,
    adapters_dir: Path,
    merged_out_dir: Path,
    supported_flags: set[str] | None = None,
) -> list[str]:
    dtype_flag = (
        "--dtype"
        if (supported_flags and "--dtype" in supported_flags and "--torch_dtype" not in supported_flags)
        else "--torch_dtype"
    )
    cmd = [
        "swift",
        "export",
        "--model",
        str(model_path),
        dtype_flag,
        "bfloat16",
        "--adapters",
        str(adapters_dir),
        "--merge_lora",
        "true",
    ]
    if not supported_flags or "--safe_serialization" in supported_flags:
        cmd.extend(["--safe_serialization", "true"])
    cmd.extend(["--output_dir", str(merged_out_dir)])
    return cmd


_RESOURCE_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "special_tokens_map.json",
)


def _preserve_config_and_resources(base_model_dir: Path, merged_bf16_dir: Path) -> tuple[bool, list[str]]:
    merged_bf16_dir.mkdir(parents=True, exist_ok=True)
    config_updated = False
    base_cfg_path = base_model_dir / "config.json"
    merged_cfg_path = merged_bf16_dir / "config.json"
    if base_cfg_path.is_file() and merged_cfg_path.is_file():
        base_cfg = json.loads(base_cfg_path.read_text(encoding="utf-8"))
        merged_cfg = json.loads(merged_cfg_path.read_text(encoding="utf-8"))
        if merged_cfg.pop("quantization_config", None) is not None:
            config_updated = True
        for k, v in base_cfg.items():
            if k.startswith("mtp_") and k not in merged_cfg:
                merged_cfg[k] = v
                config_updated = True
        base_text = base_cfg.get("text_config")
        merged_text = merged_cfg.get("text_config")
        if isinstance(base_text, dict) and isinstance(merged_text, dict):
            for k, v in base_text.items():
                if k.startswith("mtp_") and k not in merged_text:
                    merged_text[k] = v
                    config_updated = True
        if config_updated:
            tmp_cfg = merged_cfg_path.with_name(f"{merged_cfg_path.name}.tmp")
            tmp_cfg.write_text(json.dumps(merged_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp_cfg, merged_cfg_path)

    copied_resources: list[str] = []
    for fname in _RESOURCE_FILES:
        src = base_model_dir / fname
        dst = merged_bf16_dir / fname
        if src.is_file() and not dst.is_file():
            shutil.copy2(src, dst)
            copied_resources.append(fname)
    return config_updated, copied_resources


def preserve_mtp_weights_from_base(base_model_dir: Path, merged_bf16_dir: Path) -> dict[str, Any]:
    """Ensure merged BF16 retains base `mtp.*` weights, `mtp_*` config keys, and tokenizer files."""
    config_updated, copied_resources = _preserve_config_and_resources(base_model_dir, merged_bf16_dir)
    base_idx_path = base_model_dir / "model.safetensors.index.json"
    merged_idx_path = merged_bf16_dir / "model.safetensors.index.json"
    if not base_idx_path.is_file() or not merged_idx_path.is_file():
        return {
            "checked": False,
            "reason": "model.safetensors.index.json missing",
            "config_updated": config_updated,
            "copied_resources": copied_resources,
            "transplanted_mtp_tensors": 0,
        }

    base_index = json.loads(base_idx_path.read_text(encoding="utf-8"))
    merged_index = json.loads(merged_idx_path.read_text(encoding="utf-8"))
    base_map: dict[str, str] = dict(base_index.get("weight_map") or {})
    merged_map: dict[str, str] = dict(merged_index.get("weight_map") or {})

    missing_mtp = sorted(k for k in base_map if k.startswith("mtp.") and k not in merged_map)
    if not missing_mtp:
        return {
            "checked": True,
            "config_updated": config_updated,
            "copied_resources": copied_resources,
            "transplanted_mtp_tensors": 0,
        }

    shard_to_keys: dict[str, list[str]] = {}
    for key in missing_mtp:
        shard_to_keys.setdefault(base_map[key], []).append(key)

    from safetensors import safe_open  # type: ignore[import-untyped]

    try:
        from safetensors.torch import save_file as st_save_file  # type: ignore[import-untyped]

        framework = "pt"
    except Exception:
        from safetensors.numpy import save_file as st_save_file  # type: ignore[import-untyped]

        framework = "np"

    mtp_tensors: dict[str, Any] = {}
    for shard_name, keys in shard_to_keys.items():
        shard_path = base_model_dir / shard_name
        with safe_open(str(shard_path), framework=framework) as fh:
            for key in keys:
                mtp_tensors[key] = fh.get_tensor(key)

    mtp_shard_name = "model-mtp-preserved.safetensors"
    mtp_shard_path = merged_bf16_dir / mtp_shard_name
    tmp_shard = mtp_shard_path.with_name(f"{mtp_shard_path.name}.tmp")
    st_save_file(mtp_tensors, str(tmp_shard))
    os.replace(tmp_shard, mtp_shard_path)

    for key in missing_mtp:
        merged_map[key] = mtp_shard_name
    merged_index["weight_map"] = merged_map
    tmp_idx = merged_idx_path.with_name(f"{merged_idx_path.name}.tmp")
    tmp_idx.write_text(json.dumps(merged_index, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_idx, merged_idx_path)

    return {
        "checked": True,
        "config_updated": config_updated,
        "copied_resources": copied_resources,
        "transplanted_mtp_tensors": len(missing_mtp),
        "mtp_shard": mtp_shard_name,
    }


def _run_cmd(cmd: list[str], env: dict[str, str], dry_run: bool) -> None:
    print("CMD:", " ".join(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, env=env, check=True)


def run_training_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    drive_root = Path(args.drive_root)
    work_root = Path(args.work_root)
    work_root.mkdir(parents=True, exist_ok=True)

    # 1. Resolve dataset directory (from explicit --sash-dir, --sash-tar, or unpacking Drive bundles).
    sash_dir = Path(args.sash_dir) if args.sash_dir else (work_root / "sash_export")
    unpack_res: dict[str, Any] | None = None
    annotate_res: dict[str, Any] | None = None
    export_res: dict[str, Any] | None = None

    if args.sash_tar:
        sash_tar = Path(args.sash_tar)
        if not sash_tar.is_file():
            raise FileNotFoundError(f"SASH tar archive not found: {sash_tar}")
        sash_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(sash_tar, "r") as tf:
            tf.extractall(sash_dir)
    elif not args.sash_dir:
        flywheel_root = work_root / "flywheel_data"
        cfg = resolve_config(flywheel_root)
        cfg.ensure_dirs()
        db = FlywheelDB(cfg.db_path)

        explicit_dirs = [Path(p.strip()) for p in args.tar_dirs.split(",") if p.strip()] if args.tar_dirs else None
        tar_files = discover_drive_tars(drive_root, explicit_dirs)
        if tar_files:
            unpack_res = unpack_episode_tars(tar_paths=tar_files, db=db, cfg=cfg, overwrite_existing=True)

        if args.annotate_provider != "none" and not args.dry_run:
            teacher = create_teacher_client(provider=args.annotate_provider, cfg=cfg, model_override=args.annotate_model)
            annotate_res = run_annotation_worker(
                cfg=cfg,
                db=db,
                teacher=teacher,
                once=True,
                ignore_idle_guard=True,
            )

        export_res = export_sash_dataset(
            db=db,
            cfg=cfg,
            out_dir=sash_dir,
            val_ratio=args.val_ratio,
            balance_genres=not args.no_balance,
        )

    stage1_train = sash_dir / "stage1_instant_train.jsonl"
    stage1_val = sash_dir / "stage1_instant_val.jsonl"
    stage2_train = sash_dir / "stage2_sash_train.jsonl"
    stage2_val = sash_dir / "stage2_sash_val.jsonl"

    if not args.dry_run:
        if not stage1_train.is_file() or stage1_train.stat().st_size == 0:
            raise RuntimeError(
                f"Stage 1 training JSONL missing or empty at {stage1_train}. "
                "Verify annotated/verified episodes exist before GPU training."
            )
        if not stage2_train.is_file() or stage2_train.stat().st_size == 0:
            raise RuntimeError(f"Stage 2 training JSONL missing or empty at {stage2_train}.")

    # 2. Prepare BF16 base model.
    local_base_dir = _prepare_base_model(
        base_model=args.base_model,
        local_base_dir=Path(args.local_base_dir),
        drive_root=drive_root,
        cache_to_drive=args.cache_base_to_drive,
        dry_run=args.dry_run,
    )

    ckpt_root = work_root / "checkpoints"
    stage1_out = ckpt_root / "stage1_instant"
    stage2_out = ckpt_root / "stage2_sash"
    merged_out = work_root / "merged_bf16"
    drive_ckpt_dir = drive_root / "checkpoints" / "qwen38_sash"

    if args.resume_from_drive and not args.dry_run:
        _restore_dir_from_drive_tar(drive_ckpt_dir / "stage1_instant.tar", stage1_out)
        _restore_dir_from_drive_tar(drive_ckpt_dir / "stage2_sash.tar", stage2_out)

    s1_resume = _find_latest_checkpoint(stage1_out)
    s2_resume = _find_latest_checkpoint(stage2_out)

    env = os.environ.copy()
    env["ROOT_IMAGE_DIR"] = str(sash_dir)

    sft_flags = _probe_swift_supported_flags("sft") if not args.dry_run else None
    export_flags = _probe_swift_supported_flags("export") if not args.dry_run else None

    stage1_cmd = build_swift_stage_command(
        model_path=local_base_dir,
        train_jsonl=stage1_train,
        val_jsonl=stage1_val,
        output_dir=stage1_out,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        quant_bits=args.quant_bits,
        num_epochs=args.stage1_epochs,
        learning_rate=1e-4,
        max_length=args.max_length,
        batch_size=args.per_device_batch_size,
        grad_accum=args.grad_accum,
        save_steps=args.save_steps,
        use_liger_kernel=args.use_liger_kernel,
        resume_checkpoint=s1_resume,
        general_mix_dataset=args.general_mix_dataset,
        supported_flags=sft_flags,
    )
    _run_cmd(stage1_cmd, env=env, dry_run=args.dry_run)
    if not args.dry_run:
        _sync_dir_tar_to_drive(stage1_out, drive_ckpt_dir / "stage1_instant.tar")

    s1_adapter = _find_latest_checkpoint(stage1_out) or stage1_out
    stage2_cmd = build_swift_stage_command(
        model_path=local_base_dir,
        train_jsonl=stage2_train,
        val_jsonl=stage2_val,
        output_dir=stage2_out,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        quant_bits=args.quant_bits,
        num_epochs=args.stage2_epochs,
        learning_rate=5e-5,
        max_length=args.max_length,
        batch_size=args.per_device_batch_size,
        grad_accum=args.grad_accum,
        save_steps=args.save_steps,
        use_liger_kernel=args.use_liger_kernel,
        init_adapters=None if s2_resume is not None else s1_adapter,
        resume_checkpoint=s2_resume,
        general_mix_dataset=args.general_mix_dataset,
        supported_flags=sft_flags,
    )
    _run_cmd(stage2_cmd, env=env, dry_run=args.dry_run)
    if not args.dry_run:
        _sync_dir_tar_to_drive(stage2_out, drive_ckpt_dir / "stage2_sash.tar")

    merge_cmd: list[str] | None = None
    vocab_check: dict[str, Any] = {"checked": False}
    mtp_check: dict[str, Any] = {"checked": False}
    if not args.skip_merge:
        final_adapter = _find_latest_checkpoint(stage2_out) or stage2_out
        merge_cmd = build_swift_merge_command(
            model_path=local_base_dir,
            adapters_dir=final_adapter,
            merged_out_dir=merged_out,
            supported_flags=export_flags,
        )
        _run_cmd(merge_cmd, env=env, dry_run=args.dry_run)
        if not args.dry_run:
            mtp_check = preserve_mtp_weights_from_base(local_base_dir, merged_out)
            vocab_check = _verify_vocab_size_preserved(merged_out)

    plan = {
        "dry_run": bool(args.dry_run),
        "drive_root": str(drive_root),
        "work_root": str(work_root),
        "sash_dir": str(sash_dir),
        "base_model_dir": str(local_base_dir),
        "unpack": unpack_res,
        "annotate": annotate_res,
        "export": export_res,
        "commands": {
            "stage1_sft": stage1_cmd,
            "stage2_sft": stage2_cmd,
            "merge_lora": merge_cmd,
        },
        "merged_bf16_dir": str(merged_out),
        "mtp_check": mtp_check,
        "vocab_check": vocab_check,
    }
    (work_root / "train_plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return plan


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Colab 80GB QLoRA two-stage SASH trainer for Qwen3.8-27B")
    p.add_argument("--drive-root", default="/content/drive/MyDrive/airi_flywheel_30tb")
    p.add_argument("--work-root", default="/content/train_work")
    p.add_argument("--base-model", default="Qwen/Qwen3.8-27B")
    p.add_argument("--local-base-dir", default="/content/hf_models/Qwen3.8-27B")
    p.add_argument("--tar-dirs", default=None, help="Comma-separated TAR dirs/files override")
    p.add_argument("--sash-dir", default=None, help="Pre-exported SASH directory override")
    p.add_argument("--sash-tar", default=None, help="Pre-packed SASH tar bundle override")
    p.add_argument(
        "--annotate-provider",
        choices=["none", "remote-mimo", "custom-openai", "dry-run"],
        default="none",
    )
    p.add_argument("--annotate-model", default=None)
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--no-balance", action="store_true")
    p.add_argument("--quant-bits", type=int, choices=[4, 16], default=4)
    p.add_argument("--lora-rank", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=128)
    p.add_argument("--stage1-epochs", type=float, default=2.0)
    p.add_argument("--stage2-epochs", type=float, default=2.0)
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--per-device-batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--use-liger-kernel", action="store_true")
    p.add_argument("--general-mix-dataset", default=None)
    p.add_argument("--resume-from-drive", action="store_true")
    p.add_argument("--cache-base-to-drive", action="store_true")
    p.add_argument("--skip-merge", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    plan = run_training_pipeline(args)
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
