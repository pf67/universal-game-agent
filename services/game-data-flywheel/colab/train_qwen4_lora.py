#!/usr/bin/env python3
"""Colab 80GB GPU script: Drive TAR unpack -> SASH export -> 2-stage Qwen4 LoRA -> surgical FP8 merge.

Targets `Qwen/Qwen4-35B-A3B-FP8` (`56.05 GiB`, 33 shards) on a single 80 GB GPU
(H100 native FP8 or A100 via `run_qwen4_swift.py` W8A16 FP8 Experts shim) with the
~18 GiB PLE n-gram table pinned in host CPU RAM:
  Stage 1 (`stage1_instant`): Short-window instant action supervision across genres.
  Stage 2 (`stage2_sash`): Two-timescale SASH supervision (`loss: False` on upper sash).
  Surgical Merge: Merges BF16 LoRA deltas (`all-linear` excluding `indexer`) directly
                  into dense shards `00032..00033` while hardlinking untouched FP8
                  expert/PLE shards `00001..00031`, preserving `vocab_size=248320`,
                  `model.visual.*`, `ple.*`, and `mtp.*` weights for Basalt `.basalt` export.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from colab.run_qwen4_swift import should_enable_w8a16_fp8_shim  # noqa: E402
from colab.train_qwen38_qlora import (  # noqa: E402
    EXPECTED_VOCAB_SIZE,
    _find_latest_checkpoint,
    _prepare_base_model,
    _probe_swift_supported_flags,
    _restore_dir_from_drive_tar,
    _sync_dir_tar_to_drive,
    _verify_vocab_size_preserved,
    discover_drive_tars,
)
from flywheel.config import resolve_config  # noqa: E402
from flywheel.db import FlywheelDB  # noqa: E402
from flywheel.exporter.archive_sync import pack_directory_to_tar, unpack_episode_tars  # noqa: E402
from flywheel.exporter.sash_packer import export_sash_dataset  # noqa: E402

_LORA_KEY_RE = re.compile(
    r"^(?P<module>.+?)\.(?P<side>lora_A|lora_B)(?:\.(?P<adapter>[^.]+))?\.weight$"
)
_SAVE_KEY_RE = re.compile(
    r"^(?P<module>.+?)\.modules_to_save(?:\.(?P<adapter>[^.]+))?\.(?P<param>weight|bias)$"
)


def _resolve_experts_impl(experts_impl: str | None) -> str | None:
    """Resolve `eager` vs `grouped_mm` for Qwen4 MoE experts based on GPU capability."""
    if experts_impl is None:
        return None
    cleaned = str(experts_impl).strip().lower()
    if not cleaned or cleaned == "none":
        return None
    if cleaned != "auto":
        return cleaned
    try:
        import torch  # type: ignore[import-untyped]

        if torch.cuda.is_available():
            raw_cc = torch.cuda.get_device_capability()
            cc = (int(raw_cc[0]), int(raw_cc[1]))
            return "eager" if should_enable_w8a16_fp8_shim(cc) else "grouped_mm"
    except Exception:
        pass
    return "eager"


def build_qwen4_swift_stage_command(
    *,
    model_path: Path,
    train_jsonl: Path,
    val_jsonl: Path | None,
    output_dir: Path,
    lora_rank: int,
    lora_alpha: int,
    num_epochs: float,
    learning_rate: float,
    max_length: int,
    batch_size: int,
    grad_accum: int,
    save_steps: int,
    save_total_limit: int = 3,
    experts_impl: str | None = "auto",
    init_adapters: Path | None = None,
    resume_checkpoint: Path | None = None,
    general_mix_dataset: str | None = None,
    extra_datasets: Sequence[str] | None = None,
    supported_flags: set[str] | None = None,
    runner_script: Path | None = None,
    reasoning_effort: str | None = None,
) -> list[str]:
    """Construct single-GPU Qwen4-35B-A3B-FP8 LoRA command via `run_qwen4_swift.py`."""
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
    runner = runner_script or (Path(__file__).resolve().with_name("run_qwen4_swift.py"))
    resolved_experts = _resolve_experts_impl(experts_impl)

    cmd = [
        sys.executable,
        "-u",
        str(runner),
        "sft",
        "--model",
        str(model_path),
        "--model_type",
        "qwen4_moe",
        "--template",
        "qwen4_moe",
        "--dataset",
        str(train_jsonl),
    ]
    if general_mix_dataset:
        cmd.append(general_mix_dataset)
    if extra_datasets:
        for ds in extra_datasets:
            cleaned_ds = str(ds or "").strip()
            if cleaned_ds:
                cmd.append(cleaned_ds)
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
            str(save_total_limit),
            "--logging_steps",
            "10",
            "--output_dir",
            str(output_dir),
            # NOTICE: Qwen4MoeTemplate passes assistant body as a list ([reasoning_ids, '</think>', content_ids, '<|im_end|>'])
            # and LossScale.__call__ applies default ignore_empty_think ("^</think>\\s*": [0.0]) per element, zeroing gradient on </think> even for non-empty think turns.
            "--disable_ignore_empty_think",
            "true",
            "--loss_scale",
            "default",
        ]
    )

    if supported_flags is None or "--attn_impl" in supported_flags:
        cmd.extend(["--attn_impl", "sdpa"])
    if supported_flags is None or "--router_aux_loss_coef" in supported_flags:
        cmd.extend(["--router_aux_loss_coef", "1e-3"])
    if resolved_experts is not None and (supported_flags is None or "--experts_impl" in supported_flags):
        cmd.extend(["--experts_impl", resolved_experts])
    if supported_flags is not None and "--logging_first_step" in supported_flags:
        cmd.extend(["--logging_first_step", "true"])
    if reasoning_effort and supported_flags is not None and "--reasoning_effort" in supported_flags:
        cmd.extend(["--reasoning_effort", str(reasoning_effort).strip().lower()])
    if init_adapters is not None:
        cmd.extend(["--adapters", str(init_adapters)])
    if resume_checkpoint is not None:
        cmd.extend(["--resume_from_checkpoint", str(resume_checkpoint)])
    return cmd


def build_qwen4_swift_dpo_command(
    *,
    model_path: Path,
    dpo_jsonl: Path,
    init_adapters: Path | None = None,
    val_jsonl: Path | None = None,
    output_dir: Path,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    beta: float = 0.1,
    rpo_alpha: float | None = 0.2,
    num_epochs: float = 1.0,
    learning_rate: float = 2.5e-6,
    max_length: int = 8192,
    batch_size: int = 1,
    grad_accum: int = 16,
    save_steps: int = 25,
    save_total_limit: int = 2,
    eval_steps: int = 25,
    load_best_model_at_end: bool = True,
    experts_impl: str | None = "auto",
    resume_checkpoint: Path | None = None,
    supported_flags: set[str] | None = None,
    runner_script: Path | None = None,
    reasoning_effort: str | None = None,
) -> list[str]:
    """Construct single-GPU Qwen4-35B-A3B-FP8 Stage-2 DPO command via `run_qwen4_swift.py`.

    NOTE: For mathematically valid DPO, merge Stage-1 SFT LoRA into `model_path` first and leave
    `init_adapters=None` so PEFT `disable_adapter()` evaluates `ref_model == Stage-1 SFT` (yielding
    Step-1 `rewards/margins ~= 0.0` and `loss ~= 0.693`) rather than un-finetuned Base.
    """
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
    runner = runner_script or (Path(__file__).resolve().with_name("run_qwen4_swift.py"))
    resolved_experts = _resolve_experts_impl(experts_impl)

    cmd = [
        sys.executable,
        "-u",
        str(runner),
        "rlhf",
        "--rlhf_type",
        "dpo",
        "--model",
        str(model_path),
        "--model_type",
        "qwen4_moe",
        "--template",
        "qwen4_moe",
        "--dataset",
        str(dpo_jsonl),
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
        "--beta",
        str(beta),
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
        "0.1",
        "--max_length",
        str(max_length),
        "--gradient_checkpointing",
        "true",
        "--save_steps",
        str(save_steps),
        "--save_total_limit",
        str(save_total_limit),
        "--logging_steps",
        "10",
        "--output_dir",
        str(output_dir),
    ]
    if init_adapters is not None:
        cmd.extend(["--adapters", str(init_adapters)])
    if rpo_alpha is not None and float(rpo_alpha) > 0.0 and (supported_flags is None or "--rpo_alpha" in supported_flags):
        cmd.extend(["--rpo_alpha", str(float(rpo_alpha))])
    if val_jsonl is not None:
        cmd.extend(["--val_dataset", str(val_jsonl), "--eval_steps", str(eval_steps)])
        if load_best_model_at_end and (supported_flags is None or "--load_best_model_at_end" in supported_flags):
            cmd.extend(["--load_best_model_at_end", "true"])
            if supported_flags is None or "--metric_for_best_model" in supported_flags:
                cmd.extend(["--metric_for_best_model", "eval_loss"])
            if supported_flags is None or "--greater_is_better" in supported_flags:
                cmd.extend(["--greater_is_better", "false"])
    if supported_flags is None or "--attn_impl" in supported_flags:
        cmd.extend(["--attn_impl", "sdpa"])
    if resolved_experts is not None and (supported_flags is None or "--experts_impl" in supported_flags):
        cmd.extend(["--experts_impl", resolved_experts])
    if supported_flags is not None and "--logging_first_step" in supported_flags:
        cmd.extend(["--logging_first_step", "true"])
    if supported_flags is None or "--disable_ignore_empty_think" in supported_flags:
        cmd.extend(["--disable_ignore_empty_think", "true"])
    if reasoning_effort and supported_flags is not None and "--reasoning_effort" in supported_flags:
        cmd.extend(["--reasoning_effort", str(reasoning_effort).strip().lower()])
    if resume_checkpoint is not None:
        cmd.extend(["--resume_from_checkpoint", str(resume_checkpoint)])
    return cmd


def _resolve_weight_map_key(module_prefix: str, param_name: str, weight_map: dict[str, str]) -> str | None:
    stripped = module_prefix
    if stripped.startswith("base_model.model."):
        stripped = stripped[len("base_model.model.") :]
    candidates = [f"{stripped}.{param_name}"]
    if not stripped.startswith("model."):
        candidates.append(f"model.{stripped}.{param_name}")
    else:
        candidates.append(f"{stripped[len('model.') :]}.{param_name}")
    for cand in candidates:
        if cand in weight_map:
            return cand
    return None


def _lookup_lora_pattern(pattern_map: dict[str, Any], module_prefix: str, weight_key: str) -> Any | None:
    if not pattern_map:
        return None
    stripped_mod = (
        module_prefix[len("base_model.model.") :]
        if module_prefix.startswith("base_model.model.")
        else module_prefix
    )
    mod_no_weight = weight_key[: -len(".weight")] if weight_key.endswith(".weight") else weight_key
    for candidate in (module_prefix, stripped_mod, mod_no_weight, weight_key):
        if candidate in pattern_map:
            return pattern_map[candidate]
    for pattern, value in pattern_map.items():
        if re.fullmatch(pattern, stripped_mod) or re.fullmatch(pattern, mod_no_weight):
            return value
    return None


def _hardlink_or_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def _load_adapter_tensors(adapter_dir: Path) -> dict[str, Any]:
    st_path = adapter_dir / "adapter_model.safetensors"
    if st_path.is_file():
        from safetensors.torch import load_file as st_load_file  # type: ignore[import-untyped]

        return st_load_file(str(st_path), device="cpu")
    bin_path = adapter_dir / "adapter_model.bin"
    if bin_path.is_file():
        import torch  # type: ignore[import-untyped]

        return torch.load(str(bin_path), map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"Neither adapter_model.safetensors nor adapter_model.bin found in {adapter_dir}")


def merge_lora_into_qwen4_checkpoint(
    *,
    base_model_dir: Path,
    adapter_dir: Path,
    merged_out_dir: Path,
) -> dict[str, Any]:
    """Merge PEFT LoRA weights surgically into BF16 dense shards while hardlinking FP8/PLE shards."""
    import torch  # type: ignore[import-untyped]
    from safetensors.torch import load_file as st_load_file, save_file as st_save_file  # type: ignore[import-untyped]

    base_model_dir = Path(base_model_dir)
    adapter_dir = Path(adapter_dir)
    merged_out_dir = Path(merged_out_dir)

    idx_path = base_model_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Expected sharded checkpoint index at {idx_path}")
    adapter_cfg_path = adapter_dir / "adapter_config.json"
    if not adapter_cfg_path.is_file():
        raise FileNotFoundError(f"Missing PEFT adapter_config.json at {adapter_cfg_path}")

    index_data = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = dict(index_data.get("weight_map") or {})
    if not weight_map:
        raise ValueError(f"Checkpoint index has empty weight_map: {idx_path}")

    adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
    default_r = int(adapter_cfg["r"])
    default_alpha = float(adapter_cfg["lora_alpha"])
    use_rslora = bool(adapter_cfg.get("use_rslora", False))
    rank_pattern = dict(adapter_cfg.get("rank_pattern") or {})
    alpha_pattern = dict(adapter_cfg.get("alpha_pattern") or {})

    adapter_tensors = _load_adapter_tensors(adapter_dir)
    lora_pairs: dict[str, dict[str, Any]] = {}
    save_overrides: dict[str, Any] = {}
    module_prefixes: dict[str, str] = {}

    for raw_key, tensor in adapter_tensors.items():
        m_lora = _LORA_KEY_RE.match(raw_key)
        if m_lora:
            mod = m_lora.group("module")
            adapter_name = m_lora.group("adapter") or "default"
            target_key = _resolve_weight_map_key(mod, "weight", weight_map)
            if target_key is None:
                raise ValueError(f"Adapter key {raw_key!r} did not match any base tensor in {idx_path}")
            pair_id = f"{target_key}::{adapter_name}"
            lora_pairs.setdefault(pair_id, {"target_key": target_key, "module": mod})[m_lora.group("side")] = tensor
            module_prefixes[target_key] = mod
            continue

        m_save = _SAVE_KEY_RE.match(raw_key)
        if m_save:
            mod = m_save.group("module")
            param = m_save.group("param")
            target_key = _resolve_weight_map_key(mod, param, weight_map)
            if target_key is None:
                raise ValueError(f"modules_to_save key {raw_key!r} did not match any base tensor in {idx_path}")
            save_overrides[target_key] = tensor
            continue

        raise ValueError(f"Unsupported adapter tensor key: {raw_key!r}")

    if not lora_pairs and not save_overrides:
        raise ValueError(f"No LoRA or modules_to_save weights found in {adapter_dir}")

    for pair_id, pair in lora_pairs.items():
        if "lora_A" not in pair or "lora_B" not in pair:
            raise ValueError(f"Incomplete LoRA A/B pair for {pair_id!r}")

    merged_out_dir.mkdir(parents=True, exist_ok=True)
    for item in base_model_dir.iterdir():
        if item.name.endswith(".safetensors"):
            continue
        dst_item = merged_out_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst_item, dirs_exist_ok=True)
        elif item.is_file():
            shutil.copy2(item, dst_item)

    shard_lora_ops: dict[str, list[dict[str, Any]]] = {}
    shard_save_ops: dict[str, list[tuple[str, Any]]] = {}
    for pair in lora_pairs.values():
        shard_name = weight_map[pair["target_key"]]
        shard_lora_ops.setdefault(shard_name, []).append(pair)
    for target_key, tensor in save_overrides.items():
        shard_name = weight_map[target_key]
        shard_save_ops.setdefault(shard_name, []).append((target_key, tensor))

    all_shards = sorted(set(weight_map.values()))
    rewritten_shards: list[str] = []
    hardlinked_shards: list[str] = []
    copied_shards: list[str] = []

    for shard_name in all_shards:
        src_shard = base_model_dir / shard_name
        dst_shard = merged_out_dir / shard_name
        if not src_shard.is_file():
            raise FileNotFoundError(f"Missing base shard listed in index: {src_shard}")

        ops = shard_lora_ops.get(shard_name, [])
        saves = shard_save_ops.get(shard_name, [])
        if not ops and not saves:
            mode = _hardlink_or_copy(src_shard, dst_shard)
            if mode == "hardlink":
                hardlinked_shards.append(shard_name)
            else:
                copied_shards.append(shard_name)
            continue

        tensors = st_load_file(str(src_shard), device="cpu")
        for pair in ops:
            target_key = pair["target_key"]
            base_w = tensors[target_key]
            if "float8" in str(base_w.dtype) or base_w.dtype in (torch.uint8, torch.int8):
                raise ValueError(f"Refusing to merge LoRA into quantized tensor {target_key} (dtype={base_w.dtype})")
            lora_a = pair["lora_A"].float()
            lora_b = pair["lora_B"].float()
            r_eff = int(lora_a.shape[0])
            mod_prefix = pair["module"]
            pat_r = _lookup_lora_pattern(rank_pattern, mod_prefix, target_key)
            if pat_r is not None and int(pat_r) != r_eff:
                raise ValueError(f"Rank mismatch on {target_key}: adapter tensor has r={r_eff}, config has {pat_r}")
            r_for_scale = int(pat_r) if pat_r is not None else (r_eff or default_r)
            pat_alpha = _lookup_lora_pattern(alpha_pattern, mod_prefix, target_key)
            alpha_eff = float(pat_alpha) if pat_alpha is not None else default_alpha
            scaling = alpha_eff / (math.sqrt(r_for_scale) if use_rslora else float(r_for_scale))

            delta = (lora_b @ lora_a) * scaling
            if delta.shape != base_w.shape:
                raise ValueError(
                    f"Shape mismatch merging {target_key}: base={tuple(base_w.shape)}, delta={tuple(delta.shape)}"
                )
            merged = base_w.float() + delta
            if not torch.isfinite(merged).all():
                raise ValueError(f"Non-finite values produced when merging {target_key}")
            tensors[target_key] = merged.to(dtype=base_w.dtype).contiguous()

        for target_key, override_t in saves:
            base_w = tensors[target_key]
            if "float8" in str(base_w.dtype) or base_w.dtype in (torch.uint8, torch.int8):
                raise ValueError(f"Refusing to overwrite quantized tensor {target_key} (dtype={base_w.dtype})")
            if override_t.shape != base_w.shape:
                raise ValueError(
                    f"Shape mismatch on modules_to_save {target_key}: "
                    f"base={tuple(base_w.shape)}, override={tuple(override_t.shape)}"
                )
            casted = override_t.to(dtype=base_w.dtype).contiguous()
            if not torch.isfinite(casted).all():
                raise ValueError(f"Non-finite values in modules_to_save {target_key}")
            tensors[target_key] = casted

        tmp_shard = dst_shard.with_name(f".{dst_shard.name}.tmp")
        if tmp_shard.exists():
            tmp_shard.unlink()
        st_save_file(tensors, str(tmp_shard))
        os.replace(tmp_shard, dst_shard)
        rewritten_shards.append(shard_name)

    vocab_check = _verify_vocab_size_preserved(merged_out_dir)
    return {
        "base_model_dir": str(base_model_dir),
        "adapter_dir": str(adapter_dir),
        "merged_out_dir": str(merged_out_dir),
        "merged_lora_tensors": len(lora_pairs),
        "replaced_save_tensors": len(save_overrides),
        "rewritten_shards": rewritten_shards,
        "hardlinked_shards": hardlinked_shards,
        "copied_shards": copied_shards,
        "vocab_check": vocab_check,
    }


def _run_cmd(cmd: list[str], env: dict[str, str], dry_run: bool) -> None:
    print("CMD:", " ".join(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, env=env, check=True)


def run_qwen4_training_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    drive_root = Path(args.drive_root)
    work_root = Path(args.work_root)
    work_root.mkdir(parents=True, exist_ok=True)

    sash_dir = Path(args.sash_dir) if args.sash_dir else (work_root / "sash_export")
    unpack_res: dict[str, Any] | None = None
    export_res: dict[str, Any] | None = None

    if args.sash_tar:
        sash_tar = Path(args.sash_tar)
        if not sash_tar.is_file():
            raise FileNotFoundError(f"SASH tar archive not found: {sash_tar}")
        import tarfile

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

        export_res = export_sash_dataset(
            db=db,
            cfg=cfg,
            out_dir=sash_dir,
            val_ratio=args.val_ratio,
            balance_genres=not args.no_balance,
            enable_stall_recovery=bool(getattr(args, "enable_stall_recovery", False)),
            stage1_keep_think_ratio=float(getattr(args, "stage1_keep_think_ratio", 0.0)),
        )

    stage1_train = sash_dir / "stage1_instant_train.jsonl"
    stage1_val = sash_dir / "stage1_instant_val.jsonl"
    stage2_train = sash_dir / "stage2_sash_train.jsonl"
    stage2_val = sash_dir / "stage2_sash_val.jsonl"

    if not args.dry_run:
        if not stage1_train.is_file() or stage1_train.stat().st_size == 0:
            raise RuntimeError(
                f"Stage 1 training JSONL missing or empty at {stage1_train}. "
                "Verify annotated/verified episodes exist before Qwen4 LoRA training."
            )
        if not stage2_train.is_file() or stage2_train.stat().st_size == 0:
            raise RuntimeError(f"Stage 2 training JSONL missing or empty at {stage2_train}.")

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
    merged_out = work_root / "merged_qwen4_fp8"
    ckpt_subdir = str(getattr(args, "drive_checkpoint_subdir", None) or "qwen4_sash").strip("/\\") or "qwen4_sash"
    drive_ckpt_dir = drive_root / "checkpoints" / ckpt_subdir

    if args.resume_from_drive and not args.dry_run:
        _restore_dir_from_drive_tar(drive_ckpt_dir / "stage1_instant.tar", stage1_out)
        _restore_dir_from_drive_tar(drive_ckpt_dir / "stage2_sash.tar", stage2_out)

    s1_resume = _find_latest_checkpoint(stage1_out)
    s2_resume = _find_latest_checkpoint(stage2_out)

    env = os.environ.copy()
    env["ROOT_IMAGE_DIR"] = str(sash_dir)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if str(getattr(args, "experts_impl", "auto") or "auto").strip().lower() != "auto":
        env["AIRI_QWEN4_EXPERTS_IMPL"] = str(args.experts_impl).strip().lower()

    sft_flags = _probe_swift_supported_flags("sft") if not args.dry_run else None

    stage1_extra_raw = getattr(args, "stage1_extra_datasets", None)
    stage2_extra_raw = getattr(args, "stage2_extra_datasets", None)
    stage1_extra = [s.strip() for s in str(stage1_extra_raw or "").split(",") if s.strip()]
    stage2_extra = [s.strip() for s in str(stage2_extra_raw or "").split(",") if s.strip()]

    stage1_cmd = build_qwen4_swift_stage_command(
        model_path=local_base_dir,
        train_jsonl=stage1_train,
        val_jsonl=stage1_val,
        output_dir=stage1_out,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        num_epochs=args.stage1_epochs,
        learning_rate=args.stage1_lr,
        max_length=args.max_length,
        batch_size=args.per_device_batch_size,
        grad_accum=args.grad_accum,
        save_steps=args.save_steps,
        experts_impl=args.experts_impl,
        resume_checkpoint=s1_resume,
        general_mix_dataset=args.general_mix_dataset,
        extra_datasets=stage1_extra or None,
        supported_flags=sft_flags,
    )
    _run_cmd(stage1_cmd, env=env, dry_run=args.dry_run)
    if not args.dry_run:
        _sync_dir_tar_to_drive(stage1_out, drive_ckpt_dir / "stage1_instant.tar")

    s1_adapter = _find_latest_checkpoint(stage1_out) or stage1_out
    stage2_general_mix = getattr(args, "stage2_general_mix_dataset", None) or args.general_mix_dataset
    stage2_cmd = build_qwen4_swift_stage_command(
        model_path=local_base_dir,
        train_jsonl=stage2_train,
        val_jsonl=stage2_val,
        output_dir=stage2_out,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        num_epochs=args.stage2_epochs,
        learning_rate=args.stage2_lr,
        max_length=args.max_length,
        batch_size=args.per_device_batch_size,
        grad_accum=args.grad_accum,
        save_steps=args.save_steps,
        experts_impl=args.experts_impl,
        init_adapters=None if s2_resume is not None else s1_adapter,
        resume_checkpoint=s2_resume,
        general_mix_dataset=stage2_general_mix,
        extra_datasets=stage2_extra or None,
        supported_flags=sft_flags,
    )
    _run_cmd(stage2_cmd, env=env, dry_run=args.dry_run)
    if not args.dry_run:
        _sync_dir_tar_to_drive(stage2_out, drive_ckpt_dir / "stage2_sash.tar")
        final_adapter = _find_latest_checkpoint(stage2_out) or stage2_out
        _sync_dir_tar_to_drive(final_adapter, drive_ckpt_dir / "adapter_final.tar")
    else:
        final_adapter = _find_latest_checkpoint(stage2_out) or stage2_out

    merge_res: dict[str, Any] = {"skipped": bool(args.skip_merge), "expected_vocab_size": EXPECTED_VOCAB_SIZE}
    if not args.skip_merge and not args.dry_run:
        merge_res = merge_lora_into_qwen4_checkpoint(
            base_model_dir=local_base_dir,
            adapter_dir=final_adapter,
            merged_out_dir=merged_out,
        )

    plan = {
        "dry_run": bool(args.dry_run),
        "drive_root": str(drive_root),
        "work_root": str(work_root),
        "sash_dir": str(sash_dir),
        "base_model": args.base_model,
        "base_model_dir": str(local_base_dir),
        "unpack": unpack_res,
        "export": export_res,
        "commands": {
            "stage1_sft": stage1_cmd,
            "stage2_sft": stage2_cmd,
        },
        "final_adapter_dir": str(final_adapter),
        "merged_qwen4_dir": str(merged_out),
        "merge": merge_res,
    }
    (work_root / "train_plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return plan


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Colab 80GB single-GPU two-stage SASH LoRA trainer for Qwen4-35B-A3B-FP8")
    p.add_argument("--drive-root", default="/content/drive/MyDrive/airi_flywheel_30tb")
    p.add_argument("--work-root", default="/content/train_work_qwen4")
    p.add_argument("--base-model", default="Qwen/Qwen4-35B-A3B-FP8")
    p.add_argument("--local-base-dir", default="/content/hf_models/Qwen4-35B-A3B-FP8")
    p.add_argument("--tar-dirs", default=None, help="Comma-separated TAR dirs/files override")
    p.add_argument("--sash-dir", default=None, help="Pre-exported SASH directory override")
    p.add_argument("--sash-tar", default=None, help="Pre-packed SASH tar bundle override")
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--no-balance", action="store_true")
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--stage1-epochs", type=float, default=2.0)
    p.add_argument("--stage2-epochs", type=float, default=2.0)
    p.add_argument("--stage1-lr", type=float, default=1e-4)
    p.add_argument("--stage2-lr", type=float, default=5e-5)
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--per-device-batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--experts-impl", default="auto", choices=["auto", "eager", "grouped_mm", "batched_mm", "none"])
    p.add_argument("--general-mix-dataset", default=None)
    p.add_argument("--stage2-general-mix-dataset", default=None)
    p.add_argument("--stage1-extra-datasets", default=None)
    p.add_argument("--stage2-extra-datasets", default=None)
    p.add_argument("--stage1-keep-think-ratio", type=float, default=0.0)
    p.add_argument("--enable-stall-recovery", action="store_true")
    p.add_argument("--drive-checkpoint-subdir", default="qwen4_sash")
    p.add_argument("--resume-from-drive", action="store_true")
    p.add_argument("--cache-base-to-drive", action="store_true")
    p.add_argument("--skip-merge", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    plan = run_qwen4_training_pipeline(args)
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
