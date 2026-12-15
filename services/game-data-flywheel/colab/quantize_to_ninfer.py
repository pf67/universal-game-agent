#!/usr/bin/env python3
"""Colab 80GB GPU script: Merged BF16 -> NVFP4+FP8 Quantization -> `.ninfer` -> Drive.

Produces checkpoints matching the exact `config_groups` layout expected by
`ninfer-pr107/tools/convert/qwen3_8_27b/convert_nvfp4.py`:
  - `group_0`: `float-quantized` (FP8 channel weights + dynamic token activations)
    for attention/GDN projections, `lm_head`, and layers 56..63 MLP.
  - `group_1`: `nvfp4-pack-quantized` (NVFP4 tensor_group=16, e4m3fn scales)
    for layers 0..55 MLP (`mlp.(gate|up|down)_proj`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping, Sequence

FP8_TARGETS: list[str] = [
    r"re:.*self_attn\.(q|k|v|o)_proj$",
    r"re:.*linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$",
    r"re:.*lm_head",
    r"re:.*layers\.(56|57|58|59|60|61|62|63)\.mlp\.(gate|up|down)_proj$",
]
NVFP4_TARGETS: list[str] = [r"re:.*mlp\.(gate|up|down)_proj$"]
DEFAULT_IGNORE_PATTERNS: list[str] = [
    r"re:^model\.visual\..*",
    r"re:^mtp\..*",
    r"re:.*embed_tokens.*",
]


def build_ninfer_quantization_recipe() -> dict[str, Any]:
    """Return exact mixed-precision NVFP4 + FP8 config_groups matching NInfer."""
    config_groups: OrderedDict[str, dict[str, Any]] = OrderedDict()
    config_groups["group_0"] = {
        "format": "float-quantized",
        "targets": list(FP8_TARGETS),
        "weights": {
            "num_bits": 8,
            "type": "float",
            "group_size": None,
            "symmetric": True,
            "scale_dtype": None,
            "strategy": "channel",
            "dynamic": False,
        },
        "input_activations": {
            "num_bits": 8,
            "type": "float",
            "group_size": None,
            "symmetric": True,
            "scale_dtype": None,
            "strategy": "token",
            "dynamic": True,
        },
        "output_activations": None,
    }
    config_groups["group_1"] = {
        "format": "nvfp4-pack-quantized",
        "targets": list(NVFP4_TARGETS),
        "weights": {
            "num_bits": 4,
            "type": "float",
            "strategy": "tensor_group",
            "group_size": 16,
            "symmetric": True,
            "scale_dtype": "torch.float8_e4m3fn",
            "dynamic": False,
        },
        "input_activations": {
            "num_bits": 4,
            "type": "float",
            "strategy": "tensor_group",
            "group_size": 16,
            "symmetric": True,
            "scale_dtype": "torch.float8_e4m3fn",
            "dynamic": "local",
        },
        "output_activations": None,
    }
    return {
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "format": "mixed-precision",
        "ignore": list(DEFAULT_IGNORE_PATTERNS),
        "config_groups": config_groups,
    }


def _check_members(scope: str, actual: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    for key, val in expected.items():
        if actual.get(key) != val:
            raise ValueError(f"{scope}.{key}: expected {val!r}, got {actual.get(key)!r}")


def validate_quantized_config_dict(quant_cfg: Mapping[str, Any]) -> None:
    """Mirror `convert_nvfp4.py` quantization_config checks before conversion."""
    _check_members(
        "quantization_config",
        quant_cfg,
        {
            "quant_method": "compressed-tensors",
            "quantization_status": "compressed",
            "format": "mixed-precision",
        },
    )
    groups = quant_cfg.get("config_groups")
    if not isinstance(groups, Mapping) or tuple(groups.keys()) != ("group_0", "group_1"):
        raise ValueError("quantization_config.config_groups must contain exactly group_0 then group_1")

    g0 = groups["group_0"]
    _check_members("group_0", g0, {"format": "float-quantized", "targets": FP8_TARGETS})
    g0_common = {
        "num_bits": 8,
        "type": "float",
        "group_size": None,
        "symmetric": True,
        "scale_dtype": None,
    }
    _check_members("group_0.weights", g0["weights"], {**g0_common, "strategy": "channel", "dynamic": False})
    _check_members(
        "group_0.input_activations",
        g0["input_activations"],
        {**g0_common, "strategy": "token", "dynamic": True},
    )

    g1 = groups["group_1"]
    _check_members("group_1", g1, {"format": "nvfp4-pack-quantized", "targets": NVFP4_TARGETS})
    g1_common = {
        "num_bits": 4,
        "type": "float",
        "strategy": "tensor_group",
        "group_size": 16,
        "symmetric": True,
        "scale_dtype": "torch.float8_e4m3fn",
    }
    _check_members("group_1.weights", g1["weights"], {**g1_common, "dynamic": False})
    _check_members("group_1.input_activations", g1["input_activations"], {**g1_common, "dynamic": "local"})


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp")
    if tmp.exists():
        tmp.unlink()
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _normalize_saved_quantized_config(quantized_dir: Path) -> None:
    cfg_path = quantized_dir / "config.json"
    if not cfg_path.is_file():
        return
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    recipe = build_ninfer_quantization_recipe()
    qcfg = data.get("quantization_config")
    if not isinstance(qcfg, dict):
        data["quantization_config"] = recipe
    else:
        ordered = OrderedDict()
        ordered["group_0"] = qcfg.get("config_groups", {}).get("group_0", recipe["config_groups"]["group_0"])
        ordered["group_1"] = qcfg.get("config_groups", {}).get("group_1", recipe["config_groups"]["group_1"])
        qcfg["quant_method"] = recipe["quant_method"]
        qcfg["quantization_status"] = recipe["quantization_status"]
        qcfg["format"] = recipe["format"]
        qcfg["config_groups"] = ordered
        qcfg["config_groups"]["group_0"]["targets"] = list(FP8_TARGETS)
        qcfg["config_groups"]["group_1"]["targets"] = list(NVFP4_TARGETS)
    validate_quantized_config_dict(data["quantization_config"])
    cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_calibration_texts(sash_dir: Path | None, limit: int = 128) -> list[str]:
    texts: list[str] = []
    if sash_dir is not None:
        s1 = sash_dir / "stage1_instant_train.jsonl"
        if s1.is_file():
            with s1.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if len(texts) >= limit:
                        break
                    row = json.loads(line)
                    parts = [str(m.get("content", "")).replace("<image>", "").strip() for m in row.get("messages", [])]
                    joined = "\n".join(p for p in parts if p)
                    if joined:
                        texts.append(joined)
    if not texts:
        texts = [
            "ACT key=Z",
            "<think>观察菜单高亮并确认选择。</think>\nACT click=480,620",
            "You are a multimodal game agent. Output a single ASCII ACT instruction.",
        ] * max(1, min(limit, 32))
    return texts[:limit]


def _quantize_with_llmcompressor(
    *,
    merged_bf16_dir: Path,
    quantized_dir: Path,
    sash_dir: Path | None,
    num_calibration_samples: int,
    max_seq_length: int,
) -> None:
    import torch  # type: ignore[import-untyped]
    from datasets import Dataset  # type: ignore[import-untyped]
    from llmcompressor import oneshot  # type: ignore[import-untyped]
    from llmcompressor.modifiers.quantization import QuantizationModifier  # type: ignore[import-untyped]
    from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore[import-untyped]

    recipe = build_ninfer_quantization_recipe()
    # Validate recipe upfront before loading the 27B checkpoint.
    validate_quantized_config_dict(recipe)

    processor = AutoProcessor.from_pretrained(str(merged_bf16_dir), trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(merged_bf16_dir),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    calib_texts = _build_calibration_texts(sash_dir, limit=num_calibration_samples)
    tokenizer = getattr(processor, "tokenizer", processor)

    def _tokenize(batch: dict[str, list[str]]) -> dict[str, Any]:
        return tokenizer(
            batch["text"],
            padding=False,
            truncation=True,
            max_length=max_seq_length,
        )

    ds = Dataset.from_dict({"text": calib_texts}).map(_tokenize, batched=True, remove_columns=["text"])
    # Make group_1 disjoint (layers 0..55 only) during oneshot so layers 56..63
    # are guaranteed to quantize under group_0 (FP8) regardless of library ordering.
    runtime_groups = OrderedDict(recipe["config_groups"])
    runtime_groups["group_1"] = {
        **runtime_groups["group_1"],
        "targets": [r"re:.*language_model\.layers\.([0-9]|[1-4][0-9]|5[0-5])\.mlp\.(gate|up|down)_proj$"],
    }
    modifier = QuantizationModifier(
        config_groups=dict(runtime_groups),
        ignore=list(recipe["ignore"]),
    )

    quantized_dir.mkdir(parents=True, exist_ok=True)
    oneshot(
        model=model,
        dataset=ds,
        recipe=modifier,
        output_dir=str(quantized_dir),
        max_seq_length=max_seq_length,
        num_calibration_samples=len(ds),
    )
    model.save_pretrained(str(quantized_dir), save_compressed=True, max_shard_size="5GB")
    processor.save_pretrained(str(quantized_dir))
    _normalize_saved_quantized_config(quantized_dir)


def _unpack_ninfer_kit(drive_root: Path, ninfer_kit_dir: Path) -> Path:
    if (ninfer_kit_dir / "tools" / "convert" / "qwen3_8_27b" / "convert_nvfp4.py").is_file():
        return ninfer_kit_dir
    kit_tar = drive_root / "code" / "ninfer_converter_kit.tar"
    if not kit_tar.is_file():
        raise FileNotFoundError(f"NInfer converter kit TAR not found: {kit_tar}")
    ninfer_kit_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(kit_tar, "r") as tf:
        tf.extractall(ninfer_kit_dir)
    return ninfer_kit_dir


def build_convert_nvfp4_command(
    *,
    ninfer_kit_dir: Path,
    merged_bf16_dir: Path,
    quantized_dir: Path,
    out_ninfer: Path,
    device: str = "cuda",
) -> list[str]:
    del ninfer_kit_dir
    return [
        sys.executable,
        "-m",
        "tools.convert.qwen3_8_27b.convert_nvfp4",
        "--model",
        str(merged_bf16_dir),
        "--quantized-model",
        str(quantized_dir),
        "--out",
        str(out_ninfer),
        "--device",
        device,
    ]


def run_quantize_and_convert(args: argparse.Namespace) -> dict[str, Any]:
    drive_root = Path(args.drive_root)
    work_root = Path(args.work_root)
    merged_bf16_dir = Path(args.merged_bf16_dir)
    quantized_dir = Path(args.quantized_dir) if args.quantized_dir else (work_root / "quantized_nvfp4")
    ninfer_kit_dir = Path(args.ninfer_kit_dir)
    out_ninfer = Path(args.out_ninfer)
    sash_dir = Path(args.sash_dir) if args.sash_dir else None

    recipe = build_ninfer_quantization_recipe()
    validate_quantized_config_dict(recipe)

    if args.base_model_dir and not args.dry_run:
        service_dir = Path(__file__).resolve().parent.parent
        if str(service_dir) not in sys.path:
            sys.path.insert(0, str(service_dir))
        from colab.train_qwen38_qlora import preserve_mtp_weights_from_base

        preserve_mtp_weights_from_base(Path(args.base_model_dir), merged_bf16_dir)

    if not args.dry_run and not args.skip_quantize:
        _quantize_with_llmcompressor(
            merged_bf16_dir=merged_bf16_dir,
            quantized_dir=quantized_dir,
            sash_dir=sash_dir,
            num_calibration_samples=args.num_calibration_samples,
            max_seq_length=args.max_seq_length,
        )

    if not args.dry_run:
        _unpack_ninfer_kit(drive_root, ninfer_kit_dir)

    convert_cmd = build_convert_nvfp4_command(
        ninfer_kit_dir=ninfer_kit_dir,
        merged_bf16_dir=merged_bf16_dir,
        quantized_dir=quantized_dir,
        out_ninfer=out_ninfer,
        device=args.device,
    )
    print("CMD:", " ".join(convert_cmd), flush=True)

    synced_files: list[str] = []
    if not args.dry_run:
        out_ninfer.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{ninfer_kit_dir}{os.pathsep}{existing_pp}" if existing_pp else str(ninfer_kit_dir)
        subprocess.run(convert_cmd, env=env, cwd=str(ninfer_kit_dir), check=True)

        drive_export_dir = drive_root / "exports" / "ninfer"
        for src in (out_ninfer, Path(f"{out_ninfer}.conversion.json")):
            if src.is_file():
                dst = drive_export_dir / src.name
                _atomic_copy_file(src, dst)
                synced_files.append(str(dst))

    return {
        "dry_run": bool(args.dry_run),
        "merged_bf16_dir": str(merged_bf16_dir),
        "quantized_dir": str(quantized_dir),
        "ninfer_kit_dir": str(ninfer_kit_dir),
        "out_ninfer": str(out_ninfer),
        "convert_cmd": convert_cmd,
        "synced_drive_files": synced_files,
        "recipe": recipe,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Quantize Qwen3.8-27B BF16 -> NVFP4+FP8 and build .ninfer")
    p.add_argument("--drive-root", default="/content/drive/MyDrive/airi_flywheel_30tb")
    p.add_argument("--work-root", default="/content/train_work")
    p.add_argument("--merged-bf16-dir", default="/content/train_work/merged_bf16")
    p.add_argument("--base-model-dir", default=None, help="Optional BF16 base model dir to verify/restore mtp.*")
    p.add_argument("--quantized-dir", default=None)
    p.add_argument("--ninfer-kit-dir", default="/content/ninfer_kit")
    p.add_argument("--sash-dir", default="/content/train_work/sash_export")
    p.add_argument("--out-ninfer", default="/content/train_work/qwen3_8_27b_nvfp4.ninfer")
    p.add_argument("--device", default="cuda")
    p.add_argument("--num-calibration-samples", type=int, default=64)
    p.add_argument("--max-seq-length", type=int, default=2048)
    p.add_argument("--skip-quantize", action="store_true")
    p.add_argument("--print-recipe", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.print_recipe:
        recipe = build_ninfer_quantization_recipe()
        validate_quantized_config_dict(recipe)
        print(json.dumps(recipe, ensure_ascii=False, indent=2))
        return 0
    summary = run_quantize_and_convert(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
