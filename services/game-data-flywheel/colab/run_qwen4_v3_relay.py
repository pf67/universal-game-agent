#!/usr/bin/env python3
"""Colab G4 Scheme B V3 relay: annotate -> V3 SASH+Stall+Tiered+Mix -> train -> .basalt -> eval+Tier2 gate."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any, Sequence

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from colab.quantize_to_ninfer import _atomic_copy_file  # noqa: E402
from colab.train_qwen38_qlora import discover_drive_tars  # noqa: E402
from flywheel.config import resolve_config  # noqa: E402
from flywheel.db import FlywheelDB  # noqa: E402
from flywheel.exporter.archive_sync import unpack_episode_tars  # noqa: E402
from flywheel.exporter.sash_packer import export_sash_dataset  # noqa: E402


def _run_subprocess(cmd: list[str], cwd: Path | None = None) -> None:
    print("CMD:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _stage1_annotate_remaining(
    args: argparse.Namespace,
    drive_root: Path,
    v3_work_root: Path,
) -> dict[str, Any]:
    if args.skip_annotate:
        return {"status": "skipped"}

    ann_work = v3_work_root / "annotate_work"
    try:
        cmd = [
            sys.executable,
            "-u",
            str(SERVICE_DIR / "colab" / "annotate_with_local_vlm.py"),
            "--drive-root",
            str(drive_root),
            "--work-root",
            str(ann_work),
            "--backend",
            "transformers",
            "--teacher-model",
            "Qwen/Qwen4-35B-A3B-FP8",
            "--local-model-dir",
            str(args.local_base_dir),
            "--reasoning-effort",
            "off",
            "--sync-every",
            "10",
            "--limit",
            str(int(args.max_annotate_episodes)),
            "--max-minutes",
            str(float(args.max_annotate_minutes)),
        ]
        if args.dry_run:
            cmd.append("--dry-run")
        _run_subprocess(cmd, cwd=SERVICE_DIR)
        return {"status": "ok", "work_root": str(ann_work)}
    except Exception as exc:
        print(f"[v3:stage1] WARNING offline annotation stopped early: {exc}", flush=True)
        return {"status": "partial_or_failed", "error": str(exc)}
    finally:
        if not args.dry_run and ann_work.is_dir():
            shutil.rmtree(ann_work, ignore_errors=True)


def _unpack_tiered_bundle(tiered_tar: Path, target_dir: Path) -> dict[str, Any]:
    if not tiered_tar.is_file():
        return {"status": "missing", "bundle": str(tiered_tar)}
    target_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tiered_tar, "r") as tf:
        try:
            tf.extractall(target_dir, filter="data")
        except TypeError:
            tf.extractall(target_dir)
    train_jsonl = target_dir / "tiered_sft_train.jsonl"
    val_jsonl = target_dir / "tiered_sft_val.jsonl"
    return {
        "status": "ok",
        "bundle": str(tiered_tar),
        "train_jsonl": str(train_jsonl) if train_jsonl.is_file() else None,
        "val_jsonl": str(val_jsonl) if val_jsonl.is_file() else None,
    }


def _stage2_prepare_v3_data(
    args: argparse.Namespace,
    drive_root: Path,
    v3_work_root: Path,
) -> tuple[dict[str, Any], str | None, str | None, str | None, str | None]:
    v3_sash_dir = v3_work_root / "sash_export"
    v3_sash_dir.mkdir(parents=True, exist_ok=True)

    sash_summary: dict[str, Any] = {
        "dry_run": bool(args.dry_run),
        "enable_stall_recovery": True,
        "stage1_keep_think_ratio": float(args.stage1_keep_think_ratio),
    }
    if not args.dry_run:
        cfg = resolve_config(v3_work_root / "flywheel_data")
        cfg.ensure_dirs()
        db = FlywheelDB(cfg.db_path)
        tars = discover_drive_tars(drive_root)
        unpack_res = unpack_episode_tars(tar_paths=tars, db=db, cfg=cfg, overwrite_existing=True)
        manifest = export_sash_dataset(
            db=db,
            cfg=cfg,
            out_dir=v3_sash_dir,
            val_ratio=0.10,
            balance_genres=True,
            enable_stall_recovery=True,
            stage1_keep_think_ratio=float(args.stage1_keep_think_ratio),
        )
        sash_summary.update({"tars": len(tars), "unpack": unpack_res, "manifest": manifest})

    tiered_tar = (
        Path(args.tiered_bundle_tar)
        if args.tiered_bundle_tar
        else (drive_root / "bundles" / "tiered_sft" / "tiered_sft_bundle.tar")
    )
    tiered_info: dict[str, Any]
    tiered_train: str | None = None
    tiered_val: str | None = None
    if args.dry_run:
        tiered_train = str(v3_sash_dir / "tiered_sft_train.jsonl")
        tiered_val = str(v3_sash_dir / "tiered_sft_val.jsonl")
        tiered_info = {"status": "dry_run", "bundle": str(tiered_tar), "train_jsonl": tiered_train, "val_jsonl": tiered_val}
    else:
        tiered_info = _unpack_tiered_bundle(tiered_tar, v3_sash_dir)
        tiered_train = tiered_info.get("train_jsonl")
        tiered_val = tiered_info.get("val_jsonl")

    s1_mix: str | None = None
    s2_mix: str | None = None
    mix_manifest: dict[str, Any] = {"status": "skipped"}
    try:
        cmd = [
            sys.executable,
            "-u",
            str(SERVICE_DIR / "colab" / "prepare_general_mix.py"),
            "--out-dir",
            str(v3_sash_dir),
            "--stage1-count",
            str(int(args.general_stage1_count)),
            "--stage2-count",
            str(int(args.general_stage2_count)),
        ]
        if args.dry_run:
            cmd.append("--dry-run")
        _run_subprocess(cmd, cwd=SERVICE_DIR)
        mf_path = v3_sash_dir / "general_mix_manifest.json"
        if mf_path.is_file():
            mix_manifest = json.loads(mf_path.read_text(encoding="utf-8"))
            if int(mix_manifest.get("stage1_count", 0)) > 0:
                s1_mix = str(mix_manifest["stage1_jsonl"])
            if int(mix_manifest.get("stage2_count", 0)) > 0:
                s2_mix = str(mix_manifest["stage2_jsonl"])
    except Exception as exc:
        print(f"[v3:stage2] WARNING general mix prep failed, falling back to pure SASH: {exc}", flush=True)
        mix_manifest = {"status": "failed", "error": str(exc)}

    return (
        {"sash": sash_summary, "tiered_sft": tiered_info, "general_mix": mix_manifest},
        s1_mix,
        s2_mix,
        tiered_train,
        tiered_val,
    )


def _stage3_train_v3(
    *,
    args: argparse.Namespace,
    drive_root: Path,
    v3_work_root: Path,
    s1_mix: str | None,
    s2_mix: str | None,
    tiered_train: str | None,
) -> dict[str, Any]:
    if args.skip_v3_train:
        return {"status": "skipped"}

    cmd = [
        sys.executable,
        "-u",
        str(SERVICE_DIR / "colab" / "train_qwen4_lora.py"),
        "--drive-root",
        str(drive_root),
        "--work-root",
        str(v3_work_root),
        "--sash-dir",
        str(v3_work_root / "sash_export"),
        "--base-model",
        "Qwen/Qwen4-35B-A3B-FP8",
        "--local-base-dir",
        str(args.local_base_dir),
        "--drive-checkpoint-subdir",
        "qwen4_sash_v3",
        "--lora-rank",
        str(int(args.lora_rank)),
        "--lora-alpha",
        str(int(args.lora_alpha)),
        "--stage1-epochs",
        str(float(args.stage1_epochs)),
        "--stage2-epochs",
        str(float(args.stage2_epochs)),
        "--stage1-lr",
        str(float(args.stage1_lr)),
        "--stage2-lr",
        str(float(args.stage2_lr)),
        "--max-length",
        str(int(args.max_length)),
        "--per-device-batch-size",
        "1",
        "--grad-accum",
        "16",
        "--stage1-keep-think-ratio",
        str(float(args.stage1_keep_think_ratio)),
        "--enable-stall-recovery",
        "--resume-from-drive",
    ]
    if s1_mix:
        cmd.extend(["--general-mix-dataset", s1_mix])
    if s2_mix:
        cmd.extend(["--stage2-general-mix-dataset", s2_mix])
    if tiered_train:
        cmd.extend(["--stage2-extra-datasets", tiered_train])
    if args.dry_run:
        cmd.append("--dry-run")
    _run_subprocess(cmd, cwd=SERVICE_DIR)
    return {
        "status": "ok",
        "drive_checkpoint_subdir": "qwen4_sash_v3",
        "stage1_mix": s1_mix,
        "stage2_mix": s2_mix,
        "stage2_tiered_sft": tiered_train,
        "command": cmd,
    }


def _stage4_export_and_eval_v3(
    *,
    args: argparse.Namespace,
    drive_root: Path,
    v3_work_root: Path,
    drive_eval_dir: Path,
    v3_eval_dir: Path,
    tiered_val: str | None,
) -> dict[str, Any]:
    out_basalt = v3_work_root / "Qwen4-35B-A3B-AIRI-V3-NVFP4.basalt"
    export_summary: dict[str, Any] = {"status": "skipped"}
    if not args.skip_v3_export:
        cmd = [
            sys.executable,
            "-u",
            str(SERVICE_DIR / "colab" / "export_qwen4_to_basalt.py"),
            "--drive-root",
            str(drive_root),
            "--work-root",
            str(v3_work_root),
            "--merged-dir",
            str(v3_work_root / "merged_qwen4_fp8"),
            "--basalt-kit-dir",
            str(args.basalt_kit_dir),
            "--out-basalt",
            str(out_basalt),
            "--model-name",
            "AIRI Qwen4-35B-A3B V3 NVFP4",
            "--dflash2-repo",
            "RadixArk/Qwen4-35B-A3B-Dflash2",
            "--local-dflash2-dir",
            str(args.local_dflash2_dir),
        ]
        if not args.legacy_basalt_pack:
            cmd.extend(
                [
                    "--fast-one-copy",
                    "--ple-q",
                    str(args.basalt_ple_q),
                    "--expert-device",
                    str(args.basalt_expert_device),
                ]
            )
        if args.dry_run:
            cmd.append("--dry-run")
        _run_subprocess(cmd, cwd=SERVICE_DIR)
        export_summary = {"status": "ok", "out_basalt": str(out_basalt), "command": cmd}

    eval_summary: dict[str, Any] = {"status": "skipped"}
    if not args.skip_v3_eval:
        v3_sash_dir = v3_work_root / "sash_export"
        v1_sash_dir = Path(args.v1_work_root) / "sash_export"
        eval_sash_dir = v1_sash_dir if v1_sash_dir.is_dir() else v3_sash_dir
        v3_merged = v3_work_root / "merged_qwen4_fp8"
        if not args.dry_run and (not v3_merged.is_dir() or not eval_sash_dir.is_dir()):
            eval_summary = {
                "status": "skipped",
                "reason": f"Missing V3 merged or eval sash dir: {v3_merged}, {eval_sash_dir}",
            }
        else:
            out_json = v3_eval_dir / "qwen4_v3_base_vs_ft.json"
            out_md = v3_eval_dir / "qwen4_v3_base_vs_ft.md"
            try:
                cmd = [
                    sys.executable,
                    "-u",
                    str(SERVICE_DIR / "colab" / "eval_qwen4_sash.py"),
                    "--base-model-dir",
                    str(args.local_base_dir),
                    "--ft-model-dir",
                    str(v3_merged),
                    "--sash-dir",
                    str(eval_sash_dir),
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                    "--base-label",
                    "base_qwen4_fp8",
                    "--ft-label",
                    "v3_ft_qwen4_fp8",
                    "--max-per-stage",
                    str(int(args.eval_per_stage)),
                    "--min-tier2-think-rate",
                    str(float(args.min_tier2_think_rate)),
                    "--min-tier2-avg-think-chars",
                    str(float(args.min_tier2_avg_think_chars)),
                ]
                if tiered_val:
                    cmd.extend(
                        [
                            "--tiered-val-jsonl",
                            str(tiered_val),
                            "--tiered-image-root",
                            str(v3_sash_dir),
                        ]
                    )
                if args.dry_run:
                    cmd.append("--dry-run")
                _run_subprocess(cmd, cwd=SERVICE_DIR)
                if not args.dry_run:
                    for src in (out_json, out_md):
                        if src.is_file():
                            _atomic_copy_file(src, drive_eval_dir / src.name)
                eval_summary = {"status": "ok", "out_json": str(out_json), "out_md": str(out_md), "command": cmd}
            except Exception as exc:
                print(f"[v3:stage4] WARNING V3 eval failed: {exc}", flush=True)
                eval_summary = {"status": "failed", "error": str(exc)}

    return {"export": export_summary, "eval": eval_summary}


def run_v3_relay(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Scheme B V3 G4 relay with anti-collapse recipe and Tier 2 Thinking Gate."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    drive_root = Path(args.drive_root)
    v3_work_root = Path(args.v3_work_root)
    v3_work_root.mkdir(parents=True, exist_ok=True)
    v3_eval_dir = v3_work_root / "eval"
    v3_eval_dir.mkdir(parents=True, exist_ok=True)
    drive_eval_dir = drive_root / "exports" / "eval"

    stage1 = _stage1_annotate_remaining(args, drive_root, v3_work_root)
    stage2, s1_mix, s2_mix, tiered_train, tiered_val = _stage2_prepare_v3_data(args, drive_root, v3_work_root)
    stage3 = _stage3_train_v3(
        args=args,
        drive_root=drive_root,
        v3_work_root=v3_work_root,
        s1_mix=s1_mix,
        s2_mix=s2_mix,
        tiered_train=tiered_train,
    )
    stage4 = _stage4_export_and_eval_v3(
        args=args,
        drive_root=drive_root,
        v3_work_root=v3_work_root,
        drive_eval_dir=drive_eval_dir,
        v3_eval_dir=v3_eval_dir,
        tiered_val=tiered_val,
    )

    summary = {
        "dry_run": bool(args.dry_run),
        "drive_root": str(drive_root),
        "v3_work_root": str(v3_work_root),
        "stage1_annotate": stage1,
        "stage2_v3_data": stage2,
        "stage3_v3_train": stage3,
        "stage4_v3_export_eval": stage4,
    }
    summary_path = v3_eval_dir / "qwen4_v3_relay_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.dry_run:
        _atomic_copy_file(summary_path, drive_eval_dir / summary_path.name)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Scheme B V3 Colab G4 relay for anti-collapse Qwen4 LoRA")
    p.add_argument("--drive-root", default="/content/drive/MyDrive/airi_flywheel_30tb")
    p.add_argument("--v1-work-root", default="/content/train_work_qwen4")
    p.add_argument("--v3-work-root", default="/content/train_work_qwen4_v3")
    p.add_argument("--local-base-dir", default="/content/hf_models/Qwen4-35B-A3B-FP8")
    p.add_argument("--local-dflash2-dir", default="/content/hf_models/Qwen4-35B-A3B-Dflash2")
    p.add_argument("--basalt-kit-dir", default="/content/basalt_kit")
    p.add_argument("--tiered-bundle-tar", default=None)
    p.add_argument("--max-annotate-episodes", type=int, default=60)
    p.add_argument("--max-annotate-minutes", type=float, default=100.0)
    p.add_argument("--general-stage1-count", type=int, default=280)
    p.add_argument("--general-stage2-count", type=int, default=1100)
    p.add_argument("--stage1-keep-think-ratio", type=float, default=0.25)
    p.add_argument("--eval-per-stage", type=int, default=24)
    p.add_argument("--min-tier2-think-rate", type=float, default=0.75)
    p.add_argument("--min-tier2-avg-think-chars", type=float, default=120.0)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--stage1-epochs", type=float, default=1.0)
    p.add_argument("--stage2-epochs", type=float, default=1.5)
    p.add_argument("--stage1-lr", type=float, default=6e-5)
    p.add_argument("--stage2-lr", type=float, default=4e-5)
    p.add_argument("--max-length", type=int, default=6144)
    p.add_argument("--legacy-basalt-pack", action="store_true")
    p.add_argument("--basalt-ple-q", choices=("iq4_nl", "q8_0"), default="iq4_nl")
    p.add_argument("--basalt-expert-device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--skip-annotate", action="store_true")
    p.add_argument("--skip-v3-train", action="store_true")
    p.add_argument("--skip-v3-export", action="store_true")
    p.add_argument("--skip-v3-eval", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_v3_relay(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
