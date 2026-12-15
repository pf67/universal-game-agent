#!/usr/bin/env python3
"""Colab G4 Scheme A overnight relay: V1 eval -> harvest -> annotate -> V2 SASH+Mix -> V2 .basalt."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from colab.quantize_to_ninfer import _atomic_copy_file  # noqa: E402
from colab.run_colab_harvest import run_colab_harvest  # noqa: E402
from colab.train_qwen38_qlora import discover_drive_tars  # noqa: E402
from flywheel.config import resolve_config  # noqa: E402
from flywheel.db import FlywheelDB  # noqa: E402
from flywheel.exporter.archive_sync import unpack_episode_tars  # noqa: E402
from flywheel.exporter.sash_packer import export_sash_dataset  # noqa: E402

DEFAULT_HARVEST_GAMES = (
    "volcano_princess,"
    "disco_elysium_the_final_cut,"
    "tale_of_immortal,"
    "the_scroll_of_taiwu_beyond_the_dome,"
    "octopath_traveler,"
    "clair_obscur_expedition_33"
)


def _run_subprocess(cmd: list[str], cwd: Path | None = None) -> None:
    print("CMD:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _stage0_verify_and_free_v1_basalt(
    *,
    drive_root: Path,
    v1_work_root: Path,
    dry_run: bool,
) -> dict[str, Any]:
    drive_basalt = drive_root / "exports" / "basalt" / "Qwen4-35B-A3B-AIRI-NVFP4.basalt"
    local_basalt = v1_work_root / "Qwen4-35B-A3B-AIRI-NVFP4.basalt"
    result: dict[str, Any] = {
        "drive_basalt": str(drive_basalt),
        "drive_exists": drive_basalt.is_file(),
        "local_removed": False,
    }
    if dry_run:
        result["status"] = "dry_run"
        return result

    if drive_basalt.is_file():
        drive_bytes = drive_basalt.stat().st_size
        result["drive_bytes"] = drive_bytes
        size_matches = local_basalt.is_file() and local_basalt.stat().st_size == drive_bytes and drive_bytes > 0
        if local_basalt.is_file() and (drive_bytes >= (1 << 30) or size_matches):
            local_basalt.unlink()
            result["local_removed"] = True
    result["status"] = "ok"
    return result


def _stage1_eval_v1(
    *,
    args: argparse.Namespace,
    drive_eval_dir: Path,
    v2_eval_dir: Path,
) -> tuple[dict[str, Any], Path | None]:
    v1_work_root = Path(args.v1_work_root)
    local_base_dir = Path(args.local_base_dir)
    v1_merged_dir = v1_work_root / "merged_qwen4_fp8"
    v1_sash_dir = v1_work_root / "sash_export"
    out_json = v2_eval_dir / "qwen4_v1_base_vs_ft.json"
    out_md = v2_eval_dir / "qwen4_v1_base_vs_ft.md"
    base_eval_json = v2_eval_dir / "base_qwen4_fp8_eval.json"

    if args.skip_v1_eval:
        return {"status": "skipped"}, base_eval_json if base_eval_json.is_file() else None

    if not args.dry_run and (not v1_merged_dir.is_dir() or not v1_sash_dir.is_dir()):
        return {
            "status": "skipped",
            "reason": f"Missing V1 merged or sash dir: {v1_merged_dir}, {v1_sash_dir}",
        }, None

    try:
        cmd = [
            sys.executable,
            "-u",
            str(SERVICE_DIR / "colab" / "eval_qwen4_sash.py"),
            "--base-model-dir",
            str(local_base_dir),
            "--ft-model-dir",
            str(v1_merged_dir),
            "--sash-dir",
            str(v1_sash_dir),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--base-label",
            "base_qwen4_fp8",
            "--ft-label",
            "v1_ft_qwen4_fp8",
            "--save-base-json",
            str(base_eval_json),
            "--max-per-stage",
            str(int(args.eval_per_stage)),
        ]
        if args.dry_run:
            cmd.append("--dry-run")
        _run_subprocess(cmd, cwd=SERVICE_DIR)
        if not args.dry_run:
            for src in (out_json, out_md, base_eval_json):
                if src.is_file():
                    _atomic_copy_file(src, drive_eval_dir / src.name)
            if v1_merged_dir.is_dir():
                shutil.rmtree(v1_merged_dir, ignore_errors=True)
        return {
            "status": "ok",
            "out_json": str(out_json),
            "out_md": str(out_md),
            "base_eval_json": str(base_eval_json),
        }, base_eval_json
    except Exception as exc:
        print(f"[relay:stage1] WARNING V1 eval failed: {exc}", flush=True)
        return {"status": "failed", "error": str(exc)}, (base_eval_json if base_eval_json.is_file() else None)


def _stage2_harvest(args: argparse.Namespace, drive_root: Path, v2_work_root: Path) -> dict[str, Any]:
    if args.skip_harvest:
        return {"status": "skipped"}

    games = [g.strip() for g in str(args.harvest_games or "").split(",") if g.strip()]
    per_game: dict[str, Any] = {}
    harvest_work = v2_work_root / "harvest_work"
    for game_id in games:
        try:
            res = run_colab_harvest(
                drive_root=drive_root,
                work_root=harvest_work,
                games=[game_id],
                max_shards_per_game=int(args.max_shards_per_game),
                max_episodes_per_shard=int(args.max_episodes_per_shard),
                max_events_per_episode=int(args.max_events_per_episode),
                keep_local_frames=False,
                dry_run=bool(args.dry_run),
            )
            per_game[game_id] = {"status": "ok", "games_processed": res.get("games_processed", 1)}
        except Exception as exc:
            print(f"[relay:stage2] WARNING harvest failed for {game_id}: {exc}", flush=True)
            per_game[game_id] = {"status": "failed", "error": str(exc)}

    if not args.dry_run and harvest_work.is_dir():
        shutil.rmtree(harvest_work, ignore_errors=True)
    return {"status": "ok", "games": per_game}


def _stage3_annotate(args: argparse.Namespace, drive_root: Path, v2_work_root: Path) -> dict[str, Any]:
    if args.skip_annotate:
        return {"status": "skipped"}

    ann_work = v2_work_root / "annotate_work"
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
        print(f"[relay:stage3] WARNING offline annotation stopped early: {exc}", flush=True)
        return {"status": "partial_or_failed", "error": str(exc)}
    finally:
        if not args.dry_run and ann_work.is_dir():
            shutil.rmtree(ann_work, ignore_errors=True)


def _stage4_prepare_v2_data(
    args: argparse.Namespace,
    drive_root: Path,
    v2_work_root: Path,
) -> tuple[dict[str, Any], str | None, str | None]:
    v2_sash_dir = v2_work_root / "sash_export"
    v2_sash_dir.mkdir(parents=True, exist_ok=True)

    sash_summary: dict[str, Any] = {"dry_run": bool(args.dry_run)}
    if not args.dry_run:
        cfg = resolve_config(v2_work_root / "flywheel_data")
        cfg.ensure_dirs()
        db = FlywheelDB(cfg.db_path)
        tars = discover_drive_tars(drive_root)
        unpack_res = unpack_episode_tars(tar_paths=tars, db=db, cfg=cfg, overwrite_existing=True)
        manifest = export_sash_dataset(db=db, cfg=cfg, out_dir=v2_sash_dir, val_ratio=0.10, balance_genres=True)
        sash_summary = {"tars": len(tars), "unpack": unpack_res, "manifest": manifest}

    s1_mix: str | None = None
    s2_mix: str | None = None
    mix_manifest: dict[str, Any] = {"status": "skipped"}
    try:
        cmd = [
            sys.executable,
            "-u",
            str(SERVICE_DIR / "colab" / "prepare_general_mix.py"),
            "--out-dir",
            str(v2_sash_dir),
            "--stage1-count",
            str(int(args.general_stage1_count)),
            "--stage2-count",
            str(int(args.general_stage2_count)),
        ]
        if args.dry_run:
            cmd.append("--dry-run")
        _run_subprocess(cmd, cwd=SERVICE_DIR)
        mf_path = v2_sash_dir / "general_mix_manifest.json"
        if mf_path.is_file():
            mix_manifest = json.loads(mf_path.read_text(encoding="utf-8"))
            if int(mix_manifest.get("stage1_count", 0)) > 0:
                s1_mix = str(mix_manifest["stage1_jsonl"])
            if int(mix_manifest.get("stage2_count", 0)) > 0:
                s2_mix = str(mix_manifest["stage2_jsonl"])
    except Exception as exc:
        print(f"[relay:stage4] WARNING general mix prep failed, falling back to pure SASH: {exc}", flush=True)
        mix_manifest = {"status": "failed", "error": str(exc)}

    return {"sash": sash_summary, "general_mix": mix_manifest}, s1_mix, s2_mix


def _stage5_train_v2(
    args: argparse.Namespace,
    drive_root: Path,
    v2_work_root: Path,
    s1_mix: str | None,
    s2_mix: str | None,
) -> dict[str, Any]:
    if args.skip_v2_train:
        return {"status": "skipped"}

    cmd = [
        sys.executable,
        "-u",
        str(SERVICE_DIR / "colab" / "train_qwen4_lora.py"),
        "--drive-root",
        str(drive_root),
        "--work-root",
        str(v2_work_root),
        "--sash-dir",
        str(v2_work_root / "sash_export"),
        "--base-model",
        "Qwen/Qwen4-35B-A3B-FP8",
        "--local-base-dir",
        str(args.local_base_dir),
        "--drive-checkpoint-subdir",
        "qwen4_sash_v2",
        "--lora-rank",
        str(int(args.lora_rank)),
        "--lora-alpha",
        str(int(args.lora_alpha)),
        "--stage1-epochs",
        str(float(args.stage1_epochs)),
        "--stage2-epochs",
        str(float(args.stage2_epochs)),
        "--max-length",
        str(int(args.max_length)),
        "--per-device-batch-size",
        "1",
        "--grad-accum",
        "16",
        "--resume-from-drive",
    ]
    if s1_mix:
        cmd.extend(["--general-mix-dataset", s1_mix])
    if s2_mix:
        cmd.extend(["--stage2-general-mix-dataset", s2_mix])
    if args.dry_run:
        cmd.append("--dry-run")
    _run_subprocess(cmd, cwd=SERVICE_DIR)
    return {
        "status": "ok",
        "drive_checkpoint_subdir": "qwen4_sash_v2",
        "stage1_mix": s1_mix,
        "stage2_mix": s2_mix,
    }


def _stage6_export_and_eval_v2(
    *,
    args: argparse.Namespace,
    drive_root: Path,
    v2_work_root: Path,
    drive_eval_dir: Path,
    v2_eval_dir: Path,
    base_eval_json: Path | None,
) -> dict[str, Any]:
    out_basalt = v2_work_root / "Qwen4-35B-A3B-AIRI-V2-NVFP4.basalt"
    export_summary: dict[str, Any] = {"status": "skipped"}
    if not args.skip_v2_export:
        cmd = [
            sys.executable,
            "-u",
            str(SERVICE_DIR / "colab" / "export_qwen4_to_basalt.py"),
            "--drive-root",
            str(drive_root),
            "--work-root",
            str(v2_work_root),
            "--merged-dir",
            str(v2_work_root / "merged_qwen4_fp8"),
            "--basalt-kit-dir",
            str(args.basalt_kit_dir),
            "--out-basalt",
            str(out_basalt),
            "--model-name",
            "AIRI Qwen4-35B-A3B V2 NVFP4",
            "--dflash2-repo",
            "RadixArk/Qwen4-35B-A3B-Dflash2",
            "--local-dflash2-dir",
            str(args.local_dflash2_dir),
        ]
        if args.dry_run:
            cmd.append("--dry-run")
        _run_subprocess(cmd, cwd=SERVICE_DIR)
        export_summary = {"status": "ok", "out_basalt": str(out_basalt)}

    eval_summary: dict[str, Any] = {"status": "skipped"}
    if not args.skip_v2_eval:
        v1_sash_dir = Path(args.v1_work_root) / "sash_export"
        eval_sash_dir = v1_sash_dir if v1_sash_dir.is_dir() else (v2_work_root / "sash_export")
        v2_merged = v2_work_root / "merged_qwen4_fp8"
        if not args.dry_run and (not v2_merged.is_dir() or not eval_sash_dir.is_dir()):
            eval_summary = {
                "status": "skipped",
                "reason": f"Missing V2 merged or eval sash dir: {v2_merged}, {eval_sash_dir}",
            }
        else:
            out_json = v2_eval_dir / "qwen4_v2_base_vs_ft.json"
            out_md = v2_eval_dir / "qwen4_v2_base_vs_ft.md"
            try:
                cmd = [
                    sys.executable,
                    "-u",
                    str(SERVICE_DIR / "colab" / "eval_qwen4_sash.py"),
                    "--base-model-dir",
                    str(args.local_base_dir),
                    "--ft-model-dir",
                    str(v2_merged),
                    "--sash-dir",
                    str(eval_sash_dir),
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                    "--base-label",
                    "base_qwen4_fp8",
                    "--ft-label",
                    "v2_ft_qwen4_fp8",
                    "--max-per-stage",
                    str(int(args.eval_per_stage)),
                ]
                if base_eval_json is not None and base_eval_json.is_file():
                    cmd.extend(["--reuse-base-json", str(base_eval_json)])
                if args.dry_run:
                    cmd.append("--dry-run")
                _run_subprocess(cmd, cwd=SERVICE_DIR)
                if not args.dry_run:
                    for src in (out_json, out_md):
                        if src.is_file():
                            _atomic_copy_file(src, drive_eval_dir / src.name)
                eval_summary = {"status": "ok", "out_json": str(out_json), "out_md": str(out_md)}
            except Exception as exc:
                print(f"[relay:stage6] WARNING V2 eval failed: {exc}", flush=True)
                eval_summary = {"status": "failed", "error": str(exc)}

    return {"export": export_summary, "eval": eval_summary}


def run_v2_relay(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the Scheme A overnight G4 relay safely without modifying V1 artifacts."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    drive_root = Path(args.drive_root)
    v1_work_root = Path(args.v1_work_root)
    v2_work_root = Path(args.v2_work_root)
    v2_work_root.mkdir(parents=True, exist_ok=True)
    v2_eval_dir = v2_work_root / "eval"
    v2_eval_dir.mkdir(parents=True, exist_ok=True)
    drive_eval_dir = drive_root / "exports" / "eval"

    stage0 = _stage0_verify_and_free_v1_basalt(
        drive_root=drive_root,
        v1_work_root=v1_work_root,
        dry_run=bool(args.dry_run),
    )
    stage1, base_eval_json = _stage1_eval_v1(
        args=args,
        drive_eval_dir=drive_eval_dir,
        v2_eval_dir=v2_eval_dir,
    )
    stage2 = _stage2_harvest(args, drive_root, v2_work_root)
    stage3 = _stage3_annotate(args, drive_root, v2_work_root)
    stage4, s1_mix, s2_mix = _stage4_prepare_v2_data(args, drive_root, v2_work_root)
    stage5 = _stage5_train_v2(args, drive_root, v2_work_root, s1_mix, s2_mix)
    stage6 = _stage6_export_and_eval_v2(
        args=args,
        drive_root=drive_root,
        v2_work_root=v2_work_root,
        drive_eval_dir=drive_eval_dir,
        v2_eval_dir=v2_eval_dir,
        base_eval_json=base_eval_json,
    )

    summary = {
        "dry_run": bool(args.dry_run),
        "drive_root": str(drive_root),
        "v1_work_root": str(v1_work_root),
        "v2_work_root": str(v2_work_root),
        "stage0_v1_basalt_check": stage0,
        "stage1_v1_eval": stage1,
        "stage2_harvest": stage2,
        "stage3_annotate": stage3,
        "stage4_v2_data": stage4,
        "stage5_v2_train": stage5,
        "stage6_v2_export_eval": stage6,
    }
    summary_path = v2_eval_dir / "qwen4_v2_relay_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.dry_run:
        _atomic_copy_file(summary_path, drive_eval_dir / summary_path.name)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Scheme A overnight Colab G4 relay for Qwen4 V2")
    p.add_argument("--drive-root", default="/content/drive/MyDrive/airi_flywheel_30tb")
    p.add_argument("--v1-work-root", default="/content/train_work_qwen4")
    p.add_argument("--v2-work-root", default="/content/train_work_qwen4_v2")
    p.add_argument("--local-base-dir", default="/content/hf_models/Qwen4-35B-A3B-FP8")
    p.add_argument("--local-dflash2-dir", default="/content/hf_models/Qwen4-35B-A3B-Dflash2")
    p.add_argument("--basalt-kit-dir", default="/content/basalt_kit")
    p.add_argument("--harvest-games", default=DEFAULT_HARVEST_GAMES)
    p.add_argument("--max-shards-per-game", type=int, default=3)
    p.add_argument("--max-episodes-per-shard", type=int, default=8)
    p.add_argument("--max-events-per-episode", type=int, default=120)
    p.add_argument("--max-annotate-episodes", type=int, default=50)
    p.add_argument("--max-annotate-minutes", type=float, default=100.0)
    p.add_argument("--general-stage1-count", type=int, default=280)
    p.add_argument("--general-stage2-count", type=int, default=1100)
    p.add_argument("--eval-per-stage", type=int, default=24)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--stage1-epochs", type=float, default=2.0)
    p.add_argument("--stage2-epochs", type=float, default=2.0)
    p.add_argument("--max-length", type=int, default=6144)
    p.add_argument("--skip-v1-eval", action="store_true")
    p.add_argument("--skip-harvest", action="store_true")
    p.add_argument("--skip-annotate", action="store_true")
    p.add_argument("--skip-v2-train", action="store_true")
    p.add_argument("--skip-v2-export", action="store_true")
    p.add_argument("--skip-v2-eval", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_v2_relay(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
