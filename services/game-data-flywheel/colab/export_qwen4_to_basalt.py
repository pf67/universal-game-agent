#!/usr/bin/env python3
"""Colab 80GB GPU script: Merged Qwen4 FP8 checkpoint -> NVFP4 `.basalt` + DFlash 2 -> Drive.

Invokes Basalt's native converter (`basalt/tools/convert/convert.py`):
  1. Converts merged `Qwen/Qwen4-35B-A3B-FP8` safetensors directly into `.basalt`
     (`NVFP4` routed experts, `Q6_K`/`Q8_0` dense projections, `Q8_0` PLE n-gram table,
     `vision/mmproj` CLIP tower, and `mtp/dense` + `mtp/experts` `Q2_0` drafter).
  2. Attaches `RadixArk/Qwen4-35B-A3B-Dflash2` in-place (`--drafter ... --into ...`).
  3. Verifies `.basalt` sections + SHA-256 and atomically syncs the pack + conversion
     manifest to `<drive_root>/exports/basalt/`.
"""

from __future__ import annotations

import argparse
import hashlib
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
from colab.train_qwen38_qlora import _prepare_base_model  # noqa: E402


def _unpack_basalt_kit(drive_root: Path, basalt_kit_dir: Path) -> Path:
    convert_py = basalt_kit_dir / "tools" / "convert" / "convert.py"
    draft_vocab = basalt_kit_dir / "data" / "draft-vocab" / "qwen4-mtp.txt"
    fp4q_cuda_py = basalt_kit_dir / "tools" / "convert" / "fp4q_cuda.py"
    kit_tar = drive_root / "code" / "basalt_converter_kit.tar"
    tar_is_newer = (
        kit_tar.is_file()
        and convert_py.is_file()
        and kit_tar.stat().st_mtime > convert_py.stat().st_mtime
    )
    if convert_py.is_file() and draft_vocab.is_file() and fp4q_cuda_py.is_file() and not tar_is_newer:
        return basalt_kit_dir
    if not kit_tar.is_file():
        if convert_py.is_file() and draft_vocab.is_file():
            return basalt_kit_dir
        raise FileNotFoundError(f"Basalt converter kit TAR not found: {kit_tar}")
    basalt_kit_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(kit_tar, "r") as tf:
        try:
            tf.extractall(basalt_kit_dir, filter="data")
        except TypeError:
            tf.extractall(basalt_kit_dir)
    if not convert_py.is_file():
        raise FileNotFoundError(f"Extracted Basalt kit missing {convert_py}")
    return basalt_kit_dir


def build_basalt_convert_command(
    *,
    basalt_kit_dir: Path,
    merged_dir: Path,
    out_basalt: Path,
    model_name: str,
    workers: int,
    no_vision: bool = False,
    ple_q: str | None = None,
    dense_i8: str | None = None,
    expert_device: str | None = None,
) -> list[str]:
    """Build Basalt `convert.py --checkpoint` command for a merged Qwen4 checkpoint."""
    convert_py = basalt_kit_dir / "tools" / "convert" / "convert.py"
    cmd = [
        sys.executable,
        "-u",
        str(convert_py),
        "--checkpoint",
        str(merged_dir),
        "--out",
        str(out_basalt),
        "--name",
        model_name,
        "--workers",
        str(int(workers)),
        "--force",
    ]
    if no_vision:
        cmd.append("--no-vision")
    if ple_q:
        cmd.extend(["--ple-q", str(ple_q)])
    if dense_i8:
        cmd.extend(["--dense-i8", str(dense_i8)])
    if expert_device:
        cmd.extend(["--expert-device", str(expert_device)])
    return cmd


def build_basalt_splice_head_hc_command(
    *,
    basalt_kit_dir: Path,
    merged_dir: Path,
    splice_in: Path,
    out_basalt: Path,
    workers: int,
    dflash2_dir: Path | None = None,
) -> list[str]:
    """Build Basalt `--splice --head-i8 --hc-fp8 [--drafter ...]` command."""
    convert_py = basalt_kit_dir / "tools" / "convert" / "convert.py"
    cmd = [
        sys.executable,
        "-u",
        str(convert_py),
        "--checkpoint",
        str(merged_dir),
        "--splice",
        str(splice_in),
        "--head-i8",
        "--hc-fp8",
    ]
    if dflash2_dir is not None:
        cmd.extend(["--drafter", str(dflash2_dir)])
    cmd.extend(
        [
            "--out",
            str(out_basalt),
            "--workers",
            str(int(workers)),
            "--force",
        ]
    )
    return cmd


def build_basalt_one_copy_command(
    *,
    basalt_kit_dir: Path,
    splice_in: Path,
    out_basalt: Path,
) -> list[str]:
    """Build Basalt `--one-copy --splice` command to deduplicate tensors."""
    convert_py = basalt_kit_dir / "tools" / "convert" / "convert.py"
    return [
        sys.executable,
        "-u",
        str(convert_py),
        "--one-copy",
        "--splice",
        str(splice_in),
        "--out",
        str(out_basalt),
        "--force",
    ]


def normalize_qwen4_dmtp_model_name(model_name: str) -> str:
    """Ensure meta `name` / `general.name` satisfies Basalt 0.7.3 DMTP's `Qwen4-35B-A3B` prefix check."""
    cleaned = " ".join(str(model_name or "").split()).strip()
    if not cleaned:
        return "Qwen4-35B-A3B"
    if cleaned.split(" (")[0] == "Qwen4-35B-A3B":
        return cleaned
    return f"Qwen4-35B-A3B ({cleaned})"


def build_basalt_attach_dflash2_command(
    *,
    basalt_kit_dir: Path,
    dflash2_dir: Path,
    out_basalt: Path,
    undo_dir: Path,
) -> list[str]:
    """Build Basalt `convert.py --drafter ... --into ...` command to embed DFlash 2."""
    convert_py = basalt_kit_dir / "tools" / "convert" / "convert.py"
    return [
        sys.executable,
        "-u",
        str(convert_py),
        "--drafter",
        str(dflash2_dir),
        "--into",
        str(out_basalt),
        "--undo-dir",
        str(undo_dir),
    ]


def build_basalt_attach_dmtp_command(
    *,
    basalt_kit_dir: Path,
    dmtp_dir: Path,
    out_basalt: Path,
    undo_dir: Path,
) -> list[str]:
    """Build Basalt 0.7.3 `convert.py --dmtp ... --into ...` command to embed the DMTP drafter."""
    convert_py = basalt_kit_dir / "tools" / "convert" / "convert.py"
    return [
        sys.executable,
        "-u",
        str(convert_py),
        "--dmtp",
        str(dmtp_dir),
        "--into",
        str(out_basalt),
        "--undo-dir",
        str(undo_dir),
    ]


def inspect_basalt_pack(
    *,
    basalt_kit_dir: Path,
    basalt_path: Path,
    require_dflash2: bool = True,
    require_dmtp: bool = False,
    require_vision: bool = True,
    require_fast_one_copy: bool = False,
    compute_sha256: bool = True,
) -> dict[str, Any]:
    """Validate `.basalt` header, metadata, and section hashes via Basalt's `ModelFile`."""
    tools_dir = str(basalt_kit_dir / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from model_file import ModelFile  # type: ignore[import-untyped]

    mf = ModelFile(str(basalt_path))
    names = set(mf.names())
    required = {"experts", "experts.layout", "dense", "dense.index", "gguf", "meta", "mtp/dense", "mtp/experts"}
    if require_vision:
        required.add("vision/mmproj")
    if require_dflash2:
        required.add("dflash2")
    if require_dmtp:
        required.add("dmtp")
    if require_fast_one_copy:
        required.update({"dense_i8", "head_i8", "hc_fp8"})
    missing = sorted(required - names)
    if missing:
        raise ValueError(f"{basalt_path} missing expected .basalt sections: {missing}")

    if require_fast_one_copy:
        if "hc8" in names:
            raise ValueError(f"{basalt_path} still contains redundant 'hc8' section after --one-copy")
        for sec in ("dense_i8", "head_i8", "hc_fp8"):
            if not mf.verify(sec):
                raise ValueError(f"{basalt_path}: {sec} section SHA-256 verification failed")
    elif "hc8" not in names and "hc_fp8" not in names:
        raise ValueError(f"{basalt_path} missing expected hyper-connection section ('hc8' or 'hc_fp8')")

    if not mf.verify("meta"):
        raise ValueError(f"{basalt_path}: meta section SHA-256 verification failed")
    if require_dflash2 and not mf.verify("dflash2"):
        raise ValueError(f"{basalt_path}: dflash2 section SHA-256 verification failed")
    if require_dmtp and not mf.verify("dmtp"):
        raise ValueError(f"{basalt_path}: dmtp section SHA-256 verification failed")

    meta = json.loads(mf.read("meta").decode("utf-8"))
    if meta.get("format") != "basalt" or int(meta.get("version", 0)) != 2:
        raise ValueError(f"{basalt_path}: unexpected meta format/version: {meta.get('format')}/{meta.get('version')}")
    if require_dmtp and not isinstance(meta.get("dmtp"), dict):
        raise ValueError(f"{basalt_path}: missing meta.dmtp metadata")

    sha256_hex: str | None = None
    if compute_sha256:
        h = hashlib.sha256()
        with basalt_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(16 << 20), b""):
                h.update(chunk)
        sha256_hex = h.hexdigest()

    ple_quant = ((meta.get("tensors") or {}).get("per_layer_token_embd.weight") or {}).get("type")
    return {
        "path": str(basalt_path),
        "bytes": basalt_path.stat().st_size,
        "sha256": sha256_hex,
        "name": meta.get("name"),
        "sections": sorted(names),
        "has_dflash2": "dflash2" in names,
        "has_dmtp": "dmtp" in names,
        "has_vision": "vision/mmproj" in names,
        "has_mtp": "mtp/dense" in names and "mtp/experts" in names,
        "has_dense_i8": "dense_i8" in names,
        "has_head_i8": "head_i8" in names,
        "has_hc_fp8": "hc_fp8" in names,
        "ple_quant": ple_quant,
    }


def _run_cmd(cmd: list[str], cwd: Path | None, dry_run: bool) -> None:
    print("CMD:", " ".join(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def run_export_to_basalt(args: argparse.Namespace) -> dict[str, Any]:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    drive_root = Path(args.drive_root)
    work_root = Path(args.work_root)
    work_root.mkdir(parents=True, exist_ok=True)

    merged_dir = Path(args.merged_dir)
    basalt_kit_dir = Path(args.basalt_kit_dir)
    out_basalt = Path(args.out_basalt)
    dflash2_dir = Path(args.local_dflash2_dir)
    undo_dir = work_root / "dflash2_undo"

    if not args.dry_run:
        if not (merged_dir / "config.json").is_file():
            raise FileNotFoundError(f"Merged Qwen4 checkpoint config.json not found at {merged_dir}")
        _unpack_basalt_kit(drive_root, basalt_kit_dir)

    out_basalt.parent.mkdir(parents=True, exist_ok=True)
    fast_one_copy = bool(getattr(args, "fast_one_copy", False))
    ple_q = getattr(args, "ple_q", None)
    expert_device = getattr(args, "expert_device", None)
    attach_dmtp_opt = getattr(args, "attach_dmtp", None)
    skip_dmtp = bool(getattr(args, "skip_dmtp", False))
    attach_dmtp = (not skip_dmtp) and (bool(attach_dmtp_opt) if attach_dmtp_opt is not None else bool(fast_one_copy))
    effective_model_name = normalize_qwen4_dmtp_model_name(args.model_name) if attach_dmtp else args.model_name
    dmtp_repo = str(getattr(args, "dmtp_repo", "Piggy12/Qwen4-35B-A3B-dmtp") or "Piggy12/Qwen4-35B-A3B-dmtp")
    dmtp_dir = Path(str(getattr(args, "local_dmtp_dir", "/content/hf_models/Qwen4-35B-A3B-dmtp") or "/content/hf_models/Qwen4-35B-A3B-dmtp"))
    dmtp_undo_dir = work_root / "dmtp_undo"

    attach_cmd: list[str] | None = None
    attach_dmtp_cmd: list[str] | None = None
    splice_head_hc_cmd: list[str] | None = None
    one_copy_cmd: list[str] | None = None

    if fast_one_copy:
        effective_ple_q = ple_q or "iq4_nl"
        effective_expert_device = expert_device or "cuda"
        stage1_path = work_root / f"{out_basalt.stem}.stage1_i8.basalt"
        stage2_path = work_root / f"{out_basalt.stem}.stage2_head.basalt"
        convert_cmd = build_basalt_convert_command(
            basalt_kit_dir=basalt_kit_dir,
            merged_dir=merged_dir,
            out_basalt=stage1_path,
            model_name=effective_model_name,
            workers=args.workers,
            no_vision=args.no_vision,
            ple_q=effective_ple_q,
            dense_i8="only",
            expert_device=effective_expert_device,
        )
        _run_cmd(convert_cmd, cwd=basalt_kit_dir, dry_run=args.dry_run)

        if not args.skip_dflash2:
            _prepare_base_model(
                base_model=args.dflash2_repo,
                local_base_dir=dflash2_dir,
                drive_root=drive_root,
                cache_to_drive=args.cache_dflash2_to_drive,
                dry_run=args.dry_run,
            )
        splice_head_hc_cmd = build_basalt_splice_head_hc_command(
            basalt_kit_dir=basalt_kit_dir,
            merged_dir=merged_dir,
            splice_in=stage1_path,
            out_basalt=stage2_path,
            workers=args.workers,
            dflash2_dir=None if args.skip_dflash2 else dflash2_dir,
        )
        _run_cmd(splice_head_hc_cmd, cwd=basalt_kit_dir, dry_run=args.dry_run)
        if not args.dry_run:
            stage1_path.unlink(missing_ok=True)

        one_copy_cmd = build_basalt_one_copy_command(
            basalt_kit_dir=basalt_kit_dir,
            splice_in=stage2_path,
            out_basalt=out_basalt,
        )
        _run_cmd(one_copy_cmd, cwd=basalt_kit_dir, dry_run=args.dry_run)
        if not args.dry_run:
            stage2_path.unlink(missing_ok=True)
    else:
        effective_ple_q = ple_q
        effective_expert_device = expert_device
        convert_cmd = build_basalt_convert_command(
            basalt_kit_dir=basalt_kit_dir,
            merged_dir=merged_dir,
            out_basalt=out_basalt,
            model_name=effective_model_name,
            workers=args.workers,
            no_vision=args.no_vision,
            ple_q=effective_ple_q,
            expert_device=effective_expert_device,
        )
        _run_cmd(convert_cmd, cwd=basalt_kit_dir, dry_run=args.dry_run)

        if not args.skip_dflash2:
            _prepare_base_model(
                base_model=args.dflash2_repo,
                local_base_dir=dflash2_dir,
                drive_root=drive_root,
                cache_to_drive=args.cache_dflash2_to_drive,
                dry_run=args.dry_run,
            )
            # Basalt append_section requires undo_dir not to exist yet.
            if undo_dir.exists() and not args.dry_run:
                shutil.rmtree(undo_dir)
            attach_cmd = build_basalt_attach_dflash2_command(
                basalt_kit_dir=basalt_kit_dir,
                dflash2_dir=dflash2_dir,
                out_basalt=out_basalt,
                undo_dir=undo_dir,
            )
            _run_cmd(attach_cmd, cwd=basalt_kit_dir, dry_run=args.dry_run)
            if undo_dir.exists() and not args.dry_run:
                shutil.rmtree(undo_dir, ignore_errors=True)

    if attach_dmtp:
        _prepare_base_model(
            base_model=dmtp_repo,
            local_base_dir=dmtp_dir,
            drive_root=drive_root,
            cache_to_drive=args.cache_dflash2_to_drive,
            dry_run=args.dry_run,
        )
        if dmtp_undo_dir.exists() and not args.dry_run:
            shutil.rmtree(dmtp_undo_dir)
        attach_dmtp_cmd = build_basalt_attach_dmtp_command(
            basalt_kit_dir=basalt_kit_dir,
            dmtp_dir=dmtp_dir,
            out_basalt=out_basalt,
            undo_dir=dmtp_undo_dir,
        )
        try:
            _run_cmd(attach_dmtp_cmd, cwd=basalt_kit_dir, dry_run=args.dry_run)
        finally:
            if dmtp_undo_dir.exists() and not args.dry_run:
                shutil.rmtree(dmtp_undo_dir, ignore_errors=True)

    inspection: dict[str, Any] = {"dry_run": bool(args.dry_run)}
    synced_files: list[str] = []
    manifest_path = Path(f"{out_basalt}.conversion.json")

    if not args.dry_run:
        inspection = inspect_basalt_pack(
            basalt_kit_dir=basalt_kit_dir,
            basalt_path=out_basalt,
            require_dflash2=not args.skip_dflash2,
            require_dmtp=attach_dmtp,
            require_vision=not args.no_vision,
            require_fast_one_copy=fast_one_copy,
            compute_sha256=True,
        )

    summary = {
        "dry_run": bool(args.dry_run),
        "merged_dir": str(merged_dir),
        "basalt_kit_dir": str(basalt_kit_dir),
        "out_basalt": str(out_basalt),
        "model_name": args.model_name,
        "effective_model_name": effective_model_name,
        "dflash2_repo": None if args.skip_dflash2 else args.dflash2_repo,
        "dmtp_repo": dmtp_repo if attach_dmtp else None,
        "fast_one_copy": fast_one_copy,
        "ple_q": effective_ple_q,
        "expert_device": effective_expert_device,
        "convert_cmd": convert_cmd,
        "attach_dflash2_cmd": attach_cmd,
        "attach_dmtp_cmd": attach_dmtp_cmd,
        "splice_head_hc_cmd": splice_head_hc_cmd,
        "one_copy_cmd": one_copy_cmd,
        "inspection": inspection,
    }

    if not args.dry_run:
        manifest_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        drive_export_dir = drive_root / "exports" / "basalt"
        is_ephemeral_local_stage = (
            str(drive_root).replace("\\", "/").rstrip("/").startswith("/content/local_drive_stage")
        )
        for src in (out_basalt, manifest_path):
            dst = drive_export_dir / src.name
            if src == out_basalt and is_ephemeral_local_stage:
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                try:
                    os.link(src, dst)
                except OSError:
                    _atomic_copy_file(src, dst)
            else:
                _atomic_copy_file(src, dst)
            synced_files.append(str(dst))
        summary["synced_drive_files"] = synced_files
        manifest_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        _atomic_copy_file(manifest_path, drive_export_dir / manifest_path.name)

    return summary


def build_parser() -> argparse.ArgumentParser:
    default_workers = min(8, os.cpu_count() or 4)
    p = argparse.ArgumentParser(description="Convert merged Qwen4 FP8 checkpoint to NVFP4 .basalt + DFlash 2")
    p.add_argument("--drive-root", default="/content/drive/MyDrive/airi_flywheel_30tb")
    p.add_argument("--work-root", default="/content/train_work_qwen4")
    p.add_argument("--merged-dir", default="/content/train_work_qwen4/merged_qwen4_fp8")
    p.add_argument("--basalt-kit-dir", default="/content/basalt_kit")
    p.add_argument("--out-basalt", default="/content/train_work_qwen4/Qwen4-35B-A3B-AIRI-NVFP4.basalt")
    p.add_argument("--model-name", default="AIRI Qwen4-35B-A3B NVFP4")
    p.add_argument("--dflash2-repo", default="RadixArk/Qwen4-35B-A3B-Dflash2")
    p.add_argument("--local-dflash2-dir", default="/content/hf_models/Qwen4-35B-A3B-Dflash2")
    p.add_argument("--dmtp-repo", default="Piggy12/Qwen4-35B-A3B-dmtp")
    p.add_argument("--local-dmtp-dir", default="/content/hf_models/Qwen4-35B-A3B-dmtp")
    p.add_argument("--attach-dmtp", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--skip-dmtp", action="store_true")
    p.add_argument("--fast-one-copy", action="store_true")
    p.add_argument("--ple-q", choices=("iq4_nl", "q8_0"), default=None)
    p.add_argument("--expert-device", choices=("cpu", "cuda"), default=None)
    p.add_argument("--skip-dflash2", action="store_true")
    p.add_argument("--no-vision", action="store_true")
    p.add_argument("--cache-dflash2-to-drive", action="store_true")
    p.add_argument("--workers", type=int, default=default_workers)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_export_to_basalt(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
