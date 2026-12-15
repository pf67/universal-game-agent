#!/usr/bin/env python3
"""Materialize ungated Hugging Face multimodal QA/OCR samples in SASH JSONL schema."""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_GENERAL_SOURCES: tuple[tuple[str, str, str], ...] = (
    ("HuggingFaceM4/the_cauldron", "docvqa", "train"),
    ("HuggingFaceM4/the_cauldron", "ocrvqa", "train"),
    ("HuggingFaceM4/the_cauldron", "screen2words", "train"),
    ("HuggingFaceM4/the_cauldron", "textcaps", "train"),
    ("HuggingFaceM4/the_cauldron", "aokvqa", "train"),
    ("HuggingFaceM4/the_cauldron", "vqav2", "train"),
    ("HuggingFaceM4/ChartQA", "default", "train"),
)

_RE_IMAGE_TAG = re.compile(r"<image>", re.I)


def normalize_hf_multimodal_row(row: dict[str, Any], source_label: str) -> tuple[Any, str, str] | None:
    """Normalize a row from `the_cauldron` or `ChartQA` into `(image_obj, user_text, answer_text)`."""
    del source_label
    img_obj: Any = None
    raw_user = ""
    raw_assistant = ""

    if "images" in row and "texts" in row:
        imgs = row.get("images") or []
        texts = row.get("texts") or []
        if not imgs or not texts or not isinstance(texts[0], dict):
            return None
        img_obj = imgs[0]
        raw_user = str(texts[0].get("user") or "")
        raw_assistant = str(texts[0].get("assistant") or "")
    elif "image" in row and "query" in row and "label" in row:
        img_obj = row.get("image")
        raw_user = str(row.get("query") or "")
        lbl = row.get("label")
        if isinstance(lbl, (list, tuple)):
            raw_assistant = str(lbl[0]) if lbl else ""
        else:
            raw_assistant = str(lbl or "")
    else:
        return None

    user_clean = _RE_IMAGE_TAG.sub("", raw_user).strip()
    answer_clean = str(raw_assistant).strip()
    if img_obj is None or not user_clean or not answer_clean:
        return None
    return img_obj, user_clean, answer_clean


def _open_pil_image(img_obj: Any) -> Any | None:
    from PIL import Image  # type: ignore[import-untyped]

    if isinstance(img_obj, Image.Image):
        return img_obj.convert("RGB")
    if isinstance(img_obj, dict):
        if img_obj.get("bytes"):
            with Image.open(io.BytesIO(bytes(img_obj["bytes"]))) as img:
                return img.convert("RGB")
        if img_obj.get("path") and Path(str(img_obj["path"])).is_file():
            with Image.open(str(img_obj["path"])) as img:
                return img.convert("RGB")
        return None
    if isinstance(img_obj, (bytes, bytearray)):
        with Image.open(io.BytesIO(bytes(img_obj))) as img:
            return img.convert("RGB")
    if isinstance(img_obj, (str, Path)) and Path(str(img_obj)).is_file():
        with Image.open(str(img_obj)) as img:
            return img.convert("RGB")
    return None


def _save_general_image(img_obj: Any, dst_path: Path, max_side: int = 1280) -> bool:
    from PIL import Image  # type: ignore[import-untyped]

    pil_img = _open_pil_image(img_obj)
    if pil_img is None:
        return False
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = pil_img.size
    if max(w, h) > max_side:
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        pil_img.thumbnail((max_side, max_side), resampling)
    pil_img.save(dst_path, format="JPEG", quality=88)
    return True


def _default_row_fetcher(repo_id: str, config_name: str, split: str, limit: int) -> list[dict[str, Any]]:
    from datasets import load_dataset  # type: ignore[import-untyped]

    token = os.environ.get("HF_TOKEN") or None
    try:
        ds = load_dataset(repo_id, config_name, split=split, streaming=True, token=token)
    except TypeError:
        ds = load_dataset(repo_id, name=config_name, split=split, streaming=True, token=token)
    rows: list[dict[str, Any]] = []
    scan_cap = max(limit * 3, limit + 16)
    for idx, item in enumerate(ds):
        if idx >= scan_cap or len(rows) >= limit:
            break
        rows.append(dict(item))
    return rows


def _make_dry_run_fetcher() -> Callable[[str, str, str, int], list[dict[str, Any]]]:
    from PIL import Image  # type: ignore[import-untyped]

    def _fetch(repo_id: str, config_name: str, split: str, limit: int) -> list[dict[str, Any]]:
        del split
        out: list[dict[str, Any]] = []
        for i in range(limit):
            img = Image.new("RGB", (64, 64), color=(20 + (i * 17) % 200, 90, 140))
            if repo_id.endswith("ChartQA"):
                out.append({"image": img, "query": f"Chart value {i}?", "label": [str(i + 1)]})
            else:
                out.append(
                    {
                        "images": [img],
                        "texts": [{"user": f"Read text in {config_name} #{i}.", "assistant": f"Item {i}"}],
                    }
                )
        return out

    return _fetch


def _format_sash_mix_record(rel_image: str, user_text: str, answer_text: str, source_label: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "user", "content": f"<image>{user_text}"},
            {"role": "assistant", "content": answer_text, "loss": True},
        ],
        "images": [rel_image],
        "sash_meta": {
            "stage": "general_mix",
            "genre": "general",
            "source": source_label,
        },
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n") if rows else ""
    path.write_text(text, encoding="utf-8")


def prepare_general_mix(
    *,
    out_dir: Path,
    stage1_count: int = 280,
    stage2_count: int = 1100,
    sources: Sequence[tuple[str, str, str]] = DEFAULT_GENERAL_SOURCES,
    max_side: int = 1280,
    dry_run: bool = False,
    row_fetcher: Callable[[str, str, str, int], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Stream, resize, and materialize general multimodal VQA/OCR subsets into SASH JSONLs."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "general_images"

    stage1_target = max(0, int(stage1_count))
    stage2_target = max(0, int(stage2_count))
    target_total = max(stage1_target, stage2_target)

    fetcher = row_fetcher or (_make_dry_run_fetcher() if dry_run else _default_row_fetcher)
    src_list = list(sources)
    per_source_records: dict[str, list[dict[str, Any]]] = {}
    source_stats: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    img_counter = 0

    for src_idx, (repo_id, cfg_name, split) in enumerate(src_list):
        remaining_needed = target_total - sum(len(v) for v in per_source_records.values())
        if remaining_needed <= 0:
            break
        remaining_sources = max(1, len(src_list) - src_idx)
        quota = max(1, (remaining_needed + remaining_sources - 1) // remaining_sources)
        source_label = f"{repo_id}/{cfg_name}"
        try:
            raw_rows = fetcher(repo_id, cfg_name, split, quota + max(4, quota // 4))
            kept: list[dict[str, Any]] = []
            for row in raw_rows:
                if len(kept) >= quota:
                    break
                normalized = normalize_hf_multimodal_row(row, source_label)
                if normalized is None:
                    continue
                img_obj, user_text, answer_text = normalized
                rel_image = f"general_images/gen_{img_counter:06d}.jpg"
                if not _save_general_image(img_obj, out_dir / rel_image, max_side=max_side):
                    continue
                img_counter += 1
                kept.append(_format_sash_mix_record(rel_image, user_text, answer_text, source_label))
            per_source_records[source_label] = kept
            source_stats[source_label] = {"status": "ok", "count": len(kept), "requested": quota}
        except Exception as exc:
            msg = f"{source_label}: {exc}"
            errors.append(msg)
            source_stats[source_label] = {"status": "failed", "count": 0, "error": str(exc)}
            print(f"[general-mix] WARNING failed subset {msg}", flush=True)

    # Interleave sources round-robin so both Stage 1 and Stage 2 get balanced coverage.
    interleaved: list[dict[str, Any]] = []
    buckets = list(per_source_records.values())
    pos = 0
    while len(interleaved) < target_total:
        progressed = False
        for bucket in buckets:
            if pos < len(bucket):
                interleaved.append(bucket[pos])
                progressed = True
                if len(interleaved) >= target_total:
                    break
        if not progressed:
            break
        pos += 1

    s1_rows = interleaved[:stage1_target]
    s2_rows = interleaved[:stage2_target]

    s1_path = out_dir / "general_mix_stage1.jsonl"
    s2_path = out_dir / "general_mix_stage2.jsonl"
    manifest_path = out_dir / "general_mix_manifest.json"
    _write_jsonl(s1_path, s1_rows)
    _write_jsonl(s2_path, s2_rows)

    manifest = {
        "dry_run": bool(dry_run),
        "out_dir": str(out_dir),
        "image_dir": str(img_dir),
        "total_samples": len(interleaved),
        "stage1_count": len(s1_rows),
        "stage2_count": len(s2_rows),
        "stage1_jsonl": str(s1_path),
        "stage2_jsonl": str(s2_path),
        "sources": source_stats,
        "errors": errors,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Prepare local HF general multimodal mix JSONLs for SASH LoRA")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--stage1-count", type=int, default=280)
    p.add_argument("--stage2-count", type=int, default=1100)
    p.add_argument("--max-side", type=int, default=1280)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = prepare_general_mix(
        out_dir=Path(args.out_dir),
        stage1_count=args.stage1_count,
        stage2_count=args.stage2_count,
        max_side=args.max_side,
        dry_run=args.dry_run,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    # NOTICE: Hugging Face `datasets` streaming/pyarrow background threads can leave non-daemon threads
    # hanging at Python interpreter shutdown on Colab after manifest/JSONL writes finish; flush and exit cleanly.
    _exit_code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_exit_code)
