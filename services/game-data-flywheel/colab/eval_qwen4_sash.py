#!/usr/bin/env python3
"""Offline SASH validation evaluator for Base vs fine-tuned Qwen4-35B-A3B-FP8."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.action_dsl import validate_action_dsl  # noqa: E402

_RE_THINK_BLOCK = re.compile(r"<think>([\s\S]*?)</think>", re.I)
_RE_OPEN_THINK = re.compile(r"<think>", re.I)
_MOUSE_CLICK_KINDS = ("click", "rclick", "mclick")
_KEY_KINDS = ("key", "hold", "keys")


def _detect_repetition(text: str) -> bool:
    if len(text) > 900:
        return True
    if len(text) < 96:
        return False
    limit = min(len(text), 4000) - 24 + 1
    seen: set[str] = set()
    for pos in range(0, max(0, limit), 8):
        chunk = text[pos : pos + 24]
        if chunk in seen:
            continue
        seen.add(chunk)
        if len(chunk.strip()) >= 12 and len(set(chunk)) > 3 and text.count(chunk) >= 4:
            return True
    return False


def extract_think_and_action(raw_text: str) -> dict[str, Any]:
    """Extract optional `<think>` block and parse/validate the `ACT` DSL line."""
    raw = str(raw_text or "")
    think_matches = _RE_THINK_BLOCK.findall(raw)
    if think_matches:
        think_chars = sum(len(m.strip()) for m in think_matches)
        has_think = think_chars > 0
    else:
        open_match = _RE_OPEN_THINK.search(raw)
        has_think = open_match is not None
        think_chars = max(0, len(raw) - open_match.end()) if open_match is not None else 0

    cleaned = _RE_THINK_BLOCK.sub("", raw).strip()
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    act_line = next((line for line in lines if line.startswith("ACT ")), "")
    if not act_line and lines:
        act_line = lines[-1]

    repetition_flagged = _detect_repetition(raw)

    try:
        parsed = validate_action_dsl(act_line)
        return {
            "raw": raw,
            "has_think": has_think,
            "think_chars": think_chars,
            "act_line": act_line,
            "dsl_valid": True,
            "parse_error": None,
            "kind": parsed.kind,
            "canonical": parsed.canonical,
            "keys": list(parsed.keys),
            "primary_point": parsed.primary_point,
            "repetition_flagged": repetition_flagged,
        }
    except ValueError as exc:
        return {
            "raw": raw,
            "has_think": has_think,
            "think_chars": think_chars,
            "act_line": act_line,
            "dsl_valid": False,
            "parse_error": str(exc),
            "kind": None,
            "canonical": act_line,
            "keys": [],
            "primary_point": None,
            "repetition_flagged": repetition_flagged,
        }


def score_prediction(gold_text: str, pred_text: str) -> dict[str, Any]:
    """Score one model prediction against SASH ground-truth reply."""
    gold = extract_think_and_action(gold_text)
    pred = extract_think_and_action(pred_text)

    dsl_valid = bool(pred["dsl_valid"])
    kind_match = bool(dsl_valid and gold["kind"] is not None and pred["kind"] == gold["kind"])
    exact_match = bool(dsl_valid and gold["dsl_valid"] and pred["canonical"] == gold["canonical"])

    key_match: bool | None = None
    if gold["kind"] in _KEY_KINDS:
        key_match = bool(
            dsl_valid and pred["kind"] in _KEY_KINDS and set(pred["keys"]) == set(gold["keys"])
        )

    click_l2: float | None = None
    click_within_100: bool | None = None
    if gold["kind"] in _MOUSE_CLICK_KINDS and gold["primary_point"] is not None:
        if dsl_valid and pred["primary_point"] is not None:
            gx, gy = gold["primary_point"]
            px, py = pred["primary_point"]
            click_l2 = float(math.hypot(px - gx, py - gy))
            click_within_100 = click_l2 <= 100.0
        else:
            click_within_100 = False

    return {
        "dsl_valid": dsl_valid,
        "kind_match": kind_match,
        "exact_match": exact_match,
        "key_match": key_match,
        "click_l2": click_l2,
        "click_within_100": click_within_100,
        "gold_kind": gold["kind"],
        "pred_kind": pred["kind"],
        "gold_canonical": gold["canonical"],
        "pred_canonical": pred["canonical"],
        "gold_has_think": bool(gold["has_think"]),
        "pred_has_think": bool(pred["has_think"]),
        "pred_think_chars": int(pred["think_chars"]),
        "repetition_flagged": bool(pred["repetition_flagged"]),
        "parse_error": pred["parse_error"],
    }


def _load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
    return rows


def select_stratified_val_samples(
    sash_dir: Path,
    max_per_stage: int = 24,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select deterministic genre-stratified validation samples across Stage 1 and Stage 2."""
    sash_dir = Path(sash_dir)
    stage_files = (
        ("stage1_instant", sash_dir / "stage1_instant_val.jsonl"),
        ("stage2_sash", sash_dir / "stage2_sash_val.jsonl"),
    )
    selected: list[dict[str, Any]] = []
    for stage_idx, (stage_name, jsonl_path) in enumerate(stage_files):
        if max_per_stage <= 0:
            continue
        rows = _load_jsonl_rows(jsonl_path)
        by_genre: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            msgs = row.get("messages") or []
            imgs = row.get("images") or []
            if len(msgs) < 2 or str(msgs[-1].get("role") or "") != "assistant":
                continue
            if not all((sash_dir / str(rel)).is_file() for rel in imgs):
                continue
            meta = dict(row.get("sash_meta") or {})
            genre = str(meta.get("genre") or "unknown")
            by_genre.setdefault(genre, []).append(row)

        if not by_genre:
            continue

        rng = random.Random(seed + stage_idx)
        genres = sorted(by_genre.keys())
        for g in genres:
            rng.shuffle(by_genre[g])

        indices = {g: 0 for g in genres}
        picked = 0
        while picked < max_per_stage:
            progressed = False
            for g in genres:
                pos = indices[g]
                bucket = by_genre[g]
                if pos < len(bucket):
                    item = dict(bucket[pos])
                    item["_eval_stage"] = stage_name
                    item["_eval_genre"] = g
                    selected.append(item)
                    indices[g] = pos + 1
                    picked += 1
                    progressed = True
                    if picked >= max_per_stage:
                        break
            if not progressed:
                break
    return selected


def sash_sample_to_eval_prompt(
    sample: dict[str, Any],
    sash_dir: Path,
) -> tuple[list[dict[str, Any]], list[Any], str]:
    """Convert one SASH JSONL sample into HF chat messages, loaded PIL images, and gold reply."""
    from PIL import Image  # type: ignore[import-untyped]

    sash_dir = Path(sash_dir)
    messages = list(sample.get("messages") or [])
    if len(messages) < 2:
        raise ValueError("Sample must contain prompt messages plus final assistant reply")

    gold_reply = str(messages[-1].get("content") or "")
    image_rels = [str(rel) for rel in (sample.get("images") or [])]
    img_idx = 0
    loaded_images: list[Any] = []
    hf_messages: list[dict[str, Any]] = []

    for msg in messages[:-1]:
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if role == "assistant" and isinstance(content, str) and content.startswith("<think>") and "</think>" in content:
            prefix, _, remainder = content.partition("</think>")
            hf_messages.append(
                {
                    "role": role,
                    "reasoning_content": prefix[len("<think>") :].strip(),
                    "content": remainder.strip(),
                }
            )
            continue
        if isinstance(content, list):
            new_parts: list[dict[str, Any]] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "image":
                    if img_idx < len(image_rels):
                        with Image.open(sash_dir / image_rels[img_idx]) as img:
                            loaded_images.append(img.convert("RGB"))
                        img_idx += 1
                    new_parts.append({"type": "image"})
                else:
                    txt = str(part.get("text") or "")
                    if txt:
                        new_parts.append({"type": "text", "text": txt})
            hf_messages.append({"role": role, "content": new_parts or ""})
            continue

        text = str(content or "")
        if "<image>" not in text:
            hf_messages.append({"role": role, "content": text})
            continue

        parts = text.split("<image>")
        new_parts = []
        for idx, segment in enumerate(parts):
            if idx > 0:
                if img_idx >= len(image_rels):
                    raise ValueError(
                        f"Sample references more <image> placeholders than images list ({len(image_rels)})"
                    )
                with Image.open(sash_dir / image_rels[img_idx]) as img:
                    loaded_images.append(img.convert("RGB"))
                img_idx += 1
                new_parts.append({"type": "image"})
            if segment:
                new_parts.append({"type": "text", "text": segment})
        hf_messages.append({"role": role, "content": new_parts})

    return hf_messages, loaded_images, gold_reply


def _summarize_slice(records: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(records)
    if count == 0:
        return {
            "count": 0,
            "dsl_valid_rate": 0.0,
            "action_kind_acc": 0.0,
            "exact_action_acc": 0.0,
            "key_count": 0,
            "key_match_acc": 0.0,
            "click_count": 0,
            "click_mean_l2": None,
            "click_within_100_rate": 0.0,
            "think_rate": 0.0,
            "avg_think_chars": 0.0,
            "repetition_rate": 0.0,
        }

    scores = [r["score"] for r in records]
    key_scores = [s["key_match"] for s in scores if s["key_match"] is not None]
    click_l2s = [float(s["click_l2"]) for s in scores if s["click_l2"] is not None]
    click_flags = [bool(s["click_within_100"]) for s in scores if s["click_within_100"] is not None]
    think_chars = [int(s["pred_think_chars"]) for s in scores if s["pred_has_think"]]

    return {
        "count": count,
        "dsl_valid_rate": round(sum(1 for s in scores if s["dsl_valid"]) / count, 4),
        "action_kind_acc": round(sum(1 for s in scores if s["kind_match"]) / count, 4),
        "exact_action_acc": round(sum(1 for s in scores if s["exact_match"]) / count, 4),
        "key_count": len(key_scores),
        "key_match_acc": round(sum(1 for ok in key_scores if ok) / len(key_scores), 4) if key_scores else 0.0,
        "click_count": len(click_flags),
        "click_mean_l2": round(sum(click_l2s) / len(click_l2s), 2) if click_l2s else None,
        "click_within_100_rate": round(sum(1 for ok in click_flags if ok) / len(click_flags), 4)
        if click_flags
        else 0.0,
        "think_rate": round(sum(1 for s in scores if s["pred_has_think"]) / count, 4),
        "avg_think_chars": round(sum(think_chars) / len(think_chars), 1) if think_chars else 0.0,
        "repetition_rate": round(sum(1 for s in scores if s["repetition_flagged"]) / count, 4),
    }


def aggregate_eval_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate evaluation metrics overall, by SASH stage, and by game genre."""
    by_stage: dict[str, list[dict[str, Any]]] = {}
    by_genre: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_stage.setdefault(str(rec.get("stage") or "unknown"), []).append(rec)
        by_genre.setdefault(str(rec.get("genre") or "unknown"), []).append(rec)

    return {
        "overall": _summarize_slice(records),
        "by_stage": {k: _summarize_slice(v) for k, v in sorted(by_stage.items())},
        "by_genre": {k: _summarize_slice(v) for k, v in sorted(by_genre.items())},
    }


_VALID_TIERED_ACTIONS = frozenset({"up", "down", "left", "right", "a", "b", "wait"})


def score_tier2_gate_prediction(pred_text: str) -> dict[str, Any]:
    """Score a Tier 2 escalation reply for real `<think>` wake-up, valid JSON, and `spatial_diagnosis`."""
    raw = str(pred_text or "")
    think_matches = _RE_THINK_BLOCK.findall(raw)
    if think_matches:
        think_chars = sum(len(m.strip()) for m in think_matches)
        has_think = think_chars > 0
    else:
        open_match = _RE_OPEN_THINK.search(raw)
        has_think = open_match is not None
        think_chars = max(0, len(raw) - open_match.end()) if open_match is not None else 0

    body = _RE_THINK_BLOCK.sub("", raw).strip()
    body = body.replace("<think>", "").replace("</think>", "").strip()
    first_brace = body.find("{")
    last_brace = body.rfind("}")
    json_valid = False
    has_spatial_diagnosis = False
    action: str | None = None
    if first_brace != -1 and last_brace > first_brace:
        candidate = body[first_brace : last_brace + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                act = str(obj.get("action") or "").strip().lower()
                if act in _VALID_TIERED_ACTIONS:
                    json_valid = True
                    action = act
                has_spatial_diagnosis = bool(str(obj.get("spatial_diagnosis") or "").strip())
        except json.JSONDecodeError:
            pass

    return {
        "has_think": bool(has_think),
        "think_chars": int(think_chars),
        "json_valid": json_valid,
        "has_spatial_diagnosis": has_spatial_diagnosis,
        "action": action,
    }


def evaluate_tier2_thinking_gate(
    *,
    model_dir: Path,
    tiered_val_jsonl: Path,
    image_root: Path | None = None,
    label: str = "model",
    reasoning_effort: str = "medium",
    max_samples: int = 12,
    max_new_tokens: int = 512,
    min_think_rate: float = 0.75,
    min_avg_think_chars: float = 120.0,
    dry_run: bool = False,
    client: Any = None,
) -> dict[str, Any]:
    """Verify Tier 2 `reasoning_effort=medium` still wakes up real `<think>` reasoning without collapse."""
    tiered_val_jsonl = Path(tiered_val_jsonl)
    img_base = Path(image_root) if image_root is not None else tiered_val_jsonl.parent
    all_rows = _load_jsonl_rows(tiered_val_jsonl)
    tier2_rows = [r for r in all_rows if str((r.get("sash_meta") or {}).get("tier") or "") == "tier2_escalated"]
    rows = (tier2_rows if tier2_rows else all_rows)[: max(1, int(max_samples))] if all_rows else []

    owned_client: Any = None
    active_client = client
    prev_effort: str | None = None
    records: list[dict[str, Any]] = []

    try:
        if not dry_run and rows:
            if active_client is None:
                from colab.annotate_with_local_vlm import LocalTransformersTeacherClient  # noqa: E402

                owned_client = LocalTransformersTeacherClient(
                    model_dir=model_dir,
                    model_name=label,
                    reasoning_effort=reasoning_effort,
                )
                active_client = owned_client
            else:
                prev_effort = getattr(active_client, "reasoning_effort", None)
                active_client.reasoning_effort = str(reasoning_effort)

        for idx, sample in enumerate(rows):
            hf_msgs, images, gold_reply = sash_sample_to_eval_prompt(sample, img_base)
            if dry_run:
                pred_reply = gold_reply
            else:
                pred_reply = active_client.complete_hf(
                    hf_messages=hf_msgs,
                    images=images,
                    max_tokens=max_new_tokens,
                    temperature=0.0,
                    preserve_think_tokens=True,
                )
            sc = score_tier2_gate_prediction(pred_reply)
            records.append({"index": idx, "pred_reply": pred_reply, "score": sc})
    finally:
        if client is not None and prev_effort is not None:
            client.reasoning_effort = prev_effort
        if owned_client is not None:
            close_fn = getattr(owned_client, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    count = len(records)
    if count == 0:
        return {
            "label": label,
            "tiered_val_jsonl": str(tiered_val_jsonl),
            "count": 0,
            "reasoning_effort": reasoning_effort,
            "think_rate": 0.0,
            "avg_think_chars": 0.0,
            "json_valid_rate": 0.0,
            "spatial_diagnosis_rate": 0.0,
            "min_think_rate": float(min_think_rate),
            "min_avg_think_chars": float(min_avg_think_chars),
            "gate_passed": False,
            "records": [],
        }

    scores = [r["score"] for r in records]
    think_rate = round(sum(1 for s in scores if s["has_think"]) / count, 4)
    avg_think_chars = round(sum(int(s["think_chars"]) for s in scores) / count, 1)
    json_valid_rate = round(sum(1 for s in scores if s["json_valid"]) / count, 4)
    spatial_diag_rate = round(sum(1 for s in scores if s["has_spatial_diagnosis"]) / count, 4)
    gate_passed = bool(
        think_rate >= float(min_think_rate)
        and avg_think_chars >= float(min_avg_think_chars)
        and json_valid_rate >= 0.85
    )

    return {
        "label": label,
        "tiered_val_jsonl": str(tiered_val_jsonl),
        "count": count,
        "reasoning_effort": reasoning_effort,
        "think_rate": think_rate,
        "avg_think_chars": avg_think_chars,
        "json_valid_rate": json_valid_rate,
        "spatial_diagnosis_rate": spatial_diag_rate,
        "min_think_rate": float(min_think_rate),
        "min_avg_think_chars": float(min_avg_think_chars),
        "gate_passed": gate_passed,
        "records": records,
    }


def evaluate_single_model(
    *,
    model_dir: Path,
    sash_dir: Path,
    label: str = "model",
    max_per_stage: int = 24,
    seed: int = 42,
    max_new_tokens: int = 256,
    reasoning_effort: str = "auto",
    tiered_val_jsonl: Path | None = None,
    tiered_image_root: Path | None = None,
    min_tier2_think_rate: float = 0.75,
    min_tier2_avg_think_chars: float = 120.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run offline SASH validation generation and scoring for one local checkpoint."""
    samples = select_stratified_val_samples(sash_dir, max_per_stage=max_per_stage, seed=seed)
    records: list[dict[str, Any]] = []
    tier2_gate: dict[str, Any] | None = None

    client: Any = None
    try:
        if not dry_run and samples:
            from colab.annotate_with_local_vlm import LocalTransformersTeacherClient  # noqa: E402

            client = LocalTransformersTeacherClient(
                model_dir=model_dir,
                model_name=label,
                reasoning_effort=reasoning_effort,
            )

        total = len(samples)
        for idx, sample in enumerate(samples, start=1):
            hf_msgs, images, gold_reply = sash_sample_to_eval_prompt(sample, sash_dir)
            meta = dict(sample.get("sash_meta") or {})
            stage = str(sample.get("_eval_stage") or meta.get("stage") or "unknown")
            genre = str(sample.get("_eval_genre") or meta.get("genre") or "unknown")
            game_id = str(meta.get("game_id") or "unknown")

            if dry_run:
                if "ft" in label.lower():
                    pred_reply = gold_reply
                else:
                    pred_reply = "<think>Looking at screen.</think>\nACT wait=500"
            else:
                pred_reply = client.complete_hf(
                    hf_messages=hf_msgs,
                    images=images,
                    max_tokens=max_new_tokens,
                    temperature=0.0,
                    preserve_think_tokens=True,
                )

            records.append(
                {
                    "index": idx - 1,
                    "stage": stage,
                    "genre": genre,
                    "game_id": game_id,
                    "episode_id": str(meta.get("episode_id") or ""),
                    "gold_reply": gold_reply,
                    "pred_reply": pred_reply,
                    "score": score_prediction(gold_reply, pred_reply),
                }
            )
            if idx % 8 == 0 or idx == total:
                print(f"[eval:{label}] {idx}/{total} completed", flush=True)

        if tiered_val_jsonl is not None and Path(tiered_val_jsonl).is_file():
            tier2_gate = evaluate_tier2_thinking_gate(
                model_dir=model_dir,
                tiered_val_jsonl=Path(tiered_val_jsonl),
                image_root=tiered_image_root,
                label=label,
                reasoning_effort="medium",
                max_new_tokens=max(int(max_new_tokens), 512),
                min_think_rate=float(min_tier2_think_rate),
                min_avg_think_chars=float(min_tier2_avg_think_chars),
                dry_run=dry_run,
                client=client,
            )
    finally:
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    out: dict[str, Any] = {
        "label": label,
        "model_dir": str(model_dir),
        "sash_dir": str(sash_dir),
        "max_per_stage": int(max_per_stage),
        "seed": int(seed),
        "dry_run": bool(dry_run),
        "metrics": aggregate_eval_metrics(records),
        "records": records,
    }
    if tier2_gate is not None:
        out["tier2_gate"] = tier2_gate
    return out


def _compute_deltas(base_overall: dict[str, Any], ft_overall: dict[str, Any]) -> dict[str, float | None]:
    keys = (
        "dsl_valid_rate",
        "action_kind_acc",
        "exact_action_acc",
        "key_match_acc",
        "click_within_100_rate",
        "click_mean_l2",
        "think_rate",
        "repetition_rate",
    )
    deltas: dict[str, float | None] = {}
    for k in keys:
        b = base_overall.get(k)
        f = ft_overall.get(k)
        if isinstance(b, (int, float)) and isinstance(f, (int, float)):
            deltas[k] = round(float(f) - float(b), 4)
        else:
            deltas[k] = None
    return deltas


def _select_qualitative_diffs(
    base_records: list[dict[str, Any]],
    ft_records: list[dict[str, Any]],
    limit: int = 8,
) -> list[dict[str, Any]]:
    by_idx = {r["index"]: r for r in base_records}
    diffs: list[dict[str, Any]] = []
    rest: list[dict[str, Any]] = []
    for ft_rec in ft_records:
        idx = ft_rec["index"]
        base_rec = by_idx.get(idx)
        if base_rec is None:
            continue
        item = {
            "index": idx,
            "stage": ft_rec["stage"],
            "genre": ft_rec["genre"],
            "game_id": ft_rec["game_id"],
            "gold": ft_rec["gold_reply"],
            "base_pred": base_rec["pred_reply"],
            "ft_pred": ft_rec["pred_reply"],
            "base_exact": bool(base_rec["score"]["exact_match"]),
            "ft_exact": bool(ft_rec["score"]["exact_match"]),
            "base_dsl_valid": bool(base_rec["score"]["dsl_valid"]),
            "ft_dsl_valid": bool(ft_rec["score"]["dsl_valid"]),
        }
        changed = (
            item["base_exact"] != item["ft_exact"]
            or item["base_dsl_valid"] != item["ft_dsl_valid"]
            or item["base_pred"] != item["ft_pred"]
        )
        if changed:
            diffs.append(item)
        else:
            rest.append(item)
    return (diffs + rest)[:limit]


def render_comparison_markdown(report: dict[str, Any]) -> str:
    """Render a concise Markdown comparison table for Base vs fine-tuned Qwen4 SASH eval."""
    base = report["base"]
    ft = report["ft"]
    b_ov = base["metrics"]["overall"]
    f_ov = ft["metrics"]["overall"]
    deltas = report.get("deltas") or {}

    def _fmt(val: Any) -> str:
        if val is None:
            return "-"
        if isinstance(val, float):
            return f"{val:.4f}" if abs(val) <= 1.0 else f"{val:.2f}"
        return str(val)

    def _fmt_delta(val: Any) -> str:
        if val is None:
            return "-"
        sign = "+" if val > 0 else ""
        return f"{sign}{val:.4f}"

    lines = [
        f"# Qwen4 SASH Offline Eval: `{base['label']}` vs `{ft['label']}`",
        "",
        f"- Samples evaluated: `{b_ov['count']}` (base) / `{f_ov['count']}` (ft)",
        f"- SASH dir: `{ft['sash_dir']}`",
        "",
        "## Overall Metrics",
        "",
        f"| Metric | {base['label']} | {ft['label']} | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    metric_rows = (
        ("DSL Valid Rate", "dsl_valid_rate"),
        ("Action Kind Acc", "action_kind_acc"),
        ("Exact Action Acc", "exact_action_acc"),
        ("Key Match Acc", "key_match_acc"),
        ("Click <=100 Rate", "click_within_100_rate"),
        ("Click Mean L2", "click_mean_l2"),
        ("Think Rate", "think_rate"),
        ("Avg Think Chars", "avg_think_chars"),
        ("Repetition Rate", "repetition_rate"),
    )
    for title, key in metric_rows:
        lines.append(
            f"| {title} | {_fmt(b_ov.get(key))} | {_fmt(f_ov.get(key))} | {_fmt_delta(deltas.get(key))} |"
        )

    lines.extend(["", "## By Stage & Genre", ""])
    for section, title in (("by_stage", "By Stage"), ("by_genre", "By Genre")):
        lines.append(f"### {title}")
        lines.append(f"| Bucket | {base['label']} Valid / Exact | {ft['label']} Valid / Exact |")
        lines.append("| --- | ---: | ---: |")
        keys = sorted(set(base["metrics"][section]) | set(ft["metrics"][section]))
        for k in keys:
            bs = base["metrics"][section].get(k, {})
            fs = ft["metrics"][section].get(k, {})
            b_cell = f"{_fmt(bs.get('dsl_valid_rate'))} / {_fmt(bs.get('exact_action_acc'))} (n={bs.get('count', 0)})"
            f_cell = f"{_fmt(fs.get('dsl_valid_rate'))} / {_fmt(fs.get('exact_action_acc'))} (n={fs.get('count', 0)})"
            lines.append(f"| {k} | {b_cell} | {f_cell} |")
        lines.append("")

    t2_gate = report.get("tier2_gate") or {}
    if t2_gate.get("base") or t2_gate.get("ft"):
        lines.extend(
            [
                "## Tier 2 Thinking Wake-Up Gate (`reasoning_effort=medium`)",
                "",
                "| Model | Samples | Think Rate | Avg Think Chars | JSON Valid Rate | Spatial Diag Rate | Gate Passed |",
                "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for gate_item in (t2_gate.get("base"), t2_gate.get("ft")):
            if not gate_item:
                continue
            lines.append(
                f"| `{gate_item['label']}` | {gate_item['count']} | {_fmt(gate_item['think_rate'])} | "
                f"{gate_item['avg_think_chars']:.1f} | {_fmt(gate_item['json_valid_rate'])} | "
                f"{_fmt(gate_item['spatial_diagnosis_rate'])} | {'PASS' if gate_item['gate_passed'] else 'FAIL'} |"
            )
        lines.append("")

    diffs = report.get("qualitative_diffs") or []
    if diffs:
        lines.extend(["## Qualitative Diffs", ""])
        for item in diffs:
            lines.append(
                f"### Sample #{item['index']} (`{item['stage']}` / `{item['genre']}` / `{item['game_id']}`)"
            )
            lines.append(f"- **Gold**: `{str(item['gold']).replace(chr(10), ' ')}`")
            lines.append(f"- **{base['label']}**: `{str(item['base_pred']).replace(chr(10), ' ')}`")
            lines.append(f"- **{ft['label']}**: `{str(item['ft_pred']).replace(chr(10), ' ')}`")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _run_single_subprocess(
    *,
    model_dir: Path,
    sash_dir: Path,
    out_json: Path,
    label: str,
    max_per_stage: int,
    seed: int,
    max_new_tokens: int,
    reasoning_effort: str,
    tiered_val_jsonl: Path | None = None,
    tiered_image_root: Path | None = None,
    min_tier2_think_rate: float = 0.75,
    min_tier2_avg_think_chars: float = 120.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--single-model-dir",
        str(model_dir),
        "--sash-dir",
        str(sash_dir),
        "--out-json",
        str(out_json),
        "--label",
        label,
        "--max-per-stage",
        str(int(max_per_stage)),
        "--seed",
        str(int(seed)),
        "--max-new-tokens",
        str(int(max_new_tokens)),
        "--reasoning-effort",
        str(reasoning_effort),
    ]
    if tiered_val_jsonl is not None:
        cmd.extend(["--tiered-val-jsonl", str(tiered_val_jsonl)])
    if tiered_image_root is not None:
        cmd.extend(["--tiered-image-root", str(tiered_image_root)])
    cmd.extend(
        [
            "--min-tier2-think-rate",
            str(float(min_tier2_think_rate)),
            "--min-tier2-avg-think-chars",
            str(float(min_tier2_avg_think_chars)),
        ]
    )
    if dry_run:
        cmd.append("--dry-run")
    subprocess.run(cmd, check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def compare_models(
    *,
    base_model_dir: Path | None,
    ft_model_dir: Path,
    sash_dir: Path,
    out_json: Path,
    out_md: Path,
    base_label: str = "base_qwen4_fp8",
    ft_label: str = "ft_qwen4_fp8",
    reuse_base_json: Path | None = None,
    save_base_json: Path | None = None,
    max_per_stage: int = 24,
    seed: int = 42,
    max_new_tokens: int = 256,
    reasoning_effort: str = "auto",
    tiered_val_jsonl: Path | None = None,
    tiered_image_root: Path | None = None,
    min_tier2_think_rate: float = 0.75,
    min_tier2_avg_think_chars: float = 120.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Compare Base vs fine-tuned checkpoint in isolated subprocesses so VRAM is freed cleanly."""
    out_json = Path(out_json)
    out_md = Path(out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    base_out_path = Path(save_base_json) if save_base_json else out_json.with_name(f"{out_json.stem}_base.json")
    ft_out_path = out_json.with_name(f"{out_json.stem}_ft.json")

    if reuse_base_json is not None and Path(reuse_base_json).is_file():
        base_res = json.loads(Path(reuse_base_json).read_text(encoding="utf-8"))
    else:
        if base_model_dir is None:
            raise ValueError("base_model_dir is required when reuse_base_json is missing")
        base_out_path.parent.mkdir(parents=True, exist_ok=True)
        base_res = _run_single_subprocess(
            model_dir=Path(base_model_dir),
            sash_dir=Path(sash_dir),
            out_json=base_out_path,
            label=base_label,
            max_per_stage=max_per_stage,
            seed=seed,
            max_new_tokens=max_new_tokens,
            reasoning_effort=reasoning_effort,
            tiered_val_jsonl=tiered_val_jsonl,
            tiered_image_root=tiered_image_root,
            min_tier2_think_rate=min_tier2_think_rate,
            min_tier2_avg_think_chars=min_tier2_avg_think_chars,
            dry_run=dry_run,
        )

    ft_res = _run_single_subprocess(
        model_dir=Path(ft_model_dir),
        sash_dir=Path(sash_dir),
        out_json=ft_out_path,
        label=ft_label,
        max_per_stage=max_per_stage,
        seed=seed,
        max_new_tokens=max_new_tokens,
        reasoning_effort=reasoning_effort,
        tiered_val_jsonl=tiered_val_jsonl,
        tiered_image_root=tiered_image_root,
        min_tier2_think_rate=min_tier2_think_rate,
        min_tier2_avg_think_chars=min_tier2_avg_think_chars,
        dry_run=dry_run,
    )

    report = {
        "dry_run": bool(dry_run),
        "sash_dir": str(sash_dir),
        "base": base_res,
        "ft": ft_res,
        "deltas": _compute_deltas(base_res["metrics"]["overall"], ft_res["metrics"]["overall"]),
        "qualitative_diffs": _select_qualitative_diffs(base_res["records"], ft_res["records"]),
    }
    if base_res.get("tier2_gate") or ft_res.get("tier2_gate"):
        report["tier2_gate"] = {
            "base": base_res.get("tier2_gate"),
            "ft": ft_res.get("tier2_gate"),
        }
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(render_comparison_markdown(report), encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Offline SASH evaluator comparing Base vs FT Qwen4 checkpoints")
    p.add_argument("--sash-dir", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-md", default=None)
    p.add_argument("--single-model-dir", default=None)
    p.add_argument("--label", default="model")
    p.add_argument("--base-model-dir", default=None)
    p.add_argument("--ft-model-dir", default=None)
    p.add_argument("--base-label", default="base_qwen4_fp8")
    p.add_argument("--ft-label", default="ft_qwen4_fp8")
    p.add_argument("--reuse-base-json", default=None)
    p.add_argument("--save-base-json", default=None)
    p.add_argument("--max-per-stage", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument(
        "--reasoning-effort",
        choices=["auto", "off", "low", "medium", "high", "xhigh"],
        default="auto",
    )
    p.add_argument("--tiered-val-jsonl", default=None)
    p.add_argument("--tiered-image-root", default=None)
    p.add_argument("--min-tier2-think-rate", type=float, default=0.75)
    p.add_argument("--min-tier2-avg-think-chars", type=float, default=120.0)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_json = Path(args.out_json)
    tiered_val = Path(args.tiered_val_jsonl) if args.tiered_val_jsonl else None
    tiered_img_root = Path(args.tiered_image_root) if args.tiered_image_root else None

    if args.single_model_dir:
        res = evaluate_single_model(
            model_dir=Path(args.single_model_dir),
            sash_dir=Path(args.sash_dir),
            label=args.label,
            max_per_stage=args.max_per_stage,
            seed=args.seed,
            max_new_tokens=args.max_new_tokens,
            reasoning_effort=args.reasoning_effort,
            tiered_val_jsonl=tiered_val,
            tiered_image_root=tiered_img_root,
            min_tier2_think_rate=args.min_tier2_think_rate,
            min_tier2_avg_think_chars=args.min_tier2_avg_think_chars,
            dry_run=args.dry_run,
        )
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(res["metrics"], ensure_ascii=False, indent=2))
        return 0

    if not args.ft_model_dir:
        raise SystemExit("Either --single-model-dir or --ft-model-dir is required.")
    out_md = Path(args.out_md) if args.out_md else out_json.with_suffix(".md")
    report = compare_models(
        base_model_dir=Path(args.base_model_dir) if args.base_model_dir else None,
        ft_model_dir=Path(args.ft_model_dir),
        sash_dir=Path(args.sash_dir),
        out_json=out_json,
        out_md=out_md,
        base_label=args.base_label,
        ft_label=args.ft_label,
        reuse_base_json=Path(args.reuse_base_json) if args.reuse_base_json else None,
        save_base_json=Path(args.save_base_json) if args.save_base_json else None,
        max_per_stage=args.max_per_stage,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        reasoning_effort=args.reasoning_effort,
        tiered_val_jsonl=tiered_val,
        tiered_image_root=tiered_img_root,
        min_tier2_think_rate=args.min_tier2_think_rate,
        min_tier2_avg_think_chars=args.min_tier2_avg_think_chars,
        dry_run=args.dry_run,
    )
    print(json.dumps({"deltas": report["deltas"], "out_json": str(out_json), "out_md": str(out_md)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
