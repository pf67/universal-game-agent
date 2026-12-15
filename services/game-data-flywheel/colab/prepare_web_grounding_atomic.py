#!/usr/bin/env python3
"""Materialize Multimodal-Mind2Web rows into Pure-Atomic DOM + Concise-Think SFT samples."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from colab.prepare_general_mix import _open_pil_image  # noqa: E402
from flywheel.exporter.atomic_sft_packer import (  # noqa: E402
    ATOMIC_DOM_SYSTEM_PROMPT,
    compress_concise_think,
    validate_atomic_sft_reply,
)

DATASET_REPO = "osunlp/Multimodal-Mind2Web"

_INTERACTIVE_TAGS = frozenset({"button", "a", "input", "select", "textarea", "li", "label", "option", "td", "span"})
_INTERACTIVE_ROLES = frozenset(
    {"button", "link", "tab", "combobox", "textbox", "menuitem", "checkbox", "radio", "option", "heading"}
)
_ROLE_MAP = {
    "a": "link",
    "button": "button",
    "input": "textbox",
    "select": "combobox",
    "textarea": "textbox",
    "option": "option",
    "li": "listitem",
    "td": "cell",
    "label": "label",
    "span": "button",
}
_BAD_NAMES = frozenset({"app", "root", "__next", "main", "container", "wrapper", "body", "html"})


def _parse_json_obj(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            obj = json.loads(raw)
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _parse_bbox_rect(raw: Any) -> tuple[float, float, float, float] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
    elif isinstance(raw, (list, tuple)):
        parts = list(raw)
    else:
        return None
    if len(parts) < 4:
        return None
    try:
        x, y, w, h = (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]))
    except (TypeError, ValueError):
        return None
    if w <= 0.0 or h <= 0.0:
        return None
    return x, y, w, h


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0.0 else 0.0


def _clean_elem_name(raw: Any, max_len: int = 56) -> str:
    txt = re.sub(r"\s+", " ", str(raw or "")).strip().strip('"').strip("'")
    if len(txt) > max_len:
        txt = txt[: max_len - 1].rstrip() + "…"
    return txt


def _extract_label_from_repr(target_repr: str) -> str:
    m = re.match(r"^\s*\[[^\]]+\]\s*(.*?)\s*->", str(target_repr or ""))
    if m:
        return _clean_elem_name(m.group(1))
    return ""


def _candidate_label(cand: dict[str, Any], attrs: dict[str, Any], fallback_repr: str = "") -> str:
    for key in ("aria_label", "placeholder", "title", "alt", "text", "name", "input_value", "value"):
        val = _clean_elem_name(attrs.get(key))
        if val and val.lower() not in _BAD_NAMES and not re.fullmatch(r"[\W_]+", val):
            return val
    if fallback_repr:
        rep_name = _extract_label_from_repr(fallback_repr)
        if rep_name and rep_name.lower() not in _BAD_NAMES:
            return rep_name
    id_val = _clean_elem_name(attrs.get("id"))
    if id_val and id_val.lower() not in _BAD_NAMES:
        return id_val
    tag = str(cand.get("tag") or "control").strip().lower()
    return f"{tag}_control" if fallback_repr else ""


def _candidate_role(cand: dict[str, Any], attrs: dict[str, Any]) -> str:
    role = str(attrs.get("role") or "").strip().lower()
    if role and role in _INTERACTIVE_ROLES:
        return role
    tag = str(cand.get("tag") or "").strip().lower()
    return _ROLE_MAP.get(tag, tag or "button")


def _crop_and_save_viewport(
    img_obj: Any,
    *,
    target_bbox: tuple[float, float, float, float],
    dst_path: Path,
    max_side: int = 1280,
) -> dict[str, Any] | None:
    from PIL import Image  # type: ignore[import-untyped]

    if isinstance(img_obj, dict) and img_obj.get("src") and not img_obj.get("bytes"):
        import urllib.request

        try:
            img_req = urllib.request.Request(str(img_obj["src"]), headers={"User-Agent": "airi-flywheel"})
            with urllib.request.urlopen(img_req, timeout=20) as img_resp:
                img_obj = {"bytes": img_resp.read()}
        except Exception:
            return None

    pil_img = _open_pil_image(img_obj)
    if pil_img is None:
        return None
    img_w, img_h = pil_img.size
    tx, ty, tw, th = target_bbox
    target_cx = tx + tw / 2.0
    target_cy = ty + th / 2.0
    if img_w < 16 or img_h < 16 or tw < 4.0 or th < 4.0:
        return None
    if not (0.0 <= target_cx <= img_w and 0.0 <= target_cy <= img_h):
        return None

    crop_h = min(img_h, max(900, int(img_w * 0.75)))
    crop_top = int(max(0, min(img_h - crop_h, target_cy - crop_h * 0.45)))
    crop_bottom = min(img_h, crop_top + crop_h)
    cropped = pil_img.crop((0, crop_top, img_w, crop_bottom))

    cw, ch = cropped.size
    if max(cw, ch) > max_side:
        scale = float(max_side) / float(max(cw, ch))
        new_w = max(1, int(round(cw * scale)))
        new_h = max(1, int(round(ch * scale)))
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        cropped = cropped.resize((new_w, new_h), resampling)
    else:
        scale = 1.0
        new_w, new_h = cw, ch

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cropped.save(dst_path, format="JPEG", quality=88)
    return {
        "img_w": img_w,
        "img_h": img_h,
        "crop_top": crop_top,
        "crop_bottom": crop_bottom,
        "new_w": new_w,
        "new_h": new_h,
        "scale": float(new_w) / float(img_w),
    }


def normalize_mind2web_row(
    row: dict[str, Any],
    *,
    split: str,
    rel_image_path: str,
    image_out_path: Path,
    seed: int = 42,
    is_tier2: bool = True,
) -> tuple[dict[str, Any], str] | None:
    """Convert one Multimodal-Mind2Web row into a verified pure-atomic DOM sample + normalized op."""
    op_obj = _parse_json_obj(row.get("operation"))
    op_name = str(op_obj.get("op") or op_obj.get("original_op") or "").strip().upper()
    if op_name not in ("CLICK", "TYPE", "SELECT"):
        return None
    op_val = str(op_obj.get("value") or "").strip()
    if op_name in ("TYPE", "SELECT") and not op_val:
        return None

    pos_raw = row.get("pos_candidates") or []
    if not pos_raw:
        return None
    pos0 = _parse_json_obj(pos_raw[0])
    pos_attrs = _parse_json_obj(pos0.get("attributes"))
    target_bbox = _parse_bbox_rect(pos_attrs.get("bounding_box_rect"))
    if target_bbox is None:
        return None

    screenshot_obj = row.get("screenshot")
    if screenshot_obj is None:
        return None
    crop_info = _crop_and_save_viewport(
        screenshot_obj,
        target_bbox=target_bbox,
        dst_path=image_out_path,
    )
    if crop_info is None:
        return None

    scale = crop_info["scale"]
    crop_top = crop_info["crop_top"]
    crop_bottom = crop_info["crop_bottom"]
    img_w = crop_info["img_w"]
    new_w = crop_info["new_w"]
    new_h = crop_info["new_h"]

    def _to_cropped_center(bbox: tuple[float, float, float, float]) -> tuple[int, int]:
        bx, by, bw, bh = bbox
        px = max(0, min(new_w - 1, int(round((bx + bw / 2.0) * scale))))
        py = max(0, min(new_h - 1, int(round((by + bh / 2.0 - crop_top) * scale))))
        nx = max(0, min(1000, int(round((float(px) * 1000.0) / float(max(1, new_w))))))
        ny = max(0, min(1000, int(round((float(py) * 1000.0) / float(max(1, new_h))))))
        return nx, ny

    t_repr = str(row.get("target_action_reprs") or "")
    target_name = _candidate_label(pos0, pos_attrs, fallback_repr=t_repr) or "target_control"
    target_role = _candidate_role(pos0, pos_attrs)
    tcx, tcy = _to_cropped_center(target_bbox)

    items: list[dict[str, Any]] = [
        {
            "is_target": True,
            "role": target_role,
            "name": target_name,
            "cx": tcx,
            "cy": tcy,
            "bbox": target_bbox,
        }
    ]

    picked_bboxes: list[tuple[float, float, float, float]] = [target_bbox]
    for raw_neg in (row.get("neg_candidates") or []):
        if len(items) >= 14:
            break
        neg = _parse_json_obj(raw_neg)
        tag = str(neg.get("tag") or "").strip().lower()
        n_attrs = _parse_json_obj(neg.get("attributes"))
        role = str(n_attrs.get("role") or "").strip().lower()
        if tag not in _INTERACTIVE_TAGS and role not in _INTERACTIVE_ROLES:
            continue
        bbox = _parse_bbox_rect(n_attrs.get("bounding_box_rect"))
        if bbox is None:
            continue
        nx, ny, nw, nh = bbox
        if not (12.0 <= nw <= 900.0 and 12.0 <= nh <= 240.0):
            continue
        ncx_orig, ncy_orig = nx + nw / 2.0, ny + nh / 2.0
        if not (0.0 <= ncx_orig < img_w and crop_top <= ncy_orig < crop_bottom):
            continue
        if any(_bbox_iou(bbox, prev_b) >= 0.5 for prev_b in picked_bboxes):
            continue
        n_name = _candidate_label(neg, n_attrs, fallback_repr="")
        if not n_name:
            continue
        ncx, ncy = _to_cropped_center(bbox)
        picked_bboxes.append(bbox)
        items.append(
            {
                "is_target": False,
                "role": _candidate_role(neg, n_attrs),
                "name": n_name,
                "cx": ncx,
                "cy": ncy,
                "bbox": bbox,
            }
        )

    action_uid = str(row.get("action_uid") or hashlib.sha256(f"{t_repr}:{tcx}:{tcy}".encode("utf-8")).hexdigest()[:12])
    shuffle_seed = int(hashlib.sha256(f"{seed}:{split}:{action_uid}".encode("utf-8")).hexdigest()[:12], 16)
    rng = random.Random(shuffle_seed)
    rng.shuffle(items)

    target_ref = ""
    valid_refs: list[str] = []
    names_by_ref: dict[str, str] = {}
    elem_lines: list[str] = []
    for idx_el, el in enumerate(items, start=1):
        ref = f"e{idx_el}"
        valid_refs.append(ref)
        names_by_ref[ref] = el["name"]
        elem_lines.append(f'{ref} [{el["role"]}] "{el["name"]}" @{el["cx"]},{el["cy"]}')
        if el["is_target"]:
            target_ref = ref

    if not target_ref:
        return None

    if op_name == "CLICK":
        action_obj: dict[str, Any] = {"op": "click", "ref": target_ref}
        rat = f"Click {target_ref} '{target_name}' to advance web task."
    elif op_name == "TYPE":
        action_obj = {"op": "type", "ref": target_ref, "text": op_val}
        rat = f"Type '{op_val[:32]}' into {target_ref} '{target_name}'."
    else:
        action_obj = {"op": "select", "ref": target_ref, "value": op_val}
        rat = f"Select '{op_val[:32]}' in {target_ref} '{target_name}'."

    website = str(row.get("website") or "web_app").strip()
    domain = str(row.get("domain") or "Web").strip()
    goal = re.sub(r"\s+", " ", str(row.get("confirmed_task") or f"Complete action on {website}")).strip()[:220]
    t_idx = int(row.get("target_action_index") or 0)
    action_reprs = [str(x).strip() for x in (row.get("action_reprs") or [])[: max(0, t_idx)] if str(x).strip()][-4:]
    recent_block = "\n".join(f"- {r}" for r in action_reprs) if action_reprs else "- (start of task viewport)"

    payload = {
        "mode": "act",
        "action": action_obj,
        "goalStatus": "in_progress",
        "rationale": rat,
        "memoryNotes": [],
    }
    json_str = json.dumps(payload, ensure_ascii=False)
    if is_tier2:
        th = compress_concise_think(
            "",
            rat,
            obs_hint=f"Webpage={website} ({domain}), viewport={new_w}x{new_h}, target {target_ref} '{target_name}' at @{tcx},{tcy}.",
            strategy_hint=f"Match goal '{goal[:90]}' using atomic {action_obj['op']} on {target_ref}.",
            action_summary=f"{action_obj['op']} {target_ref} '{target_name}'",
        )
        reply = f"<think>{th}</think>\n{json_str}"
    else:
        reply = json_str

    vr = validate_atomic_sft_reply(
        reply,
        valid_refs=valid_refs,
        expect_think=is_tier2,
        element_names_by_ref=names_by_ref,
        strict_json=True,
    )
    if not vr["ok"]:
        return None

    tier_line = (
        "Thinking Mode: ENABLED (Tier 2 deliberation). Reason concisely in <=3 bullets inside <think>...</think> (180..750 chars), then output strict JSON."
        if is_tier2
        else "Fast Mode: Tier 1 direct decision. Output strict JSON directly without <think>."
    )
    user_text = (
        f"<image>\n\n"
        f"Goal: {goal}\n\n"
        f"Step {t_idx + 1} | mode=dom | hash=m2w-{action_uid[:8]} | viewport={new_w}x{new_h} | activeDialog=false | hasCanvas=false | coords=norm_0_1000\n\n"
        f"Recent Actions:\n{recent_block}\n\n"
        f"Interactive Elements ({len(elem_lines)} enabled):\n"
        + "\n".join(elem_lines)
        + f"\n\n{tier_line}"
    )

    clean_site = re.sub(r"[^a-zA-Z0-9_.-]+", "_", website).strip("_") or "web"
    cat = "tier2_dom" if is_tier2 else "tier1_dom"
    grp = f"mind2web:{clean_site}"
    sample = {
        "messages": [
            {"role": "system", "content": ATOMIC_DOM_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": reply, "loss": True},
        ],
        "images": [rel_image_path],
        "sash_meta": {
            "stage": "atomic_v4",
            "category": cat,
            "source": "mind2web",
            "surface": "dom",
            "tier": "tier2_escalated" if is_tier2 else "tier1_direct",
            "genre": domain.lower(),
            "game_id": f"web_{clean_site}",
            "run_id": f"m2w_{clean_site}_{action_uid[:8]}",
            "scenario_id": domain.lower(),
            "step_index": t_idx + 1,
            "valid_refs": valid_refs,
            "element_names_by_ref": names_by_ref,
            "think_chars": vr["think_chars"],
            "group_key": grp,
            "split_group": grp,
        },
    }
    return sample, op_name


def _hf_rows_http_fallback(split: str, max_scan: int) -> Iterable[dict[str, Any]]:
    import urllib.error
    import urllib.parse
    import urllib.request

    offset = 0
    yielded = 0
    token = os.environ.get("HF_TOKEN") or None
    headers = {"User-Agent": "airi-flywheel"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    while yielded < max_scan:
        page_len = min(50, max_scan - yielded)
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset={urllib.parse.quote(DATASET_REPO)}"
            f"&config=default&split={urllib.parse.quote(split)}"
            f"&offset={offset}&length={page_len}"
        )
        req = urllib.request.Request(url, headers=headers)
        payload = None
        end_of_split = False
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 422:
                    end_of_split = True
                    break
                if attempt >= 2:
                    raise
                time.sleep(2 * (attempt + 1))
            except Exception:
                if attempt >= 2:
                    raise
                time.sleep(2 * (attempt + 1))
        if end_of_split:
            return
        rows = (payload or {}).get("rows") or []
        if not rows:
            return
        for item in rows:
            row = dict(item.get("row") or {})
            yielded += 1
            yield row
            if yielded >= max_scan:
                return
        offset += len(rows)


def _default_mind2web_stream(split: str, max_scan: int) -> Iterable[dict[str, Any]]:
    try:
        from datasets import load_dataset  # type: ignore[import-untyped]
    except ImportError:
        yield from _hf_rows_http_fallback(split, max_scan)
        return

    token = os.environ.get("HF_TOKEN") or None
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            try:
                ds = load_dataset(DATASET_REPO, "default", split=split, streaming=True, token=token)
            except TypeError:
                ds = load_dataset(DATASET_REPO, split=split, streaming=True, token=token)
            for idx, item in enumerate(ds):
                if idx >= max_scan:
                    return
                yield dict(item)
            return
        except Exception as exc:  # pragma: no cover - network retries
            last_exc = exc
            if attempt < 2:
                time.sleep(2 ** (attempt + 1))
    if last_exc is not None:
        raise last_exc


def _make_dry_run_rows(split: str, count: int) -> list[dict[str, Any]]:
    from PIL import Image, ImageDraw  # type: ignore[import-untyped]

    ops = ("CLICK", "TYPE", "SELECT")
    rows: list[dict[str, Any]] = []
    for i in range(max(count * 2, 12)):
        op_name = ops[i % len(ops)]
        w, h = 1280, 2200
        img = Image.new("RGB", (w, h), color=(240, 244, 248))
        draw = ImageDraw.Draw(img)
        ty = 1200 + (i % 4) * 80
        draw.rectangle([240, ty, 480, ty + 44], fill=(40, 120, 220))
        draw.rectangle([540, ty, 740, ty + 44], fill=(200, 200, 200))
        pos = {
            "tag": "input" if op_name == "TYPE" else ("select" if op_name == "SELECT" else "button"),
            "attributes": json.dumps(
                {
                    "backend_node_id": f"{100 + i}",
                    "bounding_box_rect": f"240,{ty},240,44",
                    "aria_label": f"DryRun_{op_name}_{i}",
                }
            ),
        }
        neg_good = {
            "tag": "button",
            "attributes": json.dumps(
                {
                    "backend_node_id": f"{500 + i}",
                    "bounding_box_rect": f"540,{ty},200,44",
                    "aria_label": f"Cancel_{i}",
                }
            ),
        }
        neg_wrap = {
            "tag": "div",
            "attributes": json.dumps(
                {
                    "backend_node_id": "1",
                    "bounding_box_rect": f"0,0,{w},{h}",
                    "id": "app",
                }
            ),
        }
        rows.append(
            {
                "action_uid": f"dry-{split}-{i:04d}",
                "website": f"demo_site_{i % 5}",
                "domain": "Utility",
                "confirmed_task": f"Perform {op_name} task #{i} cleanly.",
                "operation": json.dumps({"op": op_name, "value": "hello" if op_name == "TYPE" else ("PC" if op_name == "SELECT" else "")}),
                "pos_candidates": [json.dumps(pos)],
                "neg_candidates": [json.dumps(neg_wrap), json.dumps(neg_good)],
                "action_reprs": ["[button] Open Form -> CLICK", f"[{pos['tag']}] DryRun_{op_name}_{i} -> {op_name}"],
                "target_action_index": 1,
                "screenshot": img,
            }
        )
    return rows


def _prefetch_remote_screenshots(batch: list[dict[str, Any]], max_workers: int = 8) -> None:
    """Download remote screenshot URLs in parallel when running via HTTP fallback."""
    import urllib.request

    to_fetch: list[tuple[int, str]] = []
    for i, row in enumerate(batch):
        sc = row.get("screenshot")
        if isinstance(sc, dict) and sc.get("src") and not sc.get("bytes"):
            to_fetch.append((i, str(sc["src"])))
    if not to_fetch:
        return

    def _dl(item: tuple[int, str]) -> tuple[int, bytes | None]:
        idx_item, src_url = item
        for attempt in range(2):
            try:
                req = urllib.request.Request(src_url, headers={"User-Agent": "airi-flywheel"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    return idx_item, resp.read()
            except Exception:
                if attempt == 0:
                    time.sleep(1.0)
        return idx_item, None

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for idx_item, blob in pool.map(_dl, to_fetch):
            batch[idx_item]["screenshot"] = {"bytes": blob} if blob else None


def _compute_op_caps(
    target_count: int,
    op_ratios: dict[str, float] | None,
    enforce_op_mix: bool,
) -> tuple[int, int, int, float, float, float]:
    ratios = op_ratios or {"CLICK": 0.40, "TYPE": 0.30, "SELECT": 0.30}
    cr = max(0.01, float(ratios.get("CLICK", 0.40)))
    tr = max(0.01, float(ratios.get("TYPE", 0.30)))
    sr = max(0.01, float(ratios.get("SELECT", 0.30)))
    if not enforce_op_mix:
        return target_count, target_count, target_count, cr, tr, sr
    if target_count <= 3:
        return 1, 1, 1, cr, tr, sr
    total_r = cr + tr + sr
    click_cap = max(1, int(round(target_count * (cr / total_r))))
    type_cap = max(1, int(round(target_count * (tr / total_r))))
    select_cap = max(1, target_count - click_cap - type_cap)
    if click_cap + type_cap + select_cap > target_count and click_cap > 1:
        click_cap = max(1, target_count - type_cap - select_cap)
    return click_cap, type_cap, select_cap, cr, tr, sr


def _collect_split_samples(
    *,
    split: str,
    target_count: int,
    max_per_website: int,
    out_dir: Path,
    seed: int,
    row_stream: Iterable[dict[str, Any]],
    enforce_op_mix: bool,
    op_ratios: dict[str, float] | None = None,
    strict_op_quota: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if target_count <= 0:
        return [], {"CLICK": 0, "TYPE": 0, "SELECT": 0}

    click_cap, type_cap, select_cap, cr, tr, sr = _compute_op_caps(target_count, op_ratios, enforce_op_mix)

    chosen: list[tuple[dict[str, Any], str]] = []
    backup_clicks: list[dict[str, Any]] = []
    op_counts = {"CLICK": 0, "TYPE": 0, "SELECT": 0}
    site_counts: dict[str, int] = {}
    seq_idx = 0
    candidate_batch: list[tuple[dict[str, Any], str, str, bool]] = []

    def _flush_batch() -> bool:
        nonlocal seq_idx
        if not candidate_batch:
            return False
        _prefetch_remote_screenshots([item[0] for item in candidate_batch], max_workers=8)
        for cand_row, cand_site, cand_op, _ in candidate_batch:
            still_need = (
                (cand_op == "TYPE" and op_counts["TYPE"] < type_cap)
                or (cand_op == "SELECT" and op_counts["SELECT"] < select_cap)
                or (cand_op == "CLICK" and op_counts["CLICK"] < click_cap)
            )
            max_backup = 0 if strict_op_quota else max(0, target_count - click_cap)
            still_buf = (
                enforce_op_mix
                and not strict_op_quota
                and cand_op == "CLICK"
                and len(chosen) < target_count
                and len(backup_clicks) < max_backup
            )
            if not still_need and not still_buf:
                continue
            if site_counts.get(cand_site, 0) >= max_per_website and cand_op == "CLICK":
                continue
            is_tier2 = (seq_idx % 20) >= 8
            action_uid = str(cand_row.get("action_uid") or f"{split}_{seq_idx}")
            clean_uid = re.sub(r"[^a-zA-Z0-9_-]+", "_", action_uid)[:24]
            rel_img = f"web_grounding_images/{split}/{seq_idx:04d}_{clean_uid}.jpg"
            res = normalize_mind2web_row(
                cand_row,
                split=split,
                rel_image_path=rel_img,
                image_out_path=out_dir / rel_img,
                seed=seed,
                is_tier2=is_tier2,
            )
            if res is None:
                continue
            sample, norm_op = res
            seq_idx += 1
            site_counts[cand_site] = site_counts.get(cand_site, 0) + 1
            if still_need:
                chosen.append((sample, norm_op))
                op_counts[norm_op] += 1
            elif norm_op == "CLICK":
                backup_clicks.append(sample)
        candidate_batch.clear()
        return (
            (not enforce_op_mix and len(chosen) >= target_count)
            or (
                len(chosen) >= target_count
                and op_counts["TYPE"] >= type_cap
                and op_counts["SELECT"] >= select_cap
            )
        )

    for row in row_stream:
        op_obj = _parse_json_obj(row.get("operation"))
        op_name = str(op_obj.get("op") or op_obj.get("original_op") or "").strip().upper()
        if op_name not in op_counts:
            continue

        website = str(row.get("website") or "web_app").strip()
        if site_counts.get(website, 0) >= max_per_website and op_name == "CLICK":
            continue

        need_op = (
            (op_name == "TYPE" and op_counts["TYPE"] < type_cap)
            or (op_name == "SELECT" and op_counts["SELECT"] < select_cap)
            or (op_name == "CLICK" and op_counts["CLICK"] < click_cap)
        )
        max_backup = 0 if strict_op_quota else max(0, target_count - click_cap)
        can_buffer_click = (
            enforce_op_mix
            and not strict_op_quota
            and op_name == "CLICK"
            and len(chosen) < target_count
            and len(backup_clicks) < max_backup
        )
        if not need_op and not can_buffer_click:
            if (not enforce_op_mix and len(chosen) >= target_count) or (
                len(chosen) >= target_count
                and op_counts["TYPE"] >= type_cap
                and op_counts["SELECT"] >= select_cap
            ):
                break
            continue

        candidate_batch.append((dict(row), website, op_name, need_op))
        if len(candidate_batch) >= 20:
            if _flush_batch():
                break

    if candidate_batch:
        _flush_batch()

    if enforce_op_mix and strict_op_quota and target_count >= 10:
        rare_total = op_counts["TYPE"] + op_counts["SELECT"]
        if rare_total > 0:
            max_click_allowed = max(1, int(round(rare_total * (cr / max(0.01, tr + sr)))))
            if op_counts["CLICK"] > max_click_allowed:
                kept_chosen: list[tuple[dict[str, Any], str]] = []
                clicks_kept = 0
                for samp, op in chosen:
                    if op == "CLICK":
                        if clicks_kept >= max_click_allowed:
                            continue
                        clicks_kept += 1
                    kept_chosen.append((samp, op))
                chosen = kept_chosen
                op_counts["CLICK"] = clicks_kept

    samples = [s for s, _ in chosen]
    if not strict_op_quota:
        for b_samp in backup_clicks:
            if len(samples) >= target_count:
                break
            samples.append(b_samp)
            op_counts["CLICK"] += 1

    return samples[:target_count], op_counts


def prepare_web_grounding_atomic(
    *,
    out_dir: Path | str,
    train_count: int = 320,
    val_count: int = 24,
    max_per_website: int = 12,
    seed: int = 42,
    dry_run: bool = False,
    op_ratios: dict[str, float] | None = None,
    strict_op_quota: bool = True,
    max_scan: int = 0,
    row_fetcher: Callable[[str, int], Iterable[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Stream Multimodal-Mind2Web train + unseen-website val into Pure-Atomic JSONLs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_ratios = op_ratios or {"CLICK": 0.40, "TYPE": 0.30, "SELECT": 0.30}

    def _get_stream(split: str, count: int) -> Iterable[dict[str, Any]]:
        scan_cap = int(max_scan) if int(max_scan) > 0 else max(count * 25, 9000)
        if row_fetcher is not None:
            return row_fetcher(split, scan_cap)
        if dry_run:
            return _make_dry_run_rows(split, max(count, 6))
        return _default_mind2web_stream(split, scan_cap)

    train_samples, train_ops = _collect_split_samples(
        split="train",
        target_count=int(train_count),
        max_per_website=max(1, int(max_per_website)),
        out_dir=out_dir,
        seed=int(seed),
        row_stream=_get_stream("train", int(train_count)),
        enforce_op_mix=True,
        op_ratios=resolved_ratios,
        strict_op_quota=bool(strict_op_quota),
    )
    val_samples, val_ops = _collect_split_samples(
        split="test_website",
        target_count=int(val_count),
        max_per_website=min(6, max(1, int(max_per_website))),
        out_dir=out_dir,
        seed=int(seed) + 17,
        row_stream=_get_stream("test_website", int(val_count)),
        enforce_op_mix=True,
        op_ratios=resolved_ratios,
        strict_op_quota=bool(strict_op_quota),
    )

    train_jsonl = out_dir / "web_grounding_atomic_train.jsonl"
    val_jsonl = out_dir / "web_grounding_atomic_val.jsonl"
    train_jsonl.write_text(
        ("\n".join(json.dumps(r, ensure_ascii=False) for r in train_samples) + "\n") if train_samples else "",
        encoding="utf-8",
    )
    val_jsonl.write_text(
        ("\n".join(json.dumps(r, ensure_ascii=False) for r in val_samples) + "\n") if val_samples else "",
        encoding="utf-8",
    )

    manifest = {
        "dataset_repo": DATASET_REPO,
        "dry_run": bool(dry_run),
        "strict_op_quota": bool(strict_op_quota),
        "op_ratios": resolved_ratios,
        "out_dir": str(out_dir),
        "train_jsonl": str(train_jsonl),
        "val_jsonl": str(val_jsonl),
        "train_count": len(train_samples),
        "val_count": len(val_samples),
        "train_ops": train_ops,
        "val_ops": val_ops,
    }
    manifest_path = out_dir / "web_grounding_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Prepare Multimodal-Mind2Web pure-atomic DOM SFT samples")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--train-count", type=int, default=320)
    p.add_argument("--val-count", type=int, default=24)
    p.add_argument("--max-per-website", type=int, default=12)
    p.add_argument("--click-ratio", type=float, default=0.40)
    p.add_argument("--type-ratio", type=float, default=0.30)
    p.add_argument("--select-ratio", type=float, default=0.30)
    p.add_argument("--max-scan", type=int, default=0)
    p.add_argument("--no-strict-op-quota", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = prepare_web_grounding_atomic(
        out_dir=args.out_dir,
        train_count=args.train_count,
        val_count=args.val_count,
        max_per_website=args.max_per_website,
        seed=args.seed,
        dry_run=args.dry_run,
        op_ratios={"CLICK": args.click_ratio, "TYPE": args.type_ratio, "SELECT": args.select_ratio},
        strict_op_quota=not args.no_strict_op_quota,
        max_scan=args.max_scan,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
