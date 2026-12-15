#!/usr/bin/env python3
"""Stream rare GUI actions (scroll, hover, drag, type, dialog-close, hotkey) from Aguvis & OS-Atlas into Pure-Atomic JSONLs."""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import random
import re
import struct
import sys
import time
import zipfile
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import httpx
from PIL import Image, ImageDraw

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.exporter.atomic_sft_packer import (  # noqa: E402
    ATOMIC_DOM_SYSTEM_PROMPT,
    compress_concise_think,
    validate_atomic_sft_reply,
)

AGUVIS_STAGE2_REPO = "xlangai/aguvis-stage2"
OSATLAS_REPO = "OS-Copilot/OS-Atlas-data"
DEFAULT_HF_ENDPOINT = "https://huggingface.co"

DEFAULT_SOURCES: tuple[tuple[str, str, str, str], ...] = (
    ("guiact", AGUVIS_STAGE2_REPO, "guiact-web-multi-l2.json", "guiact-web-multi.zip"),
    ("miniwob", AGUVIS_STAGE2_REPO, "miniwob-l2.json", "miniwob.zip"),
    ("guide", AGUVIS_STAGE2_REPO, "guide.json", "guide.zip"),
    ("osatlas_linux", OSATLAS_REPO, "desktop_domain/linux_splited.json", "desktop_domain/linux_images.zip"),
)

_PYAUTOGUI_RE = re.compile(r"(pyautogui\.[a-zA-Z_][a-zA-Z0-9_]*\([\s\S]*?\))")
_DIALOG_POPUP_KW = (
    "close",
    "dismiss",
    "cancel",
    "popup",
    "pop-up",
    "modal",
    "dialog",
    "cookie",
    "accept",
    "decline",
    "reject",
    "window",
    "confirm",
    "dropdown",
    "menu",
    "tooltip",
)
_OSATLAS_RARE_KW = (
    "close",
    "cancel",
    "dismiss",
    "confirm",
    "ok",
    "save",
    "menu",
    "popup",
    "dialog",
    "scroll",
    "dropdown",
    "combo",
    "tab",
    "minimize",
    "maximize",
)
_OSATLAS_TYPE_ROLES = {
    "push-button": "button",
    "button": "button",
    "menu": "menuitem",
    "menu-item": "menuitem",
    "menuitem": "menuitem",
    "combo-box": "combobox",
    "combobox": "combobox",
    "text": "textbox",
    "entry": "textbox",
    "check-box": "checkbox",
    "radio-button": "radio",
    "link": "link",
    "page-tab": "tab",
    "scroll-bar": "scrollbar",
}


class RemoteHttpRangeFile(io.RawIOBase):
    """Seekable HTTP Range reader with 64 KiB block LRU cache for remote HuggingFace ZIP/JSON files."""

    def __init__(
        self,
        url: str,
        size: int,
        client: httpx.Client,
        *,
        block_size: int = 512 * 1024,
        max_cached_blocks: int = 32,
        retries: int = 4,
    ) -> None:
        super().__init__()
        self.url = url
        self.size = int(size)
        self.client = client
        self.block_size = max(4096, int(block_size))
        self.max_cached_blocks = max(8, int(max_cached_blocks))
        self.retries = max(1, int(retries))
        self.pos = 0
        self.total_downloaded = 0
        self._cache: OrderedDict[int, bytes] = OrderedDict()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self.pos + offset
        elif whence == io.SEEK_END:
            target = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self.pos = max(0, min(self.size, int(target)))
        return self.pos

    def _fetch_range(self, start: int, end: int) -> bytes:
        last_exc: Exception | None = None
        for attempt in range(self.retries):
            try:
                resp = self.client.get(self.url, headers={"Range": f"bytes={start}-{end}"})
                resp.raise_for_status()
                data = resp.content
                self.total_downloaded += len(data)
                return data
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt + 1 < self.retries:
                    time.sleep(0.8 * (2**attempt))
        assert last_exc is not None
        raise last_exc

    def _get_block(self, blk_idx: int) -> bytes:
        cached = self._cache.get(blk_idx)
        if cached is not None:
            self._cache.move_to_end(blk_idx)
            return cached
        start = blk_idx * self.block_size
        end = min(self.size - 1, start + self.block_size - 1)
        data = self._fetch_range(start, end)
        self._cache[blk_idx] = data
        while len(self._cache) > self.max_cached_blocks:
            self._cache.popitem(last=False)
        return data

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        n = len(b)
        if self.pos >= self.size or n == 0:
            return 0
        # For large sequential reads (e.g. reading a single PNG entry), fetch directly cleanly.
        if n > self.block_size * 2:
            end = min(self.size - 1, self.pos + n - 1)
            data = self._fetch_range(self.pos, end)
            k = min(n, len(data))
            b[:k] = data[:k]
            self.pos += k
            return k

        written = 0
        while written < n and self.pos < self.size:
            blk_idx = self.pos // self.block_size
            blk_off = self.pos % self.block_size
            blk = self._get_block(blk_idx)
            if blk_off >= len(blk):
                break
            take = min(n - written, len(blk) - blk_off)
            b[written : written + take] = blk[blk_off : blk_off + take]
            written += take
            self.pos += take
        return written


def _fetch_zip_entry_direct(zip_url: str, info: zipfile.ZipInfo, zip_size: int) -> tuple[bytes | None, int]:
    """Read and decompress one ZipInfo entry in 1 HTTP Range call using its Central Directory offset."""
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        return None, 0
    fn_guess = max(32, len(info.filename.encode("utf-8", errors="ignore")))
    start = int(info.header_offset)
    end = min(zip_size - 1, start + 30 + fn_guess + 128 + int(info.compress_size) - 1)
    dl = 0
    last_exc: Exception | None = None
    with httpx.Client(follow_redirects=True, timeout=25.0) as client:
        for attempt in range(3):
            try:
                r = client.get(zip_url, headers={"Range": f"bytes={start}-{end}"})
                r.raise_for_status()
                raw = r.content
                dl += len(raw)
                if len(raw) < 30 or raw[:4] != b"PK\x03\x04":
                    return None, dl
                nlen, exlen = struct.unpack("<HH", raw[26:30])
                data_rel = 30 + nlen + exlen
                need_total = data_rel + int(info.compress_size)
                if len(raw) < need_total:
                    r2 = client.get(zip_url, headers={"Range": f"bytes={start + len(raw)}-{start + need_total - 1}"})
                    r2.raise_for_status()
                    raw += r2.content
                    dl += len(r2.content)
                comp = raw[data_rel : data_rel + int(info.compress_size)]
                if info.compress_type == zipfile.ZIP_DEFLATED:
                    return zlib.decompress(comp, -15), dl
                return comp, dl
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.8 * (2**attempt))
    del last_exc
    return None, dl


def resolve_hf_file_url(
    repo_id: str,
    file_path: str,
    *,
    endpoint: str | None = None,
    token: str | None = None,
    timeout: float = 25.0,
) -> tuple[str, int]:
    ep = (endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_HF_ENDPOINT).rstrip("/")
    rel_url = f"{ep}/datasets/{repo_id}/resolve/main/{file_path.lstrip('/')}"
    headers: dict[str, str] = {"User-Agent": "airi-flywheel"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    last_exc: Exception | None = None
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        for attempt in range(4):
            try:
                head = client.head(rel_url, headers=headers)
                head.raise_for_status()
                total = int(head.headers.get("content-length", "0"))
                if total <= 0:
                    probe = client.get(str(head.url), headers={**headers, "Range": "bytes=0-0"})
                    probe.raise_for_status()
                    cr = probe.headers.get("content-range", "")
                    if "/" in cr:
                        total = int(cr.split("/")[-1])
                return str(head.url), total
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < 3:
                    time.sleep(1.0 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def stream_json_array_items(
    client: httpx.Client,
    url: str,
    total_size: int,
    *,
    max_scan_bytes: int = 12 * 1024 * 1024,
    chunk_bytes: int = 512 * 1024,
) -> Iterable[dict[str, Any]]:
    """Incrementally parse items from a remote top-level JSON array via bounded HTTP Range requests."""
    decoder = json.JSONDecoder()
    buf = ""
    offset = 0
    in_array = False
    limit = min(int(total_size), int(max_scan_bytes)) if max_scan_bytes > 0 else int(total_size)

    while offset < limit:
        end = min(limit - 1, offset + chunk_bytes - 1)
        resp = None
        for attempt in range(4):
            try:
                resp = client.get(url, headers={"Range": f"bytes={offset}-{end}"})
                resp.raise_for_status()
                break
            except Exception:  # noqa: BLE001
                if attempt >= 3:
                    raise
                time.sleep(1.0 * (2**attempt))
        assert resp is not None
        buf += resp.content.decode("utf-8", errors="ignore")
        offset = end + 1

        idx = 0
        n = len(buf)
        while idx < n:
            while idx < n and buf[idx] in " \t\r\n,":
                idx += 1
            if idx >= n:
                break
            if not in_array:
                if buf[idx] == "[":
                    in_array = True
                    idx += 1
                    continue
                return
            if buf[idx] == "]":
                return
            try:
                obj, next_idx = decoder.raw_decode(buf, idx)
            except json.JSONDecodeError:
                break
            if isinstance(obj, dict):
                yield obj
            idx = next_idx
        buf = buf[idx:]


def _norm_coord(val: Any, axis_px: int = 1000) -> int:
    fv = float(val)
    if 0.0 <= fv <= 1.0:
        return max(0, min(1000, int(round(fv * 1000.0))))
    return max(0, min(1000, int(round((fv * 1000.0) / float(max(1, axis_px))))))


def _parse_kwargs_from_ast(call_str: str) -> tuple[str, list[Any], dict[str, Any]] | None:
    try:
        node = ast.parse(call_str.strip(), mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.Call):
        return None
    fn_name = ""
    if isinstance(node.func, ast.Attribute):
        fn_name = node.func.attr
    elif isinstance(node.func, ast.Name):
        fn_name = node.func.id
    args: list[Any] = []
    kwargs: dict[str, Any] = {}
    for a in node.args:
        try:
            args.append(ast.literal_eval(a))
        except Exception:  # noqa: BLE001
            args.append(None)
    for kw in node.keywords:
        if kw.arg:
            try:
                kwargs[kw.arg] = ast.literal_eval(kw.value)
            except Exception:  # noqa: BLE001
                kwargs[kw.arg] = None
    return fn_name, args, kwargs


def _normalize_key_token(raw_key: Any) -> str:
    k = str(raw_key or "").strip().lower()
    mapping = {
        "return": "enter",
        "esc": "escape",
        "page_down": "pagedown",
        "pgdn": "pagedown",
        "page_up": "pageup",
        "pgup": "pageup",
        "ctrl": "control",
    }
    return mapping.get(k, k)


def parse_aguvis_pyautogui_action(
    raw_value: str,
    *,
    instruction: str = "",
    thought: str = "",
    img_w: int = 1000,
    img_h: int = 1000,
) -> tuple[dict[str, Any], str] | None:
    """Parse one Aguvis `pyautogui.*` script into `(AtomicUiAction, rare_op_bucket)`."""
    matches = _PYAUTOGUI_RE.findall(str(raw_value or ""))
    if not matches:
        return None

    # Handle composite drag sequence (mouseDown -> moveTo -> mouseUp or moveTo -> dragTo)
    last_move: tuple[int, int] | None = None
    mouse_down_pt: tuple[int, int] | None = None
    for call in matches:
        parsed = _parse_kwargs_from_ast(call)
        if not parsed:
            continue
        fn, args, kw = parsed
        fn_low = fn.lower()
        if fn_low in ("moveto", "mousedown", "dragto") and len(matches) > 1:
            rx = kw.get("x", args[0] if len(args) > 0 else None)
            ry = kw.get("y", args[1] if len(args) > 1 else None)
            if rx is not None and ry is not None:
                pt = (_norm_coord(rx, img_w), _norm_coord(ry, img_h))
                if fn_low == "mousedown":
                    mouse_down_pt = pt
                elif fn_low == "moveto":
                    last_move = pt
                elif fn_low == "dragto":
                    src = last_move or mouse_down_pt or (500, 500)
                    return {
                        "op": "drag",
                        "fromX": src[0],
                        "fromY": src[1],
                        "toX": pt[0],
                        "toY": pt[1],
                    }, "drag"
        if fn_low == "mouseup" and mouse_down_pt is not None:
            rx = kw.get("x", args[0] if len(args) > 0 else None)
            ry = kw.get("y", args[1] if len(args) > 1 else None)
            dst = (_norm_coord(rx, img_w), _norm_coord(ry, img_h)) if (rx is not None and ry is not None) else last_move
            if dst is not None and dst != mouse_down_pt:
                return {
                    "op": "drag",
                    "fromX": mouse_down_pt[0],
                    "fromY": mouse_down_pt[1],
                    "toX": dst[0],
                    "toY": dst[1],
                }, "drag"

    parsed0 = _parse_kwargs_from_ast(matches[-1])
    if not parsed0:
        return None
    fn, args, kw = parsed0
    fn_low = fn.lower()

    if fn_low == "scroll":
        if "page" in kw and kw["page"] is not None:
            dy = int(round(float(kw["page"]) * 1000.0))
            dy = -dy if dy != 0 else 320
        elif "clicks" in kw and kw["clicks"] is not None:
            dy = -int(round(float(kw["clicks"]) * 100.0))
        elif args and args[0] is not None:
            dy = -int(round(float(args[0]) * 100.0))
        else:
            dy = 320
        dy = max(-1500, min(1500, dy or 320))
        act: dict[str, Any] = {"op": "scroll", "deltaY": dy}
        if "x" in kw and "y" in kw and kw["x"] is not None and kw["y"] is not None:
            act["x"] = _norm_coord(kw["x"], img_w)
            act["y"] = _norm_coord(kw["y"], img_h)
        return act, "scroll"

    if fn_low == "hscroll":
        raw_v = kw.get("clicks", kw.get("page", args[0] if args else 1)) or 1
        dx = max(-1200, min(1200, int(round(float(raw_v) * 200.0)))) or 240
        return {"op": "scroll", "deltaX": dx, "deltaY": 0}, "scroll"

    if fn_low == "moveto":
        rx = kw.get("x", args[0] if len(args) > 0 else None)
        ry = kw.get("y", args[1] if len(args) > 1 else None)
        if rx is None or ry is None:
            return None
        return {"op": "hover", "x": _norm_coord(rx, img_w), "y": _norm_coord(ry, img_h)}, "hover"

    if fn_low in ("dragto", "swipe"):
        rx2 = kw.get("to_x", kw.get("x", args[0] if len(args) > 0 else None))
        ry2 = kw.get("to_y", kw.get("y", args[1] if len(args) > 1 else None))
        rx1 = kw.get("from_x", kw.get("start_x"))
        ry1 = kw.get("from_y", kw.get("start_y"))
        if rx2 is None or ry2 is None:
            return None
        nx2, ny2 = _norm_coord(rx2, img_w), _norm_coord(ry2, img_h)
        nx1 = _norm_coord(rx1, img_w) if rx1 is not None else max(0, min(1000, nx2 - 120))
        ny1 = _norm_coord(ry1, img_h) if ry1 is not None else ny2
        return {"op": "drag", "fromX": nx1, "fromY": ny1, "toX": nx2, "toY": ny2}, "drag"

    if fn_low in ("write", "typewrite"):
        txt = str(kw.get("message") or kw.get("text") or (args[0] if args else "") or "").strip()
        if not txt:
            return None
        return {"op": "type", "text": txt[:160]}, "type"

    if fn_low in ("press", "hotkey"):
        keys_raw = kw.get("keys", args[0] if args else None)
        if isinstance(keys_raw, (list, tuple)) and keys_raw:
            tokens = [_normalize_key_token(k) for k in keys_raw if str(k).strip()]
            key_str = "+".join(tokens) if len(tokens) > 1 else tokens[0]
        elif isinstance(keys_raw, str) and keys_raw.strip():
            key_str = _normalize_key_token(keys_raw)
        else:
            return None
        if not key_str:
            return None
        return {"op": "press_key", "key": key_str}, "press_key"

    if fn_low in ("click", "doubleclick", "rightclick"):
        ctx = f"{instruction} {thought}".lower()
        if not any(kw_tok in ctx for kw_tok in _DIALOG_POPUP_KW):
            return None
        rx = kw.get("x", args[0] if len(args) > 0 else None)
        ry = kw.get("y", args[1] if len(args) > 1 else None)
        if rx is None or ry is None:
            return None
        act_c: dict[str, Any] = {"op": "click", "x": _norm_coord(rx, img_w), "y": _norm_coord(ry, img_h)}
        if fn_low == "doubleclick":
            act_c["doubleClick"] = True
        return act_c, "dialog_click"

    return None


def _save_jpeg_bytes(raw_bytes: bytes, dst_path: Path, *, max_side: int = 1280) -> tuple[int, int] | None:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            img = opened.convert("RGB")
    except Exception:  # noqa: BLE001
        return None
    w, h = img.size
    if w < 16 or h < 16:
        return None
    if max(w, h) > max_side:
        scale = float(max_side) / float(max(w, h))
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst_path, format="JPEG", quality=88)
    return img.size


def _build_atomic_sample(
    *,
    rel_img: str,
    goal: str,
    action_obj: dict[str, Any],
    op_bucket: str,
    rationale: str,
    strategy: str,
    source_tag: str,
    group_key: str,
    step_idx: int,
    vw: int,
    vh: int,
    elements: Sequence[dict[str, Any]] = (),
    active_dialog: bool = False,
    is_tier2: bool = True,
) -> dict[str, Any] | None:
    valid_refs: list[str] | None = None
    elem_map: dict[str, str] | None = None
    elem_lines: list[str] = []
    if elements:
        valid_refs = []
        elem_map = {}
        for el in elements:
            ref = str(el["ref"])
            valid_refs.append(ref)
            elem_map[ref] = str(el["name"])
            flags = ["(in_dialog)"] if el.get("in_dialog") else ["in(main)"]
            elem_lines.append(f'{ref} [{el["role"]}] "{el["name"]}" {" ".join(flags)} @{el["cx"]},{el["cy"]}')

    payload = {
        "mode": "act",
        "action": action_obj,
        "goalStatus": "in_progress",
        "rationale": rationale,
        "memoryNotes": [],
    }
    js = json.dumps(payload, ensure_ascii=False)
    if is_tier2:
        th = compress_concise_think(
            "",
            rationale,
            obs_hint=f"Source={source_tag}, viewport={vw}x{vh}, activeDialog={str(active_dialog).lower()}, target op={action_obj['op']}.",
            strategy_hint=strategy,
            action_summary=f"{action_obj['op']} ({op_bucket})",
        )
        reply = f"<think>{th}</think>\n{js}"
    else:
        reply = js

    vr = validate_atomic_sft_reply(
        reply,
        valid_refs=valid_refs,
        expect_think=is_tier2,
        element_names_by_ref=elem_map,
        strict_json=True,
    )
    if not vr["ok"]:
        return None

    tier_line = (
        "Thinking Mode: ENABLED (Tier 2 deliberation). Reason concisely in <=3 bullets inside <think>...</think> (180..750 chars), then output strict JSON."
        if is_tier2
        else "Fast Mode: Tier 1 direct decision. Output strict JSON directly without <think>."
    )
    elem_block = "\n".join(elem_lines) if elem_lines else "(none — use coords=norm_0_1000)"
    user_text = (
        f"<image>\n\n"
        f"Goal: {goal[:240]}\n\n"
        f"Step {step_idx} | mode=dom | hash={source_tag}-{step_idx:04d} | viewport={vw}x{vh} | "
        f"activeDialog={str(active_dialog).lower()} | hasCanvas=false | coords=norm_0_1000\n\n"
        f"Interactive Elements ({len(elem_lines)} enabled):\n{elem_block}\n\n"
        f"{tier_line}"
    )
    return {
        "messages": [
            {"role": "system", "content": ATOMIC_DOM_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": reply, "loss": True},
        ],
        "images": [rel_img],
        "sash_meta": {
            "stage": "atomic_v4",
            "category": f"{'tier2' if is_tier2 else 'tier1'}_dom",
            "subkind": f"rare_{op_bucket}",
            "source": source_tag,
            "surface": "dom",
            "tier": "tier2_escalated" if is_tier2 else "tier1_direct",
            "genre": "web" if source_tag != "osatlas_linux" else "desktop",
            "game_id": source_tag,
            "step_index": step_idx,
            "op_bucket": op_bucket,
            "valid_refs": valid_refs,
            "element_names_by_ref": elem_map,
            "think_chars": vr["think_chars"],
            "group_key": group_key,
            "split_group": group_key,
        },
    }


def _extract_aguvis_candidate(row: dict[str, Any], source_tag: str) -> dict[str, Any] | None:
    img_name = str(row.get("image") or "").strip()
    convs = row.get("conversations") or []
    if not img_name or not convs:
        return None
    instruction = ""
    thought = ""
    os_reply = ""
    for msg in convs:
        frm = str(msg.get("from") or "").lower()
        val = str(msg.get("value") or "")
        recp = str(msg.get("recipient") or "").lower()
        if frm == "human":
            m_inst = re.search(r"Instruction:\s*([^\n]+)", val)
            instruction = m_inst.group(1).strip() if m_inst else val.replace("<image>", "").strip()
        elif frm == "gpt":
            if recp == "os" or "pyautogui." in val:
                os_reply = val
            else:
                thought = val
    if not os_reply:
        return None
    parsed = parse_aguvis_pyautogui_action(os_reply, instruction=instruction, thought=thought)
    if parsed is None:
        return None
    action_obj, bucket = parsed
    active_dialog = any(tok in f"{instruction} {thought}".lower() for tok in ("modal", "dialog", "popup", "pop-up", "cookie", "window"))
    stem = Path(img_name).name.split("_step_")[0]
    return {
        "source_tag": source_tag,
        "img_key": Path(img_name).name,
        "goal": instruction or f"Execute GUI {action_obj['op']} step.",
        "action_obj": action_obj,
        "op_bucket": bucket,
        "rationale": (thought.splitlines()[0][:140] if thought else f"Dispatch {action_obj['op']} to complete step."),
        "strategy": f"Select rare atomic op '{action_obj['op']}' matching viewport state.",
        "group_key": f"{source_tag}:{stem}",
        "active_dialog": active_dialog,
        "elements": (),
    }


def _extract_osatlas_candidate(row: dict[str, Any]) -> dict[str, Any] | None:
    img_name = str(row.get("img_filename") or "").strip()
    elems_raw = row.get("elements") or []
    if not img_name or len(elems_raw) < 3:
        return None

    picked_el_list: list[dict[str, Any]] = []
    rare_targets: list[tuple[dict[str, Any], str]] = []
    for raw_el in elems_raw[:28]:
        bbox = raw_el.get("bbox")
        instr = re.sub(r"\s+", " ", str(raw_el.get("instruction") or "")).strip()
        dtype = str(raw_el.get("data_type") or "button").strip().lower()
        if not instr or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        if x2 <= x1 or y2 <= y1:
            continue
        cx = _norm_coord((x1 + x2) / 2.0)
        cy = _norm_coord((y1 + y2) / 2.0)
        ref = f"e{len(picked_el_list) + 1}"
        low_ins = instr.lower()
        in_dlg = any(tok in low_ins for tok in ("close", "cancel", "dismiss", "confirm", "dialog", "save", "ok"))
        el_rec = {
            "ref": ref,
            "role": _OSATLAS_TYPE_ROLES.get(dtype, "button"),
            "name": instr[:56],
            "cx": cx,
            "cy": cy,
            "in_dialog": in_dlg,
        }
        picked_el_list.append(el_rec)
        if dtype == "scroll-bar" or "scroll" in low_ins:
            rare_targets.append((el_rec, "scroll"))
        elif dtype in ("menu", "menu-item", "menuitem") or "tooltip" in low_ins or "more options" in low_ins:
            rare_targets.append((el_rec, "hover"))
        elif any(tok in low_ins for tok in _OSATLAS_RARE_KW):
            rare_targets.append((el_rec, "dialog_click"))

    if not rare_targets or len(picked_el_list) < 3:
        return None
    target_el, bucket = rare_targets[0]
    if bucket == "scroll":
        action_obj: dict[str, Any] = {"op": "scroll", "ref": target_el["ref"], "deltaY": 320}
        goal = f"Scroll desktop container via {target_el['name']}"
    elif bucket == "hover":
        action_obj = {"op": "hover", "ref": target_el["ref"]}
        goal = f"Inspect menu/tooltip control '{target_el['name']}'"
    else:
        action_obj = {"op": "click", "ref": target_el["ref"]}
        goal = f"Handle desktop dialog/window action '{target_el['name']}'"

    return {
        "source_tag": "osatlas_linux",
        "img_key": Path(img_name).name,
        "goal": goal,
        "action_obj": action_obj,
        "op_bucket": bucket,
        "rationale": f"{action_obj['op']} {target_el['ref']} '{target_el['name']}'.",
        "strategy": "Identify the exact A11y ref for window/dialog/scroll control cleanly.",
        "group_key": f"osatlas_linux:{Path(img_name).stem}",
        "active_dialog": bucket == "dialog_click",
        "elements": picked_el_list[:20],
    }


def _make_dry_run_candidates() -> list[dict[str, Any]]:
    specs = [
        ("scroll", {"op": "scroll", "deltaY": 360}, "Scroll down product catalog list.", False),
        ("hover", {"op": "hover", "x": 616, "y": 240}, "Hover card tile to preview tooltip.", False),
        ("drag", {"op": "drag", "fromX": 220, "fromY": 480, "toX": 680, "toY": 480}, "Drag slider card into target slot.", False),
        ("type", {"op": "type", "text": "obsidian sword"}, "Type search query into filter box.", False),
        ("press_key", {"op": "press_key", "key": "escape"}, "Press Escape to dismiss blocking popup.", True),
        ("dialog_click", {"op": "click", "x": 740, "y": 620}, "Close cookie popup dialog cleanly.", True),
    ]
    out: list[dict[str, Any]] = []
    for i in range(60):
        bucket, act, goal, dlg = specs[i % len(specs)]
        img = Image.new("RGB", (640, 360), color=(28 + (i * 7) % 120, 42, 68))
        draw = ImageDraw.Draw(img)
        draw.rectangle([120, 80, 520, 280], fill=(90, 140, 210))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        out.append(
            {
                "source_tag": "dry_aguvis" if bucket != "dialog_click" else "dry_osatlas",
                "img_bytes": buf.getvalue(),
                "goal": goal,
                "action_obj": dict(act),
                "op_bucket": bucket,
                "rationale": f"Execute {bucket} step #{i}.",
                "strategy": f"Use rare atomic op {act['op']} on active UI surface.",
                "group_key": f"dry_grp:{i // 2}",
                "active_dialog": dlg,
                "elements": (),
            }
        )
    return out


def _split_zero_overlap(
    samples: list[dict[str, Any]],
    *,
    val_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_grp: dict[str, list[dict[str, Any]]] = {}
    for row in samples:
        gk = str((row.get("sash_meta") or {}).get("group_key") or "")
        by_grp.setdefault(gk, []).append(row)
    groups = sorted(by_grp.keys())
    rng.shuffle(groups)
    target_val = max(1, int(round(len(samples) * float(val_ratio)))) if len(groups) > 1 else 0
    val_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    for gk in groups:
        if len(val_rows) < target_val and len(train_rows) + (len(groups) - len(val_rows)) > 0:
            val_rows.extend(by_grp[gk])
        else:
            train_rows.extend(by_grp[gk])
    if not train_rows and val_rows:
        move = val_rows.pop()
        move_gk = str((move.get("sash_meta") or {}).get("group_key") or "")
        train_rows = [r for r in val_rows if (r.get("sash_meta") or {}).get("group_key") == move_gk] + [move]
        val_rows = [r for r in val_rows if (r.get("sash_meta") or {}).get("group_key") != move_gk]
    return train_rows, val_rows


def prepare_aguvis_rare_ops(
    *,
    out_dir: Path | str,
    train_count: int = 360,
    val_count: int = 48,
    val_ratio: float = 0.12,
    max_scan_mb: int = 10,
    sources: Sequence[str] = ("guiact", "miniwob", "guide", "osatlas_linux"),
    endpoint: str | None = None,
    seed: int = 42,
    dry_run: bool = False,
    candidate_fetcher: Callable[[], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Stream rare GUI operations from HuggingFace Aguvis/OS-Atlas archives via HTTP Range."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total_target = int(train_count) + int(val_count)
    buckets = ("scroll", "hover", "drag", "type", "press_key", "dialog_click")
    per_bucket_cap = max(2, int(round(total_target / 4.2)))

    bytes_downloaded = 0
    selected_cands: list[dict[str, Any]] = []
    bucket_counts: dict[str, int] = {b: 0 for b in buckets}

    if candidate_fetcher is not None:
        raw_cands = candidate_fetcher()
        for c in raw_cands:
            b = str(c["op_bucket"])
            if len(selected_cands) >= total_target:
                break
            if bucket_counts.get(b, 0) >= per_bucket_cap:
                continue
            selected_cands.append(c)
            bucket_counts[b] = bucket_counts.get(b, 0) + 1
    elif dry_run:
        raw_cands = _make_dry_run_candidates()
        for c in raw_cands:
            if len(selected_cands) >= total_target:
                break
            b = str(c["op_bucket"])
            selected_cands.append(c)
            bucket_counts[b] = bucket_counts.get(b, 0) + 1
    else:
        wanted = set(sources)
        source_defs = [s for s in DEFAULT_SOURCES if s[0] in wanted]
        per_source_cap = max(20, int(round(total_target * 1.4 / max(1, len(source_defs)))))
        per_source_max_scan = max(2, int(max_scan_mb)) * 1024 * 1024
        with httpx.Client(follow_redirects=True, timeout=30.0) as client:
            for src_tag, repo_id, json_path, zip_path in source_defs:
                if len(selected_cands) >= total_target:
                    break
                try:
                    print(f"[aguvis-rare] Scanning {src_tag} ({repo_id}/{json_path}) ...", file=sys.stderr, flush=True)
                    json_url, json_size = resolve_hf_file_url(repo_id, json_path, endpoint=endpoint)
                    local_cands: list[dict[str, Any]] = []
                    for row in stream_json_array_items(client, json_url, json_size, max_scan_bytes=per_source_max_scan):
                        cand = (
                            _extract_osatlas_candidate(row)
                            if src_tag == "osatlas_linux"
                            else _extract_aguvis_candidate(row, src_tag)
                        )
                        if cand is None:
                            continue
                        b = cand["op_bucket"]
                        if bucket_counts.get(b, 0) >= per_bucket_cap:
                            continue
                        local_cands.append(cand)
                        if len(local_cands) >= per_source_cap:
                            break
                    print(f"[aguvis-rare] {src_tag}: {len(local_cands)} rare candidates matched", file=sys.stderr, flush=True)
                    if not local_cands:
                        continue

                    zip_url, zip_size = resolve_hf_file_url(repo_id, zip_path, endpoint=endpoint)
                    rf = RemoteHttpRangeFile(zip_url, zip_size, client)
                    kept_src = 0
                    try:
                        with zipfile.ZipFile(rf, "r") as zf:
                            by_base = {Path(info.filename).name: info for info in zf.infolist()}
                    finally:
                        bytes_downloaded += rf.total_downloaded

                    fetch_plan: list[tuple[dict[str, Any], zipfile.ZipInfo]] = []
                    planned_buckets = dict(bucket_counts)
                    planned_total = len(selected_cands)
                    for cand in local_cands:
                        if planned_total >= total_target:
                            break
                        b = cand["op_bucket"]
                        if planned_buckets.get(b, 0) >= per_bucket_cap:
                            continue
                        z_info = by_base.get(cand["img_key"])
                        if z_info is None:
                            continue
                        fetch_plan.append((cand, z_info))
                        planned_buckets[b] = planned_buckets.get(b, 0) + 1
                        planned_total += 1

                    kept_src = 0
                    src_img_dl = 0
                    if fetch_plan:
                        def _dl_one(pair: tuple[dict[str, Any], zipfile.ZipInfo]) -> tuple[dict[str, Any], bytes | None, int]:
                            c_item, z_inf = pair
                            blob, d_bytes = _fetch_zip_entry_direct(zip_url, z_inf, zip_size)
                            return c_item, blob, d_bytes

                        with ThreadPoolExecutor(max_workers=8) as pool:
                            for cand, blob, d_bytes in pool.map(_dl_one, fetch_plan):
                                src_img_dl += d_bytes
                                if not blob or len(selected_cands) >= total_target:
                                    continue
                                b = cand["op_bucket"]
                                if bucket_counts.get(b, 0) >= per_bucket_cap:
                                    continue
                                cand["img_bytes"] = blob
                                selected_cands.append(cand)
                                bucket_counts[b] = bucket_counts.get(b, 0) + 1
                                kept_src += 1
                    bytes_downloaded += src_img_dl
                    print(
                        f"[aguvis-rare] {src_tag}: fetched {kept_src} images ({(rf.total_downloaded + src_img_dl) / 1048576:.2f} MiB downloaded)",
                        file=sys.stderr,
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"[aguvis-rare] WARN {src_tag} skipped due to network/stream error: {exc}", file=sys.stderr, flush=True)

    built_samples: list[dict[str, Any]] = []
    op_counts: dict[str, int] = {}
    for idx, cand in enumerate(selected_cands):
        rel_img = f"rare_ops_images/{cand['source_tag']}/{idx:04d}.jpg"
        dims = _save_jpeg_bytes(cand["img_bytes"], out_dir / rel_img)
        if dims is None:
            continue
        is_tier2 = (idx % 10) >= 4
        sample = _build_atomic_sample(
            rel_img=rel_img,
            goal=cand["goal"],
            action_obj=cand["action_obj"],
            op_bucket=cand["op_bucket"],
            rationale=cand["rationale"],
            strategy=cand["strategy"],
            source_tag=cand["source_tag"],
            group_key=cand["group_key"],
            step_idx=(idx % 8) + 1,
            vw=dims[0],
            vh=dims[1],
            elements=cand.get("elements") or (),
            active_dialog=bool(cand.get("active_dialog")),
            is_tier2=is_tier2,
        )
        if sample is None:
            continue
        built_samples.append(sample)
        op_name = str(cand["action_obj"]["op"])
        op_counts[op_name] = op_counts.get(op_name, 0) + 1

    eff_val_ratio = float(val_count) / float(max(1, len(built_samples))) if int(val_count) > 0 else float(val_ratio)
    train_rows, val_rows = _split_zero_overlap(built_samples, val_ratio=min(0.45, eff_val_ratio), seed=int(seed))
    tg = {str((r.get("sash_meta") or {}).get("group_key") or "") for r in train_rows}
    vg = {str((r.get("sash_meta") or {}).get("group_key") or "") for r in val_rows}
    assert not (tg & vg), f"Aguvis rare-ops train/val overlap: {tg & vg}"

    train_p = out_dir / "aguvis_rare_ops_train.jsonl"
    val_p = out_dir / "aguvis_rare_ops_val.jsonl"
    train_p.write_text(("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n") if train_rows else "", encoding="utf-8")
    val_p.write_text(("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n") if val_rows else "", encoding="utf-8")

    manifest = {
        "out_dir": str(out_dir),
        "dry_run": bool(dry_run),
        "sources": list(sources),
        "total_valid": len(built_samples),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "group_overlap": len(tg & vg),
        "op_counts": op_counts,
        "bucket_counts": bucket_counts,
        "bytes_downloaded_mb": round(bytes_downloaded / (1024**2), 2),
        "train_jsonl": str(train_p),
        "val_jsonl": str(val_p),
    }
    (out_dir / "aguvis_rare_ops_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stream rare GUI ops from Aguvis/OS-Atlas into Pure-Atomic JSONLs")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--train-count", type=int, default=360)
    p.add_argument("--val-count", type=int, default=48)
    p.add_argument("--max-scan-mb", type=int, default=10)
    p.add_argument("--sources", default="guiact,miniwob,guide,osatlas_linux")
    p.add_argument("--endpoint", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    srcs = tuple(s.strip() for s in args.sources.split(",") if s.strip())
    manifest = prepare_aguvis_rare_ops(
        out_dir=args.out_dir,
        train_count=args.train_count,
        val_count=args.val_count,
        max_scan_mb=args.max_scan_mb,
        sources=srcs,
        endpoint=args.endpoint,
        seed=args.seed,
        dry_run=args.dry_run,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
