"""Channel 1: Selective streaming TAR harvester for LumineResearch/Lumine2-data.

Supports two retrieval modes:
1. `remote-range` (default): Reads uncompressed TAR headers and targeted JSONL/MP4
   byte ranges directly over HTTP Range requests without downloading full 10-16 GiB shards.
2. `full-tar`: Resumable multi-threaded HTTP Range download (bypassing hf_xet stalls)
   followed by local TAR extraction and immediate TAR deletion.
"""

from __future__ import annotations

import concurrent.futures
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import av
import httpx
import numpy as np

from flywheel.action_dsl import (
    format_click_action,
    format_drag_action,
    format_hover_action,
    format_key_action,
    format_keys_action,
    format_wheel_action,
    normalize_point,
    validate_action_dsl,
    vk_to_canonical_key,
)
from flywheel.config import FlywheelConfig, get_secret, load_lumine2_catalog
from flywheel.db import FlywheelDB
from flywheel.image_utils import compute_screen_diff, resize_and_save_jpeg

# Disable hf_xet by default because Xet CAS connections stall at 0% on some Windows VPNs.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

DATASET_REPO = "LumineResearch/Lumine2-data"
DEFAULT_HF_ENDPOINT = "https://huggingface.co"
DEFAULT_MAX_SHARDS_PER_GAME = 1
DEFAULT_MAX_EVENTS_PER_EPISODE = 100
DEFAULT_MAX_EPISODES_PER_SHARD = 2
DEFAULT_RARE_OP_CATEGORIES = ("scroll", "drag", "hover", "cancel_exit")


@dataclass(frozen=True)
class SemanticEvent:
    """Normalized high-level action event mapped to a time window."""

    t_start_ms: int
    t_end_ms: int
    action_dsl: str
    tags: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class RemoteTarMember:
    """Metadata and byte offset for one file member inside a remote uncompressed TAR."""

    name: str
    size: int
    data_offset: int


def _log_progress(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _merge_key_intervals(
    intervals: list[tuple[str, float, float]],
) -> list[SemanticEvent]:
    """Convert raw (key, start_ms, end_ms) intervals into single keys or overlapping chords."""
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda item: (item[1], item[2], item[0]))
    groups: list[list[tuple[str, float, float]]] = []
    for item in ordered:
        k, s, e = item
        placed = False
        for grp in reversed(groups):
            g_start = min(x[1] for x in grp)
            g_end = max(x[2] for x in grp)
            overlap = min(e, g_end) - max(s, g_start)
            min_len = max(1.0, min(e - s, g_end - g_start))
            if overlap >= 50.0 and (abs(s - g_start) <= 120.0 or overlap / min_len >= 0.5):
                grp.append(item)
                placed = True
                break
            if s > g_end + 150.0:
                break
        if not placed:
            groups.append([item])

    events: list[SemanticEvent] = []
    for grp in groups:
        keys = sorted({x[0] for x in grp})
        t_start = min(x[1] for x in grp)
        t_end = max(x[2] for x in grp)
        dur = max(50, int(round(t_end - t_start)))
        if len(keys) == 1:
            dsl = format_key_action(keys[0], hold_ms=dur if dur >= 180 else 0)
        else:
            dsl = format_keys_action(keys, duration_ms=max(150, dur))
        events.append(
            SemanticEvent(
                t_start_ms=int(round(t_start)),
                t_end_ms=int(round(t_end)),
                action_dsl=dsl,
                tags=("keyboard",),
            )
        )
    return events


def parse_lumine2_events(
    macro_lines: list[str] | Any,
    abs_mouse_lines: list[str] | Any,
    *,
    screen_w: int = 1920,
    screen_h: int = 1080,
    detect_hover_candidates: bool = False,
) -> list[SemanticEvent]:
    """Parse Lumine2-data macroEvents + mouseMoveToMacroEvents JSONL into SemanticEvents."""
    raw_events: list[dict[str, Any]] = []
    for stream in (macro_lines, abs_mouse_lines):
        for raw_line in stream:
            line = raw_line.strip() if isinstance(raw_line, str) else ""
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "type" in obj and "time" in obj:
                raw_events.append(obj)

    if not raw_events:
        return []

    raw_events.sort(key=lambda r: float(r.get("time", 0.0)))
    last_time = float(raw_events[-1]["time"])

    cur_x = float(screen_w) / 2.0
    cur_y = float(screen_h) / 2.0

    active_keys: dict[str, float] = {}
    key_intervals: list[tuple[str, float, float]] = []

    btn_map = {"Left": "left", "Right": "right", "Middle": "middle"}
    active_mouse: dict[str, tuple[float, float, float]] = {}

    semantic: list[SemanticEvent] = []
    wheel_buf: tuple[float, float, int] | None = None

    hover_anchor_x = cur_x
    hover_anchor_y = cur_y
    hover_anchor_t: float | None = None
    hover_moved_from_anchor = False

    def maybe_flush_hover(t_now: float) -> None:
        nonlocal hover_anchor_t, hover_moved_from_anchor
        if (
            detect_hover_candidates
            and hover_anchor_t is not None
            and hover_moved_from_anchor
            and not active_keys
            and not active_mouse
        ):
            dwell = t_now - hover_anchor_t
            if 450.0 <= dwell <= 3500.0:
                nx, ny = normalize_point(hover_anchor_x, hover_anchor_y, screen_w, screen_h)
                semantic.append(
                    SemanticEvent(
                        t_start_ms=int(round(hover_anchor_t)),
                        t_end_ms=int(round(min(hover_anchor_t + 550.0, t_now))),
                        action_dsl=format_hover_action(nx, ny),
                        tags=("mouse", "hover", "rare_op"),
                    )
                )
        hover_anchor_t = None
        hover_moved_from_anchor = False

    def flush_wheel() -> None:
        nonlocal wheel_buf
        if wheel_buf is None:
            return
        w_start, w_last, total_delta = wheel_buf
        wheel_buf = None
        if total_delta == 0:
            return
        steps = round(total_delta / 120.0)
        if steps == 0:
            steps = 1 if total_delta > 0 else -1
        semantic.append(
            SemanticEvent(
                t_start_ms=int(round(w_start)),
                t_end_ms=int(round(w_last)),
                action_dsl=format_wheel_action(steps),
                tags=("mouse", "wheel"),
            )
        )

    for ev in raw_events:
        etype = int(ev.get("type", -1))
        t_ms = float(ev.get("time", 0.0))

        if etype == 2:
            cur_x = max(0.0, min(float(screen_w), float(ev.get("mouseX", cur_x))))
            cur_y = max(0.0, min(float(screen_h), float(ev.get("mouseY", cur_y))))
        elif etype == 3:
            cur_x = max(0.0, min(float(screen_w), cur_x + float(ev.get("mouseX", 0.0))))
            cur_y = max(0.0, min(float(screen_h), cur_y + float(ev.get("mouseY", 0.0))))

        if etype in (2, 3):
            if detect_hover_candidates:
                if active_keys or active_mouse:
                    hover_anchor_t = None
                else:
                    dist_h = math.hypot(cur_x - hover_anchor_x, cur_y - hover_anchor_y)
                    if hover_anchor_t is None:
                        if dist_h >= 25.0:
                            hover_anchor_x, hover_anchor_y, hover_anchor_t, hover_moved_from_anchor = (
                                cur_x,
                                cur_y,
                                t_ms,
                                True,
                            )
                    elif dist_h > 12.0:
                        maybe_flush_hover(t_ms)
                        hover_anchor_x, hover_anchor_y, hover_anchor_t, hover_moved_from_anchor = (
                            cur_x,
                            cur_y,
                            t_ms,
                            True,
                        )
        elif etype == 0:
            hover_anchor_t = None
            key = vk_to_canonical_key(int(ev.get("keyCode", -1)))
            if key and key not in active_keys:
                active_keys[key] = t_ms
        elif etype == 1:
            hover_anchor_t = None
            key = vk_to_canonical_key(int(ev.get("keyCode", -1)))
            if key and key in active_keys:
                t_down = active_keys.pop(key)
                t_up = max(t_down + 30.0, t_ms)
                key_intervals.append((key, t_down, t_up))
        elif etype == 4:
            hover_anchor_t = None
            flush_wheel()
            btn = btn_map.get(str(ev.get("mouseButton", "Left")))
            if btn and btn not in active_mouse:
                active_mouse[btn] = (t_ms, cur_x, cur_y)
        elif etype == 5:
            hover_anchor_t = None
            btn = btn_map.get(str(ev.get("mouseButton", "Left")))
            if btn and btn in active_mouse:
                t_down, x1, y1 = active_mouse.pop(btn)
                x2, y2 = cur_x, cur_y
                dist = math.hypot(x2 - x1, y2 - y1)
                dur = max(30.0, t_ms - t_down)
                nx1, ny1 = normalize_point(x1, y1, screen_w, screen_h)
                nx2, ny2 = normalize_point(x2, y2, screen_w, screen_h)
                if dist >= 15.0:
                    dsl = format_drag_action(nx1, ny1, nx2, ny2)
                    tags = ("mouse", "drag")
                else:
                    dsl = format_click_action(nx1, ny1, button=btn)
                    tags = ("mouse", btn)
                semantic.append(
                    SemanticEvent(
                        t_start_ms=int(round(t_down)),
                        t_end_ms=int(round(t_down + dur)),
                        action_dsl=dsl,
                        tags=tags,
                    )
                )
        elif etype == 6:
            hover_anchor_t = None
            delta = int(ev.get("mouseY", 0))
            if delta == 0:
                continue
            if wheel_buf is not None:
                w_start, w_last, total_delta = wheel_buf
                same_sign = (total_delta > 0 and delta > 0) or (total_delta < 0 and delta < 0)
                if same_sign and (t_ms - w_last) <= 300.0:
                    wheel_buf = (w_start, t_ms, total_delta + delta)
                    continue
                flush_wheel()
            wheel_buf = (t_ms, t_ms, delta)

    maybe_flush_hover(last_time)
    flush_wheel()

    for key, t_down in list(active_keys.items()):
        key_intervals.append((key, t_down, max(t_down + 100.0, last_time)))
    for btn, (t_down, x1, y1) in list(active_mouse.items()):
        nx, ny = normalize_point(x1, y1, screen_w, screen_h)
        semantic.append(
            SemanticEvent(
                t_start_ms=int(round(t_down)),
                t_end_ms=int(round(max(t_down + 100.0, last_time))),
                action_dsl=format_click_action(nx, ny, button=btn),
                tags=("mouse", btn),
            )
        )

    semantic.extend(_merge_key_intervals(key_intervals))
    semantic.sort(key=lambda e: (e.t_start_ms, e.t_end_ms))

    deduped: list[SemanticEvent] = []
    for ev in semantic:
        if deduped:
            prev = deduped[-1]
            if ev.action_dsl == prev.action_dsl and (ev.t_start_ms - prev.t_start_ms) < 80:
                continue
        deduped.append(ev)
    return deduped


def classify_lumine2_rare_op(ev: SemanticEvent) -> str | None:
    """Classify a SemanticEvent into rare-op buckets (`scroll`, `drag`, `hover`, `cancel_exit`)."""
    dsl = ev.action_dsl.strip()
    if dsl.startswith("ACT wheel="):
        return "scroll"
    if dsl.startswith("ACT drag="):
        return "drag"
    if dsl.startswith("ACT hover="):
        return "hover"
    if dsl == "ACT key=ESC" or dsl.startswith("ACT hold=ESC ") or dsl.startswith("ACT rclick="):
        return "cancel_exit"
    return None


def filter_lumine2_rare_events(
    events: list[SemanticEvent],
    rare_ops: list[str] | tuple[str, ...] | None = None,
) -> list[SemanticEvent]:
    """Filter parsed events down to selected rare-op categories without touching non-rare clicks/movement."""
    allowed = set(rare_ops) if rare_ops else set(DEFAULT_RARE_OP_CATEGORIES)
    return [ev for ev in events if classify_lumine2_rare_op(ev) in allowed]


def verify_hover_tooltip_change(arr_b: np.ndarray, arr_a: np.ndarray) -> tuple[bool, float]:
    """Accept hover transitions only when visual change looks like a localized tooltip popup."""
    diff = compute_screen_diff(arr_b, arr_a)
    if diff < 0.004 or diff > 0.28:
        return False, diff
    pix_diff = np.max(np.abs(arr_a.astype(np.int16) - arr_b.astype(np.int16)), axis=-1)
    area_ratio = float(np.mean(pix_diff > 22))
    return (0.004 <= area_ratio <= 0.35), diff


def _rare_dsl_to_atomic(dsl: str, rare_cat: str | None) -> tuple[dict[str, Any] | None, str]:
    parsed = validate_action_dsl(dsl)
    if parsed.kind == "hover" and parsed.primary_point is not None:
        nx, ny = parsed.primary_point
        return {"op": "hover", "x": nx, "y": ny}, f"Hover cursor at ({nx}, {ny}) to inspect tooltip details."
    if parsed.kind == "drag" and parsed.primary_point is not None and parsed.x2 is not None and parsed.y2 is not None:
        return {
            "op": "drag",
            "fromX": parsed.x1,
            "fromY": parsed.y1,
            "toX": parsed.x2,
            "toY": parsed.y2,
        }, f"Drag item or panel from ({parsed.x1},{parsed.y1}) to ({parsed.x2},{parsed.y2})."
    if parsed.kind == "wheel":
        steps = int(parsed.wheel_steps or 1)
        dy = max(-2000, min(2000, steps * 100))
        return {"op": "scroll", "deltaY": dy}, f"Scroll list/map viewport (deltaY={dy})."
    if parsed.kind == "rclick" and parsed.primary_point is not None:
        nx, ny = parsed.primary_point
        return {
            "op": "click",
            "x": nx,
            "y": ny,
            "button": "right",
        }, f"Right-click at ({nx}, {ny}) to cancel/close overlay or context menu."
    if parsed.kind in ("key", "hold") and parsed.keys and parsed.keys[0] == "ESC":
        return {"op": "press_key", "key": "escape"}, "Press Escape to exit current panel or dialog cleanly."
    del rare_cat
    return None, ""


def _decode_frames_from_container(
    container: Any,
    timestamps_ms: list[int],
    *,
    seek_gap_ms: int = 6000,
    progress_cb: Callable[[int, int], None] | None = None,
) -> dict[int, np.ndarray]:
    """Extract RGB arrays for sorted target timestamps from an already-open PyAV container."""
    if not timestamps_ms:
        return {}
    targets = sorted({max(0, int(ts)) for ts in timestamps_ms})
    results: dict[int, np.ndarray] = {}

    stream = container.streams.video[0]
    tb = float(stream.time_base) if stream.time_base else (1.0 / 1000.0)
    idx = 0
    prev_arr: np.ndarray | None = None
    prev_ms = 0

    # Initial seek if first timestamp is well after t=0.
    if targets[0] > 3000 and stream.time_base:
        seek_sec = max(0.0, (targets[0] - 1000) / 1000.0)
        try:
            container.seek(int(seek_sec / tb), stream=stream, any_frame=False, backward=True)
        except av.AVError:
            pass

    for frame in container.decode(video=0):
        if idx >= len(targets):
            break
        pts = frame.pts if frame.pts is not None else frame.dts
        cur_ms = int(round(pts * tb * 1000.0)) if pts is not None else (prev_ms + 16)
        arr = frame.to_ndarray(format="rgb24")

        while idx < len(targets) and cur_ms >= targets[idx]:
            if prev_arr is not None and abs(targets[idx] - prev_ms) < abs(cur_ms - targets[idx]):
                results[targets[idx]] = prev_arr
            else:
                results[targets[idx]] = arr
            idx += 1
            if progress_cb is not None and (idx % 10 == 0 or idx == len(targets)):
                progress_cb(idx, len(targets))

        prev_arr = arr
        prev_ms = cur_ms

        if idx < len(targets) and (targets[idx] - cur_ms) > seek_gap_ms and stream.time_base:
            seek_sec = max(0.0, (targets[idx] - 1000) / 1000.0)
            try:
                container.seek(int(seek_sec / tb), stream=stream, any_frame=False, backward=True)
                prev_arr = None
            except av.AVError:
                pass

    if prev_arr is not None:
        while idx < len(targets):
            results[targets[idx]] = prev_arr
            idx += 1
        if progress_cb is not None:
            progress_cb(len(targets), len(targets))

    return results


def _extract_frames_pyav(video_path: Path, timestamps_ms: list[int]) -> dict[int, np.ndarray]:
    """Decode frames nearest to each sorted target timestamp (ms) using PyAV."""
    if not timestamps_ms:
        return {}
    with av.open(str(video_path)) as container:
        return _decode_frames_from_container(container, timestamps_ms)


def _extract_frames_ffmpeg_fallback(video_path: Path, timestamps_ms: list[int]) -> dict[int, np.ndarray]:
    """Fallback single-frame extractor using ffmpeg CLI if PyAV fails."""
    results: dict[int, np.ndarray] = {}
    with tempfile.TemporaryDirectory(prefix="flywheel_ff_") as tmpdir:
        for ts in sorted({max(0, int(t)) for t in timestamps_ms}):
            out_jpg = Path(tmpdir) / f"{ts}.jpg"
            cmd = [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                f"{ts / 1000.0:.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-q:v",
                "3",
                str(out_jpg),
            ]
            proc = subprocess.run(cmd, capture_output=True, timeout=15)
            if proc.returncode == 0 and out_jpg.is_file():
                from PIL import Image

                with Image.open(out_jpg) as img:
                    results[ts] = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return results


def extract_frames_at_timestamps(video_path: Path, timestamps_ms: list[int]) -> dict[int, np.ndarray]:
    """Extract RGB numpy frames for given millisecond timestamps with ffmpeg fallback."""
    try:
        frames = _extract_frames_pyav(video_path, timestamps_ms)
        if frames:
            return frames
    except Exception:  # noqa: BLE001
        pass
    return _extract_frames_ffmpeg_fallback(video_path, timestamps_ms)


def _get_video_dimensions(video_path: Path) -> tuple[int, int, int]:
    """Return (width, height, duration_ms)."""
    try:
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            w = int(stream.width or 1920)
            h = int(stream.height or 1080)
            dur_ms = (
                int(round(float(stream.duration * stream.time_base) * 1000.0))
                if stream.duration and stream.time_base
                else 0
            )
            return w, h, dur_ms
    except Exception:  # noqa: BLE001
        return 1920, 1080, 0


def _save_chunk_episode(
    *,
    chunk: list[SemanticEvent],
    pair_ts: list[tuple[int, int]],
    decoded: dict[int, np.ndarray],
    episode_id: str,
    source_ref: str,
    game_id: str,
    genre: str,
    shard_id: str,
    rec_key: str,
    chunk_idx: int,
    system_prompt_hint: str,
    cfg: FlywheelConfig,
    db: FlywheelDB,
    rare_op_only: bool = False,
) -> int:
    """Persist one chunk of decoded frames + events to raw_episodes and SQLite."""
    ep_dir = cfg.raw_episodes_dir / genre / game_id / episode_id
    frames_dir = ep_dir / "frames"

    saved_events: list[dict[str, Any]] = []
    events_jsonl_lines: list[str] = []
    raw_turn_lines: list[str] = []
    seq_counter = 0

    for ev, (tb_ms, ta_ms) in zip(chunk, pair_ts):
        arr_b = decoded.get(tb_ms)
        arr_a = decoded.get(ta_ms)
        if arr_b is None or arr_a is None:
            continue

        rare_cat = classify_lumine2_rare_op(ev) if rare_op_only else None
        if rare_op_only:
            if rare_cat is None:
                continue
            if rare_cat == "hover":
                ok_tip, diff = verify_hover_tooltip_change(arr_b, arr_a)
                if not ok_tip:
                    continue
            else:
                diff = compute_screen_diff(arr_b, arr_a)
                if diff < 0.003:
                    continue
            atomic_act, rationale = _rare_dsl_to_atomic(ev.action_dsl, rare_cat)
            if atomic_act is None:
                continue
        else:
            diff = compute_screen_diff(arr_b, arr_a)
            atomic_act, rationale = None, ""

        frames_dir.mkdir(parents=True, exist_ok=True)
        fb_name = f"ev_{seq_counter:04d}_before.jpg"
        fa_name = f"ev_{seq_counter:04d}_after.jpg"
        fb_abs = frames_dir / fb_name
        fa_abs = frames_dir / fa_name
        resize_and_save_jpeg(arr_b, fb_abs, max_side=cfg.max_frame_side, quality=cfg.jpeg_quality)
        resize_and_save_jpeg(arr_a, fa_abs, max_side=cfg.max_frame_side, quality=cfg.jpeg_quality)

        ev_rec = {
            "seq": seq_counter,
            "ts_ms": ev.t_start_ms,
            "frame_before": f"frames/{fb_name}",
            "frame_after": f"frames/{fa_name}",
            "action_dsl": ev.action_dsl,
            "screen_diff": diff,
            "step_mode": "instant",
            "tags": list(ev.tags) + ([f"rare:{rare_cat}"] if rare_cat else []),
        }
        saved_events.append(ev_rec)
        events_jsonl_lines.append(json.dumps(ev_rec, ensure_ascii=False))

        if rare_op_only and atomic_act is not None:
            asst_payload = {
                "mode": "act",
                "action": atomic_act,
                "goalStatus": "in_progress",
                "rationale": rationale,
                "memoryNotes": [],
            }
            is_cancel = rare_cat == "cancel_exit"
            raw_turn = {
                "schemaVersion": "atomic_raw_turn.v1",
                "sessionId": episode_id,
                "gameId": game_id,
                "armId": "human_demonstration",
                "stepIndex": seq_counter + 1,
                "executedTier": "tier1_direct",
                "enableThinking": False,
                "beforeScreenshotPath": str(fb_abs),
                "afterScreenshotPath": str(fa_abs),
                "observationBefore": {
                    "observationId": f"{episode_id}:s{seq_counter}:b",
                    "surfaceHash": f"l2r-{seq_counter:04d}-b",
                    "surfaceMode": "dom",
                    "viewport": {"width": 1000, "height": 1000},
                    "hasCanvas": False,
                    "hasActiveDialog": bool(is_cancel),
                    "visibleTextBlocks": (
                        [{"region": "hint", "text": system_prompt_hint[:200]}] if system_prompt_hint else []
                    ),
                    "elements": [],
                    "diffFromPrevious": {"changed": True, "pixelDiffRatio": diff},
                    "capturedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "evidenceRefs": [f"frames/{fb_name}"],
                },
                "observationAfter": {
                    "observationId": f"{episode_id}:s{seq_counter}:a",
                    "surfaceHash": f"l2r-{seq_counter:04d}-a",
                    "surfaceMode": "dom",
                    "viewport": {"width": 1000, "height": 1000},
                    "hasCanvas": False,
                    "hasActiveDialog": False,
                    "visibleTextBlocks": [],
                    "elements": [],
                    "diffFromPrevious": {"changed": True, "pixelDiffRatio": diff},
                    "capturedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "evidenceRefs": [f"frames/{fa_name}"],
                },
                "workingMemoryDigest": "(empty)",
                "recentActions": [],
                "toolScratchpad": [],
                "registeredMacros": [],
                "llmAttempts": [
                    {
                        "attemptIndex": 1,
                        "phase": "accepted_act",
                        "enableThinking": False,
                        "systemPrompt": "",
                        "userPrompt": "",
                        "rawOutput": json.dumps(asst_payload, ensure_ascii=False),
                        "parsedMode": "act",
                        "parsedDecision": asst_payload,
                    }
                ],
                "chosenPayload": {
                    "kind": "act",
                    "action": atomic_act,
                    "targetKey": ev.action_dsl,
                    "summary": ev.action_dsl,
                },
                "normalizedAction": atomic_act,
                "chosenRationale": rationale,
                "chosenThought": "",
                "chosenGoalStatus": "in_progress",
                "memoryNotesWritten": [],
                "evalBefore": {
                    "goal": f"{system_prompt_hint or game_id} — perform precise rare-op ({rare_cat}) action.",
                    "isTerminal": False,
                },
                "evalAfter": {"isTerminal": False},
                "uiChanged": True,
                "dispatched": True,
                "receiptClosed": True,
                "auditRejectedCount": 0,
                "unexpectedEffects": [],
                "latencyMs": 0,
            }
            raw_turn_lines.append(json.dumps(raw_turn, ensure_ascii=False))
        seq_counter += 1

    if not saved_events:
        return 0

    meta = {
        "episode_id": episode_id,
        "source": "lumine2_rare" if rare_op_only else "lumine2",
        "genre": genre,
        "game_id": game_id,
        "shard": shard_id,
        "recording_key": rec_key,
        "chunk_index": chunk_idx,
        "rare_op_only": bool(rare_op_only),
        "system_prompt_hint": system_prompt_hint,
    }
    (ep_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (ep_dir / "events.jsonl").write_text("\n".join(events_jsonl_lines) + "\n", encoding="utf-8")
    if raw_turn_lines:
        (ep_dir / "sft_raw_turns.jsonl").write_text("\n".join(raw_turn_lines) + "\n", encoding="utf-8")
    inserted = db.upsert_episode_with_events(
        episode_id=episode_id,
        source="lumine2_rare" if rare_op_only else "lumine2",
        genre=genre,
        game_id=game_id,
        raw_dir=str(ep_dir),
        source_ref=source_ref,
        meta=meta,
        events=saved_events,
    )
    return len(saved_events) if inserted else 0


def process_tar_file(
    *,
    tar_path: Path,
    game_id: str,
    genre: str,
    db: FlywheelDB,
    cfg: FlywheelConfig,
    shard_name: str | None = None,
    system_prompt_hint: str = "",
    max_events_per_episode: int = DEFAULT_MAX_EVENTS_PER_EPISODE,
    max_episodes_per_shard: int | None = None,
    rare_op_only: bool = False,
    rare_ops: list[str] | tuple[str, ...] | None = None,
) -> dict[str, int]:
    """Extract recording triplets from a local Lumine2-data TAR shard."""
    shard_id = shard_name or tar_path.stem
    stats = {"episodes_created": 0, "episodes_skipped": 0, "events_created": 0, "recordings_filtered_empty": 0}
    ep_limit = None if not max_episodes_per_shard or max_episodes_per_shard <= 0 else max_episodes_per_shard
    src_prefix = "lumine2_rare" if rare_op_only else "lumine2"
    ep_prefix = "l2rare" if rare_op_only else "lumine2"

    with tarfile.open(tar_path, "r") as tf:
        members_by_key: dict[str, dict[str, tarfile.TarInfo]] = {}
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name = Path(member.name).name
            if name.endswith(".mp4"):
                key = name[:-4]
                members_by_key.setdefault(key, {})["mp4"] = member
            elif name.endswith(".macroEvents.jsonl"):
                key = name[: -len(".macroEvents.jsonl")]
                members_by_key.setdefault(key, {})["macro"] = member
            elif name.endswith(".mouseMoveToMacroEvents.jsonl"):
                key = name[: -len(".mouseMoveToMacroEvents.jsonl")]
                members_by_key.setdefault(key, {})["abs"] = member

        for rec_key in sorted(members_by_key):
            triplet = members_by_key[rec_key]
            if "mp4" not in triplet or "macro" not in triplet:
                continue

            with tempfile.TemporaryDirectory(prefix="lumine2_rec_") as tmpdir:
                tmp_path = Path(tmpdir)
                macro_raw = tf.extractfile(triplet["macro"]).read().decode("utf-8", errors="ignore").splitlines()  # type: ignore[union-attr]
                abs_raw: list[str] = []
                if "abs" in triplet:
                    abs_raw = tf.extractfile(triplet["abs"]).read().decode("utf-8", errors="ignore").splitlines()  # type: ignore[union-attr]

                events = parse_lumine2_events(
                    macro_raw,
                    abs_raw,
                    screen_w=1920,
                    screen_h=1080,
                    detect_hover_candidates=rare_op_only,
                )
                if rare_op_only:
                    events = filter_lumine2_rare_events(events, rare_ops)
                if not events:
                    stats["recordings_filtered_empty"] += 1
                    continue

                mp4_file = tmp_path / f"{rec_key}.mp4"
                with tf.extractfile(triplet["mp4"]) as src, open(mp4_file, "wb") as dst:  # type: ignore[arg-type]
                    shutil.copyfileobj(src, dst)
                _, _, dur_ms = _get_video_dimensions(mp4_file)

                chunks = [
                    events[i : i + max_events_per_episode]
                    for i in range(0, len(events), max_events_per_episode)
                ]
                for chunk_idx, chunk in enumerate(chunks):
                    if ep_limit is not None and stats["episodes_created"] >= ep_limit:
                        return stats

                    source_ref = f"{src_prefix}:{game_id}:{shard_id}:{rec_key}:chunk{chunk_idx}"
                    if db.has_source_ref(source_ref):
                        stats["episodes_skipped"] += 1
                        continue

                    ts_needed: list[int] = []
                    pair_ts: list[tuple[int, int]] = []
                    for i, ev in enumerate(chunk):
                        lead_ms = 350 if ev.action_dsl.startswith("ACT hover=") else 50
                        t_before = max(0, ev.t_start_ms - lead_ms)
                        next_t = chunk[i + 1].t_start_ms - 50 if i + 1 < len(chunk) else (ev.t_end_ms + 500)
                        t_after = max(t_before + 80, min(ev.t_end_ms + 350, next_t))
                        if dur_ms > 0:
                            t_before = min(t_before, max(0, dur_ms - 50))
                            t_after = min(t_after, dur_ms)
                        ts_needed.extend((t_before, t_after))
                        pair_ts.append((t_before, t_after))

                    decoded = extract_frames_at_timestamps(mp4_file, ts_needed)
                    if not decoded:
                        continue

                    safe_key = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in rec_key)[:40]
                    episode_id = f"{ep_prefix}_{game_id}_{shard_id}_{safe_key}_c{chunk_idx:03d}"
                    created_evs = _save_chunk_episode(
                        chunk=chunk,
                        pair_ts=pair_ts,
                        decoded=decoded,
                        episode_id=episode_id,
                        source_ref=source_ref,
                        game_id=game_id,
                        genre=genre,
                        shard_id=shard_id,
                        rec_key=rec_key,
                        chunk_idx=chunk_idx,
                        system_prompt_hint=system_prompt_hint,
                        cfg=cfg,
                        db=db,
                        rare_op_only=rare_op_only,
                    )
                    if created_evs > 0:
                        stats["episodes_created"] += 1
                        stats["events_created"] += created_evs

    return stats


# ==============================================================================
# Remote HTTP-Range TAR streaming primitives
# ==============================================================================


def _http_range_get(
    client: httpx.Client,
    url: str,
    start: int,
    end: int,
    *,
    retries: int = 4,
    refresh_url_fn: Callable[[], str] | None = None,
) -> bytes:
    """Fetch inclusive byte range [start, end] with exponential backoff retries."""
    cur_url = url
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = client.get(cur_url, headers={"Range": f"bytes={start}-{end}"})
            if resp.status_code in (401, 403) and refresh_url_fn is not None:
                cur_url = refresh_url_fn()
                resp = client.get(cur_url, headers={"Range": f"bytes={start}-{end}"})
            resp.raise_for_status()
            return resp.content
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(1.0 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def resolve_shard_url(
    *,
    endpoint: str,
    shard_path: str,
    token: str | None = None,
    timeout_seconds: float = 20.0,
) -> tuple[str, int]:
    """Resolve direct CDN URL and byte length for a HuggingFace dataset shard."""
    rel_url = f"{endpoint.rstrip('/')}/datasets/{DATASET_REPO}/resolve/main/{shard_path.lstrip('/')}"
    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            with httpx.Client(follow_redirects=True, timeout=timeout_seconds) as client:
                head = client.head(rel_url, headers=headers)
                head.raise_for_status()
                total = int(head.headers.get("content-length", "0"))
                if total <= 0:
                    probe = client.get(
                        str(head.url),
                        headers={"Range": "bytes=0-0"},
                    )
                    probe.raise_for_status()
                    cr = probe.headers.get("content-range", "")
                    if "/" in cr:
                        total = int(cr.split("/")[-1])
                return str(head.url), total
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < 3:
                time.sleep(1.5 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def _parse_pax_extended(payload: bytes) -> dict[str, str]:
    """Parse POSIX PAX extended header records (`<len> <key>=<value>\\n`)."""
    out: dict[str, str] = {}
    text = payload.decode("utf-8", errors="ignore")
    pos = 0
    while pos < len(text):
        sp = text.find(" ", pos)
        if sp == -1:
            break
        try:
            rec_len = int(text[pos:sp])
        except ValueError:
            break
        if rec_len <= 0:
            break
        rec = text[pos : pos + rec_len]
        pos += rec_len
        eq = rec.find("=", sp)
        if eq != -1:
            key = rec[sp + 1 : eq]
            val = rec[eq + 1 :].rstrip("\n")
            out[key] = val
    return out


def list_remote_tar_members(
    *,
    client: httpx.Client,
    final_url: str,
    total_size: int,
    refresh_url_fn: Callable[[], str] | None = None,
) -> list[RemoteTarMember]:
    """Scan 512-byte TAR headers across a remote uncompressed TAR via HTTP Range."""
    members: list[RemoteTarMember] = []
    offset = 0
    pending_pax: dict[str, str] = {}
    pending_gnu_name: str | None = None

    while offset + 512 <= total_size:
        blk = _http_range_get(
            client,
            final_url,
            offset,
            offset + 511,
            refresh_url_fn=refresh_url_fn,
        )
        if len(blk) < 512 or blk == b"\x00" * 512:
            break
        info = tarfile.TarInfo.frombuf(blk, encoding="utf-8", errors="surrogateescape")
        padded = ((info.size + 511) // 512) * 512

        if info.type in (tarfile.XHDTYPE, tarfile.XGLTYPE):
            if info.size > 0 and offset + 512 + info.size <= total_size:
                payload = _http_range_get(
                    client,
                    final_url,
                    offset + 512,
                    offset + 512 + info.size - 1,
                    refresh_url_fn=refresh_url_fn,
                )
                if info.type == tarfile.XHDTYPE:
                    pending_pax.update(_parse_pax_extended(payload))
            offset += 512 + padded
            continue

        if info.type == tarfile.GNUTYPE_LONGNAME:
            if info.size > 0 and offset + 512 + info.size <= total_size:
                payload = _http_range_get(
                    client,
                    final_url,
                    offset + 512,
                    offset + 512 + info.size - 1,
                    refresh_url_fn=refresh_url_fn,
                )
                pending_gnu_name = payload.rstrip(b"\x00").decode("utf-8", errors="ignore")
            offset += 512 + padded
            continue

        name = pending_pax.pop("path", None) or pending_gnu_name or info.name
        pending_gnu_name = None
        size_override = pending_pax.pop("size", None)
        pending_pax.clear()
        real_size = int(size_override) if size_override is not None else int(info.size)
        real_padded = ((real_size + 511) // 512) * 512

        if info.isreg():
            members.append(
                RemoteTarMember(name=name, size=real_size, data_offset=offset + 512)
            )
        offset += 512 + real_padded

    return members


def stream_remote_jsonl_lines(
    *,
    client: httpx.Client,
    url: str,
    offset: int,
    size: int,
    max_time_ms: float | None = None,
    max_bytes: int | None = None,
    chunk_size: int = 1_048_576,
    refresh_url_fn: Callable[[], str] | None = None,
) -> list[str]:
    """Stream lines from a remote JSONL TAR member, stopping early at max_time_ms / max_bytes."""
    if size <= 0:
        return []
    target_limit = min(size, max_bytes) if max_bytes is not None else size
    lines: list[str] = []
    carry = b""
    pos = 0

    while pos < target_limit:
        end = min(target_limit - 1, pos + chunk_size - 1)
        data = _http_range_get(
            client,
            url,
            offset + pos,
            offset + end,
            refresh_url_fn=refresh_url_fn,
        )
        if not data:
            break
        pos += len(data)
        buf = carry + data
        raw_parts = buf.split(b"\n")
        if pos < size:
            carry = raw_parts.pop()
        else:
            carry = b""

        chunk_lines: list[str] = []
        for raw_ln in raw_parts:
            text_ln = raw_ln.decode("utf-8", errors="ignore").strip()
            if text_ln:
                chunk_lines.append(text_ln)
        lines.extend(chunk_lines)

        if max_time_ms is not None and chunk_lines:
            for probe_ln in reversed(chunk_lines):
                try:
                    obj = json.loads(probe_ln)
                    if "time" in obj and float(obj["time"]) > max_time_ms:
                        return lines
                    break
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue

    if carry and (max_bytes is None or pos <= max_bytes):
        tail = carry.decode("utf-8", errors="ignore").strip()
        if tail:
            lines.append(tail)
    return lines


class RemoteTarSliceReader(io.RawIOBase):
    """Seekable HTTP-Range reader over a single file slice inside a remote TAR."""

    def __init__(
        self,
        *,
        url: str,
        base_offset: int,
        size: int,
        chunk_size: int = 2 * 1024 * 1024,
        max_cached_blocks: int = 24,
        prefetch_workers: int = 4,
        timeout_seconds: float = 30.0,
        refresh_url_fn: Callable[[], str] | None = None,
    ) -> None:
        super().__init__()
        self.url = url
        self.base_offset = int(base_offset)
        self.size = int(size)
        self.chunk_size = int(chunk_size)
        self.max_cached_blocks = max(4, int(max_cached_blocks))
        self.num_blocks = max(1, (self.size + self.chunk_size - 1) // self.chunk_size)
        self.timeout_seconds = timeout_seconds
        self.refresh_url_fn = refresh_url_fn

        self.pos = 0
        self.total_downloaded = 0
        self.requests = 0
        self.started_at = time.monotonic()

        self._url_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._inflight: dict[int, concurrent.futures.Future[bytes]] = {}
        self._last_block_idx = -2

        self._tls = threading.local()
        self._clients_lock = threading.Lock()
        self._clients: list[httpx.Client] = []
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, prefetch_workers),
            thread_name_prefix="lumine2-range",
        )

    def _get_client(self) -> httpx.Client:
        c = getattr(self._tls, "client", None)
        if c is None:
            c = httpx.Client(follow_redirects=True, timeout=self.timeout_seconds)
            self._tls.client = c
            with self._clients_lock:
                self._clients.append(c)
        return c

    def _safe_refresh_url(self) -> str:
        if self.refresh_url_fn is None:
            return self.url
        with self._url_lock:
            self.url = self.refresh_url_fn()
            return self.url

    def _fetch_block(self, block_idx: int) -> bytes:
        b_start = block_idx * self.chunk_size
        b_end = min(self.size - 1, b_start + self.chunk_size - 1)
        client = self._get_client()
        data = _http_range_get(
            client,
            self.url,
            self.base_offset + b_start,
            self.base_offset + b_end,
            retries=4,
            refresh_url_fn=self._safe_refresh_url,
        )
        with self._cache_lock:
            self.total_downloaded += len(data)
            self.requests += 1
            self._cache[block_idx] = data
            self._cache.move_to_end(block_idx)
            while len(self._cache) > self.max_cached_blocks:
                self._cache.popitem(last=False)
            self._inflight.pop(block_idx, None)
        return data

    def _get_block(self, block_idx: int) -> bytes:
        with self._cache_lock:
            cached = self._cache.get(block_idx)
            if cached is not None:
                self._cache.move_to_end(block_idx)
                return cached
            fut = self._inflight.get(block_idx)
            if fut is None:
                fut = self._executor.submit(self._fetch_block, block_idx)
                self._inflight[block_idx] = fut

            # Trigger sequential forward prefetch when sequential movement detected.
            if block_idx == self._last_block_idx + 1:
                for nxt in (block_idx + 1, block_idx + 2):
                    if (
                        nxt < self.num_blocks
                        and nxt not in self._cache
                        and nxt not in self._inflight
                    ):
                        self._inflight[nxt] = self._executor.submit(self._fetch_block, nxt)
            self._last_block_idx = block_idx

        return fut.result()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self.pos + offset
        elif whence == io.SEEK_END:
            new_pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self.pos = max(0, min(self.size, int(new_pos)))
        return self.pos

    def readinto(self, b: Any) -> int:
        if self.pos >= self.size:
            return 0
        want = min(len(b), self.size - self.pos)
        if want <= 0:
            return 0
        block_idx = self.pos // self.chunk_size
        block = self._get_block(block_idx)
        in_block_off = self.pos - block_idx * self.chunk_size
        avail = min(want, max(0, len(block) - in_block_off))
        if avail <= 0:
            return 0
        b[:avail] = block[in_block_off : in_block_off + avail]
        self.pos += avail
        return avail

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.size - self.pos
        buf = bytearray(min(size, max(0, self.size - self.pos)))
        n = self.readinto(buf)
        return bytes(buf[:n])

    def close(self) -> None:
        if not self.closed:
            super().close()
            self._executor.shutdown(wait=False, cancel_futures=True)
            with self._clients_lock:
                for c in self._clients:
                    try:
                        c.close()
                    except Exception:  # noqa: BLE001
                        pass
                self._clients.clear()


def _estimate_macro_cutoff_time_ms(macro_lines: list[str], target_events: int) -> float | None:
    """Estimate cutoff time_ms covering `target_events` raw key/button down actions."""
    count = 0
    for ln in macro_lines:
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if int(obj.get("type", -1)) in (0, 4):
            count += 1
            if count >= target_events:
                return float(obj.get("time", 0.0)) + 2000.0
    return None


def process_remote_tar_shard(
    *,
    endpoint: str,
    shard_path: str,
    game_id: str,
    genre: str,
    db: FlywheelDB,
    cfg: FlywheelConfig,
    token: str | None = None,
    shard_name: str | None = None,
    system_prompt_hint: str = "",
    max_events_per_episode: int = DEFAULT_MAX_EVENTS_PER_EPISODE,
    max_episodes_per_shard: int | None = DEFAULT_MAX_EPISODES_PER_SHARD,
    prefetch_workers: int = 4,
    rare_op_only: bool = False,
    rare_ops: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Stream-extract episodes directly from a remote uncompressed TAR via HTTP Range."""
    shard_id = shard_name or Path(shard_path).stem
    ep_limit = None if not max_episodes_per_shard or max_episodes_per_shard <= 0 else max_episodes_per_shard
    src_prefix = "lumine2_rare" if rare_op_only else "lumine2"
    ep_prefix = "l2rare" if rare_op_only else "lumine2"
    stats: dict[str, Any] = {
        "episodes_created": 0,
        "episodes_skipped": 0,
        "events_created": 0,
        "recordings_filtered_empty": 0,
        "bytes_downloaded": 0,
        "completed_full_shard": False,
    }

    def refresh_url() -> str:
        url, _ = resolve_shard_url(endpoint=endpoint, shard_path=shard_path, token=token)
        return url

    final_url, total_size = resolve_shard_url(endpoint=endpoint, shard_path=shard_path, token=token)
    with httpx.Client(follow_redirects=True, timeout=25.0) as client:
        members = list_remote_tar_members(
            client=client,
            final_url=final_url,
            total_size=total_size,
            refresh_url_fn=refresh_url,
        )

    members_by_key: dict[str, dict[str, RemoteTarMember]] = {}
    for m in members:
        fname = Path(m.name).name
        if fname.endswith(".mp4"):
            members_by_key.setdefault(fname[:-4], {})["mp4"] = m
        elif fname.endswith(".macroEvents.jsonl"):
            members_by_key.setdefault(fname[: -len(".macroEvents.jsonl")], {})["macro"] = m
        elif fname.endswith(".mouseMoveToMacroEvents.jsonl"):
            members_by_key.setdefault(fname[: -len(".mouseMoveToMacroEvents.jsonl")], {})["abs"] = m

    _log_progress(
        f"[lumine2] TOC {shard_path}: {len(members_by_key)} recordings ({total_size / (1024**3):.2f} GiB)"
    )

    # Sort recordings so smaller/cleaner event logs come first.
    def _rec_sort_key(k: str) -> tuple[int, str]:
        trip = members_by_key[k]
        sz = (trip.get("macro").size if trip.get("macro") else 0) + (
            trip.get("abs").size if trip.get("abs") else 0
        )
        return (sz, k)

    saw_unextracted_chunk = False
    with httpx.Client(follow_redirects=True, timeout=30.0) as client:
        for rec_key in sorted(members_by_key, key=_rec_sort_key):
            triplet = members_by_key[rec_key]
            if "mp4" not in triplet or "macro" not in triplet:
                continue

            if ep_limit is not None and stats["episodes_created"] >= ep_limit:
                saw_unextracted_chunk = True
                break

            remaining_eps = (
                max(1, ep_limit - stats["episodes_created"]) if ep_limit is not None else None
            )
            macro_m = triplet["macro"]
            abs_m = triplet.get("abs")
            mp4_m = triplet["mp4"]

            macro_byte_cap = (
                6 * 1024 * 1024
                if (not rare_op_only and remaining_eps is not None and macro_m.size > 8 * 1024 * 1024)
                else None
            )
            macro_lines = stream_remote_jsonl_lines(
                client=client,
                url=final_url,
                offset=macro_m.data_offset,
                size=macro_m.size,
                max_bytes=macro_byte_cap,
                refresh_url_fn=refresh_url,
            )
            cutoff_ms = (
                _estimate_macro_cutoff_time_ms(
                    macro_lines, target_events=remaining_eps * max_events_per_episode * 2
                )
                if (remaining_eps is not None and not rare_op_only)
                else None
            )
            abs_lines: list[str] = []
            if abs_m is not None:
                abs_lines = stream_remote_jsonl_lines(
                    client=client,
                    url=final_url,
                    offset=abs_m.data_offset,
                    size=abs_m.size,
                    max_time_ms=cutoff_ms,
                    refresh_url_fn=refresh_url,
                )

            events = parse_lumine2_events(
                macro_lines,
                abs_lines,
                screen_w=1920,
                screen_h=1080,
                detect_hover_candidates=rare_op_only,
            )
            if rare_op_only:
                events = filter_lumine2_rare_events(events, rare_ops)
            if not events:
                stats["recordings_filtered_empty"] += 1
                continue

            chunks = [
                events[i : i + max_events_per_episode]
                for i in range(0, len(events), max_events_per_episode)
            ]

            pending_chunks: list[tuple[int, list[SemanticEvent], str]] = []
            for c_idx, chunk in enumerate(chunks):
                source_ref = f"{src_prefix}:{game_id}:{shard_id}:{rec_key}:chunk{c_idx}"
                if db.has_source_ref(source_ref):
                    stats["episodes_skipped"] += 1
                    continue
                if ep_limit is not None and (stats["episodes_created"] + len(pending_chunks)) >= ep_limit:
                    saw_unextracted_chunk = True
                    break
                pending_chunks.append((c_idx, chunk, source_ref))

            if not pending_chunks:
                continue

            _log_progress(
                f"[lumine2] Opening remote MP4 {rec_key}.mp4 ({mp4_m.size / (1024**2):.1f} MiB) ..."
            )
            reader = RemoteTarSliceReader(
                url=final_url,
                base_offset=mp4_m.data_offset,
                size=mp4_m.size,
                prefetch_workers=prefetch_workers,
                refresh_url_fn=refresh_url,
            )
            try:
                with av.open(reader, mode="r", format="mp4") as container:
                    stream = container.streams.video[0]
                    dur_ms = (
                        int(round(float(stream.duration * stream.time_base) * 1000.0))
                        if stream.duration and stream.time_base
                        else 0
                    )
                    open_dt = max(0.01, time.monotonic() - reader.started_at)
                    _log_progress(
                        f"[lumine2] Opened {rec_key}.mp4 in {open_dt:.1f}s "
                        f"({reader.total_downloaded / (1024**2):.2f} MiB, "
                        f"{(reader.total_downloaded / (1024**2)) / open_dt:.2f} MB/s)"
                    )

                    for c_idx, chunk, source_ref in pending_chunks:
                        ts_needed: list[int] = []
                        pair_ts: list[tuple[int, int]] = []
                        for i, ev in enumerate(chunk):
                            lead_ms = 350 if ev.action_dsl.startswith("ACT hover=") else 50
                            t_before = max(0, ev.t_start_ms - lead_ms)
                            next_t = (
                                chunk[i + 1].t_start_ms - 50
                                if i + 1 < len(chunk)
                                else (ev.t_end_ms + 500)
                            )
                            t_after = max(t_before + 80, min(ev.t_end_ms + 350, next_t))
                            if dur_ms > 0:
                                t_before = min(t_before, max(0, dur_ms - 50))
                                t_after = min(t_after, dur_ms)
                            ts_needed.extend((t_before, t_after))
                            pair_ts.append((t_before, t_after))

                        def on_prog(done: int, total: int, _c: int = c_idx) -> None:
                            dt = max(0.01, time.monotonic() - reader.started_at)
                            dl_mb = reader.total_downloaded / (1024**2)
                            _log_progress(
                                f"[lumine2] {game_id} {shard_id} chunk {_c}: "
                                f"{done}/{total} frames | {dl_mb:.2f} MiB @ {dl_mb / dt:.2f} MB/s"
                            )

                        decoded = _decode_frames_from_container(
                            container, ts_needed, progress_cb=on_prog
                        )
                        if not decoded:
                            continue

                        safe_key = "".join(
                            ch if ch.isalnum() or ch in "-_" else "_" for ch in rec_key
                        )[:40]
                        episode_id = f"{ep_prefix}_{game_id}_{shard_id}_{safe_key}_c{c_idx:03d}"
                        created_evs = _save_chunk_episode(
                            chunk=chunk,
                            pair_ts=pair_ts,
                            decoded=decoded,
                            episode_id=episode_id,
                            source_ref=source_ref,
                            game_id=game_id,
                            genre=genre,
                            shard_id=shard_id,
                            rec_key=rec_key,
                            chunk_idx=c_idx,
                            system_prompt_hint=system_prompt_hint,
                            cfg=cfg,
                            db=db,
                            rare_op_only=rare_op_only,
                        )
                        if created_evs > 0:
                            stats["episodes_created"] += 1
                            stats["events_created"] += created_evs
            finally:
                stats["bytes_downloaded"] += reader.total_downloaded
                reader.close()

    stats["completed_full_shard"] = not saw_unextracted_chunk and (ep_limit is None)
    return stats


def download_file_parallel_range(
    *,
    url: str,
    total_size: int,
    dst_path: Path,
    workers: int = 8,
    chunk_size: int = 4 * 1024 * 1024,
) -> Path:
    """Resumable multi-threaded HTTP Range downloader for full-tar fallback."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dst_path.with_suffix(dst_path.suffix + ".part")
    meta_path = dst_path.with_suffix(dst_path.suffix + ".meta.json")

    num_chunks = max(1, (total_size + chunk_size - 1) // chunk_size)
    completed: set[int] = set()
    if part_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("total_size") == total_size and meta.get("chunk_size") == chunk_size:
                completed = set(int(i) for i in meta.get("completed", []))
        except Exception:  # noqa: BLE001
            completed = set()

    if not part_path.is_file() or part_path.stat().st_size != total_size:
        with open(part_path, "wb") as fp:
            if total_size > 0:
                fp.seek(total_size - 1)
                fp.write(b"\x00")
        completed = set()

    pending = [i for i in range(num_chunks) if i not in completed]
    if not pending:
        shutil.move(str(part_path), str(dst_path))
        meta_path.unlink(missing_ok=True)
        return dst_path

    write_lock = threading.Lock()
    bytes_done = len(completed) * chunk_size
    t0 = time.monotonic()
    last_log = t0

    with open(part_path, "r+b") as fp:
        def download_chunk(chunk_idx: int) -> None:
            nonlocal bytes_done, last_log
            c_start = chunk_idx * chunk_size
            c_end = min(total_size - 1, c_start + chunk_size - 1)
            with httpx.Client(follow_redirects=True, timeout=45.0) as client:
                data = _http_range_get(client, url, c_start, c_end, retries=4)
            with write_lock:
                fp.seek(c_start)
                fp.write(data)
                completed.add(chunk_idx)
                bytes_done = min(total_size, bytes_done + len(data))
                now = time.monotonic()
                if (now - last_log) >= 2.0 or len(completed) == num_chunks:
                    last_log = now
                    pct = (bytes_done / max(1, total_size)) * 100.0
                    dt = max(0.01, now - t0)
                    _log_progress(
                        f"[lumine2] full-tar {dst_path.name}: {pct:.1f}% "
                        f"({bytes_done / (1024**2):.1f}/{total_size / (1024**2):.1f} MiB) "
                        f"@ {(bytes_done / (1024**2)) / dt:.2f} MB/s"
                    )
                    meta_path.write_text(
                        json.dumps(
                            {
                                "total_size": total_size,
                                "chunk_size": chunk_size,
                                "completed": sorted(completed),
                            }
                        ),
                        encoding="utf-8",
                    )

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, workers), thread_name_prefix="lumine2-dl"
        ) as ex:
            futs = [ex.submit(download_chunk, idx) for idx in pending]
            for f in concurrent.futures.as_completed(futs):
                f.result()

    os.replace(part_path, dst_path)
    meta_path.unlink(missing_ok=True)
    return dst_path


def _hf_retry(fn: Any, retries: int = 3, base_delay: float = 2.0) -> Any:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(base_delay * (2**attempt))
    assert last_exc is not None
    raise last_exc


def harvest_lumine2(
    *,
    cfg: FlywheelConfig,
    db: FlywheelDB,
    games: list[str] | None = None,
    max_shards_per_game: int = DEFAULT_MAX_SHARDS_PER_GAME,
    max_events_per_episode: int = DEFAULT_MAX_EVENTS_PER_EPISODE,
    max_episodes_per_shard: int | None = DEFAULT_MAX_EPISODES_PER_SHARD,
    dry_run: bool = False,
    cleanup_tar: bool = True,
    mode: Literal["remote-range", "full-tar"] = "remote-range",
    endpoint: str | None = None,
    workers: int = 4,
    rare_op_only: bool = False,
    rare_ops: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """List and stream-harvest curated Lumine2-data shards without 0% Xet hangs."""
    from huggingface_hub import HfApi

    resolved_endpoint = (
        endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_HF_ENDPOINT
    ).rstrip("/")
    catalog = load_lumine2_catalog(cfg.config_dir)
    by_id = {g["game_id"]: g for g in catalog}
    target_ids = games if games else [g["game_id"] for g in catalog]

    token = get_secret(("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"), cfg.repo_root)
    api = HfApi(endpoint=resolved_endpoint, token=token)

    ep_limit = (
        None if not max_episodes_per_shard or max_episodes_per_shard <= 0 else max_episodes_per_shard
    )
    cursor_prefix = "lumine2_rare" if rare_op_only else "lumine2"

    summary: dict[str, Any] = {
        "mode": mode,
        "rare_op_only": bool(rare_op_only),
        "rare_ops": list(rare_ops) if rare_ops else list(DEFAULT_RARE_OP_CATEGORIES),
        "endpoint": resolved_endpoint,
        "dry_run": dry_run,
        "games": {},
        "episodes_created": 0,
        "events_created": 0,
        "bytes_downloaded": 0,
        "errors": [],
    }

    for game_id in target_ids:
        entry = by_id.get(
            game_id,
            {"game_id": game_id, "genre": "rpg", "system_prompt_hint": ""},
        )
        genre = entry.get("genre", "rpg")
        hint = entry.get("system_prompt_hint", "")

        try:
            items = _hf_retry(
                lambda gid=game_id: list(
                    api.list_repo_tree(
                        repo_id=DATASET_REPO,
                        path_in_repo=f"{gid}/shards",
                        repo_type="dataset",
                    )
                )
            )
            shards = sorted(
                [x for x in items if getattr(x, "path", "").endswith(".tar")],
                key=lambda x: x.path,
            )
        except Exception as exc:  # noqa: BLE001
            err_msg = f"{game_id}: list_repo_tree failed ({exc})"
            summary["errors"].append(err_msg)
            summary["games"][game_id] = {"error": str(exc), "shards_available": 0}
            continue

        game_info: dict[str, Any] = {
            "genre": genre,
            "shards_available": len(shards),
            "shards_list": [
                {"path": s.path, "size_gib": round((getattr(s, "size", 0) or 0) / (1024**3), 2)}
                for s in shards[:max_shards_per_game]
            ],
            "shards_processed": 0,
            "episodes_created": 0,
        }

        if dry_run:
            summary["games"][game_id] = game_info
            continue

        processed = 0
        for shard in shards:
            if processed >= max_shards_per_game:
                break
            cursor_key = f"{cursor_prefix}:{shard.path}"
            cursor = db.get_cursor(cursor_key)
            if cursor and cursor.get("status") == "done":
                continue

            if mode == "remote-range":
                try:
                    res = process_remote_tar_shard(
                        endpoint=resolved_endpoint,
                        shard_path=shard.path,
                        game_id=game_id,
                        genre=genre,
                        db=db,
                        cfg=cfg,
                        token=token,
                        shard_name=Path(shard.path).stem,
                        system_prompt_hint=hint,
                        max_events_per_episode=max_events_per_episode,
                        max_episodes_per_shard=ep_limit,
                        prefetch_workers=workers,
                        rare_op_only=rare_op_only,
                        rare_ops=rare_ops,
                    )
                    cursor_status = "done" if res.get("completed_full_shard") else "partial"
                    db.set_cursor(cursor_key, cursor_prefix, cursor_status, res)
                    processed += 1
                    game_info["shards_processed"] += 1
                    game_info["episodes_created"] += res["episodes_created"]
                    summary["episodes_created"] += res["episodes_created"]
                    summary["events_created"] += res["events_created"]
                    summary["bytes_downloaded"] += int(res.get("bytes_downloaded", 0))
                except Exception as exc:  # noqa: BLE001
                    db.set_cursor(cursor_key, cursor_prefix, "error", {"error": str(exc)})
                    summary["errors"].append(f"{shard.path}: {exc}")
            else:
                stage_dir = cfg.staging_dir / "lumine2"
                stage_dir.mkdir(parents=True, exist_ok=True)
                tar_dst = stage_dir / f"{game_id}_{Path(shard.path).name}"
                try:
                    final_url, total_sz = resolve_shard_url(
                        endpoint=resolved_endpoint, shard_path=shard.path, token=token
                    )
                    downloaded_path = download_file_parallel_range(
                        url=final_url,
                        total_size=total_sz,
                        dst_path=tar_dst,
                        workers=max(1, workers),
                    )
                    res = process_tar_file(
                        tar_path=downloaded_path,
                        game_id=game_id,
                        genre=genre,
                        db=db,
                        cfg=cfg,
                        shard_name=Path(shard.path).stem,
                        system_prompt_hint=hint,
                        max_events_per_episode=max_events_per_episode,
                        max_episodes_per_shard=ep_limit,
                        rare_op_only=rare_op_only,
                        rare_ops=rare_ops,
                    )
                    summary["bytes_downloaded"] += total_sz
                    cursor_status = "done" if ep_limit is None else "partial"
                    db.set_cursor(cursor_key, cursor_prefix, cursor_status, res)
                    processed += 1
                    game_info["shards_processed"] += 1
                    game_info["episodes_created"] += res["episodes_created"]
                    summary["episodes_created"] += res["episodes_created"]
                    summary["events_created"] += res["events_created"]
                except Exception as exc:  # noqa: BLE001
                    db.set_cursor(cursor_key, cursor_prefix, "error", {"error": str(exc)})
                    summary["errors"].append(f"{shard.path}: {exc}")
                finally:
                    if cleanup_tar and tar_dst.exists():
                        try:
                            tar_dst.unlink()
                        except OSError:
                            pass

        summary["games"][game_id] = game_info

    return summary


def export_lumine2_rare_ops_to_atomic_jsonl(
    *,
    raw_root: Path | str,
    export_dir: Path | str,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Export captured Lumine2 rare-op `sft_raw_turns.jsonl` runs into verified Pure-Atomic train/val JSONLs."""
    from flywheel.exporter.atomic_sft_packer import (
        _extract_raw_turn_samples,
        _split_stratified_by_group,
        validate_atomic_sft_reply,
    )

    raw_p = Path(raw_root)
    export_p = Path(export_dir)
    export_p.mkdir(parents=True, exist_ok=True)
    game_dirs = sorted(
        {
            raw_turn_file.parent.parent
            for raw_turn_file in raw_p.rglob("sft_raw_turns.jsonl")
            if raw_turn_file.is_file()
        }
    )

    stats: dict[str, int] = {
        "skipped_missing_image": 0,
        "skipped_validation_fail": 0,
    }
    samples, _ = _extract_raw_turn_samples(game_dirs, export_p, stats=stats, enable_dual_frame=False)

    valid_samples: list[dict[str, Any]] = []
    op_counts: dict[str, int] = {}
    game_counts: dict[str, int] = {}
    for row in samples:
        meta = row.get("sash_meta") or {}
        asst = str((row.get("messages") or [])[-1].get("content") or "")
        vr = validate_atomic_sft_reply(
            asst,
            valid_refs=meta.get("valid_refs"),
            expect_think=False,
            strict_json=True,
        )
        if not vr["ok"]:
            stats["skipped_validation_fail"] += 1
            continue
        rec = vr["record"] or {}
        op = str(((rec.get("action") or {}).get("op")) or rec.get("mode") or "unknown")
        op_counts[op] = op_counts.get(op, 0) + 1
        gid = str(meta.get("game_id") or "unknown")
        game_counts[gid] = game_counts.get(gid, 0) + 1
        valid_samples.append(row)

    train_rows, val_rows = _split_stratified_by_group(valid_samples, val_ratio=float(val_ratio), seed=int(seed))
    tg = {str((r.get("sash_meta") or {}).get("group_key") or "") for r in train_rows}
    vg = {str((r.get("sash_meta") or {}).get("group_key") or "") for r in val_rows}
    assert not (tg & vg), f"Lumine2 rare-ops train/val overlap: {tg & vg}"

    train_p = export_p / "lumine2_rare_ops_train.jsonl"
    val_p = export_p / "lumine2_rare_ops_val.jsonl"
    train_p.write_text(("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n") if train_rows else "", encoding="utf-8")
    val_p.write_text(("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n") if val_rows else "", encoding="utf-8")

    manifest = {
        "raw_root": str(raw_p),
        "export_dir": str(export_p),
        "total_valid": len(valid_samples),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "group_overlap": len(tg & vg),
        "op_counts": op_counts,
        "game_counts": game_counts,
        "stats": stats,
        "train_jsonl": str(train_p),
        "val_jsonl": str(val_p),
    }
    (export_p / "lumine2_rare_ops_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
