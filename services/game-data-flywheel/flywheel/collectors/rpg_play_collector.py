"""Auto-detecting human RPG gameplay collector (`C:\\Games\\rpg` & custom roots) -> `sft_raw_turns.jsonl` + Pure-Atomic exporter."""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import queue
import shutil
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from PIL import Image, ImageGrab

from flywheel.action_dsl import (
    VK_TO_KEY,
    format_click_action,
    format_drag_action,
    format_key_action,
    format_keys_action,
    format_wheel_action,
    normalize_point,
)
from flywheel.collectors.windows_recorder import _get_cursor_pos, _is_vk_pressed, enable_dpi_awareness
from flywheel.db import FlywheelDB
from flywheel.exporter.atomic_sft_packer import (
    _extract_raw_turn_samples,
    _split_stratified_by_group,
    validate_atomic_sft_reply,
)
from flywheel.image_utils import compute_screen_diff, resize_and_save_jpeg

DEFAULT_RPG_WATCH_ROOTS = (Path(r"C:\Games\rpg"),)
DEFAULT_RPG_OUT_ROOT = Path(r"G:\AI\airi\tmp\game-data-flywheel\raw_episodes\human_rpg")

VK_LBUTTON = 0x01
VK_RBUTTON = 0x02
VK_MBUTTON = 0x04
VK_F8 = 0x77
VK_F9 = 0x78
VK_F10 = 0x79
HOTKEY_VKS = frozenset({VK_F8, VK_F9, VK_F10, 0x2C, 0x14})  # F8/F9/F10/PrtSc/Caps

TRACKED_MOUSE_VKS = {VK_LBUTTON: "left", VK_RBUTTON: "right", VK_MBUTTON: "middle"}
TRACKED_GAME_VKS = tuple(vk for vk in VK_TO_KEY if vk not in HOTKEY_VKS)

SCENE_TAGS = ("auto", "explore", "menu", "battle")

_KEY_NAME_TO_ATOMIC: dict[str, str] = {
    "ESC": "escape",
    "ENTER": "enter",
    "SPACE": "space",
    "TAB": "tab",
    "BACKSPACE": "backspace",
    "SHIFT": "shift",
    "RSHIFT": "shift",
    "CTRL": "control",
    "RCTRL": "control",
    "ALT": "alt",
    "RALT": "alt",
    "UP": "up",
    "DOWN": "down",
    "LEFT": "left",
    "RIGHT": "right",
}


@dataclass(frozen=True)
class WatchedGameMatch:
    """Anonymized metadata for a foreground game under a watched RPG folder."""

    game_id: str
    folder_name: str
    engine: str
    watch_root: str
    exe_path: str


@dataclass
class CollectorStatus:
    """Thread-safe snapshot displayed in GUI / CLI status output."""

    state: str = "idle"  # idle | standby | recording | paused
    current_game_id: str = ""
    current_engine: str = ""
    scene_tag: str = "auto"
    episode_id: str = ""
    episode_events: int = 0
    total_events: int = 0
    total_episodes: int = 0
    dropped_zero_diff: int = 0
    dropped_dialogue_spam: int = 0
    discarded_events: int = 0
    last_action: str = ""
    last_error: str = ""
    watched_roots: list[str] = field(default_factory=list)
    out_root: str = str(DEFAULT_RPG_OUT_ROOT)


def _normalize_win_path_str(p: str | Path) -> str:
    try:
        resolved = Path(p).resolve()
        return os.path.normcase(os.path.normpath(str(resolved)))
    except OSError:
        return os.path.normcase(os.path.normpath(str(p)))


def detect_rpg_engine(game_dir: Path) -> str:
    """Inspect top-2 folder levels to classify RPG engine without loading game code."""
    if not game_dir.is_dir():
        return "generic"
    names_low: set[str] = set()
    try:
        for p in game_dir.iterdir():
            names_low.add(p.name.lower())
            if p.is_dir():
                try:
                    for sub in p.iterdir():
                        names_low.add(sub.name.lower())
                except OSError:
                    pass
    except OSError:
        return "generic"

    if any(m in names_low for m in ("game.rgss3a", "game.rgss2a", "game.rgssad", "rgss301.dll", "rgss202e.dll", "rgss104e.dll")):
        return "rpgmaker_vx_xp"
    if ("nw.exe" in names_low or "package.json" in names_low) and any(
        m in names_low for m in ("index.html", "www", "js", "rpg_core.js", "rmmz_core.js")
    ):
        return "rpgmaker_mv_mz"
    if "unityplayer.dll" in names_low:
        return "unity"
    if "data.wolf" in names_low or any(n.endswith(".wolf") for n in names_low):
        return "wolf_rpg"
    if "renpy" in names_low or any(n.endswith(".rpa") for n in names_low):
        return "renpy"
    return "generic"


def match_watched_game(
    exe_path: str | Path,
    watch_roots: Sequence[str | Path] = DEFAULT_RPG_WATCH_ROOTS,
) -> WatchedGameMatch | None:
    """Match full executable path against watched root directories cleanly."""
    raw_exe = str(exe_path or "").strip()
    if not raw_exe:
        return None
    norm_exe = _normalize_win_path_str(raw_exe)
    exe_parts = Path(norm_exe).parts

    for root in watch_roots:
        root_str = str(root or "").strip()
        if not root_str:
            continue
        norm_root = _normalize_win_path_str(root_str)
        root_parts = Path(norm_root).parts
        if len(exe_parts) <= len(root_parts):
            continue
        if tuple(p.lower() for p in exe_parts[: len(root_parts)]) != tuple(p.lower() for p in root_parts):
            continue
        rel_parts = Path(raw_exe).parts[len(Path(root_str).parts) :]
        if len(rel_parts) >= 2:
            folder_name = rel_parts[0]
            game_dir = Path(root_str) / folder_name
        else:
            folder_name = Path(raw_exe).stem
            game_dir = Path(raw_exe).parent
        digest = hashlib.sha1(folder_name.lower().encode("utf-8")).hexdigest()[:10]
        return WatchedGameMatch(
            game_id=f"rpg_{digest}",
            folder_name=folder_name,
            engine=detect_rpg_engine(game_dir),
            watch_root=str(Path(root_str)),
            exe_path=str(raw_exe),
        )
    return None


def _get_foreground_process_window() -> tuple[int, str, str, tuple[int, int, int, int] | None]:
    """Return `(hwnd, full_exe_path, window_title, client_bbox_screen_px)` on Windows."""
    import win32api
    import win32gui
    import win32process

    hwnd = win32gui.GetForegroundWindow()
    if not hwnd:
        return 0, "", "", None
    title = win32gui.GetWindowText(hwnd) or ""
    full_exe = ""
    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        handle = win32api.OpenProcess(0x0410, False, pid)
        try:
            full_exe = str(win32process.GetModuleFileNameEx(handle, 0) or "")
        finally:
            win32api.CloseHandle(handle)
    except Exception:  # noqa: BLE001
        full_exe = ""

    try:
        left, top, right, bottom = win32gui.GetClientRect(hwnd)
        if right - left < 64 or bottom - top < 64:
            return hwnd, full_exe, title, None
        x0, y0 = win32gui.ClientToScreen(hwnd, (left, top))
        x1, y1 = win32gui.ClientToScreen(hwnd, (right, bottom))
        if x1 - x0 < 64 or y1 - y0 < 64:
            return hwnd, full_exe, title, None
        return hwnd, full_exe, title, (x0, y0, x1, y1)
    except Exception:  # noqa: BLE001
        return hwnd, full_exe, title, None


class Win32MouseWheelTracker:
    """Lightweight WH_MOUSE_LL listener capturing WM_MOUSEWHEEL deltas without third-party packages."""

    WH_MOUSE_LL = 14
    WM_MOUSEWHEEL = 0x020A
    WM_QUIT = 0x0012

    def __init__(self) -> None:
        self._events: queue.SimpleQueue[tuple[float, int, int, int]] = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self._hook_id: Any = None
        self._proc_ref: Any = None
        self._stop = threading.Event()

    def start(self) -> bool:
        if os.name != "nt":
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop.clear()
        ready = threading.Event()
        ok_flag = [False]

        def _pump() -> None:
            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32
            self._thread_id = int(kernel32.GetCurrentThreadId())

            class POINT(ctypes.Structure):
                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

            class MSLLHOOKSTRUCT(ctypes.Structure):
                _fields_ = [
                    ("pt", POINT),
                    ("mouseData", ctypes.c_uint32),
                    ("flags", ctypes.c_uint32),
                    ("time", ctypes.c_uint32),
                    ("dwExtraInfo", ctypes.c_size_t),
                ]

            class MSG(ctypes.Structure):
                _fields_ = [
                    ("hwnd", ctypes.c_void_p),
                    ("message", ctypes.c_uint),
                    ("wParam", ctypes.c_size_t),
                    ("lParam", ctypes.c_ssize_t),
                    ("time", ctypes.c_uint32),
                    ("pt", POINT),
                ]

            hook_cb_type = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, ctypes.c_size_t, ctypes.c_ssize_t)

            def _ll_mouse_proc(n_code: int, w_param: int, l_param: int) -> int:
                try:
                    if n_code >= 0 and w_param == self.WM_MOUSEWHEEL and l_param:
                        info = ctypes.cast(l_param, ctypes.POINTER(MSLLHOOKSTRUCT)).contents
                        raw_hi = (info.mouseData >> 16) & 0xFFFF
                        signed_delta = raw_hi - 0x10000 if raw_hi & 0x8000 else raw_hi
                        if signed_delta != 0:
                            self._events.put((time.monotonic(), int(info.pt.x), int(info.pt.y), int(signed_delta)))
                except Exception:  # noqa: BLE001
                    pass
                return int(user32.CallNextHookEx(self._hook_id, n_code, w_param, l_param))

            self._proc_ref = hook_cb_type(_ll_mouse_proc)
            user32.SetWindowsHookExW.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
            user32.SetWindowsHookExW.restype = ctypes.c_void_p
            self._hook_id = user32.SetWindowsHookExW(self.WH_MOUSE_LL, self._proc_ref, None, 0)
            ok_flag[0] = bool(self._hook_id)
            ready.set()
            if not self._hook_id:
                return
            msg = MSG()
            while not self._stop.is_set():
                ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if ret <= 0:
                    break
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
            try:
                user32.UnhookWindowsHookEx(self._hook_id)
            except Exception:  # noqa: BLE001
                pass
            self._hook_id = None

        self._thread = threading.Thread(target=_pump, name="rpg-mousewheel-hook", daemon=True)
        self._thread.start()
        ready.wait(timeout=1.0)
        return ok_flag[0]

    def drain(self) -> list[tuple[float, int, int, int]]:
        items: list[tuple[float, int, int, int]] = []
        while True:
            try:
                items.append(self._events.get_nowait())
            except queue.Empty:
                break
        return items

    def stop(self) -> None:
        self._stop.set()
        if os.name == "nt" and self._thread_id:
            try:
                ctypes.windll.user32.PostThreadMessageW(self._thread_id, self.WM_QUIT, 0, 0)
            except Exception:  # noqa: BLE001
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


def _key_name_to_atomic(dsl_key: str) -> str:
    up = str(dsl_key or "").strip().upper()
    if up in _KEY_NAME_TO_ATOMIC:
        return _KEY_NAME_TO_ATOMIC[up]
    return up.lower() or "enter"


def build_atomic_action_from_input(
    *,
    action_dsl: str,
    atomic_action: dict[str, Any],
) -> dict[str, Any]:
    """Validate and return normalized Pure-Atomic action dict with clamped [0, 1000] coordinates."""
    out = dict(atomic_action)
    for k in ("x", "y", "fromX", "fromY", "toX", "toY"):
        if k in out and out[k] is not None:
            out[k] = max(0, min(1000, int(round(float(out[k])))))
    if out.get("op") == "press_key":
        out["key"] = str(out.get("key") or "enter").lower()
    del action_dsl
    return out


class HumanRpgEpisodeWriter:
    """Dual-format (legacy `events.jsonl` + lossless `sft_raw_turns.jsonl`) episode writer with retroactive undo."""

    def __init__(
        self,
        *,
        match: WatchedGameMatch,
        out_root: Path = DEFAULT_RPG_OUT_ROOT,
        max_events: int = 200,
        max_frame_side: int = 768,
        jpeg_quality: int = 88,
        min_screen_diff: float = 0.003,
        max_low_diff_streak: int = 4,
        db: FlywheelDB | None = None,
    ) -> None:
        self.match = match
        self.out_root = Path(out_root)
        self.max_events = max(1, int(max_events))
        self.max_frame_side = int(max_frame_side)
        self.jpeg_quality = int(jpeg_quality)
        self.min_screen_diff = float(min_screen_diff)
        self.max_low_diff_streak = max(1, int(max_low_diff_streak))
        self.db = db

        self.started_ts = int(time.time())
        ts_tag = time.strftime("%Y%m%d_%H%M%S", time.localtime(self.started_ts))
        self.episode_id = f"rec_{match.game_id}_{ts_tag}_{os.getpid()}"
        self.ep_dir = self.out_root / match.game_id / self.episode_id
        self.frames_dir = self.ep_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)

        self.events: list[dict[str, Any]] = []
        self.raw_turns: list[dict[str, Any]] = []
        self._committed = False
        self._seq_counter = 0
        self._low_diff_streak = 0
        self.dropped_zero_diff = 0
        self.dropped_dialogue_spam = 0
        self._update_private_game_index()

    def _update_private_game_index(self) -> None:
        idx_path = self.out_root / "game_index.json"
        self.out_root.mkdir(parents=True, exist_ok=True)
        index: dict[str, Any] = {}
        if idx_path.is_file():
            try:
                index = json.loads(idx_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                index = {}
        index[self.match.game_id] = {
            "folder_name": self.match.folder_name,
            "engine": self.match.engine,
            "watch_root": self.match.watch_root,
            "updated_at": self.started_ts,
        }
        tmp = idx_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, idx_path)

    def add_event(
        self,
        *,
        ts_ms: int,
        img_before: Image.Image,
        img_after: Image.Image,
        action_dsl: str,
        atomic_action: dict[str, Any],
        rationale: str,
        tags: list[str],
        scene_tag: str = "auto",
        recorded_at: float | None = None,
    ) -> tuple[bool, bool]:
        """Record one state transition if it meets visual-diff & dialogue-spam thresholds.

        Returns `(kept, reached_max_events)`.
        """
        diff = compute_screen_diff(img_before, img_after)
        if diff < self.min_screen_diff:
            self.dropped_zero_diff += 1
            return False, False

        op_name = str(atomic_action.get("op") or "")
        key_name = str(atomic_action.get("key") or "")
        is_advance_tap = op_name == "click" or (op_name == "press_key" and key_name in ("enter", "space", "z"))
        if is_advance_tap and diff < 0.015:
            self._low_diff_streak += 1
            if self._low_diff_streak > self.max_low_diff_streak:
                self.dropped_dialogue_spam += 1
                return False, False
        else:
            self._low_diff_streak = 0

        seq = self._seq_counter
        self._seq_counter += 1
        fb_rel = f"frames/ev_{seq:04d}_before.jpg"
        fa_rel = f"frames/ev_{seq:04d}_after.jpg"
        fb_abs = self.ep_dir / fb_rel
        fa_abs = self.ep_dir / fa_rel

        resize_and_save_jpeg(img_before, fb_abs, max_side=self.max_frame_side, quality=self.jpeg_quality)
        resize_and_save_jpeg(img_after, fa_abs, max_side=self.max_frame_side, quality=self.jpeg_quality)

        ev_time = recorded_at if recorded_at is not None else time.monotonic()
        clean_action = build_atomic_action_from_input(action_dsl=action_dsl, atomic_action=atomic_action)

        ev_record = {
            "seq": seq,
            "ts_ms": ts_ms,
            "frame_before": fb_rel,
            "frame_after": fa_rel,
            "action_dsl": action_dsl,
            "atomic_action": clean_action,
            "screen_diff": diff,
            "step_mode": "instant",
            "scene_tag": scene_tag,
            "tags": tags,
            "_recorded_at": ev_time,
        }
        self.events.append(ev_record)

        asst_payload = {
            "mode": "act",
            "action": clean_action,
            "goalStatus": "in_progress",
            "rationale": rationale,
            "memoryNotes": [],
        }
        asst_json = json.dumps(asst_payload, ensure_ascii=False)
        vis_blocks = [{"region": "scene_hint", "text": f"rpg_scene={scene_tag}"}] if scene_tag != "auto" else []
        recent_actions = [
            {
                "stepIndex": idx + 1,
                "category": str((e.get("atomic_action") or {}).get("op") or "act"),
                "label": str(e.get("action_dsl") or ""),
                "outcome": "changed",
            }
            for idx, e in enumerate(self.events[-5:-1])
        ]
        raw_turn = {
            "schemaVersion": "atomic_raw_turn.v1",
            "sessionId": self.episode_id,
            "gameId": self.match.game_id,
            "armId": "human_demonstration",
            "stepIndex": len(self.events),
            "executedTier": "tier1_direct",
            "enableThinking": False,
            "beforeScreenshotPath": str(fb_abs),
            "afterScreenshotPath": str(fa_abs),
            "observationBefore": {
                "observationId": f"{self.episode_id}:s{seq}:b",
                "surfaceHash": f"hrpg-{seq:04d}-b",
                "surfaceMode": "dom",
                "viewport": {"width": 1000, "height": 1000},
                "hasCanvas": False,
                "hasActiveDialog": False,
                "availableKeys": ["up", "down", "left", "right", "enter", "space", "escape", "z", "x", "shift"],
                "visibleTextBlocks": vis_blocks,
                "elements": [],
                "diffFromPrevious": {"changed": True, "pixelDiffRatio": diff},
                "capturedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "evidenceRefs": [fb_rel],
            },
            "observationAfter": {
                "observationId": f"{self.episode_id}:s{seq}:a",
                "surfaceHash": f"hrpg-{seq:04d}-a",
                "surfaceMode": "dom",
                "viewport": {"width": 1000, "height": 1000},
                "hasCanvas": False,
                "hasActiveDialog": False,
                "visibleTextBlocks": [],
                "elements": [],
                "diffFromPrevious": {"changed": True, "pixelDiffRatio": diff},
                "capturedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "evidenceRefs": [fa_rel],
            },
            "workingMemoryDigest": "(empty)",
            "recentActions": recent_actions,
            "toolScratchpad": [],
            "registeredMacros": [],
            "llmAttempts": [
                {
                    "attemptIndex": 1,
                    "phase": "accepted_act",
                    "enableThinking": False,
                    "systemPrompt": "",
                    "userPrompt": "",
                    "rawOutput": asst_json,
                    "parsedMode": "act",
                    "parsedDecision": asst_payload,
                }
            ],
            "chosenPayload": {
                "kind": "act",
                "action": clean_action,
                "targetKey": action_dsl,
                "summary": action_dsl,
            },
            "normalizedAction": clean_action,
            "chosenRationale": rationale,
            "chosenThought": "",
            "chosenGoalStatus": "in_progress",
            "memoryNotesWritten": [],
            "evalBefore": {"goal": f"Play RPG ({self.match.engine}) cleanly: explore map, manage menus, and win battles.", "isTerminal": False},
            "evalAfter": {"isTerminal": False},
            "uiChanged": True,
            "dispatched": True,
            "receiptClosed": True,
            "auditRejectedCount": 0,
            "unexpectedEffects": [],
            "latencyMs": 0,
            "_recorded_at": ev_time,
        }
        self.raw_turns.append(raw_turn)
        self._flush_incremental()
        return True, len(self.events) >= self.max_events

    def _flush_incremental(self) -> None:
        ev_text = "\n".join(
            json.dumps({k: v for k, v in ev.items() if k != "_recorded_at"}, ensure_ascii=False)
            for ev in self.events
        )
        raw_text = "\n".join(
            json.dumps({k: v for k, v in rt.items() if k != "_recorded_at"}, ensure_ascii=False)
            for rt in self.raw_turns
        )
        (self.ep_dir / "events.jsonl").write_text((ev_text + "\n") if ev_text else "", encoding="utf-8")
        (self.ep_dir / "sft_raw_turns.jsonl").write_text((raw_text + "\n") if raw_text else "", encoding="utf-8")

    def discard_recent(self, seconds: float = 15.0, *, now_monotonic: float | None = None) -> int:
        """Delete events & images recorded within the trailing `seconds` window."""
        if not self.events:
            return 0
        now_t = now_monotonic if now_monotonic is not None else time.monotonic()
        cutoff = now_t - max(0.0, float(seconds))
        kept_ev: list[dict[str, Any]] = []
        kept_raw: list[dict[str, Any]] = []
        removed = 0
        for idx, ev in enumerate(self.events):
            rec_at = float(ev.get("_recorded_at") or 0.0)
            if rec_at >= cutoff:
                removed += 1
                for rel_key in ("frame_before", "frame_after"):
                    rel = str(ev.get(rel_key) or "")
                    if rel:
                        p = self.ep_dir / rel
                        if p.is_file():
                            try:
                                p.unlink()
                            except OSError:
                                pass
            else:
                kept_ev.append(ev)
                if idx < len(self.raw_turns):
                    kept_raw.append(self.raw_turns[idx])
        if removed > 0:
            self.events = kept_ev
            self.raw_turns = kept_raw
            for step_i, rt in enumerate(self.raw_turns, start=1):
                rt["stepIndex"] = step_i
            self._flush_incremental()
        return removed

    def finalize(self) -> int:
        """Finalize metadata (cleaning empty episode dirs) & optionally upsert to FlywheelDB."""
        if self._committed:
            return 0
        self._committed = True
        if not self.events:
            if self.ep_dir.exists():
                shutil.rmtree(self.ep_dir, ignore_errors=True)
            return 0
        self._flush_incremental()
        meta = {
            "episode_id": self.episode_id,
            "source": "human_rec",
            "genre": "rpg",
            "game_id": self.match.game_id,
            "engine": self.match.engine,
            "control_mode": "hybrid",
            "dropped_zero_diff": self.dropped_zero_diff,
            "dropped_dialogue_spam": self.dropped_dialogue_spam,
            "system_prompt_hint": f"RPG ({self.match.engine}) human play trace.",
        }
        (self.ep_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        clean_events = [{k: v for k, v in ev.items() if k != "_recorded_at"} for ev in self.events]
        if self.db is not None:
            self.db.upsert_episode_with_events(
                episode_id=self.episode_id,
                source="human_rec",
                genre="rpg",
                game_id=self.match.game_id,
                raw_dir=str(self.ep_dir),
                source_ref=f"human_rec:{self.episode_id}",
                meta=meta,
                events=clean_events,
            )
        return len(self.events)


class RpgPlayCollectorController:
    """Thread-safe controller for continuous foreground RPG recording with F8/F9/F10 hotkeys."""

    def __init__(
        self,
        *,
        watch_roots: Sequence[str | Path] = DEFAULT_RPG_WATCH_ROOTS,
        out_root: Path = DEFAULT_RPG_OUT_ROOT,
        max_events_per_episode: int = 200,
        min_screen_diff: float = 0.003,
        max_frame_side: int = 768,
        idle_unfocus_finalize_secs: float = 60.0,
        db: FlywheelDB | None = None,
        on_status: Callable[[CollectorStatus], None] | None = None,
    ) -> None:
        self.watch_roots = [Path(r) for r in watch_roots if str(r).strip()]
        self.out_root = Path(out_root)
        self.max_events_per_episode = int(max_events_per_episode)
        self.min_screen_diff = float(min_screen_diff)
        self.max_frame_side = int(max_frame_side)
        self.idle_unfocus_finalize_secs = float(idle_unfocus_finalize_secs)
        self.db = db
        self.on_status = on_status

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._pause_requested = False
        self._discard_requested_secs: float | None = None
        self._scene_tag_idx = 0
        self._thread: threading.Thread | None = None
        self._wheel = Win32MouseWheelTracker()
        self._status = CollectorStatus(
            state="idle",
            watched_roots=[str(r) for r in self.watch_roots],
            out_root=str(self.out_root),
        )
        self._writer: HumanRpgEpisodeWriter | None = None

    def get_status(self) -> CollectorStatus:
        with self._lock:
            return CollectorStatus(**asdict(self._status))

    def set_config(self, *, watch_roots: Sequence[str | Path], out_root: Path) -> None:
        with self._lock:
            self.watch_roots = [Path(r) for r in watch_roots if str(r).strip()]
            self.out_root = Path(out_root)
            self._status.watched_roots = [str(r) for r in self.watch_roots]
            self._status.out_root = str(self.out_root)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        enable_dpi_awareness()
        self.out_root.mkdir(parents=True, exist_ok=True)
        self._stop.clear()
        self._wheel.start()
        with self._lock:
            self._status.state = "standby"
            self._status.last_error = ""
        self._emit_status()
        self._thread = threading.Thread(target=self._run_loop, name="rpg-play-collector", daemon=True)
        self._thread.start()

    def stop(self) -> CollectorStatus:
        self._stop.set()
        self._wheel.stop()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        with self._lock:
            self._status.state = "idle"
            self._status.current_game_id = ""
            self._status.current_engine = ""
            self._status.episode_id = ""
            self._status.episode_events = 0
        self._emit_status()
        return self.get_status()

    def toggle_pause(self) -> bool:
        with self._lock:
            self._pause_requested = not self._pause_requested
            return self._pause_requested

    def cycle_scene_tag(self) -> str:
        with self._lock:
            self._scene_tag_idx = (self._scene_tag_idx + 1) % len(SCENE_TAGS)
            tag = SCENE_TAGS[self._scene_tag_idx]
            self._status.scene_tag = tag
            return tag

    def request_discard_recent(self, seconds: float = 15.0) -> None:
        with self._lock:
            self._discard_requested_secs = float(seconds)

    def _emit_status(self) -> None:
        if self.on_status is not None:
            try:
                self.on_status(self.get_status())
            except Exception:  # noqa: BLE001
                pass

    def _run_loop(self) -> None:
        ring: deque[tuple[float, Image.Image]] = deque(maxlen=15)
        last_ring_capture = 0.0
        active_keys: dict[str, tuple[float, Image.Image]] = {}
        active_mouse: dict[str, tuple[float, int, int, Image.Image]] = {}
        pending_after: list[dict[str, Any]] = []
        hotkey_prev = {VK_F8: False, VK_F9: False, VK_F10: False}
        last_active_time = time.monotonic()
        last_status_emit = 0.0

        def closest_ring_frame(target_t: float, fallback: Image.Image) -> Image.Image:
            if not ring:
                return fallback
            return min(ring, key=lambda item: abs(item[0] - target_t))[1]

        def flush_writer() -> None:
            if self._writer is not None:
                n = self._writer.finalize()
                with self._lock:
                    if n > 0:
                        self._status.total_episodes += 1
                    self._status.episode_id = ""
                    self._status.episode_events = 0
                self._writer = None
            pending_after.clear()
            active_keys.clear()
            active_mouse.clear()

        try:
            while not self._stop.is_set():
                now = time.monotonic()
                # Poll global hotkeys cleanly (F8 cycle scene, F9 pause/resume, F10 discard last 15s + cut episode)
                for hk_vk in (VK_F8, VK_F9, VK_F10):
                    is_down = _is_vk_pressed(hk_vk)
                    if is_down and not hotkey_prev[hk_vk]:
                        if hk_vk == VK_F9:
                            self.toggle_pause()
                        elif hk_vk == VK_F10:
                            self.request_discard_recent(15.0)
                        elif hk_vk == VK_F8:
                            self.cycle_scene_tag()
                    hotkey_prev[hk_vk] = is_down

                with self._lock:
                    discard_secs = self._discard_requested_secs
                    self._discard_requested_secs = None
                    is_paused = self._pause_requested
                    cur_scene_tag = SCENE_TAGS[self._scene_tag_idx]
                    roots = list(self.watch_roots)

                if discard_secs is not None:
                    if self._writer is not None:
                        removed = self._writer.discard_recent(discard_secs, now_monotonic=now)
                        with self._lock:
                            self._status.discarded_events += removed
                            self._status.total_events = max(0, self._status.total_events - removed)
                            self._status.episode_events = len(self._writer.events)
                        flush_writer()
                    pending_after.clear()
                    self._emit_status()

                if is_paused:
                    self._wheel.drain()
                    pending_after.clear()
                    active_keys.clear()
                    active_mouse.clear()
                    with self._lock:
                        self._status.state = "paused"
                    if (now - last_status_emit) >= 0.4:
                        last_status_emit = now
                        self._emit_status()
                    time.sleep(0.15)
                    continue

                try:
                    _, exe_path, _, bbox = _get_foreground_process_window()
                except Exception as exc:  # noqa: BLE001
                    with self._lock:
                        self._status.last_error = str(exc)
                    time.sleep(0.25)
                    continue

                match = match_watched_game(exe_path, roots) if bbox else None
                if match is None or bbox is None:
                    self._wheel.drain()
                    if self._writer is not None and (now - last_active_time) >= self.idle_unfocus_finalize_secs:
                        flush_writer()
                    with self._lock:
                        self._status.state = "standby"
                        if self._writer is None:
                            self._status.current_game_id = ""
                            self._status.current_engine = ""
                    if (now - last_status_emit) >= 0.4:
                        last_status_emit = now
                        self._emit_status()
                    time.sleep(0.20)
                    continue

                last_active_time = now
                if self._writer is None or self._writer.match.game_id != match.game_id:
                    flush_writer()
                    self._writer = HumanRpgEpisodeWriter(
                        match=match,
                        out_root=self.out_root,
                        max_events=self.max_events_per_episode,
                        max_frame_side=self.max_frame_side,
                        min_screen_diff=self.min_screen_diff,
                        db=self.db,
                    )

                with self._lock:
                    self._status.state = "recording"
                    self._status.current_game_id = match.game_id
                    self._status.current_engine = match.engine
                    self._status.episode_id = self._writer.episode_id

                # 5 Hz client-area ring buffer
                if (now - last_ring_capture) >= 0.20:
                    try:
                        snap = ImageGrab.grab(bbox=bbox, all_screens=True)
                        ring.append((now, snap))
                        last_ring_capture = now
                    except Exception:  # noqa: BLE001
                        time.sleep(0.10)
                        continue

                # Finalize pending after-frames (>= 280ms post input)
                still_pending: list[dict[str, Any]] = []
                for item in pending_after:
                    if now >= item["capture_after_t"] and ring:
                        after_img = ring[-1][1]
                        prev_zero = self._writer.dropped_zero_diff
                        prev_spam = self._writer.dropped_dialogue_spam
                        kept, full = self._writer.add_event(
                            ts_ms=item["ts_ms"],
                            img_before=item["before_img"],
                            img_after=after_img,
                            action_dsl=item["action_dsl"],
                            atomic_action=item["atomic_action"],
                            rationale=item["rationale"],
                            tags=item["tags"],
                            scene_tag=cur_scene_tag,
                            recorded_at=now,
                        )
                        with self._lock:
                            self._status.dropped_zero_diff += max(0, self._writer.dropped_zero_diff - prev_zero)
                            self._status.dropped_dialogue_spam += max(0, self._writer.dropped_dialogue_spam - prev_spam)
                            if kept:
                                self._status.total_events += 1
                                self._status.episode_events = len(self._writer.events)
                                self._status.last_action = item["action_dsl"]
                        if full:
                            flush_writer()
                            break
                    else:
                        still_pending.append(item)
                pending_after = still_pending
                if self._writer is None:
                    continue

                x0, y0, x1, y1 = bbox
                w, h = x1 - x0, y1 - y0
                latest_img = ring[-1][1] if ring else None

                # Drain wheel events from LL hook
                wheel_batch = self._wheel.drain()
                if wheel_batch and latest_img is not None:
                    net_delta = sum(d for _, wx, wy, d in wheel_batch if x0 <= wx <= x1 and y0 <= wy <= y1)
                    if net_delta != 0:
                        steps = max(-10, min(10, int(round(net_delta / 120.0)) or (1 if net_delta > 0 else -1)))
                        dsl = format_wheel_action(steps)
                        dy_px = max(-1200, min(1200, steps * -120))
                        pending_after.append(
                            {
                                "ts_ms": int((now - self._writer.started_ts) * 1000),
                                "before_img": closest_ring_frame(wheel_batch[0][0], latest_img),
                                "capture_after_t": now + 0.28,
                                "action_dsl": dsl,
                                "atomic_action": {"op": "scroll", "deltaY": dy_px},
                                "rationale": f"Human wheel scroll ({dy_px:+d}).",
                                "tags": ["human_rec", "mouse", "wheel"],
                            }
                        )

                # Poll mouse click/drag transitions inside client rect
                cx, cy = _get_cursor_pos()
                in_client = x0 <= cx <= x1 and y0 <= cy <= y1
                for vk, btn in TRACKED_MOUSE_VKS.items():
                    pressed = _is_vk_pressed(vk)
                    if pressed and btn not in active_mouse and in_client and latest_img is not None:
                        active_mouse[btn] = (now, cx - x0, cy - y0, closest_ring_frame(now, latest_img))
                    elif not pressed and btn in active_mouse:
                        _, rx1, ry1, before_img = active_mouse.pop(btn)
                        rx2 = max(0, min(w, cx - x0))
                        ry2 = max(0, min(h, cy - y0))
                        nx1, ny1 = normalize_point(rx1, ry1, w, h)
                        nx2, ny2 = normalize_point(rx2, ry2, w, h)
                        if math.hypot(rx2 - rx1, ry2 - ry1) >= 15.0:
                            dsl = format_drag_action(nx1, ny1, nx2, ny2)
                            atomic_act: dict[str, Any] = {"op": "drag", "fromX": nx1, "fromY": ny1, "toX": nx2, "toY": ny2}
                            tags = ["human_rec", "mouse", "drag"]
                            rat = f"Human drag from ({nx1},{ny1}) to ({nx2},{ny2})."
                        else:
                            dsl = format_click_action(nx1, ny1, button=btn)
                            atomic_act = {"op": "click", "x": nx1, "y": ny1}
                            tags = ["human_rec", "mouse", btn]
                            rat = f"Human {btn}-click at ({nx1},{ny1})."
                        pending_after.append(
                            {
                                "ts_ms": int((now - self._writer.started_ts) * 1000),
                                "before_img": before_img,
                                "capture_after_t": now + 0.28,
                                "action_dsl": dsl,
                                "atomic_action": atomic_act,
                                "rationale": rat,
                                "tags": tags,
                            }
                        )

                # Poll keyboard transitions (skip F8/F9/F10 hotkeys)
                released_keys: list[tuple[str, float, Image.Image]] = []
                for vk in TRACKED_GAME_VKS:
                    key_name = VK_TO_KEY[vk]
                    pressed = _is_vk_pressed(vk)
                    if pressed and key_name not in active_keys and latest_img is not None:
                        active_keys[key_name] = (now, closest_ring_frame(now, latest_img))
                    elif not pressed and key_name in active_keys:
                        t_down, before_img = active_keys.pop(key_name)
                        released_keys.append((key_name, t_down, before_img))

                if released_keys:
                    earliest_t = min(item[1] for item in released_keys)
                    dur_ms = int((now - earliest_t) * 1000)
                    primary_k, _, before_img = released_keys[0]
                    if len(released_keys) > 1:
                        dsl = format_keys_action([k for k, _, _ in released_keys], duration_ms=max(150, dur_ms))
                    else:
                        dsl = format_key_action(primary_k, hold_ms=dur_ms if dur_ms >= 180 else 0)
                    atom_key = _key_name_to_atomic(primary_k)
                    atom_act: dict[str, Any] = {"op": "press_key", "key": atom_key}
                    if dur_ms >= 180:
                        atom_act["holdMs"] = min(2000, dur_ms)
                    pending_after.append(
                        {
                            "ts_ms": int((now - self._writer.started_ts) * 1000),
                            "before_img": before_img,
                            "capture_after_t": now + 0.28,
                            "action_dsl": dsl,
                            "atomic_action": atom_act,
                            "rationale": f"Human key input '{atom_key}'.",
                            "tags": ["human_rec", "keyboard", atom_key],
                        }
                    )

                if (now - last_status_emit) >= 0.4:
                    last_status_emit = now
                    self._emit_status()

                time.sleep(0.033)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._status.last_error = f"{type(exc).__name__}: {exc}"
        finally:
            flush_writer()
            self._emit_status()


def export_human_rpg_to_atomic_jsonl(
    *,
    raw_root: Path | str = DEFAULT_RPG_OUT_ROOT,
    export_dir: Path | str,
    val_ratio: float = 0.12,
    seed: int = 42,
) -> dict[str, Any]:
    """Convert captured human RPG `sft_raw_turns.jsonl` runs into verified Tier 1 Pure-Atomic train/val JSONLs."""
    raw_root_p = Path(raw_root)
    export_p = Path(export_dir)
    export_p.mkdir(parents=True, exist_ok=True)
    game_dirs = sorted([d for d in raw_root_p.iterdir() if d.is_dir()]) if raw_root_p.is_dir() else []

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
    assert not (tg & vg), f"Human RPG train/val group overlap: {tg & vg}"

    train_path = export_p / "human_rpg_atomic_train.jsonl"
    val_path = export_p / "human_rpg_atomic_val.jsonl"
    train_path.write_text(
        ("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n") if train_rows else "",
        encoding="utf-8",
    )
    val_path.write_text(
        ("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n") if val_rows else "",
        encoding="utf-8",
    )

    manifest = {
        "raw_root": str(raw_root_p),
        "export_dir": str(export_p),
        "total_valid": len(valid_samples),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "group_overlap": len(tg & vg),
        "op_counts": op_counts,
        "game_counts": game_counts,
        "stats": stats,
        "train_jsonl": str(train_path),
        "val_jsonl": str(val_path),
    }
    (export_p / "human_rpg_atomic_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest
