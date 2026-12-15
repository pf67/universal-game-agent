"""Channel 2: Non-intrusive Windows foreground whitelist gameplay recorder."""

from __future__ import annotations

import ctypes
import json
import math
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from PIL import Image, ImageGrab

from flywheel.action_dsl import (
    VK_TO_KEY,
    format_click_action,
    format_drag_action,
    format_key_action,
    format_keys_action,
    normalize_point,
)
from flywheel.config import FlywheelConfig, GameProfile, load_whitelist_profiles
from flywheel.db import FlywheelDB
from flywheel.image_utils import compute_screen_diff, resize_and_save_jpeg

VK_LBUTTON = 0x01
VK_RBUTTON = 0x02
VK_MBUTTON = 0x04
TRACKED_MOUSE_VKS = {VK_LBUTTON: "left", VK_RBUTTON: "right", VK_MBUTTON: "middle"}
TRACKED_KEY_VKS = tuple(VK_TO_KEY.keys())


def enable_dpi_awareness() -> None:
    """Align Win32 GetClientRect/GetCursorPos and ImageGrab coordinates to physical pixels."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except Exception:  # noqa: BLE001
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:  # noqa: BLE001
            pass


def match_window_profile(
    exe_name: str,
    window_title: str,
    profiles: list[GameProfile],
) -> GameProfile | None:
    """Match a foreground window against whitelisted game profiles."""
    exe_lower = (exe_name or "").strip().lower()
    title_lower = (window_title or "").strip().lower()
    for prof in profiles:
        exe_match = bool(prof.process_names and exe_lower in prof.process_names)
        title_match = bool(
            prof.window_title_keywords
            and any(kw.lower() in title_lower for kw in prof.window_title_keywords)
        )
        if prof.process_names and prof.window_title_keywords:
            # If process is generic like javaw.exe, require title match when both set,
            # or allow specific exe match unless exe is a generic runtime.
            if exe_lower in {"javaw.exe", "java.exe", "python.exe", "electron.exe"}:
                if exe_match and title_match:
                    return prof
            elif exe_match or title_match:
                return prof
        elif exe_match or title_match:
            return prof
    return None


def _get_foreground_window_info() -> tuple[int, str, str, tuple[int, int, int, int] | None]:
    """Return (hwnd, exe_name, title, client_bbox_screen_px)."""
    import win32api
    import win32gui
    import win32process

    hwnd = win32gui.GetForegroundWindow()
    if not hwnd:
        return 0, "", "", None
    title = win32gui.GetWindowText(hwnd) or ""
    exe_name = ""
    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        handle = win32api.OpenProcess(0x0410, False, pid)  # QUERY_INFORMATION | VM_READ
        try:
            exe_name = Path(win32process.GetModuleFileNameEx(handle, 0)).name.lower()
        finally:
            win32api.CloseHandle(handle)
    except Exception:  # noqa: BLE001
        exe_name = ""

    try:
        left, top, right, bottom = win32gui.GetClientRect(hwnd)
        if right - left < 64 or bottom - top < 64:
            return hwnd, exe_name, title, None
        x0, y0 = win32gui.ClientToScreen(hwnd, (left, top))
        x1, y1 = win32gui.ClientToScreen(hwnd, (right, bottom))
        return hwnd, exe_name, title, (x0, y0, x1, y1)
    except Exception:  # noqa: BLE001
        return hwnd, exe_name, title, None


def _is_vk_pressed(vk: int) -> bool:
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


def _get_cursor_pos() -> tuple[int, int]:
    class POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    pt = POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
    return int(pt.x), int(pt.y)


class EpisodeSessionWriter:
    """Buffers captured events & flushes completed episode directories to SQLite."""

    def __init__(
        self,
        *,
        profile: GameProfile,
        cfg: FlywheelConfig,
        db: FlywheelDB,
        max_events: int = 200,
    ) -> None:
        self.profile = profile
        self.cfg = cfg
        self.db = db
        self.max_events = max_events
        self.started_ts = int(time.time())
        self.episode_id = f"rec_{profile.game_id}_{self.started_ts}"
        self.ep_dir = cfg.raw_episodes_dir / profile.genre / profile.game_id / self.episode_id
        self.frames_dir = self.ep_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.events: list[dict[str, Any]] = []
        self._committed = False

    def add_event(
        self,
        *,
        ts_ms: int,
        img_before: Image.Image,
        img_after: Image.Image,
        action_dsl: str,
        tags: list[str],
    ) -> bool:
        seq = len(self.events)
        fb_rel = f"frames/ev_{seq:04d}_before.jpg"
        fa_rel = f"frames/ev_{seq:04d}_after.jpg"
        resize_and_save_jpeg(
            img_before,
            self.ep_dir / fb_rel,
            max_side=self.cfg.max_frame_side,
            quality=self.cfg.jpeg_quality,
        )
        resize_and_save_jpeg(
            img_after,
            self.ep_dir / fa_rel,
            max_side=self.cfg.max_frame_side,
            quality=self.cfg.jpeg_quality,
        )
        diff = compute_screen_diff(img_before, img_after)
        self.events.append(
            {
                "seq": seq,
                "ts_ms": ts_ms,
                "frame_before": fb_rel,
                "frame_after": fa_rel,
                "action_dsl": action_dsl,
                "screen_diff": diff,
                "step_mode": "instant",
                "tags": tags,
            }
        )
        return len(self.events) >= self.max_events

    def finalize(self) -> int:
        if self._committed or not self.events:
            if not self.events and self.ep_dir.exists():
                import shutil

                shutil.rmtree(self.ep_dir, ignore_errors=True)
            return 0
        self._committed = True
        meta = {
            "episode_id": self.episode_id,
            "source": "human_rec",
            "genre": self.profile.genre,
            "game_id": self.profile.game_id,
            "display_name": self.profile.display_name,
            "control_mode": self.profile.control_mode,
            "system_prompt_hint": self.profile.system_prompt_hint,
        }
        (self.ep_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (self.ep_dir / "events.jsonl").write_text(
            "\n".join(json.dumps(ev, ensure_ascii=False) for ev in self.events) + "\n",
            encoding="utf-8",
        )
        self.db.upsert_episode_with_events(
            episode_id=self.episode_id,
            source="human_rec",
            genre=self.profile.genre,
            game_id=self.profile.game_id,
            raw_dir=str(self.ep_dir),
            source_ref=f"human_rec:{self.episode_id}",
            meta=meta,
            events=self.events,
        )
        return len(self.events)


def record_whitelist_games(
    *,
    cfg: FlywheelConfig,
    db: FlywheelDB,
    stop_event: threading.Event | None = None,
    game_filter: list[str] | None = None,
    max_events_per_episode: int = 200,
    idle_unfocus_finalize_secs: float = 60.0,
) -> dict[str, int]:
    """Run non-intrusive whitelist recorder until stop_event is set or Ctrl+C."""
    enable_dpi_awareness()
    profiles = load_whitelist_profiles(cfg.config_dir)
    if game_filter:
        allow = set(game_filter)
        profiles = [p for p in profiles if p.game_id in allow]
    if not profiles:
        return {"episodes_recorded": 0, "events_recorded": 0}

    stop = stop_event or threading.Event()
    ring: deque[tuple[float, Image.Image]] = deque(maxlen=15)
    last_ring_capture = 0.0

    active_keys: dict[str, tuple[float, Image.Image]] = {}
    active_mouse: dict[str, tuple[float, int, int, Image.Image]] = {}
    pending_after: list[dict[str, Any]] = []

    writer: EpisodeSessionWriter | None = None
    last_active_time = time.monotonic()
    stats = {"episodes_recorded": 0, "events_recorded": 0}

    def closest_ring_frame(target_t: float, fallback: Image.Image) -> Image.Image:
        if not ring:
            return fallback
        best = min(ring, key=lambda item: abs(item[0] - target_t))
        return best[1]

    def flush_writer() -> None:
        nonlocal writer
        if writer is not None:
            cnt = writer.finalize()
            if cnt > 0:
                stats["episodes_recorded"] += 1
                stats["events_recorded"] += cnt
            writer = None
        pending_after.clear()
        active_keys.clear()
        active_mouse.clear()

    try:
        while not stop.is_set():
            now = time.monotonic()
            _, exe_name, title, bbox = _get_foreground_window_info()
            prof = match_window_profile(exe_name, title, profiles) if bbox else None

            if prof is None or bbox is None:
                if writer is not None and (now - last_active_time) >= idle_unfocus_finalize_secs:
                    flush_writer()
                time.sleep(0.25)
                continue

            last_active_time = now
            if writer is None or writer.profile.game_id != prof.game_id:
                flush_writer()
                writer = EpisodeSessionWriter(
                    profile=prof, cfg=cfg, db=db, max_events=max_events_per_episode
                )

            # 5 Hz client-area ring buffer
            if (now - last_ring_capture) >= 0.20:
                try:
                    snap = ImageGrab.grab(bbox=bbox, all_screens=True)
                    ring.append((now, snap))
                    last_ring_capture = now
                except Exception:  # noqa: BLE001
                    time.sleep(0.1)
                    continue

            # Finalize any delayed after-frames ready (>= 300ms post action release)
            still_pending: list[dict[str, Any]] = []
            for item in pending_after:
                if now >= item["capture_after_t"] and ring:
                    after_img = ring[-1][1]
                    full = writer.add_event(
                        ts_ms=item["ts_ms"],
                        img_before=item["before_img"],
                        img_after=after_img,
                        action_dsl=item["action_dsl"],
                        tags=item["tags"],
                    )
                    if full:
                        flush_writer()
                        break
                else:
                    still_pending.append(item)
            pending_after = still_pending
            if writer is None:
                continue

            # Poll 30Hz keyboard/mouse state transitions
            x0, y0, x1, y1 = bbox
            w, h = x1 - x0, y1 - y0
            latest_img = ring[-1][1] if ring else None

            # Mouse buttons inside client rect
            cx, cy = _get_cursor_pos()
            in_client = x0 <= cx <= x1 and y0 <= cy <= y1
            for vk, btn in TRACKED_MOUSE_VKS.items():
                pressed = _is_vk_pressed(vk)
                if pressed and btn not in active_mouse and in_client and latest_img is not None:
                    active_mouse[btn] = (now, cx - x0, cy - y0, closest_ring_frame(now, latest_img))
                elif not pressed and btn in active_mouse:
                    t_down, rx1, ry1, before_img = active_mouse.pop(btn)
                    rx2 = max(0, min(w, cx - x0))
                    ry2 = max(0, min(h, cy - y0))
                    nx1, ny1 = normalize_point(rx1, ry1, w, h)
                    nx2, ny2 = normalize_point(rx2, ry2, w, h)
                    if math.hypot(rx2 - rx1, ry2 - ry1) >= 15.0:
                        dsl = format_drag_action(nx1, ny1, nx2, ny2)
                        tags = ["human_rec", "mouse", "drag"]
                    else:
                        dsl = format_click_action(nx1, ny1, button=btn)
                        tags = ["human_rec", "mouse", btn]
                    pending_after.append(
                        {
                            "ts_ms": int((now - writer.started_ts) * 1000),
                            "before_img": before_img,
                            "capture_after_t": now + 0.30,
                            "action_dsl": dsl,
                            "tags": tags,
                        }
                    )

            # Keyboard keys
            released_keys: list[tuple[str, float, Image.Image]] = []
            for vk in TRACKED_KEY_VKS:
                key_name = VK_TO_KEY[vk]
                pressed = _is_vk_pressed(vk)
                if pressed and key_name not in active_keys and latest_img is not None:
                    active_keys[key_name] = (now, closest_ring_frame(now, latest_img))
                elif not pressed and key_name in active_keys:
                    t_down, before_img = active_keys.pop(key_name)
                    released_keys.append((key_name, t_down, before_img))

            if released_keys:
                if len(released_keys) > 1:
                    earliest = min(released_keys, key=lambda item: item[1])
                    dur_ms = int((now - earliest[1]) * 1000)
                    dsl = format_keys_action([k for k, _, _ in released_keys], duration_ms=max(150, dur_ms))
                    before_img = earliest[2]
                else:
                    k, t_down, before_img = released_keys[0]
                    dur_ms = int((now - t_down) * 1000)
                    # Check if another key is still simultaneously held
                    simultaneous = [ok for ok, (ot, _) in active_keys.items() if now - ot >= 0.08]
                    if simultaneous:
                        dsl = format_keys_action([k, *simultaneous], duration_ms=max(150, dur_ms))
                    else:
                        dsl = format_key_action(k, hold_ms=dur_ms if dur_ms >= 180 else 0)
                pending_after.append(
                    {
                        "ts_ms": int(time.time() * 1000),
                        "before_img": before_img,
                        "capture_after_t": now + 0.30,
                        "action_dsl": dsl,
                        "tags": ["human_rec", "keyboard"],
                    }
                )

            time.sleep(0.033)
    except KeyboardInterrupt:
        pass
    finally:
        flush_writer()

    return stats
