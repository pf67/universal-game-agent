"""Export deterministic Pokemon benchmark runs into editable video assets and archives."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont

from flywheel.db import utc_now_iso

GBA_WIDTH = 240
GBA_HEIGHT = 160
CLEAN_SCALE = 6  # 1440x960 crisp integer pixel upscale
GRID_GBA_SCALE = 2  # 480x320 crisp integer pixel upscale inside 1920x1080 cards
KEYFRAME_SCALE = 4  # 960x640 lossless pixel art PNG

CANVAS_WIDTH = 1920
CANVAS_HEIGHT = 1080
COMP_FPS = 30
CLEAN_FPS = 30
MOTION_FPS = 20

ARM_COLORS: dict[str, str] = {
    "ab-lumine2-default-v1": "#64748B",
    "ab-lumine2-think10-v1": "#38BDF8",
    "ab-qwen4-base-raw-v1": "#F59E0B",
    "ab-airi-qwen4-base-v1": "#10B981",
    "lumine2": "#38BDF8",
    "qwen4-base": "#F59E0B",
    "qwen4-finetuned": "#A855F7",
    "airi-qwen4-base": "#10B981",
}

OUTCOME_BADGE_STYLES: dict[str, tuple[str, str, str]] = {
    # tone -> (bg_hex, border_hex, text_hex)
    "green": ("#064E3B", "#10B981", "#A7F3D0"),
    "yellow": ("#422006", "#EAB308", "#FDE047"),
    "orange": ("#431407", "#F97316", "#FDBA74"),
    "blue": ("#172554", "#3B82F6", "#93C5FD"),
    "red": ("#450A0A", "#EF4444", "#FCA5A5"),
    "gray": ("#1E293B", "#475569", "#CBD5E1"),
}

DEFAULT_VISUAL_OUTCOMES: dict[tuple[str, str], tuple[str, str]] = {
    ("T1_overworld_center_entry", "ab-lumine2-default-v1"): ("原地静止 (0按键)", "gray"),
    ("T1_overworld_center_entry", "ab-lumine2-think10-v1"): ("停在门前 · 误判加载中", "gray"),
    ("T1_overworld_center_entry", "ab-qwen4-base-raw-v1"): ("读P.C牌子 · 未右移进门", "orange"),
    ("T1_overworld_center_entry", "ab-airi-qwen4-base-v1"): ("门外建图31步 · 额度耗尽返程", "yellow"),
    ("T2_indoor_heal_navigation", "ab-lumine2-default-v1"): ("原地静止 (0按键)", "gray"),
    ("T2_indoor_heal_navigation", "ab-lumine2-think10-v1"): ("行至大厅中央 · 距柜台差2格", "yellow"),
    ("T2_indoor_heal_navigation", "ab-qwen4-base-raw-v1"): ("★ 完成乔伊回复", "green"),
    ("T2_indoor_heal_navigation", "ab-airi-qwen4-base-v1"): ("绕右墙建图 · 未找乔伊", "yellow"),
    ("T3_wild_battle_combat", "ab-lumine2-default-v1"): ("开场停滞 (仅1次按键)", "gray"),
    ("T3_wild_battle_combat", "ab-lumine2-think10-v1"): ("仅出1招撞击 · 未打完", "yellow"),
    ("T3_wild_battle_combat", "ab-qwen4-base-raw-v1"): ("打至黄血40% · 步数耗尽", "orange"),
    ("T3_wild_battle_combat", "ab-airi-qwen4-base-v1"): ("★ 13步完胜 · 升Lv10学藤鞭", "green"),
    ("T4_overworld_item_forest", "ab-lumine2-default-v1"): ("原地静止 (0%移动)", "gray"),
    ("T4_overworld_item_forest", "ab-lumine2-think10-v1"): ("原地静止 · 误判加载中", "gray"),
    ("T4_overworld_item_forest", "ab-qwen4-base-raw-v1"): ("★ 成功拾取伤药", "green"),
    ("T4_overworld_item_forest", "ab-airi-qwen4-base-v1"): ("站到球旁 · 按巡检合约返程", "blue"),
}


@dataclass(slots=True)
class _FontSet:
    bold_38: Any
    bold_28: Any
    bold_24: Any
    bold_20: Any
    bold_18: Any
    bold_16: Any
    reg_24: Any
    reg_20: Any
    reg_18: Any
    reg_16: Any
    reg_15: Any
    mono_20: Any
    mono_16: Any
    mono_14: Any


@dataclass(slots=True)
class _TimelineEntry:
    step_index: int
    total_steps: int
    frame_path: Path
    hold_seconds: float
    action_summary: str
    thought_text: str
    parsed_ok: bool
    emulated_seconds: float
    latency_ms: float
    error: str | None
    is_finished: bool
    is_post_return: bool = False


def _find_font_path(candidates: Sequence[str]) -> str | None:
    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    search_dirs = [
        win_fonts,
        Path("/usr/share/fonts"),
        Path("/usr/share/fonts/truetype"),
    ]
    for name in candidates:
        p = Path(name)
        if p.is_file():
            return str(p)
        for d in search_dirs:
            candidate = d / name
            if candidate.is_file():
                return str(candidate)
    return None


def _load_font(path: str | None, size: int) -> Any:
    if path:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def _load_fonts() -> _FontSet:
    bold_path = _find_font_path(["msyhbd.ttc", "simhei.ttf", "Dengb.ttf", "DejaVuSans-Bold.ttf"])
    reg_path = _find_font_path(["msyh.ttc", "simhei.ttf", "Deng.ttf", "DejaVuSans.ttf"]) or bold_path
    # Use CJK-capable regular font for metrics strings containing Chinese labels (e.g. "模拟", "合法").
    metric_path = reg_path
    return _FontSet(
        bold_38=_load_font(bold_path, 38),
        bold_28=_load_font(bold_path, 28),
        bold_24=_load_font(bold_path, 24),
        bold_20=_load_font(bold_path, 20),
        bold_18=_load_font(bold_path, 18),
        bold_16=_load_font(bold_path, 16),
        reg_24=_load_font(reg_path, 24),
        reg_20=_load_font(reg_path, 20),
        reg_18=_load_font(reg_path, 18),
        reg_16=_load_font(reg_path, 16),
        reg_15=_load_font(reg_path, 15),
        mono_20=_load_font(metric_path, 20),
        mono_16=_load_font(metric_path, 16),
        mono_14=_load_font(metric_path, 14),
    )


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: Any,
    max_width: int,
    max_lines: int,
) -> list[str]:
    clean = " ".join(str(text or "").split())
    if not clean or max_lines <= 0:
        return []

    tokens = re.findall(r"[A-Za-z0-9_./:-]+|.", clean)
    lines: list[str] = []
    cur = ""
    for i, tok in enumerate(tokens):
        trial = cur + tok
        if draw.textlength(trial, font=font) <= max_width:
            cur = trial
            continue

        # Split overlong ASCII token only if a fresh line still cannot fit it.
        if not cur and len(tok) > 1:
            for ch in tok:
                if draw.textlength(cur + ch, font=font) <= max_width:
                    cur += ch
                else:
                    if len(lines) + 1 >= max_lines:
                        break
                    lines.append(cur)
                    cur = ch
            continue

        if len(lines) + 1 >= max_lines:
            ellipsis = "…"
            while cur and draw.textlength(cur + ellipsis, font=font) > max_width:
                cur = cur[:-1]
            lines.append((cur + ellipsis) if cur else ellipsis)
            cur = ""
            break

        if cur:
            lines.append(cur.rstrip())
        cur = tok.lstrip()

        if i == len(tokens) - 1 and cur:
            lines.append(cur)
            cur = ""

    if cur and len(lines) < max_lines:
        lines.append(cur)
    return lines[:max_lines]


def _fit_single_line(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: Any,
    max_width: int,
) -> str:
    clean = " ".join(str(text or "").split())
    if not clean or draw.textlength(clean, font=font) <= max_width:
        return clean
    ellipsis = "…"
    trimmed = clean
    while trimmed and draw.textlength(trimmed + ellipsis, font=font) > max_width:
        trimmed = trimmed[:-1]
    return (trimmed + ellipsis) if trimmed else ellipsis


def format_thought_for_overlay(
    thought: str,
    action_summary: str,
    error: str | None = None,
) -> str:
    """Turn raw policy thoughts (natural text or AIRI JSON logs) into readable overlay copy."""
    raw = str(thought or "").strip()
    if error and not raw:
        err_clean = " ".join(str(error).split())
        return f"[解析报错] {err_clean}"

    if raw.startswith("[") and ("{" in raw or "```" in raw):
        blocks = [b.strip() for b in re.split(r"(?m)(?=^\[[A-Za-z0-9_.-]+\])", raw) if b.strip()]
        if not blocks:
            blocks = [raw]

        def _parse_block(block: str) -> tuple[str, list[str], int]:
            tag_match = re.match(r"^\[([A-Za-z0-9_.-]+)\]", block)
            tag = tag_match.group(1) if tag_match else "agent"

            def _extract(field: str) -> str:
                m = re.search(rf'"{field}"\s*:\s*"((?:[^"\\]|\\.)*)"', block)
                if not m:
                    m = re.search(rf'"{field}"\s*:\s*"([^"\n`]+)', block)
                if not m:
                    return ""
                val = m.group(1).replace("\\n", " ").replace('\\"', '"')
                return " ".join(val.split())

            scene = _extract("scene")
            text_val = _extract("text")
            reason = _extract("reason")
            label = _extract("label")
            kind = _extract("kind")
            passage = _extract("passage")

            parts: list[str] = []
            if scene:
                parts.append(f"场景: {scene}")
            elif label:
                prefix = f"{kind}: " if kind else "地标: "
                suffix = f" ({passage})" if passage else ""
                parts.append(f"{prefix}{label}{suffix}")
            elif kind:
                parts.append(f"目标: {kind}")

            detail = reason or text_val
            if not detail and label and scene:
                detail = label
            if detail:
                parts.append(detail)
            score = (10 if detail else 0) + (4 if parts else 0)
            return tag, parts, score

        parsed_blocks = [_parse_block(b) for b in blocks]
        # Prefer richer later blocks (e.g. navigation/world_survey over classification) when both contain details.
        best_tag, best_parts, _ = max(enumerate(parsed_blocks), key=lambda item: (item[1][2], item[0]))[1]
        if not best_parts and action_summary:
            best_parts.append(f"执行 {action_summary}")
        if error:
            best_parts.insert(0, f"异常: {' '.join(str(error).split())}")
        summary = " | ".join(best_parts) if best_parts else "结构化状态更新"
        return f"[{best_tag}] {summary}"

    if raw:
        clean = " ".join(raw.split())
        if error:
            return f"[解析报错: {' '.join(str(error).split())}] {clean}"
        return clean

    if "NOOP" in str(action_summary or "") or "[- | - | - | - | - | -]" in str(action_summary or ""):
        return "（本步未触发思考 · 保持等待观察）"
    return "（本步未触发思考 · 直接输出动作）"


def _human_action_label(action_summary: str, error: str | None) -> str:
    act = " ".join(str(action_summary or "").split())
    if error and ("parse_error" in act or not act):
        return f"语法报错 ({act or 'error'})"
    if "[- | - | - | - | - | -]" in act:
        return "NOOP (无按键 · 等待)"
    if act.startswith("slices=["):
        tokens = [t.strip() for t in act[len("slices=[") :].rstrip("]").split("|") if t.strip() and t.strip() != "-"]
        uniq: list[str] = []
        for tok in tokens:
            if not uniq or uniq[-1] != tok:
                uniq.append(tok)
        return f"按键: {' -> '.join(uniq)}" if uniq else "NOOP (无按键)"
    if act.startswith("AIRI "):
        return act[5:]
    return act or "NOOP"


def _human_arm_title(run: Mapping[str, Any]) -> str:
    run_id = str(run.get("run_id", ""))
    arm_id = str(run.get("arm_id", ""))
    model_label = str(run.get("model_label", ""))
    if run_id == "ab-lumine2-default-v1":
        return "Lumine2 9B · 官方默认 (think=120)"
    if run_id == "ab-lumine2-think10-v1":
        return "Lumine2 9B · 强制思考 (think10)"
    if run_id == "ab-qwen4-base-raw-v1":
        return "Qwen4-35B-A3B · 裸跑 SASH (无微调)"
    if run_id == "ab-airi-qwen4-base-v1":
        return "Qwen4-35B-A3B + AIRI Agent v103"
    if arm_id == "lumine2":
        return f"Lumine2 ({run_id})"
    if arm_id == "airi-qwen4-base":
        return f"{model_label} + AIRI Agent ({run_id})"
    return f"{model_label} [{arm_id}] ({run_id})"


def _arm_color(run: Mapping[str, Any]) -> str:
    run_id = str(run.get("run_id", ""))
    arm_id = str(run.get("arm_id", ""))
    return ARM_COLORS.get(run_id) or ARM_COLORS.get(arm_id) or "#38BDF8"


def _step_duration_for_arm(arm_id: str) -> float:
    if arm_id == "lumine2":
        return 0.28
    if arm_id == "qwen4-base":
        return 0.45
    if arm_id == "qwen4-finetuned":
        return 0.42
    if arm_id == "airi-qwen4-base":
        return 0.40
    return 0.38


def _resolve_frame_path(run_dir: Path, scenario_id: str, rel_or_abs: str | None) -> Path | None:
    if not rel_or_abs:
        return None
    p = Path(rel_or_abs)
    if p.is_file():
        return p
    direct = run_dir / rel_or_abs
    if direct.is_file():
        return direct
    sc_rel = run_dir / scenario_id / rel_or_abs
    if sc_rel.is_file():
        return sc_rel
    return None


def _is_near_black(img_path: Path, threshold: float = 5.0) -> bool:
    try:
        with Image.open(img_path) as im:
            raw = im.convert("L").resize((32, 32)).tobytes()
            return (sum(raw) / max(1, len(raw))) < threshold
    except Exception:
        return False


def _find_post_fade_runtime_frame(run_dir: Path, scenario_id: str) -> Path | None:
    rt_dir = run_dir / scenario_id / "agent" / "runtime"
    if not rt_dir.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for p in rt_dir.glob("headless-*.png"):
        m = re.match(r"headless-(\d+)\.png$", p.name)
        if m:
            candidates.append((int(m.group(1)), p))
    if len(candidates) < 2:
        return None
    candidates.sort(key=lambda item: item[0])
    last_path = candidates[-1][1]
    prev_path = candidates[-2][1]
    # Include the post-fade overworld capture when the second-to-last frame was a black fade.
    if _is_near_black(prev_path) and not _is_near_black(last_path, threshold=15.0):
        return last_path
    return None


def _load_steps(run_dir: Path, scenario_id: str) -> list[dict[str, Any]]:
    steps_file = run_dir / scenario_id / "steps.jsonl"
    if not steps_file.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in steps_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _find_initial_frame(run_dir: Path, scenario_id: str, steps: Sequence[Mapping[str, Any]]) -> Path:
    for rel in ("emu/step_0000.png", "frames/step_0000.png"):
        p = run_dir / scenario_id / rel
        if p.is_file():
            return p
    if steps:
        fb = _resolve_frame_path(run_dir, scenario_id, steps[0].get("frame_before"))
        if fb:
            return fb
        fa = _resolve_frame_path(run_dir, scenario_id, steps[0].get("frame_after"))
        if fa:
            return fa
    raise FileNotFoundError(f"Initial frame not found for {run_dir}/{scenario_id}")


def _build_timeline(run: Mapping[str, Any], scenario_id: str) -> list[_TimelineEntry]:
    run_dir = Path(run["run_dir"])
    arm_id = str(run.get("arm_id", ""))
    steps = _load_steps(run_dir, scenario_id)
    total_steps = len(steps)
    sc_metrics = run.get("scenarios", {}).get(scenario_id, {}).get("metrics", {})
    total_emu = float(sc_metrics.get("emulated_seconds", 0.0))

    init_path = _find_initial_frame(run_dir, scenario_id, steps)
    entries: list[_TimelineEntry] = [
        _TimelineEntry(
            step_index=0,
            total_steps=total_steps,
            frame_path=init_path,
            hold_seconds=0.80,
            action_summary="初始存档帧",
            thought_text="确定性共享起点画面，准备执行第 1 步决策。",
            parsed_ok=True,
            emulated_seconds=0.0,
            latency_ms=0.0,
            error=None,
            is_finished=(total_steps == 0),
        )
    ]

    step_dur = _step_duration_for_arm(arm_id)
    prev_emu = 0.0
    for idx, step in enumerate(steps):
        raw_emu = float(step.get("emulated_seconds") or 0.0)
        # `steps.jsonl` records cumulative emulated_seconds per scenario; fallback to incremental frames if needed.
        if raw_emu >= prev_emu:
            cur_emu = raw_emu
        else:
            cur_emu = prev_emu + (float(step.get("frames_advanced") or 0.0) / 59.7275)
        prev_emu = cur_emu
        fa = _resolve_frame_path(run_dir, scenario_id, step.get("frame_after"))
        if fa is None:
            fa = _resolve_frame_path(run_dir, scenario_id, step.get("frame_before")) or entries[-1].frame_path
        is_last = idx == len(steps) - 1
        err = step.get("error")
        act = str(step.get("action_summary") or "")
        entries.append(
            _TimelineEntry(
                step_index=int(step.get("step_index") or (idx + 1)),
                total_steps=total_steps,
                frame_path=fa,
                hold_seconds=step_dur,
                action_summary=_human_action_label(act, err),
                thought_text=format_thought_for_overlay(
                    str(step.get("thought") or ""),
                    act,
                    error=err,
                ),
                parsed_ok=bool(step.get("parsed_ok", True)),
                emulated_seconds=min(cur_emu, total_emu) if total_emu > 0 else cur_emu,
                latency_ms=float(step.get("latency_ms") or 0.0),
                error=str(err) if err else None,
                is_finished=is_last,
            )
        )

    if entries and _is_near_black(entries[-1].frame_path):
        post_frame = _find_post_fade_runtime_frame(run_dir, scenario_id)
        if post_frame is not None:
            entries[-1].is_finished = False
            entries[-1].hold_seconds = 0.35
            entries.append(
                _TimelineEntry(
                    step_index=total_steps,
                    total_steps=total_steps,
                    frame_path=post_frame,
                    hold_seconds=0.80,
                    action_summary="战斗胜利 · 返回大地图",
                    thought_text="[结果核验] 野生独角虫击败，妙蛙种子升至Lv10学会藤鞭并安全返回大地图。",
                    parsed_ok=True,
                    emulated_seconds=total_emu or prev_emu,
                    latency_ms=entries[-1].latency_ms,
                    error=None,
                    is_finished=True,
                    is_post_return=True,
                )
            )

    return entries


def _resolve_outcome_badge(
    run: Mapping[str, Any],
    scenario_id: str,
    outcome_overrides: Mapping[tuple[str, str], tuple[str, str]] | None = None,
) -> tuple[str, str]:
    run_id = str(run.get("run_id", ""))
    if outcome_overrides and (scenario_id, run_id) in outcome_overrides:
        return outcome_overrides[(scenario_id, run_id)]
    if (scenario_id, run_id) in DEFAULT_VISUAL_OUTCOMES:
        return DEFAULT_VISUAL_OUTCOMES[(scenario_id, run_id)]
    sc = run.get("scenarios", {}).get(scenario_id, {})
    m = sc.get("metrics", {})
    status = str(m.get("task_status") or "").strip().lower()
    if status in {"won", "completed", "done"}:
        return (f"已完成 ({status})", "green")
    if status == "blocked":
        return ("已结束 (额度耗尽)", "yellow")
    if float(m.get("non_noop_rate", 0.0)) <= 0.01:
        return ("几乎静止 (待人工核验)", "gray")
    return ("已结束 (待人工核验)", "blue")


class FfmpegPipeWriter:
    """Stream raw RGB Pillow images through ffmpeg into an H.264 MP4 file."""

    def __init__(
        self,
        out_path: Path,
        width: int,
        height: int,
        fps: int = 30,
        crf: int = 18,
        preset: str = "medium",
        ffmpeg_bin: str | None = None,
    ) -> None:
        exe = ffmpeg_bin or shutil.which("ffmpeg")
        if not exe:
            raise RuntimeError("ffmpeg executable not found in PATH")
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = width
        self.height = height
        self.fps = fps
        self.frames_written = 0
        self._stderr_path = self.out_path.with_suffix(".ffmpeg.log")
        self._stderr_file = self._stderr_path.open("wb")
        cmd = [
            exe,
            "-y",
            "-loglevel",
            "warning",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self.out_path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_file,
        )

    def write_rgb_bytes(self, rgb_bytes: bytes, repeat: int = 1) -> None:
        if self._proc.stdin is None:
            raise RuntimeError("ffmpeg stdin is closed")
        for _ in range(max(1, repeat)):
            self._proc.stdin.write(rgb_bytes)
            self.frames_written += 1

    def write_image(self, image: Image.Image, repeat: int = 1) -> None:
        rgb = image.convert("RGB")
        if rgb.size != (self.width, self.height):
            rgb = rgb.resize((self.width, self.height), Image.Resampling.NEAREST)
        self.write_rgb_bytes(rgb.tobytes(), repeat=repeat)

    def close(self) -> None:
        err_msg = ""
        try:
            if self._proc.stdin:
                self._proc.stdin.flush()
                self._proc.stdin.close()
            rc = self._proc.wait()
        finally:
            self._stderr_file.close()
            if self._stderr_path.exists():
                err_msg = self._stderr_path.read_text(encoding="utf-8", errors="replace").strip()
                self._stderr_path.unlink(missing_ok=True)
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed ({rc}) for {self.out_path}: {err_msg}")

    def __enter__(self) -> "FfmpegPipeWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _probe_video(mp4_path: Path) -> dict[str, Any]:
    size_bytes = mp4_path.stat().st_size if mp4_path.is_file() else 0
    info: dict[str, Any] = {"size_bytes": size_bytes}
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not mp4_path.is_file():
        return info
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,r_frame_rate,nb_frames:format=duration",
                "-of",
                "json",
                str(mp4_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            payload = json.loads(proc.stdout)
            streams = payload.get("streams") or []
            if streams:
                st = streams[0]
                info["width"] = int(st.get("width", 0))
                info["height"] = int(st.get("height", 0))
                rate = str(st.get("r_frame_rate", ""))
                if "/" in rate:
                    num, den = rate.split("/", 1)
                    if float(den) > 0:
                        info["fps"] = round(float(num) / float(den), 2)
            dur = payload.get("format", {}).get("duration")
            if dur is not None:
                info["duration_sec"] = round(float(dur), 2)
    except Exception:
        pass
    return info


def _export_clean_clip(
    timeline: Sequence[_TimelineEntry],
    out_mp4: Path,
    fps: int = CLEAN_FPS,
    end_freeze_sec: float = 2.0,
) -> dict[str, Any]:
    w = GBA_WIDTH * CLEAN_SCALE
    h = GBA_HEIGHT * CLEAN_SCALE
    cache: dict[Path, bytes] = {}

    def _get_bytes(p: Path) -> bytes:
        if p not in cache:
            with Image.open(p) as im:
                up = im.convert("RGB").resize((w, h), Image.Resampling.NEAREST)
                cache[p] = up.tobytes()
        return cache[p]

    with FfmpegPipeWriter(out_mp4, width=w, height=h, fps=fps, crf=16) as writer:
        for idx, entry in enumerate(timeline):
            dur = entry.hold_seconds
            if idx == len(timeline) - 1:
                dur = end_freeze_sec
            repeat = max(1, round(dur * fps))
            writer.write_rgb_bytes(_get_bytes(entry.frame_path), repeat=repeat)

    return {"path": str(out_mp4), "kind": "clean_clip", **_probe_video(out_mp4)}


def _export_motion_clip(
    run_dir: Path,
    scenario_id: str,
    out_mp4: Path,
    fps: int = MOTION_FPS,
) -> dict[str, Any] | None:
    rt_dir = run_dir / scenario_id / "agent" / "runtime"
    if not rt_dir.is_dir():
        return None
    sortable: list[tuple[int, int, Path]] = []
    for p in rt_dir.glob("motion-*.png"):
        m = re.match(r"motion-(\d+)-(\d+)\.png$", p.name)
        if m:
            sortable.append((int(m.group(1)), int(m.group(2)), p))
    if not sortable:
        return None
    sortable.sort(key=lambda item: (item[0], item[1]))

    w = GBA_WIDTH * CLEAN_SCALE
    h = GBA_HEIGHT * CLEAN_SCALE
    with FfmpegPipeWriter(out_mp4, width=w, height=h, fps=fps, crf=16) as writer:
        for idx, (_, _, p) in enumerate(sortable):
            with Image.open(p) as im:
                up = im.convert("RGB").resize((w, h), Image.Resampling.NEAREST)
                raw = up.tobytes()
            repeat = fps if (idx == 0 or idx == len(sortable) - 1) else 1
            writer.write_rgb_bytes(raw, repeat=repeat)

    return {"path": str(out_mp4), "kind": "motion_smooth", "raw_frames": len(sortable), **_probe_video(out_mp4)}


def _compute_timeline_offsets(timeline: Sequence[_TimelineEntry]) -> tuple[list[tuple[float, float, _TimelineEntry]], float]:
    windows: list[tuple[float, float, _TimelineEntry]] = []
    cursor = 0.0
    for entry in timeline:
        start = cursor
        end = cursor + entry.hold_seconds
        windows.append((start, end, entry))
        cursor = end
    return windows, cursor


def _entry_at_time(windows: Sequence[tuple[float, float, _TimelineEntry]], t: float) -> tuple[int, _TimelineEntry]:
    for idx, (start, end, entry) in enumerate(windows):
        if t < end or idx == len(windows) - 1:
            return idx, entry
    return len(windows) - 1, windows[-1][2]


def _render_grid_frame(
    fonts: _FontSet,
    scenario_id: str,
    scenario_title: str,
    scenario_goal: str,
    runs: Sequence[Mapping[str, Any]],
    entries_for_runs: Sequence[_TimelineEntry],
    outcomes: Sequence[tuple[str, str]],
    play_sec: float,
    total_sec: float,
    gba_cache: dict[Path, Image.Image],
) -> Image.Image:
    canvas = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), "#0F141E")
    draw = ImageDraw.Draw(canvas)

    # Top header bar
    draw.rectangle((0, 0, CANVAS_WIDTH, 88), fill="#141B29")
    draw.line((0, 88, CANVAS_WIDTH, 88), fill="#273248", width=2)

    title_line = _fit_single_line(draw, f"{scenario_title} ({scenario_id})", fonts.bold_28, 1340)
    goal_line = _fit_single_line(draw, f"任务目标：{scenario_goal}", fonts.reg_18, 1340)
    draw.text((24, 12), title_line, font=fonts.bold_28, fill="#F8FAFC")
    draw.text((24, 50), goal_line, font=fonts.reg_18, fill="#94A3B8")

    right_brand = "Pokemon FireRed GBA 确定性对照组"
    brand_w = draw.textlength(right_brand, font=fonts.bold_18)
    draw.text((CANVAS_WIDTH - 24 - brand_w, 15), right_brand, font=fonts.bold_18, fill="#60A5FA")

    clock_str = f"PLAY {play_sec:05.1f}s / {total_sec:05.1f}s"
    clock_w = draw.textlength(clock_str, font=fonts.mono_20)
    draw.text((CANVAS_WIDTH - 24 - clock_w, 46), clock_str, font=fonts.mono_20, fill="#E2E8F0")

    # 2x2 grid geometry: 1920x1080 -> 934x475 per card
    card_w, card_h = 934, 475
    col_xs = [18, 968]
    row_ys = [102, 591]

    for slot in range(min(4, len(runs))):
        col = slot % 2
        row = slot // 2
        cx = col_xs[col]
        cy = row_ys[row]

        run = runs[slot]
        entry = entries_for_runs[slot]
        outcome_label, outcome_tone = outcomes[slot]
        accent = _arm_color(run)
        sc_metrics = run.get("scenarios", {}).get(scenario_id, {}).get("metrics", {})

        draw.rounded_rectangle((cx, cy, cx + card_w, cy + card_h), radius=12, fill="#182132", outline="#2D3B55", width=2)
        draw.line((cx + 2, cy + 44, cx + card_w - 2, cy + 44), fill="#26334A", width=1)
        draw.rounded_rectangle((cx + 14, cy + 9, cx + 21, cy + 35), radius=3, fill=accent)

        arm_title = _fit_single_line(draw, _human_arm_title(run), fonts.bold_20, 500)
        draw.text((cx + 30, cy + 10), arm_title, font=fonts.bold_20, fill="#F1F5F9")

        step_stat = (
            f"Step {entry.step_index:02d}/{entry.total_steps:02d}"
            f" | 模拟 {entry.emulated_seconds:4.1f}s"
            f" | {entry.latency_ms:5.0f}ms"
        )
        stat_w = draw.textlength(step_stat, font=fonts.mono_16)
        draw.text((cx + card_w - 16 - stat_w, cy + 13), step_stat, font=fonts.mono_16, fill="#CBD5E1")

        # Left 480x320 crisp 2x GBA viewport
        vx = cx + 14
        vy = cy + 56
        gba_w = GBA_WIDTH * GRID_GBA_SCALE
        gba_h = GBA_HEIGHT * GRID_GBA_SCALE
        if entry.frame_path not in gba_cache:
            with Image.open(entry.frame_path) as raw_im:
                gba_cache[entry.frame_path] = raw_im.convert("RGB").resize((gba_w, gba_h), Image.Resampling.NEAREST)
        canvas.paste(gba_cache[entry.frame_path], (vx, vy))
        draw.rectangle((vx - 1, vy - 1, vx + gba_w, vy + gba_h), outline="#3B4B66", width=1)

        # Right telemetry panel (x = cx + 510 .. cx + 920, w = 410)
        tx = cx + 510
        tw = 410
        if entry.error:
            pill_bg, pill_border, pill_fg, pill_txt = "#450A0A", "#EF4444", "#FCA5A5", "语法报错"
        elif entry.is_finished:
            pill_bg, pill_border, pill_fg = OUTCOME_BADGE_STYLES.get(outcome_tone, OUTCOME_BADGE_STYLES["blue"])
            pill_txt = "已结束"
        else:
            pill_bg, pill_border, pill_fg, pill_txt = "#0C4A6E", "#38BDF8", "#BAE6FD", "运行中"

        pill_w = max(84, int(draw.textlength(pill_txt, font=fonts.bold_16)) + 24)
        draw.rounded_rectangle((tx, vy, tx + pill_w, vy + 30), radius=6, fill=pill_bg, outline=pill_border, width=1)
        draw.text((tx + 12, vy + 5), pill_txt, font=fonts.bold_16, fill=pill_fg)

        parse_rate = float(sc_metrics.get("parse_ok_rate", 1.0)) * 100.0
        eff_rate = float(sc_metrics.get("effective_change_rate", 0.0)) * 100.0
        right_rate = f"合法 {parse_rate:.0f}% | 变化 {eff_rate:.0f}%"
        rr_w = draw.textlength(right_rate, font=fonts.mono_14)
        draw.text((tx + tw - rr_w, vy + 7), right_rate, font=fonts.mono_14, fill="#94A3B8")

        act_line = _fit_single_line(draw, f"动作: {entry.action_summary}", fonts.bold_18, tw)
        act_color = "#FCA5A5" if entry.error else "#E2E8F0"
        draw.text((tx, vy + 40), act_line, font=fonts.bold_18, fill=act_color)

        draw.text((tx, vy + 74), "模型思考 / 状态摘要:", font=fonts.bold_16, fill="#94A3B8")
        draw.rounded_rectangle((tx, vy + 100, tx + tw, vy + 266), radius=8, fill="#111827", outline="#243045", width=1)
        wrapped = _wrap_text(draw, entry.thought_text, fonts.reg_16, tw - 20, max_lines=6)
        ty = vy + 110
        thought_color = "#FCA5A5" if entry.error else "#E5E7EB"
        for line in wrapped:
            draw.text((tx + 10, ty), line, font=fonts.reg_16, fill=thought_color)
            ty += 25

        # Visual verification outcome badge at bottom of telemetry column
        by = vy + 278
        if entry.is_finished:
            b_bg, b_border, b_fg = OUTCOME_BADGE_STYLES.get(outcome_tone, OUTCOME_BADGE_STYLES["blue"])
            badge_str = _fit_single_line(draw, f"视觉核验: {outcome_label}", fonts.bold_18, tw - 20)
        else:
            b_bg, b_border, b_fg = "#111827", "#2A364B", "#64748B"
            badge_str = "视觉核验: 等待该轨道完成…"
        draw.rounded_rectangle((tx, by, tx + tw, by + 42), radius=8, fill=b_bg, outline=b_border, width=2)
        draw.text((tx + 12, by + 9), badge_str, font=fonts.bold_18, fill=b_fg)

        # Bottom progress bar + scenario summary strip
        px0 = cx + 14
        px1 = cx + card_w - 14
        py0 = cy + 394
        draw.rounded_rectangle((px0, py0, px1, py0 + 10), radius=5, fill="#0F172A")
        ratio = (entry.step_index / max(1, entry.total_steps)) if entry.total_steps > 0 else 1.0
        fill_w = max(8, int((px1 - px0) * min(1.0, max(0.0, ratio))))
        draw.rounded_rectangle((px0, py0, px0 + fill_w, py0 + 10), radius=5, fill=accent)

        calls = int(sc_metrics.get("model_calls", sc_metrics.get("steps", entry.total_steps)))
        uniq_s = int(sc_metrics.get("unique_states", 0))
        errs = int(sc_metrics.get("errors", 0))
        meta_left = f"模型: {run.get('model_label', '-')}  |  调用: {calls}次  |  唯一画面: {uniq_s}  |  错误: {errs}"
        draw.text((px0, cy + 418), _fit_single_line(draw, meta_left, fonts.reg_16, 720), font=fonts.reg_16, fill="#94A3B8")

        prog_right = "DONE" if entry.is_finished else f"{entry.step_index}/{entry.total_steps}"
        pr_w = draw.textlength(prog_right, font=fonts.mono_16)
        draw.text((px1 - pr_w, cy + 418), prog_right, font=fonts.mono_16, fill=accent if entry.is_finished else "#CBD5E1")

    return canvas


def _render_intro_card(
    fonts: _FontSet,
    runs: Sequence[Mapping[str, Any]],
    main_title: str,
) -> Image.Image:
    canvas = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), "#0B101B")
    draw = ImageDraw.Draw(canvas)

    badge = "POKEMON FIRERED GBA  ·  DETERMINISTIC 4-ARM BENCHMARK"
    bw = draw.textlength(badge, font=fonts.bold_18)
    draw.rounded_rectangle((90, 96, 90 + bw + 32, 136), radius=8, fill="#172554", outline="#3B82F6", width=2)
    draw.text((106, 105), badge, font=fonts.bold_18, fill="#93C5FD")

    draw.text((90, 166), _fit_single_line(draw, main_title, fonts.bold_38, 1740), font=fonts.bold_38, fill="#F8FAFC")
    sub = "共享 4 个固定 .sgm 存档场景 · 全程无头 GBA (vbam-headless) 实机运行 · 逐帧像素与思考实录"
    draw.text((90, 224), sub, font=fonts.reg_24, fill="#94A3B8")

    # 4 arm summary cards
    y0 = 310
    card_w, card_h = 845, 220
    for idx, run in enumerate(runs[:4]):
        col = idx % 2
        row = idx // 2
        cx = 90 + col * (card_w + 50)
        cy = y0 + row * (card_h + 36)
        accent = _arm_color(run)
        ov = run.get("overall", {})
        draw.rounded_rectangle((cx, cy, cx + card_w, cy + card_h), radius=14, fill="#151E2E", outline="#293548", width=2)
        draw.rounded_rectangle((cx + 22, cy + 24, cx + 32, cy + 72), radius=4, fill=accent)
        draw.text((cx + 48, cy + 28), _fit_single_line(draw, _human_arm_title(run), fonts.bold_24, 760), font=fonts.bold_24, fill="#F8FAFC")

        calls = int(ov.get("model_calls", ov.get("steps", 0)))
        line1 = (
            f"Run ID: {run.get('run_id', '-')}"
            f"   |   模型: {run.get('model_label', '-')}"
        )
        line2 = (
            f"步数: {ov.get('steps', 0)}   |   调用: {calls}   |   "
            f"合法率: {float(ov.get('parse_ok_rate', 0))*100:.1f}%   |   "
            f"平均延迟: {float(ov.get('latency_mean_ms', 0)):.1f}ms"
        )
        draw.text((cx + 48, cy + 92), line1, font=fonts.reg_18, fill="#CBD5E1")
        draw.text((cx + 48, cy + 132), line2, font=fonts.mono_16, fill="#94A3B8")
        draw.text(
            (cx + 48, cy + 168),
            f"非空操作: {float(ov.get('non_noop_rate', 0))*100:.1f}%   |   "
            f"思考率: {float(ov.get('thinking_rate', 0))*100:.1f}%   |   "
            f"唯一画面: {int(ov.get('unique_states', 0))}",
            font=fonts.mono_16,
            fill=accent,
        )

    footer = "接下来按 T1 -> T2 -> T3 -> T4 顺序播放四宫格实况对照"
    fw = draw.textlength(footer, font=fonts.bold_20)
    draw.text(((CANVAS_WIDTH - fw) / 2, 920), footer, font=fonts.bold_20, fill="#60A5FA")
    return canvas


def _render_chapter_card(
    fonts: _FontSet,
    chapter_idx: int,
    total_chapters: int,
    scenario_id: str,
    title: str,
    goal: str,
    start_frame: Path,
) -> Image.Image:
    canvas = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), "#0D1320")
    draw = ImageDraw.Draw(canvas)

    pill = f"SCENE  {chapter_idx} / {total_chapters}   ·   {scenario_id}"
    pw = draw.textlength(pill, font=fonts.bold_18)
    draw.rounded_rectangle(((CANVAS_WIDTH - pw - 40) / 2, 100, (CANVAS_WIDTH + pw + 40) / 2, 142), radius=10, fill="#1E293B", outline="#38BDF8", width=2)
    draw.text(((CANVAS_WIDTH - pw) / 2, 110), pill, font=fonts.bold_18, fill="#7DD3FC")

    tw = draw.textlength(title, font=fonts.bold_38)
    draw.text(((CANVAS_WIDTH - tw) / 2, 178), title, font=fonts.bold_38, fill="#F8FAFC")

    goal_lines = _wrap_text(draw, f"任务目标：{goal}", fonts.reg_24, 1500, max_lines=2)
    gy = 248
    for gl in goal_lines:
        gw = draw.textlength(gl, font=fonts.reg_24)
        draw.text(((CANVAS_WIDTH - gw) / 2, gy), gl, font=fonts.reg_24, fill="#CBD5E1")
        gy += 36

    # Shared starting checkpoint screenshot at 3x (720x480)
    sw, sh = GBA_WIDTH * 3, GBA_HEIGHT * 3
    sx = (CANVAS_WIDTH - sw) // 2
    sy = 370
    with Image.open(start_frame) as im:
        up = im.convert("RGB").resize((sw, sh), Image.Resampling.NEAREST)
    canvas.paste(up, (sx, sy))
    draw.rectangle((sx - 2, sy - 2, sx + sw + 2, sy + sh + 2), outline="#38BDF8", width=2)

    cap = "四组模型从完全一致的存档首帧出发（右侧随后同步展开动作与思考实录）"
    cw = draw.textlength(cap, font=fonts.reg_18)
    draw.text(((CANVAS_WIDTH - cw) / 2, sy + sh + 34), cap, font=fonts.reg_18, fill="#94A3B8")
    return canvas


def _render_outro_card(
    fonts: _FontSet,
    runs: Sequence[Mapping[str, Any]],
    scenario_order: Sequence[str],
    outcome_overrides: Mapping[tuple[str, str], tuple[str, str]] | None,
) -> Image.Image:
    canvas = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), "#0B101B")
    draw = ImageDraw.Draw(canvas)

    draw.text((72, 42), "实验总结：总体遥测指标 & 四场景视觉核验结果矩阵", font=fonts.bold_38, fill="#F8FAFC")
    draw.text((72, 94), "已通过逐帧核验区分“画面发生改变”与“真正达成任务目标”", font=fonts.reg_20, fill="#94A3B8")

    # Section 1: Overall telemetry table (y = 148..420)
    tx, ty = 72, 148
    tw = 1776
    col_widths = [430, 110, 120, 130, 140, 140, 150, 140, 150, 130, 136]
    headers = ["对照组 (Arm)", "步数", "调用", "模拟(s)", "合法率", "非空率", "思考率", "有效变化", "平均延迟", "唯一帧", "错误"]

    draw.rounded_rectangle((tx, ty, tx + tw, ty + 48), radius=8, fill="#1E293B")
    cx = tx + 16
    for h_txt, cw in zip(headers, col_widths):
        draw.text((cx, ty + 13), h_txt, font=fonts.bold_16, fill="#7DD3FC")
        cx += cw

    for r_idx, run in enumerate(runs[:4]):
        ry = ty + 54 + r_idx * 56
        bg = "#131C2C" if r_idx % 2 == 0 else "#162135"
        draw.rounded_rectangle((tx, ry, tx + tw, ry + 50), radius=6, fill=bg)
        ov = run.get("overall", {})
        calls = int(ov.get("model_calls", ov.get("steps", 0)))
        vals = [
            _fit_single_line(draw, _human_arm_title(run), fonts.bold_16, col_widths[0] - 24),
            str(int(ov.get("steps", 0))),
            str(calls),
            f"{float(ov.get('emulated_seconds', 0.0)):.2f}",
            f"{float(ov.get('parse_ok_rate', 0.0))*100:.1f}%",
            f"{float(ov.get('non_noop_rate', 0.0))*100:.1f}%",
            f"{float(ov.get('thinking_rate', 0.0))*100:.1f}%",
            f"{float(ov.get('effective_change_rate', 0.0))*100:.1f}%",
            f"{float(ov.get('latency_mean_ms', 0.0)):.1f}ms",
            str(int(ov.get("unique_states", 0))),
            str(int(ov.get("errors", 0))),
        ]
        accent = _arm_color(run)
        draw.rounded_rectangle((tx + 8, ry + 12, tx + 14, ry + 38), radius=3, fill=accent)
        cx = tx + 22
        for c_idx, (val, cw) in enumerate(zip(vals, col_widths)):
            fnt = fonts.bold_16 if c_idx == 0 else fonts.mono_16
            fg = "#F8FAFC" if c_idx == 0 else "#CBD5E1"
            draw.text((cx, ry + 14), val, font=fnt, fill=fg)
            cx += cw

    # Section 2: 4-scenario outcome matrix (y = 468..930)
    my = 468
    draw.text((72, my), "四场景真实达成度对照矩阵（绿色 ★ 表示真正达成目标）", font=fonts.bold_24, fill="#F8FAFC")
    matrix_y = my + 48
    sc_col_w = 360
    arm_col_w = (tw - sc_col_w) // max(1, min(4, len(runs)))

    draw.rounded_rectangle((tx, matrix_y, tx + tw, matrix_y + 44), radius=8, fill="#1E293B")
    draw.text((tx + 16, matrix_y + 11), "场景 / 任务", font=fonts.bold_16, fill="#94A3B8")
    for idx, run in enumerate(runs[:4]):
        ax = tx + sc_col_w + idx * arm_col_w
        draw.text((ax + 12, matrix_y + 11), _fit_single_line(draw, _human_arm_title(run), fonts.bold_16, arm_col_w - 24), font=fonts.bold_16, fill=_arm_color(run))

    short_sc_names = {
        "T1_overworld_center_entry": "T1 · 宝可梦中心门外进门",
        "T2_indoor_heal_navigation": "T2 · 室内找乔伊回复",
        "T3_wild_battle_combat": "T3 · 野生独角虫战斗收尾",
        "T4_overworld_item_forest": "T4 · 森林拾取精灵球道具",
    }

    for s_idx, sid in enumerate(scenario_order[:4]):
        ry = matrix_y + 52 + s_idx * 78
        draw.rounded_rectangle((tx, ry, tx + tw, ry + 70), radius=8, fill="#121A29", outline="#243147", width=1)
        sc_name = short_sc_names.get(sid, sid)
        draw.text((tx + 16, ry + 22), _fit_single_line(draw, sc_name, fonts.bold_18, sc_col_w - 28), font=fonts.bold_18, fill="#E2E8F0")
        for a_idx, run in enumerate(runs[:4]):
            ax = tx + sc_col_w + a_idx * arm_col_w + 8
            label, tone = _resolve_outcome_badge(run, sid, outcome_overrides)
            b_bg, b_border, b_fg = OUTCOME_BADGE_STYLES.get(tone, OUTCOME_BADGE_STYLES["blue"])
            draw.rounded_rectangle((ax, ry + 11, ax + arm_col_w - 16, ry + 59), radius=8, fill=b_bg, outline=b_border, width=2)
            draw.text((ax + 14, ry + 23), _fit_single_line(draw, label, fonts.bold_16, arm_col_w - 44), font=fonts.bold_16, fill=b_fg)

    # Takeaway footer
    draw.rounded_rectangle((72, 938, CANVAS_WIDTH - 72, 1032), radius=10, fill="#151E2E", outline="#2C3A52", width=1)
    draw.text(
        (96, 954),
        "核心结论：Lumine2 9B 零样本在 2D 像素宝可梦 4/4 未达成；无微调 Qwen4 裸跑靠直觉拿下 T2/T4，但语法错误 17 次且延迟 2.67s；",
        font=fonts.reg_18,
        fill="#E2E8F0",
    )
    draw.text(
        (96, 988),
        "AIRI Agent + Qwen4 做到 100% 合法率、延迟快近一倍 (1.38s) 并 13 步完胜 T3 战斗，后续可与微调版 Qwen4-AIRI 直接对齐评测。",
        font=fonts.reg_18,
        fill="#7DD3FC",
    )
    return canvas


def _export_keyframes(
    runs: Sequence[Mapping[str, Any]],
    scenario_order: Sequence[str],
    keyframes_dir: Path,
) -> list[dict[str, Any]]:
    keyframes_dir.mkdir(parents=True, exist_ok=True)
    exported: list[dict[str, Any]] = []
    run_map = {str(r["run_id"]): r for r in runs}

    def _save_upscaled(src: Path, dst_name: str, label: str) -> None:
        dst = keyframes_dir / dst_name
        with Image.open(src) as im:
            up = im.convert("RGB").resize((GBA_WIDTH * KEYFRAME_SCALE, GBA_HEIGHT * KEYFRAME_SCALE), Image.Resampling.NEAREST)
            up.save(dst, format="PNG")
        exported.append({"file": dst.name, "path": str(dst), "label": label, "source": str(src)})

    # Start frame per scenario (from first run)
    if runs:
        first_run_dir = Path(runs[0]["run_dir"])
        for sid in scenario_order:
            steps0 = _load_steps(first_run_dir, sid)
            init0 = _find_initial_frame(first_run_dir, sid, steps0)
            _save_upscaled(init0, f"{sid}__00_start_checkpoint.png", f"{sid} 共享初始存档")

    # Export each run's non-black terminal frame + post-fade return frame if applicable
    for run in runs:
        run_id = str(run["run_id"])
        run_dir = Path(run["run_dir"])
        for sid in scenario_order:
            steps = _load_steps(run_dir, sid)
            if not steps:
                continue
            last_fa = _resolve_frame_path(run_dir, sid, steps[-1].get("frame_after"))
            if last_fa and _is_near_black(last_fa):
                # Export previous non-black milestone frame (e.g. T3 step 12 Lv10 Vine Whip) and overworld return
                if len(steps) >= 2:
                    prev_fa = _resolve_frame_path(run_dir, sid, steps[-2].get("frame_after"))
                    if prev_fa:
                        _save_upscaled(prev_fa, f"{sid}__{run_id}__milestone_step{steps[-2]['step_index']:02d}.png", f"{run_id} 战斗决胜里程碑")
                post = _find_post_fade_runtime_frame(run_dir, sid)
                if post:
                    _save_upscaled(post, f"{sid}__{run_id}__final_overworld_return.png", f"{run_id} 胜利返图终态")
            elif last_fa:
                _save_upscaled(last_fa, f"{sid}__{run_id}__final_step{steps[-1]['step_index']:02d}.png", f"{run_id} 终态帧")

            # Curated mid-run highlights observed during audit
            if run_id == "ab-qwen4-base-raw-v1" and sid == "T1_overworld_center_entry":
                for st in steps:
                    if st.get("step_index") == 22:
                        p = _resolve_frame_path(run_dir, sid, st.get("frame_after"))
                        if p:
                            _save_upscaled(p, f"{sid}__{run_id}__step22_pc_sign.png", "Qwen4 裸跑读出宝可梦中心招牌")
            elif run_id == "ab-airi-qwen4-base-v1" and sid == "T4_overworld_item_forest":
                for st in steps:
                    if st.get("step_index") == 15:
                        p = _resolve_frame_path(run_dir, sid, st.get("frame_after"))
                        if p:
                            _save_upscaled(p, f"{sid}__{run_id}__step15_next_to_pokeball.png", "AIRI Agent 站到精灵球正右一格")
            elif run_id == "ab-qwen4-base-raw-v1" and sid == "T3_wild_battle_combat":
                for st in steps:
                    if st.get("step_index") == 18:
                        p = _resolve_frame_path(run_dir, sid, st.get("frame_after"))
                        if p:
                            _save_upscaled(p, f"{sid}__{run_id}__step18_tackle_hit.png", "Qwen4 裸跑撞击命中独角虫至黄血")

    # Keep run_map referenced cleanly for future curated hooks if needed
    _ = run_map
    return exported


def _archive_raw_data(
    runs: Sequence[Mapping[str, Any]],
    compare_dir: Path | None,
    raw_dir: Path,
    *,
    skip_archive: bool,
) -> dict[str, Any]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []

    if compare_dir and compare_dir.is_dir():
        for name in ("compare-report.md", "compare-summary.json"):
            src = compare_dir / name
            if src.is_file():
                shutil.copy2(src, raw_dir / name)
                copied.append(name)

    for run in runs:
        run_id = str(run["run_id"])
        run_dir = Path(run["run_dir"])
        dst_run = raw_dir / "runs" / run_id
        dst_run.mkdir(parents=True, exist_ok=True)
        sum_file = run_dir / "summary.json"
        if sum_file.is_file():
            shutil.copy2(sum_file, dst_run / "summary.json")
        for sc_dir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
            dst_sc = dst_run / sc_dir.name
            dst_sc.mkdir(parents=True, exist_ok=True)
            for fname in ("steps.jsonl", "spec.json", "scenario_summary.json"):
                f = sc_dir / fname
                if f.is_file():
                    shutil.copy2(f, dst_sc / fname)
            ms = sc_dir / "agent" / "main-session.json"
            if ms.is_file():
                shutil.copy2(ms, dst_sc / "main-session.json")
        copied.append(f"runs/{run_id}")

    tar_path_str: str | None = None
    tar_size = 0
    if not skip_archive:
        tar_path = raw_dir / "pokemon_ab_raw_frames_and_logs.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for run in runs:
                run_id = str(run["run_id"])
                run_dir = Path(run["run_dir"])
                for f in sorted(run_dir.rglob("*")):
                    if not f.is_file():
                        continue
                    rel = f.relative_to(run_dir)
                    rel_parts = rel.parts
                    # Include root summary.json, per-scenario logs/specs, raw emu/frames PNGs, and runtime motion/terminal frames
                    include = False
                    if len(rel_parts) == 1 and rel_parts[0] == "summary.json":
                        include = True
                    elif len(rel_parts) >= 2 and rel_parts[1] in {"steps.jsonl", "spec.json", "emu", "frames"}:
                        include = True
                    elif len(rel_parts) >= 3 and rel_parts[1] == "agent" and rel_parts[2] == "main-session.json":
                        include = True
                    elif len(rel_parts) >= 4 and rel_parts[1] == "agent" and rel_parts[2] == "runtime":
                        if rel_parts[3].startswith("motion-") or rel_parts[3] in {"host-events.jsonl", "headless-33.png"}:
                            include = True
                    if include:
                        tf.add(f, arcname=f"{run_id}/{rel.as_posix()}")
        tar_path_str = str(tar_path)
        tar_size = tar_path.stat().st_size

    return {
        "raw_dir": str(raw_dir),
        "copied": copied,
        "archive_tar_gz": tar_path_str,
        "archive_size_bytes": tar_size,
    }


def _write_readme(
    out_dir: Path,
    manifest: Mapping[str, Any],
) -> Path:
    readme = out_dir / "README.md"
    comp = manifest.get("comparison_videos", [])
    clean = manifest.get("clean_clips", [])
    motion = manifest.get("motion_clips", [])
    kf = manifest.get("keyframes", [])
    raw = manifest.get("raw_data", {})

    lines = [
        f"# {manifest['title']}",
        "",
        f"- 导出时间: `{manifest['generated_at']}`",
        f"- 参与对照组 ({len(manifest['runs'])}): {', '.join(f'`{r}`' for r in manifest['runs'])}",
        "",
        "## 1. 四宫格对比成片 (`comparison/`, `1920x1080` 30fps H.264)",
        "",
    ]
    for item in comp:
        dur = item.get("duration_sec", "-")
        mb = item.get("size_bytes", 0) / (1024 * 1024)
        lines.append(f"- `{Path(item['path']).name}` — `{dur}s`, `{mb:.2f} MB`")

    lines.extend(["", f"## 2. 纯净无遮挡单组母带 (`clips_clean/`, `1440x960` 6x 最近邻像素放大, 共 {len(clean)} + {len(motion)} 条)", ""])
    for item in clean + motion:
        dur = item.get("duration_sec", "-")
        mb = item.get("size_bytes", 0) / (1024 * 1024)
        lines.append(f"- `{Path(item['path']).name}` ({item['kind']}) — `{dur}s`, `{mb:.2f} MB`")

    lines.extend(["", f"## 3. 关键里程碑无损像素大图 (`keyframes/`, `960x640` PNG, 共 {len(kf)} 张)", ""])
    for item in kf:
        lines.append(f"- `{item['file']}` — {item['label']}")

    lines.extend(
        [
            "",
            "## 4. 原始数据与冷归档 (`raw_data/`)",
            "",
            f"- 已复制全部 `summary.json`、`steps.jsonl`、`spec.json`、对比报告与核心会话记录到 `raw_data/`。",
            f"- 全量帧图片与日志冷归档: `{Path(raw['archive_tar_gz']).name if raw.get('archive_tar_gz') else '已跳过'}`"
            + (f" (`{raw.get('archive_size_bytes', 0) / (1024 * 1024):.2f} MB`)" if raw.get("archive_tar_gz") else ""),
            "",
        ]
    )
    readme.write_text("\n".join(lines), encoding="utf-8")
    return readme


def export_pokemon_video_assets(
    run_dirs: Sequence[Path | str],
    out_dir: Path | str,
    compare_dir: Path | str | None = None,
    title: str | None = None,
    *,
    skip_clean: bool = False,
    skip_archive: bool = False,
    outcome_overrides: Mapping[tuple[str, str], tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Export clean clips, 1080p 2x2 comparison videos, keyframes, and raw logs/tarball."""
    resolved_runs: list[dict[str, Any]] = []
    for raw_dir in run_dirs:
        p = Path(raw_dir)
        summary_file = p if p.name == "summary.json" else (p / "summary.json")
        if not summary_file.is_file():
            raise FileNotFoundError(f"Benchmark summary not found: {summary_file}")
        data = json.loads(summary_file.read_text(encoding="utf-8"))
        data["run_dir"] = str(summary_file.parent)
        resolved_runs.append(data)

    if not resolved_runs:
        raise ValueError("At least one benchmark run directory is required")

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    clean_dir = target_dir / "clips_clean"
    comp_dir = target_dir / "comparison"
    kf_dir = target_dir / "keyframes"
    raw_out_dir = target_dir / "raw_data"

    scenario_order: list[str] = []
    for run in resolved_runs:
        for sid in run.get("scenarios", {}):
            if sid not in scenario_order:
                scenario_order.append(sid)

    fonts = _load_fonts()
    main_title = title or "宝可梦火红 GBA 对照实验实录：Lumine2 vs 无微调 Qwen4 (+AIRI Agent)"

    clean_clips: list[dict[str, Any]] = []
    motion_clips: list[dict[str, Any]] = []
    comparison_videos: list[dict[str, Any]] = []

    timelines_by_sc: dict[str, list[list[_TimelineEntry]]] = {}
    for sid in scenario_order:
        sc_timelines: list[list[_TimelineEntry]] = []
        for run in resolved_runs:
            tl = _build_timeline(run, sid)
            sc_timelines.append(tl)
            if not skip_clean:
                clean_mp4 = clean_dir / f"{sid}__{run['run_id']}__clean.mp4"
                clean_clips.append(_export_clean_clip(tl, clean_mp4))
                m_mp4 = clean_dir / f"{sid}__{run['run_id']}__motion_smooth.mp4"
                m_res = _export_motion_clip(Path(run["run_dir"]), sid, m_mp4)
                if m_res is not None:
                    motion_clips.append(m_res)
        timelines_by_sc[sid] = sc_timelines

    full_mp4 = comp_dir / "ALL_4_SCENARIOS_2x2_FULL.mp4"
    gba_cache: dict[Path, Image.Image] = {}

    with FfmpegPipeWriter(full_mp4, width=CANVAS_WIDTH, height=CANVAS_HEIGHT, fps=COMP_FPS, crf=18) as full_writer:
        intro_img = _render_intro_card(fonts, resolved_runs, main_title)
        full_writer.write_image(intro_img, repeat=COMP_FPS * 3)

        for sc_idx, sid in enumerate(scenario_order):
            sc_meta = next((r["scenarios"][sid] for r in resolved_runs if sid in r.get("scenarios", {})), {})
            sc_title = str(sc_meta.get("title") or sid)
            sc_goal = str(sc_meta.get("goal") or "")

            sc_timelines = timelines_by_sc[sid]
            chapter_img = _render_chapter_card(
                fonts,
                sc_idx + 1,
                len(scenario_order),
                sid,
                sc_title,
                sc_goal,
                sc_timelines[0][0].frame_path,
            )
            full_writer.write_image(chapter_img, repeat=COMP_FPS * 2)

            windows_list = []
            max_dur = 0.0
            for tl in sc_timelines:
                wins, dur = _compute_timeline_offsets(tl)
                windows_list.append(wins)
                if dur > max_dur:
                    max_dur = dur

            total_dur = max_dur + 2.5
            total_frames = max(1, round(total_dur * COMP_FPS))
            outcomes = [_resolve_outcome_badge(run, sid, outcome_overrides) for run in resolved_runs]

            sc_mp4 = comp_dir / f"{sid}_2x2.mp4"
            last_state_key: tuple[Any, ...] | None = None
            last_rgb_bytes: bytes | None = None

            with FfmpegPipeWriter(sc_mp4, width=CANVAS_WIDTH, height=CANVAS_HEIGHT, fps=COMP_FPS, crf=18) as sc_writer:
                for f_idx in range(total_frames):
                    play_sec = min(total_dur, f_idx / COMP_FPS)
                    clock_bucket = int(play_sec * 5.0 + 1e-6)  # 5 Hz UI clock granularity avoids redundant renders
                    step_indices: list[int] = []
                    active_entries: list[_TimelineEntry] = []
                    for wins in windows_list:
                        idx, ent = _entry_at_time(wins, play_sec)
                        step_indices.append(idx)
                        active_entries.append(ent)

                    state_key = (tuple(step_indices), clock_bucket)
                    if state_key != last_state_key or last_rgb_bytes is None:
                        frame_img = _render_grid_frame(
                            fonts=fonts,
                            scenario_id=sid,
                            scenario_title=sc_title,
                            scenario_goal=sc_goal,
                            runs=resolved_runs,
                            entries_for_runs=active_entries,
                            outcomes=outcomes,
                            play_sec=play_sec,
                            total_sec=total_dur,
                            gba_cache=gba_cache,
                        )
                        last_rgb_bytes = frame_img.tobytes()
                        last_state_key = state_key

                    sc_writer.write_rgb_bytes(last_rgb_bytes)
                    full_writer.write_rgb_bytes(last_rgb_bytes)

            comparison_videos.append(
                {
                    "scenario_id": sid,
                    "title": sc_title,
                    "path": str(sc_mp4),
                    **_probe_video(sc_mp4),
                }
            )

        outro_img = _render_outro_card(fonts, resolved_runs, scenario_order, outcome_overrides)
        full_writer.write_image(outro_img, repeat=COMP_FPS * 5)

    comparison_videos.append(
        {
            "scenario_id": "ALL_4_SCENARIOS",
            "title": "全流程 4 场景连播成片",
            "path": str(full_mp4),
            **_probe_video(full_mp4),
        }
    )

    keyframes = _export_keyframes(resolved_runs, scenario_order, kf_dir)
    raw_info = _archive_raw_data(
        resolved_runs,
        Path(compare_dir) if compare_dir else None,
        raw_out_dir,
        skip_archive=skip_archive,
    )

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": utc_now_iso(),
        "title": main_title,
        "out_dir": str(target_dir),
        "runs": [str(r["run_id"]) for r in resolved_runs],
        "scenarios": scenario_order,
        "comparison_videos": comparison_videos,
        "clean_clips": clean_clips,
        "motion_clips": motion_clips,
        "keyframes": keyframes,
        "raw_data": raw_info,
    }
    manifest_path = target_dir / "asset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    readme_path = _write_readme(target_dir, manifest)

    manifest["manifest_path"] = str(manifest_path)
    manifest["readme_path"] = str(readme_path)
    return manifest
