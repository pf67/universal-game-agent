"""Goal-First Tiered Agent executor (Tier 1 Direct -> Tier 2 Thinking -> Specialized / Tier 3)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import httpx
from PIL import Image

from flywheel.benchmark.airi_agent_runner import (
    DEFAULT_AIRI_REPO_LINUX,
    DEFAULT_NODE_BIN_LINUX,
    WslLocalModelBridge,
    WslOcrServer,
    build_airi_scenario_spec,
    parse_airi_run_to_steps,
)
from flywheel.benchmark.runner import (
    DEFAULT_BENCHMARK_ROOT,
    EFFECTIVE_DIFF_THRESHOLD,
    _compute_metrics_from_steps,
    _export_benchmark_dashboard,
    _percentile,
    _sanitize_run_id,
)
from flywheel.benchmark.vbam_env import GBA_FPS, VbamHeadlessEnv, keys_to_gba_mask, win_to_wsl_path
from flywheel.config import FlywheelConfig
from flywheel.db import utc_now_iso
from flywheel.image_utils import compute_screen_diff

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

VALID_SCENES = frozenset({"overworld", "dialogue", "menu", "battle", "unknown"})
VALID_GOAL_STATUSES = frozenset({"in_progress", "achieved", "need_exploration"})
VALID_ACTIONS = frozenset({"up", "down", "left", "right", "a", "b", "wait"})
TIER2_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "tiered_tier2_diagnosis",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "spatial_diagnosis": {"type": "string"},
                "scene": {
                    "type": "string",
                    "enum": ["overworld", "dialogue", "menu", "battle", "unknown"],
                },
                "goal_status": {
                    "type": "string",
                    "enum": ["in_progress", "achieved", "need_exploration"],
                },
                "action": {
                    "type": "string",
                    "enum": ["up", "down", "left", "right", "a", "b", "wait"],
                },
                "steps": {"type": "integer", "minimum": 1, "maximum": 3},
                "evidence": {"type": "string"},
                "plan": {"type": "string"},
            },
            "required": [
                "spatial_diagnosis",
                "scene",
                "goal_status",
                "action",
                "steps",
                "evidence",
                "plan",
            ],
        },
    },
}
CARDINAL_VECTORS: dict[str, tuple[int, int]] = {
    "up": (0, -1),
    "down": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
}
OPPOSITE_DIR: dict[str, str] = {
    "up": "down",
    "down": "up",
    "left": "right",
    "right": "left",
}

TIERED_SYSTEM_PROMPT = """你是宝可梦火红（GBA，中文版）的目标优先视觉智能体，采用分层直达执行架构。
画面是 240×160 原生尺寸放大图像，主角（红色帽子）通常位于画面中心附近。

核心执行原则：
1. **目标可见就直接推进**：不要先围绕地图空白区探路或刻意返回起点。看清目标相对主角的方位后直接规划移动与交互。
2. **常用领域视觉常识（仅作先验，一切以每步真实画面为准）**：
   - 室外进入建筑：深色/蓝色门洞必须站在门正前方一格朝 `up` 走进去；门旁的 `P.C`/`SHOP` 是牌子/墙壁，按 `a` 只会读字牌，不能进门。进入大门后可能有短暂黑屏切场景。
   - 宝可梦中心室内回复：上方粉色/红白柜台后面是粉发乔伊小姐，走上柜台正前方一格面向乔伊（可隔着柜台）按 `a` 对话，然后持续按 `a` 推进确认回复，直到出现“恢复到最佳状态”或恢复完关闭对话框为止。
   - 拾取地面道具球：走到红白精灵球紧挨着的相邻格面向它或站到旁边按 `a` 拾取，出现获得道具弹窗后按 `a` 关闭弹窗，再继续完成后续移动要求。
3. **步数选择（`steps`: 1~3）**：
   - 开阔直线道路可用 `steps: 2` 或 `3` 加快接近目标；
   - 临近门口、柜台、NPC、花丛转角或道具球需要精确对齐时，请用 `steps: 1`；对话/菜单/等待请固定 `steps: 1`。
4. **严格 JSON 输出契约**：每次仅输出**一个 JSON 对象**（若开启思考可在思考结束后紧跟 JSON），不要在 JSON 外写额外解释：
{"scene":"overworld|dialogue|menu|battle","goal_status":"in_progress|achieved|need_exploration","action":"up|down|left|right|a|b|wait","steps":1,"evidence":"对当前画面关键对象/相对位置的客观描述","plan":"本步行动原因"}

何时标记 `"goal_status": "achieved"`：
- 仅当你从**当前这帧画面**亲眼看到目标已经实质性完成（如已经进入室内、已经出现“恢复到最佳状态”/完成回复流程、或者已捡起道具且完成了后续移动要求）时，才标记 `"achieved"`；仍在赶路或对话未完请保持 `"in_progress"`。
何时标记 `"goal_status": "need_exploration"`：
- 仅当经深思确认当前局部视野完全没有任何可行线索、必须切换长程跨图探索时才使用。"""


def parse_tiered_decision_output(
    raw_content: str,
    reasoning_content: str | None = None,
) -> tuple[str, dict[str, Any] | None, str, str | None]:
    """Extract optional CoT reasoning and a validated structured Tier 1/2 action proposal."""
    text = str(raw_content or "").strip()
    thoughts: list[str] = []
    for match in _THINK_BLOCK_RE.finditer(text):
        snippet = match.group(1).strip()
        if snippet:
            thoughts.append(snippet)

    body = _THINK_BLOCK_RE.sub("", text).strip()
    if "<think>" in body:
        body = body.replace("<think>", "\n").replace("</think>", "\n").strip()

    if reasoning_content and str(reasoning_content).strip():
        rc = str(reasoning_content).strip()
        if rc not in thoughts:
            thoughts.insert(0, rc)

    thought = "\n".join(thoughts).strip()
    if not body:
        return thought, None, "error", "Empty response body after stripping <think> block"

    json_candidate: str | None = None
    fence_match = _CODE_FENCE_RE.search(body)
    if fence_match:
        json_candidate = fence_match.group(1)
    else:
        first_brace = body.find("{")
        last_brace = body.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            json_candidate = body[first_brace : last_brace + 1]

    if not json_candidate:
        return thought, None, "error", f"No JSON object found in model output: {body[:160]}"

    try:
        parsed_raw = json.loads(json_candidate)
    except json.JSONDecodeError as exc:
        return thought, None, "error", f"Invalid JSON payload ({exc.msg}): {json_candidate[:160]}"

    if not isinstance(parsed_raw, dict):
        return thought, None, "error", "Model JSON output must be an object"

    scene_raw = str(parsed_raw.get("scene") or "unknown").strip().lower()
    if scene_raw == "dialog":
        scene_raw = "dialogue"
    if scene_raw not in VALID_SCENES:
        return thought, None, "error", f"Unsupported scene {scene_raw!r}"

    status_raw = str(
        parsed_raw.get("goal_status") or parsed_raw.get("goalStatus") or "in_progress"
    ).strip().lower()
    if status_raw not in VALID_GOAL_STATUSES:
        return thought, None, "error", f"Unsupported goal_status {status_raw!r}"

    action_raw = str(parsed_raw.get("action") or "").strip().lower()
    action_aliases = {"up": "up", "down": "down", "left": "left", "right": "right", "a": "a", "b": "b", "wait": "wait"}
    action_norm = action_aliases.get(action_raw)
    if action_norm is None or action_norm not in VALID_ACTIONS:
        return thought, None, "error", f"Unsupported action {action_raw!r}"

    steps_raw = parsed_raw.get("steps", 1)
    try:
        steps_int = int(steps_raw)
    except (TypeError, ValueError):
        return thought, None, "error", f"Invalid integer steps {steps_raw!r}"

    if action_norm in CARDINAL_VECTORS:
        steps_int = max(1, min(3, steps_int))
    else:
        steps_int = 1

    spatial_diagnosis = str(parsed_raw.get("spatial_diagnosis") or "").strip()
    if spatial_diagnosis and spatial_diagnosis not in thought:
        thought = (
            f"[spatial_diagnosis] {spatial_diagnosis}\n{thought}".strip()
            if thought
            else f"[spatial_diagnosis] {spatial_diagnosis}"
        )

    evidence = str(parsed_raw.get("evidence") or parsed_raw.get("targetEvidence") or "").strip()
    plan_text = str(parsed_raw.get("plan") or parsed_raw.get("rationale") or "").strip()

    proposal = {
        "scene": scene_raw,
        "goal_status": status_raw,
        "action": action_norm,
        "steps": steps_int,
        "evidence": evidence,
        "plan": plan_text,
    }
    if spatial_diagnosis:
        proposal["spatial_diagnosis"] = spatial_diagnosis
    parse_mode = "strict" if text.lstrip().startswith("{") or fence_match else "extracted"
    return thought, proposal, parse_mode, None


def proposal_to_gba_steps(action: str, steps: int = 1) -> list[tuple[int, int, int]]:
    """Translate a Tier 1/2 directional/button proposal into settled GBA frame chunks."""
    if action == "wait":
        return [(0, 0, 45)]
    if action in ("a", "b"):
        mask = keys_to_gba_mask(["Z" if action == "a" else "X"])
        return [(mask, 6, 26)]
    if action in CARDINAL_VECTORS:
        mask = keys_to_gba_mask([action.upper()])
        count = max(1, min(3, int(steps)))
        # 11 held + 10..14 gap aligns cleanly with FireRed 16-frame overworld tile walk animation.
        out: list[tuple[int, int, int]] = []
        for idx in range(count):
            gap = 14 if idx == count - 1 else 10
            out.append((mask, 11, gap))
        return out
    return [(0, 0, 20)]


@dataclass(slots=True)
class PassiveWorldMemory:
    """Silently records passable and blocked relative map edges without dedicated exploration."""

    pos_x: int = 0
    pos_y: int = 0
    edges: dict[str, dict[str, Any]] = field(default_factory=dict)

    def record_move(
        self,
        *,
        direction: str,
        steps: int,
        screen_diff: float,
        note: str = "",
    ) -> bool:
        if direction not in CARDINAL_VECTORS:
            return False
        dx, dy = CARDINAL_VECTORS[direction]
        moved = screen_diff >= 0.004
        if moved:
            for _ in range(max(1, min(3, int(steps)))):
                nx, ny = self.pos_x + dx, self.pos_y + dy
                key = f"{self.pos_x},{self.pos_y}:{direction}"
                existing = self.edges.get(key)
                self.edges[key] = {
                    "from": [self.pos_x, self.pos_y],
                    "direction": direction,
                    "to": [nx, ny],
                    "outcome": "passable",
                    "observations": (existing["observations"] + 1) if existing else 1,
                    "last_diff": round(screen_diff, 5),
                }
                self.pos_x, self.pos_y = nx, ny
            return True

        nx, ny = self.pos_x + dx, self.pos_y + dy
        key = f"{self.pos_x},{self.pos_y}:{direction}"
        existing = self.edges.get(key)
        self.edges[key] = {
            "from": [self.pos_x, self.pos_y],
            "direction": direction,
            "to": [nx, ny],
            "outcome": "blocked",
            "observations": (existing["observations"] + 1) if existing else 1,
            "last_diff": round(screen_diff, 5),
            "note": note[:80],
        }
        return False

    def summarize(self) -> str:
        blocked = [
            f"({v['from'][0]},{v['from'][1]})向{v['direction']}受阻"
            for v in self.edges.values()
            if v["outcome"] == "blocked"
        ]
        passable_cnt = sum(1 for v in self.edges.values() if v["outcome"] == "passable")
        blocked_str = "、".join(blocked[-5:]) if blocked else "暂无"
        return (
            f"相对起点位置: ({self.pos_x}, {self.pos_y}) | "
            f"已实测通行边: {passable_cnt}条 | 已实测阻挡边: {blocked_str}"
        )


def detect_tiered_escalation(
    history: Sequence[Mapping[str, Any]],
    *,
    stall_threshold: int = 2,
) -> tuple[str, str] | None:
    """Detect objective local stall, 2-cycle oscillation, or repeated fruitless interaction."""
    if not history:
        return None

    if len(history) >= stall_threshold:
        tail = history[-stall_threshold:]
        if all(
            h.get("action") in CARDINAL_VECTORS and float(h.get("screen_diff", 0.0)) < 0.004
            for h in tail
        ):
            dirs = " -> ".join(str(h["action"]) for h in tail)
            return (
                "no_progress_stall",
                f"连续 {stall_threshold} 次移动 ({dirs}) 画面几乎无变化 (diff<0.004)，主角可能顶墙、撞门框或被 NPC 挡住。请重新观察画面，调整横向/纵向错位或绕行！",
            )

    if len(history) >= 4:
        tail4 = history[-4:]
        if all(h.get("action") in CARDINAL_VECTORS and not h.get("verified_progress") for h in tail4):
            a0, a1, a2, a3 = [str(h["action"]) for h in tail4]
            if a0 == a2 and a1 == a3 and OPPOSITE_DIR.get(a0) == a1:
                return (
                    "oscillation_loop",
                    f"检测到最近 4 步发生来回无效震荡 ({a0} <-> {a1})，请停止往返原地兜圈，明确选定朝目标前进或绕开障碍的新方向。",
                )

    if len(history) >= 8:
        tail8 = history[-8:]
        if all(h.get("action") in CARDINAL_VECTORS for h in tail8):
            first4 = [str(h["action"]) for h in tail8[:4]]
            second4 = [str(h["action"]) for h in tail8[4:]]
            if first4 == second4:
                net_dx = 0
                net_dy = 0
                for h in tail8[:4]:
                    vx, vy = CARDINAL_VECTORS[str(h["action"])]
                    st = max(1, min(3, int(h.get("steps", 1))))
                    net_dx += vx * st
                    net_dy += vy * st
                if net_dx == 0 and net_dy == 0:
                    loop_str = " -> ".join(first4)
                    return (
                        "oscillation_loop",
                        f"检测到最近 8 步陷入 4 步原地绕圈 ({loop_str})，请停止绕圈，重新定位目标并改走直接路径或按 A 交互。",
                    )

    if len(history) >= 2:
        tail2 = history[-2:]
        if all(
            h.get("action") == "a"
            and (not h.get("verified_progress") and str(h.get("scene")) != "dialogue")
            and float(h.get("screen_diff", 0.0)) < 0.01
            for h in tail2
        ):
            return (
                "interaction_no_effect",
                "连续 2 次按 A 交互均未打开新对话或拾取/触发效果，可能站在了错误格位或面向了招牌/空气，请思考主角精确位置与朝向后先调整站位！",
            )

    # Also catch sign-read/dismiss bounce where A opens & closes text twice in a row on overworld.
    if len(history) >= 3:
        last_scenes = [str(h.get("scene")) for h in history[-3:]]
        last_acts = [str(h.get("action")) for h in history[-3:]]
        if last_acts == ["a", "a", "a"] and last_scenes[0] == "overworld" and last_scenes[-1] == "overworld":
            return (
                "interaction_no_effect",
                "连续按 A 仅重复开关了无关牌子/提示文本而未推进任务目标（例如在 P.C 牌子前按 A 无法进门）。请向真正目标格移动！",
            )

    return None


class TieredGoalPolicy:
    """OpenAI-compatible VLM client executing Goal-First Tier 1 / Tier 2 decisions."""

    def __init__(
        self,
        *,
        api_url: str = "http://127.0.0.1:18080/v1/chat/completions",
        model: str = "qwen4-35b-a3b",
        image_scale: int = 2,
        jpeg_quality: int = 92,
        tier1_max_tokens: int = 320,
        tier2_max_tokens: int = 1024,
        tier2_reasoning_effort: str = "medium",
        temperature: float = 0.0,
        timeout_seconds: float = 120.0,
        parse_retries: int = 2,
        http_client: httpx.Client | None = None,
    ) -> None:
        clean = api_url.strip().rstrip("/")
        if clean.endswith("/chat/completions"):
            self.api_url = clean
        elif clean.endswith("/v1"):
            self.api_url = clean + "/chat/completions"
        else:
            self.api_url = clean + "/v1/chat/completions"

        self.model = model
        self.image_scale = max(1, int(image_scale))
        self.jpeg_quality = int(jpeg_quality)
        self.tier1_max_tokens = int(tier1_max_tokens)
        self.tier2_max_tokens = int(tier2_max_tokens)
        self.tier2_reasoning_effort = tier2_reasoning_effort
        self.temperature = float(temperature)
        self.timeout_seconds = float(timeout_seconds)
        self.parse_retries = max(0, int(parse_retries))
        self._client = http_client

    def _post(self, payload: dict[str, Any]) -> httpx.Response:
        if self._client is not None:
            return self._client.post(self.api_url, json=payload, timeout=self.timeout_seconds)
        with httpx.Client(timeout=self.timeout_seconds) as client:
            return client.post(self.api_url, json=payload)

    def _encode_frame_uri(self, frame_png: Path) -> str:
        with Image.open(frame_png) as opened:
            img = opened.convert("RGB")
        if self.image_scale > 1:
            w, h = img.size
            img = img.resize(
                (w * self.image_scale, h * self.image_scale),
                Image.Resampling.NEAREST,
            )
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=self.jpeg_quality, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def decide(
        self,
        *,
        frame_png: Path,
        goal: str,
        step_index: int,
        tier: str,
        memory: PassiveWorldMemory,
        history: Sequence[Mapping[str, Any]],
        escalation: tuple[str, str] | None = None,
        rejection_note: str | None = None,
    ) -> dict[str, Any]:
        """Query the VLM once (with in-place Tier 2 thinking retries on syntax failure)."""
        img_uri = self._encode_frame_uri(frame_png)
        recent_lines: list[str] = []
        for h in history[-6:]:
            diff_val = float(h.get("screen_diff", 0.0))
            blocked_flag = " [无位移/受阻]" if h.get("action") in CARDINAL_VECTORS and diff_val < 0.004 else ""
            recent_lines.append(
                f"Step {h['step_index']}: {h['action']} x{h.get('steps', 1)} "
                f"(tier={h['tier']}, diff={diff_val:.4f}{blocked_flag}, evidence={str(h.get('evidence', ''))[:45]})"
            )
        history_block = "\n".join(recent_lines) if recent_lines else "（尚无历史操作，这是第 1 步）"

        user_lines = [
            f"当前任务目标：{goal}",
            f"当前相对位置与被动地图记忆：{memory.summarize()}",
            f"最近步骤执行回执：\n{history_block}",
        ]
        if escalation:
            user_lines.append(
                f"\n【Tier 2 异常升级警告 ({escalation[0]})】\n{escalation[1]}\n"
                "请先在 spatial_diagnosis 字段中明确写出：\n"
                "1) 红帽主角紧挨着面对的是什么对象（墙壁/P.C牌子/门框/柜台/NPC/草丛/精灵球/蓝色门洞）；\n"
                "2) 真正目标与主角之间的相对方位和格数；\n"
                "3) 上一步受阻或绕圈的具体原因，以及下一步必须转向哪个方向或按 a 交互。"
            )
        if rejection_note:
            user_lines.append(
                f"\n【运行时核验驳回】\n{rejection_note}\n"
                "请先在 spatial_diagnosis 字段说明当前未满足完成条件的具体视觉证据与目标相对方位，再选择推进动作。"
            )
        user_lines.append("\n请结合当前截图与上述状态，严格输出单个 JSON 对象。")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": TIERED_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_uri}},
                    {"type": "text", "text": "\n".join(user_lines)},
                ],
            },
        ]

        total_calls = 0
        total_lat = 0.0
        cur_tier = tier
        last_thought = ""
        last_raw = ""
        last_err: str | None = None

        for attempt in range(1 + self.parse_retries):
            use_thinking = cur_tier == "tier2_escalated" or attempt > 0
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "max_tokens": self.tier2_max_tokens if use_thinking else self.tier1_max_tokens,
                "temperature": self.temperature,
                "reasoning_effort": self.tier2_reasoning_effort if use_thinking else "none",
            }
            if use_thinking:
                payload["response_format"] = TIER2_RESPONSE_FORMAT

            t0 = time.perf_counter()
            raw_content = ""
            reasoning_content: str | None = None
            try:
                try:
                    resp = self._post(payload)
                    resp.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    if use_thinking and exc.response.status_code in (400, 422):
                        payload.pop("response_format", None)
                        resp = self._post(payload)
                        resp.raise_for_status()
                    else:
                        raise
                body = resp.json()
                lat = (time.perf_counter() - t0) * 1000.0
                total_lat += lat
                total_calls += 1
                msg = body["choices"][0]["message"]
                c_val = msg.get("content")
                if isinstance(c_val, list):
                    c_val = "".join(p.get("text", "") for p in c_val if isinstance(p, dict))
                raw_content = str(c_val or "")
                rc_val = msg.get("reasoning_content")
                reasoning_content = str(rc_val) if rc_val else None
            except Exception as exc:  # noqa: BLE001
                lat = (time.perf_counter() - t0) * 1000.0
                total_lat += lat
                total_calls += 1
                return {
                    "parsed_ok": False,
                    "parse_mode": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "transport_error": True,
                    "tier": "tier2_escalated" if use_thinking else tier,
                    "thinking_used": bool(last_thought),
                    "calls": total_calls,
                    "latency_ms": round(total_lat, 2),
                    "raw_output": raw_content,
                    "thought": last_thought,
                    "proposal": None,
                }

            thought, proposal, parse_mode, err = parse_tiered_decision_output(
                raw_content, reasoning_content=reasoning_content
            )
            last_thought = thought
            last_raw = (
                f"<think>{thought}</think>\n{raw_content}".strip()
                if (reasoning_content and "<think>" not in raw_content and thought)
                else raw_content
            )
            last_err = err
            if proposal is not None:
                return {
                    "parsed_ok": True,
                    "parse_mode": "recovered_tier2" if attempt > 0 else parse_mode,
                    "error": None,
                    "transport_error": False,
                    "tier": "tier2_escalated" if use_thinking else tier,
                    "thinking_used": bool(thought),
                    "calls": total_calls,
                    "latency_ms": round(total_lat, 2),
                    "raw_output": last_raw,
                    "thought": thought,
                    "proposal": proposal,
                }

            # In-place Tier 2 thinking retry when structured output failed validation.
            cur_tier = "tier2_escalated"
            messages.append({"role": "assistant", "content": raw_content or "(empty)"})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"上次输出解析失败（原因：{err}）。请开启思考修正并严格返回合法 JSON，首位填写 spatial_diagnosis："
                        '{"spatial_diagnosis":"...","scene":"overworld","goal_status":"in_progress","action":"up","steps":1,"evidence":"...","plan":"..."}'
                    ),
                }
            )

        return {
            "parsed_ok": False,
            "parse_mode": "error",
            "error": last_err or "Unknown parse failure",
            "transport_error": False,
            "tier": "tier2_escalated",
            "thinking_used": bool(last_thought),
            "calls": total_calls,
            "latency_ms": round(total_lat, 2),
            "raw_output": last_raw,
            "thought": last_thought,
            "proposal": None,
        }


def _is_black_frame(png_path: Path, threshold: float = 12.0) -> bool:
    try:
        with Image.open(png_path) as im:
            raw = im.convert("L").resize((32, 32)).tobytes()
            return (sum(raw) / max(1, len(raw))) < threshold
    except Exception:
        return False


def _settle_transition_if_black(
    env: Any,
    png_path: Path,
    *,
    capture_name: str,
    max_waits: int = 4,
) -> tuple[Path, int]:
    """Wait briefly across GBA warp fade-out transitions so the after-frame shows the new scene."""
    extra_frames = 0
    cur = png_path
    for wait_idx in range(max_waits):
        if not _is_black_frame(cur):
            break
        extra_frames += env.execute_steps([(0, 0, 20)])
        cur = env.capture(f"{capture_name}_settle{wait_idx + 1}.png")
    return cur, extra_frames


def _delegate_specialized_battle(
    *,
    scenario: Mapping[str, Any],
    suite: Mapping[str, Any],
    run_dir: Path,
    sc_dir: Path,
    model_label: str,
    upstream_base: str,
    max_inputs_override: int | None,
    scenario_timeout_seconds: float,
    repo_linux: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Delegate battle encounters to the verified Specialized battle state machine (`run_airi_scenario.ts`)."""
    sid = str(scenario["scenario_id"])
    goal = str(scenario["goal"])
    wsl_distro = str(suite.get("wsl_distro", "Ubuntu-24.04"))
    runner_ts_wsl = win_to_wsl_path(Path(__file__).resolve().with_name("run_airi_scenario.ts"))

    agent_dir = sc_dir / "agent"
    map_dir = sc_dir / "maps"
    shutil.rmtree(agent_dir, ignore_errors=True)

    _, spec, max_inputs = build_airi_scenario_spec(dict(scenario), max_inputs_override=max_inputs_override)
    spec_path = sc_dir / "spec.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

    started = time.perf_counter()
    agent_result: dict[str, Any] = {"status": "error"}
    with WslOcrServer(wsl_distro=wsl_distro, repo_linux=repo_linux) as ocr, WslLocalModelBridge(
        upstream_base=upstream_base, wsl_distro=wsl_distro
    ) as bridge:
        bridge_url = f"http://127.0.0.1:{bridge.bridge_port}/v1"
        ocr_url = f"http://127.0.0.1:{ocr.port}"
        linux_cmd = (
            f"export LOCAL_BRIDGE_API_KEY='{bridge.token}'; "
            f"export NODE_OPTIONS='--dns-result-order=ipv4first'; "
            f"export PATH='{DEFAULT_NODE_BIN_LINUX}':\"$PATH\"; "
            f"node --import tsx '{runner_ts_wsl}' "
            f"--repo-root '{repo_linux}' "
            f"--mode 'battle' "
            f"--spec '{win_to_wsl_path(spec_path)}' "
            f"--rom-path '{win_to_wsl_path(suite['rom_path'])}' "
            f"--state-path '{win_to_wsl_path(scenario['state_path'])}' "
            f"--emulator-binary '{suite['vbam_binary']}' "
            f"--output-dir '{win_to_wsl_path(agent_dir)}' "
            f"--map-library '{win_to_wsl_path(map_dir)}' "
            f"--map-ocr-url '{ocr_url}' "
            f"--model-base-url '{bridge_url}' "
            f"--model '{model_label}' "
            f"--api-key-env 'LOCAL_BRIDGE_API_KEY' "
            f"--batch-inputs '{max_inputs}' "
            f"--max-inputs '{max_inputs}'"
        )
        proc = subprocess.Popen(
            ["wsl.exe", "-d", wsl_distro, "--cd", repo_linux, "--exec", "bash", "-lc", linux_cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            stdout_text, stderr_text = proc.communicate(timeout=scenario_timeout_seconds)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout_text, stderr_text = proc.communicate()
            agent_result = {"status": "timeout", "failure": stderr_text[-240:]}

        wall_sec = time.perf_counter() - started
        bridge_latencies = bridge.pop_latencies_ms()

    for line in stdout_text.splitlines():
        if line.startswith("AIRI_SCENARIO_RESULT "):
            try:
                agent_result = json.loads(line[len("AIRI_SCENARIO_RESULT ") :])
            except json.JSONDecodeError:
                pass

    steps, cases, metrics = parse_airi_run_to_steps(
        scenario_id=sid,
        run_dir=run_dir,
        agent_dir=agent_dir,
        wall_seconds=wall_sec,
        bridge_latencies_ms=bridge_latencies,
        wsl_distro=wsl_distro,
    )
    for rec in steps:
        rec["tier"] = "specialized"
    for c in cases:
        c["goal"] = goal
        c["tier"] = "specialized"

    metrics["task_status"] = agent_result.get("battleOutcome") or agent_result.get("status")
    return steps, cases, metrics, agent_result


def run_tiered_agent_benchmark(
    *,
    suite: dict[str, Any],
    cfg: FlywheelConfig,
    run_id: str,
    arm_id: str = "airi-tiered-qwen4-base",
    model_label: str = "qwen4-35b-a3b",
    api_model: str | None = None,
    upstream_base: str = "http://127.0.0.1:18080",
    scenario_ids: Sequence[str] | None = None,
    out_root: Path | str | None = None,
    max_steps_override: int | None = None,
    export_dashboard: bool = True,
    repo_linux: str = DEFAULT_AIRI_REPO_LINUX,
    policy: TieredGoalPolicy | None = None,
    env_factory: Callable[..., Any] | None = None,
    specialized_battle_delegate: Callable[..., tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Execute Pokemon A/B scenarios using Goal-First Tier 1/2 + Specialized handoff."""
    effective_api_model = api_model or model_label
    safe_run_id = _sanitize_run_id(run_id)
    base_root = Path(out_root) if out_root else DEFAULT_BENCHMARK_ROOT
    run_dir = base_root / safe_run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    active_policy = policy or TieredGoalPolicy(
        api_url=f"{upstream_base.rstrip('/')}/v1/chat/completions",
        model=effective_api_model,
    )
    factory = env_factory or VbamHeadlessEnv
    battle_delegate = specialized_battle_delegate or _delegate_specialized_battle

    selected = list(suite.get("scenarios", []))
    if scenario_ids:
        wanted = {sid.strip() for sid in scenario_ids if sid.strip()}
        selected = [sc for sc in selected if sc["scenario_id"] in wanted]
        if not selected:
            raise ValueError(f"No matching scenarios found for {sorted(wanted)}")

    started_at = utc_now_iso()
    scenario_results: dict[str, Any] = {}
    all_steps: list[dict[str, Any]] = []
    dashboard_cases: list[dict[str, Any]] = []
    total_wall = 0.0
    total_unique_states = 0
    total_model_calls = 0

    for sc in selected:
        sid = str(sc["scenario_id"])
        goal = str(sc["goal"])
        sc_dir = run_dir / sid
        sc_dir.mkdir(parents=True, exist_ok=True)
        steps_jsonl = sc_dir / "steps.jsonl"
        max_steps = int(max_steps_override or sc.get("max_steps_qwen4", 36))
        max_frames = int(sc.get("max_game_frames", 1200))

        sc_started = time.perf_counter()
        memory = PassiveWorldMemory()
        history: list[dict[str, Any]] = []
        sc_steps: list[dict[str, Any]] = []
        sc_cases: list[dict[str, Any]] = []
        tier_counts: dict[str, int] = {
            "tier1_direct": 0,
            "tier2_escalated": 0,
            "specialized": 0,
            "tier3_world_map": 0,
        }
        consecutive_tier2 = 0
        consecutive_transport_errors = 0
        handed_off_battle = False
        task_status = "budget_exhausted"
        rejection_note: str | None = None
        model_calls = 0
        initial_sha256 = ""
        frames_elapsed = 0
        max_diff_seen = 0.0

        with factory(
            vbam_binary=suite["vbam_binary"],
            rom_path=suite["rom_path"],
            state_path=sc["state_path"],
            output_dir=sc_dir / "emu",
            wsl_distro=suite.get("wsl_distro", "Ubuntu-24.04"),
        ) as env:
            initial_png = env.capture("step_0000.png")
            initial_sha256 = hashlib.sha256(initial_png.read_bytes()).hexdigest()
            current_png = initial_png

            for step_idx in range(1, max_steps + 1):
                if frames_elapsed >= max_frames:
                    break

                escalation = detect_tiered_escalation(history, stall_threshold=2)
                if escalation and consecutive_tier2 >= 3:
                    tier_counts["tier3_world_map"] += 1
                    task_status = "escalated_tier3"
                    break

                requested_tier = "tier2_escalated" if (escalation or rejection_note) else "tier1_direct"
                decision = active_policy.decide(
                    frame_png=current_png,
                    goal=goal,
                    step_index=step_idx,
                    tier=requested_tier,
                    memory=memory,
                    history=history,
                    escalation=escalation,
                    rejection_note=rejection_note,
                )
                rejection_note = None
                model_calls += int(decision["calls"])

                if decision["transport_error"]:
                    consecutive_transport_errors += 1
                else:
                    consecutive_transport_errors = 0

                proposal = decision.get("proposal")
                used_tier = str(decision.get("tier") or requested_tier)
                tier_counts[used_tier] = tier_counts.get(used_tier, 0) + 1

                # Dynamic observation-based routing: hand off battles on turn 1 to Specialized battle state machine.
                if (
                    step_idx == 1
                    and proposal is not None
                    and proposal["scene"] == "battle"
                ):
                    handed_off_battle = True
                    break

                if proposal is not None and proposal["goal_status"] == "need_exploration":
                    tier_counts["tier3_world_map"] += 1
                    task_status = "escalated_tier3"
                    break

                # Anti-premature completion verification gate.
                if (
                    proposal is not None
                    and proposal["goal_status"] == "achieved"
                    and (step_idx == 1 or max_diff_seen < 0.04)
                    and proposal["action"] == "wait"
                ):
                    rejection_note = "你尚未执行有效操作或屏幕相对于起始状态无实质进展 (diff_from_start<0.04)，不能提前宣称 achieved；请先执行实际移动/交互。"
                    if used_tier == "tier2_escalated":
                        consecutive_tier2 += 1
                    history.append(
                        {
                            "step_index": step_idx,
                            "tier": used_tier,
                            "scene": proposal["scene"],
                            "action": proposal["action"],
                            "steps": proposal["steps"],
                            "screen_diff": 0.0,
                            "verified_progress": False,
                            "evidence": "rejected_premature_achieved",
                        }
                    )
                    continue

                if proposal is None:
                    gba_steps = [(0, 0, 12)]
                    action_summary = "parse_error"
                    is_noop = True
                elif proposal["goal_status"] == "achieved" and proposal["action"] == "wait":
                    gba_steps = [(0, 0, 18)]
                    action_summary = f"TIERED[{used_tier}] wait_confirm x1"
                    is_noop = True
                else:
                    gba_steps = proposal_to_gba_steps(proposal["action"], proposal["steps"])
                    action_summary = (
                        f"TIERED[{used_tier}] {proposal['action']} x{proposal['steps']}"
                    )
                    is_noop = proposal["action"] == "wait"

                advanced = env.execute_steps(gba_steps)
                captured_png = env.capture(f"step_{step_idx:04d}.png")
                next_png, settle_frames = _settle_transition_if_black(
                    env, captured_png, capture_name=f"step_{step_idx:04d}"
                )
                advanced += settle_frames
                frames_elapsed += advanced

                after_sha256 = hashlib.sha256(next_png.read_bytes()).hexdigest()
                screen_diff = compute_screen_diff(current_png, next_png)
                diff_from_start = compute_screen_diff(initial_png, next_png)
                max_diff_seen = max(max_diff_seen, diff_from_start, screen_diff)
                effective_change = screen_diff >= EFFECTIVE_DIFF_THRESHOLD

                if proposal is not None and decision["parsed_ok"]:
                    if proposal["action"] in CARDINAL_VECTORS:
                        moved = memory.record_move(
                            direction=proposal["action"],
                            steps=proposal["steps"],
                            screen_diff=screen_diff,
                            note=proposal["evidence"],
                        )
                        verified_progress = moved
                    elif proposal["action"] == "a":
                        verified_progress = (screen_diff >= 0.01) and (proposal["goal_status"] == "achieved")
                    else:
                        verified_progress = screen_diff >= 0.02
                else:
                    verified_progress = False

                if verified_progress:
                    consecutive_tier2 = 0
                elif used_tier == "tier2_escalated":
                    consecutive_tier2 += 1

                thought_text = decision["thought"]
                if not thought_text and proposal is not None:
                    thought_text = f"[{used_tier}] {proposal['evidence']} -> {proposal['plan']}".strip()

                rec = {
                    "scenario_id": sid,
                    "step_index": step_idx,
                    "tier": used_tier,
                    "frame_before": str(current_png.relative_to(run_dir)),
                    "frame_after": str(next_png.relative_to(run_dir)),
                    "frames_advanced": advanced,
                    "emulated_seconds": round(frames_elapsed / GBA_FPS, 3),
                    "raw_output": decision["raw_output"],
                    "thought": thought_text,
                    "action_summary": action_summary,
                    "parsed_ok": decision["parsed_ok"],
                    "parse_mode": decision["parse_mode"],
                    "error": decision["error"],
                    "latency_ms": decision["latency_ms"],
                    "reasoning_emitted": bool(decision["thinking_used"]),
                    "is_noop": is_noop,
                    "screen_diff": screen_diff,
                    "diff_from_start": diff_from_start,
                    "effective_change": effective_change,
                    "after_sha256": after_sha256,
                }
                sc_steps.append(rec)
                sc_cases.append(
                    {
                        **rec,
                        "goal": goal,
                        "frame_before_abs": str(current_png),
                        "frame_after_abs": str(next_png),
                    }
                )
                history.append(
                    {
                        "step_index": step_idx,
                        "tier": used_tier,
                        "scene": proposal["scene"] if proposal else "unknown",
                        "action": proposal["action"] if proposal else "error",
                        "steps": proposal["steps"] if proposal else 1,
                        "screen_diff": screen_diff,
                        "verified_progress": verified_progress,
                        "evidence": proposal["evidence"] if proposal else "",
                    }
                )
                current_png = next_png

                # Hard verification gate on model `goal_status == "achieved"`.
                if (
                    proposal is not None
                    and proposal["goal_status"] == "achieved"
                    and (diff_from_start >= 0.04 or max_diff_seen >= 0.05)
                ):
                    task_status = "achieved"
                    break

                if consecutive_transport_errors >= 5:
                    task_status = "transport_aborted"
                    break

        if handed_off_battle:
            b_steps, b_cases, b_metrics, agent_result = battle_delegate(
                scenario=sc,
                suite=suite,
                run_dir=run_dir,
                sc_dir=sc_dir,
                model_label=effective_api_model,
                upstream_base=upstream_base,
                max_inputs_override=max_steps_override,
                scenario_timeout_seconds=300.0,
                repo_linux=repo_linux,
            )
            sc_steps = b_steps
            sc_cases = b_cases
            sc_metrics = b_metrics
            sc_metrics["model_calls"] = int(sc_metrics.get("model_calls", 0)) + model_calls
            sc_metrics["tier_counts"] = {
                "tier1_direct": tier_counts["tier1_direct"],
                "tier2_escalated": tier_counts["tier2_escalated"],
                "specialized": len(b_steps),
                "tier3_world_map": 0,
            }
            with steps_jsonl.open("w", encoding="utf-8") as fout:
                for rec in sc_steps:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            sc_wall = float(sc_metrics.get("wall_seconds", 0.0))
        else:
            sc_wall = time.perf_counter() - sc_started
            with steps_jsonl.open("w", encoding="utf-8") as fout:
                for rec in sc_steps:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            sc_metrics = _compute_metrics_from_steps(
                sc_steps,
                initial_sha256=initial_sha256,
                wall_seconds=sc_wall,
            )
            sc_metrics["model_calls"] = model_calls
            sc_metrics["task_status"] = task_status
            sc_metrics["tier_counts"] = tier_counts
            sc_metrics["passive_memory_edges"] = len(memory.edges)
            agent_result = {
                "mode": "tiered-goal-first",
                "status": task_status,
                "tier_counts": tier_counts,
                "passive_memory": {
                    "final_position": [memory.pos_x, memory.pos_y],
                    "edges": memory.edges,
                },
            }

        total_wall += sc_wall
        total_unique_states += int(sc_metrics["unique_states"])
        total_model_calls += int(sc_metrics.get("model_calls", 0))
        all_steps.extend(sc_steps)
        dashboard_cases.extend(sc_cases)
        scenario_results[sid] = {
            "title": sc.get("title", sid),
            "category": sc.get("category", ""),
            "goal": goal,
            "state_path": sc["state_path"],
            "budget": {
                "mode": "specialized" if handed_off_battle else "tiered-goal-first",
                "max_inputs": max_steps,
                "max_game_frames": max_frames,
            },
            "agent_result": agent_result,
            "metrics": sc_metrics,
        }

    overall = _compute_metrics_from_steps(all_steps, initial_sha256="", wall_seconds=total_wall)
    overall["unique_states"] = total_unique_states
    overall["model_calls"] = total_model_calls
    overall["unique_states_per_sec"] = (
        round(total_unique_states / max(0.1, overall["emulated_seconds"]), 4)
        if all_steps
        else 0.0
    )

    summary: dict[str, Any] = {
        "schema_version": 1,
        "run_id": safe_run_id,
        "run_dir": str(run_dir),
        "suite_id": suite.get("suite_id", "pokemon-firered-ab-v1"),
        "arm_id": arm_id,
        "model_label": model_label,
        "started_at": started_at,
        "completed_at": utc_now_iso(),
        "overall": overall,
        "scenarios": scenario_results,
    }
    if export_dashboard:
        summary["dashboard"] = _export_benchmark_dashboard(
            cfg=cfg,
            summary=summary,
            all_cases=dashboard_cases,
        )
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary
