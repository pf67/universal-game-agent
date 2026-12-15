"""Unified inference policy adapters for Lumine 2 (SASH server) and Qwen4 SASH."""

from __future__ import annotations

import base64
import io
import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import httpx
from PIL import Image

from flywheel.action_dsl import ParsedAction, validate_action_dsl
from flywheel.benchmark.vbam_env import (
    act_dsl_to_steps,
    keys_to_gba_mask,
    lumine_slices_to_steps,
)
from flywheel.config import DEFAULT_CONFIG_DIR, FlywheelConfig, load_whitelist_profiles
from flywheel.exporter.sash_packer import BASE_SYSTEM_PROMPT
from flywheel.image_utils import load_rgb_array

ParseMode = Literal["strict", "recovered", "error"]

# Exact Lumine 2 action protocol constants mirrored from lumine2_client.model.action_protocol.
LUMINE_NUM_CHUNK = 6
LUMINE_MAX_MOUSE_DELTA = 10_000
LUMINE_MAX_WHEEL_DELTA = 120
_LUMINE_START = "<|action_start|>"
_LUMINE_SEP = "<|action_sep|>"
_LUMINE_END = "<|action_end|>"
_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_ACT_EXTRACT_RE = re.compile(r'(ACT\s+(?:note="[^"\n\r]{1,160}"|[^\r\n`]+))')

LUMINE_FORMAT_MAPPING: dict[str, str] = {
    "LB": "LMB",
    "RB": "RMB",
    "MB": "MMB",
    "Zero": "0",
    "One": "1",
    "Two": "2",
    "Three": "3",
    "Four": "4",
    "Five": "5",
    "Six": "6",
    "Seven": "7",
    "Eight": "8",
    "Nine": "9",
    **{chr(c): chr(c).lower() for c in range(ord("A"), ord("Z") + 1)},
    **{f"F{i}": f"f{i}" for i in range(1, 13)},
    "Caps": "capslock",
    "Esc": "esc",
    "Escape": "esc",
    "Alt": "alt",
    "Ctrl": "ctrl",
    "Shift": "shift",
    "LALT": "alt",
    "LCTRL": "ctrl",
    "LSHIFT": "shift",
    "RAlt": "altright",
    "RCtrl": "ctrlright",
    "RShift": "shiftright",
    "Space": "space",
    "Tab": "tab",
    "Backspace": "backspace",
    "Enter": "enter",
    "PrintScreen": "printscreen",
    "Insert": "insert",
    "Delete": "delete",
    "PageUp": "pageup",
    "PageDown": "pagedown",
    "End": "end",
    "Home": "home",
    "Left": "left",
    "Up": "up",
    "Right": "right",
    "Down": "down",
    ";": ";",
    "=": "=",
    ",": ",",
    "-": "-",
    ".": ".",
    "/": "/",
    "`": "`",
    "[": "[",
    "\\": "\\",
    "]": "]",
    "'": "'",
}

_LUMINE_KEY_NAMES: dict[str, str] = {
    **{name.casefold(): canonical for name, canonical in LUMINE_FORMAT_MAPPING.items()},
    **{canonical.casefold(): canonical for canonical in LUMINE_FORMAT_MAPPING.values()},
}


@dataclass
class PolicyDecision:
    """Normalized model prediction + translated deterministic GBA steps."""

    raw_output: str
    thought: str
    action_summary: str
    parsed_ok: bool
    parse_mode: ParseMode
    error: str | None
    latency_ms: float
    reasoning_emitted: bool
    steps: list[tuple[int, int, int]]
    is_noop: bool
    transport_error: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


def _derive_base_url(chat_url: str) -> str:
    cleaned = chat_url.strip().rstrip("/")
    for suffix in ("/v1/chat/completions", "/chat/completions", "/v1"):
        if cleaned.endswith(suffix):
            return cleaned[: -len(suffix)]
    return cleaned


def _split_evenly(total: int, chunk_count: int) -> list[int]:
    base, remainder = divmod(abs(total), chunk_count)
    direction = 1 if total >= 0 else -1
    return [direction * (base + (idx < remainder)) for idx in range(chunk_count)]


def _strip_lumine_qwen_thinking(text: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "<think>" in cleaned:
        cleaned = cleaned.rsplit("<think>", 1)[0]
    return cleaned.replace("</think>", "")


def parse_lumine2_output(
    raw_string: str,
) -> tuple[str, list[tuple[tuple[int, int, int], list[str]]]]:
    """Parse Lumine 2 `<|thought_start|>...<|action_start|>...<|action_end|>` output."""
    if not isinstance(raw_string, str):
        raise ValueError("Model output must be a string")
    if raw_string.count(_LUMINE_START) != 1 or raw_string.count(_LUMINE_END) != 1:
        raise ValueError("Model output must contain exactly one complete action block")

    thought, _, remainder = raw_string.partition(_LUMINE_START)
    body, end_marker, trailing = remainder.partition(_LUMINE_END)
    if not end_marker or trailing.strip():
        raise ValueError("Action block must end with <|action_end|> and no trailing text")

    parts = body.split(_LUMINE_SEP)
    slices = parts[1:]
    if not 1 <= len(slices) <= LUMINE_NUM_CHUNK:
        raise ValueError(f"Action block must contain between 1 and {LUMINE_NUM_CHUNK} keyboard slices")

    mouse_tokens = parts[0].split()
    if len(mouse_tokens) != 3 or any(_INT_RE.fullmatch(tok) is None for tok in mouse_tokens):
        raise ValueError("Mouse action must contain exactly three integers: dx dy wheel")
    dx, dy, wheel = (int(tok) for tok in mouse_tokens)
    if abs(dx) > LUMINE_MAX_MOUSE_DELTA or abs(dy) > LUMINE_MAX_MOUSE_DELTA:
        raise ValueError("Mouse dx/dy exceeds protocol bounds")
    if abs(wheel) > LUMINE_MAX_WHEEL_DELTA:
        raise ValueError("Mouse wheel exceeds protocol bounds")

    keyboards: list[list[str]] = []
    for raw_slice in slices:
        row: list[str] = []
        for token in raw_slice.split():
            canonical = _LUMINE_KEY_NAMES.get(token.casefold())
            if canonical is None:
                raise ValueError(f"Unsupported action key: {token!r}")
            row.append(canonical)
        keyboards.append(row)
    keyboards.extend([] for _ in range(LUMINE_NUM_CHUNK - len(keyboards)))

    scrolls = _split_evenly(wheel, len(slices)) + [0] * (LUMINE_NUM_CHUNK - len(slices))
    mouse_slices = list(
        zip(
            _split_evenly(dx, LUMINE_NUM_CHUNK),
            _split_evenly(dy, LUMINE_NUM_CHUNK),
            scrolls,
        )
    )
    actions = list(zip(mouse_slices, keyboards))

    clean_thought = (
        _strip_lumine_qwen_thinking(thought)
        .replace("<|im_start|>", "")
        .replace("<|thought_start|>", "")
        .replace("<|thought_end|>", "")
        .strip()
    )
    return clean_thought, actions


def _format_lumine_action_summary(slices: list[tuple[tuple[int, int, int], list[str]]]) -> str:
    slice_strs = ["+".join(keys) if keys else "-" for _, keys in slices]
    return f"slices=[{' | '.join(slice_strs)}]"


class BasePokemonPolicy(ABC):
    """Unified interface implemented by Lumine 2 and Qwen4 SASH benchmark arms."""

    arm_id: str
    model_label: str

    @abstractmethod
    def health_check(self) -> dict[str, Any]:
        """Verify target inference endpoint is healthy and return metadata."""

    @abstractmethod
    def reset(self, goal: str) -> None:
        """Reset episode history/KV cache for a fresh scenario goal."""

    @abstractmethod
    def act(self, frame_png: Path, step_index: int) -> PolicyDecision:
        """Predict next decision given a 240x160 GBA PNG frame."""

    def observe_outcome(
        self,
        *,
        action_summary: str,
        screen_diff: float,
        effective_change: bool,
    ) -> None:
        """Optional post-step outcome hook for closed-loop stall detection."""


class Lumine2Policy(BasePokemonPolicy):
    """Stateful Lumine 2 client talking to `sash.server` (typically port 8000)."""

    def __init__(
        self,
        *,
        api_url: str = "http://127.0.0.1:8000/v1/chat/completions",
        model: str = "Lumine2",
        prompt_path: Path | str | None = None,
        modes_dir: Path | str | None = None,
        timeout_seconds: float = 60.0,
        max_tokens: int = 512,
        jpeg_quality: int = 90,
        arm_id: str = "lumine2",
        http_client: httpx.Client | None = None,
    ) -> None:
        self.arm_id = arm_id
        self.api_url = self._normalize_chat_url(api_url)
        self.base_url = _derive_base_url(self.api_url)
        self.model = model
        self.model_label = model
        self.prompt_path = Path(prompt_path) if prompt_path else Path(
            r"G:\AI\Lumine2\repo\client\prompts\games\pokemon_firered_cn.txt"
        )
        self.modes_dir = Path(modes_dir) if modes_dir else Path(
            r"G:\AI\Lumine2\repo\client\prompts\modes"
        )
        self.timeout_seconds = float(timeout_seconds)
        self.max_tokens = int(max_tokens)
        self.jpeg_quality = int(jpeg_quality)
        self._client = http_client

        self.server_reasoning: bool = True
        self.reasoning_history_rounds: int | None = 4
        self._system_prompt: str = ""

    @staticmethod
    def _normalize_chat_url(url: str) -> str:
        clean = url.strip().rstrip("/")
        if clean.endswith("/chat/completions"):
            return clean
        if clean.endswith("/v1"):
            return clean + "/chat/completions"
        return clean + "/v1/chat/completions"

    def _post(self, url: str, json_payload: dict[str, Any] | None = None) -> httpx.Response:
        if self._client is not None:
            return self._client.post(url, json=json_payload, timeout=self.timeout_seconds)
        with httpx.Client(timeout=self.timeout_seconds) as client:
            return client.post(url, json=json_payload)

    def _get(self, url: str) -> httpx.Response:
        if self._client is not None:
            return self._client.get(url, timeout=self.timeout_seconds)
        with httpx.Client(timeout=self.timeout_seconds) as client:
            return client.get(url)

    def health_check(self) -> dict[str, Any]:
        resp = self._get(f"{self.base_url}/health")
        resp.raise_for_status()
        health = resp.json()
        if not isinstance(health, dict) or type(health.get("reasoning")) is not bool:
            raise RuntimeError(f"Unexpected Lumine 2 /health payload: {health!r}")
        self.server_reasoning = bool(health["reasoning"])
        rounds = health.get("reasoning_history_rounds")
        self.reasoning_history_rounds = int(rounds) if isinstance(rounds, int) else None
        return health

    def build_system_prompt(self, goal: str) -> str:
        mode = "reasoning" if self.server_reasoning else "instant"
        body = self.prompt_path.read_text(encoding="utf-8-sig").rstrip()
        ending = (self.modes_dir / f"{mode}.txt").read_text(encoding="utf-8-sig").strip()
        template = f"{body}\n\n{ending}"
        if "<history_rounds>" in template:
            rounds = self.reasoning_history_rounds if self.reasoning_history_rounds is not None else 4
            template = template.replace("<history_rounds>", str(rounds))
        return template.replace("<instruction>", goal)

    def reset(self, goal: str) -> None:
        self._system_prompt = self.build_system_prompt(goal)
        resp = self._post(f"{self.base_url}/reset")
        resp.raise_for_status()

    def _encode_frame(self, frame_png: Path) -> str:
        rgb = load_rgb_array(frame_png)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        resized = cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_LINEAR)
        ok, encoded = cv2.imencode(
            ".jpg",
            resized,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not ok:
            raise RuntimeError(f"Failed to JPEG-encode frame {frame_png}")
        return base64.b64encode(encoded.tobytes()).decode("ascii")

    def act(self, frame_png: Path, step_index: int) -> PolicyDecision:
        if not self._system_prompt:
            self._system_prompt = self.build_system_prompt("探索地图并完成当前目标")

        started = time.perf_counter()
        raw_output = ""
        try:
            b64 = self._encode_frame(frame_png)
            user_msg: dict[str, Any] = {
                "role": "user",
                "content": [{"type": "image_url", "image_url": f"data:image/jpeg;base64,{b64}"}],
            }
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": [{"role": "system", "content": self._system_prompt}, user_msg],
                "max_tokens": self.max_tokens,
                "stream": False,
            }
            if self.server_reasoning:
                payload["include_reasoning_context"] = True
                user_msg["observation_index"] = int(step_index)
            else:
                payload["action_only"] = True

            resp = self._post(self.api_url, json_payload=payload)
            resp.raise_for_status()
            body = resp.json()
            latency_ms = (time.perf_counter() - started) * 1000.0
            content = body["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            raw_output = str(content or "")
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - started) * 1000.0
            return PolicyDecision(
                raw_output=raw_output,
                thought="",
                action_summary="error",
                parsed_ok=False,
                parse_mode="error",
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=round(latency_ms, 2),
                reasoning_emitted=False,
                steps=[(0, 0, 12)],
                is_noop=True,
                transport_error=True,
            )

        try:
            thought, slices = parse_lumine2_output(raw_output)
        except ValueError as exc:
            return PolicyDecision(
                raw_output=raw_output,
                thought="",
                action_summary="parse_error",
                parsed_ok=False,
                parse_mode="error",
                error=str(exc),
                latency_ms=round(latency_ms, 2),
                reasoning_emitted=False,
                steps=[(0, 0, 12)],
                is_noop=True,
                transport_error=False,
            )

        steps = lumine_slices_to_steps(slices)
        is_noop = all(keys_to_gba_mask(keys, gba_aliases=False) == 0 for _, keys in slices)
        return PolicyDecision(
            raw_output=raw_output,
            thought=thought,
            action_summary=_format_lumine_action_summary(slices),
            parsed_ok=True,
            parse_mode="strict",
            error=None,
            latency_ms=round(latency_ms, 2),
            reasoning_emitted=bool(thought),
            steps=steps,
            is_noop=is_noop,
            transport_error=False,
            metadata={"mode": "reasoning" if self.server_reasoning else "instant"},
        )


def parse_qwen4_sash_output(
    raw_content: str,
    reasoning_content: str | None = None,
) -> tuple[str, ParsedAction | None, ParseMode, str | None]:
    """Extract optional `<think>` reasoning and validated `ACT ...` line from Qwen4 output."""
    text = str(raw_content or "").strip()
    thoughts: list[str] = []
    for match in _THINK_BLOCK_RE.finditer(text):
        snippet = match.group(1).strip()
        if snippet:
            thoughts.append(snippet)

    body = _THINK_BLOCK_RE.sub("", text)
    if "<think>" in body:
        # Unclosed think block before or around content; salvage ACT lines later.
        body = body.replace("<think>", "\n")
    body = body.replace("</think>", "").strip()

    extra_thought = str(reasoning_content or "").strip()
    thought = "\n".join(thoughts).strip() or extra_thought

    # Strict: body is a single valid ACT line.
    if body and "\n" not in body and "\r" not in body:
        try:
            parsed = validate_action_dsl(body)
            return thought, parsed, "strict", None
        except ValueError:
            pass

    # Recovery: scan candidate lines (bottom-up) or regex extraction for `ACT ...`.
    candidates: list[str] = []
    for raw_line in reversed(body.splitlines()):
        stripped = raw_line.strip().strip("`")
        if stripped:
            candidates.append(stripped)
            match = _ACT_EXTRACT_RE.search(stripped)
            if match:
                candidates.append(match.group(1).strip())
    for match in reversed(list(_ACT_EXTRACT_RE.finditer(text))):
        candidates.append(match.group(1).strip())

    seen: set[str] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        try:
            parsed = validate_action_dsl(cand)
            return thought, parsed, "recovered", None
        except ValueError:
            continue

    return thought, None, "error", f"No valid ACT DSL command found in output: {text[:160]!r}"


class Qwen4SashPolicy(BasePokemonPolicy):
    """Stateless-server policy maintaining SASH Two-Timescale history for Qwen4-35B-A3B."""

    def __init__(
        self,
        *,
        api_url: str = "http://127.0.0.1:18080/v1/chat/completions",
        model: str = "auto",
        model_label: str | None = None,
        arm_id: str = "qwen4-finetuned",
        config_dir: Path | str = DEFAULT_CONFIG_DIR,
        game_id: str = "pokemon_leafgreen",
        upper_sash_max: int = 6,
        lower_sash_max: int = 12,
        image_scale: int = 1,
        jpeg_quality: int = 88,
        max_tokens: int = 512,
        temperature: float = 0.2,
        disable_thinking: bool = False,
        stall_alert_threshold: int = 2,
        timeout_seconds: float = 90.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.arm_id = arm_id
        self.api_url = Lumine2Policy._normalize_chat_url(api_url)
        self.base_url = _derive_base_url(self.api_url)
        self.model = model
        self._custom_model_label = model_label
        self.model_label = model_label or model
        self.config_dir = Path(config_dir)
        self.game_id = game_id
        self.upper_sash_max = int(upper_sash_max)
        self.lower_sash_max = int(lower_sash_max)
        self.image_scale = max(1, int(image_scale))
        self.jpeg_quality = int(jpeg_quality)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.disable_thinking = bool(disable_thinking)
        self.stall_alert_threshold = max(0, int(stall_alert_threshold))
        self.timeout_seconds = float(timeout_seconds)
        self._client = http_client

        self._system_prompt: str = ""
        self._upper_sash: list[tuple[str, str]] = []
        self._lower_buf: list[tuple[str, str]] = []
        self._consecutive_no_change: int = 0
        self._stalled_actions: list[str] = []

    def _resolve_hint(self) -> str:
        for prof in load_whitelist_profiles(self.config_dir):
            if prof.game_id == self.game_id and prof.system_prompt_hint:
                return prof.system_prompt_hint
        return "2D像素回合制宝可梦RPG。常用键位: Z=A确认, X=B取消, 方向键移动, ENTER=Start菜单, BACKSPACE=Select。"

    def build_system_prompt(self, goal: str) -> str:
        """Build the exact system prompt structure emitted by `sash_packer.py`."""
        parts = [
            BASE_SYSTEM_PROMPT,
            f"当前游戏: {self.game_id} (品类: pokemon)",
            f"操作提示: {self._resolve_hint()}",
        ]
        if goal.strip():
            parts.append(f"当前目标: {goal.strip()}")
        return "\n".join(parts)

    def _get(self, url: str) -> httpx.Response:
        if self._client is not None:
            return self._client.get(url, timeout=self.timeout_seconds)
        with httpx.Client(timeout=self.timeout_seconds) as client:
            return client.get(url)

    def _post(self, url: str, json_payload: dict[str, Any]) -> httpx.Response:
        if self._client is not None:
            return self._client.post(url, json=json_payload, timeout=self.timeout_seconds)
        with httpx.Client(timeout=self.timeout_seconds) as client:
            return client.post(url, json=json_payload)

    def health_check(self) -> dict[str, Any]:
        models_url = f"{self.base_url}/v1/models"
        resp = self._get(models_url)
        resp.raise_for_status()
        data = resp.json()
        model_ids = [
            str(item.get("id"))
            for item in data.get("data", [])
            if isinstance(item, dict) and item.get("id")
        ]
        if self.model.lower() == "auto":
            self.model = model_ids[0] if model_ids else "qwen4-35b-a3b"
        self.model_label = self._custom_model_label or self.model
        return {"models": model_ids, "selected_model": self.model}

    def reset(self, goal: str) -> None:
        self._system_prompt = self.build_system_prompt(goal)
        self._upper_sash = []
        self._lower_buf = []
        self._consecutive_no_change = 0
        self._stalled_actions = []

    def observe_outcome(
        self,
        *,
        action_summary: str,
        screen_diff: float,
        effective_change: bool,
    ) -> None:
        del screen_diff
        if not effective_change:
            self._consecutive_no_change += 1
            self._stalled_actions.append(action_summary)
            if len(self._stalled_actions) > 4:
                self._stalled_actions = self._stalled_actions[-4:]
        else:
            self._consecutive_no_change = 0
            self._stalled_actions.clear()

    def _is_stalled(self) -> bool:
        return (
            self.stall_alert_threshold > 0
            and self._consecutive_no_change >= self.stall_alert_threshold
        )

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
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    def build_messages(self, current_img_uri: str) -> list[dict[str, Any]]:
        """Assemble Two-Timescale SASH history + current frame in OpenAI chat format."""
        messages: list[dict[str, Any]] = [{"role": "system", "content": self._system_prompt}]
        for u_img, u_reply in self._upper_sash[-self.upper_sash_max :]:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": u_img}},
                        {"type": "text", "text": "[历史关键局面] 请决策并输出动作。"},
                    ],
                }
            )
            messages.append({"role": "assistant", "content": u_reply})

        for l_img, l_reply in self._lower_buf[-self.lower_sash_max :]:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": l_img}},
                        {"type": "text", "text": "请结合当前局面与历史记忆输出动作。"},
                    ],
                }
            )
            messages.append({"role": "assistant", "content": l_reply})

        current_prompt = "请结合当前局面与历史记忆输出动作。"
        if self._is_stalled():
            recent_acts = " -> ".join(self._stalled_actions[-4:]) or "相同动作"
            current_prompt = (
                f"【连续停滞告警】最近 {self._consecutive_no_change} 步执行（{recent_acts}）后画面几乎无变化，"
                "主角可能被墙壁/柜台/花丛/NPC 阻挡，或已紧贴目标可以直接按 Z 交互（注意：若出现对话框则需按 Z/X 推进或关闭）。"
                "请先输出 <think>简短思考</think> 诊断面前阻挡物与目标相对方向，再切换与刚才不同的有效 ACT 动作，严禁继续盲目复读！"
            )

        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": current_img_uri}},
                    {"type": "text", "text": current_prompt},
                ],
            }
        )
        return messages

    def act(self, frame_png: Path, step_index: int) -> PolicyDecision:
        del step_index
        if not self._system_prompt:
            self._system_prompt = self.build_system_prompt("探索地图并完成当前目标")

        started = time.perf_counter()
        img_uri = self._encode_frame_uri(frame_png)
        stalled = self._is_stalled()
        messages = self.build_messages(img_uri)

        effective_model = "qwen4-35b-a3b" if self.model.lower() == "auto" else self.model
        payload: dict[str, Any] = {
            "model": effective_model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if self.disable_thinking:
            payload["reasoning_effort"] = "none"
        elif stalled:
            payload["reasoning_effort"] = "medium"

        raw_content = ""
        reasoning_content: str | None = None
        try:
            resp = self._post(self.api_url, json_payload=payload)
            resp.raise_for_status()
            body = resp.json()
            latency_ms = (time.perf_counter() - started) * 1000.0
            msg = body["choices"][0]["message"]
            raw_content = msg.get("content")
            if isinstance(raw_content, list):
                raw_content = "".join(p.get("text", "") for p in raw_content if isinstance(p, dict))
            raw_content = str(raw_content or "")
            raw_reasoning = msg.get("reasoning_content")
            reasoning_content = str(raw_reasoning) if raw_reasoning else None
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - started) * 1000.0
            return PolicyDecision(
                raw_output=raw_content,
                thought="",
                action_summary="error",
                parsed_ok=False,
                parse_mode="error",
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=round(latency_ms, 2),
                reasoning_emitted=False,
                steps=[(0, 0, 10)],
                is_noop=True,
                transport_error=True,
            )

        thought, parsed, parse_mode, parse_err = parse_qwen4_sash_output(
            raw_content, reasoning_content=reasoning_content
        )
        raw_display = raw_content
        if reasoning_content and "<think>" not in raw_content:
            raw_display = f"<think>{reasoning_content.strip()}</think>\n{raw_content}".strip()

        if parsed is None:
            return PolicyDecision(
                raw_output=raw_display,
                thought=thought,
                action_summary="parse_error",
                parsed_ok=False,
                parse_mode="error",
                error=parse_err,
                latency_ms=round(latency_ms, 2),
                reasoning_emitted=bool(thought),
                steps=[(0, 0, 10)],
                is_noop=True,
                transport_error=False,
            )

        # Update Two-Timescale SASH buffers faithfully to Stage 2 training format.
        if thought:
            reply_for_history = f"<think>{thought}</think>\n{parsed.canonical}"
            self._upper_sash.append((img_uri, reply_for_history))
            if len(self._upper_sash) > self.upper_sash_max:
                self._upper_sash = self._upper_sash[-self.upper_sash_max :]
            self._lower_buf.clear()
        else:
            self._lower_buf.append((img_uri, parsed.canonical))
            if len(self._lower_buf) > self.lower_sash_max:
                self._lower_buf = self._lower_buf[-self.lower_sash_max :]

        steps, is_noop = act_dsl_to_steps(parsed)
        return PolicyDecision(
            raw_output=raw_display,
            thought=thought,
            action_summary=parsed.canonical,
            parsed_ok=True,
            parse_mode=parse_mode,
            error=None,
            latency_ms=round(latency_ms, 2),
            reasoning_emitted=bool(thought),
            steps=steps,
            is_noop=is_noop,
            transport_error=False,
            metadata={
                "upper_sash_len": len(self._upper_sash),
                "lower_sash_len": len(self._lower_buf),
            },
        )
