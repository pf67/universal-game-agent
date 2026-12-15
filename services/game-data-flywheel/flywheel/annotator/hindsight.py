"""Hindsight Thought Synthesis prompt construction, JSON parsing, and spoiler sanitization."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from flywheel.action_dsl import validate_action_dsl
from flywheel.annotator.teacher_client import encode_image_data_url

SPOILER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:结果|随后|接着|之后|最后|执行后)(?:画面|显示|看到|证明|成功|进入)"),
    re.compile(
        r"第二张图|第三张图|中间帧|执行后的画面|未来帧|after frame|second image|third image|middle frame|result shows",
        re.I,
    ),
)

_RE_THINK_BLOCK = re.compile(r"<think>[\s\S]*?</think>", re.I)
_RE_CODE_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.I)


@dataclass
class HindsightResult:
    """Parsed hindsight annotation output for one keyframe."""

    thought: str
    expected_outcome: str
    observed_outcome: str
    action_reasonable: bool
    confidence: float
    tags: list[str] = field(default_factory=list)
    refined_action_dsl: str | None = None
    spoiler_flagged: bool = False


HINDSIGHT_SYSTEM_PROMPT = """你是一名专业的多模态游戏数据集标注专家。
你的任务是执行「上帝视角逆向思考合成（Hindsight Thought Synthesis）」与「视频逆动力学动作校准」：
我们会给你展示某一操作【执行前画面】、可选【动作中间浮层画面（如拖拽箭头、部署绿格或四向朝向轮盘）】以及【执行后结果画面】和候选【动作指令】。
请你以**执行动作前那一刻玩家的当下第一人称视角**，用简洁中文写出：
1. `thought`: 2~3句（≤180字），说明当前画面态势、当前小目标、以及为什么选择该动作。
   ⚠️严禁剧透！绝不能在 `thought` 中出现“结果看到…”、“之后画面显示…”、“第二张图…”、“第三张图…”等后见之明措辞。
2. `expected_outcome`: 执行该动作的预期变化（≤40字）。
3. `observed_outcome`: 从执行后画面实际观察到的变化（≤50字）。
4. `action_reasonable`: 布尔值，该动作在当前画面下是否合理有效。如果是纯自动战斗、法术/粒子动画特效、镜头切换或无玩家输入的伪帧（或无脑撞墙/反复空点），必须选 false！
5. `confidence`: 0.0~1.0 的置信度；若动作标签含 `weak_inferred_drag` 或 `weak_inferred_click`（来自视频逆动力学反推），请结合执行前/中间浮层/执行后三帧精确校准归一化坐标(0~1000)，并在 `refined_action_dsl` 输出单行标准 `ACT drag=x1,y1->x2,y2` 或 `ACT click=x,y`（无需修改则填 null）。
   - 对于卡牌拖拽出牌/随从攻击：`x1,y1` 为起手卡牌或己方随从中心，`x2,y2` 为目标位置/敌方目标。
   - 对于网格塔防二段部署：第一段为底部干员栏→战场可部署格子，第二段为该格子中心→上/下/左/右朝向终点。
6. `tags`: 1~4个英文标签，如 `["navigation","dialogue","battle","card_play","drag_deploy","drag_direction","skill_trigger","menu","ui_click"]`。

只输出合法 JSON 对象，字段必须包含:
{"thought": "...", "expected_outcome": "...", "observed_outcome": "...", "action_reasonable": true, "confidence": 0.9, "tags": ["..."], "refined_action_dsl": null}
"""


def sanitize_hindsight_thought(text: str, max_chars: int = 220) -> tuple[str, bool]:
    """Strip hindsight spoiler leakage and enforce concise SASH thought length."""
    cleaned = " ".join((text or "").replace("\r", " ").replace("\n", " ").split())
    spoiler_flagged = False
    for pat in SPOILER_PATTERNS:
        if pat.search(cleaned):
            spoiler_flagged = True
            # Remove trailing spoiler sentences if multi-sentence, or strip matched phrase.
            parts = [p.strip() for p in re.split(r"[。！？!?]", cleaned) if p.strip()]
            kept = [p for p in parts if not pat.search(p)]
            if kept:
                cleaned = "。".join(kept) + "。"
            else:
                cleaned = pat.sub("", cleaned).strip(" ，,。；;")
    if len(cleaned) > max_chars:
        cut = cleaned[:max_chars]
        last_punct = max(cut.rfind("。"), cut.rfind("，"), cut.rfind(";"))
        cleaned = cut[: last_punct + 1] if last_punct > 40 else cut.rstrip() + "…"
    return cleaned, spoiler_flagged


def build_hindsight_messages(
    *,
    genre: str,
    game_id: str,
    goal: str,
    system_hint: str,
    action_dsl: str,
    screen_diff: float,
    tags: list[str],
    frame_before_path: Path,
    frame_after_path: Path,
    frame_mid_path: Path | None = None,
    ocr_text: str | None = None,
    prior_thoughts: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Build OpenAI-compatible multimodal messages for Hindsight Thought Synthesis (2-frame or 3-frame triplet)."""
    history_block = (
        "\n".join(f"- {t}" for t in prior_thoughts[-2:]) if prior_thoughts else "（无前置思考）"
    )
    weak_notes: list[str] = []
    if "weak_inferred_drag" in tags:
        weak_notes.append(
            "注意：该样本含 `weak_inferred_drag`（由视频三联帧逆动力学反推），请核验并校准起止归一化坐标(0~1000)，"
            "在 `refined_action_dsl` 中输出精确 `ACT drag=x1,y1->x2,y2`（若实际为点击则改写为 `ACT click=x,y`；若仅为无玩家输入的自动战斗/法术特效，则令 `action_reasonable=false`）。"
        )
    elif "weak_inferred_click" in tags:
        weak_notes.append(
            "注意：该样本含 `weak_inferred_click`（由纯录像差分质心反推），请重点核验点击坐标是否落于有效UI/交互点，"
            "必要时在 `refined_action_dsl` 中校准为更准确的 `ACT click=x,y` 或 `ACT drag=x1,y1->x2,y2`；若为纯特效伪帧则令 `action_reasonable=false`。"
        )
    weak_note = ("\n" + "\n".join(weak_notes)) if weak_notes else ""
    ocr_block = f"\n画面 OCR 摘要: {ocr_text.strip()[:300]}" if (ocr_text and ocr_text.strip()) else ""

    has_mid = frame_mid_path is not None and Path(frame_mid_path).is_file()
    if has_mid:
        img_order_desc = (
            "下方依次是【图1: 执行前当前画面】、【图2: 动作中间过程/浮层画面（拖拽箭头、部署网格或四向朝向轮盘）】"
            "与【图3: 执行后结果画面】。请严格输出 JSON。"
        )
    else:
        img_order_desc = "下方依次是【图1: 执行前当前画面】与【图2: 执行后结果画面】。请严格输出 JSON。"

    user_text = (
        f"游戏: {game_id} (品类: {genre})\n"
        f"操作提示: {system_hint or '通用游戏交互'}\n"
        f"当前目标: {goal or '推进当前流程或界面交互'}\n"
        f"前序思考摘要:\n{history_block}\n"
        f"候选/实际执行动作: {action_dsl}\n"
        f"前后画面差异度: {screen_diff:.4f}{ocr_block}{weak_note}\n\n"
        f"{img_order_desc}"
    )
    content: list[dict[str, Any]] = [
        {"type": "text", "text": user_text},
        {"type": "image_url", "image_url": {"url": encode_image_data_url(frame_before_path)}},
    ]
    if has_mid and frame_mid_path is not None:
        content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(frame_mid_path)}})
    content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(frame_after_path)}})

    return [
        {"role": "system", "content": HINDSIGHT_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


_RE_TOP_KEYS = re.compile(
    r'"(thought|expected_outcome|observed_outcome|action_reasonable|confidence|tags|refined_action_dsl)"\s*:',
    re.S,
)


def _unescape_recovered_text(val: str) -> str:
    return (
        val.replace('\\"', '"')
        .replace("\\n", " ")
        .replace("\\r", " ")
        .replace("\\t", " ")
        .replace("\\\\", "\\")
        .strip()
    )


def _unwrap_quoted(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1]
    return s.strip('"')


def _load_hindsight_json(raw_json: str) -> dict[str, Any]:
    """Parse hindsight JSON, recovering from trailing commas or unescaped interior quotes."""
    try:
        loaded = json.loads(raw_json)
        if isinstance(loaded, dict):
            return loaded
    except json.JSONDecodeError as first_exc:
        orig_exc = first_exc
    else:
        raise ValueError(f"Expected JSON object in hindsight output: {raw_json[:120]!r}")

    no_trailing = re.sub(r",\s*([}\]])", r"\1", raw_json)
    try:
        loaded = json.loads(no_trailing)
        if isinstance(loaded, dict):
            return loaded
    except json.JSONDecodeError:
        pass

    matches = list(_RE_TOP_KEYS.finditer(raw_json))
    if not matches:
        raise orig_exc

    recovered: dict[str, Any] = {}
    for idx, match in enumerate(matches):
        key = match.group(1)
        val_start = match.end()
        val_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_json)
        val_raw = raw_json[val_start:val_end].strip()
        if idx + 1 == len(matches) and val_raw.endswith("}"):
            val_raw = val_raw[:-1].strip()
        val_raw = val_raw.rstrip(",").strip()

        if key in ("thought", "expected_outcome", "observed_outcome"):
            recovered[key] = _unescape_recovered_text(_unwrap_quoted(val_raw))
        elif key == "action_reasonable":
            low = val_raw.lower()
            if "false" in low:
                recovered[key] = False
            elif "true" in low:
                recovered[key] = True
        elif key == "confidence":
            if num_m := re.search(r"-?\d+(?:\.\d+)?", val_raw):
                recovered[key] = float(num_m.group(0))
        elif key == "tags":
            try:
                parsed_tags = json.loads(re.sub(r",\s*\]", "]", val_raw))
                if isinstance(parsed_tags, list):
                    recovered[key] = parsed_tags
                    continue
            except json.JSONDecodeError:
                pass
            recovered[key] = [t for t in re.findall(r'"([^"]*)"', val_raw) if t.strip()]
        elif key == "refined_action_dsl":
            if val_raw.lower() in ("null", "none", ""):
                recovered[key] = None
            else:
                recovered[key] = _unescape_recovered_text(_unwrap_quoted(val_raw)) or None

    if not recovered.get("thought"):
        raise orig_exc
    return recovered


def parse_hindsight_response(raw_text: str) -> HindsightResult:
    """Parse JSON from teacher response, stripping think blocks/fences & sanitizing spoilers."""
    stripped = _RE_THINK_BLOCK.sub("", raw_text or "").strip()
    if m := _RE_CODE_FENCE.search(stripped):
        stripped = m.group(1).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"Teacher response has no JSON object: {raw_text[:200]!r}")

    data = _load_hindsight_json(stripped[start : end + 1])
    raw_thought = str(data.get("thought") or "").strip()
    thought, spoiler_flagged = sanitize_hindsight_thought(raw_thought)
    if not thought:
        thought = "观察当前画面状态，执行下一步交互以推进目标。"

    expected = " ".join(str(data.get("expected_outcome") or "").split())[:100]
    observed = " ".join(str(data.get("observed_outcome") or "").split())[:120]
    reasonable = bool(data.get("action_reasonable", True))
    try:
        confidence = max(0.0, min(1.0, float(data.get("confidence", 0.7))))
    except (TypeError, ValueError):
        confidence = 0.5

    raw_tags = data.get("tags")
    tags = (
        [str(t).strip() for t in raw_tags if str(t).strip()][:6]
        if isinstance(raw_tags, list)
        else []
    )
    if spoiler_flagged and "spoiler_sanitized" not in tags:
        tags.append("spoiler_sanitized")
    if not reasonable and "teacher_unreasonable" not in tags:
        tags.append("teacher_unreasonable")

    refined = data.get("refined_action_dsl")
    valid_refined: str | None = None
    if isinstance(refined, str) and refined.strip():
        try:
            valid_refined = validate_action_dsl(refined.strip()).canonical
        except ValueError:
            valid_refined = None

    return HindsightResult(
        thought=thought,
        expected_outcome=expected,
        observed_outcome=observed,
        action_reasonable=reasonable,
        confidence=confidence,
        tags=tags,
        refined_action_dsl=valid_refined,
        spoiler_flagged=spoiler_flagged,
    )
