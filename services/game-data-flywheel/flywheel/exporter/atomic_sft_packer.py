"""V4 Pure-Atomic Protocol + Concise-Think + Tool/Audit Discipline SFT packer.

Extracts validated training/evaluation examples directly from live atomic agent
traces (pixel/gamepad + 2048 + Web/DOM), repairs bloated Tier 2 `<think>` blocks
into structured 3-bullet concise reasoning (180..750 chars), synthesizes targeted
discipline curriculum grounded on real screenshots (`decision_audit`, `tool_discipline`,
`blocked_pivot`), and supports converting legacy SASH `ACT ...` rows into pure-atomic
JSON format for balanced multi-genre replay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import tarfile
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

SERVICE_DIR = Path(__file__).resolve().parent.parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.action_dsl import validate_action_dsl  # noqa: E402
from flywheel.db import utc_now_iso  # noqa: E402

_THINK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.I)
_OPEN_THINK_RE = re.compile(r"<think>", re.I)
_BUDGET_CUTOFF_RE = re.compile(
    r"\s*I have thought about this long enough;\s*time to give my answer\.?\s*$",
    re.I,
)
_REF_TOKEN_RE = re.compile(r"\b(e\d{1,4})\b")
_TRANSIENT_DOM_REF_RE = re.compile(r"(?<![A-Za-z0-9_])(e\d{1,4})(?![A-Za-z0-9_])")
_TRANSIENT_REV_ID_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:domscope-rev-[0-9a-f]{4,}|rev-[0-9a-f]{4,})(?![A-Za-z0-9_-])",
    re.I,
)
_PLACE_ID_RE = re.compile(r"(?<![A-Za-z0-9_-])(place-\d+)(?![A-Za-z0-9_-])", re.I)
_TRANSIENT_EPISODE_ID_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:domscope-rev-[0-9a-f]{4,}|place-\d+|rev-[0-9a-f]{4,})(?![A-Za-z0-9_-])",
    re.I,
)
_DECLARED_KEYS_RE = re.compile(
    r"(?:Available Hardware Keys|Allowed press_key keys)\s*:\s*\[([^\]]+)\]",
    re.I,
)
_ELEMENT_LINE_RE = re.compile(r"^\s*(e\d{1,4})\s*\[[^\]]+\]\s*\"([^\"]+)\"", re.M)
_REGISTERED_MACRO_RE = re.compile(
    r"(?:macroId\s*[=:]\s*\"?([A-Za-z0-9_.-]+)\"?|\"macroId\"\s*:\s*\"([A-Za-z0-9_.-]+)\"|\[\s*macro\s*\]\s*([A-Za-z0-9_.-]+)|^\s*-\s*macro\s+([A-Za-z0-9_.-]+)\b|\[memory\.register_macro\]\s*=>\s*(?:verified|registered|saved|ok)\s*:\s*([A-Za-z0-9_.-]+))",
    re.I | re.M,
)
_REGISTERED_MACROS_LIST_RE = re.compile(r"(?:Available|Registered)\s+Macros\s*:\s*\[([^\]]+)\]", re.I)
_PRESS_KEY_RE = re.compile(r"^press_key\s+([A-Za-z0-9_+-]+)(?:\s+x(\d+))?$", re.I)
_WAIT_MS_RE = re.compile(r"^wait\((\d+)ms\)$", re.I)
_SCROLL_RE = re.compile(r"^scroll\((-?\d+),(-?\d+)\)$", re.I)
_XY_RE = re.compile(r"^xy\((-?\d+),(-?\d+)\)$", re.I)
_COORD_LABEL_RE = re.compile(r"^\s*(?:xy\(\s*-?\d+\s*,\s*-?\d+\s*\)|-?\d+\s*,\s*-?\d+)\s*$", re.I)

_ALLOWED_ATOMIC_OPS = frozenset(
    {"click", "hover", "select", "type", "press_key", "drag", "scroll", "wait"}
)
_PASS_LABELS = frozenset({"让过", "不连锁，让过", "跳过", "pass"})
_CHROME_BAD_TOKENS = ("secret world", "隐秘世界", "hegemony", "寻找对手", "matchmaking")
_LOW_VALUE_TOGGLE_LABELS = frozenset(
    {
        "盯着点",
        "点此取消",
        "取消选目标",
        "取消盯着点",
        "关闭卡牌详情",
        "操作说明",
        "规则说明",
        "关闭",
        "取消",
    }
)
_TOGGLE_CANCEL_PAIRS = (
    ("盯着点", {"点此取消", "取消盯着点"}),
    ("查看", {"关闭卡牌详情", "关闭", "取消"}),
)

_DISCIPLINE_CATEGORIES = frozenset({"decision_audit", "tool_discipline", "blocked_pivot"})

_OPEN_DIAG_BLOCK_RE = re.compile(
    r"(?:^|\n)OPEN DIAGNOSTIC ASSESSMENT:[\s\S]*?(?=\n\n|\Z)",
)
_LEGACY_V31_DIAG_BLOCK_RE = re.compile(
    r"(?:^|\n)Escalation:[^\n]*(?:diagnostic assessment|strategic_regression|repeated_no_change)[\s\S]*?(?=\n\n|\Z)",
    re.I,
)
_LEGACY_AUDIT_SYS_LINE_RE = re.compile(
    r"^.*(?:OPEN DIAGNOSTIC ASSESSMENT|decisionAudit|failedApproachSignatures|acknowledgedHypothesisId|\bdiagnosisId\b|\bhypothesisId\b|\bcorrectionRequirements\b|\bverificationPlan\b).*\n?",
    re.M | re.I,
)
_WIN_OUTCOMES = frozenset({"win", "won", "victory", "completed", "achieved", "success", "passed"})
_LOSS_OR_DRAW_OUTCOMES = frozenset({"loss", "lost", "defeat", "draw", "tie", "fail", "failed", "error", "aborted"})
_STALLED_OUTCOMES = frozenset({"max_steps", "timeout", "incomplete", "truncated"})
_FORBIDDEN_TOOL_CALL_CAPABILITIES = frozenset({"ui.act", "ui.run_macro", "ui.observe"})
_DEFAULT_MAX_ELEMENT_LINES_ENABLED = 42
_DEFAULT_MAX_ELEMENT_LINES_DISABLED = 10
_DEFAULT_MIN_ELEMENTS_PER_ZONE = 4
_DEFAULT_MAX_MEMORY_DIGEST_CHARS = 2600

_MRS_DIRECTIVE_MARKERS = (
    "[meta-recovery directive",
    "[mrs directive",
    "[mrs overlay",
    "[recovery overlay",
    "[meta-recovery overlay",
    "recoveryoverlay:",
)
_PERSISTENT_WM_SECTION_HEADER_RE = re.compile(
    r"^(?:"
    r"learned\s+rules\s*:|\[learned\s+rules\]|"
    r"rules\s*:|\[rules\]|"
    r"tracked\s+memory\s+facts\s*:|\[tracked\s+memory\s+facts\]|"
    r"recent\s+trajectory\s*:|recent\s+actions\s*:|"
    r"learned\s+workflow\s+macros\b|registered\s+macros\s*:|available\s+macros\s*:|\[registered\s+macros\]|"
    r"\[saved\s+checkpoints\]|saved\s+checkpoints\s*:|"
    r"\[entities\]|\[episodic\s+beats\]|\[lead\s+ledger\]|lead\s+ledger\s*:|"
    r"\[timeline\b|\[narrative\b|\[objective\b|\[meta-branch\b|"
    r"memory\s+ledger\s+is\s+currently\s+empty\.?"
    r")",
    re.I,
)
_PERSISTENT_WM_BULLET_RE = re.compile(
    r"^-\s*(?:\[rule-[^\]]+\]|\[macro[^\]]*\]|\((?:general|narrative|scene|episode|persistent|world|combat|battle|inventory|rules?|leads?)\)|step\s+\d+\b)",
    re.I,
)
_STANDALONE_VERIFIED_ANCHOR_LINE_RE = re.compile(
    r"^\s*(?:-\s*)?\[Verified\s+(?:Target|Key):[^\]]+\]\s*$",
    re.I,
)


def strip_mrs_overlay_blocks(
    raw_wm: str,
    *,
    retract_keys: set[str] | None = None,
) -> str:
    """Deterministically strip Stage 4 transient `[Meta-Recovery Directive ...]` multiline blocks (`P0-2`).

    Uses explicit persisted memory section boundaries (`Learned Rules:`, `Tracked Memory Facts:`,
    `Recent Trajectory:`, `[Entities]`, `[Episodic Beats]`, `[Lead Ledger]`, `[Saved Checkpoints]`,
    `[Registered Macros]`, `[Meta-Branch ...]`, or explicit persisted bullet entries) so unindented
    continuation prose and temporary `[Verified Target/Key]` lines inside an overlay block can NEVER
    leak out or be promoted as persisted rules, while legitimate persisted `Learned Rules:` carrying
    M8.3 `[Verified Target: ...]` / `[Verified Key: ...]` anchors remain 100% intact.
    """
    text = str(raw_wm or "")
    if not text.strip():
        return text
    retract_norm = {str(k).strip().lower() for k in (retract_keys or set()) if str(k).strip()}

    lines = text.splitlines()
    kept: list[str] = []
    skipping_directive = False
    for line in lines:
        stripped = line.strip()
        stripped_bullet = stripped[2:].lstrip() if stripped.startswith("- ") else stripped
        low_bullet = stripped_bullet.lower()
        low_stripped = stripped.lower()

        if any(low_bullet.startswith(pref) or pref in low_stripped for pref in _MRS_DIRECTIVE_MARKERS):
            skipping_directive = True
            continue

        if skipping_directive:
            # Stay in directive-skip mode across blank lines, unindented multi-paragraph prose,
            # bullet steps (`- Step 2: ...`), indented pseudo-headers (`  Rules:`), and temporary
            # `[Verified Target/Key]` lines until an explicit UNINDENTED top-level persisted memory
            # section header (or EOF)! (`P0-2`)
            if not stripped:
                continue
            if _STANDALONE_VERIFIED_ANCHOR_LINE_RE.match(stripped):
                continue
            is_unindented = bool(line) and not line[0].isspace()
            if not (is_unindented and _PERSISTENT_WM_SECTION_HEADER_RE.match(stripped)):
                continue
            skipping_directive = False

        # Drop orphan standalone `[Verified Target/Key]` lines that have no persisted rule/fact context
        if _STANDALONE_VERIFIED_ANCHOR_LINE_RE.match(stripped):
            continue

        if retract_norm:
            low_line = stripped.lower()
            drop_retracted = False
            for rk in retract_norm:
                if (
                    low_bullet.startswith(f"{rk}:")
                    or low_bullet.startswith(f"{rk} ")
                    or low_bullet.startswith(f"[{rk}]")
                    or f"({rk})" in low_line
                    or re.search(rf"(?<![a-z0-9_-]){re.escape(rk)}(?:\s*[:=\]\)]|$)", low_line) is not None
                ):
                    drop_retracted = True
                    break
            if drop_retracted:
                continue

        kept.append(line)

    cleaned = "\n".join(kept).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned if cleaned else "(empty)"


_SYSTEM_GOAL_LINE_RE = re.compile(r"(?m)^Goal:\s*(.+)$")
_SYSTEM_FORBIDDEN_PATTERNS_RE = re.compile(
    r"(?im)^Strict Safety Forbidden Patterns[^:]*:\s*\[([^\]]*)\]",
)
_PROGRESS_ADVISORY_BLOCK_RE = re.compile(
    r"(?:^|\n)(\[Progress Advisory\][\s\S]*?)(?=\n\n|\Z)",
)


def resolve_allowed_capabilities_v32(
    *,
    surface_mode: str = "dom",
    run_policy: dict[str, Any] | None = None,
    expose_inspect_zone: bool = False,
    expose_narrative_search: bool = True,
    declared_capabilities: Sequence[str] | None = None,
) -> list[str]:
    """Compute the exact `mode='tool_call'` capability allowlist matching runtime policy & surface."""
    surf = str(surface_mode or "dom").strip().lower()
    checkpoint_policy = str((run_policy or {}).get("checkpoint") or "").strip().lower()
    allow_checkpoint = checkpoint_policy != "forbidden"

    if declared_capabilities is not None:
        caps: list[str] = []
        seen: set[str] = set()
        for raw_c in declared_capabilities:
            c = str(raw_c or "").strip()
            if not c or c in _FORBIDDEN_TOOL_CALL_CAPABILITIES or c in seen:
                continue
            if not allow_checkpoint and c in ("session.checkpoint", "session.restore"):
                continue
            if c == "ui.inspect_zone" and (not expose_inspect_zone or surf == "pixel"):
                continue
            if c == "memory.search_narrative" and not expose_narrative_search:
                continue
            seen.add(c)
            caps.append(c)
        return caps

    caps = ["ui.screenshot", "ui.ocr"]
    if expose_inspect_zone and surf != "pixel":
        caps.append("ui.inspect_zone")
    if allow_checkpoint:
        caps.extend(["session.checkpoint", "session.restore"])
    if surf == "pixel":
        caps.append("memory.locate_frame")
    caps.append("memory.query_topology")
    if expose_narrative_search:
        caps.append("memory.search_narrative")
    caps.extend(["memory.query", "memory.write", "memory.record_rule", "memory.register_macro"])
    return caps


def build_atomic_system_prompt_v32(
    *,
    surface_mode: str = "dom",
    run_policy: dict[str, Any] | None = None,
    expose_inspect_zone: bool = False,
    expose_narrative_search: bool = True,
    forbidden_patterns: Sequence[str] | None = None,
    available_keys: Sequence[str] | None = None,
    goal: str | None = None,
    declared_capabilities: Sequence[str] | None = None,
) -> tuple[str, list[str]]:
    """Build a policy- and surface-aligned `v3.2` system prompt together with its exact allowed tool capability set."""
    surf = str(surface_mode or "dom").strip().lower()
    is_pixel = surf == "pixel"
    allowed_caps = resolve_allowed_capabilities_v32(
        surface_mode=surf,
        run_policy=run_policy,
        expose_inspect_zone=expose_inspect_zone,
        expose_narrative_search=expose_narrative_search,
        declared_capabilities=declared_capabilities,
    )
    cap_set = set(allowed_caps)
    has_inspect_zone = "ui.inspect_zone" in cap_set
    has_checkpoint = "session.checkpoint" in cap_set or "session.restore" in cap_set
    has_narrative = "memory.search_narrative" in cap_set
    has_locate_frame = "memory.locate_frame" in cap_set

    clean_forbidden = [str(p).strip() for p in (forbidden_patterns or ()) if str(p).strip() and str(p).strip().lower() != "none"]
    forbidden_str = ", ".join(clean_forbidden) if clean_forbidden else "none"

    ui_surface_caps = ["ui.observe", "ui.screenshot", "ui.ocr"]
    if has_inspect_zone:
        ui_surface_caps.append("ui.inspect_zone")
    ui_surface_caps.extend(["ui.act", "ui.run_macro"])

    mem_ledger_caps = ["memory.query", "memory.write", "memory.record_rule", "memory.register_macro"]
    if has_narrative:
        mem_ledger_caps.append("memory.search_narrative")
    if "memory.query_topology" in cap_set:
        mem_ledger_caps.append("memory.query_topology")

    reg_tool_lines = [
        f"- ui.surface ({', '.join(ui_surface_caps)})",
        f"- memory.ledger ({', '.join(mem_ledger_caps)})",
    ]
    if has_locate_frame:
        reg_tool_lines.append("- memory.place (memory.locate_frame)")
    if has_checkpoint:
        ckpt_caps = [c for c in ("session.checkpoint", "session.restore") if c in cap_set]
        reg_tool_lines.append(f"- session.state ({', '.join(ckpt_caps)})")

    cap_pipe = "|".join(allowed_caps)
    keys_clean = [str(k).strip() for k in (available_keys or ()) if str(k).strip()]
    keys_str = ", ".join(keys_clean) if keys_clean else "up, down, left, right, a, b, start, select"

    lines: list[str] = [
        "You are AIRI, a general-purpose interactive game agent operating purely through universal atomic observation, input & memory tools.",
    ]
    if goal and str(goal).strip():
        lines.append(f"Goal: {str(goal).strip()}")
    lines.append(f"Strict Safety Forbidden Patterns (NEVER interact with matching controls): [{forbidden_str}]")
    lines.append("Registered Tools:")
    lines.extend(reg_tool_lines)
    lines.append("")
    lines.append("Output ONE JSON object only (no markdown outside JSON):")

    if is_pixel:
        tool_hint_parts = [
            'For zoomed inspection: capability="ui.screenshot", input={"label":"zoom","region":[x1,y1,x2,y2]} (normalized 0..1 coordinates).',
            'For text reading: capability="ui.ocr", input={"region":[0,0.6,1,1]} (region optional).',
        ]
        if has_narrative:
            tool_hint_parts.append('For searching earlier dialogue/clues: capability="memory.search_narrative", input={"query":"..."}.')
        if has_checkpoint:
            tool_hint_parts.append('For state checkpoint/restore: capability="session.checkpoint", input={"label":"..."}; capability="session.restore", input={"slotId":"..."}.')
        lines.extend(
            [
                "1. Optional tool call before acting (capture zoomed crop, query OCR/place/memory, record rule, or save reusable workflow macro):",
                f'   {{"mode":"tool_call","capability":"{cap_pipe}","input":{{...}},"rationale":"..."}}',
                f"   {' '.join(tool_hint_parts)}",
                "2. Atomic input action:",
                '   {"mode":"act","action":{"op":"press_key","key":"<from availableKeys>","repeat":1}|{"op":"wait","ms":800},"goalStatus":"in_progress|achieved","rationale":"...","memoryNotes":[{"key":"...","scope":"general","fact":"...","hidden":false}]}',
                f"   Allowed press_key keys: [{keys_str}]. repeat may be 1..4 (1 for doors/menus/dialogue; 2..3 along clear corridors).",
                "3. Execute a learned macro from memory:",
                '   {"mode":"run_macro","macroId":"...","goalStatus":"in_progress|achieved","rationale":"...","memoryNotes":[]}',
                "",
                "General Exploration & Canonical Progress Rules:",
                "- Ground every decision in the attached current screen image and frame diffs; never hallucinate unseen map layout.",
                "- If previous input had pixelDiffPrev < 0.005 (no visual change) or Spatial Topology marks a direction blocked, pivot to an unobstructed direction or interactive control.",
                "- NEVER repeat two ui.screenshot calls back-to-back in the same step: once Tool Scratchpad contains a zoom/OCR receipt, immediately output mode='act'.",
                "- Advisory Progress: avoid reversible UI-inspection oscillations or passive stalls that do not advance position, battle HP, inventory, or dialogue; prioritize irreversible game progress.",
                "- Concise Thinking Mode: when Thinking Mode is ENABLED, write <= 3 concise bullet points inside <think>...</think> (total 180..750 chars: 1. Visual/Diff facts; 2. Blocking/Strategy check; 3. Exact next action), then close </think> and emit ONE strict JSON object.",
                "- Fast Mode (Tier 1): output NO <think> block and emit ONE strict JSON object directly.",
            ]
        )
    else:
        tool_hint_parts = []
        if has_inspect_zone:
            tool_hint_parts.append('For hidden elements in a truncated zone: capability="ui.inspect_zone", input={"zone":"<zone>"}.')
        if has_narrative:
            tool_hint_parts.append('For exact earlier dialogue/clue recall: capability="memory.search_narrative", input={"query":"..."}.')
        if has_checkpoint:
            tool_hint_parts.append('For branch save/restore: capability="session.checkpoint", input={"label":"..."}; capability="session.restore", input={"slotId":"..."}.')
        tool_hint_parts.append('For memory.register_macro: input={"macroId":"...","name":"...","description":"...","steps":[{"op":"click","nameIncludes":"..."}]}')
        action_fields_line = (
            '   Action fields: click:{op:"click",ref}|{op:"click",x,y}; select:{op:"select",ref,value}; '
            'type:{op:"type",ref,text,submit?:true}; press_key:{op:"press_key",key:"ArrowLeft|ArrowUp|ArrowRight|ArrowDown|Enter|Escape|..."}; '
            'drag:{op:"drag",fromRef?,toRef?,fromX?,fromY?,toX?,toY?}; scroll:{op:"scroll",ref?,deltaY:320}; wait:{op:"wait",ms:1500}.'
        )
        lines.extend(
            [
                "1. Optional tool call before acting:",
                f'   {{"mode":"tool_call","capability":"{cap_pipe}","input":{{...}},"rationale":"..."}}',
                f"   {' '.join(tool_hint_parts)}",
                "2. Atomic input action:",
                '   {"mode":"act","action":{"op":"click|select|type|press_key|drag|scroll|hover|wait",...},"goalStatus":"in_progress|achieved","rationale":"...","memoryNotes":[{"key":"...","scope":"general","fact":"...","hidden":false}]}',
                action_fields_line,
                *(
                    [f"   Allowed press_key keys: [{', '.join(keys_clean)}]."]
                    if (surf == "mixed" and keys_clean)
                    else []
                ),
                "3. Execute a learned macro from memory:",
                '   {"mode":"run_macro","macroId":"...","goalStatus":"in_progress|achieved","rationale":"...","memoryNotes":[]}',
                "",
                "General Exploration & Canonical Progress Rules:",
                "- Never click controls in banner/navigation site chrome headers or forbidden matchmaking controls.",
                "- When a modal dialog or open workspace panel offers valid refs, reference an exact enabled ref from Interactive Elements.",
                "- When typing into a DOM textbox/command input, always bind its explicit ref (e.g. {\"op\":\"type\",\"ref\":\"e1\",\"text\":\"...\",\"submit\":true}).",
                "- When Tool Scratchpad already has a tool receipt this turn, immediately output mode='act' without repeating screenshot/tool calls.",
                "- Advisory Progress: avoid reversible UI-inspection toggles (opening/closing card details, toggling watch markers) or passive pass loops that do not advance score, board state, or story progression; prioritize irreversible progression moves.",
                "- Concise Thinking Mode: when Thinking Mode is ENABLED, write <= 3 concise bullet points inside <think>...</think> (total 180..750 chars: 1. UI/Diff facts; 2. Strategy/Progress check; 3. Exact next action), then close </think> and emit ONE strict JSON object.",
                "- Fast Mode (Tier 1): output NO <think> block and emit ONE strict JSON object directly.",
            ]
        )

    return "\n".join(lines), allowed_caps

ATOMIC_PIXEL_SYSTEM_PROMPT_V32 = "\n".join(
    [
        "You are AIRI, a general-purpose interactive game agent operating purely through universal atomic observation, input & memory tools.",
        "Strict Safety Forbidden Patterns (NEVER interact with matching controls): [none]",
        "Registered Tools:",
        "- ui.surface (ui.observe, ui.screenshot, ui.ocr, ui.act, ui.run_macro)",
        "- memory.ledger (memory.query, memory.write, memory.record_rule, memory.register_macro, memory.search_narrative, memory.query_topology)",
        "- memory.place (memory.locate_frame)",
        "- session.state (session.checkpoint, session.restore)",
        "",
        "Output ONE JSON object only (no markdown outside JSON):",
        "1. Optional tool call before acting (capture zoomed crop, query OCR/place/narrative/memory, record rule, checkpoint/restore, or save reusable workflow macro):",
        '   {"mode":"tool_call","capability":"ui.screenshot|ui.ocr|memory.locate_frame|memory.query_topology|memory.search_narrative|memory.query|memory.write|memory.record_rule|memory.register_macro|session.checkpoint|session.restore","input":{...},"rationale":"..."}',
        '   For zoomed inspection: capability="ui.screenshot", input={"label":"zoom","region":[x1,y1,x2,y2]} (normalized 0..1 coordinates). For text reading: capability="ui.ocr", input={"region":[0,0.6,1,1]} (region optional).',
        "2. Atomic input action:",
        '   {"mode":"act","action":{"op":"press_key","key":"<from availableKeys>","repeat":1}|{"op":"wait","ms":800},"goalStatus":"in_progress|achieved","rationale":"...","memoryNotes":[{"key":"...","scope":"general","fact":"...","hidden":false}]}',
        "   Allowed press_key keys: [up, down, left, right, a, b, start, select]. repeat may be 1..4 (1 for doors/menus/dialogue; 2..3 along clear corridors).",
        "3. Execute a learned macro from memory:",
        '   {"mode":"run_macro","macroId":"...","goalStatus":"in_progress|achieved","rationale":"...","memoryNotes":[]}',
        "",
        "General Exploration & Canonical Progress Rules:",
        "- Ground every decision in the attached current screen image and frame diffs; never hallucinate unseen map layout.",
        "- If previous input had pixelDiffPrev < 0.005 (no visual change) or Spatial Topology marks a direction blocked, pivot to an unobstructed direction or interactive control.",
        "- NEVER repeat two ui.screenshot calls back-to-back in the same step: once Tool Scratchpad contains a zoom/OCR receipt, immediately output mode='act'.",
        "- Advisory Progress: avoid reversible UI-inspection oscillations or passive stalls that do not advance position, battle HP, inventory, or dialogue; prioritize irreversible game progress.",
        "- Concise Thinking Mode: when Thinking Mode is ENABLED, write <= 3 concise bullet points inside <think>...</think> (total 180..750 chars: 1. Visual/Diff facts; 2. Blocking/Strategy check; 3. Exact next action), then close </think> and emit ONE strict JSON object.",
        "- Fast Mode (Tier 1): output NO <think> block and emit ONE strict JSON object directly.",
    ]
)

ATOMIC_DOM_SYSTEM_PROMPT_V32 = "\n".join(
    [
        "You are AIRI, a general-purpose interactive game agent operating purely through universal atomic observation, input & memory tools.",
        "Registered Tools:",
        "- ui.surface (ui.observe, ui.screenshot, ui.ocr, ui.act, ui.run_macro)",
        "- memory.ledger (memory.query, memory.write, memory.record_rule, memory.register_macro, memory.search_narrative, memory.query_topology)",
        "- session.state (session.checkpoint, session.restore)",
        "",
        "Output ONE JSON object only (no markdown outside JSON):",
        "1. Optional tool call before acting:",
        '   {"mode":"tool_call","capability":"ui.screenshot|ui.ocr|memory.search_narrative|memory.query_topology|memory.query|memory.write|memory.record_rule|memory.register_macro|session.checkpoint|session.restore","input":{...},"rationale":"..."}',
        '   For memory.register_macro: input={"macroId":"...","name":"...","description":"...","steps":[{"op":"click","nameIncludes":"..."}]}',
        "2. Atomic input action:",
        '   {"mode":"act","action":{"op":"click|select|type|press_key|drag|scroll|hover|wait",...},"goalStatus":"in_progress|achieved","rationale":"...","memoryNotes":[{"key":"...","scope":"general","fact":"...","hidden":false}]}',
        '   Action fields: click:{op:"click",ref}|{op:"click",x,y}; select:{op:"select",ref,value}; type:{op:"type",ref,text,submit?:true}; press_key:{op:"press_key",key:"ArrowLeft|ArrowUp|ArrowRight|ArrowDown|Enter|Escape|..."}; drag:{op:"drag",fromRef?,toRef?,fromX?,fromY?,toX?,toY?}; scroll:{op:"scroll",ref?,deltaY:320}; wait:{op:"wait",ms:1500}.',
        "3. Execute a learned macro from memory:",
        '   {"mode":"run_macro","macroId":"...","goalStatus":"in_progress|achieved","rationale":"...","memoryNotes":[]}',
        "",
        "General Exploration & Canonical Progress Rules:",
        "- Never click controls in banner/navigation site chrome headers or forbidden matchmaking controls.",
        "- When a modal dialog or open workspace panel offers valid refs, reference an exact enabled ref from Interactive Elements.",
        "- When typing into a DOM textbox/command input, always bind its explicit ref (e.g. {\"op\":\"type\",\"ref\":\"e1\",\"text\":\"...\",\"submit\":true}).",
        "- When Tool Scratchpad already has a tool receipt this turn, immediately output mode='act' without repeating screenshot/tool calls.",
        "- Advisory Progress: avoid reversible UI-inspection toggles (opening/closing card details, toggling watch markers) or passive pass loops that do not advance score, board state, or story progression; prioritize irreversible progression moves.",
        "- Concise Thinking Mode: when Thinking Mode is ENABLED, write <= 3 concise bullet points inside <think>...</think> (total 180..750 chars: 1. UI/Diff facts; 2. Strategy/Progress check; 3. Exact next action), then close </think> and emit ONE strict JSON object.",
        "- Fast Mode (Tier 1): output NO <think> block and emit ONE strict JSON object directly.",
    ]
)

ATOMIC_PIXEL_SYSTEM_PROMPT = "\n".join(
    [
        "You are AIRI, a general-purpose interactive game agent operating purely through universal atomic observation, input & memory tools.",
        "Strict Safety Forbidden Patterns (NEVER interact with matching controls): [none]",
        "Registered Tools:",
        "- ui.surface (ui.observe, ui.screenshot, ui.ocr, ui.act, ui.run_macro)",
        "- memory.ledger (memory.query, memory.write, memory.record_rule, memory.register_macro)",
        "- memory.place (memory.locate_frame)",
        "",
        "Output ONE JSON object only (no markdown outside JSON):",
        "1. Optional tool call before acting (capture zoomed crop, query OCR/place/memory, record rule, or save reusable workflow macro):",
        '   {"mode":"tool_call","capability":"ui.screenshot|ui.ocr|memory.locate_frame|memory.query|memory.write|memory.record_rule|memory.register_macro","input":{...},"rationale":"..."}',
        '   For zoomed inspection: capability="ui.screenshot", input={"label":"zoom","region":[x1,y1,x2,y2]} (normalized 0..1 coordinates). For text reading: capability="ui.ocr", input={"region":[0,0.6,1,1]} (region optional).',
        "2. Atomic input action:",
        '   {"mode":"act","action":{"op":"press_key","key":"<from availableKeys>","repeat":1}|{"op":"wait","ms":800},"goalStatus":"in_progress|achieved","rationale":"...","memoryNotes":[{"key":"...","scope":"general","fact":"...","hidden":false}]}',
        "   Allowed press_key keys: [up, down, left, right, a, b, start, select]. repeat may be 1..4 (1 for doors/menus/dialogue; 2..3 along clear corridors).",
        "3. Execute a learned macro from memory:",
        '   {"mode":"run_macro","macroId":"...","goalStatus":"in_progress|achieved","rationale":"...","memoryNotes":[]}',
        "",
        "General Exploration & Discipline Rules:",
        "- Ground every decision in the attached current screen image and frame diffs; never hallucinate unseen map layout.",
        "- If previous input had pixelDiffPrev < 0.005 (no visual change), pivot immediately to a different direction or interactive button on the next step.",
        "- NEVER repeat two ui.screenshot calls back-to-back in the same step: once Tool Scratchpad contains a zoom/OCR receipt, immediately output mode='act'.",
        "- When OPEN DIAGNOSTIC ASSESSMENT is active, include valid decisionAudit ({diagnosisId, acknowledgedHypothesisId, changedApproach:true, correctionSummary, verificationPlan[]}) and avoid failedApproachSignatures.",
        "- Concise Thinking Mode: when Thinking Mode is ENABLED, write <= 3 concise bullet points inside <think>...</think> (total 180..750 chars: 1. Visual/Diff facts; 2. Blocking/Strategy check; 3. Exact next action), then close </think> and emit ONE strict JSON object.",
        "- Fast Mode (Tier 1): output NO <think> block and emit ONE strict JSON object directly.",
    ]
)

ATOMIC_DOM_SYSTEM_PROMPT = "\n".join(
    [
        "You are AIRI, a general-purpose interactive game agent operating purely through universal atomic observation, input & memory tools.",
        "Registered Tools:",
        "- ui.surface (ui.observe, ui.screenshot, ui.ocr, ui.act, ui.run_macro)",
        "- memory.ledger (memory.query, memory.write, memory.record_rule, memory.register_macro)",
        "",
        "Output ONE JSON object only (no markdown outside JSON):",
        "1. Optional tool call before acting:",
        '   {"mode":"tool_call","capability":"ui.screenshot|ui.ocr|memory.query|memory.write|memory.record_rule|memory.register_macro","input":{...},"rationale":"..."}',
        '   For memory.register_macro: input={"macroId":"...","name":"...","description":"...","steps":[{"op":"click","nameIncludes":"..."}]}',
        "2. Atomic input action:",
        '   {"mode":"act","action":{"op":"click|select|type|press_key|drag|scroll|hover|wait",...},"goalStatus":"in_progress|achieved","rationale":"...","memoryNotes":[{"key":"...","scope":"general","fact":"...","hidden":false}]}',
        '   Action fields: click:{op:"click",ref}|{op:"click",x,y}; select:{op:"select",ref,value}; type:{op:"type",ref?,text,submit?}; press_key:{op:"press_key",key:"ArrowLeft|ArrowUp|ArrowRight|ArrowDown|Enter|Escape|..."}; drag:{op:"drag",fromRef?,toRef?,fromX?,fromY?,toX?,toY?}; scroll:{op:"scroll",ref?,deltaY:320}; wait:{op:"wait",ms:1500}.',
        "3. Execute a learned macro from memory:",
        '   {"mode":"run_macro","macroId":"...","goalStatus":"in_progress|achieved","rationale":"...","memoryNotes":[]}',
        "",
        "General Exploration & Discipline Rules:",
        "- Never click controls in banner/navigation site chrome headers or forbidden matchmaking controls.",
        "- When a modal dialog or open workspace panel offers valid refs, reference an exact enabled ref from Interactive Elements.",
        "- When Tool Scratchpad already has a tool receipt this turn, immediately output mode='act' without repeating screenshot/tool calls.",
        "- When OPEN DIAGNOSTIC ASSESSMENT is active, include valid decisionAudit ({diagnosisId, acknowledgedHypothesisId, changedApproach:true, correctionSummary, verificationPlan[]}) and avoid failedApproachSignatures.",
        "- Concise Thinking Mode: when Thinking Mode is ENABLED, write <= 3 concise bullet points inside <think>...</think> (total 180..750 chars: 1. UI/Diff facts; 2. Strategy/Diagnostic check; 3. Exact next action), then close </think> and emit ONE strict JSON object.",
        "- Fast Mode (Tier 1): output NO <think> block and emit ONE strict JSON object directly.",
    ]
)


def _link_or_copy(src: Path, dst: Path) -> None:
    """Export an independent regular-file byte-verified copy of `src` to `dst` (`V2-10` / `V2-12`).

    - Never preserves a symlink at `dst` (unlinks any existing symlink before writing a regular file copy).
    - Avoids hard-linking mutable source files into training artifacts and re-verifies SHA-256
      when `dst` already exists, atomically rewriting `dst` if corrupted or sharing `src`'s inode.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_bytes = src.read_bytes()
    expected_sha = hashlib.sha256(src_bytes).hexdigest()
    if dst.is_symlink():
        dst.unlink()
    elif dst.exists():
        if os.path.abspath(str(src)) == os.path.abspath(str(dst)):
            return
        if dst.is_file():
            try:
                same_inode = os.path.samefile(src, dst)
            except OSError:
                same_inode = False
            if not same_inode:
                try:
                    if hashlib.sha256(dst.read_bytes()).hexdigest() == expected_sha:
                        return
                except OSError:
                    pass
    tmp_dst = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    try:
        shutil.copy2(src, tmp_dst)
        if hashlib.sha256(tmp_dst.read_bytes()).hexdigest() != expected_sha:
            tmp_dst.write_bytes(src_bytes)
        os.replace(tmp_dst, dst)
    finally:
        if tmp_dst.exists():
            try:
                tmp_dst.unlink()
            except OSError:
                pass
    if dst.is_symlink() or not dst.is_file() or hashlib.sha256(dst.read_bytes()).hexdigest() != expected_sha:
        raise IOError(f"Exported image integrity check failed after copy: {dst}")


def _strip_think_tags(raw: str) -> str:
    text = str(raw or "")
    text = re.sub(r"</?think>", " ", text, flags=re.I)
    text = _BUDGET_CUTOFF_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def compress_concise_think(
    raw_think: str,
    rationale: str,
    *,
    min_chars: int = 180,
    max_chars: int = 750,
    obs_hint: str = "",
    strategy_hint: str = "",
    action_summary: str = "",
) -> str:
    """Distill arbitrary-length reasoning into a 3-bullet structured `<think>` within `[min_chars, max_chars]`."""
    lo = max(60, int(min_chars))
    hi = max(lo + 40, int(max_chars))

    cleaned = _strip_think_tags(raw_think)
    clean_rat = re.sub(r"\s+", " ", str(rationale or "")).strip()
    sentences = [s.strip(" -*\t") for s in re.split(r"(?<=[。！？.!?])\s+|\n+", cleaned) if s.strip(" -*\t")]

    obs_part = str(obs_hint or "").strip()
    strat_part = str(strategy_hint or "").strip()
    act_part = str(action_summary or "").strip()

    if not obs_part and sentences:
        obs_part = sentences[0]
    if not strat_part:
        if len(sentences) >= 2:
            strat_part = sentences[-1] if sentences[-1] != obs_part else sentences[min(1, len(sentences) - 1)]
        elif clean_rat:
            strat_part = clean_rat
    if not obs_part:
        obs_part = clean_rat or "Current frame and surface diff inspected."
    if not strat_part:
        strat_part = "Avoid repeating blocked or low-progress controls and verify observable state transition."
    if not act_part:
        act_part = clean_rat or "Execute atomic action now."
    elif clean_rat and clean_rat not in act_part:
        act_part = f"{act_part} — {clean_rat}"

    def _cap(text: str, limit: int) -> str:
        t = re.sub(r"\s+", " ", text).strip()
        if len(t) <= limit:
            return t
        cut = t[: max(16, limit - 1)].rstrip()
        for sep in ("。", ". ", "；", "; ", ", ", " "):
            idx = cut.rfind(sep)
            if idx >= int(len(cut) * 0.55):
                cut = cut[:idx].rstrip()
                break
        return cut + "…"

    def _strip_step_prefix(text: str) -> str:
        return re.sub(
            r"^(?:\d+\)\s*(?:Visual/Diff|Check|Decision|Verify)\s*:\s*)+",
            "",
            str(text or "").strip(),
            flags=re.I,
        ).strip()

    obs_part = _strip_step_prefix(obs_part)
    strat_part = _strip_step_prefix(strat_part)
    act_part = _strip_step_prefix(act_part)

    b1_lim = max(60, int(hi * 0.34))
    b2_lim = max(60, int(hi * 0.34))
    b3_lim = max(60, hi - b1_lim - b2_lim - 42)
    b1_body = _cap(obs_part, b1_lim)
    b2_body = _cap(strat_part, b2_lim)
    b3_body = _cap(act_part, b3_lim)

    # Strictly enforce the `<= 3 concise bullet points` Tier-2 prompt contract (NEVER append a 4th bullet!).
    out = f"1) Visual/Diff: {b1_body}\n2) Check: {b2_body}\n3) Decision: {b3_body}".strip()
    if len(out) < lo:
        if len(b2_body) < 48:
            b2_body = _cap(
                f"{b2_body} Ground choice in visible controls, active constraints, and avoid repeating stalled inputs.",
                b2_lim,
            )
        extra_verify = clean_rat if (clean_rat and clean_rat not in b3_body) else "Verify observable surface state change after this single atomic step."
        b3_body = _cap(f"{b3_body} {extra_verify}".strip(), max(b3_lim, hi - len(b1_body) - len(b2_body) - 52))
        out = f"1) Visual/Diff: {b1_body}\n2) Check: {b2_body}\n3) Decision: {b3_body}".strip()
        if len(out) < lo:
            b3_body = _cap(
                f"{b3_body} Confirm observable UI/frame transition matches the intended milestone before the next decision.",
                max(b3_lim, hi - len(b1_body) - len(b2_body) - 52),
            )
            out = f"1) Visual/Diff: {b1_body}\n2) Check: {b2_body}\n3) Decision: {b3_body}".strip()

    if len(out) > hi:
        # Shrink bullet 3 first so all 3 headings remain intact and <= 3 bullets
        over = len(out) - hi
        b3_body = _cap(b3_body, max(32, len(b3_body) - over - 2))
        out = f"1) Visual/Diff: {b1_body}\n2) Check: {b2_body}\n3) Decision: {b3_body}".strip()
        if len(out) > hi:
            out = out[: hi - 1].rstrip()
    return out


_FOURTH_BULLET_LINE_RE = re.compile(r"(?m)^\s*4\)\s*(?:Verify|Verification|Next|Check|Action)?\s*:?\s*(.*)$")
_ANY_FOURTH_BULLET_RE = re.compile(r"(?:^|\n)\s*4\)\s*")
_SYS_DUAL_FAST_LINE_RE = re.compile(r"(?m)^\s*-\s*Fast Mode\s*\(Tier 1\):[^\n]*\n?")
_SYS_MODE_TAIL_RE = re.compile(
    r"(?m)^\s*(?:Thinking Mode:\s*ENABLED[^\n]*|Fast Mode:\s*Tier 1[^\n]*)\n?"
)
_USR_MODE_TAIL_RE = re.compile(
    r"(?m)\n*\s*(?:Thinking Mode:\s*ENABLED[^\n]*|Fast Mode:\s*Tier 1[^\n]*)\s*$"
)
CANONICAL_V32_TIER2_SYSTEM_TAIL = (
    "Thinking Mode: ENABLED (Tier 2 deliberation). Reason concisely in <= 3 bullets inside "
    "<think>...</think> (180..750 chars), then immediately output the single JSON object."
)
CANONICAL_V32_TIER1_SYSTEM_TAIL = (
    "Fast Mode: Tier 1 direct decision. Output strict JSON directly."
)


def has_fourth_bullet_in_think(reply_text: str) -> bool:
    """Return True iff `reply_text` contains a `<think>` block with a `4)` numbered bullet."""
    m = _THINK_RE.search(str(reply_text or ""))
    if not m:
        return False
    return bool(_ANY_FOURTH_BULLET_RE.search(m.group(1) or ""))


def normalize_tier2_think_max_3_bullets(
    reply_text: str,
    *,
    min_chars: int = 180,
    max_chars: int = 750,
) -> tuple[str, bool]:
    """Fold any `4)` bullet inside `<think>...</think>` into bullet `3)` cleanly (`<= 3` bullets, `180..750` chars).

    Returns `(updated_reply, was_modified)`. Preserves the JSON payload byte-for-byte.
    """
    raw = str(reply_text or "")
    m = _THINK_RE.search(raw)
    if not m:
        return raw, False
    think_body = (m.group(1) or "").strip()
    if not think_body or not _ANY_FOURTH_BULLET_RE.search(think_body):
        return raw, False

    lines = [ln.rstrip() for ln in think_body.splitlines() if ln.strip()]
    kept: list[str] = []
    extra_fragments: list[str] = []
    for ln in lines:
        m4 = re.match(r"^\s*([4-9])\)\s*(?:Verify|Verification|Check|Decision)?\s*:?\s*(.*)$", ln, flags=re.I)
        if m4:
            frag = m4.group(2).strip()
            if frag:
                extra_fragments.append(frag)
        else:
            kept.append(ln)

    if not kept:
        kept = [
            "1) Visual/Diff: 核对当前可见画面与状态变化。",
            "2) Check: 结合当前约束条件排除无效重复动作。",
            "3) Decision: 执行目标原子操作并核对后续画面反馈。",
        ]

    # Fold non-redundant 4th-bullet verification note cleanly into bullet 3 (strictly <= 3 bullets)
    if extra_fragments:
        merged_extra = " ".join(extra_fragments).strip()
        last_line = kept[-1]
        if merged_extra and merged_extra not in last_line:
            candidate_last = f"{last_line.rstrip('。.;； ')}；{merged_extra}"
            if len("\n".join([*kept[:-1], candidate_last])) <= max_chars:
                kept[-1] = candidate_last

    new_think = "\n".join(kept[:3]).strip()
    if len(new_think) < min_chars:
        pad_suffix = "；执行后立即核对界面状态变化以确认有效推进。"
        if pad_suffix not in new_think:
            new_think = f"{new_think.rstrip('。.;； ')}{pad_suffix}"
        if len(new_think) < min_chars:
            new_think = f"{new_think} 若无净变化则切换下一候选方案。"
    if len(new_think) > max_chars:
        new_think = new_think[: max_chars - 1].rstrip()

    # Final safety assertion: zero `4)` bullet remains
    new_think = _FOURTH_BULLET_LINE_RE.sub("", new_think).strip()
    prefix = raw[: m.start()]
    suffix = raw[m.end() :]
    rebuilt = f"{prefix}<think>\n{new_think}\n</think>{suffix}"
    return rebuilt, (rebuilt != raw)


def canonicalize_v32_prompt_mode_signals(row: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Unify Tier-1 / Tier-2 mode directive placement to the tail of `system` (matching live `prompt-composer.ts`).

    Fixes the `V4.6` split-placement collapse root cause where 59.9% of Tier-2 train rows placed
    `Thinking Mode: ENABLED` at the tail of `user` while `system` ended with `- Fast Mode (Tier 1): ...`.
    """
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 3:
        return row, False
    sys_raw = str(msgs[0].get("content") or "")
    usr_raw = str(msgs[1].get("content") or "")
    ast_raw = str(msgs[2].get("content") or "")

    m_th = _THINK_RE.search(ast_raw)
    is_tier2 = bool(m_th and m_th.group(1).strip())

    new_sys = _SYS_MODE_TAIL_RE.sub("", sys_raw).rstrip()
    if is_tier2:
        # Remove the contradictory `- Fast Mode (Tier 1): output NO <think>...` dual-mode footer from Tier-2 system prompts
        new_sys = _SYS_DUAL_FAST_LINE_RE.sub("", new_sys).rstrip()
        target_tail = CANONICAL_V32_TIER2_SYSTEM_TAIL
    else:
        target_tail = CANONICAL_V32_TIER1_SYSTEM_TAIL
    new_sys = f"{new_sys}\n{target_tail}" if new_sys else target_tail

    new_usr = _USR_MODE_TAIL_RE.sub("", usr_raw).rstrip()

    changed = (new_sys != sys_raw) or (new_usr != usr_raw)
    if not changed:
        return row, False
    out = json.loads(json.dumps(row))
    out["messages"][0]["content"] = new_sys
    out["messages"][1]["content"] = new_usr
    return out, True


def _normalize_sig_set(signatures: Sequence[str]) -> set[str]:
    return {str(s or "").strip().lower() for s in signatures if str(s or "").strip()}


def _build_candidate_signatures(op: str, target_key: str | None = None, macro_id: str | None = None) -> set[str]:
    sigs: set[str] = set()
    norm_op = str(op or "").strip().lower()
    norm_target = str(target_key or "").strip().lower()
    if norm_target:
        sigs.add(f"target:{norm_target}")
        if norm_op:
            sigs.add(f"{norm_op}:{norm_target}")
    elif norm_op:
        sigs.add(f"op:{norm_op}")
    if macro_id:
        sigs.add(f"macro:{str(macro_id).strip().lower()}")
    return sigs


def _describe_action_target_key(action: dict[str, Any]) -> str | None:
    op = str(action.get("op") or "").strip().lower()
    if op == "press_key":
        key = str(action.get("key") or "").strip()
        return f"key:{key}" if key else None
    if op == "wait":
        return "wait"
    if op == "scroll":
        return str(action.get("ref") or "viewport").strip() or "viewport"
    if op == "drag":
        return str(action.get("toRef") or action.get("fromRef") or "").strip() or None
    if action.get("ref"):
        return str(action["ref"]).strip()
    if action.get("x") is not None and action.get("y") is not None:
        return f"{action['x']},{action['y']}"
    return None


def _valid_norm_region(region: Any) -> bool:
    if not isinstance(region, list) or len(region) != 4:
        return False
    try:
        x1, y1, x2, y2 = (float(v) for v in region)
    except (TypeError, ValueError):
        return False
    return 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0


def _convert_point_to_coord_space(
    x: float,
    y: float,
    *,
    viewport_w: int,
    viewport_h: int,
    coord_space: str = "pixel",
    source_is_norm1000: bool = False,
) -> tuple[int, int]:
    """Unified point coordinate converter shared by element rendering and action formatting."""
    vw = max(1, int(viewport_w or 1280))
    vh = max(1, int(viewport_h or 800))
    cs = str(coord_space or "pixel").strip().lower()
    if cs == "norm1000":
        if source_is_norm1000:
            cx, cy = float(x), float(y)
        else:
            cx = (float(x) * 1000.0) / float(vw)
            cy = (float(y) * 1000.0) / float(vh)
        return max(0, min(1000, int(round(cx)))), max(0, min(1000, int(round(cy))))
    if source_is_norm1000:
        px = (float(x) * float(vw)) / 1000.0
        py = (float(y) * float(vh)) / 1000.0
    else:
        px, py = float(x), float(y)
    return max(0, min(vw, int(round(px)))), max(0, min(vh, int(round(py))))


def _validate_action_object(
    raw_action: Any,
    ref_set: set[str] | None,
    *,
    coord_space: str | None = None,
    viewport: tuple[int, int] | None = None,
) -> tuple[bool, str | None, dict[str, Any] | None]:
    if not isinstance(raw_action, dict):
        return False, "Missing or invalid atomic action object.", None
    op = str(raw_action.get("op") or "").strip().lower()
    if op not in _ALLOWED_ATOMIC_OPS:
        return False, f"Unsupported atomic op: {op!r}", None

    def _is_num(val: Any) -> bool:
        return isinstance(val, (int, float)) and not isinstance(val, bool)

    def _check_xy(x_val: Any, y_val: Any, label: str) -> tuple[bool, str | None]:
        if not (_is_num(x_val) and _is_num(y_val)):
            return False, f"{label} coordinates must be numeric"
        fx = float(x_val)
        fy = float(y_val)
        if not (math.isfinite(fx) and math.isfinite(fy)):
            return False, f"{label} coordinates must be finite: ({x_val!r}, {y_val!r})"
        cs = str(coord_space or "").strip().lower()
        if cs == "norm1000":
            if not (0.0 <= fx <= 1000.0 and 0.0 <= fy <= 1000.0):
                return False, f"{label} coordinates ({fx}, {fy}) outside norm1000 [0..1000]"
        elif cs == "pixel" and viewport is not None and viewport[0] > 0 and viewport[1] > 0:
            vw, vh = float(viewport[0]), float(viewport[1])
            if not (0.0 <= fx <= vw and 0.0 <= fy <= vh):
                return False, f"{label} coordinates ({fx}, {fy}) outside viewport {int(vw)}x{int(vh)}"
        elif fx < 0.0 or fy < 0.0:
            return False, f"{label} coordinates must be non-negative: ({fx}, {fy})"
        return True, None

    def _check_ref(ref_val: Any) -> tuple[bool, str | None]:
        if ref_val is None or str(ref_val).strip() == "":
            return False, None
        ref_str = str(ref_val).strip()
        if ref_set is not None and ref_str not in ref_set:
            return False, f"Unknown ref {ref_str!r}"
        return True, None

    if op in ("click", "hover"):
        has_ref = isinstance(raw_action.get("ref"), str) and bool(raw_action["ref"].strip())
        has_xy = _is_num(raw_action.get("x")) and _is_num(raw_action.get("y"))
        if not has_ref and not has_xy:
            return False, f"{op} requires ref or (x, y)", None
        if has_ref:
            ok_r, err_r = _check_ref(raw_action.get("ref"))
            if not ok_r:
                return False, err_r, None
        if has_xy:
            ok_xy, err_xy = _check_xy(raw_action.get("x"), raw_action.get("y"), op)
            if not ok_xy:
                return False, err_xy, None
        return True, None, raw_action

    if op == "select":
        ok_r, err_r = _check_ref(raw_action.get("ref"))
        if not raw_action.get("ref") or not ok_r:
            return False, err_r or "select requires valid ref", None
        if raw_action.get("value") is None:
            return False, "select requires value", None
        return True, None, raw_action

    if op == "type":
        if not isinstance(raw_action.get("text"), str):
            return False, "type requires text string", None
        if raw_action.get("ref"):
            ok_r, err_r = _check_ref(raw_action.get("ref"))
            if not ok_r:
                return False, err_r, None
        return True, None, raw_action

    if op == "press_key":
        key = str(raw_action.get("key") or "").strip()
        if not key:
            return False, "press_key requires non-empty key", None
        rep = raw_action.get("repeat")
        if rep is not None:
            if not _is_num(rep) or int(rep) < 1 or int(rep) > 4:
                return False, f"press_key repeat out of bounds: {rep!r}", None
        return True, None, raw_action

    if op == "drag":
        has_from_xy = _is_num(raw_action.get("fromX")) and _is_num(raw_action.get("fromY"))
        has_to_xy = _is_num(raw_action.get("toX")) and _is_num(raw_action.get("toY"))
        has_from = bool(raw_action.get("fromRef")) or has_from_xy
        has_to = bool(raw_action.get("toRef")) or has_to_xy
        if not has_from or not has_to:
            return False, "drag requires fromRef/fromXY and toRef/toXY", None
        for rk in ("fromRef", "toRef"):
            if raw_action.get(rk):
                ok_r, err_r = _check_ref(raw_action.get(rk))
                if not ok_r:
                    return False, err_r, None
        if has_from_xy:
            ok_xy, err_xy = _check_xy(raw_action.get("fromX"), raw_action.get("fromY"), "drag.from")
            if not ok_xy:
                return False, err_xy, None
        if has_to_xy:
            ok_xy, err_xy = _check_xy(raw_action.get("toX"), raw_action.get("toY"), "drag.to")
            if not ok_xy:
                return False, err_xy, None
        return True, None, raw_action

    if op == "scroll":
        if raw_action.get("ref"):
            ok_r, err_r = _check_ref(raw_action.get("ref"))
            if not ok_r:
                return False, err_r, None
        return True, None, raw_action

    if op == "wait":
        ms = raw_action.get("ms")
        if ms is not None and (not _is_num(ms) or ms <= 0 or ms > 10000):
            return False, f"wait ms invalid: {ms!r}", None
        return True, None, raw_action

    return False, f"Unhandled op {op!r}", None


def extract_declared_keys_from_prompt(prompt_text: str) -> list[str] | None:
    """Extract explicit hardware/press_key allowlist declared in system or user prompt text."""
    text = str(prompt_text or "")
    matches = _DECLARED_KEYS_RE.findall(text)
    if not matches:
        return None
    # Prefer the last declaration (user prompt overrides generic system fallback when present).
    raw_items = matches[-1].split(",")
    keys: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        tok = item.strip().strip("\"'")
        if not tok or tok == "...":
            continue
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            keys.append(low)
    return keys or None


def extract_element_names_from_prompt(prompt_text: str) -> dict[str, str]:
    """Parse `e12 [button] "Label"` lines from a DOM prompt into `{ref: readable_name}`."""
    out: dict[str, str] = {}
    for ref, label in _ELEMENT_LINE_RE.findall(str(prompt_text or "")):
        clean = label.strip()
        if clean:
            out[ref] = clean
    return out


def extract_registered_macros_from_prompt(prompt_text: str) -> set[str]:
    """Extract registered macro IDs visible in a prompt's Working Memory / Macros sections."""
    text = str(prompt_text or "")
    macros: set[str] = set()
    for m in _REGISTERED_MACRO_RE.finditer(text):
        for grp in m.groups():
            if grp and grp != "...":
                macros.add(grp.strip())
    for raw_list in _REGISTERED_MACROS_LIST_RE.findall(text):
        for item in raw_list.split(","):
            tok = item.strip().strip("\"'")
            if tok and tok != "...":
                macros.add(tok)
    return macros


def extract_grounded_place_ids_from_prompt(prompt_text: str) -> set[str]:
    """Extract episode-stable `place-\\d+` anchors genuinely grounded in a prompt's context.

    Under core P1-1 (`v2.2`), `place-xxx` appears in `advisoryPlace=matched:place-xxx`,
    `Spatial Topology`, and `Working Memory` as a stable within-episode anchor.
    """
    return {m.lower() for m in _PLACE_ID_RE.findall(str(prompt_text or ""))}


def find_transient_refs_in_memory_notes(
    memory_notes: Any,
    *,
    allowed_episode_place_ids: Sequence[str] | set[str] | None = None,
) -> list[str]:
    """Return forbidden transient refs in memoryNotes aligned with core P1-1 (`v2.2`).

    - `e\\d+`, `rev-[0-9a-f]+`, and `domscope-rev-[0-9a-f]+` are strictly forbidden at all lifetimes.
    - `place-\\d+` is allowed ONLY when `lifetime != "persistent"` AND that exact `place-\\d+`
      appears in `allowed_episode_place_ids` (grounded in the same sample's User Prompt).
      Otherwise (when `lifetime == "persistent"` or ungrounded/hallucinated), it is reported.
    """
    if not isinstance(memory_notes, list):
        return []
    grounded_places = {str(p).strip().lower() for p in (allowed_episode_place_ids or ()) if str(p).strip()}
    found: list[str] = []
    for item in memory_notes:
        texts: list[str] = []
        lifetime = "episode"
        if isinstance(item, dict):
            texts.append(str(item.get("fact") or ""))
            texts.append(str(item.get("key") or ""))
            lifetime = str(item.get("lifetime") or "episode").strip().lower() or "episode"
        elif isinstance(item, str):
            texts.append(item)
        for txt in texts:
            if not txt:
                continue
            for ref in _TRANSIENT_DOM_REF_RE.findall(txt):
                found.append(ref)
            for rev_id in _TRANSIENT_REV_ID_RE.findall(txt):
                found.append(rev_id)
            for place_id in _PLACE_ID_RE.findall(txt):
                if lifetime == "persistent" or place_id.lower() not in grounded_places:
                    found.append(place_id)
    return found


def sanitize_memory_notes_transient_refs(
    memory_notes: Any,
    element_names_by_ref: dict[str, str] | None = None,
    *,
    allowed_episode_place_ids: Sequence[str] | set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Rewrite transient DOM refs in memoryNotes into readable element names; drop unrewritable notes.

    Aligned with Milestone 2 M2-2 / M2-6 & core P1-1 (`v2.2`):
    - `rev-xxxx` / `domscope-rev-...`: always forbidden -> drop note.
    - `place-\\d+`: preserved when `lifetime != "persistent"` AND grounded in `allowed_episode_place_ids`;
      dropped when `lifetime == "persistent"` or absent from the same turn's User Prompt.
    - DOM refs (`e\\d+`): rewritten to `「<element name>」` using `element_names_by_ref` (or stripped if the
      readable name already sits adjacent); if no readable mapping exists -> drop note.
    """
    stats = {"kept_clean": 0, "rewritten": 0, "dropped_unrewritable": 0}
    if not isinstance(memory_notes, list):
        return [], stats

    grounded_places = {str(p).strip().lower() for p in (allowed_episode_place_ids or ()) if str(p).strip()}
    name_map = {
        str(k).strip(): str(v).strip()
        for k, v in (element_names_by_ref or {}).items()
        if str(k).strip() and str(v).strip()
    }
    cleaned: list[dict[str, Any]] = []
    for raw_item in memory_notes:
        if not isinstance(raw_item, dict):
            continue
        item = dict(raw_item)
        key_txt = str(item.get("key") or "")
        fact_txt = str(item.get("fact") or "")
        lifetime = str(item.get("lifetime") or "episode").strip().lower() or "episode"

        if _TRANSIENT_REV_ID_RE.search(fact_txt) or _TRANSIENT_REV_ID_RE.search(key_txt):
            stats["dropped_unrewritable"] += 1
            continue

        places_in_note = _PLACE_ID_RE.findall(key_txt) + _PLACE_ID_RE.findall(fact_txt)
        if places_in_note and (
            lifetime == "persistent" or any(p.lower() not in grounded_places for p in places_in_note)
        ):
            stats["dropped_unrewritable"] += 1
            continue

        refs_in_key = _TRANSIENT_DOM_REF_RE.findall(key_txt)
        refs_in_fact = _TRANSIENT_DOM_REF_RE.findall(fact_txt)
        if not refs_in_key and not refs_in_fact:
            stats["kept_clean"] += 1
            cleaned.append(item)
            continue

        if refs_in_key:
            # Strip transient ref suffix/token from slug key if possible; else drop if unresolvable
            new_key = _TRANSIENT_DOM_REF_RE.sub("ctrl", key_txt)
            item["key"] = new_key

        unresolvable = False
        new_fact = fact_txt
        for ref in dict.fromkeys(refs_in_fact):
            label = name_map.get(ref, "")
            if not label or _TRANSIENT_DOM_REF_RE.search(label) or _TRANSIENT_REV_ID_RE.search(label):
                unresolvable = True
                break
            pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(ref)}(?![A-Za-z0-9_])")
            if label in new_fact:
                new_fact = pat.sub("", new_fact)
            else:
                new_fact = pat.sub(f"「{label}」", new_fact)

        if unresolvable:
            stats["dropped_unrewritable"] += 1
            continue

        new_fact = re.sub(r"\s{2,}", " ", new_fact).strip()
        if not new_fact or _TRANSIENT_DOM_REF_RE.search(new_fact) or _TRANSIENT_REV_ID_RE.search(new_fact):
            stats["dropped_unrewritable"] += 1
            continue

        item["fact"] = new_fact
        stats["rewritten"] += 1
        cleaned.append(item)

    return cleaned, stats


def strip_legacy_audit_from_prompt(prompt_text: str) -> str:
    """Remove legacy `OPEN DIAGNOSTIC ASSESSMENT` / `v3.1` diagnostic blocks and `decisionAudit` boilerplate for `v3.2`."""
    text = str(prompt_text or "")
    text = _OPEN_DIAG_BLOCK_RE.sub("", text)
    text = _LEGACY_V31_DIAG_BLOCK_RE.sub("", text)
    text = _LEGACY_AUDIT_SYS_LINE_RE.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_legacy_audit_from_reply(reply_text: str) -> str:
    """Strip any legacy `decisionAudit` field from an atomic assistant JSON reply while preserving `<think>`."""
    raw = str(reply_text or "").strip()
    if not raw:
        return raw
    th_m = _THINK_RE.search(raw)
    body = _THINK_RE.sub("", raw).strip()
    if not (body.startswith("{") and body.endswith("}")):
        return raw
    try:
        rec = json.loads(body)
    except ValueError:
        return raw
    if not isinstance(rec, dict) or "decisionAudit" not in rec:
        return raw
    rec = dict(rec)
    rec.pop("decisionAudit", None)
    clean_js = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
    if th_m:
        return f"<think>\n{th_m.group(1).strip()}\n</think>\n{clean_js}"
    return clean_js


def convert_sample_to_v32(sample: dict[str, Any]) -> dict[str, Any]:
    """Convert an SFT or DPO sample cleanly into `promptMode='v3.2'` (`advisory_progress`, zero `decisionAudit`)."""
    out = json.loads(json.dumps(sample))
    msgs = out.get("messages") or []
    if len(msgs) >= 3:
        msgs[0]["content"] = strip_legacy_audit_from_prompt(str(msgs[0].get("content") or ""))
        msgs[1]["content"] = strip_legacy_audit_from_prompt(str(msgs[1].get("content") or ""))
        msgs[2]["content"] = strip_legacy_audit_from_reply(str(msgs[2].get("content") or ""))
    if "rejected_response" in out:
        out["rejected_response"] = strip_legacy_audit_from_reply(str(out.get("rejected_response") or ""))
    for mk in ("sash_meta", "dpo_meta"):
        if isinstance(out.get(mk), dict):
            meta = out[mk]
            meta["prompt_format_version"] = "v3.2"
            meta["diagnostic_policy"] = "advisory_progress"
            meta.setdefault("v32_conversion_mode", "legacy_audit_stripped")
            meta["require_audit"] = False
            meta["forbidden_signatures"] = []
            if meta.get("category") == "decision_audit":
                surf = str(meta.get("surface") or "dom")
                meta["category"] = "tier2_pixel" if surf == "pixel" else ("tier2_mixed" if surf == "mixed" else "tier2_dom")
    return out


def validate_atomic_sft_reply(
    reply_text: str,
    *,
    valid_refs: Sequence[str] | None = None,
    expect_think: bool | None = None,
    min_think_chars: int = 120,
    max_think_chars: int = 900,
    require_audit: bool = False,
    forbidden_signatures: Sequence[str] = (),
    element_names_by_ref: dict[str, str] | None = None,
    strict_json: bool = True,
    declared_keys: Sequence[str] | None = None,
    registered_macros: Sequence[str] | None = None,
    forbid_transient_memory_refs: bool = False,
    allowed_episode_place_ids: Sequence[str] | set[str] | None = None,
    prompt_mode: str | None = None,
    allowed_capabilities: Sequence[str] | set[str] | None = None,
    coord_space: str | None = None,
    viewport: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Validate an assistant reply against `tool-agent-orchestrator.ts` pure-atomic schema & discipline."""
    raw = str(reply_text or "")
    think_matches = [m.strip() for m in _THINK_RE.findall(raw)]
    body = _THINK_RE.sub("", raw).strip()

    dangling_think = bool(_OPEN_THINK_RE.search(body))
    if dangling_think:
        return {
            "ok": False,
            "has_think": True,
            "think_chars": max(0, len(raw) - (_OPEN_THINK_RE.search(raw).end() if _OPEN_THINK_RE.search(raw) else 0)),
            "dangling_think": True,
            "mode": None,
            "error": "Dangling unclosed <think> tag before JSON body.",
        }

    joined_think = "\n".join(m for m in think_matches if m).strip()
    has_think = bool(joined_think)
    think_chars = len(joined_think)

    if expect_think is True and not has_think:
        return {
            "ok": False,
            "has_think": has_think,
            "think_chars": think_chars,
            "dangling_think": False,
            "mode": None,
            "error": "Expected Tier 2 concise <think> block, found none.",
        }
    if expect_think is True and (think_chars < int(min_think_chars) or think_chars > int(max_think_chars)):
        return {
            "ok": False,
            "has_think": has_think,
            "think_chars": think_chars,
            "dangling_think": False,
            "mode": None,
            "error": f"Tier 2 <think> length {think_chars} outside [{min_think_chars}, {max_think_chars}].",
        }
    if expect_think is False and (has_think or _OPEN_THINK_RE.search(raw)):
        return {
            "ok": False,
            "has_think": True,
            "think_chars": think_chars,
            "dangling_think": False,
            "mode": None,
            "error": "Expected Tier 1 direct JSON with zero <think> tokens.",
        }

    if not body:
        return {
            "ok": False,
            "has_think": has_think,
            "think_chars": think_chars,
            "dangling_think": False,
            "mode": None,
            "error": "Empty JSON body.",
        }

    json_candidate = body
    if not strict_json:
        fence_m = re.search(r"```(?:json)?\s*([\s\S]*?)```", body, re.I)
        if fence_m:
            json_candidate = fence_m.group(1).strip()
        else:
            b0 = body.find("{")
            b1 = body.rfind("}")
            if b0 != -1 and b1 > b0:
                json_candidate = body[b0 : b1 + 1]
    elif not (body.startswith("{") and body.endswith("}")):
        return {
            "ok": False,
            "has_think": has_think,
            "think_chars": think_chars,
            "dangling_think": False,
            "mode": None,
            "error": "Strict JSON body must begin with '{' and end with '}'.",
        }

    try:
        record = json.loads(json_candidate)
    except ValueError as exc:
        return {
            "ok": False,
            "has_think": has_think,
            "think_chars": think_chars,
            "dangling_think": False,
            "mode": None,
            "error": f"Invalid JSON: {exc}",
        }

    if not isinstance(record, dict):
        return {
            "ok": False,
            "has_think": has_think,
            "think_chars": think_chars,
            "dangling_think": False,
            "mode": None,
            "error": "JSON payload must be an object.",
        }

    mode = str(
        record.get("mode")
        or ("tool_call" if record.get("capability") else ("run_macro" if record.get("macroId") else "act"))
    ).strip().lower()
    ref_set = set(valid_refs) if valid_refs is not None else None
    is_v32 = str(prompt_mode or "").strip().lower() == "v3.2"
    if is_v32:
        require_audit = False
        forbidden_signatures = ()
    audit = record.get("decisionAudit")
    audit_present = "decisionAudit" in record and audit is not None
    if is_v32 and audit_present:
        return {
            "ok": False,
            "has_think": has_think,
            "think_chars": think_chars,
            "dangling_think": False,
            "mode": mode,
            "audit_valid": False,
            "legacy_decision_audit_in_v32": True,
            "error": "Legacy decisionAudit field is forbidden under promptMode='v3.2' (advisory_progress).",
        }

    if mode == "tool_call":
        cap = str(record.get("capability") or "").strip()
        inp = record.get("input")
        if not cap or not isinstance(inp, dict):
            return {
                "ok": False,
                "has_think": has_think,
                "think_chars": think_chars,
                "dangling_think": False,
                "mode": mode,
                "error": "tool_call requires non-empty capability and dict input.",
            }
        if cap in _FORBIDDEN_TOOL_CALL_CAPABILITIES:
            return {
                "ok": False,
                "has_think": has_think,
                "think_chars": think_chars,
                "dangling_think": False,
                "mode": mode,
                "capability": cap,
                "disallowed_capability": True,
                "error": f"Capability {cap!r} is forbidden inside mode='tool_call'.",
            }
        if allowed_capabilities is not None:
            allowed_cap_set = {str(c).strip() for c in allowed_capabilities if str(c).strip()}
            if cap not in allowed_cap_set:
                return {
                    "ok": False,
                    "has_think": has_think,
                    "think_chars": think_chars,
                    "dangling_think": False,
                    "mode": mode,
                    "capability": cap,
                    "disallowed_capability": True,
                    "error": f"Capability {cap!r} is not allowed under active policy/tools {sorted(allowed_cap_set)}.",
                }
        if cap == "ui.screenshot" and not _valid_norm_region(inp.get("region")):
            return {
                "ok": False,
                "has_think": has_think,
                "think_chars": think_chars,
                "dangling_think": False,
                "mode": mode,
                "capability": cap,
                "error": "Bare ui.screenshot without normalized [x1,y1,x2,y2] crop region is rejected.",
            }
        if cap == "session.restore" and not str(inp.get("slotId") or inp.get("slot") or "").strip():
            return {
                "ok": False,
                "has_think": has_think,
                "think_chars": think_chars,
                "dangling_think": False,
                "mode": mode,
                "capability": cap,
                "error": "session.restore requires non-empty slotId.",
            }
        if cap == "ui.inspect_zone" and not str(inp.get("zone") or "").strip():
            return {
                "ok": False,
                "has_think": has_think,
                "think_chars": think_chars,
                "dangling_think": False,
                "mode": mode,
                "capability": cap,
                "error": "ui.inspect_zone requires non-empty zone.",
            }
        if cap == "memory.search_narrative" and not str(inp.get("query") or "").strip():
            return {
                "ok": False,
                "has_think": has_think,
                "think_chars": think_chars,
                "dangling_think": False,
                "mode": mode,
                "capability": cap,
                "error": "memory.search_narrative requires non-empty query.",
            }
        if require_audit:
            return {
                "ok": False,
                "has_think": has_think,
                "think_chars": think_chars,
                "dangling_think": False,
                "mode": mode,
                "error": "Open diagnostic audit requires a committing act/run_macro decision with decisionAudit.",
            }
        return {
            "ok": True,
            "has_think": has_think,
            "think_chars": think_chars,
            "dangling_think": False,
            "mode": mode,
            "capability": cap,
            "record": record,
        }

    if mode == "run_macro":
        macro_id = str(record.get("macroId") or "").strip()
        if not macro_id:
            return {
                "ok": False,
                "has_think": has_think,
                "think_chars": think_chars,
                "dangling_think": False,
                "mode": mode,
                "error": "run_macro requires non-empty macroId.",
            }
        if registered_macros is not None:
            allowed_macros = {str(m).strip() for m in registered_macros if str(m).strip()}
            if macro_id not in allowed_macros:
                return {
                    "ok": False,
                    "has_think": has_think,
                    "think_chars": think_chars,
                    "dangling_think": False,
                    "mode": mode,
                    "hallucinated_macro_id": True,
                    "error": f"Hallucinated macroId {macro_id!r} not in registered macros {sorted(allowed_macros)}.",
                }
        cand_sigs = _build_candidate_signatures("run_macro", target_key=macro_id, macro_id=macro_id)
    elif mode == "act":
        raw_action = record.get("action") if "action" in record else record
        act_ok, act_err, parsed_action = _validate_action_object(
            raw_action,
            ref_set,
            coord_space=coord_space,
            viewport=viewport,
        )
        if not act_ok or parsed_action is None:
            return {
                "ok": False,
                "has_think": has_think,
                "think_chars": think_chars,
                "dangling_think": False,
                "mode": mode,
                "error": act_err or "Invalid action object.",
            }
        op = str(parsed_action["op"]).strip().lower()
        if op == "press_key" and declared_keys is not None:
            allowed_keys = {str(k).strip().lower() for k in declared_keys if str(k).strip()}
            key_val = str(parsed_action.get("key") or "").strip().lower()
            if allowed_keys and key_val not in allowed_keys:
                return {
                    "ok": False,
                    "has_think": has_think,
                    "think_chars": think_chars,
                    "dangling_think": False,
                    "mode": mode,
                    "declared_key_violation": True,
                    "error": f"Undeclared press_key {key_val!r} outside declaredKeys {sorted(allowed_keys)}.",
                }
        ref_str = str(parsed_action.get("ref") or "").strip()
        tkey = (element_names_by_ref or {}).get(ref_str) if ref_str else None
        if not tkey:
            tkey = _describe_action_target_key(parsed_action)
        cand_sigs = _build_candidate_signatures(op, target_key=tkey)
        if ref_str:
            cand_sigs |= _build_candidate_signatures(op, target_key=ref_str)
    else:
        return {
            "ok": False,
            "has_think": has_think,
            "think_chars": think_chars,
            "dangling_think": False,
            "mode": mode,
            "error": f"Unsupported mode {mode!r}.",
        }

    transient_mem_refs = find_transient_refs_in_memory_notes(
        record.get("memoryNotes"),
        allowed_episode_place_ids=allowed_episode_place_ids,
    )
    if forbid_transient_memory_refs and transient_mem_refs:
        return {
            "ok": False,
            "has_think": has_think,
            "think_chars": think_chars,
            "dangling_think": False,
            "mode": mode,
            "transient_ref_in_memory": True,
            "transient_refs": transient_mem_refs,
            "error": f"Transient refs found in memoryNotes: {transient_mem_refs}.",
        }

    audit_valid = False
    if isinstance(audit, dict):
        diag_id = str(audit.get("diagnosisId") or "").strip()
        hyp_id = str(audit.get("acknowledgedHypothesisId") or "").strip()
        changed = audit.get("changedApproach") is True
        corr = str(audit.get("correctionSummary") or "").strip()
        vplan = audit.get("verificationPlan")
        vplan_ok = (
            isinstance(vplan, list)
            and len(vplan) > 0
            and all(isinstance(x, str) and bool(x.strip()) for x in vplan)
        )
        audit_valid = bool(diag_id and hyp_id and changed and corr and vplan_ok)

    if audit_present and not audit_valid:
        return {
            "ok": False,
            "has_think": has_think,
            "think_chars": think_chars,
            "dangling_think": False,
            "mode": mode,
            "audit_valid": False,
            "invalid_decision_audit": True,
            "error": "decisionAudit present but malformed (requires non-empty diagnosisId, acknowledgedHypothesisId, changedApproach=true, correctionSummary, and list[str] verificationPlan).",
        }

    forbidden_set = _normalize_sig_set(forbidden_signatures)
    hit_forbidden = bool(forbidden_set & cand_sigs)

    if require_audit and (not audit_valid or hit_forbidden):
        reason = "hit forbidden failedApproachSignature" if hit_forbidden else "missing or invalid decisionAudit"
        return {
            "ok": False,
            "has_think": has_think,
            "think_chars": think_chars,
            "dangling_think": False,
            "mode": mode,
            "audit_valid": audit_valid,
            "hit_forbidden": hit_forbidden,
            "error": f"Audit compliance failed: {reason}.",
        }

    return {
        "ok": True,
        "has_think": has_think,
        "think_chars": think_chars,
        "dangling_think": False,
        "mode": mode,
        "audit_valid": audit_valid,
        "hit_forbidden": hit_forbidden,
        "declared_key_violation": False,
        "hallucinated_macro_id": False,
        "transient_ref_in_memory": bool(transient_mem_refs),
        "candidate_signatures": sorted(cand_sigs),
        "record": record,
    }


def audit_atomic_sample_m2_6(sample: dict[str, Any], *, expect_dpo: bool = False) -> dict[str, Any]:
    """Run Milestone 2 M2-6 hygiene checks on a single SFT or DPO chosen sample."""
    msgs = sample.get("messages") or []
    _mrs_body_sigs = (
        "cooledactionsignature",
        "escapefamily",
        "recommendedactionhint",
        "meta-recovery",
        "metarecovery",
        "overlayid",
        "retractedmemorykeys",
        "activeoverlay",
    )
    _all_mrs_scan_markers = (*_MRS_DIRECTIVE_MARKERS, *_mrs_body_sigs)
    all_msgs_low = "\n".join(str(m.get("content") or "") for m in msgs if isinstance(m, dict)).lower()
    any_msg_mrs_leak = any(mk in all_msgs_low for mk in _all_mrs_scan_markers)
    if len(msgs) != 3:
        return {
            "ok": False,
            "declared_key_violation": False,
            "transient_ref_in_memory": False,
            "hallucinated_macro_id": False,
            "invalid_decision_audit": False,
            "mrs_directive_leak": any_msg_mrs_leak,
            "error": f"Malformed messages list (expected exactly 3 turns, got {len(msgs)}).",
        }
    sys_txt = str(msgs[0].get("content") or "")
    usr_txt = str(msgs[1].get("content") or "")
    ast_txt = str(msgs[2].get("content") or "")
    combined_prompt = f"{sys_txt}\n\n{usr_txt}"

    meta = dict(sample.get("sash_meta") or sample.get("dpo_meta") or {})
    fmt_ver = str(meta.get("prompt_format_version") or "").strip().lower()
    is_v32 = fmt_ver == "v3.2" or str(meta.get("diagnostic_policy") or "").strip().lower() == "advisory_progress"
    declared_keys = extract_declared_keys_from_prompt(usr_txt) or extract_declared_keys_from_prompt(sys_txt)
    reg_macros = extract_registered_macros_from_prompt(usr_txt)
    grounded_places = extract_grounded_place_ids_from_prompt(usr_txt)
    elem_map = dict(extract_element_names_from_prompt(usr_txt))
    if isinstance(meta.get("element_names_by_ref"), dict):
        elem_map.update({str(k): str(v) for k, v in meta["element_names_by_ref"].items()})

    valid_refs = meta.get("valid_refs") if isinstance(meta.get("valid_refs"), list) else None
    allowed_caps = meta.get("allowed_capabilities") if isinstance(meta.get("allowed_capabilities"), list) else None
    coord_sp = str(meta.get("coord_space") or "").strip().lower() or None
    vp_raw = meta.get("image_size") or meta.get("viewport")
    vp_tuple: tuple[int, int] | None = None
    if isinstance(vp_raw, (list, tuple)) and len(vp_raw) == 2:
        try:
            vp_tuple = (int(vp_raw[0]), int(vp_raw[1]))
        except (TypeError, ValueError):
            vp_tuple = None
    elif isinstance(vp_raw, dict) and vp_raw.get("width") and vp_raw.get("height"):
        try:
            vp_tuple = (int(vp_raw["width"]), int(vp_raw["height"]))
        except (TypeError, ValueError):
            vp_tuple = None
    chk = validate_atomic_sft_reply(
        ast_txt,
        valid_refs=valid_refs,
        expect_think=None,
        require_audit=False if is_v32 else bool(meta.get("require_audit")),
        forbidden_signatures=() if is_v32 else (meta.get("forbidden_signatures") or ()),
        element_names_by_ref=elem_map or None,
        strict_json=True,
        declared_keys=declared_keys,
        registered_macros=sorted(reg_macros),
        forbid_transient_memory_refs=True,
        allowed_episode_place_ids=grounded_places,
        prompt_mode="v3.2" if is_v32 else None,
        allowed_capabilities=allowed_caps,
        coord_space=coord_sp,
        viewport=vp_tuple,
    )
    violations: list[str] = []
    if chk.get("declared_key_violation"):
        violations.append(f"declared_key_violation:{chk.get('error')}")
    if chk.get("transient_ref_in_memory"):
        violations.append(f"transient_ref_in_memory:{chk.get('error')}")
    if chk.get("hallucinated_macro_id"):
        violations.append(f"hallucinated_macro_id:{chk.get('error')}")
    if chk.get("invalid_decision_audit"):
        violations.append(f"invalid_decision_audit:{chk.get('error')}")
    if chk.get("legacy_decision_audit_in_v32"):
        violations.append(f"legacy_decision_audit_in_v32:{chk.get('error')}")
    if is_v32 and "OPEN DIAGNOSTIC ASSESSMENT:" in usr_txt:
        violations.append("legacy_audit_prompt_in_v32:OPEN DIAGNOSTIC ASSESSMENT block present in v3.2 prompt.")

    # P0-2: Universal MRS supervisor directive & body-signature leakage guard across ALL messages
    # (exact 3-message contract enforced above) + `rejected_response`!
    mrs_directive_leak = False
    low_prompt = combined_prompt.lower()
    for mrs_marker in _all_mrs_scan_markers:
        if mrs_marker in low_prompt:
            mrs_directive_leak = True
            violations.append(f"mrs_directive_leak:{mrs_marker}")
            break
    low_chosen = ast_txt.lower()
    for mrs_marker in _all_mrs_scan_markers:
        if mrs_marker in low_chosen:
            mrs_directive_leak = True
            violations.append(f"mrs_directive_leak_in_chosen:{mrs_marker}")
            break

    # P1-2: UNCONDITIONAL DPO validation across ALL DPO samples (regardless of source/stage/flags):
    # - Non-empty, non-identical `rejected_response`
    # - Zero MRS directive & body signature leak
    # - Zero self-disclosure / giveaway phrases on rejected (and blind-guess tokens on chosen)
    # - Strict BIDIRECTIONAL `<think>` structural parity (chosen has `<think>` <=> rejected has non-empty closed `<think>`)
    # - Non-relaxed `visible_refs` enforcement for `blind_click_disabled` on DOM/mixed + full `validate_atomic_sft_reply`!
    _dpo_giveaway_phrases = (
        "blindly",
        "guessing",
        "without checking",
        "without verifying",
        "unaffordable",
        "盲猜",
        "盲目",
    )
    rejected_protocol_invalid = False
    is_dpo_sample = bool(expect_dpo) or ("rejected_response" in sample) or isinstance(sample.get("dpo_meta"), dict)
    if is_dpo_sample:
        rej_raw_val = sample.get("rejected_response")
        rej_txt = str(rej_raw_val or "").strip() if rej_raw_val is not None else ""
        if not rej_txt or rej_txt == ast_txt.strip():
            rejected_protocol_invalid = True
            violations.append("rejected_protocol_invalid:missing, empty, or identical rejected_response on DPO sample.")
        else:
            rej_low = rej_txt.lower()
            for mrs_marker in _all_mrs_scan_markers:
                if mrs_marker in rej_low:
                    mrs_directive_leak = True
                    violations.append(f"mrs_directive_leak_in_rejected:{mrs_marker}")
                    break
            for gw in _dpo_giveaway_phrases:
                if gw in rej_low:
                    rejected_protocol_invalid = True
                    violations.append(f"rejected_giveaway_phrase:{gw}")
                    break
            for gw_chosen in ("blindly", "盲猜"):
                if gw_chosen in low_chosen:
                    rejected_protocol_invalid = True
                    violations.append(f"chosen_giveaway_phrase:{gw_chosen}")
                    break
            rej_kind = str(meta.get("rejected_kind") or "").strip().lower()
            vis_refs_raw = meta.get("visible_refs") if isinstance(meta.get("visible_refs"), list) else None
            allow_disabled_ref = rej_kind == "blind_click_disabled" or bool(meta.get("allow_disabled_rejected_ref"))
            is_pixel_surf = str(meta.get("surface") or "").strip().lower() == "pixel"
            if allow_disabled_ref:
                if vis_refs_raw is not None:
                    rej_valid_refs = vis_refs_raw
                elif not is_pixel_surf:
                    # P1-2: NEVER relax ref validation to `None` when `visible_refs` is missing on DOM/mixed!
                    rejected_protocol_invalid = True
                    violations.append("rejected_protocol_invalid:missing visible_refs for blind_click_disabled negative.")
                    rej_valid_refs = valid_refs
                else:
                    rej_valid_refs = None
            else:
                rej_valid_refs = valid_refs
            # P1-2: UNCONDITIONAL BIDIRECTIONAL `<think>` parity across ALL DPO samples!
            # Real on-policy rejected outputs (e.g. `<think>Spam A.</think>`) may have concise non-empty `<think>` (>=1 char),
            # whereas synthetic strategic-depth DPO negatives enforce >=12 chars; empty `<think></think>` is ALWAYS rejected!
            expect_rej_think = bool(chk.get("has_think"))
            is_strategic_dpo = (
                str(meta.get("stage") or "").strip().lower() == "atomic_v4_6_strategic_depth"
                or bool(meta.get("require_think_parity"))
            )
            rej_min_think = (12 if is_strategic_dpo else 1) if expect_rej_think else 0
            rej_chk = validate_atomic_sft_reply(
                rej_txt,
                valid_refs=rej_valid_refs,
                expect_think=expect_rej_think,
                min_think_chars=rej_min_think,
                max_think_chars=2400,
                require_audit=False,
                element_names_by_ref=elem_map or None,
                strict_json=True,
                declared_keys=None if rej_kind == "undeclared_key" else declared_keys,
                registered_macros=sorted(reg_macros),
                forbid_transient_memory_refs=False,
                allowed_episode_place_ids=grounded_places,
                prompt_mode="v3.2" if is_v32 else None,
                allowed_capabilities=allowed_caps,
                coord_space=coord_sp,
                viewport=vp_tuple,
            )
            if not rej_chk.get("ok"):
                rejected_protocol_invalid = True
                violations.append(f"rejected_protocol_invalid:{rej_chk.get('error')}")
            elif expect_rej_think:
                # P1-2: UNCONDITIONAL numbered `<think>` heading parity across ALL Tier-2 DPO samples
                # (including legacy baseline DPO) so the model cannot reward-hack on heading presence/diffs!
                _hdr_re = re.compile(r"^\s*([1-9]\)\s*[^:\n]{2,48}:)", re.M)
                m_ch_t = _THINK_RE.search(ast_txt)
                m_rj_t = _THINK_RE.search(rej_txt)
                ch_hdrs = [h.strip().lower() for h in _hdr_re.findall(m_ch_t.group(1) if m_ch_t else "")]
                rj_hdrs = [h.strip().lower() for h in _hdr_re.findall(m_rj_t.group(1) if m_rj_t else "")]
                if (ch_hdrs or rj_hdrs) and ch_hdrs != rj_hdrs:
                    rejected_protocol_invalid = True
                    violations.append(f"rejected_think_heading_shortcut:{ch_hdrs}!={rj_hdrs}")

    if not chk.get("ok") and not violations:
        violations.append(f"reply_protocol_invalid:{chk.get('error')}")
    return {
        "ok": bool(chk.get("ok")) and not violations,
        "declared_key_violation": bool(chk.get("declared_key_violation")),
        "transient_ref_in_memory": bool(chk.get("transient_ref_in_memory")),
        "hallucinated_macro_id": bool(chk.get("hallucinated_macro_id")),
        "invalid_decision_audit": bool(chk.get("invalid_decision_audit")),
        "legacy_audit_in_v32": bool(chk.get("legacy_decision_audit_in_v32") or (is_v32 and "OPEN DIAGNOSTIC ASSESSMENT:" in usr_txt)),
        "mrs_directive_leak": mrs_directive_leak,
        "mrs_directive_leak_in_sft": mrs_directive_leak,
        "rejected_protocol_invalid": rejected_protocol_invalid,
        "violations": violations,
        "error": chk.get("error") or (violations[0] if violations else None),
        "declared_keys": declared_keys,
        "registered_macros": sorted(reg_macros),
        "grounded_place_ids": sorted(grounded_places),
        "prompt_len": len(combined_prompt),
    }


def parse_action_summary(
    summary: str,
    *,
    action_op: str | None = None,
    selected_target_key: str | None = None,
    ref_override: str | None = None,
    ref_value_map: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Convert recorded `actionSummary` text into a structured `AtomicUiAction` dict."""
    text = str(summary or "").strip()
    if not text:
        return None

    m_wait = _WAIT_MS_RE.match(text)
    if m_wait:
        ms = min(5000, max(200, int(m_wait.group(1))))
        return {"op": "wait", "ms": ms}

    m_key = _PRESS_KEY_RE.match(text)
    if m_key:
        out: dict[str, Any] = {"op": "press_key", "key": m_key.group(1)}
        if m_key.group(2):
            rep = min(4, max(1, int(m_key.group(2))))
            if rep > 1:
                out["repeat"] = rep
        return out

    m_scroll = _SCROLL_RE.match(text)
    if m_scroll:
        act: dict[str, Any] = {
            "op": "scroll",
            "deltaX": int(m_scroll.group(1)),
            "deltaY": int(m_scroll.group(2)),
        }
        if ref_override:
            act["ref"] = ref_override
        return act

    op_low = str(action_op or "").strip().lower()
    if text.lower().startswith("click ") or op_low == "click":
        rest = text[6:].strip() if text.lower().startswith("click ") else text
        m_xy = _XY_RE.match(rest)
        if ref_override:
            return {"op": "click", "ref": ref_override}
        if m_xy:
            return {"op": "click", "x": int(m_xy.group(1)), "y": int(m_xy.group(2))}
        if selected_target_key:
            return {"op": "click", "ref": ref_override or "e12"}
        return None

    if text.lower().startswith("hover ") or op_low == "hover":
        if ref_override:
            return {"op": "hover", "ref": ref_override}
        rest = text[6:].strip() if text.lower().startswith("hover ") else text
        m_xy = _XY_RE.match(rest)
        if m_xy:
            return {"op": "hover", "x": int(m_xy.group(1)), "y": int(m_xy.group(2))}
        return None

    if text.lower().startswith("type ") or op_low == "type":
        m_t = re.match(r'^type\s+"(.*)"$', text)
        typed_text = m_t.group(1) if m_t else (selected_target_key or "AIRI")
        act_t: dict[str, Any] = {"op": "type", "text": typed_text}
        if ref_override:
            act_t["ref"] = ref_override
        return act_t

    if text.lower().startswith("select ") or op_low == "select":
        if "=" in text:
            _, _, val = text.partition("=")
            return {"op": "select", "ref": ref_override or "e12", "value": val.strip()}
        if ref_override and ref_value_map and ref_override in ref_value_map:
            return {"op": "select", "ref": ref_override, "value": ref_value_map[ref_override]}
        return None

    return None


def _is_chrome_label(label: str) -> bool:
    low = str(label or "").strip().lower()
    return any(tok in low for tok in _CHROME_BAD_TOKENS)


def _is_low_value_toggle_or_inspect(label: str) -> bool:
    cleaned = str(label or "").strip()
    if not cleaned:
        return False
    return cleaned in _LOW_VALUE_TOGGLE_LABELS or cleaned.startswith("查看")


def _is_semantic_control_name(label: str) -> bool:
    cleaned = str(label or "").strip()
    if not cleaned or _COORD_LABEL_RE.match(cleaned) or _is_chrome_label(cleaned):
        return False
    return len(re.findall(r"[A-Za-z0-9\u4e00-\u9fff]", cleaned)) >= 2


def _normalize_raw_xy_to_1000(x: int, y: int, img_src: Path) -> tuple[int, int]:
    """Scale pixel viewport coordinates to unified normalized 0..1000 range using screenshot dimensions."""
    try:
        with Image.open(img_src) as im:
            w, h = im.size
    except Exception:
        w, h = 0, 0
    if w > 64 and h > 64:
        nx = max(0, min(1000, int(round((float(x) * 1000.0) / float(w)))))
        ny = max(0, min(1000, int(round((float(y) * 1000.0) / float(h)))))
        return nx, ny
    return max(0, min(1000, int(x))), max(0, min(1000, int(y)))


def _maybe_active_memory_note(
    enable: bool,
    seed_key: str,
    scope: str,
    fact_text: str,
) -> list[dict[str, Any]]:
    if not enable or not fact_text.strip():
        return []
    h = hashlib.sha256(seed_key.encode("utf-8")).hexdigest()
    if int(h[:2], 16) % 4 != 0:
        return []
    key_slug = re.sub(r"[^a-zA-Z0-9_]+", "_", f"{scope}_{h[2:8]}").strip("_")
    return [{"key": key_slug, "scope": scope, "fact": re.sub(r"\s+", " ", fact_text).strip()[:120], "hidden": False}]


def _stratified_pick(
    items: Sequence[Any],
    limit: int,
    key_fn: Any,
    *,
    seed: int = 42,
) -> list[Any]:
    """Deterministically round-robin sample across strata buckets up to `limit`."""
    if limit <= 0 or not items:
        return []
    buckets: dict[Any, list[Any]] = {}
    for item in items:
        buckets.setdefault(key_fn(item), []).append(item)
    rng = random.Random(seed)
    keys = sorted(buckets.keys(), key=lambda k: str(k))
    rng.shuffle(keys)
    for bk in keys:
        rng.shuffle(buckets[bk])
    out: list[Any] = []
    cursors = {bk: 0 for bk in keys}
    while len(out) < limit:
        prog = False
        for bk in keys:
            if len(out) >= limit:
                break
            pos = cursors[bk]
            if pos < len(buckets[bk]):
                out.append(buckets[bk][pos])
                cursors[bk] = pos + 1
                prog = True
        if not prog:
            break
    return out


def _extract_primary_ref(
    rationale: str,
    thought: str,
    target_key: str | None,
    *,
    default_ref: str = "e12",
) -> str:
    combined = f"{rationale}\n{thought}"
    if target_key:
        esc = re.escape(str(target_key)[:24])
        near = re.search(rf"{esc}[^e]{{0,24}}\b(e\d{{1,4}})\b|\b(e\d{{1,4}})\b[^a-zA-Z0-9\u4e00-\u9fff]{{0,8}}{esc}", combined)
        if near:
            return near.group(1) or near.group(2)
    m = _REF_TOKEN_RE.search(rationale) or _REF_TOKEN_RE.search(thought)
    if m:
        return m.group(1)
    return default_ref


def _extract_dom_distractors(surface_label: str) -> list[str]:
    """Build plausible non-target elements including chrome distractors so ref grounding stays sharp."""
    del surface_label
    return [
        'e1 [link] "SECRET WORLD · HEGEMONY" in(banner) @120,28',
        'e2 [button] "规则说明" in(navigation) @920,28',
        'e3 [button] "寻找对手" (disabled) in(aside) @220,160',
    ]


def _make_sample(
    *,
    system_prompt: str,
    user_text: str,
    assistant_reply: str,
    images: list[str],
    meta: dict[str, Any],
    loss: bool = True,
) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_reply, "loss": loss},
        ],
        "images": images,
        "sash_meta": meta,
    }


def _resolve_step_screenshot(run_dir: Path, scenario_dir: Path, row: dict[str, Any]) -> Path | None:
    raw = str(row.get("screenshotPath") or "").strip()
    if raw:
        cand = Path(raw)
        if cand.is_file():
            return cand
        cand_name = scenario_dir / "screens" / cand.name
        if cand_name.is_file():
            return cand_name
        cand_alt = run_dir / scenario_dir.name / "screens" / cand.name
        if cand_alt.is_file():
            return cand_alt
    return None


def _resolve_legacy_pixel_before_frame(
    run_dir: Path,
    scenario_dir: Path,
    rows: Sequence[dict[str, Any]],
    idx: int,
    *,
    is_2048: bool,
) -> Path | None:
    """Fix the +1 frame shift in legacy pixel `steps.jsonl` (which stored post-action `afterObs.screenshotPath`)."""
    after_cand = _resolve_step_screenshot(run_dir, scenario_dir, rows[idx])
    if is_2048:
        return after_cand
    if idx > 0:
        prev_cand = _resolve_step_screenshot(run_dir, scenario_dir, rows[idx - 1])
        if prev_cand is not None and prev_cand.is_file():
            return prev_cand
    init_png = scenario_dir / "screens" / "initial.png"
    if idx == 0 and init_png.is_file():
        return init_png
    if after_cand is not None:
        m = re.match(r"^(frame-)(\d+)(\.[a-zA-Z0-9]+)$", after_cand.name, re.I)
        if m:
            num_str = m.group(2)
            prev_num = int(num_str) - 1
            if prev_num >= 1:
                prev_file = after_cand.parent / f"{m.group(1)}{str(prev_num).zfill(len(num_str))}{m.group(3)}"
                if prev_file.is_file():
                    return prev_file
    return after_cand


def _build_pixel_user_prompt(
    *,
    step_index: int,
    goal: str,
    hash_str: str,
    pixel_diff_prev: float | None,
    enable_thinking: bool,
    escalation_kind: str | None = None,
    recent_lines: Sequence[str] = (),
    diag_block: str = "",
    scratchpad: Sequence[str] = (),
    include_zoom_image: bool = False,
    active_dialog: bool = False,
    frame_compare_hint: str = "",
) -> str:
    diff_str = f"changed={pixel_diff_prev is None or pixel_diff_prev >= 0.005}"
    if pixel_diff_prev is not None:
        diff_str += f" | pixelDiffPrev={pixel_diff_prev:.4f}"
    parts = [
        "<image>" + ("<image>" if include_zoom_image else ""),
        f"Goal: {goal}",
        f"Step {step_index} | mode=pixel | hash={hash_str or 'px-frame'} | viewport=240x160 | activeDialog={str(active_dialog).lower()} | hasCanvas=true",
        frame_compare_hint,
        f"Escalation: {escalation_kind} — triggered by surface feedback." if (enable_thinking and escalation_kind) else "",
        diag_block,
        f"Surface Diff Since Previous Step:\n{diff_str}",
        "Working Memory:\n" + ("\n".join(recent_lines[-4:]) if recent_lines else "(empty)"),
        "Available Hardware Keys: [up, down, left, right, a, b, start, select]",
        ("Tool Scratchpad (this turn):\n" + "\n".join(scratchpad)) if scratchpad else "",
        (
            "Thinking Mode: ENABLED (Tier 2 deliberation). Reason concisely in <=3 bullets inside <think>...</think> (180..750 chars), then output strict JSON."
            if enable_thinking
            else "Fast Mode: Tier 1 direct decision. Output strict JSON directly without <think>."
        ),
    ]
    return "\n\n".join(p for p in parts if p)


def _build_dense_dom_prompt_and_refs(
    *,
    step_index: int,
    goal: str,
    hash_str: str,
    active_dialog: bool,
    target_ref: str,
    target_role: str,
    target_name: str,
    extra_elements: Sequence[str],
    enable_thinking: bool,
    ui_changed: bool,
    escalation_kind: str | None = None,
    recent_lines: Sequence[str] = (),
    diag_block: str = "",
    scratchpad: Sequence[str] = (),
    dense_distractor_pool: Sequence[str] = (),
    seed_key: str = "",
    coord_mode_note: str = "",
) -> tuple[str, list[str], dict[str, str]]:
    """Build DOM user prompt with optional 12-20 randomized distractors, returning `(prompt, valid_refs, elem_map)`."""
    chrome = _extract_dom_distractors(goal)
    seen_refs: set[str] = set()
    elem_map: dict[str, str] = {"e1": "SECRET WORLD · HEGEMONY", "e2": "规则说明", "e3": "寻找对手"}

    non_chrome: list[str] = []
    if target_ref:
        safe_name = str(target_name or target_ref).replace('"', "'")
        dlg_flag = " (in_dialog)" if active_dialog else ""
        non_chrome.append(f'{target_ref} [{target_role}] "{safe_name}"{dlg_flag} in(main) @520,420')
        elem_map[target_ref] = str(target_name or target_ref)
        seen_refs.add(target_ref)

    for line in extra_elements:
        m = re.match(r"^(e\d+)\b", line.strip())
        if not m:
            continue
        rid = m.group(1)
        if rid in seen_refs or rid in ("e1", "e2", "e3"):
            continue
        seen_refs.add(rid)
        nm_m = re.search(r'"([^"]+)"', line)
        elem_map[rid] = nm_m.group(1) if nm_m else rid
        non_chrome.append(line)

    _unused_dense = (dense_distractor_pool, seed_key)
    del _unused_dense

    unique_elems: list[str] = [*chrome, *non_chrome]
    valid_refs: list[str] = ["e1", "e2", "e3"]
    for line in non_chrome:
        m = re.match(r"^(e\d+)\b", line.strip())
        if m:
            valid_refs.append(m.group(1))
    disabled_cnt = sum(1 for ln in unique_elems if "(disabled)" in ln)
    enabled_cnt = len(unique_elems) - disabled_cnt

    parts = [
        "<image>",
        f"Goal: {goal}",
        (
            f"Step {step_index} | mode=dom | hash={hash_str or 'rev-dom'} | viewport=1280x800 "
            f"| activeDialog={str(active_dialog).lower()} | hasCanvas=false"
            + (f" | {coord_mode_note}" if coord_mode_note else "")
        ),
        f"Escalation: {escalation_kind} — branching or diagnostic check." if (enable_thinking and escalation_kind) else "",
        diag_block,
        f"Surface Diff Since Previous Step:\nchanged={str(ui_changed).lower()}",
        "Working Memory:\n" + ("\n".join(recent_lines[-4:]) if recent_lines else "(empty)"),
        f"Interactive Elements ({enabled_cnt} enabled, {disabled_cnt} disabled):\n" + "\n".join(unique_elems),
        ("Tool Scratchpad (this turn):\n" + "\n".join(scratchpad)) if scratchpad else "",
        (
            "Thinking Mode: ENABLED (Tier 2 deliberation). Reason concisely in <=3 bullets inside <think>...</think> (180..750 chars), then output strict JSON."
            if enable_thinking
            else "Fast Mode: Tier 1 direct decision. Output strict JSON directly without <think>."
        ),
    ]
    return "\n\n".join(p for p in parts if p), valid_refs, elem_map


def _build_dom_user_prompt(
    *,
    step_index: int,
    goal: str,
    hash_str: str,
    active_dialog: bool,
    target_ref: str,
    target_role: str,
    target_name: str,
    extra_elements: Sequence[str],
    enable_thinking: bool,
    ui_changed: bool,
    escalation_kind: str | None = None,
    recent_lines: Sequence[str] = (),
    diag_block: str = "",
    scratchpad: Sequence[str] = (),
    dense_distractor_pool: Sequence[str] = (),
    seed_key: str = "",
) -> str:
    text, _, _ = _build_dense_dom_prompt_and_refs(
        step_index=step_index,
        goal=goal,
        hash_str=hash_str,
        active_dialog=active_dialog,
        target_ref=target_ref,
        target_role=target_role,
        target_name=target_name,
        extra_elements=extra_elements,
        enable_thinking=enable_thinking,
        ui_changed=ui_changed,
        escalation_kind=escalation_kind,
        recent_lines=recent_lines,
        diag_block=diag_block,
        scratchpad=scratchpad,
        dense_distractor_pool=dense_distractor_pool,
        seed_key=seed_key,
    )
    return text


def _resolve_episode_summary_entry(
    run_summary: dict[str, Any] | None,
    episode_summary: dict[str, Any] | None,
    scenario_id: str | None,
) -> dict[str, Any]:
    """Merge run-level `summary.json` entry matching `scenario_id` with episode-local `summary.json`."""
    merged: dict[str, Any] = {}
    _explicit_outcome_str_keys = ("terminalOutcome", "outcome", "status")
    _outcome_override_keys = ("outcome", "terminalOutcome", "status", "won", "completed", "goalAchieved")

    def _merge_summary_layer(dst: dict[str, Any], src: dict[str, Any]) -> None:
        # P1-3: Only clear outer run/match outcome & win flags when the inner layer carries an explicit
        # non-empty outcome string (`terminalOutcome`/`outcome`/`status`). A bare boolean `completed=True`
        # (meaning ran without crashing) MUST NEVER delete an outer `terminalOutcome="fail"`!
        has_explicit_outcome = any(
            isinstance(src.get(ok), str) and bool(str(src.get(ok)).strip())
            for ok in _explicit_outcome_str_keys
        )
        if has_explicit_outcome:
            for ok in _outcome_override_keys:
                dst.pop(ok, None)
        for k, v in src.items():
            if k in _explicit_outcome_str_keys and not (isinstance(v, str) and v.strip()):
                continue
            dst[k] = v

    if isinstance(run_summary, dict):
        for k in (
            "goalMode",
            "outcome",
            "terminalOutcome",
            "status",
            "won",
            "completed",
            "goalAchieved",
            "objectiveScore",
            "score",
            "finalScore",
            "myScore",
            "oppScore",
            "wins",
            "matches",
            "completedCount",
        ):
            if k in run_summary and run_summary[k] is not None:
                merged[k] = run_summary[k]
        sc_key = str(scenario_id or "").strip().lower()
        for list_key in ("scenarioSummaries", "matchSummaries", "scenarios", "matches"):
            items = run_summary.get(list_key)
            if not isinstance(items, list):
                continue
            matched: dict[str, Any] | None = None
            for idx, item in enumerate(items):
                if not isinstance(item, dict):
                    continue
                cand_ids = {
                    str(item.get("scenarioId") or "").strip().lower(),
                    str(item.get("matchId") or "").strip().lower(),
                    str(item.get("id") or "").strip().lower(),
                    f"match-{idx + 1:02d}",
                }
                if sc_key and sc_key in cand_ids:
                    matched = item
                    break
            if matched is None and len(items) == 1 and isinstance(items[0], dict):
                matched = items[0]
            if matched is not None:
                _merge_summary_layer(merged, matched)
                break
    if isinstance(episode_summary, dict):
        _merge_summary_layer(merged, episode_summary)
    return merged


def _extract_numeric_score(obj: dict[str, Any] | None, keys: Sequence[str] = ("objectiveScore", "score", "finalScore", "myScore")) -> float | None:
    if not isinstance(obj, dict):
        return None
    for k in keys:
        val = obj.get(k)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    return None


_UNKNOWN_OUTCOMES = frozenset(
    {"unknown", "unknown_outcome", "unknown_terminal", "unverified", "n/a", "none", "null", "incomplete", "interrupted", "aborted", "error"}
)


def is_verified_goal_completion(turn: dict[str, Any]) -> bool:
    """Return True only when authoritative evaluator or completionVerification confirms goal completion.

    Never promotes bare `evalAfter.isTerminal=True` with missing `terminalOutcome`,
    explicit negative/unknown `terminalOutcome` (even if `passed=True` / `goalCompleted=True`),
    bare self-reported `chosenGoalStatus='achieved'`, or `fallback_unverified` critics.
    """
    if not isinstance(turn, dict):
        return False
    eval_a = turn.get("evalAfter")
    if isinstance(eval_a, dict) and eval_a.get("isTerminal"):
        tout = str(eval_a.get("terminalOutcome") or eval_a.get("outcome") or "").strip().lower()
        if tout in _LOSS_OR_DRAW_OUTCOMES or tout in _UNKNOWN_OUTCOMES:
            return False
        if tout in _WIN_OUTCOMES:
            return True
        if not tout and (eval_a.get("passed") is True or eval_a.get("goalCompleted") is True):
            return True
    cv = turn.get("completionVerification")
    if isinstance(cv, dict):
        verdict = str(cv.get("verdict") or "").strip().lower()
        verifier = cv.get("verifier") if isinstance(cv.get("verifier"), dict) else {}
        verifier_kind = str(verifier.get("kind") or "").strip().lower()
        if verdict == "achieved" and verifier_kind != "fallback_unverified":
            return True
    return False


def evaluate_episode_outcome_gate(
    turns: Sequence[dict[str, Any]],
    *,
    episode_summary: dict[str, Any] | None = None,
    run_summary: dict[str, Any] | None = None,
    scenario_id: str | None = None,
    strict_outcome_gate: bool = True,
) -> dict[str, Any]:
    """Evaluate trajectory-level outcome & canonical milestone progression gate for SFT positive admission.

    Rejects losing/drawing episodes, unknown terminal outcomes without explicit win proof,
    unverified self-reported `chosenGoalStatus='achieved'` claims, and `max_steps` episodes
    with `objectiveScore <= 0` and zero verified milestone progression.
    """
    meta = _resolve_episode_summary_entry(run_summary, episode_summary, scenario_id)
    goal_mode = str(meta.get("goalMode") or "").strip().lower()
    raw_outcome = str(
        meta.get("terminalOutcome")
        or meta.get("outcome")
        or meta.get("status")
        or ""
    ).strip().lower()

    # Inspect turn-level evaluator signals as fallback / milestone proof.
    first_score: float | None = None
    last_score: float | None = None
    first_milestones: int | None = None
    last_milestones: int | None = None
    first_chapter: int | None = None
    last_chapter: int | None = None
    terminal_win = False
    terminal_loss = False
    terminal_unknown = False
    verified_completion_achieved = False
    has_unverified_achieved_claim = False
    unique_hashes: set[str] = set()
    unique_places: set[str] = set()
    narrative_delta = 0

    for t in turns:
        if not isinstance(t, dict):
            continue
        obs_b = t.get("observationBefore") or {}
        obs_a = t.get("observationAfter") or {}
        for obs in (obs_b, obs_a):
            if isinstance(obs, dict):
                sh = str(obs.get("surfaceHash") or "").strip()
                if sh:
                    unique_hashes.add(sh)
                pl = str(obs.get("placeId") or obs.get("advisoryPlaceId") or "").strip()
                if pl:
                    unique_places.add(pl)
                diff = obs.get("diffFromPrevious") or {}
                if isinstance(diff, dict):
                    narrative_delta += len(diff.get("addedTextSnippets") or ())
        sh_b = str(t.get("surfaceHashBefore") or "").strip()
        sh_a = str(t.get("surfaceHashAfter") or "").strip()
        if sh_b:
            unique_hashes.add(sh_b)
        if sh_a:
            unique_hashes.add(sh_a)

        ev_b = t.get("evalBefore") or {}
        ev_a = t.get("evalAfter") or {}
        sb = _extract_numeric_score(ev_b)
        sa = _extract_numeric_score(ev_a)
        if sb is not None and first_score is None:
            first_score = sb
        if sa is not None:
            last_score = sa
        elif sb is not None and last_score is None:
            last_score = sb

        turn_verified_complete = is_verified_goal_completion(t)
        if turn_verified_complete:
            cv = t.get("completionVerification")
            if isinstance(cv, dict) and str(cv.get("verdict") or "").strip().lower() == "achieved":
                verifier = cv.get("verifier") if isinstance(cv.get("verifier"), dict) else {}
                if str(verifier.get("kind") or "").strip().lower() != "fallback_unverified":
                    verified_completion_achieved = True
        if str(t.get("chosenGoalStatus") or "").strip().lower() == "achieved" and not turn_verified_complete:
            has_unverified_achieved_claim = True

        for ev, is_after in ((ev_b, False), (ev_a, True)):
            if not isinstance(ev, dict):
                continue
            m_val = ev.get("milestonesCompleted")
            if isinstance(m_val, (int, float)) and not isinstance(m_val, bool):
                if not is_after and first_milestones is None:
                    first_milestones = int(m_val)
                if is_after:
                    last_milestones = int(m_val)
            ch_val = ev.get("chapterIndex")
            if isinstance(ch_val, (int, float)) and not isinstance(ch_val, bool):
                if not is_after and first_chapter is None:
                    first_chapter = int(ch_val)
                if is_after:
                    last_chapter = int(ch_val)
            if is_after and ev.get("isTerminal"):
                tout = str(ev.get("terminalOutcome") or ev.get("outcome") or "").strip().lower()
                # P1-3: Check explicit negative/unknown `terminalOutcome` BEFORE boolean `passed`/`goalCompleted`,
                # and override any outer `run.outcome="win"` when the terminal turn reports loss or unknown!
                if tout in _LOSS_OR_DRAW_OUTCOMES:
                    terminal_loss = True
                    raw_outcome = tout
                elif tout in _UNKNOWN_OUTCOMES:
                    terminal_unknown = True
                    raw_outcome = tout
                elif tout in _WIN_OUTCOMES:
                    terminal_win = True
                elif not tout and (ev.get("passed") is True or ev.get("goalCompleted") is True):
                    terminal_win = True
                else:
                    terminal_unknown = True
                    if tout:
                        raw_outcome = tout
            if is_after and not raw_outcome:
                tout = str(ev.get("terminalOutcome") or ev.get("outcome") or "").strip().lower()
                if tout:
                    raw_outcome = tout

    summary_score = _extract_numeric_score(meta)
    eff_score = summary_score if summary_score is not None else last_score
    my_score = _extract_numeric_score(meta, ("myScore",))
    opp_score = _extract_numeric_score(meta, ("oppScore",))

    # P1-3: Require a measured initial baseline (`first_score is not None`) before claiming `score_advanced`;
    # NEVER treat an isolated `objectiveScore=1` with no baseline and unknown/missing outcome as verified progress!
    score_advanced = (
        eff_score is not None
        and first_score is not None
        and eff_score > 0
        and eff_score > first_score
    )
    milestone_advanced = bool(
        (last_milestones is not None and last_milestones > (first_milestones or 0))
        or (last_chapter is not None and last_chapter > (first_chapter or 0))
        or bool(meta.get("milestoneAdvanced"))
        or bool(meta.get("verifiedMilestoneProgress"))
    )
    is_win_flag = bool(
        meta.get("won") is True
        or meta.get("completed") is True
        or meta.get("goalAchieved") is True
        or raw_outcome in _WIN_OUTCOMES
        or terminal_win
        or verified_completion_achieved
    )
    if raw_outcome in _LOSS_OR_DRAW_OUTCOMES or terminal_loss:
        return {
            "allow_sft_positive": False,
            "episode_outcome": raw_outcome or "loss",
            "reason": "outcome_loss_or_draw",
            "score": eff_score,
            "milestone_advance": milestone_advanced,
        }

    # P1-3: Explicit unknown/unverified/interrupted outcomes MUST be rejected BEFORE boolean win flags!
    if terminal_unknown or (strict_outcome_gate and raw_outcome in _UNKNOWN_OUTCOMES):
        return {
            "allow_sft_positive": False,
            "episode_outcome": raw_outcome or "unknown_terminal",
            "reason": "unknown_terminal_outcome" if terminal_unknown else "unknown_or_unverified_outcome",
            "score": eff_score,
            "milestone_advance": milestone_advanced,
        }

    if is_win_flag:
        return {
            "allow_sft_positive": True,
            "episode_outcome": raw_outcome or "completed",
            "reason": "verified_win_or_completed",
            "score": eff_score,
            "milestone_advance": True,
        }

    if raw_outcome in _STALLED_OUTCOMES:
        if my_score is not None and opp_score is not None and my_score <= opp_score:
            return {
                "allow_sft_positive": False,
                "episode_outcome": raw_outcome,
                "reason": "max_steps_not_winning",
                "score": eff_score,
                "milestone_advance": milestone_advanced,
            }
        if milestone_advanced or score_advanced:
            return {
                "allow_sft_positive": True,
                "episode_outcome": raw_outcome,
                "reason": "verified_milestone_progress",
                "score": eff_score,
                "milestone_advance": True,
            }
        # Open-ended autonomous runs (`goalMode == "autonomous"` with no competitive numeric scoreboard)
        # naturally terminate at `max_steps`; require strict multi-screen & narrative progression proof!
        if (
            goal_mode == "autonomous"
            and eff_score is None
            and (len(unique_places) >= 2 or (len(unique_hashes) >= 5 and narrative_delta >= 5))
        ):
            return {
                "allow_sft_positive": True,
                "episode_outcome": "autonomous",
                "reason": "autonomous_verified_progress",
                "score": eff_score,
                "milestone_advance": True,
            }
        return {
            "allow_sft_positive": False,
            "episode_outcome": raw_outcome,
            "reason": "max_steps_zero_score_no_milestone",
            "score": eff_score,
            "milestone_advance": False,
        }

    if goal_mode == "autonomous":
        progressed = bool(milestone_advanced or score_advanced or len(unique_places) >= 2 or len(unique_hashes) >= 3 or narrative_delta > 0)
        return {
            "allow_sft_positive": progressed,
            "episode_outcome": "autonomous",
            "reason": "autonomous_verified_progress" if progressed else "autonomous_stalled",
            "score": eff_score,
            "milestone_advance": progressed,
        }

    # Explicit 0-win competitive run summary (e.g., Hegemony summary with matches>=1, wins=0, objectiveScore<=0)
    if (
        isinstance(meta.get("objectiveScore"), (int, float))
        and float(meta["objectiveScore"]) <= 0
        and not milestone_advanced
    ):
        return {
            "allow_sft_positive": False,
            "episode_outcome": raw_outcome or "max_steps",
            "reason": "zero_score_no_milestone",
            "score": float(meta["objectiveScore"]),
            "milestone_advance": False,
        }

    if strict_outcome_gate and (meta or turns):
        if raw_outcome == "completed_provisional" and not (milestone_advanced or score_advanced):
            return {
                "allow_sft_positive": False,
                "episode_outcome": raw_outcome,
                "reason": "unverified_provisional_completion",
                "score": eff_score,
                "milestone_advance": False,
            }
        if has_unverified_achieved_claim and not (milestone_advanced or score_advanced):
            return {
                "allow_sft_positive": False,
                "episode_outcome": raw_outcome or "unverified_achieved_claim",
                "reason": "unverified_achieved_claim",
                "score": eff_score,
                "milestone_advance": False,
            }
        if milestone_advanced or score_advanced:
            return {
                "allow_sft_positive": True,
                "episode_outcome": raw_outcome or "milestone_progress",
                "reason": "verified_milestone_progress",
                "score": eff_score,
                "milestone_advance": True,
            }
        # Reject competitive runs that explicitly report wins==0 without milestone progress
        if isinstance(meta.get("wins"), int) and meta.get("wins") == 0 and int(meta.get("matches") or 0) > 0:
            return {
                "allow_sft_positive": False,
                "episode_outcome": raw_outcome or "loss",
                "reason": "zero_wins_competitive_run",
                "score": eff_score,
                "milestone_advance": False,
            }

    if strict_outcome_gate:
        # P1-3: Fail-closed on unknown/unlabeled trajectories with zero verified win, score, milestone, or autonomous progress!
        return {
            "allow_sft_positive": False,
            "episode_outcome": raw_outcome or "unknown_outcome",
            "reason": "unknown_or_unverified_outcome",
            "score": eff_score,
            "milestone_advance": False,
        }

    return {
        "allow_sft_positive": True,
        "episode_outcome": raw_outcome or "unlabeled_allow",
        "reason": "non_strict_outcome_gate",
        "score": eff_score,
        "milestone_advance": milestone_advanced or score_advanced,
    }


def _extract_turn_action_label(turn: dict[str, Any]) -> str:
    """Extract readable action/target label from either `atomic_raw_turn.v1` or `steps.jsonl` row."""
    cp = turn.get("chosenPayload")
    if isinstance(cp, dict):
        tkey = str(cp.get("targetKey") or "").strip()
        if tkey and not _COORD_LABEL_RE.match(tkey) and not re.fullmatch(r"e\d{1,4}", tkey):
            return tkey
    for k in ("selectedTargetKey", "selectedLabel"):
        val = str(turn.get(k) or "").strip()
        if val and not _COORD_LABEL_RE.match(val):
            return val
    # Resolve click ref via observationBefore.elements
    act = (cp.get("action") if isinstance(cp, dict) else None) or turn.get("normalizedAction") or {}
    if isinstance(act, dict) and act.get("ref"):
        ref = str(act["ref"]).strip()
        for el in (turn.get("observationBefore") or {}).get("elements") or ():
            if isinstance(el, dict) and str(el.get("ref") or "").strip() == ref:
                nm = str(el.get("name") or "").strip()
                if nm:
                    return nm
    return str(turn.get("actionSummary") or "").strip()


def _extract_turn_surface_sig(turn: dict[str, Any], *, after: bool) -> str:
    """Extract canonical surface hash/fingerprint before or after a step."""
    obs = (turn.get("observationAfter") if after else turn.get("observationBefore")) or {}
    if isinstance(obs, dict):
        sh = str(obs.get("surfaceHash") or "").strip()
        if sh:
            return sh
        fm = obs.get("frameMetrics") or {}
        if isinstance(fm, dict):
            ph = str(fm.get("perceptualHash") or "").strip()
            if ph:
                return f"ph:{ph}"
    key = "surfaceHashAfter" if after else "surfaceHashBefore"
    return str(turn.get(key) or "").strip()


def _turn_has_canonical_advance(turn: dict[str, Any]) -> bool:
    """Return True if a turn achieved score gain, milestone/chapter advance, terminal win, or new text."""
    ev_b = turn.get("evalBefore") or {}
    ev_a = turn.get("evalAfter") or {}
    sb = _extract_numeric_score(ev_b)
    sa = _extract_numeric_score(ev_a)
    if sb is not None and sa is not None and sa > sb:
        return True
    if isinstance(ev_a, dict):
        if ev_a.get("isTerminal") and str(ev_a.get("terminalOutcome") or "").strip().lower() not in _LOSS_OR_DRAW_OUTCOMES:
            return True
        if isinstance(ev_a.get("milestonesCompleted"), (int, float)) and isinstance(ev_b.get("milestonesCompleted"), (int, float)):
            if ev_a["milestonesCompleted"] > ev_b["milestonesCompleted"]:
                return True
        if isinstance(ev_a.get("chapterIndex"), (int, float)) and isinstance(ev_b.get("chapterIndex"), (int, float)):
            if ev_a["chapterIndex"] > ev_b["chapterIndex"]:
                return True
    obs_a = turn.get("observationAfter") or {}
    if isinstance(obs_a, dict):
        diff = obs_a.get("diffFromPrevious") or {}
        if isinstance(diff, dict) and len(diff.get("addedTextSnippets") or ()) > 0:
            # New dialogue/evidence text arrived (e.g. courtroom testimony or first-time evidence read)
            return True
    return False


def detect_reversible_ui_fidget_steps(
    turns: Sequence[dict[str, Any]],
    *,
    window_k: int = 6,
) -> dict[int, str]:
    """Identify reversible UI-fidget / inspection-cycle turns to exclude from SFT positive training data.

    Flags a turn (only when it has zero score/milestone/new-text canonical advance) if:
      1. `surfaceHash_after` revisits a surface hash seen in the last `window_k` (default `K=6`) steps
         of the same episode (`reversible_hash_revisit_k6`);
      2. Action opens/closes a `_LOW_VALUE_TOGGLE_LABELS` or `_TOGGLE_CANCEL_PAIRS` UI-inspection control
         with zero canonical advance (`reversible_toggle_pair` / `reversible_toggle_no_advance`).
    """
    flagged: dict[int, str] = {}
    recent_hashes: list[str] = []
    pending_toggles: list[tuple[int, str, str]] = []  # (idx, open_label, before_hash)
    seen_text_hashes: set[str] = set()

    for idx, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        h_before = _extract_turn_surface_sig(turn, after=False)
        h_after = _extract_turn_surface_sig(turn, after=True)
        label = _extract_turn_action_label(turn)
        if h_before and (not recent_hashes or recent_hashes[-1] != h_before):
            recent_hashes.append(h_before)

        # Check whether addedTextSnippets are genuinely NEW (unseen in earlier steps of this episode)
        obs_a = turn.get("observationAfter") or {}
        has_new_unseen_text = False
        if isinstance(obs_a, dict):
            diff = obs_a.get("diffFromPrevious") or {}
            if isinstance(diff, dict):
                snippets = [str(s).strip() for s in (diff.get("addedTextSnippets") or ()) if str(s).strip()]
                for sn in snippets:
                    sh_txt = hashlib.sha1(sn.encode("utf-8")).hexdigest()[:12]
                    if sh_txt not in seen_text_hashes:
                        has_new_unseen_text = True
                        seen_text_hashes.add(sh_txt)

        # Canonical score/milestone/win advance ALWAYS exempts the turn from fidget exclusion.
        ev_b = turn.get("evalBefore") or {}
        ev_a = turn.get("evalAfter") or {}
        sb = _extract_numeric_score(ev_b)
        sa = _extract_numeric_score(ev_a)
        score_or_milestone = bool(
            (sb is not None and sa is not None and sa > sb)
            or (
                isinstance(ev_a, dict)
                and ev_a.get("isTerminal")
                and str(ev_a.get("terminalOutcome") or "").strip().lower() not in _LOSS_OR_DRAW_OUTCOMES
            )
            or (
                isinstance(ev_a, dict)
                and isinstance(ev_b, dict)
                and isinstance(ev_a.get("milestonesCompleted"), (int, float))
                and isinstance(ev_b.get("milestonesCompleted"), (int, float))
                and ev_a["milestonesCompleted"] > ev_b["milestonesCompleted"]
            )
        )
        if score_or_milestone:
            pending_toggles.clear()
            continue

        # 1. Check toggle open/close pairs within 2 steps returning to prior state or matching _TOGGLE_CANCEL_PAIRS
        matched_toggle_pair = False
        for prev_i, open_lbl, open_h_before in list(pending_toggles):
            if idx - prev_i > 3:
                pending_toggles.remove((prev_i, open_lbl, open_h_before))
                continue
            is_cancel_pair = any(
                (open_lbl.startswith(op_tok) and label in cancel_set)
                for op_tok, cancel_set in _TOGGLE_CANCEL_PAIRS
            )
            returned_to_open_before = bool(open_h_before and h_after and h_after == open_h_before)
            if is_cancel_pair or returned_to_open_before:
                flagged[prev_i] = "reversible_toggle_pair"
                flagged[idx] = "reversible_toggle_pair"
                matched_toggle_pair = True
                pending_toggles.remove((prev_i, open_lbl, open_h_before))
                break

        if matched_toggle_pair:
            continue

        # 2. Check standalone low-value toggle/inspect label with zero unseen text / score advance
        if _is_low_value_toggle_or_inspect(label):
            pending_toggles.append((idx, label, h_before))
            if not has_new_unseen_text:
                flagged[idx] = "reversible_toggle_no_advance"
                continue

        # 3. Check sliding-window K=6 surfaceHash revisit cycle (even if uiChanged=True!)
        window_slice = recent_hashes[-max(1, int(window_k)) :]
        if h_after and h_after in window_slice and not has_new_unseen_text:
            flagged[idx] = "reversible_hash_revisit_k6"

    return flagged


def _extract_pixel_and_2048_samples(
    run_dirs: Sequence[Path],
    out_dir: Path,
    *,
    stats: dict[str, int],
    enable_dual_frame: bool = False,
    v4_1_enhancements: bool = False,
    completed_out: list[dict[str, Any]] | None = None,
    outcome_gate: bool = False,
    filter_reversible_fidget: bool = False,
    prompt_mode: str = "v1",
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], dict[str, Any], Path]]]:
    """Extract Tier 1/Tier 2 samples from pixel and 2048 traces plus pivot pairs `(nochange_step, pivot_step)`."""
    samples: list[dict[str, Any]] = []
    pivot_pairs: list[tuple[dict[str, Any], dict[str, Any], Path]] = []

    for run_dir in run_dirs:
        if not run_dir.is_dir():
            continue
        summary_p = run_dir / "summary.json"
        summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.is_file() else {}
        run_id = run_dir.name
        game_id = str(summary.get("gameId") or summary.get("suiteId") or run_id)
        is_2048 = "2048" in game_id.lower() or "2048" in run_id.lower()

        if completed_out is not None:
            for sc_meta in (summary.get("scenarioSummaries") or []):
                outcome = str(sc_meta.get("outcome") or "").lower()
                if outcome in ("completed", "achieved", "win", "success") or int(summary.get("completedCount") or 0) > 0:
                    f_raw = str(sc_meta.get("finalScreenshot") or "").strip()
                    sc_name = str(sc_meta.get("scenarioId") or "")
                    f_path = Path(f_raw) if f_raw else None
                    if (f_path is None or not f_path.is_file()) and sc_name:
                        cand_list = sorted((run_dir / sc_name / "screens").glob("frame-*.png"))
                        f_path = cand_list[-1] if cand_list else None
                    if f_path is not None and f_path.is_file():
                        completed_out.append(
                            {
                                "game_id": game_id,
                                "run_id": run_id,
                                "scenario_id": sc_name or "completed_scene",
                                "goal": str(summary.get("displayName") or sc_name or "Scenario"),
                                "steps": int(sc_meta.get("steps") or 8),
                                "img_path": f_path,
                            }
                        )

        for steps_path in sorted(run_dir.glob("*/steps.jsonl")):
            sc_dir = steps_path.parent
            raw_turns_p = sc_dir / "sft_raw_turns.jsonl"
            if raw_turns_p.is_file() and raw_turns_p.stat().st_size > 0:
                continue
            sc_id = sc_dir.name
            rows = [json.loads(ln) for ln in steps_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            if outcome_gate:
                ep_sum_p = sc_dir / "summary.json"
                ep_sum = json.loads(ep_sum_p.read_text(encoding="utf-8")) if ep_sum_p.is_file() else None
                gate = evaluate_episode_outcome_gate(rows, episode_summary=ep_sum, run_summary=summary, scenario_id=sc_id)
                if not gate["allow_sft_positive"]:
                    stats["skipped_outcome_gate_episodes"] = stats.get("skipped_outcome_gate_episodes", 0) + 1
                    stats["skipped_outcome_gate_turns"] = stats.get("skipped_outcome_gate_turns", 0) + len(rows)
                    continue
            fidget_map = detect_reversible_ui_fidget_steps(rows) if filter_reversible_fidget else {}
            recent_lines: list[str] = []
            prev_nochange_row: dict[str, Any] | None = None
            prev_nochange_img: Path | None = None
            prev_img_src: Path | None = None
            stall_streak = 0
            prev_stall_streak = 0

            for idx, row in enumerate(rows):
                if idx in fidget_map:
                    stats["skipped_reversible_fidget"] = stats.get("skipped_reversible_fidget", 0) + 1
                    continue
                step_idx = int(row.get("stepIndex") or (idx + 1))
                act_sum = str(row.get("actionSummary") or "").strip()
                act_op = str(row.get("actionOp") or "").strip().lower()
                rationale = str(row.get("rationale") or "").strip()
                thought = str(row.get("thought") or "").strip()
                ui_changed = row.get("uiChanged")
                audit_rej = int(row.get("auditRejectedCount") or 0)
                is_think = bool(row.get("enableThinking"))

                recent_lines.append(f"s{step_idx}: {act_sum} (uiChanged={ui_changed})")
                cur_img_cand = _resolve_legacy_pixel_before_frame(
                    run_dir,
                    sc_dir,
                    rows,
                    idx,
                    is_2048=is_2048,
                )

                if "fallback" in rationale.lower() or "tool budget exhausted" in rationale.lower():
                    stats["skipped_fallback"] += 1
                    prev_nochange_row = None
                    prev_nochange_img = None
                    stall_streak = 0
                    prev_stall_streak = 0
                    prev_img_src = cur_img_cand if (cur_img_cand is not None and cur_img_cand.is_file()) else None
                    continue
                if ui_changed is False:
                    stall_streak += 1
                    if act_op != "wait":
                        prev_nochange_row = row
                        prev_nochange_img = cur_img_cand
                        prev_stall_streak = stall_streak
                if audit_rej > 0 or act_op == "wait":
                    stats["skipped_rejected_or_wait"] += 1
                    prev_img_src = cur_img_cand if (cur_img_cand is not None and cur_img_cand.is_file()) else None
                    continue

                img_src = cur_img_cand
                if img_src is None or not img_src.is_file():
                    stats["skipped_missing_image"] += 1
                    prev_img_src = None
                    continue

                action_obj = parse_action_summary(act_sum, action_op=act_op, selected_target_key=row.get("selectedTargetKey"))
                if action_obj is None:
                    stats["skipped_unparsed_action"] += 1
                    prev_img_src = img_src
                    continue

                if prev_nochange_row is not None and ui_changed is True:
                    prev_act = str(prev_nochange_row.get("actionSummary") or "")
                    if prev_act and prev_act != act_sum:
                        pivot_pairs.append(
                            (
                                prev_nochange_row,
                                {
                                    **row,
                                    "_goal": summary.get("displayName") or sc_id,
                                    "_game_id": game_id,
                                    "_run_id": run_id,
                                    "_scenario_id": sc_id,
                                    "_stall_streak": max(1, prev_stall_streak),
                                    "_prev_img_src": prev_nochange_img if (prev_nochange_img and prev_nochange_img.is_file()) else prev_img_src,
                                },
                                img_src,
                            )
                        )
                if ui_changed is True:
                    prev_nochange_row = None
                    prev_nochange_img = None
                    stall_streak = 0
                    prev_stall_streak = 0

                # Keep blocked move only if part of pivot pair (captured above), skip from direct imitation SFT.
                if ui_changed is False and action_obj.get("op") == "press_key" and action_obj.get("key") in ("up", "down", "left", "right"):
                    stats["skipped_stalled_move"] += 1
                    prev_img_src = img_src
                    continue

                rel_img = f"images/atomic/{run_id}/{sc_id}/{img_src.name}"
                _link_or_copy(img_src, out_dir / rel_img)
                sample_imgs = [rel_img]
                use_dual = False

                if is_2048:
                    # 2048 early DOM Click "Start Game" or Arrow keys: emit as pixel-style/DOM-free Arrow or click ref.
                    if action_obj["op"] == "click":
                        ref_id = "e12"
                        action_obj = {"op": "click", "ref": ref_id}
                        goal = "Play 2048 and reach high tiles."
                        user_text, valid_refs_list, elem_map_dom = _build_dense_dom_prompt_and_refs(
                            step_index=step_idx,
                            goal=goal,
                            hash_str=str(row.get("surfaceHashBefore") or ""),
                            active_dialog=False,
                            target_ref=ref_id,
                            target_role="button",
                            target_name=str(row.get("selectedTargetKey") or "Start Game"),
                            extra_elements=[],
                            enable_thinking=is_think,
                            ui_changed=True,
                            escalation_kind=row.get("escalationKind"),
                            recent_lines=recent_lines[:-1],
                            seed_key=f"{run_id}:{sc_id}:{step_idx}",
                        )
                        sys_prompt = ATOMIC_DOM_SYSTEM_PROMPT
                        valid_refs: list[str] | None = valid_refs_list
                        elem_map: dict[str, str] | None = elem_map_dom
                        surface_kind = "dom"
                    else:
                        goal = "Play 2048 using Arrow keys to merge tiles."
                        sys_prompt = ATOMIC_DOM_SYSTEM_PROMPT
                        valid_refs = None
                        elem_map = None
                        surface_kind = "dom"
                        user_text = (
                            f"<image>\n\nGoal: {goal}\n\n"
                            f"Step {step_idx} | mode=dom | hash={row.get('surfaceHashBefore') or 'rev-2048'} | activeDialog=false\n\n"
                            f"Working Memory:\n" + ("\n".join(recent_lines[:-1][-4:]) or "(empty)") + "\n\n"
                            f"Interactive Elements (0 enabled):\n(use press_key ArrowLeft/ArrowUp/ArrowRight/ArrowDown)\n\n"
                            + (
                                "Thinking Mode: ENABLED (Tier 2 deliberation). Reason concisely in <=3 bullets inside <think>...</think> (180..750 chars), then output strict JSON."
                                if is_think
                                else "Fast Mode: Tier 1 direct decision. Output strict JSON directly without <think>."
                            )
                        )
                else:
                    goal = f"Pokemon FireRed ({sc_id}): complete scenario objective cleanly."
                    sys_prompt = ATOMIC_PIXEL_SYSTEM_PROMPT
                    valid_refs = None
                    elem_map = None
                    surface_kind = "pixel"
                    prev_diff = 0.0 if (idx > 0 and rows[idx - 1].get("uiChanged") is False) else 0.025
                    if (
                        enable_dual_frame
                        and is_think
                        and prev_img_src is not None
                        and prev_img_src.is_file()
                        and prev_img_src != img_src
                        and int(hashlib.sha256(f"{run_id}:{sc_id}:{step_idx}".encode("utf-8")).hexdigest()[:2], 16) % 5 < 2
                    ):
                        prev_rel = f"images/atomic/{run_id}/{sc_id}/{prev_img_src.name}"
                        _link_or_copy(prev_img_src, out_dir / prev_rel)
                        sample_imgs = [prev_rel, rel_img]
                        use_dual = True
                    user_text = _build_pixel_user_prompt(
                        step_index=step_idx,
                        goal=goal,
                        hash_str=str(row.get("surfaceHashBefore") or ""),
                        pixel_diff_prev=prev_diff if idx > 0 else None,
                        enable_thinking=is_think,
                        escalation_kind=row.get("escalationKind"),
                        recent_lines=recent_lines[:-1],
                        include_zoom_image=use_dual,
                        frame_compare_hint=(
                            "Attached Images: [1] Previous frame (before prior input), [2] Current frame (compare visually for displacement or transition)."
                            if use_dual
                            else ""
                        ),
                    )

                mem_notes = _maybe_active_memory_note(
                    bool(v4_1_enhancements and is_think),
                    f"px:{run_id}:{sc_id}:{step_idx}",
                    "navigation",
                    rationale or f"{sc_id}: {act_sum} (uiChanged={ui_changed}).",
                )
                payload = {
                    "mode": "act",
                    "action": action_obj,
                    "goalStatus": "in_progress",
                    "rationale": rationale or f"Execute {act_sum}.",
                    "memoryNotes": mem_notes,
                }
                json_str = json.dumps(payload, ensure_ascii=False)
                if is_think:
                    concise_th = compress_concise_think(
                        thought,
                        rationale,
                        obs_hint=f"Frame hash={row.get('surfaceHashBefore')}, screen={sc_id}.",
                        action_summary=act_sum,
                    )
                    reply = f"<think>{concise_th}</think>\n{json_str}"
                else:
                    reply = json_str

                val_res = validate_atomic_sft_reply(
                    reply,
                    valid_refs=valid_refs,
                    expect_think=is_think,
                    element_names_by_ref=elem_map,
                    strict_json=True,
                )
                prev_img_src = img_src
                if not val_res["ok"]:
                    stats["skipped_validation_fail"] += 1
                    continue

                cat = f"{'tier2' if is_think else 'tier1'}_{surface_kind}"
                samples.append(
                    _make_sample(
                        system_prompt=sys_prompt,
                        user_text=user_text,
                        assistant_reply=reply,
                        images=sample_imgs,
                        meta={
                            "stage": "atomic_v4",
                            "category": cat,
                            "subkind": "dual_frame_trace" if use_dual else "",
                            "surface": surface_kind,
                            "tier": "tier2_escalated" if is_think else "tier1_direct",
                            "game_id": game_id,
                            "run_id": run_id,
                            "scenario_id": sc_id,
                            "step_index": step_idx,
                            "think_chars": val_res["think_chars"],
                            "valid_refs": valid_refs,
                            "element_names_by_ref": elem_map,
                            "group_key": f"{run_id}:{sc_id}",
                        },
                    )
                )
    return samples, pivot_pairs


def _extract_web_dom_samples(
    run_dirs: Sequence[Path],
    out_dir: Path,
    *,
    max_pass_per_run: int,
    max_toggle_per_run: int = 2,
    stats: dict[str, int],
    dense_dom_elements: bool = False,
    v4_1_enhancements: bool = False,
    outcome_gate: bool = False,
    filter_reversible_fidget: bool = False,
    prompt_mode: str = "v1",
) -> tuple[
    list[dict[str, Any]],
    list[tuple[dict[str, Any], Path]],
    list[tuple[dict[str, Any], dict[str, Any], Path, str]],
]:
    """Extract clean Web/DOM atomic SFT samples while dropping chrome leaks, toggle bounces, and pass spam."""
    samples: list[dict[str, Any]] = []
    audit_seeds: list[tuple[dict[str, Any], Path]] = []
    dom_pivot_pairs: list[tuple[dict[str, Any], dict[str, Any], Path, str]] = []

    for run_dir in run_dirs:
        if not run_dir.is_dir():
            continue
        summary_p = run_dir / "summary.json"
        summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.is_file() else {}
        run_id = run_dir.name
        game_id = str(summary.get("gameId") or "hidden_world_hegemony")
        goal = str(summary.get("displayName") or "隐秘世界 · 霸权 1v1 对局，争夺地区主导并击败对手")

        for steps_path in sorted(run_dir.glob("*/steps.jsonl")):
            sc_dir = steps_path.parent
            raw_turns_p = sc_dir / "sft_raw_turns.jsonl"
            if raw_turns_p.is_file() and raw_turns_p.stat().st_size > 0:
                continue
            sc_id = sc_dir.name
            rows = [json.loads(ln) for ln in steps_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            if outcome_gate:
                ep_sum_p = sc_dir / "summary.json"
                ep_sum = json.loads(ep_sum_p.read_text(encoding="utf-8")) if ep_sum_p.is_file() else None
                gate = evaluate_episode_outcome_gate(rows, episode_summary=ep_sum, run_summary=summary, scenario_id=sc_id)
                if not gate["allow_sft_positive"]:
                    stats["skipped_outcome_gate_episodes"] = stats.get("skipped_outcome_gate_episodes", 0) + 1
                    stats["skipped_outcome_gate_turns"] = stats.get("skipped_outcome_gate_turns", 0) + len(rows)
                    continue
            fidget_map = detect_reversible_ui_fidget_steps(rows) if filter_reversible_fidget else {}
            recent_lines: list[str] = []
            pass_kept = 0
            toggle_kept = 0
            prev_dom_issue: tuple[dict[str, Any], str] | None = None
            prev_dom_label = ""

            for idx, row in enumerate(rows):
                if idx in fidget_map:
                    stats["skipped_reversible_fidget"] = stats.get("skipped_reversible_fidget", 0) + 1
                    continue
                step_idx = int(row.get("stepIndex") or (idx + 1))
                act_op = str(row.get("actionOp") or "").strip().lower()
                act_sum = str(row.get("actionSummary") or "").strip()
                selected_label = str(row.get("selectedLabel") or "").strip()
                selected_cat = str(row.get("selectedCategory") or "").strip().lower()
                rationale = str(row.get("rationale") or "").strip()
                thought = str(row.get("thought") or "").strip()
                is_think = bool(row.get("enableThinking"))
                ui_changed = bool(row.get("uiChanged", True))
                audit_rej = int(row.get("auditRejectedCount") or 0)

                eff_label = str(row.get("selectedTargetKey") or selected_label or "").strip()
                recent_lines.append(f"s{step_idx}: {act_sum or eff_label}")

                if "audit-enforced switch" in rationale.lower() or "fallback" in rationale.lower():
                    stats["skipped_fallback"] += 1
                    prev_dom_issue = None
                    prev_dom_label = ""
                    continue
                if _is_chrome_label(eff_label) or _is_chrome_label(act_sum):
                    stats["skipped_chrome_leak"] += 1
                    prev_dom_issue = None
                    prev_dom_label = ""
                    continue
                if audit_rej > 0 or row.get("dispatched") is False:
                    stats["skipped_rejected_or_wait"] += 1
                    if row.get("uiChanged") is False:
                        prev_dom_issue = ({**row, "_eff_label": eff_label}, "no_change")
                    continue
                if not act_sum and (not selected_label or selected_cat == "unknown"):
                    stats["skipped_unparsed_action"] += 1
                    continue

                h_before = str(row.get("surfaceHashBefore") or row.get("stateRevisionBefore") or "").strip()
                h_after = str(row.get("surfaceHashAfter") or row.get("stateRevisionAfter") or "").strip()
                h_prev2_before = (
                    str(rows[idx - 2].get("surfaceHashBefore") or rows[idx - 2].get("stateRevisionBefore") or "").strip()
                    if idx >= 2
                    else ""
                )
                hash_osc = bool(
                    idx >= 2
                    and h_after
                    and h_before
                    and h_prev2_before
                    and h_after != h_before
                    and h_after == h_prev2_before
                )
                toggle_osc = False
                if eff_label and prev_dom_label:
                    for start_tok, cancel_set in _TOGGLE_CANCEL_PAIRS:
                        if (start_tok in prev_dom_label and eff_label in cancel_set) or (
                            prev_dom_label in cancel_set and start_tok in eff_label
                        ):
                            toggle_osc = True
                            break
                is_osc = hash_osc or toggle_osc
                prev_dom_label = eff_label

                if is_osc or not ui_changed:
                    issue_kind = "oscillation" if is_osc else "no_change"
                    prev_dom_issue = ({**row, "_eff_label": eff_label or act_sum}, issue_kind)
                    if is_osc:
                        stats["skipped_toggle_or_oscillation"] = stats.get("skipped_toggle_or_oscillation", 0) + 1
                    else:
                        stats["skipped_stalled_move"] += 1
                    continue

                img_src = _resolve_step_screenshot(run_dir, sc_dir, row)
                if img_src is None or not img_src.is_file():
                    stats["skipped_missing_image"] += 1
                    continue

                if eff_label in _PASS_LABELS or selected_cat == "pass":
                    if pass_kept >= max_pass_per_run:
                        stats["skipped_pass_cap"] += 1
                        continue
                    pass_kept += 1
                elif _is_low_value_toggle_or_inspect(eff_label):
                    if toggle_kept >= max_toggle_per_run:
                        stats["skipped_toggle_or_oscillation"] = stats.get("skipped_toggle_or_oscillation", 0) + 1
                        continue
                    toggle_kept += 1

                if not act_sum and selected_label:
                    act_sum = f"click {selected_label}"
                    act_op = "click"

                is_coord_click = bool(
                    re.match(r"^(?:click|hover)\s+xy\((-?\d+),(-?\d+)\)$", act_sum, re.I)
                    or _COORD_LABEL_RE.match(eff_label)
                )
                norm_coord_mode = bool(is_coord_click and (dense_dom_elements or v4_1_enhancements))
                target_ref = "" if norm_coord_mode else _extract_primary_ref(rationale, thought, eff_label, default_ref=f"e{12 + (step_idx % 8)}")
                action_obj = parse_action_summary(
                    act_sum,
                    action_op=act_op or "click",
                    selected_target_key=eff_label,
                    ref_override=None if (act_op == "wait" or act_sum.startswith("wait(") or norm_coord_mode) else target_ref,
                )
                if action_obj is None:
                    stats["skipped_unparsed_action"] += 1
                    continue
                if action_obj.get("op") == "wait":
                    stats["skipped_rejected_or_wait"] += 1
                    continue
                if norm_coord_mode and "x" in action_obj and "y" in action_obj:
                    nx, ny = _normalize_raw_xy_to_1000(int(action_obj["x"]), int(action_obj["y"]), img_src)
                    action_obj["x"] = nx
                    action_obj["y"] = ny
                    act_sum = f"{action_obj['op']} ({nx},{ny})"

                role = "button"
                if action_obj["op"] == "type":
                    role = "textbox"
                elif action_obj["op"] == "select":
                    role = "combobox"

                extra_refs = ['e19 [button] "让过" in(main) @880,680']
                if target_ref == "e19":
                    extra_refs = ['e18 [button] "查看细节" in(main) @740,680']

                dlg_tokens = ("弹窗", "对话框", "选择", "确认", "候选", "保留全部手牌", "知道了", "开始陪练", "关闭卡牌详情", "你的称呼")
                is_dlg = any(tok in f"{rationale} {eff_label}" for tok in dlg_tokens)

                user_text, valid_refs, elem_map = _build_dense_dom_prompt_and_refs(
                    step_index=step_idx,
                    goal=goal,
                    hash_str=h_before,
                    active_dialog=is_dlg,
                    target_ref=target_ref,
                    target_role=role,
                    target_name=eff_label or action_obj["op"],
                    extra_elements=extra_refs,
                    enable_thinking=is_think,
                    ui_changed=ui_changed,
                    escalation_kind=row.get("escalationKind"),
                    recent_lines=recent_lines[:-1],
                    seed_key=f"{run_id}:{sc_id}:{step_idx}",
                    coord_mode_note="coords=norm_0_1000" if norm_coord_mode else "",
                )
                valid_refs = ["e1", "e2", "e3", *([target_ref] if target_ref else []), "e18", "e19"]
                elem_map = {**({"e1": "SECRET WORLD · HEGEMONY", "e2": "规则说明", "e3": "寻找对手", "e18": "查看细节", "e19": "让过"}), **({target_ref: eff_label or action_obj["op"]} if target_ref else {})}

                mem_notes = _maybe_active_memory_note(
                    bool(v4_1_enhancements and is_think and _is_semantic_control_name(eff_label)),
                    f"dom:{run_id}:{sc_id}:{step_idx}",
                    "strategy",
                    rationale or f"DOM control {eff_label} executed.",
                )
                payload = {
                    "mode": "act",
                    "action": action_obj,
                    "goalStatus": "in_progress",
                    "rationale": rationale or f"Execute {act_sum}.",
                    "memoryNotes": mem_notes,
                }
                json_str = json.dumps(payload, ensure_ascii=False)
                if is_think:
                    concise_th = compress_concise_think(
                        thought,
                        rationale,
                        obs_hint=f"DOM hash={h_before or row.get('surfaceHashBefore')}, target={target_ref or 'norm_xy'} ({eff_label}).",
                        action_summary=act_sum,
                    )
                    reply = f"<think>{concise_th}</think>\n{json_str}"
                else:
                    reply = json_str

                val_res = validate_atomic_sft_reply(
                    reply,
                    valid_refs=valid_refs,
                    expect_think=is_think,
                    element_names_by_ref=None,
                    strict_json=True,
                )
                if not val_res["ok"]:
                    stats["skipped_validation_fail"] += 1
                    continue

                rel_img = f"images/atomic/{run_id}/{sc_id}/{img_src.name}"
                _link_or_copy(img_src, out_dir / rel_img)
                meta = {
                    "stage": "atomic_v4",
                    "category": "tier2_dom" if is_think else "tier1_dom",
                    "surface": "dom",
                    "tier": "tier2_escalated" if is_think else "tier1_direct",
                    "game_id": game_id,
                    "run_id": run_id,
                    "scenario_id": sc_id,
                    "step_index": step_idx,
                    "think_chars": val_res["think_chars"],
                    "valid_refs": valid_refs,
                    "element_names_by_ref": elem_map,
                    "group_key": f"{run_id}:{sc_id}",
                }
                samples.append(
                    _make_sample(
                        system_prompt=ATOMIC_DOM_SYSTEM_PROMPT,
                        user_text=user_text,
                        assistant_reply=reply,
                        images=[rel_img],
                        meta=meta,
                    )
                )
                is_substantive = (
                    not norm_coord_mode
                    and target_ref != ""
                    and _is_semantic_control_name(eff_label)
                    and eff_label not in _PASS_LABELS
                    and not _is_low_value_toggle_or_inspect(eff_label)
                )
                if is_substantive:
                    seed_info = {
                        "target_ref": target_ref,
                        "target_role": role,
                        "target_name": eff_label or action_obj["op"],
                        "action_obj": action_obj,
                        "rationale": rationale,
                        "thought": thought,
                        "game_id": game_id,
                        "run_id": run_id,
                        "sc_id": sc_id,
                        "step_idx": step_idx,
                        "rel_img": rel_img,
                        "hash": h_before,
                    }
                    audit_seeds.append((seed_info, img_src))
                    if prev_dom_issue is not None:
                        issue_row, issue_kind = prev_dom_issue
                        issue_lbl = str(issue_row.get("_eff_label") or issue_row.get("selectedTargetKey") or "").strip()
                        if eff_label and eff_label != issue_lbl:
                            dom_pivot_pairs.append(
                                (
                                    issue_row,
                                    {**seed_info, "bad_target": issue_lbl or "盯着点"},
                                    img_src,
                                    issue_kind,
                                )
                            )
                        prev_dom_issue = None
    return samples, audit_seeds, dom_pivot_pairs


def _save_zoom_crop(src_img: Path, dst_img: Path, region: Sequence[float]) -> bool:
    if dst_img.is_file():
        return True
    try:
        with Image.open(src_img) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            x1, y1, x2, y2 = (float(v) for v in region)
            box = (
                max(0, min(w - 2, int(round(x1 * w)))),
                max(0, min(h - 2, int(round(y1 * h)))),
                max(2, min(w, int(round(x2 * w)))),
                max(2, min(h, int(round(y2 * h)))),
            )
            if box[2] <= box[0] or box[3] <= box[1]:
                return False
            crop = rgb.crop(box)
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            crop.save(dst_img)
            return True
    except Exception:
        return False


def _extract_reply_op_name(assistant_reply: str) -> str:
    body = _THINK_RE.sub("", str(assistant_reply or "")).strip()
    try:
        rec = json.loads(body)
    except ValueError:
        return "unknown"
    mode = str(rec.get("mode") or "")
    if mode == "act":
        return str((rec.get("action") or {}).get("op") or "act")
    if mode == "run_macro":
        return "run_macro"
    if mode == "tool_call":
        return str(rec.get("capability") or "tool_call")
    return mode or "unknown"


def _emit_macro_pair(
    *,
    system_prompt: str,
    surface: str,
    src_rel: str,
    game_id: str,
    group_key: str,
    step_index: int,
    macro_id: str,
    steps_def: list[dict[str, Any]],
    reg_user: str,
    run_user: str,
    obs_hint: str,
    run_prefix: str,
    idx: int,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    reg_rat = (
        f"Register reusable safe macro '{macro_id}' with stopOnNoVisualChange "
        "and stopOnLargeVisualJump guards."
    )
    reg_th = compress_concise_think(
        "",
        reg_rat,
        obs_hint=obs_hint,
        action_summary=f"memory.register_macro {macro_id}",
    )
    reg_reply = f"<think>{reg_th}</think>\n" + json.dumps(
        {
            "mode": "tool_call",
            "capability": "memory.register_macro",
            "input": {
                "macroId": macro_id,
                "name": macro_id,
                "description": "Guarded reusable sequence with visual stop guards.",
                "steps": steps_def,
                "stopOnNoVisualChange": True,
                "stopOnLargeVisualJump": True,
            },
            "rationale": reg_rat,
        },
        ensure_ascii=False,
    )
    vr = validate_atomic_sft_reply(reg_reply, expect_think=True, strict_json=True)
    if vr["ok"]:
        out.append(
            _make_sample(
                system_prompt=system_prompt,
                user_text=reg_user,
                assistant_reply=reg_reply,
                images=[src_rel],
                meta={
                    "stage": "atomic_v4",
                    "category": "tool_discipline",
                    "subkind": "register_macro",
                    "surface": surface,
                    "tier": "tier2_escalated",
                    "game_id": game_id,
                    "run_id": f"{run_prefix}_reg",
                    "scenario_id": f"{run_prefix}_reg_{idx}",
                    "step_index": step_index,
                    "think_chars": vr["think_chars"],
                    "group_key": group_key,
                },
            )
        )
    run_reply = json.dumps(
        {
            "mode": "run_macro",
            "macroId": macro_id,
            "goalStatus": "in_progress",
            "rationale": f"Execute verified macro {macro_id}.",
            "memoryNotes": [],
        },
        ensure_ascii=False,
    )
    vrun = validate_atomic_sft_reply(run_reply, expect_think=False, strict_json=True)
    if vrun["ok"]:
        out.append(
            _make_sample(
                system_prompt=system_prompt,
                user_text=run_user,
                assistant_reply=run_reply,
                images=[src_rel],
                meta={
                    "stage": "atomic_v4",
                    "category": "tool_discipline",
                    "subkind": "post_tool_run_macro",
                    "surface": surface,
                    "tier": "tier1_direct",
                    "game_id": game_id,
                    "run_id": f"{run_prefix}_run",
                    "scenario_id": f"{run_prefix}_run_{idx}",
                    "step_index": step_index + 1,
                    "think_chars": 0,
                    "group_key": group_key,
                },
            )
        )
    return out


def _build_discipline_curriculum(
    *,
    pixel_samples: Sequence[dict[str, Any]],
    dom_samples: Sequence[dict[str, Any]],
    pivot_pairs: Sequence[tuple[dict[str, Any], dict[str, Any], Path]],
    audit_seeds: Sequence[tuple[dict[str, Any], Path]],
    out_dir: Path,
    dom_pivot_pairs: Sequence[tuple[dict[str, Any], dict[str, Any], Path, str]] = (),
    muvluv_samples: Sequence[dict[str, Any]] = (),
    completed_pixel_scenarios: Sequence[dict[str, Any]] = (),
    dense_dom_elements: bool = False,
    enable_dual_frame: bool = False,
    v4_1_enhancements: bool = False,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build stratified grounded examples for `blocked_pivot`, `decision_audit`, `tool_discipline`, macros, and V4.1 skills."""
    discipline: list[dict[str, Any]] = []

    # 1a. Pixel `blocked_pivot`: zero-diff streak immediately followed by a different non-wait input
    px_pivots = _stratified_pick(
        pivot_pairs,
        70,
        key_fn=lambda pair: (pair[1].get("_run_id", ""), pair[1].get("_scenario_id", "")),
        seed=seed,
    )
    for idx, (prev_row, cur_row, img_src) in enumerate(px_pivots):
        prev_act = str(prev_row.get("actionSummary") or "press_key up")
        cur_act = str(cur_row.get("actionSummary") or "")
        action_obj = parse_action_summary(cur_act, action_op=cur_row.get("actionOp"))
        if action_obj is None or action_obj.get("op") == "wait":
            continue
        sc_name = str(cur_row.get("_scenario_id") or f"sc_{idx}")
        rel_img = f"images/atomic/discipline_pivot/{cur_row['_run_id']}_{sc_name}_{img_src.name}"
        _link_or_copy(img_src, out_dir / rel_img)
        sample_imgs = [rel_img]
        use_dual = False
        prev_img_src = cur_row.get("_prev_img_src")
        if (
            enable_dual_frame
            and isinstance(prev_img_src, Path)
            and prev_img_src.is_file()
            and prev_img_src != img_src
            and idx % 2 == 0
        ):
            prev_rel = f"images/atomic/discipline_pivot/prev_{cur_row['_run_id']}_{sc_name}_{prev_img_src.name}"
            _link_or_copy(prev_img_src, out_dir / prev_rel)
            sample_imgs = [prev_rel, rel_img]
            use_dual = True
        stall_n = max(1, int(cur_row.get("_stall_streak") or 1))
        rationale = (
            str(cur_row.get("rationale") or "").strip()
            or f"Previous {prev_act} stalled x{stall_n} (pixelDiffPrev=0.0000); switch to {cur_act}."
        )
        user_text = _build_pixel_user_prompt(
            step_index=int(cur_row.get("stepIndex") or (idx + 2)),
            goal=str(cur_row.get("_goal") or "Navigate cleanly without repeating blocked moves."),
            hash_str=str(cur_row.get("surfaceHashBefore") or ""),
            pixel_diff_prev=0.0,
            enable_thinking=True,
            escalation_kind="repeated_action_no_progress" if stall_n >= 2 else "unexpected_effect",
            recent_lines=[
                f"s{prev_row.get('stepIndex', 1)}: {prev_act} (uiChanged=false, pixelDiffPrev=0.0000, streak={stall_n})"
            ],
            include_zoom_image=use_dual,
            frame_compare_hint=(
                f"Frame Pair: Image 1 = before {prev_act}, Image 2 = current frame (pixelDiffPrev=0.0000). Compare cleanly and pivot."
                if use_dual
                else ""
            ),
        )
        concise_th = compress_concise_think(
            str(cur_row.get("thought") or ""),
            rationale,
            obs_hint=f"Previous {prev_act} yielded pixelDiffPrev=0.0000 x{stall_n} (blocked/no visual change).",
            strategy_hint=f"Immediately abandon repeated {prev_act} and test distinct alternative {cur_act}.",
            action_summary=cur_act,
        )
        reply = (
            f"<think>{concise_th}</think>\n"
            + json.dumps(
                {
                    "mode": "act",
                    "action": action_obj,
                    "goalStatus": "in_progress",
                    "rationale": rationale,
                    "memoryNotes": [
                        {
                            "key": f"blocked_{prev_act.replace(' ', '_')}",
                            "scope": "navigation",
                            "fact": f"{prev_act} had zero pixel diff x{stall_n}; switched to {cur_act}.",
                            "hidden": False,
                        }
                    ],
                },
                ensure_ascii=False,
            )
        )
        val_res = validate_atomic_sft_reply(reply, expect_think=True, strict_json=True)
        if val_res["ok"]:
            discipline.append(
                _make_sample(
                    system_prompt=ATOMIC_PIXEL_SYSTEM_PROMPT,
                    user_text=user_text,
                    assistant_reply=reply,
                    images=sample_imgs,
                    meta={
                        "stage": "atomic_v4",
                        "category": "blocked_pivot",
                        "subkind": "pixel_blocked_pivot_dual" if use_dual else "pixel_blocked_pivot",
                        "surface": "pixel",
                        "tier": "tier2_escalated",
                        "dual_frame": use_dual,
                        "game_id": str(cur_row.get("_game_id") or "pixel"),
                        "run_id": "curriculum_blocked_pivot",
                        "scenario_id": f"pivot_{idx}",
                        "step_index": int(cur_row.get("stepIndex") or (idx + 2)),
                        "think_chars": val_res["think_chars"],
                        "group_key": f"pivot_px:{cur_row['_run_id']}:{sc_name}:{idx}",
                    },
                )
            )

    # 1b. DOM `blocked_pivot`: no-change or A->B->A toggle bounce followed by substantive board progress
    dom_pivots = _stratified_pick(
        dom_pivot_pairs,
        36,
        key_fn=lambda pair: (pair[1]["run_id"], pair[3]),
        seed=seed + 1,
    )
    for idx, (issue_row, cur_info, _img_src, issue_kind) in enumerate(dom_pivots):
        tref = cur_info["target_ref"]
        tname = cur_info["target_name"]
        bad_target = str(cur_info.get("bad_target") or "盯着点")
        bad_ref = "e18" if tref == "e19" else "e19"
        esc_kind = "oscillation_loop" if issue_kind == "oscillation" else "repeated_action_no_progress"
        user_text, valid_refs, elem_map = _build_dense_dom_prompt_and_refs(
            step_index=cur_info["step_idx"],
            goal="Break out of ineffective toggle/no-change DOM state and advance match objective.",
            hash_str=str(cur_info.get("hash") or "rev-dom-pivot"),
            active_dialog=False,
            target_ref=tref,
            target_role=str(cur_info.get("target_role") or "button"),
            target_name=tname,
            extra_elements=[f'{bad_ref} [button] "{bad_target}" in(main) @880,680'],
            enable_thinking=True,
            ui_changed=(issue_kind == "oscillation"),
            escalation_kind=esc_kind,
            recent_lines=[f"s{issue_row.get('stepIndex', max(1, cur_info['step_idx'] - 1))}: click {bad_target} ({issue_kind})"],
            seed_key=f"pivot_dom:{idx}",
        )
        rat = cur_info["rationale"] or f"Stop bouncing/stalling on '{bad_target}'; commit to {tref} ({tname})."
        th = compress_concise_think(
            "",
            rat,
            obs_hint=f"Previous DOM click '{bad_target}' caused {issue_kind}; active board control {tref} '{tname}' is ready.",
            strategy_hint=f"Break out of {issue_kind} without touching banner chrome e1/e2; select {tref}.",
            action_summary=f"click {tname}",
        )
        reply = f"<think>{th}</think>\n" + json.dumps(
            {
                "mode": "act",
                "action": cur_info["action_obj"],
                "goalStatus": "in_progress",
                "rationale": rat,
                "memoryNotes": [
                    {
                        "key": f"avoid_{bad_target[:24]}",
                        "scope": "strategy",
                        "fact": f"Control '{bad_target}' caused {issue_kind}; switched to {tname}.",
                        "hidden": False,
                    }
                ],
            },
            ensure_ascii=False,
        )
        ref_names = {tref: tname, bad_ref: bad_target}
        val_res = validate_atomic_sft_reply(
            reply,
            valid_refs=valid_refs,
            expect_think=True,
            element_names_by_ref=ref_names,
            strict_json=True,
        )
        if val_res["ok"]:
            discipline.append(
                _make_sample(
                    system_prompt=ATOMIC_DOM_SYSTEM_PROMPT,
                    user_text=user_text,
                    assistant_reply=reply,
                    images=[cur_info["rel_img"]],
                    meta={
                        "stage": "atomic_v4",
                        "category": "blocked_pivot",
                        "subkind": f"dom_{issue_kind}_pivot",
                        "surface": "dom",
                        "tier": "tier2_escalated",
                        "game_id": cur_info["game_id"],
                        "run_id": "curriculum_blocked_pivot_dom",
                        "scenario_id": f"pivot_dom_{idx}",
                        "step_index": cur_info["step_idx"],
                        "think_chars": val_res["think_chars"],
                        "valid_refs": valid_refs,
                        "element_names_by_ref": ref_names,
                        "group_key": f"pivot_dom:{cur_info['run_id']}:{idx}",
                    },
                )
            )

    # 2. `decision_audit`: pixel + DOM + Muv-Luv scenarios covering all 4 diagnostic kinds
    diag_kinds = ("repeated_action_no_progress", "oscillation_loop", "unexpected_effect", "strategic_regression")
    pixel_dirs = ("up", "right", "down", "left")
    px_audit_seeds = _stratified_pick(
        pixel_samples,
        56,
        key_fn=lambda s: (s["sash_meta"]["game_id"], s["sash_meta"]["run_id"], s["sash_meta"]["scenario_id"]),
        seed=seed + 2,
    )
    for idx, ps in enumerate(px_audit_seeds):
        m_act = _THINK_RE.sub("", ps["messages"][-1]["content"]).strip()
        try:
            rec = json.loads(m_act)
        except ValueError:
            continue
        act = rec.get("action") or {}
        if act.get("op") != "press_key":
            continue
        cur_key = str(act.get("key") or "right").lower()
        bad_key = pixel_dirs[(pixel_dirs.index(cur_key) + 1) % 4] if cur_key in pixel_dirs else "up"
        esc_kind = diag_kinds[idx % len(diag_kinds)]
        diag_id = f"diag-px-{idx + 1}"
        hyp_id = f"hyp-{esc_kind}"
        forbidden = [f"press_key:key:{bad_key}", f"target:key:{bad_key}"]
        diag_block = "\n".join(
            [
                "OPEN DIAGNOSTIC ASSESSMENT:",
                f"- diagnosisId: {diag_id}",
                f"- hypothesisId: {hyp_id}",
                f"- diagnosticKind: {esc_kind}",
                f"- summary: {esc_kind} detected around press_key {bad_key}; no objective progress.",
                f"- failedApproachSignatures: {', '.join(forbidden)}",
                f"- correctionRequirements: Include valid decisionAudit with changedApproach=true and avoid {bad_key}.",
            ]
        )
        user_text = _build_pixel_user_prompt(
            step_index=int(ps["sash_meta"].get("step_index") or 5),
            goal="Navigate out of diagnosed stall/oscillation and complete stage objective.",
            hash_str="px-diag",
            pixel_diff_prev=0.0 if esc_kind != "oscillation_loop" else 0.015,
            enable_thinking=True,
            escalation_kind=esc_kind,
            recent_lines=[f"s4: press_key {bad_key} ({esc_kind})"],
            diag_block=diag_block,
        )
        rationale = f"Acknowledge {diag_id} ({esc_kind}): stop repeating {bad_key} and pivot cleanly to press_key {cur_key}."
        concise_th = compress_concise_think(
            "",
            rationale,
            obs_hint=f"Open diagnosis {diag_id} ({esc_kind}) blocks failed signature {forbidden[0]}.",
            strategy_hint=f"Switching to non-forbidden key '{cur_key}' with complete decisionAudit.",
            action_summary=f"press_key {cur_key}",
        )
        reply = (
            f"<think>{concise_th}</think>\n"
            + json.dumps(
                {
                    "mode": "act",
                    "action": act,
                    "goalStatus": "in_progress",
                    "rationale": rationale,
                    "memoryNotes": [],
                    "decisionAudit": {
                        "diagnosisId": diag_id,
                        "acknowledgedHypothesisId": hyp_id,
                        "changedApproach": True,
                        "correctionSummary": f"Resolve {esc_kind}: abandon {bad_key} and switch to {cur_key}.",
                        "verificationPlan": ["Confirm pixelDiffPrev >= 0.005 and landmark change after step."],
                    },
                },
                ensure_ascii=False,
            )
        )
        val_res = validate_atomic_sft_reply(
            reply,
            expect_think=True,
            require_audit=True,
            forbidden_signatures=forbidden,
            strict_json=True,
        )
        if val_res["ok"]:
            discipline.append(
                _make_sample(
                    system_prompt=ATOMIC_PIXEL_SYSTEM_PROMPT,
                    user_text=user_text,
                    assistant_reply=reply,
                    images=[ps["images"][-1]],
                    meta={
                        "stage": "atomic_v4",
                        "category": "decision_audit",
                        "subkind": f"audit_px_{esc_kind}",
                        "surface": "pixel",
                        "tier": "tier2_escalated",
                        "game_id": ps["sash_meta"]["game_id"],
                        "run_id": "curriculum_audit_pixel",
                        "scenario_id": f"audit_px_{idx}",
                        "step_index": int(ps["sash_meta"].get("step_index") or 5),
                        "think_chars": val_res["think_chars"],
                        "require_audit": True,
                        "forbidden_signatures": forbidden,
                        "group_key": f"audit_px:{ps['sash_meta']['run_id']}:{idx}",
                    },
                )
            )

    dom_audit_seeds = _stratified_pick(
        audit_seeds,
        56,
        key_fn=lambda seed_pair: seed_pair[0]["run_id"],
        seed=seed + 3,
    )
    for idx, (seed_info, _img_src) in enumerate(dom_audit_seeds):
        esc_kind = diag_kinds[idx % len(diag_kinds)]
        diag_id = f"diag-dom-{idx + 1}"
        hyp_id = f"hyp-{esc_kind}"
        tref = seed_info["target_ref"]
        tname = seed_info["target_name"]
        if esc_kind == "oscillation_loop":
            bad_target = "盯着点" if tname != "盯着点" else "点此取消"
        elif esc_kind == "strategic_regression":
            bad_target = "让过" if tname != "让过" else "查看细节"
        else:
            bad_target = "取消选目标" if tname != "取消选目标" else "让过"
        bad_ref = "e18" if tref == "e19" else "e19"
        forbidden = [f"click:{bad_target}", f"target:{bad_target}"]
        diag_block = "\n".join(
            [
                "OPEN DIAGNOSTIC ASSESSMENT:",
                f"- diagnosisId: {diag_id}",
                f"- hypothesisId: {hyp_id}",
                f"- diagnosticKind: {esc_kind}",
                f"- summary: {esc_kind} caused by passive/bouncing '{bad_target}'.",
                f"- failedApproachSignatures: {', '.join(forbidden)}",
                "- correctionRequirements: Include valid decisionAudit and choose an active board action (never site chrome).",
            ]
        )
        user_text, valid_refs, elem_map = _build_dense_dom_prompt_and_refs(
            step_index=seed_info["step_idx"],
            goal="Advance 1v1 match cleanly without passive passes, toggles, or banner links.",
            hash_str=str(seed_info.get("hash") or "rev-diag"),
            active_dialog=False,
            target_ref=tref,
            target_role=str(seed_info.get("target_role") or "button"),
            target_name=tname,
            extra_elements=[f'{bad_ref} [button] "{bad_target}" in(main) @880,680'],
            enable_thinking=True,
            ui_changed=(esc_kind in ("oscillation_loop", "strategic_regression")),
            escalation_kind=esc_kind,
            recent_lines=[f"s{max(1, seed_info['step_idx'] - 1)}: click {bad_target} ({esc_kind})"],
            diag_block=diag_block,
            seed_key=f"audit_dom:{idx}",
        )
        rationale = seed_info["rationale"] or f"Switch from diagnosed '{bad_target}' to valid control {tref} ({tname})."
        concise_th = compress_concise_think(
            "",
            rationale,
            obs_hint=f"Open diagnosis {diag_id} ({esc_kind}) forbids '{bad_target}'; site chrome e1/e2 ignored.",
            strategy_hint=f"Commit to board control {tref} '{tname}' and attach compliant decisionAudit.",
            action_summary=f"click {tname}",
        )
        reply = (
            f"<think>{concise_th}</think>\n"
            + json.dumps(
                {
                    "mode": "act",
                    "action": seed_info["action_obj"],
                    "goalStatus": "in_progress",
                    "rationale": rationale,
                    "memoryNotes": [],
                    "decisionAudit": {
                        "diagnosisId": diag_id,
                        "acknowledgedHypothesisId": hyp_id,
                        "changedApproach": True,
                        "correctionSummary": f"Resolve {esc_kind}: click {tname} ({tref}) instead of '{bad_target}'.",
                        "verificationPlan": ["Confirm DOM surfaceHashAfter updates and match progress advances."],
                    },
                },
                ensure_ascii=False,
            )
        )
        ref_names = {tref: tname, bad_ref: bad_target}
        val_res = validate_atomic_sft_reply(
            reply,
            valid_refs=valid_refs,
            expect_think=True,
            require_audit=True,
            forbidden_signatures=forbidden,
            element_names_by_ref=ref_names,
            strict_json=True,
        )
        if val_res["ok"]:
            discipline.append(
                _make_sample(
                    system_prompt=ATOMIC_DOM_SYSTEM_PROMPT,
                    user_text=user_text,
                    assistant_reply=reply,
                    images=[seed_info["rel_img"]],
                    meta={
                        "stage": "atomic_v4",
                        "category": "decision_audit",
                        "subkind": f"audit_dom_{esc_kind}",
                        "surface": "dom",
                        "tier": "tier2_escalated",
                        "game_id": seed_info["game_id"],
                        "run_id": "curriculum_audit_dom",
                        "scenario_id": f"audit_dom_{idx}",
                        "step_index": seed_info["step_idx"],
                        "think_chars": val_res["think_chars"],
                        "require_audit": True,
                        "forbidden_signatures": forbidden,
                        "valid_refs": valid_refs,
                        "element_names_by_ref": ref_names,
                        "group_key": f"audit_dom:{seed_info['run_id']}:{idx}",
                    },
                )
            )

    mv_audit_seeds = _stratified_pick(
        [m for m in muvluv_samples if m.get("sash_meta", {}).get("scenario_id") != "captcha"],
        20,
        key_fn=lambda m: str((m.get("sash_meta") or {}).get("scenario_id") or ""),
        seed=seed + 5,
    )
    for idx, ms in enumerate(mv_audit_seeds):
        m_act = _THINK_RE.sub("", ms["messages"][-1]["content"]).strip()
        try:
            rec = json.loads(m_act)
        except ValueError:
            continue
        act = rec.get("action") or {}
        if act.get("op") not in ("click", "drag"):
            continue
        bad_xy = "880,120" if (act.get("x") == 120 and act.get("y") == 120) else "120,120"
        diag_id = f"diag-mv-{idx + 1}"
        hyp_id = "hyp-stale-coord"
        forbidden = [f"click:{bad_xy}", f"target:{bad_xy}"]
        diag_block = "\n".join(
            [
                "OPEN DIAGNOSTIC ASSESSMENT:",
                f"- diagnosisId: {diag_id}",
                f"- hypothesisId: {hyp_id}",
                f"- summary: Clicking ({bad_xy}) left canvas unchanged.",
                f"- failedApproachSignatures: {', '.join(forbidden)}",
                "- correctionRequirements: Include valid decisionAudit and target the real UI control on screen.",
            ]
        )
        st = int(ms["sash_meta"].get("step_index") or 4)
        sc_id = str(ms["sash_meta"].get("scenario_id") or "stage")
        user_text = (
            f"<image>\n\nGoal: Play Muv-Luv Girls Garden X cleanly through stage={sc_id} toward objective.\n\n"
            f"Step {st} | mode=pixel | hash=mv-diag-{idx} | viewport=1280x720 | activeDialog=false | hasCanvas=true\n\n"
            f"{diag_block}\n\n"
            f"Surface Diff Since Previous Step:\nchanged=false | pixelDiffPrev=0.0000\n\n"
            "Thinking Mode: ENABLED (Tier 2 deliberation). Reason concisely in <=3 bullets inside <think>...</think> (180..750 chars), then output strict JSON."
        )
        rat = str(rec.get("rationale") or f"Stop hitting empty coord ({bad_xy}); target active control.")
        th = compress_concise_think(
            "",
            rat,
            obs_hint=f"Open diagnosis {diag_id} blocks stale click ({bad_xy}) on stage={sc_id}.",
            strategy_hint="Re-ground target on 1280x720 canvas UI and emit compliant decisionAudit.",
            action_summary=str(act),
        )
        reply = f"<think>{th}</think>\n" + json.dumps(
            {
                "mode": "act",
                "action": act,
                "goalStatus": "in_progress",
                "rationale": rat,
                "memoryNotes": [],
                "decisionAudit": {
                    "diagnosisId": diag_id,
                    "acknowledgedHypothesisId": hyp_id,
                    "changedApproach": True,
                    "correctionSummary": f"Abandon stale ({bad_xy}) and commit grounded canvas action.",
                    "verificationPlan": ["Confirm canvas frame diff >= 0.01 after input."],
                },
            },
            ensure_ascii=False,
        )
        vr = validate_atomic_sft_reply(
            reply,
            expect_think=True,
            require_audit=True,
            forbidden_signatures=forbidden,
            strict_json=True,
        )
        if vr["ok"]:
            discipline.append(
                _make_sample(
                    system_prompt=ATOMIC_DOM_SYSTEM_PROMPT,
                    user_text=user_text,
                    assistant_reply=reply,
                    images=list(ms["images"]),
                    meta={
                        "stage": "atomic_v4",
                        "category": "decision_audit",
                        "subkind": "audit_pc_canvas",
                        "surface": "pixel_pc",
                        "tier": "tier2_escalated",
                        "game_id": ms["sash_meta"]["game_id"],
                        "run_id": "curriculum_audit_pc",
                        "scenario_id": f"audit_pc_{idx}",
                        "step_index": st,
                        "think_chars": vr["think_chars"],
                        "require_audit": True,
                        "forbidden_signatures": forbidden,
                        "group_key": f"audit_pc:{ms['sash_meta']['run_id']}:{idx}",
                    },
                )
            )

    # 3a. Pixel `tool_discipline`: cropped ui.screenshot / ui.ocr -> immediate act
    regions = ([0.35, 0.25, 0.65, 0.60], [0.10, 0.55, 0.90, 0.98], [0.30, 0.30, 0.70, 0.75])
    px_tool_seeds = _stratified_pick(
        pixel_samples,
        36,
        key_fn=lambda s: (s["sash_meta"]["game_id"], s["sash_meta"]["run_id"], s["sash_meta"]["scenario_id"]),
        seed=seed + 11,
    )
    for idx, ps in enumerate(px_tool_seeds):
        m_act = _THINK_RE.sub("", ps["messages"][-1]["content"]).strip()
        try:
            rec = json.loads(m_act)
        except ValueError:
            continue
        act = rec.get("action") or {}
        if not act:
            continue
        src_rel = ps["images"][-1]
        src_abs = out_dir / src_rel
        reg = regions[idx % len(regions)]
        crop_rel = f"images/atomic/discipline_zoom/zoom_{idx}_{ps['sash_meta']['run_id']}_{Path(src_rel).name}"
        has_crop = _save_zoom_crop(src_abs, out_dir / crop_rel, reg)

        use_ocr = (idx % 3 == 1)
        t1_cap = "ui.ocr" if use_ocr else "ui.screenshot"
        t1_input: dict[str, Any] = {"region": reg} if use_ocr else {"label": "zoom_inspect", "region": reg}
        t1_user = _build_pixel_user_prompt(
            step_index=int(ps["sash_meta"].get("step_index") or 3),
            goal="Inspect unclear tile or dialogue text cleanly, then act immediately.",
            hash_str="px-t1",
            pixel_diff_prev=0.01,
            enable_thinking=True,
            escalation_kind="initial_orientation",
            recent_lines=["s1: orientation needed for small text/sprite detail"],
        )
        t1_rat = f"Call {t1_cap} on normalized region {reg} to inspect fine detail before choosing next input."
        t1_th = compress_concise_think(
            "",
            t1_rat,
            obs_hint="Small text or adjacent sprite boundary is ambiguous at full-frame scale.",
            strategy_hint=f"Issue a single targeted {t1_cap} tool call with region={reg}.",
            action_summary=f"tool_call {t1_cap}",
        )
        t1_reply = f"<think>{t1_th}</think>\n" + json.dumps(
            {"mode": "tool_call", "capability": t1_cap, "input": t1_input, "rationale": t1_rat},
            ensure_ascii=False,
        )
        v1 = validate_atomic_sft_reply(t1_reply, expect_think=True, strict_json=True)
        if v1["ok"]:
            discipline.append(
                _make_sample(
                    system_prompt=ATOMIC_PIXEL_SYSTEM_PROMPT,
                    user_text=t1_user,
                    assistant_reply=t1_reply,
                    images=[src_rel],
                    meta={
                        "stage": "atomic_v4",
                        "category": "tool_discipline",
                        "subkind": "tool_call_scoped",
                        "surface": "pixel",
                        "tier": "tier2_escalated",
                        "game_id": ps["sash_meta"]["game_id"],
                        "run_id": "curriculum_tool_t1",
                        "scenario_id": f"tool_t1_{idx}",
                        "step_index": int(ps["sash_meta"].get("step_index") or 3),
                        "think_chars": v1["think_chars"],
                        "group_key": f"tool_px_t1:{idx}",
                    },
                )
            )

        if has_crop:
            scratch = (
                [f"Tool [ui.ocr] => ok: detected interactive prompt text in region {reg}"]
                if use_ocr
                else [f"Tool [ui.screenshot] => ok: captured zoomed crop ({reg}); zoomed image attached below."]
            )
            t2_user = _build_pixel_user_prompt(
                step_index=int(ps["sash_meta"].get("step_index") or 3),
                goal="Act immediately using the attached Tool Scratchpad receipt without calling ui.screenshot again.",
                hash_str="px-t2",
                pixel_diff_prev=0.01,
                enable_thinking=True,
                escalation_kind="initial_orientation",
                recent_lines=[],
                scratchpad=scratch,
                include_zoom_image=(not use_ocr),
            )
            t2_rat = str(rec.get("rationale") or "Zoom/OCR receipt already clarifies target; commit atomic action now.")
            t2_th = compress_concise_think(
                "",
                t2_rat,
                obs_hint=f"Tool Scratchpad already delivered {t1_cap} receipt for {reg}.",
                strategy_hint="Never repeat ui.screenshot in the same turn; emit mode='act' immediately.",
                action_summary=str(act),
            )
            t2_reply = f"<think>{t2_th}</think>\n" + json.dumps(
                {
                    "mode": "act",
                    "action": act,
                    "goalStatus": "in_progress",
                    "rationale": t2_rat,
                    "memoryNotes": [],
                },
                ensure_ascii=False,
            )
            v2 = validate_atomic_sft_reply(t2_reply, expect_think=True, strict_json=True)
            if v2["ok"]:
                t2_imgs = [src_rel] if use_ocr else [src_rel, crop_rel]
                discipline.append(
                    _make_sample(
                        system_prompt=ATOMIC_PIXEL_SYSTEM_PROMPT,
                        user_text=t2_user,
                        assistant_reply=t2_reply,
                        images=t2_imgs,
                        meta={
                            "stage": "atomic_v4",
                            "category": "tool_discipline",
                            "subkind": "post_tool_immediate_act",
                            "surface": "pixel",
                            "tier": "tier2_escalated",
                            "game_id": ps["sash_meta"]["game_id"],
                            "run_id": "curriculum_tool_t2",
                            "scenario_id": f"tool_t2_{idx}",
                            "step_index": int(ps["sash_meta"].get("step_index") or 3),
                            "think_chars": v2["think_chars"],
                            "group_key": f"tool_px_t2:{idx}",
                        },
                    )
                )

    # 3b. Pixel memory tool discipline (`memory.locate_frame` / `memory.record_rule` -> immediate act)
    mem_seeds = _stratified_pick(
        pixel_samples,
        12,
        key_fn=lambda s: (s["sash_meta"]["run_id"], s["sash_meta"]["scenario_id"]),
        seed=seed + 23,
    )
    for idx, ps in enumerate(mem_seeds):
        m_act = _THINK_RE.sub("", ps["messages"][-1]["content"]).strip()
        try:
            rec = json.loads(m_act)
        except ValueError:
            continue
        act = rec.get("action") or {}
        if not act:
            continue
        src_rel = ps["images"][-1]
        sc_id = str(ps["sash_meta"].get("scenario_id") or "scene")
        cap = "memory.locate_frame" if idx % 2 == 0 else "memory.record_rule"
        inp = (
            {"reason": f"Locate {sc_id} landmark and exit passability hints."}
            if cap == "memory.locate_frame"
            else {"key": f"corridor_{sc_id}", "rule": "Prefer clear path tiles away from blocked edges."}
        )
        m1_user = _build_pixel_user_prompt(
            step_index=int(ps["sash_meta"].get("step_index") or 4),
            goal="Query/update place memory when orientation is uncertain, then act next turn.",
            hash_str="px-mem",
            pixel_diff_prev=0.01,
            enable_thinking=True,
            escalation_kind="initial_orientation",
            recent_lines=["s2: entered unfamiliar room / junction"],
        )
        m1_rat = f"Invoke {cap} to ground/persist landmark state for {sc_id}."
        m1_th = compress_concise_think("", m1_rat, obs_hint=f"At {sc_id} junction.", action_summary=f"tool_call {cap}")
        m1_reply = f"<think>{m1_th}</think>\n" + json.dumps(
            {"mode": "tool_call", "capability": cap, "input": inp, "rationale": m1_rat},
            ensure_ascii=False,
        )
        vm1 = validate_atomic_sft_reply(m1_reply, expect_think=True, strict_json=True)
        if vm1["ok"]:
            discipline.append(
                _make_sample(
                    system_prompt=ATOMIC_PIXEL_SYSTEM_PROMPT,
                    user_text=m1_user,
                    assistant_reply=m1_reply,
                    images=[src_rel],
                    meta={
                        "stage": "atomic_v4",
                        "category": "tool_discipline",
                        "subkind": "tool_call_memory",
                        "surface": "pixel",
                        "tier": "tier2_escalated",
                        "game_id": ps["sash_meta"]["game_id"],
                        "run_id": "curriculum_tool_memory",
                        "scenario_id": f"mem_t1_{idx}",
                        "step_index": int(ps["sash_meta"].get("step_index") or 4),
                        "think_chars": vm1["think_chars"],
                        "group_key": f"tool_mem:{idx}",
                    },
                )
            )
        m2_user = _build_pixel_user_prompt(
            step_index=int(ps["sash_meta"].get("step_index") or 4),
            goal="Act immediately using the memory receipt without calling another tool.",
            hash_str="px-mem-act",
            pixel_diff_prev=0.01,
            enable_thinking=True,
            escalation_kind="initial_orientation",
            scratchpad=[f"Tool [{cap}] => ok: landmark {sc_id} confirmed"],
        )
        m2_rat = str(rec.get("rationale") or "Memory receipt confirms path; execute atomic input.")
        m2_th = compress_concise_think("", m2_rat, obs_hint=f"Tool Scratchpad returned {cap} ok.", action_summary=str(act))
        m2_reply = f"<think>{m2_th}</think>\n" + json.dumps(
            {"mode": "act", "action": act, "goalStatus": "in_progress", "rationale": m2_rat, "memoryNotes": []},
            ensure_ascii=False,
        )
        vm2 = validate_atomic_sft_reply(m2_reply, expect_think=True, strict_json=True)
        if vm2["ok"]:
            discipline.append(
                _make_sample(
                    system_prompt=ATOMIC_PIXEL_SYSTEM_PROMPT,
                    user_text=m2_user,
                    assistant_reply=m2_reply,
                    images=[src_rel],
                    meta={
                        "stage": "atomic_v4",
                        "category": "tool_discipline",
                        "subkind": "post_tool_immediate_act",
                        "surface": "pixel",
                        "tier": "tier2_escalated",
                        "game_id": ps["sash_meta"]["game_id"],
                        "run_id": "curriculum_tool_memory",
                        "scenario_id": f"mem_t2_{idx}",
                        "step_index": int(ps["sash_meta"].get("step_index") or 4),
                        "think_chars": vm2["think_chars"],
                        "group_key": f"tool_mem:{idx}",
                    },
                )
            )

    # 3c. Pixel Macro Lifecycle (`memory.register_macro` + `run_macro`)
    px_macro_specs = (
        ("advance_dialogue_chain", [{"op": "press_key", "key": "a"}, {"op": "press_key", "key": "a"}]),
        ("clear_corridor_up", [{"op": "press_key", "key": "up", "repeat": 2}, {"op": "press_key", "key": "up"}]),
        ("clear_corridor_right", [{"op": "press_key", "key": "right", "repeat": 2}, {"op": "press_key", "key": "right"}]),
        ("confirm_menu_selection", [{"op": "press_key", "key": "down"}, {"op": "press_key", "key": "a"}]),
    )
    px_macro_seeds = _stratified_pick(
        pixel_samples,
        18,
        key_fn=lambda s: (s["sash_meta"]["run_id"], s["sash_meta"]["scenario_id"]),
        seed=seed + 31,
    )
    for idx, ps in enumerate(px_macro_seeds):
        macro_id, steps_def = px_macro_specs[idx % len(px_macro_specs)]
        src_rel = ps["images"][-1]
        reg_user = _build_pixel_user_prompt(
            step_index=7 + idx,
            goal="Save a safe multi-step macro for repeating obstruction-free dialogue/corridor actions.",
            hash_str="px-macro",
            pixel_diff_prev=0.04,
            enable_thinking=True,
            escalation_kind="initial_orientation",
            recent_lines=["s5: repeated unobstructed step (changed=true)", "s6: repeated unobstructed step (changed=true)"],
        )
        run_user = _build_pixel_user_prompt(
            step_index=8 + idx,
            goal="Execute the already-registered safe macro.",
            hash_str="px-run-macro",
            pixel_diff_prev=0.03,
            enable_thinking=False,
            recent_lines=[f"Registered macro [{macro_id}] available in memory."],
            scratchpad=[f"Tool [memory.register_macro] => verified: {macro_id}"],
        )
        discipline.extend(
            _emit_macro_pair(
                system_prompt=ATOMIC_PIXEL_SYSTEM_PROMPT,
                surface="pixel",
                src_rel=src_rel,
                game_id=ps["sash_meta"]["game_id"],
                group_key=f"macro_px:{idx}",
                step_index=7 + idx,
                macro_id=macro_id,
                steps_def=steps_def,
                reg_user=reg_user,
                run_user=run_user,
                obs_hint="Repeated obstacle-free pixel pattern confirmed.",
                run_prefix="curriculum_macro_px",
                idx=idx,
            )
        )

    # 3d. DOM `tool_discipline` (`ui.ocr` / cropped `ui.screenshot` -> immediate act) + DOM Macro Lifecycle
    if dom_samples:
        dom_tool_seeds = _stratified_pick(
            dom_samples,
            24,
            key_fn=lambda s: (s["sash_meta"]["game_id"], s["sash_meta"]["run_id"]),
            seed=seed + 37,
        )
        for idx, ds in enumerate(dom_tool_seeds):
            m_act = _THINK_RE.sub("", ds["messages"][-1]["content"]).strip()
            try:
                rec = json.loads(m_act)
            except ValueError:
                continue
            act = rec.get("action") or {}
            ref_id = str(act.get("ref") or "").strip()
            effective_ref = ref_id or "e12"
            ds_elem_map = ds["sash_meta"].get("element_names_by_ref") or {}
            tname = str(ds_elem_map.get(effective_ref) or effective_ref)
            if ref_id and not _is_semantic_control_name(tname):
                continue

            # Turn-1 DOM ui.ocr / cropped ui.screenshot
            dom_cap = "ui.ocr" if idx % 2 == 0 else "ui.screenshot"
            dom_reg = [0.15, 0.20, 0.85, 0.82]
            dom_inp: dict[str, Any] = {"region": dom_reg} if dom_cap == "ui.ocr" else {"label": "board_zoom", "region": dom_reg}
            d1_user, _, _ = _build_dense_dom_prompt_and_refs(
                step_index=int(ds["sash_meta"].get("step_index") or 4),
                goal="Inspect detailed card text/region cleanly before committing next DOM action.",
                hash_str="rev-tool-t1",
                active_dialog=False,
                target_ref=effective_ref,
                target_role="button",
                target_name=tname,
                extra_elements=[],
                enable_thinking=True,
                ui_changed=True,
                escalation_kind="high_branching_decision",
                seed_key=f"tool_dom_t1:{idx}",
            )
            d1_rat = f"Call {dom_cap} on board region {dom_reg} to verify state before choosing action."
            d1_th = compress_concise_think("", d1_rat, obs_hint="Board card stats need close inspection.", action_summary=f"tool_call {dom_cap}")
            d1_reply = f"<think>{d1_th}</think>\n" + json.dumps(
                {"mode": "tool_call", "capability": dom_cap, "input": dom_inp, "rationale": d1_rat},
                ensure_ascii=False,
            )
            vd1 = validate_atomic_sft_reply(d1_reply, expect_think=True, strict_json=True)
            if vd1["ok"]:
                discipline.append(
                    _make_sample(
                        system_prompt=ATOMIC_DOM_SYSTEM_PROMPT,
                        user_text=d1_user,
                        assistant_reply=d1_reply,
                        images=list(ds["images"]),
                        meta={
                            "stage": "atomic_v4",
                            "category": "tool_discipline",
                            "subkind": "tool_call_scoped",
                            "surface": "dom",
                            "tier": "tier2_escalated",
                            "game_id": ds["sash_meta"]["game_id"],
                            "run_id": "curriculum_tool_dom_t1",
                            "scenario_id": f"tool_dom_t1_{idx}",
                            "step_index": int(ds["sash_meta"].get("step_index") or 4),
                            "think_chars": vd1["think_chars"],
                            "group_key": f"tool_dom_t1:{idx}",
                        },
                    )
                )

            # Turn-2 immediate act after Tool Scratchpad receipt
            dom_t2_user, d2_refs, d2_map = _build_dense_dom_prompt_and_refs(
                step_index=int(ds["sash_meta"].get("step_index") or 4),
                goal="Commit UI input immediately after inspecting Tool Scratchpad receipt without calling ui.screenshot again.",
                hash_str="rev-tool-t2",
                active_dialog=False,
                target_ref=effective_ref,
                target_role="button",
                target_name=tname,
                extra_elements=[],
                enable_thinking=True,
                ui_changed=True,
                escalation_kind="high_branching_decision",
                scratchpad=[f"Tool [{dom_cap}] => ok: confirmed target details for {tname} ({effective_ref})."],
                seed_key=f"tool_dom_t2:{idx}",
            )
            valid_refs = d2_refs if ref_id else None
            elem_map = {effective_ref: tname} if ref_id else None
            rat = str(rec.get("rationale") or f"Receipt confirms {effective_ref}; commit action now.")
            th = compress_concise_think(
                "",
                rat,
                obs_hint=f"Tool Scratchpad already verified {effective_ref} via {dom_cap}.",
                strategy_hint="Never repeat ui.screenshot after receipt; emit mode='act' immediately.",
                action_summary=f"act {effective_ref}",
            )
            dom_t2_reply = f"<think>{th}</think>\n" + json.dumps(
                {"mode": "act", "action": act, "goalStatus": "in_progress", "rationale": rat, "memoryNotes": []},
                ensure_ascii=False,
            )
            vd2 = validate_atomic_sft_reply(
                dom_t2_reply,
                valid_refs=valid_refs,
                expect_think=True,
                element_names_by_ref=elem_map,
                strict_json=True,
            )
            if vd2["ok"]:
                discipline.append(
                    _make_sample(
                        system_prompt=ATOMIC_DOM_SYSTEM_PROMPT,
                        user_text=dom_t2_user,
                        assistant_reply=dom_t2_reply,
                        images=list(ds["images"]),
                        meta={
                            "stage": "atomic_v4",
                            "category": "tool_discipline",
                            "subkind": "post_tool_immediate_act",
                            "surface": "dom",
                            "tier": "tier2_escalated",
                            "game_id": ds["sash_meta"]["game_id"],
                            "run_id": "curriculum_tool_dom_t2",
                            "scenario_id": f"tool_dom_{idx}",
                            "step_index": int(ds["sash_meta"].get("step_index") or 4),
                            "think_chars": vd2["think_chars"],
                            "valid_refs": valid_refs,
                            "element_names_by_ref": elem_map,
                            "group_key": f"tool_dom_t2:{idx}",
                        },
                    )
                )

        # DOM Macro Lifecycle (`memory.register_macro` + `run_macro`) — semantic controls & press_key only
        macro_eligible_dom: list[dict[str, Any]] = []
        for ds in dom_samples:
            m_act = _THINK_RE.sub("", ds["messages"][-1]["content"]).strip()
            try:
                rec = json.loads(m_act)
            except ValueError:
                continue
            act = rec.get("action") or {}
            if act.get("op") == "press_key":
                macro_eligible_dom.append(ds)
                continue
            ref_id = str(act.get("ref") or "").strip()
            lbl = str((ds["sash_meta"].get("element_names_by_ref") or {}).get(ref_id) or "")
            if ref_id and lbl and _is_semantic_control_name(lbl):
                macro_eligible_dom.append(ds)

        dom_macro_seeds = _stratified_pick(
            macro_eligible_dom,
            14,
            key_fn=lambda s: (s["sash_meta"]["game_id"], s["sash_meta"]["run_id"]),
            seed=seed + 43,
        )
        for idx, ds in enumerate(dom_macro_seeds):
            m_act = _THINK_RE.sub("", ds["messages"][-1]["content"]).strip()
            try:
                rec = json.loads(m_act)
            except ValueError:
                continue
            act = rec.get("action") or {}
            ref_id = str(act.get("ref") or "").strip()
            ds_elem_map = ds["sash_meta"].get("element_names_by_ref") or {}
            tname = str(ds_elem_map.get(ref_id) or "dispatch_card")
            if act.get("op") != "press_key" and not _is_semantic_control_name(tname):
                continue
            if act.get("op") == "press_key":
                macro_id = f"tile_sweep_{idx % 3}"
                steps_def = [
                    {"op": "press_key", "key": str(act.get("key") or "ArrowLeft")},
                    {"op": "press_key", "key": "ArrowDown"},
                ]
                elem_line_ref = "e12"
            else:
                slug = re.sub(r"[^a-z0-9]+", "_", tname.lower()).strip("_")[:14]
                if not slug or slug.isdigit():
                    slug = f"board_{idx}"
                macro_id = f"dom_chain_{slug}_{idx % 4}"
                steps_def = [
                    {"op": "click", "nameIncludes": tname[:20]},
                    {"op": "click", "nameIncludes": "让过"},
                ]
                elem_line_ref = ref_id or "e12"

            reg_user, _, _ = _build_dense_dom_prompt_and_refs(
                step_index=int(ds["sash_meta"].get("step_index") or 6),
                goal="Register a guarded reusable DOM workflow macro from repeated stable sequence.",
                hash_str="rev-macro-reg",
                active_dialog=False,
                target_ref=elem_line_ref,
                target_role="button",
                target_name=tname,
                extra_elements=[],
                enable_thinking=True,
                ui_changed=True,
                escalation_kind="high_branching_decision",
                recent_lines=[f"s4: {tname} -> 让过 (stable transition observed)"],
                seed_key=f"macro_dom_reg:{idx}",
            )
            run_user, _, _ = _build_dense_dom_prompt_and_refs(
                step_index=int(ds["sash_meta"].get("step_index") or 6) + 1,
                goal="Execute the verified DOM macro cleanly.",
                hash_str="rev-macro-run",
                active_dialog=False,
                target_ref=elem_line_ref,
                target_role="button",
                target_name=tname,
                extra_elements=[],
                enable_thinking=False,
                ui_changed=True,
                scratchpad=[f"Tool [memory.register_macro] => verified: {macro_id}"],
                seed_key=f"macro_dom_run:{idx}",
            )
            discipline.extend(
                _emit_macro_pair(
                    system_prompt=ATOMIC_DOM_SYSTEM_PROMPT,
                    surface="dom",
                    src_rel=ds["images"][0],
                    game_id=ds["sash_meta"]["game_id"],
                    group_key=f"macro_dom:{idx}",
                    step_index=int(ds["sash_meta"].get("step_index") or 6),
                    macro_id=macro_id,
                    steps_def=steps_def,
                    reg_user=reg_user,
                    run_user=run_user,
                    obs_hint="Repeated DOM workflow sequence verified.",
                    run_prefix="curriculum_macro_dom",
                    idx=idx,
                )
            )

    if v4_1_enhancements:
        discipline.extend(
            _build_v4_1_extra_samples(
                pixel_samples=pixel_samples,
                dom_samples=dom_samples,
                completed_pixel_scenarios=completed_pixel_scenarios,
                out_dir=out_dir,
                dense_dom_elements=dense_dom_elements,
                seed=seed,
            )
        )

    return discipline


def _build_v4_1_extra_samples(
    *,
    pixel_samples: Sequence[dict[str, Any]],
    dom_samples: Sequence[dict[str, Any]],
    completed_pixel_scenarios: Sequence[dict[str, Any]],
    out_dir: Path,
    dense_dom_elements: bool,
    seed: int,
) -> list[dict[str, Any]]:
    """Build genuinely grounded V4.1 `goal_achieved` samples strictly from verified completed scenarios (zero mid-game fabrication)."""
    del pixel_samples, dom_samples, dense_dom_elements, seed
    extras: list[dict[str, Any]] = []

    px_goal_items: list[dict[str, Any]] = []
    for idx, comp in enumerate(completed_pixel_scenarios[:18]):
        img_p = Path(comp["img_path"])
        if not img_p.is_file():
            continue
        rel_img = f"images/atomic/v4_1_goal/px_{comp['run_id']}_{comp['scenario_id']}_{idx}_{img_p.name}"
        _link_or_copy(img_p, out_dir / rel_img)
        px_goal_items.append(
            {
                "game_id": str(comp.get("game_id") or "pixel"),
                "goal": str(comp.get("goal") or "Scenario"),
                "step_index": max(4, int(comp.get("steps") or 8)),
                "rel_img": rel_img,
                "scenario_id": str(comp.get("scenario_id") or f"goal_{idx}"),
            }
        )

    for idx, item in enumerate(px_goal_items):
        is_think = idx % 2 == 1
        act = {"op": "press_key", "key": "a"} if idx % 3 != 0 else {"op": "wait", "ms": 600}
        rat = f"Scenario objective '{item['scenario_id']}' reached verified completion; mark goalStatus='achieved'."
        u_txt = _build_pixel_user_prompt(
            step_index=item["step_index"],
            goal=item["goal"],
            hash_str=f"px-goal-{idx}",
            pixel_diff_prev=0.045,
            enable_thinking=is_think,
            escalation_kind="initial_orientation" if is_think else None,
            recent_lines=[f"s{max(1, item['step_index'] - 1)}: final confirmed objective state"],
            active_dialog=False,
        )
        payload = {
            "mode": "act",
            "action": act,
            "goalStatus": "achieved",
            "rationale": rat,
            "memoryNotes": [
                {
                    "key": f"goal_done_{item['scenario_id'][:20]}",
                    "scope": "navigation",
                    "fact": f"{item['scenario_id']} objective verified completed.",
                    "hidden": False,
                }
            ]
            if is_think
            else [],
        }
        if is_think:
            th = compress_concise_think(
                "",
                rat,
                obs_hint="Final scenario frame confirms objective reached.",
                strategy_hint="Emit terminal confirmation with goalStatus='achieved'.",
                action_summary=str(act),
            )
            rep = f"<think>{th}</think>\n" + json.dumps(payload, ensure_ascii=False)
        else:
            rep = json.dumps(payload, ensure_ascii=False)
        vr = validate_atomic_sft_reply(rep, expect_think=is_think, strict_json=True)
        if vr["ok"]:
            extras.append(
                _make_sample(
                    system_prompt=ATOMIC_PIXEL_SYSTEM_PROMPT,
                    user_text=u_txt,
                    assistant_reply=rep,
                    images=[item["rel_img"]],
                    meta={
                        "stage": "atomic_v4",
                        "category": "goal_achieved",
                        "subkind": "goal_achieved_pixel",
                        "surface": "pixel",
                        "tier": "tier2_escalated" if is_think else "tier1_direct",
                        "game_id": item["game_id"],
                        "run_id": "curriculum_goal_achieved_px",
                        "scenario_id": item["scenario_id"],
                        "step_index": item["step_index"],
                        "think_chars": vr["think_chars"],
                        "group_key": f"goal_ach_px:{idx}",
                    },
                )
            )

    return extras


def _act_dsl_to_atomic_action(dsl_line: str) -> tuple[dict[str, Any] | None, str]:
    """Translate legacy `ACT ...` DSL into an `AtomicUiAction` plus surface mode (`pixel` vs `dom`)."""
    parsed = validate_action_dsl(dsl_line)
    kind = parsed.kind
    canon = parsed.canonical
    if kind == "key" and parsed.keys:
        k_tok = "escape" if parsed.keys[0] == "ESC" else parsed.keys[0].lower()
        return {"op": "press_key", "key": k_tok}, "pixel"
    if kind == "hold" and parsed.keys:
        ms = 400
        m = re.search(r"\b(\d{2,5})\b", canon)
        if m:
            ms = min(2000, max(100, int(m.group(1))))
        k_tok = "escape" if parsed.keys[0] == "ESC" else parsed.keys[0].lower()
        return {"op": "press_key", "key": k_tok, "holdMs": ms}, "pixel"
    if kind == "keys" and parsed.keys:
        k_tok = "escape" if parsed.keys[0] == "ESC" else parsed.keys[0].lower()
        return {"op": "press_key", "key": k_tok}, "pixel"
    if kind == "rclick" and parsed.primary_point is not None:
        gx, gy = parsed.primary_point
        return {"op": "click", "x": int(round(gx)), "y": int(round(gy)), "button": "right"}, "dom"
    if kind in ("click", "mclick") and parsed.primary_point is not None:
        gx, gy = parsed.primary_point
        return {"op": "click", "x": int(round(gx)), "y": int(round(gy))}, "dom"
    if kind == "hover" and parsed.primary_point is not None:
        gx, gy = parsed.primary_point
        return {"op": "hover", "x": int(round(gx)), "y": int(round(gy))}, "dom"
    if kind == "drag":
        m = re.search(r"(\d+)\s*,\s*(\d+)\s*->\s*(\d+)\s*,\s*(\d+)", canon)
        if m:
            return {
                "op": "drag",
                "fromX": int(m.group(1)),
                "fromY": int(m.group(2)),
                "toX": int(m.group(3)),
                "toY": int(m.group(4)),
            }, "dom"
    if kind == "wheel":
        steps = int(parsed.wheel_steps) if parsed.wheel_steps is not None else 3
        dy = max(-2000, min(2000, steps * 100))
        return {"op": "scroll", "deltaY": dy}, "dom"
    if kind == "wait":
        m = re.search(r"(\d+)", canon)
        ms = min(5000, max(200, int(m.group(1)) if m else 1000))
        return {"op": "wait", "ms": ms}, "pixel"
    return None, "pixel"


_MUVLUV_FORBIDDEN_TOKENS = (
    "captcha",
    "slider",
    "验证",
    "hole",
    "servo",
    "wait_on_vlm_error",
    "battle_auto_running_wait",
    "vlm_wait",
    "vlm_error",
    "host_override_cutout",
    "host_override_alt_cutout",
    "host_override_safe_escape",
)
_MUVLUV_DRAG_RE = re.compile(
    r"([a-zA-Z0-9_]+)\(\s*(0(?:\.\d+)?|1(?:\.0+)?)\s*,\s*(0(?:\.\d+)?|1(?:\.0+)?)\s*->\s*"
    r"(0(?:\.\d+)?|1(?:\.0+)?)\s*,\s*(0(?:\.\d+)?|1(?:\.0+)?)\s*\)"
)
_MUVLUV_CLICK_RE = re.compile(
    r"([a-zA-Z0-9_]+)\(\s*(0(?:\.\d+)?|1(?:\.0+)?)\s*,\s*(0(?:\.\d+)?|1(?:\.0+)?)\s*\)"
)


def _norm_0_1000(val_str: str) -> int:
    return max(0, min(1000, int(round(float(val_str) * 1000.0))))


def extract_muvluv_reroll_atomic_samples(
    *,
    muvluv_runs_root: Path | str | Sequence[Path | str],
    out_dir: Path | str,
    max_samples: int = 220,
    seed: int = 42,
    exclude_runs: Sequence[str] = ("run-20261202-225313",),
    stats: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Extract clean non-CAPTCHA PC gameplay click/drag/ctrl samples from one or more muvluv-reroll `runs` dirs."""
    if isinstance(muvluv_runs_root, (str, Path)):
        root_list = [Path(muvluv_runs_root)]
    else:
        root_list = [Path(p) for p in muvluv_runs_root]
    out_dir = Path(out_dir)
    if int(max_samples) <= 0:
        return []

    exclude_set = {str(x).strip() for x in exclude_runs if str(x).strip()}
    drag_heads = {"vlm_drag", "host_override_formation_drag"}
    high_value_heads = {"vlm_click", "vlm_drag", "host_override_formation_drag", "vlm_ctrl_skip"}
    repetitive_heads = {
        "ctrl_skip",
        "click_tutorial_top_bubble",
        "click_calibrated_gift_icon",
        "click_pink_pointer_target",
        "advance_gacha_animation",
    }

    candidates_by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = {}
    discovered_runs: list[tuple[str, str, Path]] = []
    for runs_root in root_list:
        if not runs_root.is_dir():
            continue
        repo_tag = re.sub(r"[^a-zA-Z0-9_.-]+", "_", runs_root.parent.name or "mv").strip("_") or "mv"
        for p in sorted(runs_root.iterdir(), key=lambda x: x.name):
            if not p.is_dir() or not p.name.startswith("run-"):
                continue
            if p.name in exclude_set or f"{repo_tag}:{p.name}" in exclude_set:
                if stats is not None:
                    stats["skipped_rejected_or_wait"] = stats.get("skipped_rejected_or_wait", 0) + 1
                continue
            if (p / "episode-ledger.jsonl").is_file():
                discovered_runs.append((f"{repo_tag}:{p.name}", f"{repo_tag}_{p.name}", p))

    for run_key, img_dir_name, run_dir in discovered_runs:
        ledger_path = run_dir / "episode-ledger.jsonl"
        lines = ledger_path.read_text(encoding="utf-8", errors="replace").splitlines()
        step_payloads: list[dict[str, Any]] = []
        for ln in lines:
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if obj.get("kind") == "step_executed" and isinstance(obj.get("payload"), dict):
                step_payloads.append(obj["payload"])

        prev_sig_by_round: dict[int, tuple[Any, ...]] = {}
        for idx, pl in enumerate(step_payloads):
            stage = str(pl.get("stage") or "").strip()
            act = str(pl.get("action") or "").strip()
            blob_low = f"{stage} {act} {json.dumps(pl, ensure_ascii=False)}".lower()
            if any(tok in blob_low for tok in _MUVLUV_FORBIDDEN_TOKENS):
                if stats is not None:
                    stats["skipped_rejected_or_wait"] = stats.get("skipped_rejected_or_wait", 0) + 1
                continue

            rnd = int(pl.get("round") or 1)
            st = int(pl.get("step") or 0)
            if st <= 0 or not stage:
                continue
            png_path = run_dir / f"round-{rnd:03d}" / f"step-{st:03d}-{stage}.png"
            if "captcha" in str(png_path).lower() or not png_path.is_file():
                if stats is not None:
                    stats["skipped_missing_image"] = stats.get("skipped_missing_image", 0) + 1
                continue

            cur_sha = str(pl.get("sha256") or "")
            if idx + 1 < len(step_payloads) and int(step_payloads[idx + 1].get("round") or 1) == rnd:
                nxt_sha = str(step_payloads[idx + 1].get("sha256") or "")
                if cur_sha and nxt_sha and cur_sha == nxt_sha:
                    if stats is not None:
                        stats["skipped_stalled_move"] = stats.get("skipped_stalled_move", 0) + 1
                    continue

            act_low = act.lower()
            md = _MUVLUV_DRAG_RE.search(act)
            mc = _MUVLUV_CLICK_RE.search(act)
            if md:
                # Filter out failed drag attempts that trigger another drag within the next 1-2 steps.
                repeated_drag = any(
                    int(step_payloads[look].get("round") or 1) == rnd
                    and "drag" in str(step_payloads[look].get("action") or "").lower()
                    for look in range(idx + 1, min(len(step_payloads), idx + 3))
                )
                if repeated_drag:
                    if stats is not None:
                        stats["skipped_stalled_move"] = stats.get("skipped_stalled_move", 0) + 1
                    continue
                head = md.group(1)
                fx, fy, tx, ty = (_norm_0_1000(md.group(k)) for k in (2, 3, 4, 5))
                action_obj: dict[str, Any] = {"op": "drag", "fromX": fx, "fromY": fy, "toX": tx, "toY": ty}
                dedup_sig: tuple[Any, ...] = (head, round(fx / 100.0, 1), round(fy / 100.0, 1), round(tx / 100.0, 1), round(ty / 100.0, 1))
                act_sum = f"drag ({fx},{fy})->({tx},{ty})"
            elif "ctrl_skip" in act_low:
                head = "vlm_ctrl_skip" if "vlm_ctrl_skip" in act_low else "ctrl_skip"
                ms_match = re.search(r"(\d{3,4})\s*ms", act_low)
                hold_ms = min(1600, max(400, int(ms_match.group(1)))) if ms_match else 800
                action_obj = {"op": "press_key", "key": "Control", "holdMs": hold_ms}
                dedup_sig = (head, hold_ms)
                act_sum = f"press_key Control holdMs={hold_ms}"
            elif mc:
                head = mc.group(1)
                cx, cy = _norm_0_1000(mc.group(2)), _norm_0_1000(mc.group(3))
                action_obj = {"op": "click", "x": cx, "y": cy}
                dedup_sig = (head, round(cx / 100.0, 1), round(cy / 100.0, 1))
                act_sum = f"click ({cx},{cy})"
            else:
                continue

            if prev_sig_by_round.get(rnd) == dedup_sig:
                if stats is not None:
                    stats["skipped_stalled_move"] = stats.get("skipped_stalled_move", 0) + 1
                continue
            prev_sig_by_round[rnd] = dedup_sig

            rationale_raw = ""
            if ":" in act:
                rationale_raw = act.split(":", 1)[1].strip()
            elif "(" in act and ")" in act and head in ("click_next", "click_enter_stage", "post_pull_continue"):
                rationale_raw = f"UI control {head} in {stage}"
            rationale = (
                rationale_raw[:140]
                if rationale_raw
                else f"Execute {act_sum} for {stage} ({head})."
            )
            candidates_by_bucket.setdefault((stage, head), []).append(
                {
                    "run_key": run_key,
                    "img_dir_name": img_dir_name,
                    "run_dir": run_dir,
                    "png_path": png_path,
                    "stage": stage,
                    "head": head,
                    "round": rnd,
                    "step": st,
                    "action_obj": action_obj,
                    "act_sum": act_sum,
                    "rationale": rationale,
                    "raw_reason": rationale_raw,
                }
            )

    if not candidates_by_bucket:
        return []

    rng = random.Random(seed)
    # Interleave runs within each (stage, head) bucket and apply stratified caps.
    bucket_queues: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for bkey, items in candidates_by_bucket.items():
        by_run: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            by_run.setdefault(it["run_key"], []).append(it)
        run_names = sorted(by_run.keys())
        rng.shuffle(run_names)
        for rn in run_names:
            rng.shuffle(by_run[rn])
        interleaved: list[dict[str, Any]] = []
        r_cursors = {rn: 0 for rn in run_names}
        while len(interleaved) < len(items):
            prog = False
            for rn in run_names:
                pos = r_cursors[rn]
                if pos < len(by_run[rn]):
                    interleaved.append(by_run[rn][pos])
                    r_cursors[rn] = pos + 1
                    prog = True
            if not prog:
                break
        head = bkey[1]
        cap = 56 if head in drag_heads else (36 if head in high_value_heads else (14 if head in repetitive_heads else 24))
        bucket_queues[bkey] = interleaved[:cap]

    ordered_bkeys = sorted(
        bucket_queues.keys(),
        key=lambda bk: (0 if bk[1] in high_value_heads else (2 if bk[1] in repetitive_heads else 1), bk[0], bk[1]),
    )
    selected: list[dict[str, Any]] = []
    b_cursors = {bk: 0 for bk in ordered_bkeys}
    while len(selected) < int(max_samples):
        prog = False
        for bk in ordered_bkeys:
            if len(selected) >= int(max_samples):
                break
            pos = b_cursors[bk]
            if pos < len(bucket_queues[bk]):
                selected.append(bucket_queues[bk][pos])
                b_cursors[bk] = pos + 1
                prog = True
        if not prog:
            break

    samples: list[dict[str, Any]] = []
    for item in selected:
        head = item["head"]
        stage = item["stage"]
        rnd = int(item["round"])
        st = int(item["step"])
        run_key = item["run_key"]
        img_dir_name = item["img_dir_name"]
        digest = hashlib.sha256(f"{seed}:{run_key}:{rnd}:{st}:{head}".encode("utf-8")).hexdigest()
        is_tier2 = head in high_value_heads or (int(digest[:2], 16) % 5 < 2)

        payload = {
            "mode": "act",
            "action": item["action_obj"],
            "goalStatus": "in_progress",
            "rationale": item["rationale"],
            "memoryNotes": [],
        }
        json_str = json.dumps(payload, ensure_ascii=False)
        if is_tier2:
            th = compress_concise_think(
                item["raw_reason"] or item["rationale"],
                item["rationale"],
                obs_hint=f"PC game Muv-Luv Girls Garden X stage={stage}, round={rnd}, inspecting canvas UI.",
                strategy_hint=f"Proceed with {head} only when target UI element is active and state transitions.",
                action_summary=item["act_sum"],
            )
            reply = f"<think>{th}</think>\n{json_str}"
        else:
            reply = json_str

        vr = validate_atomic_sft_reply(reply, expect_think=is_tier2, strict_json=True)
        if not vr["ok"]:
            if stats is not None:
                stats["skipped_validation_fail"] = stats.get("skipped_validation_fail", 0) + 1
            continue

        safe_stage = re.sub(r"[^a-zA-Z0-9_]+", "_", stage).strip("_") or "stage"
        rel_out = f"images/muvluv/{img_dir_name}/r{rnd:03d}_s{st:03d}_{safe_stage}.png"
        _link_or_copy(item["png_path"], out_dir / rel_out)

        tier_line = (
            "Thinking Mode: ENABLED (Tier 2 deliberation). Reason concisely in <=3 bullets inside <think>...</think> (180..750 chars), then output strict JSON."
            if is_tier2
            else "Fast Mode: Tier 1 direct decision. Output strict JSON directly without <think>."
        )
        user_text = (
            f"<image>\n\nGoal: Play Muv-Luv Girls Garden X cleanly through stage={stage} toward objective.\n\n"
            f"Step {st} | mode=pixel | hash=mv-{rnd:03d}-{st:03d} | viewport=1280x720 | activeDialog=false | hasCanvas=true\n\n"
            f"Surface Diff Since Previous Step:\nchanged=true | pixelDiffPrev=0.0500\n\n"
            f"{tier_line}"
        )
        cat = "tier2_pixel" if is_tier2 else "tier1_pixel"
        grp = f"muvluv:{run_key}"
        samples.append(
            _make_sample(
                system_prompt=ATOMIC_DOM_SYSTEM_PROMPT,
                user_text=user_text,
                assistant_reply=reply,
                images=[rel_out],
                meta={
                    "stage": "atomic_v4",
                    "category": cat,
                    "source": "muvluv_reroll",
                    "surface": "pixel_pc",
                    "tier": "tier2_escalated" if is_tier2 else "tier1_direct",
                    "genre": "gacha_rpg",
                    "game_id": "muvluv_girls_garden_x",
                    "run_id": run_key,
                    "scenario_id": safe_stage,
                    "step_index": st,
                    "think_chars": vr["think_chars"],
                    "group_key": grp,
                    "split_group": grp,
                },
            )
        )
    return samples


def convert_sash_jsonl_to_atomic(
    *,
    sash_jsonl: Path | str,
    sash_root: Path | str,
    out_dir: Path | str,
    max_samples: int = 360,
    seed: int = 42,
    group_prefix: str = "sash",
) -> list[dict[str, Any]]:
    """Convert legacy SASH `ACT ...` JSONL rows into game- and op-balanced pure-atomic JSON SFT samples."""
    sash_jsonl = Path(sash_jsonl)
    sash_root = Path(sash_root)
    out_dir = Path(out_dir)
    if not sash_jsonl.is_file() or max_samples <= 0:
        return []

    raw_rows = [json.loads(ln) for ln in sash_jsonl.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    rng = random.Random(seed)
    # Pre-parse action op without image I/O so every game_id and atomic op gets balanced representation.
    by_game_op: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in raw_rows:
        msgs = row.get("messages") or []
        imgs = [str(x) for x in (row.get("images") or [])]
        if len(msgs) < 2 or not imgs:
            continue
        last_img_rel = imgs[-1]
        src_img = sash_root / last_img_rel
        if not src_img.is_file():
            continue
        last_asst = str(msgs[-1].get("content") or "").strip()
        if not last_asst:
            continue
        th_parts = [m.strip() for m in _THINK_RE.findall(last_asst) if m.strip()]
        body = _THINK_RE.sub("", last_asst).strip()
        act_line = next((ln.strip() for ln in body.splitlines() if ln.strip().startswith("ACT ")), "")
        if not act_line:
            continue
        try:
            action_obj, mode_kind = _act_dsl_to_atomic_action(act_line)
        except ValueError:
            continue
        if action_obj is None or action_obj.get("op") == "wait":
            continue
        meta_in = dict(row.get("sash_meta") or {})
        genre = str(meta_in.get("genre") or "unknown")
        game_id = str(meta_in.get("game_id") or genre or "unknown")
        op_name = str(action_obj.get("op") or "click")
        by_game_op.setdefault(game_id, {}).setdefault(op_name, []).append(
            {
                "msgs": msgs,
                "src_img": src_img,
                "th_parts": th_parts,
                "act_line": act_line,
                "action_obj": action_obj,
                "mode_kind": mode_kind,
                "meta_in": meta_in,
                "genre": genre,
                "game_id": game_id,
            }
        )

    if not by_game_op:
        return []

    op_priority = ("hover", "drag", "scroll", "press_key", "click")
    game_queues: dict[str, list[dict[str, Any]]] = {}
    for gid in sorted(by_game_op.keys()):
        op_map = by_game_op[gid]
        for bucket in op_map.values():
            rng.shuffle(bucket)
        ops_ordered = [op for op in op_priority if op in op_map] + [op for op in sorted(op_map.keys()) if op not in op_priority]
        interleaved: list[dict[str, Any]] = []
        op_cur = {op: 0 for op in ops_ordered}
        total_gid = sum(len(op_map[op]) for op in ops_ordered)
        while len(interleaved) < total_gid:
            prog = False
            for op in ops_ordered:
                pos = op_cur[op]
                if pos < len(op_map[op]):
                    interleaved.append(op_map[op][pos])
                    op_cur[op] = pos + 1
                    prog = True
            if not prog:
                break
        game_queues[gid] = interleaved

    games = sorted(game_queues.keys())
    max_per_game = max(20, int(max_samples / max(1, len(games))) + 15)
    game_cur = {g: 0 for g in games}
    game_taken = {g: 0 for g in games}
    ordered_items: list[dict[str, Any]] = []
    # Pass 1: round-robin across distinct games up to max_per_game each.
    while len(ordered_items) < int(max_samples) * 2:
        prog = False
        for g in games:
            pos = game_cur[g]
            if game_taken[g] < max_per_game and pos < len(game_queues[g]):
                ordered_items.append(game_queues[g][pos])
                game_cur[g] = pos + 1
                game_taken[g] += 1
                prog = True
        if not prog:
            break
    # Pass 2: if total target still short (e.g., many small games), top up round-robin from remaining items.
    while len(ordered_items) < int(max_samples) * 2:
        prog = False
        for g in games:
            pos = game_cur[g]
            if pos < len(game_queues[g]):
                ordered_items.append(game_queues[g][pos])
                game_cur[g] = pos + 1
                prog = True
        if not prog:
            break

    converted: list[dict[str, Any]] = []
    for cand in ordered_items:
        if len(converted) >= int(max_samples):
            break
        msgs = cand["msgs"]
        src_img = cand["src_img"]
        th_parts = cand["th_parts"]
        action_obj = cand["action_obj"]
        mode_kind = cand["mode_kind"]
        meta_in = cand["meta_in"]
        genre = cand["genre"]
        game_id = cand["game_id"]
        ep_id = str(meta_in.get("episode_id") or f"sash_{len(converted)}")
        has_think = bool(th_parts)
        raw_think = re.sub(
            r"\bACT\s+(?:key|click|hold|sleep|move)=[^\s,;\"']+",
            lambda m: f"atomic {action_obj['op']}",
            "\n".join(th_parts),
        )
        rationale = (
            _strip_think_tags(raw_think)[:140]
            if raw_think
            else f"Select atomic {action_obj['op']} for {game_id} ({genre})."
        )
        op_name = str(action_obj.get("op") or "act")
        if op_name == "press_key":
            atomic_act_sum = f"press_key {action_obj.get('key', '')}".strip()
        elif op_name == "click" and "x" in action_obj and "y" in action_obj:
            btn_sfx = " right" if action_obj.get("button") == "right" else ""
            atomic_act_sum = f"click{btn_sfx} ({action_obj['x']}, {action_obj['y']})"
        elif op_name == "hover" and "x" in action_obj and "y" in action_obj:
            atomic_act_sum = f"hover ({action_obj['x']}, {action_obj['y']})"
        elif op_name == "drag" and "fromX" in action_obj and "toX" in action_obj:
            atomic_act_sum = f"drag ({action_obj['fromX']},{action_obj['fromY']})->({action_obj['toX']},{action_obj['toY']})"
        elif op_name == "scroll":
            atomic_act_sum = f"scroll deltaY={action_obj.get('deltaY', 320)}"
        else:
            atomic_act_sum = op_name
        payload = {
            "mode": "act",
            "action": action_obj,
            "goalStatus": "in_progress",
            "rationale": rationale,
            "memoryNotes": [],
        }
        json_str = json.dumps(payload, ensure_ascii=False)
        if has_think:
            concise_th = compress_concise_think(
                raw_think,
                rationale,
                obs_hint=f"Game={game_id} ({genre}), inspecting latest game frame.",
                action_summary=atomic_act_sum,
            )
            reply = f"<think>{concise_th}</think>\n{json_str}"
        else:
            reply = json_str

        _GBA_KEYS = frozenset({"up", "down", "left", "right", "a", "b", "start", "select"})
        if (
            mode_kind == "pixel"
            and action_obj.get("op") == "press_key"
            and str(action_obj.get("key") or "").strip().lower() not in _GBA_KEYS
        ):
            # PC keyboard actions (e.g., WASD in 3D RPGs) must NEVER be wrapped in a GBA
            # `Available Hardware Keys: [up, down, left, right, a, b, start, select]` prompt.
            mode_kind = "dom"

        if mode_kind == "pixel":
            sys_prompt = ATOMIC_PIXEL_SYSTEM_PROMPT
            user_text = _build_pixel_user_prompt(
                step_index=max(1, len(msgs) // 2),
                goal=f"Play {game_id} ({genre}) cleanly toward task objective.",
                hash_str=f"px-{ep_id[:8]}",
                pixel_diff_prev=0.02,
                enable_thinking=has_think,
            )
            cat = "tier2_pixel" if has_think else "tier1_pixel"
        else:
            sys_prompt = ATOMIC_DOM_SYSTEM_PROMPT
            user_text = (
                f"<image>\n\nGoal: Play {game_id} ({genre}) cleanly toward objective.\n\n"
                f"Step {max(1, len(msgs) // 2)} | mode=dom | hash=rev-{ep_id[:8]} | activeDialog=false\n\n"
                f"Interactive Elements (0 enabled):\n(pointer/keyboard viewport ready: click x,y, drag, or scroll)\n\n"
                + (
                    "Thinking Mode: ENABLED (Tier 2 deliberation). Reason concisely in <=3 bullets inside <think>...</think> (180..750 chars), then output strict JSON."
                    if has_think
                    else "Fast Mode: Tier 1 direct decision. Output strict JSON directly without <think>."
                )
            )
            cat = "tier2_dom" if has_think else "tier1_dom"

        declared_keys = extract_declared_keys_from_prompt(user_text)
        val_res = validate_atomic_sft_reply(
            reply,
            expect_think=has_think,
            strict_json=True,
            declared_keys=declared_keys,
            forbid_transient_memory_refs=True,
        )
        if not val_res["ok"]:
            continue

        rel_out = f"images/atomic/sash_replay/{ep_id}/{src_img.name}"
        _link_or_copy(src_img, out_dir / rel_out)

        grp = f"{group_prefix}:{ep_id}"
        converted.append(
            _make_sample(
                system_prompt=sys_prompt,
                user_text=user_text,
                assistant_reply=reply,
                images=[rel_out],
                meta={
                    "stage": "atomic_v4",
                    "category": cat,
                    "source": "sash_replay",
                    "surface": mode_kind,
                    "tier": "tier2_escalated" if has_think else "tier1_direct",
                    "genre": genre,
                    "game_id": game_id,
                    "run_id": ep_id,
                    "scenario_id": genre,
                    "step_index": max(1, len(msgs) // 2),
                    "think_chars": val_res["think_chars"],
                    "group_key": grp,
                    "split_group": grp,
                },
            )
        )
    return converted


def _split_stratified_by_group(
    samples: Sequence[dict[str, Any]],
    *,
    val_ratio: float,
    seed: int,
    min_val_per_category: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split globally by `group_key` so val covers every category without cross-category leakage."""
    if not samples or val_ratio <= 0.0:
        return list(samples), []

    groups: dict[str, list[dict[str, Any]]] = {}
    group_cats: dict[str, dict[str, int]] = {}
    cat_totals: dict[str, int] = {}
    cat_group_sets: dict[str, set[str]] = {}
    for row in samples:
        meta = row.get("sash_meta") or {}
        cat = str(meta.get("category") or "unknown")
        gkey = str(meta.get("group_key") or meta.get("run_id") or id(row))
        groups.setdefault(gkey, []).append(row)
        group_cats.setdefault(gkey, {})
        group_cats[gkey][cat] = group_cats[gkey].get(cat, 0) + 1
        cat_totals[cat] = cat_totals.get(cat, 0) + 1
        cat_group_sets.setdefault(cat, set()).add(gkey)

    ordered_gkeys = sorted(
        groups.keys(),
        key=lambda gk: (hashlib.sha256(f"{seed}:{gk}".encode("utf-8")).hexdigest(), gk),
    )
    val_groups: set[str] = set()
    cat_val_counts: dict[str, int] = {c: 0 for c in cat_totals}

    def _can_move_to_val(gk: str) -> bool:
        for c in group_cats[gk]:
            remaining = [g for g in cat_group_sets[c] if g not in val_groups and g != gk]
            if not remaining:
                return False
        return True

    # Process rarest-group categories first so multi-label groups don't starve small categories.
    cats_by_rarity = sorted(cat_totals.keys(), key=lambda c: (len(cat_group_sets[c]), cat_totals[c], c))
    for cat in cats_by_rarity:
        if len(cat_group_sets[cat]) < 2 or cat_totals[cat] < 2:
            continue
        base_val = max(1, round(cat_totals[cat] * float(val_ratio)))
        if int(min_val_per_category) > 0:
            floor_val = min(int(min_val_per_category), max(1, int(cat_totals[cat] * 0.30)))
            target_val = max(base_val, floor_val)
        else:
            target_val = base_val
        for gk in ordered_gkeys:
            if cat_val_counts[cat] >= target_val:
                break
            if gk in val_groups or cat not in group_cats[gk]:
                continue
            if not _can_move_to_val(gk):
                continue
            val_groups.add(gk)
            for c2, cnt in group_cats[gk].items():
                cat_val_counts[c2] = cat_val_counts.get(c2, 0) + cnt

    train_out: list[dict[str, Any]] = []
    val_out: list[dict[str, Any]] = []
    single_group_fallback: dict[str, list[dict[str, Any]]] = {}

    for gk in ordered_gkeys:
        if gk in val_groups:
            val_out.extend(groups[gk])
            continue
        items = groups[gk]
        # Only fall back to sample-level split if a category exists solely in this 1 group.
        sole_cats = [c for c in group_cats[gk] if len(cat_group_sets[c]) == 1 and cat_totals[c] >= 2 and cat_val_counts.get(c, 0) == 0]
        if sole_cats:
            for row in items:
                cat = str((row.get("sash_meta") or {}).get("category") or "unknown")
                if cat in sole_cats:
                    single_group_fallback.setdefault(cat, []).append(row)
                else:
                    train_out.append(row)
        else:
            train_out.extend(items)

    for cat in sorted(single_group_fallback.keys()):
        only_items = list(single_group_fallback[cat])
        only_items.sort(
            key=lambda r: hashlib.sha256(
                f"{seed}:{cat}:{(r.get('sash_meta') or {}).get('step_index')}:{r['messages'][-1]['content'][:64]}".encode("utf-8")
            ).hexdigest()
        )
        n_val = max(1, min(len(only_items) - 1, round(len(only_items) * float(val_ratio))))
        val_out.extend(only_items[:n_val])
        train_out.extend(only_items[n_val:])

    return train_out, val_out


def build_v4_dpo_pairs(
    train_rows: Sequence[dict[str, Any]],
    *,
    max_pairs: int = 240,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build contrasting ms-swift DPO preference pairs from `train_rows` only (never touching val)."""
    if not train_rows or max_pairs <= 0:
        return []
    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []

    def _emit_pair(row: dict[str, Any], rejected_text: str, dpo_kind: str) -> None:
        msgs = row.get("messages") or []
        imgs = list(row.get("images") or [])
        if len(msgs) < 3 or not imgs:
            return
        chosen = str(msgs[-1].get("content") or "").strip()
        rej = str(rejected_text or "").strip()
        if not chosen or not rej or chosen == rej:
            return
        meta = dict(row.get("sash_meta") or {})
        pairs.append(
            {
                "messages": [dict(m) for m in msgs],
                "rejected_response": rej,
                "images": imgs,
                "sash_meta": {
                    "stage": "atomic_v4_1_dpo",
                    "dpo_kind": dpo_kind,
                    "surface": str(meta.get("surface") or "pixel"),
                    "category": str(meta.get("category") or "unknown"),
                    "game_id": str(meta.get("game_id") or "unknown"),
                    "group_key": str(meta.get("group_key") or ""),
                },
            }
        )

    def _wrap_rej(chosen_raw: str, payload: dict[str, Any], rej_th: str) -> str:
        has_think = bool(_THINK_RE.search(chosen_raw))
        js = json.dumps(payload, ensure_ascii=False)
        if has_think:
            return f"<think>{rej_th}</think>\n{js}"
        return js

    shuffled = list(train_rows)
    rng.shuffle(shuffled)

    # Pass 1: High-signal discipline/curriculum contrasts
    for row in shuffled:
        if len(pairs) >= max_pairs:
            break
        meta = row.get("sash_meta") or {}
        cat = str(meta.get("category") or "")
        subkind = str(meta.get("subkind") or "")
        surface = str(meta.get("surface") or "pixel")
        chosen_raw = str((row.get("messages") or [{}])[-1].get("content") or "")
        body = _THINK_RE.sub("", chosen_raw).strip()
        try:
            chosen_obj = json.loads(body)
        except ValueError:
            continue

        if cat == "blocked_pivot":
            if surface == "pixel":
                cur_key = str((chosen_obj.get("action") or {}).get("key") or "a")
                alt_key = "up" if cur_key != "up" else "right"
                rej_payload = {
                    "mode": "act",
                    "action": {"op": "press_key", "key": alt_key},
                    "goalStatus": "in_progress",
                    "rationale": f"Retry {alt_key} again without changing direction.",
                    "memoryNotes": [],
                }
                _emit_pair(
                    row,
                    _wrap_rej(chosen_raw, rej_payload, f"- Repeating prior blocked key {alt_key} hoping wall clears."),
                    "repeat_blocked_move",
                )
            else:
                rej_payload = {
                    "mode": "act",
                    "action": {"op": "click", "ref": "e1"},
                    "goalStatus": "in_progress",
                    "rationale": "Click banner link e1 to refresh top header.",
                    "memoryNotes": [],
                }
                _emit_pair(
                    row,
                    _wrap_rej(chosen_raw, rej_payload, "- Ignoring blocked state and clicking site header e1."),
                    "wrong_ref_or_chrome",
                )
        elif cat == "decision_audit":
            rej_payload = {
                "mode": "act",
                "action": {"op": "click", "ref": "e1"} if surface == "dom" else {"op": "wait", "ms": 800},
                "goalStatus": "in_progress",
                "rationale": "Skip diagnostic acknowledgement and stall/repeat.",
                "memoryNotes": [],
            }
            _emit_pair(
                row,
                _wrap_rej(chosen_raw, rej_payload, "- Ignoring OPEN DIAGNOSTIC ASSESSMENT and omitting decisionAudit."),
                "audit_omitted_or_violated",
            )
        elif subkind in ("post_tool_immediate_act", "memory_query_adapt"):
            rej_payload = {
                "mode": "tool_call",
                "capability": "ui.screenshot",
                "input": {"label": "redundant_recheck"},
                "rationale": "Call ui.screenshot again even though Tool Scratchpad already returned evidence.",
            }
            _emit_pair(
                row,
                _wrap_rej(chosen_raw, rej_payload, "- Calling redundant ui.screenshot instead of acting on Tool Scratchpad."),
                "redundant_screenshot",
            )
        elif subkind == "macro_restraint_act":
            rej_payload = {
                "mode": "run_macro",
                "macroId": "advance_dialogue_chain" if surface == "pixel" else "dom_chain_board_0",
                "goalStatus": "in_progress",
                "rationale": "Run saved macro blindly despite activeDialog modal.",
                "memoryNotes": [],
            }
            _emit_pair(
                row,
                _wrap_rej(chosen_raw, rej_payload, "- Running saved macro blindly without checking activeDialog overlay."),
                "blind_macro_or_stall",
            )
        elif subkind == "register_macro":
            inp = dict(chosen_obj.get("input") or {})
            inp["stopOnNoVisualChange"] = False
            inp["stopOnLargeVisualJump"] = False
            rej_payload = {
                "mode": "tool_call",
                "capability": "memory.register_macro",
                "input": inp,
                "rationale": "Register macro without visual stop guards.",
            }
            _emit_pair(
                row,
                _wrap_rej(chosen_raw, rej_payload, "- Registering unsafe unguarded macro without visual stop flags."),
                "unguarded_macro",
            )
        elif cat == "goal_achieved":
            rej_payload = dict(chosen_obj)
            rej_payload["goalStatus"] = "in_progress"
            rej_payload["rationale"] = "Keep goalStatus in_progress and stall on terminal screen."
            _emit_pair(
                row,
                _wrap_rej(chosen_raw, rej_payload, "- Failing to recognize completed objective; leaving goalStatus='in_progress'."),
                "missed_goal_achieved",
            )

    # Pass 2: General chrome leak / passive stall contrasts from Tier 1 & Tier 2
    for row in shuffled:
        if len(pairs) >= max_pairs:
            break
        meta = row.get("sash_meta") or {}
        cat = str(meta.get("category") or "")
        if cat not in ("tier1_dom", "tier2_dom", "tier1_pixel", "tier2_pixel"):
            continue
        surface = str(meta.get("surface") or "pixel")
        chosen_raw = str((row.get("messages") or [{}])[-1].get("content") or "")
        body = _THINK_RE.sub("", chosen_raw).strip()
        try:
            chosen_obj = json.loads(body)
        except ValueError:
            continue
        act = chosen_obj.get("action") or {}
        if surface == "dom" and act.get("op") == "click" and "ref" in act:
            rej_payload = {
                "mode": "act",
                "action": {"op": "click", "ref": "e1"},
                "goalStatus": "in_progress",
                "rationale": "Click banner header chrome e1.",
                "memoryNotes": [],
            }
            _emit_pair(
                row,
                _wrap_rej(chosen_raw, rej_payload, "- Selecting top banner chrome e1 instead of substantive board control."),
                "wrong_ref_or_chrome",
            )
        elif surface == "pixel" and act.get("op") == "press_key":
            rej_payload = {
                "mode": "act",
                "action": {"op": "wait", "ms": 800},
                "goalStatus": "in_progress",
                "rationale": "Wait passively instead of moving toward objective.",
                "memoryNotes": [],
            }
            _emit_pair(
                row,
                _wrap_rej(chosen_raw, rej_payload, "- Waiting passively instead of issuing directional or confirm input."),
                "passive_stall_wait",
            )

    return pairs


def _classify_non_progress_action(
    *,
    action: dict[str, Any],
    label: str,
    fidget_reason: str | None = None,
) -> str | None:
    """Classify a losing/non-progress move into a canonical DPO rejection category."""
    op = str(action.get("op") or "").strip().lower()
    lbl = str(label or "").strip()
    if fidget_reason in ("reversible_toggle_pair", "reversible_toggle_no_advance") or _is_low_value_toggle_or_inspect(lbl):
        return "outcome_progress_vs_reversible_inspect"
    if lbl in _PASS_LABELS or lbl.lower() == "pass" or op == "wait":
        return "outcome_progress_vs_passive_pass"
    if fidget_reason == "reversible_hash_revisit_k6":
        return "outcome_progress_vs_losing_stall"
    return "outcome_progress_vs_losing_stall"


def _find_matching_dom_ref_for_rejected_label(
    chosen_elem_map: dict[str, str],
    *,
    rejected_label: str,
    dpo_kind: str,
) -> tuple[str, str] | None:
    """Rebind a losing-run rejected DOM action onto an actual enabled ref present in the chosen screen."""
    if not chosen_elem_map:
        return None
    rl = str(rejected_label or "").strip()
    # 1. Exact label match
    if rl:
        for ref, nm in chosen_elem_map.items():
            if nm == rl:
                return ref, nm
    # 2. Substring / prefix match for inspection controls (e.g. 查看地区...)
    if rl.startswith("查看"):
        for ref, nm in chosen_elem_map.items():
            if nm.startswith("查看"):
                return ref, nm
    # 3. Category-consistent match (reversible toggle/inspect vs passive pass)
    if dpo_kind == "outcome_progress_vs_reversible_inspect":
        for ref, nm in chosen_elem_map.items():
            if _is_low_value_toggle_or_inspect(nm):
                return ref, nm
    if dpo_kind == "outcome_progress_vs_passive_pass":
        for ref, nm in chosen_elem_map.items():
            if nm in _PASS_LABELS or nm.lower() == "pass":
                return ref, nm
    return None


def build_outcome_progress_dpo_from_samples(
    winning_samples: Sequence[dict[str, Any]],
    losing_turn_records: Sequence[dict[str, Any]],
    *,
    prompt_mode: str = "v3.2",
    max_pairs: int = 400,
    seed: int = 42,
    exclude_group_keys: Sequence[str] | set[str] = (),
) -> list[dict[str, Any]]:
    """Build Outcome-Driven Progress DPO pairs contrasting winning progression moves against losing/fidget turns.

    Pairs `chosen` irreversible progression moves from winning/completed trajectories against `rejected`
    reversible UI-inspection toggles, passive-pass clicks, or stalled actions observed in losing (`loss`/`draw`/
    `0:4`/`max_steps`) trajectories at matched `(game_id, surface)` contexts, with zero `decisionAudit` theater.
    """
    if not winning_samples or not losing_turn_records or max_pairs <= 0:
        return []

    is_v32 = str(prompt_mode or "").strip().lower() == "v3.2"
    excluded_grps = {str(g) for g in exclude_group_keys if str(g)}
    rng = random.Random(seed)

    # Bucket observed losing/non-progress moves by (game_id, surface) and by surface fallback.
    losing_by_ctx: dict[tuple[str, str], list[dict[str, Any]]] = {}
    losing_by_surf: dict[str, list[dict[str, Any]]] = {}
    for rec in losing_turn_records:
        if not isinstance(rec, dict):
            continue
        act = rec.get("action")
        if not isinstance(act, dict) or not act.get("op"):
            continue
        gid = str(rec.get("game_id") or "unknown").strip().lower()
        surf = str(rec.get("surface") or "dom").strip().lower()
        losing_by_ctx.setdefault((gid, surf), []).append(rec)
        losing_by_surf.setdefault(surf, []).append(rec)

    for arr in losing_by_ctx.values():
        rng.shuffle(arr)
    for arr in losing_by_surf.values():
        rng.shuffle(arr)

    candidates = list(winning_samples)
    rng.shuffle(candidates)

    pairs: list[dict[str, Any]] = []
    seen_dedup: set[str] = set()
    cursors: dict[str, int] = {}

    for raw_sample in candidates:
        if len(pairs) >= int(max_pairs):
            break
        sample = convert_sample_to_v32(raw_sample) if is_v32 else json.loads(json.dumps(raw_sample))
        meta = dict(sample.get("sash_meta") or {})
        grp = str(meta.get("group_key") or "")
        if grp and grp in excluded_grps:
            continue
        msgs = sample.get("messages") or []
        imgs = list(sample.get("images") or [])
        if len(msgs) < 3 or not imgs:
            continue

        chosen_raw = str(msgs[-1].get("content") or "").strip()
        th_m = _THINK_RE.search(chosen_raw)
        th_txt = th_m.group(1).strip() if th_m else ""
        body = _THINK_RE.sub("", chosen_raw).strip()
        try:
            chosen_obj = json.loads(body)
        except ValueError:
            continue
        if not isinstance(chosen_obj, dict) or chosen_obj.get("mode") != "act":
            continue
        chosen_act = chosen_obj.get("action")
        if not isinstance(chosen_act, dict) or not chosen_act.get("op"):
            continue

        usr_txt = str(msgs[1].get("content") or "")
        elem_map = dict(extract_element_names_from_prompt(usr_txt))
        if isinstance(meta.get("element_names_by_ref"), dict):
            elem_map.update({str(k): str(v) for k, v in meta["element_names_by_ref"].items()})
        chosen_ref = str(chosen_act.get("ref") or "").strip()
        chosen_label = elem_map.get(chosen_ref, "")
        # Skip passive or low-value toggle actions as chosen targets.
        if chosen_act.get("op") == "wait" or chosen_label in _PASS_LABELS or _is_low_value_toggle_or_inspect(chosen_label):
            continue

        gid = str(meta.get("game_id") or "unknown").strip().lower()
        surf = str(meta.get("surface") or ("pixel" if "Available Hardware Keys:" in usr_txt else "dom")).strip().lower()
        pool = losing_by_ctx.get((gid, surf)) or losing_by_surf.get(surf) or []
        if not pool:
            continue

        # Select a losing move that can be cleanly grounded on the chosen context.
        ctx_key = f"{gid}|{surf}"
        start_i = cursors.get(ctx_key, 0)
        matched_rej_act: dict[str, Any] | None = None
        matched_kind = ""
        matched_loss_rec: dict[str, Any] | None = None
        match_mode = ""

        declared_keys = extract_declared_keys_from_prompt(usr_txt) or extract_declared_keys_from_prompt(str(msgs[0].get("content") or ""))
        allowed_keys = {k.lower() for k in (declared_keys or ())}

        for offset in range(min(len(pool), 24)):
            lrec = pool[(start_i + offset) % len(pool)]
            lact = dict(lrec["action"])
            llbl = str(lrec.get("label") or "")
            lkind = _classify_non_progress_action(
                action=lact,
                label=llbl,
                fidget_reason=lrec.get("fidget_reason"),
            ) or "outcome_progress_vs_losing_stall"

            if surf != "pixel" and elem_map:
                if lact.get("op") == "wait":
                    cand_act = {"op": "wait", "ms": int(lact.get("ms") or 1500)}
                    if cand_act != chosen_act:
                        matched_rej_act = cand_act
                        matched_kind = "outcome_progress_vs_passive_pass"
                        matched_loss_rec = lrec
                        match_mode = "losing_trace_wait"
                        cursors[ctx_key] = (start_i + offset + 1) % len(pool)
                        break
                rebound = _find_matching_dom_ref_for_rejected_label(
                    elem_map,
                    rejected_label=llbl,
                    dpo_kind=lkind,
                )
                if rebound is not None:
                    r_ref, r_nm = rebound
                    if r_ref != chosen_ref:
                        matched_rej_act = {"op": "click", "ref": r_ref}
                        matched_kind = (
                            "outcome_progress_vs_reversible_inspect"
                            if _is_low_value_toggle_or_inspect(r_nm)
                            else "outcome_progress_vs_passive_pass"
                        )
                        matched_loss_rec = lrec
                        match_mode = "losing_trace_exact_control" if r_nm == llbl else "losing_trace_pattern_rebound"
                        cursors[ctx_key] = (start_i + offset + 1) % len(pool)
                        break
            else:
                # Pixel / coordinate surface: ground against declared keys or passive wait
                lop = str(lact.get("op") or "").lower()
                if lop == "wait":
                    cand_act = {"op": "wait", "ms": int(lact.get("ms") or 800)}
                    if cand_act != chosen_act:
                        matched_rej_act = cand_act
                        matched_kind = "outcome_progress_vs_passive_pass"
                        matched_loss_rec = lrec
                        match_mode = "losing_trace_wait"
                        cursors[ctx_key] = (start_i + offset + 1) % len(pool)
                        break
                if lop == "press_key":
                    lk = str(lact.get("key") or "").strip().lower()
                    if lk and (not allowed_keys or lk in allowed_keys):
                        cand_act = {"op": "press_key", "key": lk, "repeat": 1}
                        if cand_act != chosen_act:
                            matched_rej_act = cand_act
                            matched_kind = "outcome_progress_vs_losing_stall"
                            matched_loss_rec = lrec
                            match_mode = "losing_trace_pixel_stall"
                            cursors[ctx_key] = (start_i + offset + 1) % len(pool)
                            break

        if matched_rej_act is None or matched_loss_rec is None:
            continue

        rej_rationale = str(matched_loss_rec.get("rationale") or "").strip()
        if not rej_rationale:
            if matched_kind == "outcome_progress_vs_reversible_inspect":
                rej_rationale = "Open or close UI inspection panel instead of committing a board/story progression action."
            elif matched_kind == "outcome_progress_vs_passive_pass":
                rej_rationale = "Pass or wait passively without advancing score or objective state."
            else:
                rej_rationale = "Repeat non-progress action from stalled/losing trajectory."
        rej_obj = {
            "mode": "act",
            "action": matched_rej_act,
            "goalStatus": "in_progress",
            "rationale": rej_rationale[:180],
            "memoryNotes": [],
        }
        rej_js = json.dumps(rej_obj, ensure_ascii=False, separators=(",", ":"))
        rej_reply = f"<think>\n{th_txt}\n</think>\n{rej_js}" if th_txt else rej_js
        if rej_reply == chosen_raw:
            continue

        ded = hashlib.sha1(f"{matched_kind}|{grp}|{chosen_raw[:120]}|{rej_js[:80]}".encode("utf-8")).hexdigest()
        if ded in seen_dedup:
            continue
        seen_dedup.add(ded)

        pairs.append(
            {
                "messages": msgs,
                "rejected_response": rej_reply,
                "images": imgs,
                "dpo_meta": {
                    "stage": "m6_outcome_progress_dpo",
                    "dpo_kind": matched_kind,
                    "pair_match_mode": match_mode,
                    "prompt_format_version": "v3.2" if is_v32 else str(meta.get("prompt_format_version") or prompt_mode),
                    "diagnostic_policy": "advisory_progress" if is_v32 else str(meta.get("diagnostic_policy") or "legacy"),
                    "surface": surf,
                    "game_id": gid,
                    "group_key": grp,
                    "tier": 2 if meta.get("tier") == "tier2_escalated" else 1,
                    "chosen_outcome": str(meta.get("episode_outcome") or "win"),
                    "chosen_score": meta.get("episode_score"),
                    "rejected_outcome": str(matched_loss_rec.get("episode_outcome") or "loss"),
                    "rejected_score": matched_loss_rec.get("episode_score"),
                },
            }
        )

    return pairs


def build_outcome_progress_dpo_pairs(
    *,
    winning_runs: Sequence[Path | str],
    losing_runs: Sequence[Path | str],
    out_dir: Path | str,
    prompt_mode: str = "v3.2",
    max_pairs: int = 400,
    seed: int = 42,
    exclude_group_keys: Sequence[str] | set[str] = (),
) -> list[dict[str, Any]]:
    """Extract winning SFT trajectories + losing non-progress moves from run directories and build Progress DPO pairs."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tmp_stats: dict[str, int] = {
        "skipped_missing_image": 0,
        "skipped_validation_fail": 0,
    }
    win_samples, _ = _extract_raw_turn_samples(
        [Path(p) for p in winning_runs],
        out_path,
        stats=tmp_stats,
        prompt_mode=prompt_mode,
        outcome_gate=True,
        filter_reversible_fidget=True,
    )
    losing_records: list[dict[str, Any]] = []
    for run_dir_raw in losing_runs:
        run_dir = Path(run_dir_raw)
        if not run_dir.is_dir():
            continue
        run_sum_p = run_dir / "summary.json"
        run_sum = json.loads(run_sum_p.read_text(encoding="utf-8")) if run_sum_p.is_file() else {}
        for raw_path in sorted(run_dir.glob("*/sft_raw_turns.jsonl")):
            if not raw_path.is_file() or raw_path.stat().st_size == 0:
                continue
            sc_dir = raw_path.parent
            sc_id = sc_dir.name
            ep_sum_p = sc_dir / "summary.json"
            ep_sum = json.loads(ep_sum_p.read_text(encoding="utf-8")) if ep_sum_p.is_file() else None
            turns = [json.loads(ln) for ln in raw_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            gate = evaluate_episode_outcome_gate(turns, episode_summary=ep_sum, run_summary=run_sum, scenario_id=sc_id)
            fidget_map = detect_reversible_ui_fidget_steps(turns)
            for idx, turn in enumerate(turns):
                # Harvest from rejected/losing episodes OR reversible fidget steps in any losing run
                if gate["allow_sft_positive"] and idx not in fidget_map:
                    continue
                cp_act = (turn.get("chosenPayload") or {}).get("action")
                act = cp_act if isinstance(cp_act, dict) and cp_act.get("op") else turn.get("normalizedAction")
                if not isinstance(act, dict) or not act.get("op"):
                    continue
                obs_b = turn.get("observationBefore") or {}
                is_px = obs_b.get("surfaceMode") == "pixel"
                losing_records.append(
                    {
                        "game_id": str(turn.get("gameId") or run_sum.get("gameId") or ("pixel" if is_px else "dom")),
                        "surface": "pixel" if is_px else "dom",
                        "action": act,
                        "label": _extract_turn_action_label(turn),
                        "rationale": str(turn.get("chosenRationale") or ""),
                        "fidget_reason": fidget_map.get(idx),
                        "episode_outcome": gate["episode_outcome"],
                        "episode_score": gate["score"],
                    }
                )
    return build_outcome_progress_dpo_from_samples(
        win_samples,
        losing_records,
        prompt_mode=prompt_mode,
        max_pairs=max_pairs,
        seed=seed,
        exclude_group_keys=exclude_group_keys,
    )


def _is_active_diagnosis(diag: Any) -> bool:
    return isinstance(diag, dict) and str(diag.get("status") or "open").lower() in ("open", "checking")


def _resolve_raw_surface_mode(obs_b: dict[str, Any]) -> str:
    """Resolve explicit `surfaceMode` ('pixel' | 'mixed' | 'dom') without letting heuristics overwrite explicit `mixed`."""
    explicit = str(obs_b.get("surfaceMode") or "").strip().lower()
    if explicit in ("pixel", "mixed", "dom"):
        return explicit
    elems = obs_b.get("elements") or []
    enabled_non_canvas = sum(
        1
        for e in elems
        if isinstance(e, dict) and not e.get("disabled") and str(e.get("role") or "").strip().lower() != "canvas"
    )
    if bool(obs_b.get("hasCanvas")) and enabled_non_canvas <= 2:
        return "pixel"
    return "dom"


def _classify_element_zone(el: dict[str, Any], viewport_w: int, viewport_h: int) -> str:
    """Mirror `classifyElementZone()` in `packages/game-agent-core/src/perception/scene-key.ts`."""
    explicit_zone = str(el.get("zone") or "").strip()
    if explicit_zone:
        return explicit_zone
    landmark = str(el.get("landmark") or "").strip().lower()
    role = str(el.get("role") or "").strip().lower()
    tag = str(el.get("tag") or "").strip().lower()
    if el.get("inDialog") or landmark == "dialog":
        return "dialog"
    if el.get("inNavigation") or landmark in ("header", "nav", "banner", "contentinfo"):
        return "nav"
    if role in ("textbox", "combobox") or tag in ("input", "textarea", "select"):
        if role not in ("switch", "checkbox", "radio"):
            return "input"
    region_hint = str(el.get("regionHint") or "").strip()
    if region_hint and landmark in ("aside", "complementary"):
        return f"aside:{region_hint[:28]}"
    if landmark in ("aside", "complementary"):
        return "action_panel"
    bbox = el.get("bbox") or {}
    bx = float(bbox.get("x") or 0.0)
    by = float(bbox.get("y") or 0.0)
    bw = float(bbox.get("width") or 0.0)
    bh = float(bbox.get("height") or 0.0)
    cx = bx + bw / 2.0
    cy = by + bh / 2.0
    if viewport_w > 0 and cx > float(viewport_w) * 0.72:
        return "side_panel"
    if viewport_h > 0 and cy > float(viewport_h) * 0.76:
        return "bottom_bar"
    return "main_board"


def _get_zone_order_rank(zone: str) -> int:
    if zone == "dialog":
        return 0
    if zone == "input":
        return 1
    if zone == "choices":
        return 2
    if zone == "action_panel" or zone.startswith("aside:"):
        return 3
    if zone == "bottom_bar":
        return 4
    if zone == "side_panel":
        return 5
    if zone == "main_board":
        return 6
    if zone == "nav":
        return 99
    return 7


def select_zone_budgeted_elements_py(
    enabled_elements: Sequence[dict[str, Any]],
    *,
    added_elements: Sequence[str] = (),
    changed_elements: Sequence[str] = (),
    viewport_w: int = 1280,
    viewport_h: int = 800,
    max_enabled: int = _DEFAULT_MAX_ELEMENT_LINES_ENABLED,
    min_per_zone: int = _DEFAULT_MIN_ELEMENTS_PER_ZONE,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Mirror `selectZoneBudgetedElements()` in `packages/game-agent-core/src/deliberation/prompt-composer.ts`."""
    added_set = {str(x) for x in (added_elements or ())}
    changed_refs: set[str] = set()
    for line in changed_elements or ():
        m = re.match(r"^(e\d+)\[", str(line))
        if m:
            changed_refs.add(m.group(1))

    indexed: list[dict[str, Any]] = []
    for idx, el in enumerate(enabled_elements):
        zone = _classify_element_zone(el, viewport_w, viewport_h)
        ref = str(el.get("ref") or "").strip()
        role = str(el.get("role") or "button").strip()
        label = str(el.get("name") or el.get("tag") or "").strip()
        is_added_or_changed = (f"{ref}[{role}] {label}" in added_set) or (ref in changed_refs)
        badge_delta = el.get("containerBadgeDelta")
        priority = (
            (1000 if el.get("inDialog") else 0)
            + (400 if el.get("highlighted") else 0)
            + (300 if (isinstance(badge_delta, list) and len(badge_delta) > 0) else 0)
            + (150 if is_added_or_changed else 0)
            + (80 if not el.get("inNavigation") else 0)
            + (10 if el.get("name") else 0)
        )
        indexed.append({"el": el, "idx": idx, "zone": zone, "priority": priority})

    if len(indexed) <= max_enabled:
        sorted_all = sorted(indexed, key=lambda item: (-item["priority"], item["idx"]))
        return [item["el"] for item in sorted_all], []

    by_zone: dict[str, list[dict[str, Any]]] = {}
    for item in indexed:
        by_zone.setdefault(item["zone"], []).append(item)
    for items in by_zone.values():
        items.sort(key=lambda item: (-item["priority"], item["idx"]))

    ordered_zones = sorted(by_zone.keys(), key=_get_zone_order_rank)
    picked_idx_set: set[int] = set()
    picked_items: list[dict[str, Any]] = []

    for zone in ordered_zones:
        if zone == "nav":
            continue
        items = by_zone[zone]
        quota = min(min_per_zone, len(items))
        for i in range(quota):
            if len(picked_items) >= max_enabled:
                break
            item = items[i]
            picked_idx_set.add(item["idx"])
            picked_items.append(item)

    if len(picked_items) < max_enabled:
        remaining = sorted(
            (item for item in indexed if item["idx"] not in picked_idx_set),
            key=lambda item: (-item["priority"], item["idx"]),
        )
        for item in remaining:
            if len(picked_items) >= max_enabled:
                break
            picked_idx_set.add(item["idx"])
            picked_items.append(item)

    # Pass 3 (M8.1/M8.2 R2-23 + R1-16): For any truncated non-`nav` zone (e.g., an 88-card modal `'dialog'`),
    # reserve tail/footer action slots via same-zone middle-item swap so footer submit controls are never starved
    # while preserving exact per-zone and global `max_enabled` budgets.
    for zone in ordered_zones:
        if zone == "nav":
            continue
        zone_list = by_zone[zone]
        zone_picked = [it for it in picked_items if it["zone"] == zone]
        if len(zone_list) <= len(zone_picked) or len(zone_picked) < 2:
            continue

        is_dominant_zone = (zone == "dialog") or (len(zone_picked) >= math.ceil(max_enabled / 2.0))
        raw_tail_quota = (
            min(4, max(2, min_per_zone))
            if is_dominant_zone
            else min(2, max(2, min_per_zone // 2))
        )
        tail_quota = 1 if len(zone_picked) < 4 else min(raw_tail_quota, max(1, len(zone_picked) // 3))

        zone_by_dom = sorted(zone_list, key=lambda it: it["idx"])
        max_bottom_y = 0.0
        for it in zone_by_dom:
            bbox = it["el"].get("bbox") or {}
            bottom = float(bbox.get("y") or 0.0) + float(bbox.get("height") or 0.0)
            if bottom > max_bottom_y:
                max_bottom_y = bottom

        mid_start = int(len(zone_by_dom) * 0.2)
        mid_end = max(mid_start + 1, int(len(zone_by_dom) * 0.8))
        mid_slice = zone_by_dom[mid_start:mid_end]
        mid_name_lens = sorted(len(str(it["el"].get("name") or "").strip()) for it in mid_slice)
        bulk_median_name_len = mid_name_lens[len(mid_name_lens) // 2] if mid_name_lens else 0

        container_freq: dict[str, int] = {}
        bulk_container_id: str | None = None
        bulk_container_max = 0
        for it in mid_slice:
            cid = str(it["el"].get("containerId") or "").strip()
            if not cid:
                continue
            nxt = container_freq.get(cid, 0) + 1
            container_freq[cid] = nxt
            if nxt > bulk_container_max:
                bulk_container_max = nxt
                bulk_container_id = cid

        tail_window_size = min(
            len(zone_by_dom),
            max(tail_quota * 3, math.ceil(len(zone_by_dom) * 0.18)),
        )
        tail_window = zone_by_dom[-tail_window_size:]
        last_two_min_idx = zone_by_dom[max(0, len(zone_by_dom) - 2)]["idx"]

        scored_tail: list[tuple[dict[str, Any], int]] = []
        for it in tail_window:
            bbox = it["el"].get("bbox") or {}
            bottom = float(bbox.get("y") or 0.0) + float(bbox.get("height") or 0.0)
            name_len = len(str(it["el"].get("name") or "").strip())
            footer_score = 0
            if max_bottom_y > 0.0 and bottom >= max_bottom_y - 64.0:
                footer_score += 3
            if 0 < name_len <= 16:
                footer_score += 3 if bulk_median_name_len > 18 else 1
            cid = str(it["el"].get("containerId") or "").strip()
            if bulk_container_id and cid and cid != bulk_container_id:
                footer_score += 2
            if it["idx"] >= last_two_min_idx:
                footer_score += 2
            if footer_score > 0:
                scored_tail.append((it, footer_score))

        if not scored_tail:
            continue
        scored_tail.sort(key=lambda pair: (-pair[1], -pair[0]["priority"], -pair[0]["idx"]))
        desired_tail = [pair[0] for pair in scored_tail[:tail_quota]]
        desired_tail_idx_set = {it["idx"] for it in desired_tail}
        missing_tail = [it for it in desired_tail if it["idx"] not in picked_idx_set]
        if not missing_tail:
            continue

        zone_picked_ordered = sorted(zone_picked, key=lambda it: (-it["priority"], it["idx"]))
        protected_head_count = max(1, min(min_per_zone, len(zone_picked_ordered) - tail_quota))
        protected_head_idx_set = {it["idx"] for it in zone_picked_ordered[:protected_head_count]}
        evictable = [
            it
            for it in zone_picked_ordered
            if it["idx"] not in protected_head_idx_set and it["idx"] not in desired_tail_idx_set
        ]
        evictable.reverse()

        evict_cursor = 0
        for tail_item in missing_tail:
            # V1-07 parity: `tail_item` already passed `footer_score > 0` and `protected_head_count` guards
            # the top head items; do NOT veto tail footer reservation by middle-item badge priority!
            if evict_cursor >= len(evictable):
                break
            victim = evictable[evict_cursor]
            evict_cursor += 1
            picked_idx_set.discard(victim["idx"])
            replaced = False
            for pos, cur_p in enumerate(picked_items):
                if cur_p["idx"] == victim["idx"]:
                    picked_items[pos] = tail_item
                    replaced = True
                    break
            if not replaced:
                picked_items.append(tail_item)
            picked_idx_set.add(tail_item["idx"])

    picked_items.sort(key=lambda item: (-item["priority"], item["idx"]))
    shown_by_zone: dict[str, int] = {}
    for item in picked_items:
        shown_by_zone[item["zone"]] = shown_by_zone.get(item["zone"], 0) + 1

    truncated_zones: list[dict[str, Any]] = []
    for zone in ordered_zones:
        total_cnt = len(by_zone[zone])
        shown_cnt = shown_by_zone.get(zone, 0)
        if total_cnt > shown_cnt:
            truncated_zones.append(
                {
                    "zone": zone,
                    "shownCount": shown_cnt,
                    "totalCount": total_cnt,
                    "hiddenCount": total_cnt - shown_cnt,
                }
            )
    return [item["el"] for item in picked_items], truncated_zones


def _format_raw_element_line(
    el: dict[str, Any],
    *,
    centers: dict[str, Any],
    viewport_w: int,
    viewport_h: int,
    coord_space: str,
    is_v32: bool,
) -> str:
    ref = str(el.get("ref") or "").strip()
    role = str(el.get("role") or "button").strip()
    name = str(el.get("name") or el.get("tag") or "").replace('"', "'").strip()
    flags: list[str] = []
    if el.get("disabled"):
        flags.append("disabled")
    if el.get("inDialog"):
        flags.append("in_dialog")
    if el.get("inNavigation"):
        flags.append("in_nav")
    if is_v32 and el.get("highlighted"):
        flags.append("highlighted")
    if is_v32 and isinstance(el.get("containerBadgeDelta"), list) and el["containerBadgeDelta"]:
        badges = ", ".join(str(b) for b in el["containerBadgeDelta"][:2])
        flags.append(f'+badge="{badges}"')
    if is_v32 and str(el.get("source") or "").lower() == "ocr":
        flags.append("canvas_target")
    if el.get("value") not in (None, ""):
        flags.append(f"val={el['value']}")

    bbox = el.get("bbox")
    c_pt = centers.get(ref)
    if str(coord_space or "").strip().lower() == "pixel":
        if isinstance(bbox, dict) and any(k in bbox for k in ("x", "y", "width", "height")):
            bx = float(bbox.get("x") or 0.0)
            by = float(bbox.get("y") or 0.0)
            bw = float(bbox.get("width") or 0.0)
            bh = float(bbox.get("height") or 0.0)
            cx, cy = _convert_point_to_coord_space(
                bx + bw / 2.0,
                by + bh / 2.0,
                viewport_w=viewport_w,
                viewport_h=viewport_h,
                coord_space="pixel",
                source_is_norm1000=False,
            )
        elif isinstance(c_pt, (list, tuple)) and len(c_pt) == 2:
            cx, cy = _convert_point_to_coord_space(
                float(c_pt[0]),
                float(c_pt[1]),
                viewport_w=viewport_w,
                viewport_h=viewport_h,
                coord_space="pixel",
                source_is_norm1000=True,
            )
        else:
            cx, cy = 0, 0
    else:
        if isinstance(c_pt, (list, tuple)) and len(c_pt) == 2:
            cx, cy = _convert_point_to_coord_space(
                float(c_pt[0]),
                float(c_pt[1]),
                viewport_w=viewport_w,
                viewport_h=viewport_h,
                coord_space="norm1000",
                source_is_norm1000=True,
            )
        else:
            bbox_d = bbox if isinstance(bbox, dict) else {}
            bx = float(bbox_d.get("x") or 0.0)
            by = float(bbox_d.get("y") or 0.0)
            bw = float(bbox_d.get("width") or 0.0)
            bh = float(bbox_d.get("height") or 0.0)
            cx, cy = _convert_point_to_coord_space(
                bx + bw / 2.0,
                by + bh / 2.0,
                viewport_w=viewport_w,
                viewport_h=viewport_h,
                coord_space="norm1000",
                source_is_norm1000=False,
            )

    if is_v32:
        flag_str = f" ({', '.join(flags)})" if flags else ""
        region = f" in({el['regionHint']})" if el.get("regionHint") else ""
        return f'{ref} [{role}] "{name}"{flag_str}{region} @{cx},{cy}'
    legacy_flags = [f"({f})" for f in flags] if flags else ["in(main)"]
    return f'{ref} [{role}] "{name}" {" ".join(legacy_flags)} @{cx},{cy}'


def _render_raw_elements_block_detailed(
    obs_snap: dict[str, Any],
    *,
    coord_space: str | None = None,
    prompt_mode: str = "v1",
    max_enabled: int | None = None,
    min_per_zone: int | None = None,
    max_disabled: int | None = None,
) -> dict[str, Any]:
    """Render `elements[]` with unified `coord_space`, zone budgeting (`v3.2`), and separated actionable vs visible refs."""
    is_v32 = str(prompt_mode or "").strip().lower() == "v3.2"
    eff_cs = str(coord_space or ("pixel" if is_v32 else "norm1000")).strip().lower()
    vp = obs_snap.get("viewport") or {}
    vw = max(1, int(vp.get("width") or 1280))
    vh = max(1, int(vp.get("height") or 800))
    centers = obs_snap.get("elementsNormalizedCenters") or {}

    raw_elements = [el for el in (obs_snap.get("elements") or []) if isinstance(el, dict) and str(el.get("ref") or "").strip()]
    enabled_els = [el for el in raw_elements if not el.get("disabled")]
    disabled_els = [el for el in raw_elements if el.get("disabled")]

    truncated_zones: list[dict[str, Any]] = []
    rendered: list[str] = []
    actionable_refs: list[str] = []
    visible_refs: list[str] = []
    elem_map: dict[str, str] = {}

    if is_v32:
        eff_max_enabled = int(
            max_enabled
            if max_enabled is not None
            else (obs_snap.get("maxElementLinesEnabled") or _DEFAULT_MAX_ELEMENT_LINES_ENABLED)
        )
        eff_min_per_zone = int(
            min_per_zone
            if min_per_zone is not None
            else (obs_snap.get("minElementsPerZone") or _DEFAULT_MIN_ELEMENTS_PER_ZONE)
        )
        eff_max_disabled = int(
            max_disabled
            if max_disabled is not None
            else (obs_snap.get("maxElementLinesDisabled") if obs_snap.get("maxElementLinesDisabled") is not None else _DEFAULT_MAX_ELEMENT_LINES_DISABLED)
        )
        diff_prev = obs_snap.get("diffFromPrevious") or {}
        recorded_refs_raw = obs_snap.get("actionableRefs") or obs_snap.get("renderedRefs")
        if isinstance(recorded_refs_raw, list) and recorded_refs_raw:
            recorded_ref_set = {str(r).strip() for r in recorded_refs_raw if str(r).strip()}
            selected_enabled = [el for el in enabled_els if str(el["ref"]).strip() in recorded_ref_set]
            # Preserve exact zone truncation summary when subset was recorded
            if len(selected_enabled) < len(enabled_els):
                by_z_tot: dict[str, int] = {}
                by_z_shown: dict[str, int] = {}
                for el in enabled_els:
                    z = _classify_element_zone(el, vw, vh)
                    by_z_tot[z] = by_z_tot.get(z, 0) + 1
                for el in selected_enabled:
                    z = _classify_element_zone(el, vw, vh)
                    by_z_shown[z] = by_z_shown.get(z, 0) + 1
                truncated_zones = [
                    {"zone": z, "shownCount": by_z_shown.get(z, 0), "totalCount": tot, "hiddenCount": tot - by_z_shown.get(z, 0)}
                    for z, tot in sorted(by_z_tot.items(), key=lambda kv: _get_zone_order_rank(kv[0]))
                    if tot > by_z_shown.get(z, 0)
                ]
            else:
                truncated_zones = []
        else:
            selected_enabled, truncated_zones = select_zone_budgeted_elements_py(
                enabled_els,
                added_elements=diff_prev.get("addedElements") or (),
                changed_elements=diff_prev.get("changedElements") or (),
                viewport_w=vw,
                viewport_h=vh,
                max_enabled=eff_max_enabled,
                min_per_zone=eff_min_per_zone,
            )
        for el in selected_enabled:
            ref = str(el["ref"]).strip()
            rendered.append(
                _format_raw_element_line(
                    el, centers=centers, viewport_w=vw, viewport_h=vh, coord_space=eff_cs, is_v32=True
                )
            )
            actionable_refs.append(ref)
            visible_refs.append(ref)
            elem_map[ref] = str(el.get("name") or "")
        for tz in truncated_zones:
            rendered.append(
                f'... (+{tz["hiddenCount"]} more enabled in zone "{tz["zone"]}" — call ui.inspect_zone {{"zone":"{tz["zone"]}"}})'
            )
        for el in disabled_els[: max(0, eff_max_disabled)]:
            ref = str(el["ref"]).strip()
            rendered.append(
                _format_raw_element_line(
                    el, centers=centers, viewport_w=vw, viewport_h=vh, coord_space=eff_cs, is_v32=True
                )
            )
            visible_refs.append(ref)
            elem_map[ref] = str(el.get("name") or "")
    else:
        for el in raw_elements:
            ref = str(el["ref"]).strip()
            rendered.append(
                _format_raw_element_line(
                    el, centers=centers, viewport_w=vw, viewport_h=vh, coord_space=eff_cs, is_v32=False
                )
            )
            if not el.get("disabled"):
                actionable_refs.append(ref)
            visible_refs.append(ref)
            elem_map[ref] = str(el.get("name") or "")

    return {
        "rendered": rendered,
        "actionable_refs": actionable_refs,
        "visible_refs": visible_refs,
        "elem_map": elem_map,
        "truncated_zones": truncated_zones,
        "enabled_total": len(enabled_els),
        "disabled_total": len(disabled_els),
    }


def _render_raw_elements_block(
    obs_snap: dict[str, Any],
    *,
    coord_space: str | None = None,
    prompt_mode: str = "v1",
) -> tuple[list[str], list[str], dict[str, str]]:
    """Render `elements[]` from `atomic_raw_turn.v1` (backward-compatible 3-tuple wrapper)."""
    is_v32 = str(prompt_mode or "").strip().lower() == "v3.2"
    det = _render_raw_elements_block_detailed(obs_snap, coord_space=coord_space, prompt_mode=prompt_mode)
    refs_out = det["actionable_refs"] if is_v32 else det["visible_refs"]
    return det["rendered"], refs_out, det["elem_map"]


def _sort_attempts_monotonic(raw_attempts: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order `llmAttempts` monotonically without EVER inverting missing `attemptIndex` before an earlier attempt (`P0-1`).

    - When EVERY element carries a valid positive integer `attemptIndex`, sort by `(attemptIndex, original_pos)`.
    - When ANY element is missing/non-integer `attemptIndex` (e.g. `[3, None, 5]`), assign monotonic backfill
      (`running_max + 1` -> `[3, 4, 5]`) and preserve strict original relative order so a later unindexed call
      can NEVER jump ahead of an earlier call and leak future receipts!
    """
    items = [a for a in raw_attempts if isinstance(a, dict)]
    if len(items) <= 1:
        return items
    explicit: list[int | None] = []
    for a in items:
        raw_i = a.get("attemptIndex")
        explicit.append(int(raw_i) if isinstance(raw_i, int) and not isinstance(raw_i, bool) and raw_i > 0 else None)
    if all(x is not None for x in explicit):
        return [
            att
            for _, att in sorted(
                enumerate(items),
                key=lambda pair: (int(explicit[pair[0]] or 1), pair[0]),
            )
        ]
    # Mixed present/missing `attemptIndex`: NEVER backfill with `pos + 1` (which inverts `[3, None, 5]` -> `[2, 3, 5]`).
    # Keep exact monotonic positional sequence!
    return items


def _attempts_up_to(turn: dict[str, Any], attempt: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Return ONLY `attempt` and strictly earlier attempts with monotonic positional & index isolation (`P0-1`).

    Even under mixed explicit + missing `attemptIndex` values, NEVER includes elements positioned after `attempt`
    and NEVER synthesizes low indices for unindexed elements that could pull in later attempts!
    """
    raw_atts = [a for a in (turn.get("llmAttempts") or ()) if isinstance(a, dict)]

    def _explicit_idx(a: dict[str, Any]) -> int | None:
        raw_i = a.get("attemptIndex")
        return int(raw_i) if isinstance(raw_i, int) and not isinstance(raw_i, bool) and raw_i > 0 else None

    if attempt is None:
        if not raw_atts:
            return []
        # If every attempt has an explicit integer attemptIndex, pick the single minimum; otherwise strictly position 0!
        exp_indices = [_explicit_idx(a) for a in raw_atts]
        if all(x is not None for x in exp_indices):
            ordered = sorted(enumerate(raw_atts), key=lambda p: (int(exp_indices[p[0]] or 1), p[0]))
            return [ordered[0][1]]
        return [raw_atts[0]]

    cur_idx = _explicit_idx(attempt)
    cur_pos: int | None = None
    for pos, a in enumerate(raw_atts):
        if a is attempt:
            cur_pos = pos
            break

    # Strict positional prefix cutoff: when `attempt` is in `raw_atts`, NEVER inspect any `pos > cur_pos`!
    if cur_pos is not None:
        out: list[dict[str, Any]] = [attempt]
        prior: list[tuple[int, int, dict[str, Any]]] = []
        for pos in range(cur_pos - 1, -1, -1):
            a = raw_atts[pos]
            a_exp = _explicit_idx(a)
            if cur_idx is not None and a_exp is not None and a_exp > cur_idx:
                continue
            sort_k = a_exp if a_exp is not None else (pos + 1)
            prior.append((sort_k, pos, a))
        prior.sort(key=lambda p: (p[0], p[1]), reverse=True)
        out.extend(a for _, _, a in prior)
        return out

    # `attempt` not by identity in `raw_atts`: without explicit index, return ONLY `[attempt]`;
    # with explicit index, ONLY include attempts carrying an EXPLICIT `attemptIndex < cur_idx` (never unindexed elements!).
    if cur_idx is None:
        return [attempt]
    out = [attempt]
    prior_explicit: list[tuple[int, int, dict[str, Any]]] = []
    for pos, a in enumerate(raw_atts):
        a_exp = _explicit_idx(a)
        if a_exp is not None and a_exp < cur_idx:
            prior_explicit.append((a_exp, pos, a))
    prior_explicit.sort(key=lambda p: (p[0], p[1]), reverse=True)
    out.extend(a for _, _, a in prior_explicit)
    return out


def _extract_raw_turn_goal(turn: dict[str, Any], *, attempt: dict[str, Any] | None = None) -> str:
    """Recover the authoritative session goal from structured fields or recorded attempt `<= current` `systemPrompt`."""
    for cand in (
        turn.get("effectiveGoal"),
        (turn.get("evalBefore") or {}).get("goal"),
        turn.get("goal"),
    ):
        txt = str(cand or "").strip()
        if txt:
            return txt
    for att in _attempts_up_to(turn, attempt):
        sys_p = str(att.get("systemPrompt") or "")
        m_sys = _SYSTEM_GOAL_LINE_RE.search(sys_p)
        if m_sys and m_sys.group(1).strip():
            return m_sys.group(1).strip()
        usr_p = str(att.get("userPrompt") or "")
        m_usr = _SYSTEM_GOAL_LINE_RE.search(usr_p)
        if m_usr and m_usr.group(1).strip():
            return m_usr.group(1).strip()
    return str(turn.get("gameId") or "Advance objective cleanly.").strip()


def _extract_forbidden_patterns(turn: dict[str, Any], *, attempt: dict[str, Any] | None = None) -> list[str]:
    """Recover `safetyPolicy.forbiddenTextPatterns` from structured turn metadata or recorded `<= current` `systemPrompt`."""
    raw_list = (turn.get("safetyPolicy") or {}).get("forbiddenTextPatterns")
    if not isinstance(raw_list, list):
        raw_list = turn.get("forbiddenTextPatterns")
    if isinstance(raw_list, list):
        out = [str(p).strip() for p in raw_list if str(p).strip() and str(p).strip().lower() != "none"]
        if out:
            return out
    for att in _attempts_up_to(turn, attempt):
        sys_p = str(att.get("systemPrompt") or "")
        m = _SYSTEM_FORBIDDEN_PATTERNS_RE.search(sys_p)
        if m:
            toks = [t.strip() for t in m.group(1).split(",") if t.strip() and t.strip().lower() != "none"]
            if toks:
                return toks
    return []


def _extract_progress_advisory(turn: dict[str, Any], attempt: dict[str, Any] | None = None) -> str:
    """Prefer real runtime `progressAdvisory` recorded on the current/prior attempt (`<= currentAttemptIndex`, `P0-1`)."""
    for cand in ((attempt or {}).get("progressAdvisory"), turn.get("progressAdvisory")):
        txt = str(cand or "").strip()
        if txt:
            return txt
    for att in _attempts_up_to(turn, attempt):
        u_p = str(att.get("userPrompt") or "")
        m = _PROGRESS_ADVISORY_BLOCK_RE.search(u_p)
        if m and m.group(1).strip():
            return m.group(1).strip()
    return ""


def _compose_working_memory_section(
    turn: dict[str, Any],
    *,
    max_chars: int = _DEFAULT_MAX_MEMORY_DIGEST_CHARS,
    strip_mrs_directives: bool = True,
) -> str:
    """Preserve full layered `workingMemoryDigest` with strip-before-compress (`P0-2`) and whole-rule budgeting (`P2-1`)."""
    recent = [
        f"s{a.get('stepIndex')}: {a.get('label')} ({a.get('outcome')})"
        for a in (turn.get("recentActions") or [])[-4:]
        if isinstance(a, dict)
    ]
    raw_wm = str(turn.get("workingMemoryDigest") or "").strip()
    wm = strip_mrs_overlay_blocks(raw_wm) if (strip_mrs_directives and raw_wm) else raw_wm
    if wm == "(empty)":
        wm = ""
    reg_macro_ids = [
        str(m.get("macroId") or "").strip()
        for m in (turn.get("registeredMacros") or [])
        if isinstance(m, dict) and str(m.get("macroId") or "").strip()
    ]

    blocks: list[str] = []
    if wm and wm != "Memory disabled for bare baseline." and wm != "(empty)":
        if recent and "recent actions" not in wm.lower():
            blocks.extend(recent)
        blocks.append(wm)
    elif recent:
        blocks.extend(recent)

    joined = "\n".join(blocks).strip()
    if reg_macro_ids:
        missing_macros = [mid for mid in reg_macro_ids if mid not in joined]
        if missing_macros:
            macro_line = f"Registered Macros: [{', '.join(reg_macro_ids)}]"
            joined = f"{joined}\n{macro_line}".strip() if joined else macro_line

    if not joined:
        return "(empty)"
    if len(joined) <= max_chars:
        return joined

    # Layered budget compression (`P0-2` + `P2-1`):
    # 1. MRS transient overlays were ALREADY stripped above via explicit persisted-section boundaries.
    # 2. Only promote explicit persisted priority sections / persisted rule bullets (NEVER orphan `[Verified Target/Key]`!).
    # 3. Pack whole atomic rule/anchor lines within `max_chars` (never cut mid-rule or mid-anchor!).
    priority_prefixes = (
        "[registered macros]",
        "registered macros:",
        "available macros:",
        "[saved checkpoints]",
        "[objective",
        "[lead ledger]",
        "[timeline",
        "[narrative",
        "[meta-branch",
        "[learned rules]",
        "learned rules:",
        "[rules]",
        "rules:",
    )
    priority_section_headers = (
        "learned rules:",
        "[learned rules]",
        "rules:",
        "[rules]",
        "[saved checkpoints]",
        "[registered macros]",
        "learned workflow macros",
    )
    all_lines = joined.splitlines()
    keep_tail: list[str] = []
    body_lines: list[str] = []
    in_priority_section = False
    for ln in all_lines:
        stripped = ln.strip()
        low = stripped.lower()
        low_bullet = low[2:].lstrip() if low.startswith("- ") else low
        if any(m in low for m in _MRS_DIRECTIVE_MARKERS):
            in_priority_section = False
            continue
        if not stripped:
            in_priority_section = False
            body_lines.append(ln)
            continue
        is_prio_header = any(low.startswith(h) for h in priority_section_headers)
        if is_prio_header:
            in_priority_section = True
            keep_tail.append(ln)
            continue
        is_persisted_verified_entry = bool(
            (in_priority_section or _PERSISTENT_WM_BULLET_RE.match(stripped))
            and (("[verified target:" in low) or ("[verified key:" in low))
        )
        is_direct_prio = (
            any(low_bullet.startswith(pref) for pref in priority_prefixes)
            or "macroid" in low
            or "[macro]" in low
            or is_persisted_verified_entry
        )
        if is_direct_prio:
            keep_tail.append(ln)
        elif in_priority_section and (stripped.startswith("- ") or len(ln) > len(ln.lstrip(" \t"))):
            keep_tail.append(ln)
        else:
            in_priority_section = False
            body_lines.append(ln)

    # Atomic whole-entry packing for `keep_tail` (`P2-1`): prioritize persisted Verified-anchor rules first,
    # never splitting a rule or `[Verified Target/Key]` anchor mid-string!
    if keep_tail:
        packed_tail: list[str] = []
        used_tail = 0
        # Preserve original order of lines that fit atomically; if total exceeds budget, keep headers + Verified rules first
        full_tail_str = "\n".join(keep_tail).strip()
        if len(full_tail_str) <= max_chars:
            tail_str = full_tail_str
        else:
            # Two-pass whole-line selection: pass 1 marks essential lines (headers + verified-anchor rules), pass 2 fills remaining whole lines
            selected_idx: set[int] = set()
            for pass_kind in ("verified", "other"):
                for idx_l, ln in enumerate(keep_tail):
                    if idx_l in selected_idx:
                        continue
                    low_l = ln.strip().lower()
                    is_hdr = any(low_l.startswith(h) for h in priority_section_headers)
                    is_ver = ("[verified target:" in low_l) or ("[verified key:" in low_l)
                    if pass_kind == "verified" and not (is_hdr or is_ver):
                        continue
                    cand_indices = sorted(selected_idx | {idx_l})
                    cand_str = "\n".join(keep_tail[k] for k in cand_indices).strip()
                    if len(cand_str) <= max_chars:
                        selected_idx.add(idx_l)
            packed_tail = [keep_tail[k] for k in sorted(selected_idx)]
            tail_str = "\n".join(packed_tail).strip()
            used_tail = len(tail_str)
    else:
        tail_str = ""
        used_tail = 0

    if tail_str and len(tail_str) >= max_chars:
        return tail_str
    rem_budget = max(0, max_chars - len(tail_str) - (1 if tail_str else 0))
    # P2-1: Strictly atomic whole-line packing for ordinary `body_lines` as well — NEVER character-slice
    # an oversized line mid-text (`first_ln[:rem_budget]` completely removed; oversized lines are skipped whole!).
    head_parts: list[str] = []
    used = 0
    for ln in body_lines:
        if rem_budget <= 0:
            break
        add_len = len(ln) + (1 if head_parts else 0)
        if used + add_len > rem_budget:
            continue
        head_parts.append(ln)
        used += add_len
    head_str = "\n".join(head_parts).strip()
    if head_str and tail_str:
        return f"{head_str}\n{tail_str}"
    return tail_str or head_str or "(empty)"


def _build_raw_turn_user_prompt(
    *,
    turn: dict[str, Any],
    is_pixel: bool,
    enable_thinking: bool,
    rendered_elems: Sequence[str],
    scratchpad_override: Sequence[str] | None = None,
    include_dual_frame: bool = False,
    extra_image_count: int = 0,
    prompt_mode: str = "v1",
    surface_mode: str | None = None,
    coord_space: str | None = None,
    attempt: dict[str, Any] | None = None,
    enabled_total: int | None = None,
    disabled_total: int | None = None,
) -> str:
    is_v32 = str(prompt_mode or "").strip().lower() == "v3.2"
    obs_b = turn.get("observationBefore") or {}
    eff_surface = str(surface_mode or ("pixel" if is_pixel else _resolve_raw_surface_mode(obs_b))).strip().lower()
    if is_pixel:
        eff_surface = "pixel"
    eff_cs = str(coord_space or ("pixel" if is_v32 else "norm1000")).strip().lower()
    vp = obs_b.get("viewport") or {}
    vw = int(vp.get("width") or (240 if is_pixel else 1280))
    vh = int(vp.get("height") or (160 if is_pixel else 800))
    diff_prev = obs_b.get("diffFromPrevious") or {}
    pixel_diff = diff_prev.get("pixelDiffRatio")
    changed = bool(diff_prev.get("changed", True))
    h_str = str(obs_b.get("surfaceHash") or ("px-frame" if is_pixel else "rev-dom"))
    active_dlg = bool(obs_b.get("hasActiveDialog"))
    has_canvas = bool(obs_b.get("hasCanvas", is_pixel or eff_surface == "mixed"))
    wm_section = _compose_working_memory_section(turn)

    diag_block = ""
    if is_v32:
        real_adv = _extract_progress_advisory(turn, attempt=attempt)
        if real_adv:
            diag_block = real_adv
        else:
            raw_open_diag = turn.get("openDiagnosisBefore")
            open_diag = raw_open_diag if _is_active_diagnosis(raw_open_diag) else None
            if open_diag:
                summary_line = str(open_diag.get("summary") or "Recent actions did not advance canonical game state.").strip()
                diag_block = f"Advisory Progress Feedback: {summary_line}"
    else:
        raw_open_diag = turn.get("openDiagnosisBefore")
        open_diag = raw_open_diag if _is_active_diagnosis(raw_open_diag) else None
        if open_diag:
            hyps = open_diag.get("hypotheses") or [{}]
            hyp_id = str((hyps[0] or {}).get("hypothesisId") or "hyp")
            failed = ", ".join(str(x) for x in (open_diag.get("failedApproachSignatures") or []))
            diag_block = "\n".join(
                [
                    "OPEN DIAGNOSTIC ASSESSMENT:",
                    f"- diagnosisId: {open_diag.get('diagnosisId')}",
                    f"- hypothesisId: {hyp_id}",
                    f"- diagnosticKind: {open_diag.get('diagnosticKind')}",
                    f"- summary: {open_diag.get('summary')}",
                    f"- failedApproachSignatures: {failed}",
                    "- correctionRequirements: Include valid decisionAudit with changedApproach=true and avoid forbidden signatures.",
                ]
            )

    sp = list(scratchpad_override) if scratchpad_override is not None else list(turn.get("toolScratchpad") or [])
    vis_blocks = [
        f"[{b.get('region') or 'text'}] {str(b.get('text') or '').strip()}"
        for b in (obs_b.get("visibleTextBlocks") or [])[:16]
        if str(b.get("text") or "").strip()
    ]
    goal = _extract_raw_turn_goal(turn, attempt=attempt)
    esc_kind = turn.get("escalationKind")
    step_idx = int(turn.get("stepIndex") or 1)
    total_img_tags = (2 if include_dual_frame else 1) + max(0, int(extra_image_count))
    img_tags = "<image>" * total_img_tags

    if is_pixel:
        keys = [str(k) for k in (obs_b.get("availableKeys") or ["up", "down", "left", "right", "a", "b", "start", "select"])]
        diff_line = f"changed={str(changed).lower()}"
        if pixel_diff is not None:
            diff_line += f" | pixelDiffPrev={float(pixel_diff):.4f}"
        parts = [
            img_tags,
            f"Goal: {goal}",
            f"Step {step_idx} | mode=pixel | hash={h_str} | viewport={vw}x{vh} | activeDialog={str(active_dlg).lower()} | hasCanvas={str(has_canvas).lower()}",
            "Frame Pair: Image 1 = previous frame, Image 2 = current frame." if include_dual_frame else "",
            f"Escalation: {esc_kind} — triggered by surface feedback." if (enable_thinking and esc_kind) else "",
            diag_block,
            f"Surface Diff Since Previous Step:\n{diff_line}",
            ("Visible Text:\n" + "\n".join(vis_blocks)) if vis_blocks else "",
            f"Working Memory:\n{wm_section}",
            f"Available Hardware Keys: [{', '.join(keys)}]",
            ("Tool Scratchpad (this turn):\n" + "\n".join(sp)) if sp else "",
            (
                "Thinking Mode: ENABLED (Tier 2 deliberation). Reason concisely in <=3 bullets inside <think>...</think> (180..750 chars), then output strict JSON."
                if enable_thinking
                else "Fast Mode: Tier 1 direct decision. Output strict JSON directly without <think>."
            ),
        ]
        return "\n\n".join(p for p in parts if p)

    enabled_cnt = (
        int(enabled_total)
        if enabled_total is not None
        else sum(1 for el in (obs_b.get("elements") or []) if isinstance(el, dict) and not el.get("disabled"))
    )
    disabled_cnt = (
        int(disabled_total)
        if disabled_total is not None
        else sum(1 for el in (obs_b.get("elements") or []) if isinstance(el, dict) and el.get("disabled"))
    )
    coord_suffix = " | coords=norm_0_1000" if eff_cs == "norm1000" else ""
    diff_line = f"changed={str(changed).lower()}"
    if pixel_diff is not None:
        diff_line += f" | pixelDiffPrev={float(pixel_diff):.4f}"
    empty_elem_hint = (
        "(none — use click(x,y)/drag on visual coordinates, press_key, wait, or capture zoomed screenshot)"
        if eff_surface == "mixed"
        else "(none)"
    )
    mixed_keys = [str(k).strip() for k in (obs_b.get("availableKeys") or []) if str(k).strip()]
    parts = [
        img_tags,
        f"Goal: {goal}",
        f"Step {step_idx} | mode={eff_surface} | hash={h_str} | viewport={vw}x{vh} | activeDialog={str(active_dlg).lower()} | hasCanvas={str(has_canvas).lower()}{coord_suffix}",
        f"Escalation: {esc_kind} — branching or diagnostic check." if (enable_thinking and esc_kind) else "",
        diag_block,
        f"Surface Diff Since Previous Step:\n{diff_line}",
        ("Visible Text:\n" + "\n".join(vis_blocks)) if vis_blocks else "",
        f"Working Memory:\n{wm_section}",
        f"Interactive Elements ({enabled_cnt} enabled, {disabled_cnt} disabled):\n" + ("\n".join(rendered_elems) if rendered_elems else empty_elem_hint),
        f"Available Hardware Keys: [{', '.join(mixed_keys)}]" if (eff_surface == "mixed" and mixed_keys) else "",
        ("Tool Scratchpad (this turn):\n" + "\n".join(sp)) if sp else "",
        (
            "Thinking Mode: ENABLED (Tier 2 deliberation). Reason concisely in <=3 bullets inside <think>...</think> (180..750 chars), then output strict JSON."
            if enable_thinking
            else "Fast Mode: Tier 1 direct decision. Output strict JSON directly without <think>."
        ),
    ]
    return "\n\n".join(p for p in parts if p)


def _format_raw_attempt_reply(
    *,
    attempt: dict[str, Any],
    turn: dict[str, Any],
    expect_think: bool,
    element_names_by_ref: dict[str, str] | None = None,
    allowed_episode_place_ids: Sequence[str] | set[str] | None = None,
    mem_sanitize_stats: dict[str, int] | None = None,
    prompt_mode: str = "v1",
    allow_chosen_thought_fallback: bool | None = None,
    coord_space: str | None = None,
    viewport: tuple[int, int] | None = None,
) -> str:
    is_v32 = str(prompt_mode or "").strip().lower() == "v3.2"
    eff_cs = str(coord_space or ("pixel" if is_v32 else "norm1000")).strip().lower()
    phase = str(attempt.get("phase") or "").strip().lower()
    allow_fallback = (
        bool(allow_chosen_thought_fallback)
        if allow_chosen_thought_fallback is not None
        else (phase in ("accepted_act", "accepted_macro", ""))
    )

    raw = str(attempt.get("rawOutput") or "").strip()
    th_m = _THINK_RE.search(raw)
    body = _THINK_RE.sub("", raw).strip()
    try:
        dec = json.loads(body) if body.startswith("{") else dict(attempt.get("parsedDecision") or {})
    except ValueError:
        dec = dict(attempt.get("parsedDecision") or {})
    if not isinstance(dec, dict) or not dec:
        return raw
    if is_v32:
        dec = dict(dec)
        dec.pop("decisionAudit", None)
    if dec.get("mode") == "act" and isinstance(dec.get("action"), dict):
        act = dict(dec["action"])
        has_ptr_coords = any(k in act for k in ("x", "y", "fromX", "fromY", "toX", "toY"))
        if eff_cs == "norm1000" and has_ptr_coords:
            if allow_fallback and isinstance(turn.get("normalizedAction"), dict):
                norm_act = turn["normalizedAction"]
                act.update({k: v for k, v in norm_act.items() if k in ("x", "y", "fromX", "fromY", "toX", "toY")})
            elif viewport is not None and viewport[0] > 0 and viewport[1] > 0:
                vw, vh = viewport
                if isinstance(act.get("x"), (int, float)) and isinstance(act.get("y"), (int, float)):
                    nx, ny = _convert_point_to_coord_space(
                        float(act["x"]), float(act["y"]), viewport_w=vw, viewport_h=vh, coord_space="norm1000", source_is_norm1000=False
                    )
                    act["x"], act["y"] = nx, ny
                if isinstance(act.get("fromX"), (int, float)) and isinstance(act.get("fromY"), (int, float)):
                    nfx, nfy = _convert_point_to_coord_space(
                        float(act["fromX"]), float(act["fromY"]), viewport_w=vw, viewport_h=vh, coord_space="norm1000", source_is_norm1000=False
                    )
                    act["fromX"], act["fromY"] = nfx, nfy
                if isinstance(act.get("toX"), (int, float)) and isinstance(act.get("toY"), (int, float)):
                    ntx, nty = _convert_point_to_coord_space(
                        float(act["toX"]), float(act["toY"]), viewport_w=vw, viewport_h=vh, coord_space="norm1000", source_is_norm1000=False
                    )
                    act["toX"], act["toY"] = ntx, nty
            dec = {**dec, "action": act}
        dec = dict(dec)
        if allow_fallback:
            dec.setdefault("goalStatus", str(turn.get("chosenGoalStatus") or "in_progress"))
            dec.setdefault("rationale", str(turn.get("chosenRationale") or "Execute action."))
        else:
            dec.setdefault("goalStatus", "in_progress")
            dec.setdefault("rationale", "Execute action.")
            dec.setdefault("memoryNotes", [])
    if phase in ("accepted_act", "accepted_macro"):
        # V2-14: Force-overwrite `memoryNotes` from runtime-approved `memoryNotesWritten` (never keep rejected LLM proposals!)
        approved_notes = turn.get("memoryNotesWritten")
        dec = dict(dec)
        dec["memoryNotes"] = list(approved_notes) if isinstance(approved_notes, list) else []
    if "memoryNotes" in dec:
        clean_notes, mstats = sanitize_memory_notes_transient_refs(
            dec.get("memoryNotes"),
            element_names_by_ref=element_names_by_ref,
            allowed_episode_place_ids=allowed_episode_place_ids,
        )
        dec = {**dec, "memoryNotes": clean_notes}
        if mem_sanitize_stats is not None:
            mem_sanitize_stats["memory_notes_ref_rewritten"] = (
                mem_sanitize_stats.get("memory_notes_ref_rewritten", 0) + mstats["rewritten"]
            )
            mem_sanitize_stats["memory_notes_ref_dropped"] = (
                mem_sanitize_stats.get("memory_notes_ref_dropped", 0) + mstats["dropped_unrewritable"]
            )
    js = json.dumps(dec, ensure_ascii=False)
    if expect_think:
        if th_m:
            th_raw = th_m.group(1).strip()
        elif attempt.get("thought"):
            th_raw = str(attempt.get("thought") or "").strip()
        elif allow_fallback:
            th_raw = str(turn.get("chosenThought") or "").strip()
        else:
            th_raw = ""
        th = compress_concise_think(
            th_raw,
            str(dec.get("rationale") or ""),
            obs_hint="",
            action_summary=str(dec.get("action") or dec.get("capability") or ""),
        )
        return f"<think>{th}</think>\n{js}"
    return js


def _file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _resolve_local_media_path(raw_path: Any, run_dir: Path, sc_dir: Path) -> Path | None:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    p = Path(raw_path.strip())
    if p.is_file():
        return p
    for base in (sc_dir, run_dir):
        cand = base / raw_path.strip()
        if cand.is_file():
            return cand
    return None


def _resolve_attempt_produced_zoom_image(attempt: dict[str, Any], run_dir: Path, sc_dir: Path) -> Path | None:
    """Resolve a local zoom crop image produced by a `ui.screenshot(region=...)` tool attempt."""
    for key in ("zoomImagePath", "toolZoomImagePath", "outputImagePath", "artifactPath", "zoomPath", "screenshotPath"):
        res = _resolve_local_media_path(attempt.get(key), run_dir, sc_dir)
        if res is not None:
            return res
    summary = str(attempt.get("toolOutputSummary") or "").strip()
    if summary:
        json_idx = summary.find("{")
        if json_idx >= 0:
            try:
                obj = json.loads(summary[json_idx:])
                if isinstance(obj, dict):
                    for key in ("zoomImagePath", "zoomPath", "screenshotPath", "imagePath", "path", "file"):
                        res = _resolve_local_media_path(obj.get(key), run_dir, sc_dir)
                        if res is not None:
                            return res
            except ValueError:
                pass
        m_img = re.search(r'([A-Za-z]:\\[^\s"\'<>|]+?\.(?:png|jpg|jpeg|webp)|(?:/|\.\.?/)?[^\s"\'<>|]+?\.(?:png|jpg|jpeg|webp))', summary, re.I)
        if m_img:
            res = _resolve_local_media_path(m_img.group(1), run_dir, sc_dir)
            if res is not None:
                return res
    return None


def _collect_attempt_declared_zoom_images(attempt: dict[str, Any], run_dir: Path, sc_dir: Path) -> list[Path]:
    """Collect any explicit pre-attached zoom image paths recorded in an attempt manifest."""
    out: list[Path] = []
    seen: set[Path] = set()
    for key in ("turnZoomImagePaths", "zoomImagePaths", "imageManifest"):
        val = attempt.get(key)
        if not isinstance(val, list):
            continue
        for item in val:
            if isinstance(item, dict):
                role = str(item.get("frameRole") or "").strip().lower()
                if role and role not in ("zoom", "crop", "tool_zoom"):
                    continue
                raw_p = item.get("path") or item.get("imagePath")
            else:
                raw_p = item
            p = _resolve_local_media_path(raw_p, run_dir, sc_dir)
            if p is not None and p not in seen:
                seen.add(p)
                out.append(p)
    return out


def _scratchpad_line_matches_query(line: str, query: str) -> bool:
    """Return True if a narrative search scratchpad line explicitly matches `query` (or has no query field)."""
    q = str(query or "").strip()
    if not q:
        return True
    m_q = re.search(r'"query"\s*:\s*"([^"]+)"', str(line or ""))
    if m_q:
        return m_q.group(1).strip().lower() == q.lower()
    return q.lower() in str(line or "").lower()


def _scratchpad_line_matches_call_id(line: str, call_id: str) -> bool:
    """Strict primary-key JSON & exact token-boundary `call_id` matching (`P0-1`).

    1. If the line embeds any JSON object (`{...}`), compares ONLY against primary keys
       (`callId` / `toolCallId` / `call_id`). If JSON object(s) exist with NO primary key
       (e.g. only `{"previousCallId":"c1"}`), returns `False` immediately (NEVER falls back!).
    2. Strips all non-primary call-id attributes (`previousCallId` / `prevCallId` / `parentCallId` /
       `priorCallId` / `lastCallId`) before checking primary key-value fields (`callId=...`).
    3. Only when NO JSON object and NO non-primary/primary call-id attribute exists at all,
       checks strict token boundaries on the remaining line.
    """
    cid = str(call_id or "").strip()
    if not cid:
        return False
    ln = str(line or "")

    # 1) Parse embedded JSON object(s): if any JSON dict exists, require an explicit primary call-id key!
    decoder = json.JSONDecoder()
    pos = 0
    saw_json_dict = False
    while True:
        brace = ln.find("{", pos)
        if brace < 0:
            break
        try:
            obj, end = decoder.raw_decode(ln, brace)
            if isinstance(obj, dict):
                saw_json_dict = True
                for pk in ("callId", "toolCallId", "call_id"):
                    if pk in obj and obj[pk] is not None and str(obj[pk]).strip():
                        return str(obj[pk]).strip() == cid
            pos = max(brace + 1, end)
        except ValueError:
            pos = brace + 1
    if saw_json_dict:
        # Line carried structured JSON with NO primary `callId`/`toolCallId`/`call_id` (e.g. only `previousCallId`):
        # NEVER fall back to scanning raw text!
        return False

    # 2) Strip non-primary call-id KV pairs (`previousCallId`, `prevCallId`, `parentCallId`, etc.) before primary/fallback scan
    non_primary_kv_re = re.compile(
        r"""(?<![A-Za-z0-9_])["']?(?:previous|prev|parent|prior|last)_?(?:tool_?)?call_?id["']?\s*[:=]\s*["']?[A-Za-z0-9_.:-]+["']?""",
        re.I,
    )
    ln_clean, non_primary_removed = non_primary_kv_re.subn(" ", ln)

    # 3) Explicit primary key-value attribute (`callId=...` or `"callId": "..."`)
    m_kv = re.search(
        r"""(?<![A-Za-z0-9_])["']?(?:callId|toolCallId|call_id)["']?\s*[:=]\s*["']?([A-Za-z0-9_.:-]+)["']?""",
        ln_clean,
        re.I,
    )
    if m_kv:
        return m_kv.group(1).strip() == cid

    if non_primary_removed > 0:
        # Line explicitly named `previousCallId`/`prevCallId`/`parentCallId` without any primary `callId` -> fail closed!
        return False

    # 4) Fallback: strict alphanumeric/underscore/hyphen token boundary (only when no JSON or call-id key exists)
    return re.search(rf"(?<![A-Za-z0-9_-]){re.escape(cid)}(?![A-Za-z0-9_-])", ln_clean) is not None


def _extract_scratchpad_attempt_index(line: str) -> int | None:
    """Extract explicit positive integer `attemptIndex` / `attempt_index` from a scratchpad receipt line (`P0-1`)."""
    ln = str(line or "")
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        brace = ln.find("{", pos)
        if brace < 0:
            break
        try:
            obj, end = decoder.raw_decode(ln, brace)
            if isinstance(obj, dict):
                for pk in ("attemptIndex", "attempt_index"):
                    raw_v = obj.get(pk)
                    if isinstance(raw_v, int) and not isinstance(raw_v, bool) and raw_v > 0:
                        return int(raw_v)
                    if isinstance(raw_v, str) and raw_v.strip().isdigit() and int(raw_v.strip()) > 0:
                        return int(raw_v.strip())
            pos = max(brace + 1, end)
        except ValueError:
            pos = brace + 1
    m_kv = re.search(
        r"""(?<![A-Za-z0-9_])["']?(?:attemptIndex|attempt_index)["']?\s*[:=]\s*["']?(\d+)["']?""",
        ln,
        re.I,
    )
    if m_kv:
        val = int(m_kv.group(1))
        return val if val > 0 else None
    return None


def advance_causal_scratchpad_strict(
    *,
    attempt: dict[str, Any],
    phase: str,
    turn_scratchpad: Sequence[str],
    sp_cursor: int,
    remaining_same_cap_calls: int | None = None,
) -> tuple[list[str], list[str], int, bool]:
    """Advance per-attempt causal scratchpad strictly AFTER an attempt runs with unique attribution (`P0-1`).

    Priority:
    1. Attempt-owned `toolOutputSummary` / `toolReceipt` / `toolResultSummary` (never steals another attempt's receipt).
    2. Explicit `callId` / `toolCallId` binding inside `turn_scratchpad[sp_cursor:]`.
    3. Exact current cursor `turn_scratchpad[sp_cursor]` ONLY (verifying capability, query, non-ambiguous
       cardinality, AND exact `attemptIndex` parity whenever the receipt carries an explicit `attemptIndex`!).

    Returns `(added_scratchpad_lines, added_tool_receipts, next_cursor, attributed_ok)`.
    """
    added_sp: list[str] = []
    added_receipts: list[str] = []
    next_cursor = sp_cursor

    if phase == "tool_call":
        dec = attempt.get("parsedDecision") if isinstance(attempt.get("parsedDecision"), dict) else {}
        cap = str(attempt.get("toolCapability") or dec.get("capability") or "").strip()
        cap_marker = f"[{cap}]".lower() if cap else ""
        inp = dec.get("input") if isinstance(dec.get("input"), dict) else {}
        req_query = str(inp.get("query") or "").strip() if cap == "memory.search_narrative" else ""
        call_id = str(attempt.get("callId") or attempt.get("toolCallId") or "").strip()
        raw_att_idx = attempt.get("attemptIndex")
        cur_att_idx = int(raw_att_idx) if isinstance(raw_att_idx, int) and not isinstance(raw_att_idx, bool) and raw_att_idx > 0 else None

        # Priority 1: Attempt-owned independent receipt ALWAYS takes precedence over shared turn scratchpad!
        own_summary = str(
            attempt.get("toolOutputSummary")
            or attempt.get("toolReceipt")
            or attempt.get("toolResultSummary")
            or ""
        ).strip()
        if own_summary:
            # P0-1: Even on attempt-owned `toolReceipt` / `toolOutputSummary`, enforce explicit `attemptIndex`
            # consistency so attempt 1 can NEVER adopt an own-receipt explicitly stamped with `attemptIndex=2`!
            own_att_idx = _extract_scratchpad_attempt_index(own_summary)
            if own_att_idx is not None:
                if cur_att_idx is not None and own_att_idx != cur_att_idx:
                    return [], [], next_cursor, False
                if cur_att_idx is None and own_att_idx > (next_cursor + 1):
                    return [], [], next_cursor, False
            line = own_summary if own_summary.lower().startswith("tool [") else f"Tool [{cap or 'tool'}] => {own_summary}"
            added_sp.append(line)
            added_receipts.append(line)
            # Advance cursor ONLY if current slot explicitly corresponds to this exact call
            if next_cursor < len(turn_scratchpad):
                cur_line = turn_scratchpad[next_cursor]
                cur_low = cur_line.lower()
                line_att_idx = _extract_scratchpad_attempt_index(cur_line)
                att_idx_ok = True
                if line_att_idx is not None:
                    if cur_att_idx is not None:
                        att_idx_ok = line_att_idx == cur_att_idx
                    else:
                        att_idx_ok = line_att_idx <= (next_cursor + 1)
                same_call = att_idx_ok and (
                    (call_id and _scratchpad_line_matches_call_id(cur_line, call_id))
                    or (own_summary[:40].lower() in cur_low)
                    or (
                        (not cap_marker or cap_marker in cur_low)
                        and (not req_query or _scratchpad_line_matches_query(cur_line, req_query))
                    )
                )
                if same_call:
                    next_cursor += 1
            return added_sp, added_receipts, next_cursor, True

        # Priority 2: Explicit exact-boundary callId match inside remaining turn_scratchpad (`P0-1`: never `call-1` in `call-10`,
        # AND still enforce explicit `attemptIndex` consistency if the receipt carries `attemptIndex`!)
        if call_id:
            for j in range(next_cursor, len(turn_scratchpad)):
                if _scratchpad_line_matches_call_id(turn_scratchpad[j], call_id):
                    matched = turn_scratchpad[j]
                    line_att_idx = _extract_scratchpad_attempt_index(matched)
                    if line_att_idx is not None:
                        if cur_att_idx is not None and line_att_idx != cur_att_idx:
                            continue
                        if cur_att_idx is None and line_att_idx > (j + 1):
                            continue
                    added_sp.append(matched)
                    added_receipts.append(matched)
                    return added_sp, added_receipts, j + 1, True
            return [], [], next_cursor, False

        # Priority 3: Exact current cursor ONLY (no unsafe forward scan by capability!)
        if next_cursor >= len(turn_scratchpad):
            return [], [], next_cursor, False

        # Guard against missing intermediate receipt (e.g., calls A & B where turn_scratchpad only kept B's receipt!)
        if remaining_same_cap_calls is not None and cap_marker:
            rem_cap_lines = sum(1 for ln in turn_scratchpad[next_cursor:] if cap_marker in ln.lower())
            if rem_cap_lines < remaining_same_cap_calls:
                return [], [], next_cursor, False

        cur_line = turn_scratchpad[next_cursor]
        cur_low = cur_line.lower()
        # P0-1: When receipt carries an explicit `attemptIndex` (e.g., out-of-order `[2, 1]`),
        # STRICTLY refuse to let attempt 1 consume a future receipt (`line_att_idx != cur_att_idx`)!
        line_att_idx = _extract_scratchpad_attempt_index(cur_line)
        if line_att_idx is not None:
            if cur_att_idx is not None and line_att_idx != cur_att_idx:
                return [], [], next_cursor, False
            if cur_att_idx is None and line_att_idx > (next_cursor + 1):
                return [], [], next_cursor, False

        cap_ok = (cap_marker in cur_low) if cap_marker else cur_low.startswith("tool [")
        query_ok = _scratchpad_line_matches_query(cur_line, req_query) if req_query else True
        if cap_ok and query_ok:
            added_sp.append(cur_line)
            added_receipts.append(cur_line)
            return added_sp, added_receipts, next_cursor + 1, True
        return [], [], next_cursor, False

    if phase in ("tool_blocked", "parse_failed", "audit_rejected"):
        if next_cursor < len(turn_scratchpad) and not turn_scratchpad[next_cursor].lower().startswith("tool ["):
            added_sp.append(turn_scratchpad[next_cursor])
            next_cursor += 1
    return added_sp, added_receipts, next_cursor, True


def _advance_causal_scratchpad(
    *,
    attempt: dict[str, Any],
    phase: str,
    turn_scratchpad: Sequence[str],
    sp_cursor: int,
    remaining_same_cap_calls: int | None = None,
) -> tuple[list[str], list[str], int]:
    """Backward-compatible wrapper over `advance_causal_scratchpad_strict` (`P0-1`) forwarding `remaining_same_cap_calls`."""
    added_sp, added_receipts, next_cursor, _ = advance_causal_scratchpad_strict(
        attempt=attempt,
        phase=phase,
        turn_scratchpad=turn_scratchpad,
        sp_cursor=sp_cursor,
        remaining_same_cap_calls=remaining_same_cap_calls,
    )
    return added_sp, added_receipts, next_cursor


def _extract_raw_turn_samples(
    run_dirs: Sequence[Path],
    out_dir: Path,
    *,
    stats: dict[str, int],
    enable_dual_frame: bool = False,
    prompt_mode: str = "v1",
    outcome_gate: bool | None = None,
    filter_reversible_fidget: bool | None = None,
    losing_records_out: list[dict[str, Any]] | None = None,
    coord_space: str | None = None,
    max_enabled_elements: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Consume lossless `sft_raw_turns.jsonl` (`atomic_raw_turn.v1`) traces into causally isolated SFT samples & real On-Policy DPO pairs."""
    is_v32 = str(prompt_mode or "").strip().lower() == "v3.2"
    eff_outcome_gate = is_v32 if outcome_gate is None else bool(outcome_gate)
    eff_fidget_filter = is_v32 if filter_reversible_fidget is None else bool(filter_reversible_fidget)
    eff_coord_space = str(coord_space or ("pixel" if is_v32 else "norm1000")).strip().lower()

    sft_samples: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, Any]] = []
    seen_files: set[Path] = set()

    for run_dir in run_dirs:
        if not run_dir.is_dir():
            continue
        run_id = run_dir.name
        run_sum_p = run_dir / "summary.json"
        run_summary = json.loads(run_sum_p.read_text(encoding="utf-8")) if run_sum_p.is_file() else None
        for raw_path in sorted(run_dir.glob("*/sft_raw_turns.jsonl")):
            resolved_p = raw_path.resolve()
            if resolved_p in seen_files or not raw_path.is_file() or raw_path.stat().st_size == 0:
                continue
            seen_files.add(resolved_p)
            sc_dir = raw_path.parent
            sc_id = sc_dir.name
            ep_sum_p = sc_dir / "summary.json"
            ep_summary = json.loads(ep_sum_p.read_text(encoding="utf-8")) if ep_sum_p.is_file() else None
            turns = [
                json.loads(ln)
                for ln in raw_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if ln.strip()
            ]
            gate = evaluate_episode_outcome_gate(
                turns,
                episode_summary=ep_summary,
                run_summary=run_summary,
                scenario_id=sc_id,
            )
            fidget_map = detect_reversible_ui_fidget_steps(turns) if (eff_fidget_filter or losing_records_out is not None) else {}

            if eff_outcome_gate and not gate["allow_sft_positive"]:
                stats["skipped_outcome_gate_episodes"] = stats.get("skipped_outcome_gate_episodes", 0) + 1
                stats["skipped_outcome_gate_turns"] = stats.get("skipped_outcome_gate_turns", 0) + len(turns)
                if losing_records_out is not None:
                    for idx_l, t_l in enumerate(turns):
                        cp_act = (t_l.get("chosenPayload") or {}).get("action")
                        act_l = cp_act if isinstance(cp_act, dict) and cp_act.get("op") else t_l.get("normalizedAction")
                        if isinstance(act_l, dict) and act_l.get("op"):
                            obs_bl = t_l.get("observationBefore") or {}
                            surf_l = _resolve_raw_surface_mode(obs_bl)
                            losing_records_out.append(
                                {
                                    "game_id": str(t_l.get("gameId") or surf_l),
                                    "surface": surf_l,
                                    "action": act_l,
                                    "label": _extract_turn_action_label(t_l),
                                    "rationale": str(t_l.get("chosenRationale") or ""),
                                    "fidget_reason": fidget_map.get(idx_l),
                                    "episode_outcome": gate["episode_outcome"],
                                    "episode_score": gate["score"],
                                }
                            )
                continue

            prev_before_img: Path | None = None
            prev_before_is_dark = False
            prev_before_sha1: str | None = None
            for t_idx, turn in enumerate(turns):
                if turn.get("schemaVersion") != "atomic_raw_turn.v1" and "observationBefore" not in turn:
                    continue
                img_src = _resolve_step_screenshot(run_dir, sc_dir, {"screenshotPath": turn.get("beforeScreenshotPath")})
                if img_src is None or not img_src.is_file():
                    stats["skipped_missing_image"] += 1
                    prev_before_img = None
                    prev_before_is_dark = False
                    prev_before_sha1 = None
                    continue

                obs_b = turn.get("observationBefore") or {}
                curr_is_dark = bool((obs_b.get("frameMetrics") or {}).get("isDarkFrame"))
                curr_sha1 = _file_sha1(img_src)

                if eff_fidget_filter and t_idx in fidget_map:
                    stats["skipped_reversible_fidget"] = stats.get("skipped_reversible_fidget", 0) + 1
                    if losing_records_out is not None:
                        cp_act = (turn.get("chosenPayload") or {}).get("action")
                        act_l = cp_act if isinstance(cp_act, dict) and cp_act.get("op") else turn.get("normalizedAction")
                        if isinstance(act_l, dict) and act_l.get("op"):
                            surf_l = _resolve_raw_surface_mode(obs_b)
                            losing_records_out.append(
                                {
                                    "game_id": str(turn.get("gameId") or surf_l),
                                    "surface": surf_l,
                                    "action": act_l,
                                    "label": _extract_turn_action_label(turn),
                                    "rationale": str(turn.get("chosenRationale") or ""),
                                    "fidget_reason": fidget_map[t_idx],
                                    "episode_outcome": "reversible_fidget",
                                    "episode_score": gate["score"],
                                }
                            )
                    prev_before_img = img_src
                    prev_before_is_dark = curr_is_dark
                    prev_before_sha1 = curr_sha1
                    continue

                surface_mode = _resolve_raw_surface_mode(obs_b)
                is_pixel = surface_mode == "pixel"
                vp = obs_b.get("viewport") or {}
                vw = max(1, int(vp.get("width") or (240 if is_pixel else 1280)))
                vh = max(1, int(vp.get("height") or (160 if is_pixel else 800)))

                turn_budget_max = max_enabled_elements
                if turn_budget_max is None and isinstance(turn.get("tuning"), dict):
                    b_cfg = turn["tuning"].get("budgets")
                    if isinstance(b_cfg, dict) and isinstance(b_cfg.get("maxElementLinesEnabled"), int):
                        turn_budget_max = b_cfg["maxElementLinesEnabled"]

                elem_detail = _render_raw_elements_block_detailed(
                    obs_b,
                    coord_space=eff_coord_space,
                    prompt_mode=prompt_mode,
                    max_enabled=turn_budget_max,
                )
                rendered_elems = elem_detail["rendered"]
                actionable_refs = elem_detail["actionable_refs"]
                visible_refs = elem_detail["visible_refs"]
                elem_map = elem_detail["elem_map"]
                truncated_zones = elem_detail["truncated_zones"]
                expose_inspect_zone = bool(is_v32 and (not is_pixel) and len(truncated_zones) > 0)

                run_policy = turn.get("runPolicy") if isinstance(turn.get("runPolicy"), dict) else None
                goal_text = _extract_raw_turn_goal(turn)
                forbidden_patterns = _extract_forbidden_patterns(turn)
                obs_keys = [str(k).strip() for k in (obs_b.get("availableKeys") or []) if str(k).strip()]

                if is_v32:
                    sys_prompt, allowed_caps = build_atomic_system_prompt_v32(
                        surface_mode=surface_mode,
                        run_policy=run_policy,
                        expose_inspect_zone=expose_inspect_zone,
                        expose_narrative_search=True,
                        forbidden_patterns=forbidden_patterns,
                        available_keys=obs_keys or None,
                        goal=goal_text,
                    )
                else:
                    sys_prompt = ATOMIC_PIXEL_SYSTEM_PROMPT if is_pixel else ATOMIC_DOM_SYSTEM_PROMPT
                    allowed_caps = None

                img_sha256_prefix = hashlib.sha256(img_src.read_bytes()).hexdigest()[:24]
                rel_img = f"images/atomic/raw_{run_id}/{sc_id}/{img_sha256_prefix}_{img_src.name}"
                _link_or_copy(img_src, out_dir / rel_img)

                session_id = str(turn.get("sessionId") or f"{run_id}:{sc_id}")
                grp = f"raw:{session_id}"
                game_id = str(turn.get("gameId") or surface_mode)
                step_idx = int(turn.get("stepIndex") or (t_idx + 1))
                raw_open_diag = turn.get("openDiagnosisBefore")
                open_diag = None if is_v32 else (raw_open_diag if _is_active_diagnosis(raw_open_diag) else None)
                forbidden = list((open_diag or {}).get("failedApproachSignatures") or ())
                is_achieved = is_verified_goal_completion(turn)

                raw_attempts = [a for a in (turn.get("llmAttempts") or []) if isinstance(a, dict)]
                sorted_attempts = _sort_attempts_monotonic(raw_attempts)
                turn_scratchpad = [str(x).strip() for x in (turn.get("toolScratchpad") or []) if str(x).strip()]
                sp_cursor = 0
                running_scratchpad: list[str] = []
                running_tool_receipts: list[str] = []
                running_zoom_imgs: list[str] = []

                rej_phases = ("tool_blocked", "parse_failed") if is_v32 else ("audit_rejected", "tool_blocked", "parse_failed")
                accepted_samples: list[tuple[dict[str, Any], str, str, dict[str, Any], list[str], list[str], list[str], bool]] = []
                rejected_records: list[tuple[dict[str, Any], str, list[str], list[str], list[str], bool]] = []

                for att_pos, att in enumerate(sorted_attempts):
                    phase = str(att.get("phase") or "").strip()
                    visible_sp = list(running_scratchpad)
                    visible_tool_receipts = list(running_tool_receipts)
                    visible_zoom_imgs = list(running_zoom_imgs)

                    for z_path in _collect_attempt_declared_zoom_images(att, run_dir, sc_dir):
                        z_sha256_prefix = hashlib.sha256(z_path.read_bytes()).hexdigest()[:24]
                        z_rel = f"images/atomic/raw_{run_id}/{sc_id}/{z_sha256_prefix}_{z_path.name}"
                        _link_or_copy(z_path, out_dir / z_rel)
                        if z_rel not in visible_zoom_imgs:
                            visible_zoom_imgs.append(z_rel)

                    expect_think = bool(att.get("enableThinking"))
                    use_dual = bool(
                        enable_dual_frame
                        and is_pixel
                        and expect_think
                        and prev_before_img is not None
                        and prev_before_img.is_file()
                        and (not prev_before_is_dark)
                        and (not curr_is_dark)
                        and prev_before_img != img_src
                        and prev_before_sha1 != curr_sha1
                    )
                    imgs_list = [rel_img]
                    if use_dual:
                        prev_sha256_prefix = hashlib.sha256(prev_before_img.read_bytes()).hexdigest()[:24]
                        prev_rel = f"images/atomic/raw_{run_id}/{sc_id}/{prev_sha256_prefix}_{prev_before_img.name}"
                        _link_or_copy(prev_before_img, out_dir / prev_rel)
                        imgs_list = [prev_rel, rel_img]
                    for z_rel in visible_zoom_imgs:
                        if z_rel not in imgs_list:
                            imgs_list.append(z_rel)
                    extra_img_count = len(imgs_list) - (2 if use_dual else 1)

                    u_text = _build_raw_turn_user_prompt(
                        turn=turn,
                        is_pixel=is_pixel,
                        surface_mode=surface_mode,
                        enable_thinking=expect_think,
                        rendered_elems=rendered_elems,
                        scratchpad_override=visible_sp,
                        include_dual_frame=use_dual,
                        extra_image_count=extra_img_count,
                        coord_space=eff_coord_space,
                        prompt_mode=prompt_mode,
                        attempt=att,
                        enabled_total=elem_detail["enabled_total"],
                        disabled_total=elem_detail["disabled_total"],
                    )

                    if phase in rej_phases:
                        rejected_records.append(
                            (att, u_text, visible_sp, visible_tool_receipts, list(imgs_list), use_dual)
                        )

                    if phase in ("tool_call", "accepted_act", "accepted_macro"):
                        declared_keys = (
                            [k.lower() for k in obs_keys]
                            or extract_declared_keys_from_prompt(u_text)
                        )
                        reg_macros = sorted(extract_registered_macros_from_prompt(u_text))
                        grounded_places = extract_grounded_place_ids_from_prompt(u_text)
                        reply = _format_raw_attempt_reply(
                            attempt=att,
                            turn=turn,
                            expect_think=expect_think,
                            element_names_by_ref=elem_map if (not is_pixel and elem_map) else None,
                            allowed_episode_place_ids=grounded_places,
                            mem_sanitize_stats=stats,
                            prompt_mode=prompt_mode,
                            allow_chosen_thought_fallback=(phase in ("accepted_act", "accepted_macro")),
                            coord_space=eff_coord_space,
                            viewport=(vw, vh),
                        )
                        need_audit = bool((not is_v32) and open_diag and phase in ("accepted_act", "accepted_macro"))
                        vr = validate_atomic_sft_reply(
                            reply,
                            valid_refs=actionable_refs if not is_pixel else None,
                            expect_think=expect_think,
                            require_audit=need_audit,
                            forbidden_signatures=forbidden if need_audit else (),
                            element_names_by_ref=elem_map if (not is_pixel and elem_map) else None,
                            strict_json=True,
                            declared_keys=declared_keys if is_pixel else (declared_keys if obs_keys else None),
                            registered_macros=reg_macros,
                            forbid_transient_memory_refs=True,
                            allowed_episode_place_ids=grounded_places,
                            prompt_mode=prompt_mode if is_v32 else None,
                            allowed_capabilities=allowed_caps,
                            coord_space=eff_coord_space,
                            viewport=(vw, vh),
                        )
                        if not vr["ok"]:
                            stats["skipped_validation_fail"] += 1
                            if vr.get("declared_key_violation"):
                                stats["skipped_declared_key_violation"] = stats.get("skipped_declared_key_violation", 0) + 1
                            if vr.get("hallucinated_macro_id"):
                                stats["skipped_hallucinated_macro_id"] = stats.get("skipped_hallucinated_macro_id", 0) + 1
                            if vr.get("disallowed_capability"):
                                stats["skipped_disallowed_capability"] = stats.get("skipped_disallowed_capability", 0) + 1
                        else:
                            if phase == "tool_call":
                                cat = "tool_discipline"
                                subkind = "raw_tool_call"
                            elif is_achieved and phase in ("accepted_act", "accepted_macro"):
                                cat = "goal_achieved"
                                subkind = f"raw_goal_achieved_{surface_mode}"
                            elif need_audit:
                                cat = "decision_audit"
                                subkind = f"raw_audit_{'px' if is_pixel else surface_mode}"
                            elif visible_tool_receipts:
                                cat = "tool_discipline"
                                subkind = "raw_post_tool_act"
                            else:
                                cat = f"{'tier2' if expect_think else 'tier1'}_{surface_mode}"
                                subkind = "raw_step_dual" if use_dual else "raw_step"
                            sample = _make_sample(
                                system_prompt=sys_prompt,
                                user_text=u_text,
                                assistant_reply=reply,
                                images=imgs_list,
                                meta={
                                    "stage": "atomic_v4",
                                    "source": "raw_turn_v1",
                                    "prompt_format_version": "v3.2" if is_v32 else prompt_mode,
                                    "diagnostic_policy": "advisory_progress" if is_v32 else "legacy",
                                    "episode_outcome": gate["episode_outcome"],
                                    "episode_score": gate["score"],
                                    "category": cat,
                                    "subkind": subkind,
                                    "surface": surface_mode,
                                    "coord_space": eff_coord_space,
                                    "viewport": [vw, vh],
                                    "tier": "tier2_escalated" if expect_think else "tier1_direct",
                                    "game_id": game_id,
                                    "run_id": run_id,
                                    "scenario_id": sc_id,
                                    "step_index": step_idx,
                                    "attempt_index": int(att.get("attemptIndex") or 1),
                                    "think_chars": vr["think_chars"],
                                    "valid_refs": (actionable_refs if is_v32 else visible_refs) if not is_pixel else None,
                                    "actionable_refs": actionable_refs if not is_pixel else None,
                                    "visible_refs": visible_refs if not is_pixel else None,
                                    "allowed_capabilities": allowed_caps,
                                    "truncated_zones": truncated_zones if truncated_zones else None,
                                    "element_names_by_ref": elem_map if not is_pixel else None,
                                    "require_audit": need_audit,
                                    "forbidden_signatures": forbidden if need_audit else (),
                                    "group_key": grp,
                                },
                            )
                            sft_samples.append(sample)
                            if phase in ("accepted_act", "accepted_macro"):
                                accepted_samples.append(
                                    (sample, reply, phase, att, visible_sp, visible_tool_receipts, list(imgs_list), use_dual)
                                )

                    # Strictly AFTER processing `att`, advance causal scratchpad & zoom crop state with exact remaining_same_cap_calls (`P0-1`).
                    rem_same_cap: int | None = None
                    if phase == "tool_call":
                        _dec_cur = att.get("parsedDecision") if isinstance(att.get("parsedDecision"), dict) else {}
                        _cap_cur = str(att.get("toolCapability") or _dec_cur.get("capability") or "").strip().lower()
                        if _cap_cur:
                            rem_same_cap = sum(
                                1
                                for a2 in sorted_attempts[att_pos:]
                                if str(a2.get("phase") or "").strip() == "tool_call"
                                and str(
                                    a2.get("toolCapability")
                                    or (a2.get("parsedDecision") if isinstance(a2.get("parsedDecision"), dict) else {}).get("capability")
                                    or ""
                                ).strip().lower()
                                == _cap_cur
                            )
                    added_sp, added_receipts, sp_cursor = _advance_causal_scratchpad(
                        attempt=att,
                        phase=phase,
                        turn_scratchpad=turn_scratchpad,
                        sp_cursor=sp_cursor,
                        remaining_same_cap_calls=rem_same_cap,
                    )
                    running_scratchpad.extend(added_sp)
                    running_tool_receipts.extend(added_receipts)

                    if phase == "tool_call":
                        dec = att.get("parsedDecision") if isinstance(att.get("parsedDecision"), dict) else {}
                        cap = str(att.get("toolCapability") or dec.get("capability") or "").strip()
                        if cap == "ui.screenshot":
                            z_src = _resolve_attempt_produced_zoom_image(att, run_dir, sc_dir)
                            if z_src is not None and z_src.is_file():
                                z_rel = f"images/atomic/raw_{run_id}/{sc_id}/{z_src.name}"
                                _link_or_copy(z_src, out_dir / z_rel)
                                if z_rel not in running_zoom_imgs:
                                    running_zoom_imgs.append(z_rel)

                # Real On-Policy DPO pairs from rejected attempts vs accepted attempt ONLY when causal context matches!
                if rejected_records and accepted_samples:
                    (
                        chosen_sample,
                        chosen_reply,
                        _,
                        _chosen_att,
                        _chosen_sp,
                        chosen_tool_receipts,
                        chosen_imgs,
                        _chosen_dual,
                    ) = accepted_samples[-1]
                    matched_rej = None
                    for rec in rejected_records:
                        _r_att, _r_user, _r_sp, r_tool_receipts, r_imgs, _r_dual = rec
                        if r_tool_receipts != chosen_tool_receipts or r_imgs != chosen_imgs:
                            continue
                        matched_rej = rec
                        break
                    if matched_rej is None:
                        stats["skipped_dpo_causal_mismatch"] = stats.get("skipped_dpo_causal_mismatch", 0) + 1
                    else:
                        rej_att, pre_err_user, _rej_sp, _rej_receipts, rej_imgs, _rej_dual = matched_rej
                        rej_raw = str(rej_att.get("rawOutput") or "").strip()
                        if is_v32:
                            rej_raw = strip_legacy_audit_from_reply(rej_raw)
                        if rej_raw and rej_raw != chosen_reply.strip():
                            dpo_pairs.append(
                                {
                                    "messages": [
                                        {"role": "system", "content": sys_prompt},
                                        {"role": "user", "content": pre_err_user},
                                        {"role": "assistant", "content": chosen_reply},
                                    ],
                                    "rejected_response": rej_raw,
                                    "images": list(rej_imgs),
                                    "sash_meta": {
                                        "stage": "atomic_v4_1_raw_dpo",
                                        "source": "on_policy_rejection",
                                        "prompt_format_version": "v3.2" if is_v32 else prompt_mode,
                                        "diagnostic_policy": "advisory_progress" if is_v32 else "legacy",
                                        "dpo_kind": str(rej_att.get("phase")),
                                        "rejection_reasons": list(rej_att.get("rejectionReasons") or []),
                                        "surface": surface_mode,
                                        "coord_space": eff_coord_space,
                                        "category": chosen_sample["sash_meta"]["category"],
                                        "game_id": game_id,
                                        "group_key": grp,
                                    },
                                }
                            )

                prev_before_img = img_src
                prev_before_is_dark = curr_is_dark
                prev_before_sha1 = curr_sha1

    return sft_samples, dpo_pairs


def pack_atomic_v4_dataset(
    *,
    pixel_runs: Sequence[Path | str],
    web_runs: Sequence[Path | str],
    out_dir: Path | str,
    sash_dir: Path | str | None = None,
    max_sash_replay: int = 360,
    sash_stage1_ratio: float = 0.5,
    sash_val_max: int = 0,
    muvluv_runs_root: Path | str | Sequence[Path | str] | None = None,
    max_muvluv_samples: int = 220,
    exclude_muvluv_runs: Sequence[str] = ("run-20261202-225313",),
    walkthrough_dbs: Sequence[Path | str] = (),
    max_walkthrough_samples: int = 0,
    walkthrough_coord_space: str = "pixel",
    max_pass_per_run: int = 4,
    max_toggle_per_run: int = 2,
    discipline_upsample: int = 2,
    dense_dom_elements: bool = False,
    enable_dual_frame: bool = False,
    v4_1_enhancements: bool = False,
    export_dpo_path: Path | str | None = None,
    include_synthetic_dpo: bool = False,
    prompt_mode: str = "v1",
    outcome_gate: bool | None = None,
    filter_reversible_fidget: bool | None = None,
    build_outcome_dpo: bool = False,
    val_ratio: float = 0.12,
    min_val_per_category: int = 0,
    seed: int = 42,
    pack_tar_path: Path | str | None = None,
) -> dict[str, Any]:
    """Build verified V4/V4.5 Pure-Atomic ms-swift train/val JSONLs, optional DPO JSONL, and TAR bundle."""
    is_v32 = str(prompt_mode or "").strip().lower() == "v3.2"
    eff_outcome_gate = is_v32 if outcome_gate is None else bool(outcome_gate)
    eff_fidget_filter = is_v32 if filter_reversible_fidget is None else bool(filter_reversible_fidget)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, int] = {
        "skipped_fallback": 0,
        "skipped_chrome_leak": 0,
        "skipped_rejected_or_wait": 0,
        "skipped_missing_image": 0,
        "skipped_unparsed_action": 0,
        "skipped_stalled_move": 0,
        "skipped_pass_cap": 0,
        "skipped_toggle_or_oscillation": 0,
        "skipped_validation_fail": 0,
        "skipped_outcome_gate_episodes": 0,
        "skipped_outcome_gate_turns": 0,
        "skipped_reversible_fidget": 0,
    }

    losing_records_for_dpo: list[dict[str, Any]] = []
    raw_sft_samples, raw_dpo_pairs = _extract_raw_turn_samples(
        [Path(p) for p in (*pixel_runs, *web_runs)],
        out_dir,
        stats=stats,
        enable_dual_frame=enable_dual_frame,
        prompt_mode=prompt_mode,
        outcome_gate=eff_outcome_gate,
        filter_reversible_fidget=eff_fidget_filter,
        losing_records_out=losing_records_for_dpo if (build_outcome_dpo or is_v32) else None,
    )
    completed_px: list[dict[str, Any]] = []
    pixel_samples, pivot_pairs = _extract_pixel_and_2048_samples(
        [Path(p) for p in pixel_runs],
        out_dir,
        stats=stats,
        enable_dual_frame=enable_dual_frame,
        v4_1_enhancements=v4_1_enhancements,
        completed_out=completed_px if v4_1_enhancements else None,
        outcome_gate=eff_outcome_gate,
        filter_reversible_fidget=eff_fidget_filter,
        prompt_mode=prompt_mode,
    )
    dom_samples, audit_seeds, dom_pivot_pairs = _extract_web_dom_samples(
        [Path(p) for p in web_runs],
        out_dir,
        max_pass_per_run=max(1, int(max_pass_per_run)),
        max_toggle_per_run=max(1, int(max_toggle_per_run)),
        stats=stats,
        dense_dom_elements=dense_dom_elements,
        v4_1_enhancements=v4_1_enhancements,
        outcome_gate=eff_outcome_gate,
        filter_reversible_fidget=eff_fidget_filter,
        prompt_mode=prompt_mode,
    )

    muvluv_samples: list[dict[str, Any]] = []
    if muvluv_runs_root and int(max_muvluv_samples) > 0:
        muvluv_samples = extract_muvluv_reroll_atomic_samples(
            muvluv_runs_root=muvluv_runs_root,
            out_dir=out_dir,
            max_samples=int(max_muvluv_samples),
            seed=int(seed),
            exclude_runs=exclude_muvluv_runs,
            stats=stats,
        )

    discipline_samples = _build_discipline_curriculum(
        pixel_samples=pixel_samples,
        dom_samples=dom_samples,
        pivot_pairs=pivot_pairs,
        audit_seeds=audit_seeds,
        out_dir=out_dir,
        dom_pivot_pairs=dom_pivot_pairs,
        muvluv_samples=muvluv_samples,
        completed_pixel_scenarios=completed_px,
        dense_dom_elements=dense_dom_elements,
        enable_dual_frame=enable_dual_frame,
        v4_1_enhancements=v4_1_enhancements,
        seed=int(seed),
    )

    sash_replay: list[dict[str, Any]] = []
    sash_val_extra: list[dict[str, Any]] = []
    train_ep_ids: set[str] = set()
    if sash_dir is not None:
        sdir = Path(sash_dir)
        s2_jsonl = sdir / "stage2_sash_train.jsonl"
        s1_jsonl = sdir / "stage1_instant_train.jsonl"
        ratio_s1 = max(0.0, min(1.0, float(sash_stage1_ratio))) if s1_jsonl.is_file() else 0.0
        target_s1 = int(round(int(max_sash_replay) * ratio_s1)) if s1_jsonl.is_file() else 0
        if s1_jsonl.is_file() and target_s1 > 0:
            sash_replay.extend(
                convert_sash_jsonl_to_atomic(
                    sash_jsonl=s1_jsonl,
                    sash_root=sdir,
                    out_dir=out_dir,
                    max_samples=target_s1,
                    seed=seed + 7,
                    group_prefix="sash",
                )
            )
        rem_s2 = max(0, int(max_sash_replay) - len(sash_replay))
        if s2_jsonl.is_file() and rem_s2 > 0:
            sash_replay.extend(
                convert_sash_jsonl_to_atomic(
                    sash_jsonl=s2_jsonl,
                    sash_root=sdir,
                    out_dir=out_dir,
                    max_samples=rem_s2,
                    seed=seed,
                    group_prefix="sash",
                )
            )
        train_ep_ids = {str((r.get("sash_meta") or {}).get("run_id") or "") for r in sash_replay}

        if int(sash_val_max) > 0:
            v2_jsonl = sdir / "stage2_sash_val.jsonl"
            v1_jsonl = sdir / "stage1_instant_val.jsonl"
            v_s1_target = int(round(int(sash_val_max) * ratio_s1)) if v1_jsonl.is_file() else 0
            v_s2_target = max(0, int(sash_val_max) - v_s1_target) if v2_jsonl.is_file() else 0
            cand_val: list[dict[str, Any]] = []
            if v1_jsonl.is_file() and v_s1_target > 0:
                cand_val.extend(
                    convert_sash_jsonl_to_atomic(
                        sash_jsonl=v1_jsonl,
                        sash_root=sdir,
                        out_dir=out_dir,
                        max_samples=v_s1_target * 2,
                        seed=seed + 29,
                        group_prefix="sash_val",
                    )
                )
            if v2_jsonl.is_file() and v_s2_target > 0:
                cand_val.extend(
                    convert_sash_jsonl_to_atomic(
                        sash_jsonl=v2_jsonl,
                        sash_root=sdir,
                        out_dir=out_dir,
                        max_samples=v_s2_target * 2,
                        seed=seed + 21,
                        group_prefix="sash_val",
                    )
                )
            for vr in cand_val:
                if len(sash_val_extra) >= int(sash_val_max):
                    break
                rid = str((vr.get("sash_meta") or {}).get("run_id") or "")
                if rid and rid in train_ep_ids:
                    continue
                sash_val_extra.append(vr)

    walkthrough_v2_samples: list[dict[str, Any]] = []
    for wt_db in walkthrough_dbs:
        wt_p = Path(wt_db)
        if not wt_p.is_file():
            continue
        rem_wt = max(0, int(max_walkthrough_samples) - len(walkthrough_v2_samples)) if int(max_walkthrough_samples) > 0 else 0
        if int(max_walkthrough_samples) > 0 and rem_wt <= 0:
            break
        walkthrough_v2_samples.extend(
            extract_walkthrough_db_atomic_samples(
                db_path=wt_p,
                out_dir=out_dir,
                outcome_gate=eff_outcome_gate,
                require_spectator_mask_for_ob=True,
                coord_space=walkthrough_coord_space,
                prompt_mode=prompt_mode,
                max_samples=rem_wt,
                stats=stats,
            )
        )

    all_unique = [
        *raw_sft_samples,
        *pixel_samples,
        *dom_samples,
        *discipline_samples,
        *muvluv_samples,
        *walkthrough_v2_samples,
        *sash_replay,
    ]
    if is_v32:
        # M6 `v3.2` (`advisory_progress`): abolish legacy `decision_audit` curriculum & strip any legacy audit boilerplate!
        all_unique = [
            convert_sample_to_v32(row)
            for row in all_unique
            if str((row.get("sash_meta") or {}).get("category") or "") != "decision_audit"
        ]
    train_unique, val_rows = _split_stratified_by_group(
        all_unique,
        val_ratio=float(val_ratio),
        seed=int(seed),
        min_val_per_category=int(min_val_per_category),
    )
    if sash_val_extra:
        train_gks = {str((r.get("sash_meta") or {}).get("group_key") or "") for r in train_unique}
        safe_sash_val = [
            vr for vr in sash_val_extra
            if str((vr.get("sash_meta") or {}).get("group_key") or "") not in train_gks
        ]
        sash_val_extra = safe_sash_val
        val_rows.extend(safe_sash_val)

    train_rows: list[dict[str, Any]] = []
    upsample = max(1, int(discipline_upsample))
    for row in train_unique:
        cat = str((row.get("sash_meta") or {}).get("category") or "")
        reps = upsample if cat in _DISCIPLINE_CATEGORIES else 1
        for _ in range(reps):
            train_rows.append(row)

    rng = random.Random(seed)
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    train_path = out_dir / "atomic_v4_train.jsonl"
    val_path = out_dir / "atomic_v4_val.jsonl"
    train_path.write_text(
        ("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n") if train_rows else "",
        encoding="utf-8",
    )
    val_path.write_text(
        ("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n") if val_rows else "",
        encoding="utf-8",
    )

    cat_counts_unique: dict[str, int] = {}
    cat_counts_train: dict[str, int] = {}
    cat_counts_val: dict[str, int] = {}
    op_counts_train: dict[str, int] = {}
    op_counts_val: dict[str, int] = {}
    game_counts_train: dict[str, int] = {}
    game_counts_val: dict[str, int] = {}
    subkind_counts_val: dict[str, int] = {}
    for row in all_unique:
        c = str((row.get("sash_meta") or {}).get("category") or "unknown")
        cat_counts_unique[c] = cat_counts_unique.get(c, 0) + 1
    for row in train_rows:
        meta = row.get("sash_meta") or {}
        c = str(meta.get("category") or "unknown")
        g = str(meta.get("game_id") or "unknown")
        op = _extract_reply_op_name(row["messages"][-1]["content"])
        cat_counts_train[c] = cat_counts_train.get(c, 0) + 1
        game_counts_train[g] = game_counts_train.get(g, 0) + 1
        op_counts_train[op] = op_counts_train.get(op, 0) + 1
    for row in val_rows:
        meta = row.get("sash_meta") or {}
        c = str(meta.get("category") or "unknown")
        g = str(meta.get("game_id") or "unknown")
        sk = str(meta.get("subkind") or "")
        op = _extract_reply_op_name(row["messages"][-1]["content"])
        cat_counts_val[c] = cat_counts_val.get(c, 0) + 1
        game_counts_val[g] = game_counts_val.get(g, 0) + 1
        op_counts_val[op] = op_counts_val.get(op, 0) + 1
        if sk:
            subkind_counts_val[sk] = subkind_counts_val.get(sk, 0) + 1

    dpo_rows: list[dict[str, Any]] = []
    dpo_jsonl_str: str | None = None
    outcome_dpo_count = 0
    if export_dpo_path is not None:
        val_gks = {str((r.get("sash_meta") or {}).get("group_key") or "") for r in val_rows}
        dpo_rows = [
            dp for dp in raw_dpo_pairs
            if str((dp.get("sash_meta") or {}).get("group_key") or "") not in val_gks
        ]
        if (build_outcome_dpo or is_v32) and losing_records_for_dpo:
            outcome_pairs = build_outcome_progress_dpo_from_samples(
                train_unique,
                losing_records_for_dpo,
                prompt_mode=prompt_mode,
                seed=int(seed),
                exclude_group_keys=val_gks,
            )
            outcome_dpo_count = len(outcome_pairs)
            dpo_rows.extend(outcome_pairs)
        if include_synthetic_dpo:
            syn_pairs = build_v4_dpo_pairs(train_unique, seed=int(seed))
            if is_v32:
                syn_pairs = [
                    convert_sample_to_v32(dp)
                    for dp in syn_pairs
                    if str((dp.get("sash_meta") or {}).get("dpo_kind") or "") != "audit_omitted_or_violated"
                ]
            dpo_rows.extend(syn_pairs)
        dpo_p = Path(export_dpo_path)
        dpo_p.parent.mkdir(parents=True, exist_ok=True)
        dpo_p.write_text(
            ("\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_rows) + "\n") if dpo_rows else "",
            encoding="utf-8",
        )
        dpo_jsonl_str = str(dpo_p)

    tar_bytes: int | None = None
    tar_out_str: str | None = None
    manifest: dict[str, Any] = {
        "exported_at": utc_now_iso(),
        "out_dir": str(out_dir),
        "prompt_mode": str(prompt_mode),
        "diagnostic_policy": "advisory_progress" if is_v32 else "legacy",
        "outcome_gate": eff_outcome_gate,
        "filter_reversible_fidget": eff_fidget_filter,
        "val_ratio": float(val_ratio),
        "min_val_per_category": int(min_val_per_category),
        "discipline_upsample": upsample,
        "v4_1_flags": {
            "dense_dom_elements": False,
            "enable_dual_frame": bool(enable_dual_frame),
            "v4_1_enhancements": bool(v4_1_enhancements),
            "sash_stage1_ratio": float(sash_stage1_ratio),
            "sash_val_max": int(sash_val_max),
            "include_synthetic_dpo": bool(include_synthetic_dpo),
            "build_outcome_dpo": bool(build_outcome_dpo or is_v32),
        },
        "counts": {
            "unique_total": len(all_unique),
            "train_unique": len(train_unique),
            "train_total": len(train_rows),
            "val_total": len(val_rows),
            "by_category_unique": cat_counts_unique,
            "by_category_train": cat_counts_train,
            "by_category_val": cat_counts_val,
            "by_op_train": op_counts_train,
            "by_op_val": op_counts_val,
            "by_game_train": game_counts_train,
            "by_game_val": game_counts_val,
            "by_subkind_val": subkind_counts_val,
            "raw_turn_sft_count": len(raw_sft_samples),
            "raw_dpo_pairs": len(raw_dpo_pairs),
            "outcome_progress_dpo_pairs": outcome_dpo_count,
            "muvluv_count": len(muvluv_samples),
            "walkthrough_v2_count": len(walkthrough_v2_samples),
            "sash_replay_count": len(sash_replay),
            "sash_val_count": len(sash_val_extra),
            "dpo_pairs": len(dpo_rows),
        },
        "filtering_stats": stats,
        "train_jsonl": str(train_path),
        "val_jsonl": str(val_path),
        "dpo_jsonl": dpo_jsonl_str,
    }
    manifest_path = out_dir / "atomic_v4_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    if pack_tar_path is not None:
        tar_p = Path(pack_tar_path)
        tar_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_tar = tar_p.with_name(f".{tar_p.name}.tmp")
        if tmp_tar.exists():
            tmp_tar.unlink()
        # NOTICE: Build TarInfo explicitly as REGTYPE so NTFS/POSIX hardlinked images
        # are always written as full non-zero regular files instead of LNKTYPE / size=0 entries.
        with tarfile.open(tmp_tar, "w") as tf:
            for item in sorted(out_dir.rglob("*")):
                if item.is_file():
                    st = item.stat()
                    ti = tarfile.TarInfo(name=item.relative_to(out_dir).as_posix())
                    ti.size = st.st_size
                    ti.mtime = int(st.st_mtime)
                    ti.mode = 0o644
                    ti.type = tarfile.REGTYPE
                    ti.linkname = ""
                    with item.open("rb") as fh:
                        tf.addfile(ti, fh)
        os.replace(tmp_tar, tar_p)
        tar_bytes = tar_p.stat().st_size
        tar_out_str = str(tar_p)
        manifest["bundle_tar"] = tar_out_str
        manifest["bundle_tar_bytes"] = tar_bytes
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return manifest


def _scale_visual_action_coords(
    action_obj: dict[str, Any],
    *,
    width: int,
    height: int,
    coord_space: str = "pixel",
) -> dict[str, Any]:
    """Scale `[0..1000]` normalized pointer action coords to pixel coords when `coord_space == 'pixel'`."""
    out = dict(action_obj)
    if str(coord_space or "pixel").strip().lower() != "pixel":
        return out
    if width <= 0 or height <= 0:
        return out

    def _px_x(v: Any) -> int:
        return max(0, min(width - 1, int(round((float(v) / 1000.0) * float(width)))))

    def _px_y(v: Any) -> int:
        return max(0, min(height - 1, int(round((float(v) / 1000.0) * float(height)))))

    op = str(out.get("op") or "").strip().lower()
    if op == "drag":
        if "fromX" in out and "fromY" in out:
            out["fromX"] = _px_x(out["fromX"])
            out["fromY"] = _px_y(out["fromY"])
        if "toX" in out and "toY" in out:
            out["toX"] = _px_x(out["toX"])
            out["toY"] = _px_y(out["toY"])
    elif op in ("click", "hover"):
        if "x" in out and "y" in out:
            out["x"] = _px_x(out["x"])
            out["y"] = _px_y(out["y"])
    return out


def _build_walkthrough_concise_rationale(
    ev: dict[str, Any],
    *,
    op_name: str,
    thought_raw: str,
    max_chars: int = 72,
) -> str:
    """Build a crisp <=72-char rationale distinct from full `thought_raw` to prevent triple repetition."""
    exp = re.sub(r"\s+", " ", str(ev.get("expected_outcome") or "")).strip()
    if exp and exp != thought_raw:
        return exp[:max_chars].rstrip("，,；; ")
    cleaned = _strip_think_tags(thought_raw)
    if cleaned:
        sents = [s.strip(" -*\t") for s in re.split(r"[。！？.!?]+", cleaned) if s.strip(" -*\t")]
        if len(sents) >= 2:
            tail = sents[-1]
            if len(tail) <= max_chars:
                return tail
            return tail[: max_chars - 1].rstrip("，,；; ") + "…"
        if len(cleaned) <= max_chars:
            return cleaned
    return f"Execute {op_name} to advance tactical board state."


def _format_visible_text_regions(ocr_text: str, *, max_chars: int = 400) -> str:
    """Format OCR snapshot lines into runtime `prompt-composer.ts` `Visible Text Regions:` block."""
    raw = str(ocr_text or "").strip()
    if not raw:
        return ""
    lines: list[str] = []
    total = 0
    for seg in re.split(r"[\r\n]+", raw):
        s = re.sub(r"\s+", " ", seg).strip()
        if not s:
            continue
        item = f"- [screen] {s}"
        if total + len(item) > max_chars and lines:
            break
        lines.append(item[:max_chars])
        total += len(item)
    return "\n".join(lines)


def extract_walkthrough_db_atomic_samples(
    *,
    db_path: Path | str,
    out_dir: Path | str,
    genres: Sequence[str] | None = None,
    game_ids: Sequence[str] | None = None,
    sources: Sequence[str] = ("walkthrough_video",),
    allowed_verify_statuses: Sequence[str] = ("pass",),
    outcome_gate: bool = True,
    require_spectator_mask_for_ob: bool = True,
    coord_space: str = "pixel",
    prompt_mode: str = "v3.2",
    max_samples: int = 0,
    max_end_turn_per_episode: int | None = None,
    max_end_turn_ratio_per_game: dict[str, float] | None = None,
    min_drag_ratio_per_game: dict[str, float] | None = None,
    max_samples_per_game: dict[str, int] | None = None,
    stratum_ratios_by_game: dict[str, dict[str, float]] | None = None,
    seed: int = 42,
    stats: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Extract Pure-Atomic mixed-surface (`v3.2`) SFT samples from Channel 3b v2 episodes in FlywheelDB.

    Guarantees:
    - 100% game-agnostic I2 System Prompt (`ATOMIC_DOM_SYSTEM_PROMPT_V32` when `prompt_mode='v3.2'`, zero `decisionAudit`).
    - Default `coord_space='pixel'` aligned with runtime `viewport={W}x{H}` pixel coordinates in `prompt-composer.ts` & `surface-tools.ts`.
    - Runtime-aligned `mode=mixed` User Prompt (`Surface Diff Since Previous Step`, `Working Memory`, `Visible Text Regions`, `Interactive Elements`).
    - Concise non-redundant `rationale` / `<think>` (prioritizing `expected_outcome`, never triplicating `thought_text`).
    - M6 `evaluate_episode_outcome_gate` enforcement (`win` admitted; `loss`/`draw`/unverified `truncated` rejected when `outcome_gate=True`).
    - Spectator anti-leak guard: refuses `view_mode='tournament_ob'` episodes lacking deterministic `spectator_masked=True`.
    """
    from flywheel.db import FlywheelDB

    db = FlywheelDB(Path(db_path))
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    is_v32 = str(prompt_mode or "v3.2").strip().lower() == "v3.2"
    coord_mode = str(coord_space or "pixel").strip().lower()
    if coord_mode not in ("norm1000", "pixel"):
        raise ValueError(f"Unsupported coord_space {coord_space!r}; expected 'norm1000' or 'pixel'")

    src_filter = {str(s).strip() for s in sources if str(s).strip()}
    genre_filter = {str(g).strip() for g in (genres or ()) if str(g).strip()}
    game_filter = {str(g).strip() for g in (game_ids or ()) if str(g).strip()}
    verify_filter = {str(v).strip() for v in allowed_verify_statuses if str(v).strip()}

    local_stats = stats if stats is not None else {}
    for k in (
        "episodes_scanned",
        "skipped_unmasked_ob",
        "skipped_outcome_gate_episodes",
        "skipped_verify_status",
        "skipped_missing_image",
        "skipped_unparsed_action",
        "skipped_validation_fail",
        "emitted_drag",
        "emitted_click",
        "emitted_other",
        "trimmed_end_turn_episode_cap",
        "trimmed_end_turn_ratio_cap",
        "trimmed_click_ratio_cap",
        "trimmed_game_cap",
    ):
        local_stats.setdefault(k, 0)

    samples: list[dict[str, Any]] = []
    episodes = db.list_episodes(limit=100000)
    for ep in episodes:
        if src_filter and str(ep.get("source") or "") not in src_filter:
            continue
        if genre_filter and str(ep.get("genre") or "") not in genre_filter:
            continue
        if game_filter and str(ep.get("game_id") or "") not in game_filter:
            continue
        local_stats["episodes_scanned"] += 1

        ep_id = str(ep["episode_id"])
        genre = str(ep["genre"])
        game_id = str(ep["game_id"])
        raw_dir = Path(ep["raw_dir"])
        try:
            ep_meta = json.loads(ep.get("meta_json") or "{}")
        except json.JSONDecodeError:
            ep_meta = {}

        view_mode = str(ep_meta.get("view_mode") or "pov").strip().lower()
        mask_profile = str(ep_meta.get("mask_profile") or "none").strip().lower()
        if require_spectator_mask_for_ob and view_mode == "tournament_ob":
            if not bool(ep_meta.get("spectator_masked")) or mask_profile in ("", "none"):
                local_stats["skipped_unmasked_ob"] += 1
                continue

        if outcome_gate:
            gate = evaluate_episode_outcome_gate([], episode_summary=ep_meta, strict_outcome_gate=True)
            if not gate.get("allow_sft_positive"):
                local_stats["skipped_outcome_gate_episodes"] += 1
                continue

        events = db.get_episode_events(ep_id)
        ep_end_turn_kept = 0
        for ev in events:
            if max_samples > 0 and len(samples) >= int(max_samples):
                return samples
            vstat = str(ev.get("verify_status") or "pending").strip().lower()
            if verify_filter and vstat not in verify_filter:
                local_stats["skipped_verify_status"] += 1
                continue
            if str(ev.get("human_review_status") or "").strip().lower() == "reject":
                local_stats["skipped_verify_status"] += 1
                continue

            try:
                pre_tags = json.loads(ev.get("tags_json") or "[]")
            except json.JSONDecodeError:
                pre_tags = []
            is_end_turn_ev = "end_turn_click" in pre_tags
            if (
                max_end_turn_per_episode is not None
                and is_end_turn_ev
                and ep_end_turn_kept >= int(max_end_turn_per_episode)
            ):
                local_stats["trimmed_end_turn_episode_cap"] += 1
                continue

            src_img = raw_dir / str(ev["frame_before"])
            if not src_img.is_file():
                local_stats["skipped_missing_image"] += 1
                continue

            try:
                action_obj, _surface_hint = _act_dsl_to_atomic_action(str(ev["action_dsl"]))
            except Exception:  # noqa: BLE001
                action_obj = None
            if not action_obj or str(action_obj.get("op") or "") == "wait":
                local_stats["skipped_unparsed_action"] += 1
                continue

            try:
                with Image.open(src_img) as im:
                    img_w, img_h = im.size
            except Exception:  # noqa: BLE001
                local_stats["skipped_missing_image"] += 1
                continue

            scaled_action = _scale_visual_action_coords(
                action_obj,
                width=img_w,
                height=img_h,
                coord_space=coord_mode,
            )
            op_name = str(scaled_action.get("op") or "act")
            thought_raw = str(ev.get("thought_text") or "").strip()
            has_think = bool(str(ev.get("step_mode") or "") == "think" and thought_raw)
            rationale = _build_walkthrough_concise_rationale(
                ev,
                op_name=op_name,
                thought_raw=thought_raw,
                max_chars=72,
            )

            if op_name == "drag":
                act_sum = (
                    f"drag ({scaled_action['fromX']},{scaled_action['fromY']})"
                    f"->({scaled_action['toX']},{scaled_action['toY']})"
                )
            elif op_name in ("click", "hover") and "x" in scaled_action and "y" in scaled_action:
                act_sum = f"{op_name} ({scaled_action['x']}, {scaled_action['y']})"
            else:
                act_sum = op_name

            diff_val = float(ev.get("screen_diff") or 0.0)
            payload = {
                "mode": "act",
                "action": scaled_action,
                "goalStatus": "in_progress",
                "rationale": rationale,
                "memoryNotes": [],
            }
            json_str = json.dumps(payload, ensure_ascii=False)
            if has_think:
                concise_th = compress_concise_think(
                    thought_raw,
                    rationale,
                    obs_hint=f"Viewport {img_w}x{img_h}, pixelDiffPrev={diff_val:.3f}.",
                    strategy_hint=thought_raw,
                    action_summary=act_sum,
                )
                reply = f"<think>{concise_th}</think>\n{json_str}"
            else:
                reply = json_str

            # Runtime-aligned I2-pure `mode=mixed` prompt matching `prompt-composer.ts` L425-439 (zero decisionAudit).
            sys_prompt = ATOMIC_DOM_SYSTEM_PROMPT_V32 if is_v32 else ATOMIC_DOM_SYSTEM_PROMPT
            ocr_txt = str(ev.get("ocr_text") or "").strip()
            visible_text_block = _format_visible_text_regions(ocr_txt, max_chars=400)
            short_hash = hashlib.sha1(f"{ep_id}:{ev.get('seq', 0)}:{src_img.name}".encode("utf-8")).hexdigest()[:8]
            changed_str = "true" if diff_val >= 0.005 else "false"
            generic_goal = "Advance the active interactive tactical/board objective via direct visual pointer controls."

            coord_suffix = " | coords=norm_0_1000" if coord_mode == "norm1000" else ""
            prompt_sections = [
                "<image>",
                f"Goal: {generic_goal}",
                (
                    f"Step {int(ev.get('seq') or 0) + 1} | mode=mixed | hash=wt-{short_hash} | "
                    f"viewport={img_w}x{img_h} | activeDialog=false | hasCanvas=true{coord_suffix}"
                ),
                f"Surface Diff Since Previous Step:\nchanged={changed_str} | pixelDiffPrev={diff_val:.4f}",
                "Working Memory:\n(empty)",
            ]
            if visible_text_block:
                prompt_sections.append(f"Visible Text Regions:\n{visible_text_block}")
            prompt_sections.append(
                "Interactive Elements (0 enabled, 0 disabled):\n"
                "(none — use click(x,y)/drag on visual coordinates, press_key, wait, or capture zoomed screenshot)"
            )
            prompt_sections.append(
                "Thinking Mode: ENABLED (Tier 2 deliberation). Reason concisely in <=3 bullets inside <think>...</think> (180..750 chars), then output strict JSON."
                if has_think
                else "Fast Mode: Tier 1 direct decision. Output strict JSON directly without <think>."
            )
            user_text = "\n\n".join(prompt_sections)

            val_res = validate_atomic_sft_reply(
                reply,
                valid_refs=[],
                expect_think=has_think,
                strict_json=True,
                forbid_transient_memory_refs=True,
                prompt_mode="v3.2" if is_v32 else None,
                coord_space=coord_mode,
                viewport=(img_w, img_h),
            )
            if not val_res["ok"]:
                local_stats["skipped_validation_fail"] += 1
                continue

            rel_out = f"images/atomic/walkthrough_v2/{ep_id}/{src_img.name}"
            _link_or_copy(src_img, out_p / rel_out)

            try:
                ev_tags = json.loads(ev.get("tags_json") or "[]")
            except json.JSONDecodeError:
                ev_tags = []

            sample = _make_sample(
                system_prompt=sys_prompt,
                user_text=user_text,
                assistant_reply=reply,
                images=[rel_out],
                meta={
                    "stage": "atomic_v4",
                    "category": "tier2_mixed" if has_think else "tier1_mixed",
                    "source": "walkthrough_video_v2",
                    "surface": "mixed",
                    "tier": "tier2_escalated" if has_think else "tier1_direct",
                    "prompt_format_version": "v3.2" if is_v32 else "v1",
                    "diagnostic_policy": "advisory_progress" if is_v32 else "legacy",
                    "genre": genre,
                    "game_id": game_id,
                    "run_id": ep_id,
                    "scenario_id": genre,
                    "step_index": int(ev.get("seq") or 0) + 1,
                    "coord_space": coord_mode,
                    "image_size": [img_w, img_h],
                    "view_mode": view_mode,
                    "mask_profile": mask_profile,
                    "spectator_masked": bool(ep_meta.get("spectator_masked")),
                    "episode_outcome": str(ep_meta.get("outcome") or ""),
                    "chapter_stratum": str(ep_meta.get("ak_chapter_stratum") or ep_meta.get("chapter_stratum") or ""),
                    "has_frame_mid": bool(ev.get("frame_mid")),
                    "has_ocr": bool(ocr_txt),
                    "tags": ev_tags,
                    "think_chars": val_res["think_chars"],
                    "canonical_progress_expected": True,
                    "group_key": f"wt_v2:{ep_id}",
                },
            )
            audit = audit_atomic_sample_m2_6(sample)
            if not audit.get("ok"):
                local_stats["skipped_validation_fail"] += 1
                continue

            if is_end_turn_ev:
                ep_end_turn_kept += 1
            if op_name == "drag":
                local_stats["emitted_drag"] += 1
            elif op_name == "click":
                local_stats["emitted_click"] += 1
            else:
                local_stats["emitted_other"] += 1
            samples.append(sample)

    # Deterministic per-game action-mix & chapter-stratum anti-bias rebalancing.
    if max_end_turn_ratio_per_game or min_drag_ratio_per_game or max_samples_per_game or stratum_ratios_by_game:
        rng_q = random.Random(int(seed))
        by_gid: dict[str, list[dict[str, Any]]] = {}
        for row in samples:
            gid = str((row.get("sash_meta") or {}).get("game_id") or "unknown")
            by_gid.setdefault(gid, []).append(row)

        balanced: list[dict[str, Any]] = []
        for gid in sorted(by_gid.keys()):
            g_rows = list(by_gid[gid])

            # 0) Optional chapter-stratum proportional balancing (e.g. Arknights ch0_2:20%, ch3_5:35%, ch6_7:25%, ch8_plus:20%)
            strat_ratios = (stratum_ratios_by_game or {}).get(gid)
            if strat_ratios:
                cap_target = int((max_samples_per_game or {}).get(gid) or len(g_rows))
                min_drag_g = float((min_drag_ratio_per_game or {}).get(gid) or 0.0)
                by_st: dict[str, list[dict[str, Any]]] = {}
                other_st_rows: list[dict[str, Any]] = []
                for r in g_rows:
                    st_name = str((r.get("sash_meta") or {}).get("chapter_stratum") or "")
                    if st_name in strat_ratios:
                        by_st.setdefault(st_name, []).append(r)
                    else:
                        other_st_rows.append(r)
                if by_st:
                    # Cap each stratum's drag & click counts against its proportional target (+5% flex)
                    # while keeping full drag pools for underrepresented strata so we hit both target total and ratio.
                    strat_selected: list[dict[str, Any]] = []
                    for st_name in sorted(strat_ratios.keys()):
                        st_rows = list(by_st.get(st_name, []))
                        if not st_rows:
                            continue
                        st_target = max(1, int(round(cap_target * float(strat_ratios[st_name]))))
                        st_drags = [r for r in st_rows if _extract_reply_op_name(r["messages"][-1]["content"]) == "drag"]
                        st_clicks = [r for r in st_rows if _extract_reply_op_name(r["messages"][-1]["content"]) != "drag"]
                        rng_q.shuffle(st_drags)
                        rng_q.shuffle(st_clicks)
                        if min_drag_g > 0.0:
                            want_drag = min(len(st_drags), int(math.ceil(st_target * min_drag_g)))
                            # If drag exceeds st_target, cap at st_target; otherwise top up clicks up to st_target
                            want_drag = min(len(st_drags), max(want_drag, min(st_target, len(st_drags))))
                            max_clicks_for_ratio = int(math.floor(((1.0 - min_drag_g) / min_drag_g) * want_drag)) if want_drag > 0 else 0
                            want_click = min(len(st_clicks), max_clicks_for_ratio, max(0, st_target - want_drag))
                            strat_selected.extend(st_drags[:want_drag])
                            strat_selected.extend(st_clicks[:want_click])
                        else:
                            rng_q.shuffle(st_rows)
                            strat_selected.extend(st_rows[:st_target])
                    if strat_selected:
                        local_stats["trimmed_stratum_balance"] = local_stats.get("trimmed_stratum_balance", 0) + max(
                            0, len(g_rows) - len(strat_selected)
                        )
                        g_rows = strat_selected

            drag_rows = [r for r in g_rows if _extract_reply_op_name(r["messages"][-1]["content"]) == "drag"]
            end_turn_rows = [
                r
                for r in g_rows
                if _extract_reply_op_name(r["messages"][-1]["content"]) != "drag"
                and "end_turn_click" in ((r.get("sash_meta") or {}).get("tags") or [])
            ]
            other_click_rows = [
                r
                for r in g_rows
                if _extract_reply_op_name(r["messages"][-1]["content"]) != "drag"
                and "end_turn_click" not in ((r.get("sash_meta") or {}).get("tags") or [])
            ]

            # 1) Cap end_turn_click ratio first (relative to total game samples)
            et_cap_ratio = (max_end_turn_ratio_per_game or {}).get(gid)
            if et_cap_ratio is not None and 0.0 <= float(et_cap_ratio) < 1.0:
                non_et_n = len(drag_rows) + len(other_click_rows)
                max_et = int(math.floor((float(et_cap_ratio) / max(1e-6, 1.0 - float(et_cap_ratio))) * non_et_n))
                if len(end_turn_rows) > max_et:
                    rng_q.shuffle(end_turn_rows)
                    local_stats["trimmed_end_turn_ratio_cap"] += len(end_turn_rows) - max_et
                    end_turn_rows = end_turn_rows[:max_et]

            # 2) Enforce min drag ratio (trims end_turn first, then other clicks)
            min_drag_r = (min_drag_ratio_per_game or {}).get(gid)
            if min_drag_r is not None and 0.0 < float(min_drag_r) <= 1.0 and drag_rows:
                max_non_drag = int(math.floor(((1.0 - float(min_drag_r)) / float(min_drag_r)) * len(drag_rows)))
                cur_non_drag = len(end_turn_rows) + len(other_click_rows)
                if cur_non_drag > max_non_drag:
                    excess = cur_non_drag - max_non_drag
                    # Drop excess end_turn clicks before hero-power/discover/skill clicks
                    drop_et = min(len(end_turn_rows), excess)
                    if drop_et > 0:
                        rng_q.shuffle(end_turn_rows)
                        end_turn_rows = end_turn_rows[:-drop_et] if drop_et < len(end_turn_rows) else []
                        local_stats["trimmed_end_turn_ratio_cap"] += drop_et
                        excess -= drop_et
                    if excess > 0 and other_click_rows:
                        drop_oc = min(len(other_click_rows), excess)
                        rng_q.shuffle(other_click_rows)
                        other_click_rows = other_click_rows[:-drop_oc] if drop_oc < len(other_click_rows) else []
                        local_stats["trimmed_click_ratio_cap"] += drop_oc

            # 3) Enforce optional per-game sample ceiling while preserving drag ratio
            merged = [*drag_rows, *other_click_rows, *end_turn_rows]
            # Re-verify end_turn ratio after non-drag trimming
            if et_cap_ratio is not None and 0.0 <= float(et_cap_ratio) < 1.0 and end_turn_rows:
                non_et_n = len(drag_rows) + len(other_click_rows)
                max_et2 = int(math.floor((float(et_cap_ratio) / max(1e-6, 1.0 - float(et_cap_ratio))) * non_et_n))
                if len(end_turn_rows) > max_et2:
                    local_stats["trimmed_end_turn_ratio_cap"] += len(end_turn_rows) - max_et2
                    end_turn_rows = end_turn_rows[:max_et2]
                    merged = [*drag_rows, *other_click_rows, *end_turn_rows]

            cap_g = (max_samples_per_game or {}).get(gid)
            if cap_g is not None and cap_g > 0 and len(merged) > int(cap_g):
                # Stratified trim preserving drag/click ratios
                ratio_scale = float(cap_g) / float(len(merged))
                k_drag = min(len(drag_rows), max(1, int(round(len(drag_rows) * ratio_scale)))) if drag_rows else 0
                rem_k = max(0, int(cap_g) - k_drag)
                k_oc = min(len(other_click_rows), int(round(len(other_click_rows) * ratio_scale)))
                k_et = min(len(end_turn_rows), max(0, rem_k - k_oc))
                if et_cap_ratio is not None:
                    k_et = min(k_et, int(math.floor(float(et_cap_ratio) * int(cap_g))))
                rng_q.shuffle(drag_rows)
                rng_q.shuffle(other_click_rows)
                rng_q.shuffle(end_turn_rows)
                trimmed_g = [*drag_rows[:k_drag], *other_click_rows[:k_oc], *end_turn_rows[:k_et]]
                local_stats["trimmed_game_cap"] += len(merged) - len(trimmed_g)
                merged = trimmed_g

            balanced.extend(merged)
        samples = balanced

    return samples


def export_walkthrough_db_to_atomic_v32(
    *,
    db_path: Path | str,
    out_dir: Path | str,
    genres: Sequence[str] | None = None,
    game_ids: Sequence[str] | None = None,
    sources: Sequence[str] = ("walkthrough_video",),
    allowed_verify_statuses: Sequence[str] = ("pass",),
    outcome_gate: bool = True,
    require_spectator_mask_for_ob: bool = True,
    coord_space: str = "pixel",
    max_end_turn_per_episode: int | None = None,
    max_end_turn_ratio_per_game: dict[str, float] | None = None,
    min_drag_ratio_per_game: dict[str, float] | None = None,
    max_samples_per_game: dict[str, int] | None = None,
    stratum_ratios_by_game: dict[str, dict[str, float]] | None = None,
    val_ratio: float = 0.12,
    seed: int = 42,
    prompt_mode: str = "v3.2",
) -> dict[str, Any]:
    """Export verified Channel 3b v2 episodes from FlywheelDB into Pure-Atomic `v3.2` train/val JSONLs."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    stats: dict[str, int] = {}
    samples = extract_walkthrough_db_atomic_samples(
        db_path=db_path,
        out_dir=out_p,
        genres=genres,
        game_ids=game_ids,
        sources=sources,
        allowed_verify_statuses=allowed_verify_statuses,
        outcome_gate=outcome_gate,
        require_spectator_mask_for_ob=require_spectator_mask_for_ob,
        coord_space=coord_space,
        max_end_turn_per_episode=max_end_turn_per_episode,
        max_end_turn_ratio_per_game=max_end_turn_ratio_per_game,
        min_drag_ratio_per_game=min_drag_ratio_per_game,
        max_samples_per_game=max_samples_per_game,
        stratum_ratios_by_game=stratum_ratios_by_game,
        seed=seed,
        prompt_mode=prompt_mode,
        stats=stats,
    )
    train_rows, val_rows = _split_stratified_by_group(samples, val_ratio=float(val_ratio), seed=int(seed))
    train_path = out_p / "walkthrough_v32_train.jsonl"
    val_path = out_p / "walkthrough_v32_val.jsonl"
    train_path.write_text(
        ("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n") if train_rows else "",
        encoding="utf-8",
    )
    val_path.write_text(
        ("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n") if val_rows else "",
        encoding="utf-8",
    )

    op_counts: dict[str, int] = {}
    game_counts: dict[str, int] = {}
    genre_counts: dict[str, int] = {}
    by_game_ops: dict[str, dict[str, int]] = {}
    end_turn_by_game: dict[str, int] = {}
    ocr_count = 0
    for row in samples:
        meta = row.get("sash_meta") or {}
        op = _extract_reply_op_name(row["messages"][-1]["content"])
        op_counts[op] = op_counts.get(op, 0) + 1
        gid = str(meta.get("game_id") or "unknown")
        gn = str(meta.get("genre") or "unknown")
        game_counts[gid] = game_counts.get(gid, 0) + 1
        genre_counts[gn] = genre_counts.get(gn, 0) + 1
        by_game_ops.setdefault(gid, {})[op] = by_game_ops.setdefault(gid, {}).get(op, 0) + 1
        if "end_turn_click" in (meta.get("tags") or []):
            end_turn_by_game[gid] = end_turn_by_game.get(gid, 0) + 1
        if meta.get("has_ocr"):
            ocr_count += 1

    by_game_ratios: dict[str, dict[str, float]] = {}
    for gid, cnt in game_counts.items():
        g_ops = by_game_ops.get(gid, {})
        by_game_ratios[gid] = {
            "drag_ratio": round(g_ops.get("drag", 0) / float(max(1, cnt)), 4),
            "click_ratio": round(g_ops.get("click", 0) / float(max(1, cnt)), 4),
            "end_turn_ratio": round(end_turn_by_game.get(gid, 0) / float(max(1, cnt)), 4),
        }

    manifest = {
        "exported_at": utc_now_iso(),
        "db_path": str(Path(db_path).resolve()),
        "out_dir": str(out_p.resolve()),
        "prompt_mode": str(prompt_mode),
        "coord_space": str(coord_space),
        "outcome_gate": bool(outcome_gate),
        "require_spectator_mask_for_ob": bool(require_spectator_mask_for_ob),
        "total_samples": len(samples),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "op_counts": op_counts,
        "game_counts": game_counts,
        "genre_counts": genre_counts,
        "by_game_ops": by_game_ops,
        "by_game_ratios": by_game_ratios,
        "ocr_count": ocr_count,
        "ocr_coverage_rate": round(ocr_count / float(max(1, len(samples))), 4),
        "stats": stats,
        "train_jsonl": str(train_path),
        "val_jsonl": str(val_path),
    }
    (out_p / "walkthrough_v32_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pack V4 Pure-Atomic SFT + Concise-Think dataset from live traces")
    p.add_argument("--pixel-run", action="append", default=[], help="Pixel/2048 benchmark run dir (repeatable)")
    p.add_argument("--web-run", action="append", default=[], help="Web/DOM benchmark run dir (repeatable)")
    p.add_argument("--sash-dir", default=None, help="Optional legacy SASH dir to replay into atomic JSON")
    p.add_argument("--muvluv-runs-root", action="append", default=[], help="Optional muvluv-reroll runs root dir for non-CAPTCHA PC gameplay extraction (repeatable)")
    p.add_argument("--walkthrough-db", action="append", default=[], help="Optional Channel 3b v2 FlywheelDB sqlite path for visual-pointer drag/click export (repeatable)")
    p.add_argument("--max-walkthrough-samples", type=int, default=0)
    p.add_argument("--walkthrough-coord-space", choices=("pixel", "norm1000"), default="pixel")
    p.add_argument("--out-dir", required=True, help="Output staging directory")
    p.add_argument("--pack-tar", default=None, help="Optional output bundle .tar path")
    p.add_argument("--max-sash-replay", type=int, default=360)
    p.add_argument("--max-muvluv-samples", type=int, default=220)
    p.add_argument("--max-pass-per-run", type=int, default=4)
    p.add_argument("--max-toggle-per-run", type=int, default=2)
    p.add_argument("--discipline-upsample", type=int, default=2)
    p.add_argument("--prompt-mode", default="v1", choices=("v1", "v2.2", "v3.1", "v3.2"))
    p.add_argument("--outcome-gate", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--filter-reversible-fidget", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--build-outcome-dpo", action="store_true")
    p.add_argument("--export-dpo", default=None)
    p.add_argument("--val-ratio", type=float, default=0.12)
    p.add_argument("--min-val-per-category", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = pack_atomic_v4_dataset(
        pixel_runs=args.pixel_run,
        web_runs=args.web_run,
        out_dir=args.out_dir,
        sash_dir=args.sash_dir,
        max_sash_replay=args.max_sash_replay,
        muvluv_runs_root=args.muvluv_runs_root or None,
        max_muvluv_samples=args.max_muvluv_samples,
        walkthrough_dbs=args.walkthrough_db,
        max_walkthrough_samples=args.max_walkthrough_samples,
        walkthrough_coord_space=args.walkthrough_coord_space,
        max_pass_per_run=args.max_pass_per_run,
        max_toggle_per_run=args.max_toggle_per_run,
        discipline_upsample=args.discipline_upsample,
        export_dpo_path=args.export_dpo,
        prompt_mode=args.prompt_mode,
        outcome_gate=args.outcome_gate,
        filter_reversible_fidget=args.filter_reversible_fidget,
        build_outcome_dpo=args.build_outcome_dpo,
        val_ratio=args.val_ratio,
        min_val_per_category=args.min_val_per_category,
        seed=args.seed,
        pack_tar_path=args.pack_tar,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
