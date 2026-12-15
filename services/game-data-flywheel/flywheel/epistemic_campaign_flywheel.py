"""M13-4-R7 V4.7+ Epistemic Detachment Flywheel & Clear@B Autonomous Campaign Evaluator (I2 = 0).

Pure-CPU, game-agnostic pipeline implementing complete zero-defect closure of AIRI x GPT-6.3-Astra M13-4-R7:
1. P0-01 Detached Zero-Leakage Gate & Proof-Scoped Causal Memory:
   - Real stage-aware observation entities (`observationBefore` vs `observationAfter`; `-after` refs NEVER fall
     back to `observationBefore`), with bidirectional duplicate-tainting on explicit observation aliases.
   - Strict causal pre-decision memory ordering: `evidence_step <= writtenAtStep < decision_step` for native
     `game_observation` memories, with closed `VALID_MEMORY_SCOPES` allowlist and grounded `key` + 100% token
     grounding against resolved observation entities.
   - True verification completion step `verified_at_step = max(probe_step, max_after_obs_step, resolution_step)`
     enforcing `verified_at_step <= writtenAtStep < decision_step`, with proof-scoped fact authorization bound
     strictly to that proof's verified observation diff & matched signals (never unrelated global corpus union).
   - Per-candidate raw external provenance & mandatory `externalEvidenceById` resolution across incident, chosen
     hypothesis, AND every rejected DPO hypothesis `bad_h`.
   - Exact static-literal subtraction surface scan: scans `hash`, non-standard `[region]` / `[role]`, non-standard
     `press_key` keys, unexpected JSON fields, standalone single-char external canaries (`len >= 1`), ordered
     2/3/4-grams, and mixed ASCII/Latin/CJK >=4-char sliding windows.
2. P0-02 Zero-Loss Action, 1-to-1 Receipt, Diff-Verified Signals & Symmetric Milestone/R3+ Binding:
   - Exact `math.isfinite` numeric guard, zero coordinate rounding in proof equality (`100.00001 != 100.00002`),
     zero silent dropping of explicit `None` optional keys, and zero `.strip()` on `text`/`value`/`key`.
   - Mandatory unique `dispatchReceipt` + matching top-level `dispatchReceiptId` + valid `chosenPayload.action`
     + receipt `timelineId`/`timelineEpoch`/`sessionId`/`stepIndex` checks; every ref in `dispatchReceiptRefs`
     resolved 1-to-1 against the deduplicated receipt index and verified against exact `probeAttempts`.
   - Diff-verified `matchedSignals` against real `observationBefore` and `observationAfter` entities.
   - Symmetric Milestone (`C+`) and Recovery (`R3`/`R3+`) verification (`originalObstacleResolved is True`,
     `boundToIncident is True`, matching `incidentId`, `resolvedImpasseSignature`, positive outcome allowlist),
     with Pass-1 bidirectional duplicate tainting across both top-level and inline records.
   - Mandatory authoritative deduplicated `turns` trajectory in Arm D (never closing evidence checks).
3. P1-01..P1-09 & P2-01 Complete Third-Order Closure:
   - Authoritative per-trajectory quality summary resolution (no self-report fallback or non-dict coercion).
   - Mandatory explicit `sessionId` + `timelineId` + exact int `timelineEpoch`; resolved top-level `incident.evidenceRefs`.
   - Pass-1 global cross-tainting on `(proofId, hypothesisId)` before dropping any record (`(P1,H1),(P1,H2),(P2,H1)`).
   - Strict Clear outcome allowlist (`None` omitted or `"clear_verified"`; `outcome=""` fails as conflict) and
     strict list-type check on `initialSkills` / `initialSubgoals`.
   - Pure-metadata key allowlist for `actionUnits == 0` steps.
   - Real monotonic `stepIndex` chronology, explicit `serviceEffectVerified is True`, rank-consistent frontier
     return, verified milestone requirement, and non-polluting orphan top-level `serviceEvents`.
   - Unified Arm D/E registry shared by `evaluate_detachment_reproduction` and Stream C SFT with strict Arm D vs
     Arm E disjointness (trajectory/session, turn, receipts, proofId, milestone/recovery IDs, and `cross_game` ID).
   - Full role/options/declared-key action executability, rejected `createdAtStep <= decisionStepIndex`, and
     explicit `memoryNotes == []` symmetry across all 3 DPO streams.
   - Closed `ALLOWED_META_KEYS` per stream, semantic re-verification in schema validator, and authoritative
     trajectory + serviceAnchor + frontierBookmark + anchor-targeted action grounding for Logistics DPO.
   - Exception-hardened disk re-read verifier (`OSError`/`UnicodeDecodeError`/`TypeError`/`ValueError`) committing
     valid row counts strictly after per-file SHA-256 digest verification.

Domain Purity (`I2 = 0`): Zero hardcoded game titles, slugs, character names, place names, item names, or
single-game rules anywhere in this module.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from flywheel.courtroom_qa_harvester import (
    _check_dpo_heading_and_think_parity,
    _compact_cjk_spaces,
    _extract_core_answer_tokens,
    _format_exact_action_brief,
    _norm_ws,
)
from flywheel.exporter.atomic_sft_packer import (
    _THINK_RE,
    _convert_point_to_coord_space,
    _make_sample,
    audit_atomic_sample_m2_6,
    build_atomic_system_prompt_v32,
    validate_atomic_sft_reply,
)
from flywheel.exporter.meta_recovery_pipeline import (
    _render_turn_v32_context,
)
from flywheel.exporter.v46_bundle_assembler import (
    _ensure_canonical_sample_id,
    check_tier_category_think_conflict,
)

# ---------------------------------------------------------------------------
# Generic structural constants & regexes (strictly I2 = 0, zero game nouns)
# ---------------------------------------------------------------------------

VALID_IMPASSE_CATEGORIES = frozenset(
    {
        "unknown_mechanic",
        "missing_prerequisite",
        "navigation_ambiguity",
        "perception_failure",
        "strategic_deadlock",
        "high_risk_unknown",
    }
)

VALID_GROUNDED_ORIGINS = frozenset(
    {
        "observed_title",
        "observed_dialogue",
        "observed_ui",
        "observed_visual",
        "generic_question",
    }
)

VALID_OBSERVABLE_SIGNAL_KINDS = frozenset(
    {
        "predicate_became_true",
        "resource_delta",
        "capability_unlocked",
        "verified_transition",
    }
)

VALID_TRANSFER_SCOPES = frozenset(
    {
        "same_state",
        "cross_variant",
        "cross_version",
        "cross_game",
    }
)

ALLOWED_SIGNAL_KEYS_BY_KIND: dict[str, frozenset[str]] = {
    "predicate_became_true": frozenset({"kind", "predicate"}),
    "resource_delta": frozenset({"kind", "channelId", "minimumDelta"}),
    "capability_unlocked": frozenset({"kind", "capabilityKey"}),
    "verified_transition": frozenset({"kind", "targetFingerprint"}),
}

ALLOWED_RAW_EXTERNAL_BODY_KEYS = frozenset({"rawText", "body", "snippet", "content", "mentorReply", "text"})

ALLOWED_TOP_LEVEL_KEYS_SFT = frozenset({"sample_id", "messages", "images", "sash_meta"})
ALLOWED_TOP_LEVEL_KEYS_DPO = frozenset({"sample_id", "messages", "rejected_response", "images", "dpo_meta"})

_MAX_EXACT_SAFE_INT = (1 << 53) - 1

DEFAULT_ALLOWED_EPISTEMIC_CAPABILITIES = frozenset(
    {
        "epistemic.search",
        "epistemic.consult",
    }
)

FAILURE_OR_DEFEAT_OUTCOMES = frozenset(
    {
        "recoverable_defeat",
        "branch_bad_end",
        "run_failed",
        "failed",
        "loss",
        "wipeout",
        "unrecoverable",
        "escape",
        "retreat",
        "flee",
        "restore",
        "rollback",
        "respawn",
        "return_to_town",
        "aborted",
        "timeout",
        "cancelled",
    }
)

CLEAR_COMPATIBLE_OUTCOMES = frozenset({"clear_verified"})

VALID_MILESTONE_OUTCOMES = frozenset(
    {
        "milestone_reached",
        "canonical_progress",
        "obstacle_cleared",
        "capability_unlocked",
        "clear_verified",
    }
)

VALID_RECOVERY_OUTCOMES = frozenset(
    {
        "recovered",
        "obstacle_resolved",
        "canonical_progress",
        "milestone_reached",
    }
)

VALID_LOGISTICS_PREEMPTIVE_KINDS = frozenset(
    {
        "resupply_return",
        "conservation_recovery",
        "service_preemption",
        "safe_retreat_resupply",
    }
)

VALID_MEMORY_SCOPES = frozenset(
    {
        "general",
        "location",
        "mechanic",
        "inventory",
        "quest",
        "npc",
        "survival",
    }
)

VALID_GENERIC_MEMORY_KEY_WORDS = frozenset(
    {
        "native",
        "obs",
        "observation",
        "state",
        "gate",
        "fact",
        "note",
        "loc",
        "item",
        "btn",
        "ui",
        "mem",
        "verified",
        "rule",
        "hint",
        "status",
    }
)

VALID_UI_REGIONS = frozenset(
    {
        "top_bar",
        "bottom_dialog",
        "center_stage",
        "left_panel",
        "right_panel",
        "hud",
        "modal",
        "text",
        "header",
        "footer",
        "menu",
        "canvas",
    }
)

VALID_UI_ROLES = frozenset(
    {
        "button",
        "link",
        "textbox",
        "input",
        "textarea",
        "searchbox",
        "editable",
        "select",
        "combobox",
        "listbox",
        "option",
        "checkbox",
        "radio",
        "tab",
        "menuitem",
        "canvas",
        "region",
        "dialog",
        "label",
        "img",
        "slider",
        "listitem",
    }
)

EDITABLE_ELEMENT_ROLES = frozenset({"textbox", "input", "textarea", "searchbox", "editable"})
SELECTABLE_ELEMENT_ROLES = frozenset({"select", "combobox", "listbox"})

VALID_STANDARD_KEYS = frozenset(
    {
        "up",
        "down",
        "left",
        "right",
        "a",
        "b",
        "x",
        "y",
        "l",
        "r",
        "start",
        "select",
        "enter",
        "escape",
        "space",
        "tab",
        "backspace",
        "arrowup",
        "arrowdown",
        "arrowleft",
        "arrowright",
        "w",
        "s",
        "d",
        "z",
        "c",
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
    }
)

PURE_METADATA_STEP_KEYS = frozenset(
    {
        "stepIndex",
        "actionUnits",
        "isMetadataOnly",
        "wallClockMs",
        "latencyMs",
        "inferenceCostUsd",
        "toolCostUsd",
        "epistemicCostUsd",
        "note",
        "comment",
        "timestamp",
    }
)

MANDATORY_PROOF_CONFOUND_FLAGS = (
    "confoundedByRestore",
    "confoundedByEscape",
    "confoundedByUnrelatedGoal",
    "falsified",
    "weakEscapePredicateOnly",
)

_COMMON_SFT_META_KEYS = frozenset(
    {
        "stream_schema",
        "stage",
        "source",
        "stream",
        "prompt_format_version",
        "diagnostic_policy",
        "category",
        "tier",
        "subkind",
        "surface",
        "coord_space",
        "viewport",
        "run_id",
        "scenario_id",
        "session_id",
        "timeline_key",
        "step_index",
        "illegal_action_loops",
        "audit_rejections",
        "think_chars",
        "valid_refs",
        "visible_refs",
        "allowed_capabilities",
        "element_names_by_ref",
        "group_key",
        "sample_id",
    }
)

_COMMON_DPO_META_KEYS = frozenset(
    {
        "stream_schema",
        "stage",
        "source",
        "stream",
        "prompt_format_version",
        "diagnostic_policy",
        "category",
        "tier",
        "subkind",
        "dpo_kind",
        "require_think_parity",
        "surface",
        "coord_space",
        "viewport",
        "run_id",
        "scenario_id",
        "session_id",
        "timeline_key",
        "step_index",
        "decision_step_index",
        "illegal_action_loops",
        "audit_rejections",
        "valid_refs",
        "visible_refs",
        "allowed_capabilities",
        "element_names_by_ref",
        "group_key",
        "sample_id",
    }
)

STREAM_SCHEMAS: dict[str, dict[str, Any]] = {
    "epistemic_assisted_sft.v1": {
        "stage": "atomic_v4_7_epistemic_stream_a_sft",
        "stream": "stream_a_assisted_epistemic",
        "expect_dpo": False,
        "allow_epistemic_caps": True,
        "forbid_external_markers": False,
        "expected_mode": "tool_call",
        "required_meta_keys": (
            "incident_id",
            "session_id",
            "timeline_key",
            "step_index",
            "illegal_action_loops",
            "audit_rejections",
        ),
        "allowed_meta_keys": _COMMON_SFT_META_KEYS | frozenset({"incident_id"}),
    },
    "epistemic_assisted_dpo.v1": {
        "stage": "atomic_v4_7_epistemic_stream_a_dpo",
        "stream": "stream_a_assisted_epistemic",
        "expect_dpo": True,
        "allow_epistemic_caps": True,
        "forbid_external_markers": False,
        "expected_mode": "act",
        "required_meta_keys": (
            "incident_id",
            "chosen_hypothesis_id",
            "rejected_hypothesis_id",
            "proof_id",
            "decision_step_index",
            "session_id",
            "timeline_key",
            "illegal_action_loops",
            "audit_rejections",
        ),
        "allowed_meta_keys": _COMMON_DPO_META_KEYS
        | frozenset({"incident_id", "chosen_hypothesis_id", "rejected_hypothesis_id", "proof_id"}),
    },
    "epistemic_detached_sft.v1": {
        "stage": "atomic_v4_7_epistemic_stream_b_detached_sft",
        "stream": "stream_b_detached_breakthrough",
        "expect_dpo": False,
        "allow_epistemic_caps": False,
        "forbid_external_markers": True,
        "expected_mode": "act",
        "required_meta_keys": (
            "session_id",
            "timeline_key",
            "step_index",
            "illegal_action_loops",
            "audit_rejections",
        ),
        "allowed_meta_keys": _COMMON_SFT_META_KEYS,
    },
    "epistemic_detached_dpo.v1": {
        "stage": "atomic_v4_7_epistemic_stream_b_detached_dpo",
        "stream": "stream_b_detached_breakthrough",
        "expect_dpo": True,
        "allow_epistemic_caps": False,
        "forbid_external_markers": True,
        "expected_mode": "act",
        "required_meta_keys": (
            "decision_step_index",
            "session_id",
            "timeline_key",
            "step_index",
            "illegal_action_loops",
            "audit_rejections",
        ),
        "allowed_meta_keys": _COMMON_DPO_META_KEYS,
    },
    "epistemic_unassisted_reproduction_sft.v1": {
        "stage": "atomic_v4_7_epistemic_stream_c_reproduction_sft",
        "stream": "stream_c_unassisted_reproduction",
        "expect_dpo": False,
        "allow_epistemic_caps": False,
        "forbid_external_markers": True,
        "expected_mode": "act",
        "required_meta_keys": (
            "reproduction_id",
            "bound_arm_d_event_id",
            "arm_e_proof_id",
            "epistemic_mode",
            "external_tool_calls",
            "cross_episode_memory_isolated",
            "session_id",
            "timeline_key",
            "step_index",
            "illegal_action_loops",
            "audit_rejections",
        ),
        "allowed_meta_keys": _COMMON_SFT_META_KEYS
        | frozenset(
            {
                "reproduction_id",
                "bound_arm_d_event_id",
                "arm_e_proof_id",
                "epistemic_mode",
                "external_tool_calls",
                "cross_episode_memory_isolated",
            }
        ),
    },
    "logistics_homeostatic_dpo.v1": {
        "stage": "atomic_v4_7_logistics_homeostatic_dpo",
        "stream": "logistics_homeostatic_preemption",
        "expect_dpo": True,
        "allow_epistemic_caps": False,
        "forbid_external_markers": True,
        "expected_mode": "act",
        "required_meta_keys": (
            "service_anchor_id",
            "service_event_id",
            "frontier_bookmark_id",
            "preemptive_action_kind",
            "margin_continue",
            "margin_threshold",
            "decision_step_index",
            "session_id",
            "timeline_key",
            "illegal_action_loops",
            "audit_rejections",
        ),
        "allowed_meta_keys": _COMMON_DPO_META_KEYS
        | frozenset(
            {
                "service_anchor_id",
                "service_event_id",
                "frontier_bookmark_id",
                "preemptive_action_kind",
                "margin_continue",
                "margin_threshold",
            }
        ),
    },
}

_GENERIC_QUESTION_ZH_TOKENS = frozenset(
    {
        "如何",
        "怎么",
        "怎样",
        "为什么",
        "为何",
        "条件",
        "机制",
        "方法",
        "解决",
        "无法",
        "不能",
        "受阻",
        "卡住",
        "提示",
        "状态",
        "当前",
        "界面",
        "操作",
        "需要",
        "前置",
        "开启",
        "打开",
        "通过",
        "使用",
        "触发",
        "效果",
        "规则",
        "原因",
        "步骤",
        "什么",
        "哪里",
        "哪一",
        "哪个",
        "顺序",
        "解锁",
        "入口",
        "障碍",
        "交互",
        "道具",
        "前进",
        "继续",
        "处理",
        "确认",
        "问题",
        "目标",
        "通行",
        "限制",
        "解除",
        "无效",
        "失败",
        "反应",
        "变化",
        "是否",
        "应该",
        "可以",
        "含义",
        "作用",
    }
)

_GENERIC_QUESTION_EN_TOKENS = frozenset(
    {
        "how",
        "what",
        "why",
        "where",
        "when",
        "which",
        "can",
        "does",
        "do",
        "is",
        "are",
        "to",
        "the",
        "in",
        "on",
        "of",
        "for",
        "with",
        "from",
        "unlock",
        "open",
        "pass",
        "use",
        "solve",
        "trigger",
        "blocked",
        "stuck",
        "requirement",
        "prerequisite",
        "mechanic",
        "interact",
        "effect",
        "condition",
        "next",
        "step",
        "after",
        "before",
        "not",
        "working",
        "failed",
    }
)

_PATH_OR_SLUG_TOKEN_RE = re.compile(
    r"(?:[a-zA-Z]:\\[^\s\"'<>]+|/(?:[a-zA-Z0-9._-]+/)+[a-zA-Z0-9._-]+|"
    r"\b[a-z0-9]+(?:[_-][a-z0-9]+){1,}\b|"
    r"\b[a-z0-9_-]+\.(?:rom|gba|nds|nes|smc|sfc|iso|exe|json|jsonl|ts|py|md|txt)\b)",
    re.I,
)

_EXTERNAL_STRUCTURAL_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("epistemic_tool_ref", re.compile(r"\bepistemic\.[a-z0-9_.-]+\b", re.I)),
    ("hypothesis_id", re.compile(r"\bhyp-[a-z0-9_-]+\b", re.I)),
    ("incident_id", re.compile(r"\bincident-[a-z0-9_-]+\b", re.I)),
    ("proof_id", re.compile(r"\bproof-[a-z0-9_-]+\b", re.I)),
    ("external_provenance_tag", re.compile(r"\bexternal_hypothesis\b|\bunverified_external\b", re.I)),
    (
        "external_section_header",
        re.compile(r"\[(?:External Evidence|Epistemic Hypothesis|Mentor Advice|Search Result|Epistemic Context)\]", re.I),
    ),
    (
        "external_source_wording",
        re.compile(r"(?:外部攻略|在线导师|导师建议|联网检索|网页攻略|walkthrough|online\s+mentor|web\s+guide)", re.I),
    ),
)

_QUARANTINED_EXPLICIT_LINE_RE = re.compile(
    r"(?:Tool\s*\[epistemic\.[^\]]+\]|"
    r"\bepistemic\.[a-z0-9_.-]+|"
    r"\bhyp-[a-z0-9_-]+|"
    r"\bincident-[a-z0-9_-]+|"
    r"\bproof-[a-z0-9_-]+|"
    r"\bexternal_hypothesis\b|"
    r"\bunverified_external\b|"
    r"\[(?:External Evidence|Epistemic Hypothesis|Mentor Advice|Search Result|Epistemic Context)\]|"
    r"外部攻略|在线导师|导师建议|联网检索|网页攻略|walkthrough|online\s+mentor|web\s+guide)",
    re.I,
)

_QUARANTINED_SECTION_HEADER_RE = re.compile(
    r"^\s*(?:\[(?:External Evidence|Epistemic Hypothesis|Mentor Advice|Search Result|Epistemic Context)\]\s*:?|"
    r"(?:External Evidence|Epistemic Hypothesis|Mentor Advice|Search Result|Walkthrough)\s*:)",
    re.I,
)

# Standalone non-external section headers ONLY (`[Section]:` or `Section:` with NO trailing body payload!) (`P0-01-D`).
# Bracketed tag lines like `[epistemic.search] QZXV731` carry payload after `]` and NEVER exit an external section!
_NON_EXTERNAL_SECTION_HEADER_RE = re.compile(
    r"^\s*(?:\[[^\]]+\]\s*:?\s*$|(?!\s)[A-Za-z0-9_\u3400-\u9FFF -]{1,48}:\s*$)"
)

# Private sentinel distinguishing omitted optional scope kwargs from explicit `None`, `""`, or `"   "` (`P0-02-A`).
_OMITTED: Any = object()


def _validate_optional_scope_arg(val: Any) -> tuple[bool, Any]:
    """Validate optional `run_id`/`scenario_id` caller kwarg preserving `_OMITTED` vs explicit `None`/`""`/`"   "` (`P0-02-A`)."""
    if val is _OMITTED:
        return True, _OMITTED
    if isinstance(val, str) and val.strip():
        return True, val.strip()
    return False, None


def _rec_matches_required_run_and_scenario(
    rec: dict[str, Any],
    run_id: str,
    scenario_id: str,
    *,
    allow_unscoped_inherit: bool = True,
) -> bool:
    """Strict key-existence scope predicate for `runId`/`scenarioId` (`P0-02-A`, `P1-02`).

    - Explicit `None`, blank/whitespace, or non-string ALWAYS returns `False`.
    - When `allow_unscoped_inherit=True`: omitted keys inherit `(run_id, scenario_id)`, while declared keys must match non-empty target (and if target is `""`, declared non-empty keys are rejected!).
    - When `allow_unscoped_inherit=False`: exact normalized equality (`rec_run == run_id` and `rec_sc == scenario_id`).
    """
    if "runId" in rec:
        rr = rec["runId"]
        if not isinstance(rr, str) or not rr.strip():
            return False
        rr_norm = rr.strip()
        if rr_norm != run_id:
            return False
    elif not allow_unscoped_inherit and run_id:
        return False
    if "scenarioId" in rec:
        rs = rec["scenarioId"]
        if not isinstance(rs, str) or not rs.strip():
            return False
        rs_norm = rs.strip()
        if rs_norm != scenario_id:
            return False
    elif not allow_unscoped_inherit and scenario_id:
        return False
    return True

_DPO_OUTCOME_HINT_RE = re.compile(
    r"(?:已验证|验证通过|验证成功|正确候选|正确操作|已证伪|证伪|错误候选|错误操作|失败操作|无效操作|盲目|推荐操作|首选操作|"
    r"\b(?:verified|validated|succeeded|success|correct|optimal|chosen|falsified|disproved|wrong|incorrect|failed|rejected|bad|distractor)\b)",
    re.I,
)

_WORD_SEQ_TOKEN_RE = re.compile(r"[a-z0-9_.-]+|[\u3400-\u9FFF]", re.I)
_EVIDENCE_STEP_REF_RE = re.compile(r"^(?:s|step[_:-]?)(\d+)(?:-(before|after))?$", re.I)


def _is_exact_int(val: Any) -> bool:
    return type(val) is int


def _is_valid_safe_step_index(val: Any) -> bool:
    return type(val) is int and 0 <= val <= _MAX_EXACT_SAFE_INT


_MAX_EXACT_SAFE_INT_DIGITS = len(str(_MAX_EXACT_SAFE_INT))


def _parse_safe_nonneg_int_str(raw: Any, *, require_canonical: bool = True) -> int | None:
    """Parse an ASCII non-negative decimal string strictly within `[0, _MAX_EXACT_SAFE_INT]` without triggering CPython's 4300-digit `int()` limit (`P2`)."""
    if not isinstance(raw, str) or not raw or not raw.isascii():
        return None
    if require_canonical:
        if not re.fullmatch(r"(?:0|[1-9][0-9]*)", raw):
            return None
        if len(raw) > _MAX_EXACT_SAFE_INT_DIGITS:
            return None
        cand = raw
    else:
        if not raw.isdigit():
            return None
        cand = raw.lstrip("0") or "0"
        if len(cand) > _MAX_EXACT_SAFE_INT_DIGITS:
            return None
    try:
        val = int(cand)
    except (ValueError, OverflowError):
        return None
    return val if _is_valid_safe_step_index(val) else None


def _parse_safe_signed_int_str(raw: Any) -> int | None:
    """Parse a canonical ASCII signed decimal string strictly within `[-_MAX_EXACT_SAFE_INT, _MAX_EXACT_SAFE_INT]` without triggering CPython's 4300-digit `int()` limit (`P2`)."""
    if not isinstance(raw, str) or not raw or not raw.isascii():
        return None
    if not re.fullmatch(r"(?:0|-?[1-9][0-9]*)", raw):
        return None
    digits = raw[1:] if raw[0] == "-" else raw
    if len(digits) > _MAX_EXACT_SAFE_INT_DIGITS:
        return None
    try:
        val = int(raw)
    except (ValueError, OverflowError):
        return None
    return val if abs(val) <= _MAX_EXACT_SAFE_INT else None


def _safe_diag_repr(val: Any, *, max_str_len: int = 128) -> str:
    """Format an untrusted value for error/diagnostic strings without triggering CPython's 4300-digit `int` string-conversion `ValueError` (`P2`)."""
    if isinstance(val, bool) or val is None:
        return repr(val)
    if type(val) is int:
        if val.bit_length() > 128:
            sign = "-" if val < 0 else "+"
            return f"<oversized_int:sign={sign},bits={val.bit_length()}>"
        return repr(val)
    if type(val) is float:
        return repr(val)
    if isinstance(val, str):
        if len(val) > max_str_len:
            return repr(val[:max_str_len] + "...") + f"<len={len(val)}>"
        return repr(val)
    if isinstance(val, (bytes, bytearray, list, tuple, set, frozenset, dict)):
        return f"<{type(val).__name__}:len={len(val)}>"
    return f"<{type(val).__name__}>"


def _reject_json_constant(const: str) -> Any:
    """Reject non-standard JSON constants (`NaN`, `Infinity`, `-Infinity`) (`P1-04`)."""
    raise ValueError(f"Non-standard JSON constant disallowed: {const}")


def _json_loads_with_audit(
    raw_json: str,
) -> tuple[Any, bool, list[tuple[str, Any]] | None, list[str], dict[str, Any]]:
    """Parse strict JSON while detecting duplicate keys at ANY depth, rejecting `NaN`/`Infinity`, and retaining object-level scope+ID associations BEFORE dict folding (`P0-A`, `P1-A`, `P1-04`, `P2-01`)."""
    has_dup = False
    last_pairs: list[tuple[str, Any]] | None = None
    dup_key_text_leaves: list[str] = []
    nested_receipt_ids: list[str] = []
    nested_milestone_ids: list[str] = []
    nested_recovery_ids: list[str] = []
    seen_nested_receipts: set[str] = set()
    seen_nested_milestones: set[str] = set()
    seen_nested_recoveries: set[str] = set()
    object_records: list[dict[str, Any]] = []
    records_by_obj_id: dict[int, dict[str, Any]] = {}
    dict_parent_by_obj_id: dict[int, tuple[int, str]] = {}
    live_objs: list[Any] = []
    prefold_origins_by_obj_id: dict[int, list[Any]] = {}
    prefold_pairs_by_obj_id: dict[int, list[tuple[str, Any]]] = {}

    def _collect_str_leaves(val: Any, depth: int = 0) -> None:
        if depth > 64 or val is None or isinstance(val, bool):
            return
        if isinstance(val, str):
            s = val.strip()
            if s:
                dup_key_text_leaves.append(s)
        elif type(val) is int:
            if abs(val) <= _MAX_EXACT_SAFE_INT:
                dup_key_text_leaves.append(str(val))
        elif type(val) is float and math.isfinite(val):
            dup_key_text_leaves.append(str(val))
        elif isinstance(val, dict):
            for dk, dv in val.items():
                if isinstance(dk, str):
                    sk = dk.strip()
                    if sk:
                        dup_key_text_leaves.append(sk)
                _collect_str_leaves(dv, depth + 1)
        elif isinstance(val, list):
            for item in val:
                _collect_str_leaves(item, depth + 1)

    def _audit_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        nonlocal has_dup, last_pairs
        last_pairs = list(pairs)
        counts: dict[str, int] = {}
        obj_run_vals: list[Any] = []
        obj_sc_vals: list[Any] = []
        obj_sid_vals: list[Any] = []
        obj_tl_id_vals: list[Any] = []
        obj_tl_ep_vals: list[Any] = []
        obj_origin_vals: list[Any] = []
        obj_receipt_ids: list[str] = []
        obj_milestone_ids: list[str] = []
        obj_recovery_ids: list[str] = []
        seen_obj_r: set[str] = set()
        seen_obj_m: set[str] = set()
        seen_obj_rec: set[str] = set()

        for k, v in pairs:
            counts[k] = counts.get(k, 0) + 1
            # Track per-object identity & memory-origin declarations BEFORE dict folding (`P0-A`, `P0-B`, `P1-A`, `P1-B`)!
            if k == "runId":
                obj_run_vals.append(v)
            elif k == "scenarioId":
                obj_sc_vals.append(v)
            elif k == "sessionId":
                obj_sid_vals.append(v)
            elif k == "timelineId":
                obj_tl_id_vals.append(v)
            elif k == "timelineEpoch":
                obj_tl_ep_vals.append(v)
            elif k == "origin":
                obj_origin_vals.append(v)
            # Capture ALL receipt/milestone/recovery ID declarations at EVERY depth BEFORE dict folding (`P0-A`, `P0-02`)!
            if k in ("dispatchReceiptId", "receiptId") and isinstance(v, str) and v.strip():
                sv = v.strip()
                if sv not in seen_nested_receipts:
                    seen_nested_receipts.add(sv)
                    nested_receipt_ids.append(sv)
                if sv not in seen_obj_r:
                    seen_obj_r.add(sv)
                    obj_receipt_ids.append(sv)
            elif k == "dispatchReceiptRefs" and isinstance(v, list):
                for item in v:
                    if isinstance(item, str) and item.strip():
                        sv = item.strip()
                        if sv not in seen_nested_receipts:
                            seen_nested_receipts.add(sv)
                            nested_receipt_ids.append(sv)
                        if sv not in seen_obj_r:
                            seen_obj_r.add(sv)
                            obj_receipt_ids.append(sv)
            elif k in ("milestoneId", "verifiedMilestoneId", "milestoneTombstoneId") and isinstance(v, str) and v.strip():
                sv = v.strip()
                if sv not in seen_nested_milestones:
                    seen_nested_milestones.add(sv)
                    nested_milestone_ids.append(sv)
                if sv not in seen_obj_m:
                    seen_obj_m.add(sv)
                    obj_milestone_ids.append(sv)
            elif k in ("recoveryEventId", "eventId") and isinstance(v, str) and v.strip():
                sv = v.strip()
                if sv not in seen_nested_recoveries:
                    seen_nested_recoveries.add(sv)
                    nested_recovery_ids.append(sv)
                if sv not in seen_obj_rec:
                    seen_obj_rec.add(sv)
                    obj_recovery_ids.append(sv)
        dup_keys = {k for k, c in counts.items() if c > 1}
        if dup_keys:
            has_dup = True
            for k, v in pairs:
                if k in dup_keys:
                    _collect_str_leaves(v)
        out: dict[str, Any] = {}
        live_objs.append(out)
        if dup_keys:
            prefold_pairs_by_obj_id[id(out)] = list(pairs)
        all_origins_for_out: list[Any] = list(obj_origin_vals)
        for k, v in pairs:
            out[k] = v
            if k == "provenance":
                if isinstance(v, dict) and id(v) in prefold_origins_by_obj_id:
                    all_origins_for_out.extend(prefold_origins_by_obj_id[id(v)])
                elif v is not None and not isinstance(v, dict):
                    all_origins_for_out.append(v)
            if isinstance(v, dict):
                dict_parent_by_obj_id[id(v)] = (id(out), k)
                if id(v) in records_by_obj_id and k not in records_by_obj_id[id(v)]["parent_keys"]:
                    records_by_obj_id[id(v)]["parent_keys"].append(k)
            elif isinstance(v, list):
                for it in v:
                    if isinstance(it, dict):
                        dict_parent_by_obj_id[id(it)] = (id(out), k)
                        if id(it) in records_by_obj_id and k not in records_by_obj_id[id(it)]["parent_keys"]:
                            records_by_obj_id[id(it)]["parent_keys"].append(k)
        if all_origins_for_out:
            prefold_origins_by_obj_id[id(out)] = all_origins_for_out
        if (
            obj_run_vals
            or obj_sc_vals
            or obj_sid_vals
            or obj_tl_id_vals
            or obj_tl_ep_vals
            or obj_receipt_ids
            or obj_milestone_ids
            or obj_recovery_ids
        ):
            rec_snap: dict[str, Any] = {
                "_obj_id": id(out),
                "is_root": False,
                "parent_keys": [],
                "run_vals": obj_run_vals,
                "sc_vals": obj_sc_vals,
                "sid_vals": obj_sid_vals,
                "tl_id_vals": obj_tl_id_vals,
                "tl_ep_vals": obj_tl_ep_vals,
                "receipt_ids": obj_receipt_ids,
                "milestone_ids": obj_milestone_ids,
                "recovery_ids": obj_recovery_ids,
            }
            object_records.append(rec_snap)
            records_by_obj_id[id(out)] = rec_snap
        return out

    obj = json.loads(raw_json, object_pairs_hook=_audit_pairs_hook, parse_constant=_reject_json_constant)
    top_pairs = last_pairs if isinstance(obj, dict) else None
    root_id = id(obj) if isinstance(obj, dict) else None
    obj_id_to_rec_idx: dict[int, int] = {rec_snap["_obj_id"]: idx for idx, rec_snap in enumerate(object_records)}
    for idx, rec_snap in enumerate(object_records):
        cur_oid = rec_snap["_obj_id"]
        rec_snap["rec_idx"] = idx
        rec_snap["is_root"] = (root_id is not None and cur_oid == root_id)
        # Resolve nearest recorded parent object in the true JSON nesting hierarchy (`P1-B`):
        # `None` iff the object is root or its nearest scope/ID ancestor is root.
        parent_rec_idx: int | None = None
        if not rec_snap["is_root"]:
            walk_oid = cur_oid
            seen_walk: set[int] = {walk_oid}
            while walk_oid in dict_parent_by_obj_id:
                p_oid, _p_k = dict_parent_by_obj_id[walk_oid]
                if p_oid in seen_walk:
                    break
                seen_walk.add(p_oid)
                if root_id is not None and p_oid == root_id:
                    parent_rec_idx = None
                    break
                if p_oid in obj_id_to_rec_idx:
                    parent_rec_idx = obj_id_to_rec_idx[p_oid]
                    break
                walk_oid = p_oid
        rec_snap["parent_rec_idx"] = parent_rec_idx
    for rec_snap in object_records:
        rec_snap.pop("_obj_id", None)
    nested_id_captures: dict[str, Any] = {
        "receipt_ids": nested_receipt_ids,
        "milestone_ids": nested_milestone_ids,
        "recovery_ids": nested_recovery_ids,
        "object_records": object_records,
        "prefold_origins_by_obj_id": prefold_origins_by_obj_id,
        "prefold_pairs_by_obj_id": prefold_pairs_by_obj_id,
    }
    return obj, has_dup, top_pairs, dup_key_text_leaves, nested_id_captures


def _json_loads_reject_duplicate_keys(raw_json: str) -> tuple[Any, bool]:
    """Parse strict JSON while detecting any duplicate object key and rejecting `NaN`/`Infinity` (`P0-01-E`, `P1-04`, `P1-09`, `P2-01`)."""
    obj, has_dup, _top_pairs, _dup_leaves, _nested_ids = _json_loads_with_audit(raw_json)
    return obj, has_dup


def _strict_str_or_empty(val: Any) -> str:
    """Return stripped `val` ONLY when `isinstance(val, str)`; otherwise `""` (never calls `str(10**5000)`, `P2-02`)."""
    return val.strip() if isinstance(val, str) else ""


def _safe_str_or_diag(val: Any, default: str = "") -> str:
    """Return `val` if `str`, `default` if `None`, else `_safe_diag_repr(val)` (never triggers 4300-digit `ValueError`, `P2-02`)."""
    if val is None:
        return default
    if isinstance(val, str):
        return val
    return _safe_diag_repr(val)


def _has_dispatch_receipt_id_claim(rec: dict[str, Any]) -> bool:
    """Return True when `dispatchReceiptId` is non-empty str OR any non-None non-str malformed claim without triggering `str(10**5000)` `ValueError` (`P2-02`)."""
    raw = rec.get("dispatchReceiptId")
    if raw is None:
        return False
    if isinstance(raw, str):
        return bool(raw.strip())
    return True


def _is_strict_zero_int(val: Any) -> bool:
    return type(val) is int and val == 0


def _is_strict_true(val: Any) -> bool:
    return val is True


def _extract_strict_str_id(rec: dict[str, Any], *keys: str) -> str:
    """Extract a strictly typed non-empty `str` identifier (`P1-06`: rejects `True` -> `'True'` coercion!)."""
    for k in keys:
        if k in rec and rec[k] is not None:
            v = rec[k]
            if type(v) is str and v.strip():
                return v.strip()
            return ""
    return ""


def _extract_strict_str_ids_all(
    rec: dict[str, Any],
    *keys: str,
) -> tuple[str, list[str], bool]:
    """Extract ALL strictly typed non-empty `str` IDs across alias keys (`recoveryEventId`, `eventId`, etc.) (`P0-A`).

    Returns `(canonical_id, all_valid_ids, has_conflict)`:
    - Inspects EVERY key in `keys` (never ignoring a second alias declaration).
    - `all_valid_ids` retains every distinct valid non-empty string for bidirectional tainting & cross-arm reuse checks.
    - `has_conflict` is True when any present non-None alias is invalid OR two aliases declare DIFFERENT valid IDs.
    - `canonical_id` is the unique valid string iff `not has_conflict and len(all_valid_ids) == 1`, else `""`.
    """
    valid_ids: list[str] = []
    seen: set[str] = set()
    has_invalid = False
    for k in keys:
        if k in rec and rec[k] is not None:
            v = rec[k]
            if type(v) is str and v.strip():
                sv = v.strip()
                if sv not in seen:
                    seen.add(sv)
                    valid_ids.append(sv)
            else:
                has_invalid = True
    has_conflict = has_invalid or len(valid_ids) > 1
    canonical = valid_ids[0] if (not has_conflict and len(valid_ids) == 1) else ""
    return canonical, valid_ids, has_conflict


def _is_finite_number(val: Any) -> bool:
    """Reject booleans, non-finite floats, and ints/floats outside exact IEEE-754 safe range (`abs(val) <= 2**53 - 1`, `P0-02-D`)."""
    if isinstance(val, bool):
        return False
    if type(val) is int:
        return abs(val) <= _MAX_EXACT_SAFE_INT
    if type(val) is float:
        return math.isfinite(val) and abs(val) <= _MAX_EXACT_SAFE_INT
    return False


def _strict_typed_equal(
    a: Any,
    b: Any,
    *,
    _active: set[tuple[int, int]] | None = None,
    _depth: int = 0,
    _max_depth: int = 128,
) -> bool:
    """Recursive type-strict structural equality (`True != 1`, `False != 0`, `1 != 1.0`, `P0-02-C`), failing closed on cycles/excessive depth."""
    if type(a) is not type(b):
        return False
    if _depth > _max_depth:
        return False
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        active = _active if _active is not None else set()
        pair = (id(a), id(b))
        if pair in active:
            return False
        active.add(pair)
        try:
            for k in a:
                if not _strict_typed_equal(a[k], b[k], _active=active, _depth=_depth + 1, _max_depth=_max_depth):
                    return False
            return True
        except RecursionError:
            return False
        finally:
            active.discard(pair)
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return False
        active = _active if _active is not None else set()
        pair = (id(a), id(b))
        if pair in active:
            return False
        active.add(pair)
        try:
            for x, y in zip(a, b):
                if not _strict_typed_equal(x, y, _active=active, _depth=_depth + 1, _max_depth=_max_depth):
                    return False
            return True
        except RecursionError:
            return False
        finally:
            active.discard(pair)
    return bool(a == b)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="strict")).hexdigest()


def _safe_rate(num: int, den: int) -> float | None:
    if den <= 0:
        return None
    return round(float(num) / float(den), 4)


def _read_jsonl_dicts(
    path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read JSONL dict rows and ALWAYS return `(valid_rows, corrupt_entries)` with zero silent-drop mode (`P0`, `P1-04`, `P2-01`)."""
    if not path.is_file():
        return [], []
    out: list[dict[str, Any]] = []
    corrupt: list[dict[str, Any]] = []
    empty_ids: dict[str, Any] = {
        "receipt_ids": [],
        "milestone_ids": [],
        "recovery_ids": [],
        "object_records": [],
        "prefold_origins_by_obj_id": {},
        "prefold_pairs_by_obj_id": {},
    }
    try:
        raw_text = path.read_text(encoding="utf-8", errors="strict")
    except (OSError, UnicodeDecodeError):
        corrupt.append(
            {
                "line_no": 0,
                "reason": "utf8_decode_or_read_error",
                "raw_line": "",
                "top_pairs": None,
                "dup_text_leaves": [],
                "nested_id_captures": dict(empty_ids),
            }
        )
        return out, corrupt

    for line_no, ln in enumerate(raw_text.splitlines(), start=1):
        if not ln.strip():
            continue
        try:
            obj, has_dup, top_pairs, dup_leaves, nested_ids = _json_loads_with_audit(ln)
        except (ValueError, RecursionError, OverflowError):
            corrupt.append(
                {
                    "line_no": line_no,
                    "reason": "json_parse_error",
                    "raw_line": ln,
                    "top_pairs": None,
                    "dup_text_leaves": [],
                    "nested_id_captures": dict(empty_ids),
                }
            )
            continue
        if has_dup:
            corrupt.append(
                {
                    "line_no": line_no,
                    "reason": "duplicate_json_key",
                    "raw_line": ln,
                    "top_pairs": top_pairs,
                    "dup_text_leaves": dup_leaves,
                    "nested_id_captures": nested_ids,
                }
            )
            continue
        if not isinstance(obj, dict):
            corrupt.append(
                {
                    "line_no": line_no,
                    "reason": "non_dict_json",
                    "raw_line": ln,
                    "top_pairs": None,
                    "dup_text_leaves": [],
                    "nested_id_captures": nested_ids,
                }
            )
            continue
        out.append(obj)
    return out, corrupt


def _canonical_timeline_key(rec: dict[str, Any]) -> str | None:
    """Require BOTH explicit non-empty `timelineId` AND exact safe integer `0 <= timelineEpoch <= _MAX_EXACT_SAFE_INT` (`P1-02`)."""
    ep = rec.get("timelineEpoch")
    raw_tl = rec.get("timelineId")
    if not _is_valid_safe_step_index(ep):
        return None
    if not isinstance(raw_tl, str) or not raw_tl.strip():
        return None
    return f"{raw_tl.strip()}@ep{ep}"


def _canonical_session_id(rec: dict[str, Any]) -> str | None:
    """Require explicit non-empty `sessionId` (ZERO silent default-session fabrication, `P1-02`)."""
    raw_sid = rec.get("sessionId")
    if not isinstance(raw_sid, str) or not raw_sid.strip():
        return None
    return raw_sid.strip()


def _resolve_inline_outcome_scope_dim_by_dim(
    outer_rec: dict[str, Any],
    inline_rec: dict[str, Any] | None,
    *,
    expected_run_id: str,
    expected_scenario_id: str,
    force_partial_on_conflict: bool = False,
) -> tuple[
    set[tuple[str, str]],
    bool,
    list[tuple[str | None, str | None, str | None, str | None, int | None]],
]:
    """Dimension-by-dimension scope resolution for inline proof outcomes across clean JSON & explicit Arm D (`P0-A`).

    Resolves `sessionId`, `timelineId`, and `timelineEpoch` independently, inheriting ONLY truly omitted
    dimensions (`key not in inline_rec`) from `outer_rec` and preserving every explicitly declared valid
    inline dimension so clean JSON, explicit Arm D, and duplicate-key JSONL agree identically.
    Returns `(target_scopes, inline_scope_conflict, inline_partial_patterns)` emitting BOTH parent-side
    and child-side partial patterns whenever an incomplete scope participates in a scope or ID conflict.
    """
    p_sid = _canonical_session_id(outer_rec)
    p_tl_id = _extract_strict_str_id(outer_rec, "timelineId") or None
    p_tl_ep: int | None = (
        int(outer_rec["timelineEpoch"])
        if ("timelineEpoch" in outer_rec and _is_valid_safe_step_index(outer_rec["timelineEpoch"]))
        else None
    )
    p_tl = f"{p_tl_id}@ep{p_tl_ep}" if (p_tl_id is not None and p_tl_ep is not None) else None

    target_scopes: set[tuple[str, str]] = set()
    if p_sid is not None and p_tl is not None:
        target_scopes.add((p_sid, p_tl))
    if inline_rec is None:
        outer_only_pats: list[tuple[str | None, str | None, str | None, str | None, int | None]] = []
        if (
            force_partial_on_conflict
            and (p_sid is None or p_tl is None)
            and (p_sid is not None or p_tl_id is not None or p_tl_ep is not None)
        ):
            outer_only_pats.append((expected_run_id, expected_scenario_id, p_sid, p_tl_id, p_tl_ep))
        return target_scopes, False, outer_only_pats

    if "sessionId" not in inline_rec:
        eff_sid = p_sid
        sid_conflict = False
    else:
        raw_s = inline_rec["sessionId"]
        if isinstance(raw_s, str) and raw_s.strip():
            eff_sid = raw_s.strip()
            sid_conflict = p_sid is not None and eff_sid != p_sid
        else:
            eff_sid = None
            sid_conflict = True

    if "timelineId" not in inline_rec:
        eff_tl_id = p_tl_id
        tl_id_conflict = False
    else:
        raw_t = inline_rec["timelineId"]
        if isinstance(raw_t, str) and raw_t.strip():
            eff_tl_id = raw_t.strip()
            tl_id_conflict = p_tl_id is not None and eff_tl_id != p_tl_id
        else:
            eff_tl_id = None
            tl_id_conflict = True

    if "timelineEpoch" not in inline_rec:
        eff_tl_ep = p_tl_ep
        tl_ep_conflict = False
    else:
        raw_e = inline_rec["timelineEpoch"]
        if _is_valid_safe_step_index(raw_e):
            eff_tl_ep = int(raw_e)
            tl_ep_conflict = p_tl_ep is not None and eff_tl_ep != p_tl_ep
        else:
            eff_tl_ep = None
            tl_ep_conflict = True

    inl_run_bad = "runId" in inline_rec and (
        not isinstance(inline_rec["runId"], str)
        or not inline_rec["runId"].strip()
        or inline_rec["runId"].strip() != expected_run_id
    )
    inl_sc_bad = "scenarioId" in inline_rec and (
        not isinstance(inline_rec["scenarioId"], str)
        or not inline_rec["scenarioId"].strip()
        or inline_rec["scenarioId"].strip() != expected_scenario_id
    )

    inline_scope_conflict = sid_conflict or tl_id_conflict or tl_ep_conflict or inl_run_bad or inl_sc_bad
    any_conflict = inline_scope_conflict or force_partial_on_conflict
    inline_partial_pats: list[tuple[str | None, str | None, str | None, str | None, int | None]] = []
    if eff_sid is not None and eff_tl_id is not None and eff_tl_ep is not None:
        target_scopes.add((eff_sid, f"{eff_tl_id}@ep{eff_tl_ep}"))
    elif any_conflict and (eff_sid is not None or eff_tl_id is not None or eff_tl_ep is not None):
        child_pat = (expected_run_id, expected_scenario_id, eff_sid, eff_tl_id, eff_tl_ep)
        inline_partial_pats.append(child_pat)
    if (p_sid is None or p_tl is None) and any_conflict and (p_sid is not None or p_tl_id is not None or p_tl_ep is not None):
        parent_pat = (expected_run_id, expected_scenario_id, p_sid, p_tl_id, p_tl_ep)
        if parent_pat not in inline_partial_pats:
            inline_partial_pats.append(parent_pat)
    return target_scopes, inline_scope_conflict, inline_partial_pats


def _composite_key(
    *,
    run_id: str,
    scenario_id: str,
    session_id: str,
    timeline_key: str,
    record_id: str | int,
) -> tuple[str, str, str, str, str]:
    rid_s = record_id if isinstance(record_id, str) else _safe_str_or_diag(record_id)
    return (run_id, scenario_id, session_id, timeline_key, rid_s)


# ---------------------------------------------------------------------------
# P0-02: Zero-Loss Action-Type-Specific Normalization
# ---------------------------------------------------------------------------

_ALLOWED_ACTION_KEYS_BY_OP: dict[str, frozenset[str]] = {
    "click": frozenset({"op", "ref", "x", "y", "button"}),
    "select": frozenset({"op", "ref", "value"}),
    "type": frozenset({"op", "ref", "text", "submit"}),
    "press_key": frozenset({"op", "key", "ms"}),
    "wait": frozenset({"op", "ms"}),
    "scroll": frozenset({"op", "deltaY", "ref", "x", "y"}),
    "hover": frozenset({"op", "ref", "x", "y"}),
    "drag": frozenset({"op", "fromRef", "toRef", "fromX", "fromY", "toX", "toY"}),
}


def _normalize_action_for_equality(action: Any) -> dict[str, Any] | None:
    """Zero-loss action-type-specific canonicalization (`P0-02`).

    - Rejects unknown keys AND explicit `None` values on any key (zero silent field dropping!).
    - Rejects `NaN`/`±inf` via `_is_finite_number`, and preserves exact float coordinates (ZERO rounding!).
    - Preserves exact characters on `text`, `value`, AND `press_key.key` (ZERO `.strip()`!).
    """
    if not isinstance(action, dict):
        return None
    raw_op = action.get("op")
    if not isinstance(raw_op, str) or not raw_op or raw_op != raw_op.strip():
        return None
    op = raw_op.lower()
    allowed_keys = _ALLOWED_ACTION_KEYS_BY_OP.get(op)
    if allowed_keys is None:
        return None
    # Reject unknown keys AND explicit `None` values!
    for k, v in action.items():
        if k not in allowed_keys or v is None:
            return None

    norm: dict[str, Any] = {"op": op}

    def _req_exact_id(key: str) -> str | None:
        val = action.get(key)
        if not isinstance(val, str) or not val or val != val.strip():
            return None
        return val

    def _req_exact_coord(key: str) -> int | float | None:
        val = action.get(key)
        if not _is_finite_number(val):
            return None
        return val

    def _req_exact_int(
        key: str,
        *,
        min_val: int | None = None,
        max_val: int | None = None,
    ) -> int | None:
        val = action.get(key)
        if not _is_exact_int(val) or abs(val) > _MAX_EXACT_SAFE_INT:
            return None
        if min_val is not None and val < min_val:
            return None
        if max_val is not None and val > max_val:
            return None
        return val

    if op in ("click", "hover"):
        has_ref = "ref" in action
        has_xy = ("x" in action) or ("y" in action)
        if has_ref == has_xy:
            return None
        if has_ref:
            ref = _req_exact_id("ref")
            if ref is None:
                return None
            norm["ref"] = ref
        else:
            if "x" not in action or "y" not in action:
                return None
            x = _req_exact_coord("x")
            y = _req_exact_coord("y")
            if x is None or y is None:
                return None
            norm["x"] = x
            norm["y"] = y
        if op == "click" and "button" in action:
            btn = _req_exact_id("button")
            if btn not in ("left", "right", "middle"):
                return None
            norm["button"] = btn
        return norm

    if op == "select":
        ref = _req_exact_id("ref")
        val = action.get("value")
        if ref is None or not isinstance(val, str) or val == "":
            return None
        norm["ref"] = ref
        norm["value"] = val
        return norm

    if op == "type":
        txt = action.get("text")
        if not isinstance(txt, str) or txt == "":
            return None
        norm["text"] = txt
        if "ref" in action:
            ref = _req_exact_id("ref")
            if ref is None:
                return None
            norm["ref"] = ref
        if "submit" in action:
            if type(action["submit"]) is not bool:
                return None
            norm["submit"] = action["submit"]
        return norm

    if op == "press_key":
        k = action.get("key")
        # Lossless: NEVER `.strip()` `key`! Reject empty/whitespace-only string.
        if not isinstance(k, str) or not k.strip():
            return None
        norm["key"] = k
        if "ms" in action:
            ms = _req_exact_int("ms", min_val=1, max_val=10000)
            if ms is None:
                return None
            norm["ms"] = ms
        return norm

    if op == "wait":
        ms = _req_exact_int("ms", min_val=1, max_val=30000)
        if ms is None:
            return None
        norm["ms"] = ms
        return norm

    if op == "scroll":
        dy = _req_exact_int("deltaY", min_val=-10000, max_val=10000)
        if dy is None or dy == 0:
            return None
        norm["deltaY"] = dy
        has_ref = "ref" in action
        has_xy = ("x" in action) or ("y" in action)
        if has_ref and has_xy:
            return None
        if has_ref:
            ref = _req_exact_id("ref")
            if ref is None:
                return None
            norm["ref"] = ref
        elif has_xy:
            if "x" not in action or "y" not in action:
                return None
            x = _req_exact_coord("x")
            y = _req_exact_coord("y")
            if x is None or y is None:
                return None
            norm["x"] = x
            norm["y"] = y
        return norm

    if op == "drag":
        has_refs = ("fromRef" in action) or ("toRef" in action)
        has_coords = any(k in action for k in ("fromX", "fromY", "toX", "toY"))
        if has_refs == has_coords:
            return None
        if has_refs:
            fr = _req_exact_id("fromRef")
            tr = _req_exact_id("toRef")
            if fr is None or tr is None:
                return None
            norm["fromRef"] = fr
            norm["toRef"] = tr
            return norm
        if not all(k in action for k in ("fromX", "fromY", "toX", "toY")):
            return None
        fx, fy = _req_exact_coord("fromX"), _req_exact_coord("fromY")
        tx, ty = _req_exact_coord("toX"), _req_exact_coord("toY")
        if None in (fx, fy, tx, ty):
            return None
        norm["fromX"] = fx
        norm["fromY"] = fy
        norm["toX"] = tx
        norm["toY"] = ty
        return norm

    return None


# ---------------------------------------------------------------------------
# P1-01: Unified Authoritative Dual-Zero Quality Gate (No Fallback / No Non-Dict Coercion)
# ---------------------------------------------------------------------------


def verify_dual_zero_quality_gate(
    summary: Any,
    *,
    candidate_summary: Any = None,
    candidate_summary_present: bool = False,
    top_level_fields: dict[str, Any] | None = None,
    turn: dict[str, Any] | None = None,
    source_label: str = "run",
) -> tuple[bool, list[str]]:
    """Fail-closed authoritative dual-zero quality gate (`P1-01`).

    - Rejects missing or non-dict `summary`.
    - Rejects non-dict `candidate_summary` whenever `candidate_summary_present=True` (never ignores corrupt summary!).
    - Rejects ANY non-zero value or conflict across authoritative summary, candidate summary, top-level fields, and turn.
    """
    reasons: list[str] = []
    if not isinstance(summary, dict):
        return False, [f"missing_or_invalid_authoritative_quality_summary:{source_label}"]
    for key in ("illegalActionLoops", "auditRejections"):
        if key not in summary:
            reasons.append(f"missing_{key}:{source_label}")
        elif not _is_strict_zero_int(summary.get(key)):
            reasons.append(f"nonzero_or_invalid_{key}:{_safe_diag_repr(summary.get(key))}@{source_label}")

    if candidate_summary_present:
        if not isinstance(candidate_summary, dict):
            reasons.append(f"malformed_non_dict_candidate_summary@{source_label}")
        elif candidate_summary is not summary:
            for key in ("illegalActionLoops", "auditRejections"):
                if key not in candidate_summary or not _is_strict_zero_int(candidate_summary.get(key)):
                    reasons.append(f"candidate_summary_invalid_{key}:{_safe_diag_repr(candidate_summary.get(key))}@{source_label}")
                elif key in summary and candidate_summary.get(key) != summary.get(key):
                    reasons.append(f"candidate_summary_conflicts_authoritative_{key}@{source_label}")

    if isinstance(top_level_fields, dict) and top_level_fields is not summary:
        for key in ("illegalActionLoops", "auditRejections"):
            if key in top_level_fields:
                if not _is_strict_zero_int(top_level_fields.get(key)):
                    reasons.append(f"top_level_invalid_{key}:{_safe_diag_repr(top_level_fields.get(key))}@{source_label}")
                elif key in summary and top_level_fields.get(key) != summary.get(key):
                    reasons.append(f"top_level_conflicts_summary_{key}@{source_label}")

    if isinstance(turn, dict):
        for t_key in ("illegalActionLoops", "auditRejections", "auditRejectedCount"):
            if t_key in turn and not _is_strict_zero_int(turn.get(t_key)):
                reasons.append(f"turn_nonzero_or_invalid_{t_key}:{_safe_diag_repr(turn.get(t_key))}")
    return len(reasons) == 0, reasons


def verify_zero_illegal_action_loops_strict(
    match_summary: Any,
    *,
    source_label: str = "run",
) -> int:
    """Strictly fail-closed wrapper enforcing dual-zero quality gate (`illegalActionLoops == 0` & `auditRejections == 0`)."""
    ok, reasons = verify_dual_zero_quality_gate(match_summary, source_label=source_label)
    if not ok:
        raise ValueError(f"Dual-zero quality gate failed for {source_label}: {'; '.join(reasons)}")
    return 0


# ---------------------------------------------------------------------------
# P0-01 / P0-02 / P1-02: Real Stage-Aware Observation Entity Index
# ---------------------------------------------------------------------------


def _extract_obs_dict_native_texts(obs: dict[str, Any]) -> list[str]:
    texts: list[str] = []
    if not isinstance(obs, dict):
        return texts
    for k in ("title", "screenTitle"):
        val = _strict_str_or_empty(obs.get(k))
        if val:
            texts.append(val)
    for blk in obs.get("visibleTextBlocks") or ():
        if isinstance(blk, dict):
            txt = _strict_str_or_empty(blk.get("text"))
            if txt:
                texts.append(txt)
        elif isinstance(blk, str) and blk.strip():
            texts.append(blk.strip())
    for elem in obs.get("elements") or ():
        if isinstance(elem, dict):
            nm = _strict_str_or_empty(elem.get("name"))
            if nm:
                texts.append(nm)
    return texts


def _extract_turn_native_texts(turn: dict[str, Any]) -> list[str]:
    obs = turn.get("observationBefore")
    return _extract_obs_dict_native_texts(obs) if isinstance(obs, dict) else []


def _extract_native_element_coords_by_ref(
    obs_or_turn: dict[str, Any] | None,
    *,
    coord_space: str = "pixel",
) -> dict[str, tuple[int, int]]:
    """Derive authoritative per-element `(cx, cy)` integer geometry from `observationBefore.elements` using the EXACT renderer formula (`P0-01-E`).

    Duplicate/conflicting `ref` entries with mismatched geometry are bidirectionally excluded so forged coordinates cannot borrow another element's geometry!
    """
    if not isinstance(obs_or_turn, dict):
        return {}
    obs = obs_or_turn.get("observationBefore") if isinstance(obs_or_turn.get("observationBefore"), dict) else obs_or_turn
    if not isinstance(obs, dict):
        return {}
    vp = obs.get("viewport") if isinstance(obs.get("viewport"), dict) else {}
    vw_raw = vp.get("width")
    vh_raw = vp.get("height")
    vw = max(1, int(vw_raw)) if (_is_finite_number(vw_raw) and float(vw_raw) > 0) else 1280
    vh = max(1, int(vh_raw)) if (_is_finite_number(vh_raw) and float(vh_raw) > 0) else 800
    centers = obs.get("elementsNormalizedCenters") if isinstance(obs.get("elementsNormalizedCenters"), dict) else {}
    eff_cs = coord_space.strip().lower() if isinstance(coord_space, str) and coord_space.strip() else ("pixel" if coord_space is None else _safe_diag_repr(coord_space))

    coords_by_ref: dict[str, tuple[int, int]] = {}
    tainted_refs: set[str] = set()
    for el in obs.get("elements") or ():
        if not isinstance(el, dict):
            continue
        ref = _extract_strict_str_id(el, "ref")
        if not ref or ref in tainted_refs:
            continue
        has_bbox_key = "bbox" in el and el.get("bbox") is not None
        bbox = el.get("bbox")
        bbox_complete = (
            isinstance(bbox, dict)
            and all(k in bbox for k in ("x", "y", "width", "height"))
            and all(_is_finite_number(bbox[k]) for k in ("x", "y", "width", "height"))
        )
        c_pt = centers.get(ref)
        c_pt_valid = (
            isinstance(c_pt, (list, tuple))
            and len(c_pt) == 2
            and _is_finite_number(c_pt[0])
            and _is_finite_number(c_pt[1])
        )
        cx_cy: tuple[int, int] | None = None
        if eff_cs == "pixel":
            if has_bbox_key:
                # Partial/malformed `bbox` (e.g., missing `y`/`width`/`height`, `None`, or `bool`) MUST NEVER default to `0` (`P0-01-E`)!
                if not bbox_complete:
                    tainted_refs.add(ref)
                    coords_by_ref.pop(ref, None)
                    continue
                assert isinstance(bbox, dict)
                cx, cy = _convert_point_to_coord_space(
                    float(bbox["x"]) + float(bbox["width"]) / 2.0,
                    float(bbox["y"]) + float(bbox["height"]) / 2.0,
                    viewport_w=vw,
                    viewport_h=vh,
                    coord_space="pixel",
                    source_is_norm1000=False,
                )
                cx_cy = (int(cx), int(cy))
            elif c_pt_valid:
                cx, cy = _convert_point_to_coord_space(
                    float(c_pt[0]),
                    float(c_pt[1]),
                    viewport_w=vw,
                    viewport_h=vh,
                    coord_space="pixel",
                    source_is_norm1000=True,
                )
                cx_cy = (int(cx), int(cy))
            else:
                # Element completely lacks valid native geometry -> NEVER synthesize `(0, 0)` authorization (`P0-01-E`)!
                tainted_refs.add(ref)
                coords_by_ref.pop(ref, None)
                continue
        else:
            if c_pt_valid:
                cx, cy = _convert_point_to_coord_space(
                    float(c_pt[0]),
                    float(c_pt[1]),
                    viewport_w=vw,
                    viewport_h=vh,
                    coord_space="norm1000",
                    source_is_norm1000=True,
                )
                cx_cy = (int(cx), int(cy))
            elif bbox_complete:
                assert isinstance(bbox, dict)
                cx, cy = _convert_point_to_coord_space(
                    float(bbox["x"]) + float(bbox["width"]) / 2.0,
                    float(bbox["y"]) + float(bbox["height"]) / 2.0,
                    viewport_w=vw,
                    viewport_h=vh,
                    coord_space="norm1000",
                    source_is_norm1000=False,
                )
                cx_cy = (int(cx), int(cy))
            else:
                tainted_refs.add(ref)
                coords_by_ref.pop(ref, None)
                continue
        if ref in coords_by_ref and coords_by_ref[ref] != cx_cy:
            tainted_refs.add(ref)
            coords_by_ref.pop(ref, None)
        else:
            coords_by_ref[ref] = cx_cy
    return coords_by_ref


def _build_stage_aware_observation_index(
    turns: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Build real stage-aware observation entity index with reserved canonical step/stage namespace & bidirectional tainting (`P0-01-A`, `P0-02`).

    - Canonical `_EVIDENCE_STEP_REF_RE` (`s{N}`, `s{N}-before`, `s{N}-after`, etc.) belongs strictly to `(step, stage)`.
    - Any explicit alias matching `_EVIDENCE_STEP_REF_RE` with a mismatched step or stage (e.g., `t10["beforeEvidenceRef"] = "s10-after"`)
      taints BOTH the alias AND the target/source `(step, stage)` entries and is NEVER placed in `by_alias`!
    - Any explicit non-canonical alias colliding across two distinct observations is bidirectionally tainted and excluded!
    """
    by_step_stage: dict[tuple[int, str], dict[str, Any]] = {}
    tainted_step_stages: set[tuple[int, str]] = set()
    by_alias: dict[str, dict[str, Any]] = {}
    dup_aliases: set[str] = set()

    def _reg_alias(alias: str, entity: dict[str, Any]) -> None:
        a = alias.strip()
        if not a:
            return
        m_can = _EVIDENCE_STEP_REF_RE.match(a)
        if m_can:
            a_step = _parse_safe_nonneg_int_str(m_can.group(1), require_canonical=False)
            a_stage = (m_can.group(2) or "before").lower()
            ent_key = (int(entity["stepIndex"]), str(entity["stage"]))
            if a_step is None or (a_step, a_stage) != ent_key:
                dup_aliases.add(a)
                dup_aliases.add(a.lower())
                if a_step is not None:
                    tainted_step_stages.add((a_step, a_stage))
                tainted_step_stages.add(ent_key)
                by_alias.pop(a, None)
            return
        if a in dup_aliases or a.lower() in dup_aliases:
            return
        if a in by_alias:
            if by_alias[a]["entity_id"] != entity["entity_id"]:
                dup_aliases.add(a)
                by_alias.pop(a, None)
            return
        by_alias[a] = entity

    for t in turns:
        if not isinstance(t, dict):
            continue
        s_idx = t.get("stepIndex")
        if not _is_valid_safe_step_index(s_idx):
            continue
        t_sid = _canonical_session_id(t)
        t_tl = _canonical_timeline_key(t)
        # Distinguish truly omitted `runId`/`scenarioId` (`""`) from explicit `None`/blank/non-str (`None`, fails closed!) (`P1-02`).
        if "runId" not in t:
            t_run: str | None = ""
        else:
            rv_raw = t["runId"]
            t_run = rv_raw.strip() if (isinstance(rv_raw, str) and rv_raw.strip()) else None
        if "scenarioId" not in t:
            t_sc: str | None = ""
        else:
            sv_raw = t["scenarioId"]
            t_sc = sv_raw.strip() if (isinstance(sv_raw, str) and sv_raw.strip()) else None
        obs_b = t.get("observationBefore")
        if isinstance(obs_b, dict):
            ent_b = {
                "entity_id": f"s{s_idx}:before",
                "stepIndex": int(s_idx),
                "stage": "before",
                "runId": t_run,
                "scenarioId": t_sc,
                "sessionId": t_sid,
                "timelineKey": t_tl,
                "obs": obs_b,
                "turn": t,
                "texts": _extract_obs_dict_native_texts(obs_b),
            }
            if (int(s_idx), "before") in by_step_stage:
                tainted_step_stages.add((int(s_idx), "before"))
                by_step_stage.pop((int(s_idx), "before"), None)
            elif (int(s_idx), "before") not in tainted_step_stages:
                by_step_stage[(int(s_idx), "before")] = ent_b
            for raw_a in (
                t.get("beforeEvidenceRef"),
                obs_b.get("observationId"),
                obs_b.get("evidenceRef"),
            ):
                if isinstance(raw_a, str) and raw_a.strip():
                    _reg_alias(raw_a, ent_b)

        obs_a = t.get("observationAfter")
        if isinstance(obs_a, dict):
            ent_a = {
                "entity_id": f"s{s_idx}:after",
                "stepIndex": int(s_idx),
                "stage": "after",
                "runId": t_run,
                "scenarioId": t_sc,
                "sessionId": t_sid,
                "timelineKey": t_tl,
                "obs": obs_a,
                "turn": t,
                "texts": _extract_obs_dict_native_texts(obs_a),
            }
            if (int(s_idx), "after") in by_step_stage:
                tainted_step_stages.add((int(s_idx), "after"))
                by_step_stage.pop((int(s_idx), "after"), None)
            elif (int(s_idx), "after") not in tainted_step_stages:
                by_step_stage[(int(s_idx), "after")] = ent_a
            for raw_a in (
                t.get("afterEvidenceRef"),
                obs_a.get("observationId"),
                obs_a.get("evidenceRef"),
            ):
                if isinstance(raw_a, str) and raw_a.strip():
                    _reg_alias(raw_a, ent_a)

    for t_key in tainted_step_stages:
        by_step_stage.pop(t_key, None)

    return {
        "by_step_stage": by_step_stage,
        "tainted_step_stages": tainted_step_stages,
        "by_alias": by_alias,
        "dup_aliases": dup_aliases,
    }


def _resolve_evidence_ref_to_observation(
    ev_ref: str,
    *,
    obs_index: dict[str, Any],
) -> dict[str, Any] | None:
    """Resolve an `evidenceRef` strictly to a real stage-aware observation entity (`P0-01-A`, `P0-02`).

    - Canonical step/stage refs (`_EVIDENCE_STEP_REF_RE`) resolve EXCLUSIVELY via `by_step_stage` (NEVER shadowed by `by_alias`!).
    - Tainted step/stage entries or duplicate-tainted explicit aliases ALWAYS return `None`.
    """
    ref = _strict_str_or_empty(ev_ref)
    if not ref:
        return None
    dup_aliases = obs_index.get("dup_aliases") or ()
    if ref in dup_aliases or ref.lower() in dup_aliases:
        return None
    m = _EVIDENCE_STEP_REF_RE.match(ref)
    if m:
        step_num = _parse_safe_nonneg_int_str(m.group(1), require_canonical=False)
        if step_num is None:
            return None
        stage = (m.group(2) or "before").lower()
        if (step_num, stage) in (obs_index.get("tainted_step_stages") or ()):
            return None
        ent = (obs_index.get("by_step_stage") or {}).get((step_num, stage))
        # Verify returned entity's `(stepIndex, stage)` strictly matches the requested canonical key (`P1-02`)!
        if (
            not isinstance(ent, dict)
            or not _is_valid_safe_step_index(ent.get("stepIndex"))
            or int(ent["stepIndex"]) != step_num
            or ent.get("stage") != stage
        ):
            return None
        return ent
    if ref in (obs_index.get("by_alias") or {}):
        ent = obs_index["by_alias"][ref]
        if (
            not isinstance(ent, dict)
            or not _is_valid_safe_step_index(ent.get("stepIndex"))
            or ent.get("stage") not in ("before", "after")
        ):
            return None
        if (int(ent["stepIndex"]), str(ent["stage"])) in (obs_index.get("tainted_step_stages") or ()):
            return None
        return ent
    return None


def collect_causal_native_observation_texts(
    turns: Sequence[dict[str, Any]],
    *,
    max_step: int,
    timeline_epoch: int | None = None,
    session_id: str | None = None,
    timeline_id: str | None = None,
    run_id: str | None = None,
    scenario_id: str | None = None,
) -> list[str]:
    """Collect strictly game-native `observationBefore` texts from turns `0 <= stepIndex <= max_step` with STRICT `(run, scenario, session, timeline)` key-existence & non-wildcard scope matching (`P1-02`)."""
    if not _is_valid_safe_step_index(max_step):
        raise ValueError(f"max_step must be exact safe int >= 0, got {_safe_diag_repr(max_step)}")
    eff_run = run_id.strip() if isinstance(run_id, str) and run_id.strip() else ""
    eff_sc = scenario_id.strip() if isinstance(scenario_id, str) and scenario_id.strip() else ""
    texts: list[str] = []
    for t in turns:
        if not isinstance(t, dict):
            continue
        # Key-existence & non-wildcard strict check: explicit `None`/blank/non-str OR explicit `runId`/`scenarioId` != target (EVEN when target is `""`!) NEVER enters native authorization (`P1-02`)!
        if not _rec_matches_required_run_and_scenario(t, eff_run, eff_sc, allow_unscoped_inherit=True):
            continue
        s_idx = t.get("stepIndex")
        if not _is_valid_safe_step_index(s_idx) or s_idx > max_step:
            continue
        if session_id is not None:
            t_sid = _canonical_session_id(t)
            if t_sid is None or t_sid != session_id:
                continue
        if timeline_id is not None:
            t_tl_id = _extract_strict_str_id(t, "timelineId")
            if not t_tl_id or t_tl_id != timeline_id:
                continue
        if timeline_epoch is not None:
            t_ep = t.get("timelineEpoch")
            if not _is_exact_int(t_ep) or t_ep != timeline_epoch:
                continue
        texts.extend(_extract_turn_native_texts(t))
    return texts


def _is_cjk_ideograph(ch: str) -> bool:
    return "\u3400" <= ch <= "\u9fff"


def _is_non_ascii_word_char(ch: str) -> bool:
    if ord(ch) < 128:
        return False
    cat = unicodedata.category(ch)
    return bool(cat) and cat[0] in ("L", "N", "M")


def _is_non_cjk_unicode_word_char(ch: str) -> bool:
    if _is_cjk_ideograph(ch):
        return False
    if ord(ch) < 128:
        return ("a" <= ch <= "z") or ("0" <= ch <= "9") or ch in ("_", ".", "-")
    cat = unicodedata.category(ch)
    return bool(cat) and cat[0] in ("L", "N", "M")


def _extract_non_cjk_unicode_word_runs(text: str) -> list[str]:
    """Extract contiguous non-CJK Unicode word runs (ASCII, Greek, Cyrillic, Kana, Hangul, accented Latin, digits)."""
    low = _norm_ws(text if isinstance(text, str) else "").lower()
    runs: list[str] = []
    cur: list[str] = []
    for ch in low:
        if _is_non_cjk_unicode_word_char(ch):
            cur.append(ch)
        else:
            if cur:
                tok = "".join(cur).strip(".-")
                if tok:
                    runs.append(tok)
                cur = []
    if cur:
        tok = "".join(cur).strip(".-")
        if tok:
            runs.append(tok)
    return runs


def _extract_native_and_query_tokens(texts: Sequence[str]) -> set[str]:
    """Extract normalized substantive tokens across ASCII, CJK, and non-CJK Unicode word scripts (`P0-01-B`, `P0-01-E`)."""
    tokens = _extract_core_answer_tokens(texts, entity_phrases=())
    for raw in texts:
        low = _norm_ws(raw if isinstance(raw, str) else "").lower()
        for m in _PATH_OR_SLUG_TOKEN_RE.finditer(low):
            tokens.add(m.group(0).lower())
        for m in re.finditer(r"[a-z0-9_.-]{2,}", low):
            tok = m.group(0).lower()
            tokens.add(tok)
            for sub in re.split(r"[_.-]+", tok):
                if len(sub) >= 2:
                    tokens.add(sub)
        for run in _extract_non_cjk_unicode_word_runs(low):
            if len(run) >= 2:
                tokens.add(run)
                for sub in re.split(r"[_.-]+", run):
                    if len(sub) >= 2:
                        tokens.add(sub)
    return tokens


_REQUIRED_OBS_ENTITY_KEYS = (
    "entity_id",
    "stepIndex",
    "stage",
    "runId",
    "scenarioId",
    "sessionId",
    "timelineKey",
    "obs",
    "turn",
    "texts",
)


def _obs_entity_matches_context(
    ent: dict[str, Any] | None,
    *,
    expected_session_id: str | None,
    expected_timeline_key: str | None,
    expected_run_id: str = "",
    expected_scenario_id: str = "",
    expected_step: int | None = None,
    expected_stage: str | None = None,
    anchor_turn: dict[str, Any] | None = None,
    dedup_turns_by_step: dict[int, dict[str, Any]] | None = None,
) -> bool:
    """Verify full entity, canonical index key, turn, and derived-text consistency for a resolved `obs_index` entity (`P1-02`).

    Requires ALL 10 builder-promised keys (`entity_id`, `stepIndex`, `stage`, `runId`, `scenarioId`, `sessionId`,
    `timelineKey`, `obs`, `turn`, `texts`) to be present with valid non-`None` types (preserving `""` when legacy
    turns omit `runId`/`scenarioId`, NEVER allowing missing keys or `None` to bypass validation)!
    """
    if not isinstance(ent, dict) or not all(k in ent for k in _REQUIRED_OBS_ENTITY_KEYS):
        return False
    ent_turn = ent["turn"]
    if not isinstance(ent_turn, dict):
        return False
    e_sid = _canonical_session_id(ent_turn)
    e_tl = _canonical_timeline_key(ent_turn)
    e_step = ent["stepIndex"]
    e_stage = ent["stage"]
    if e_sid is None or e_tl is None or e_sid != expected_session_id or e_tl != expected_timeline_key:
        return False
    if not _is_valid_safe_step_index(e_step) or not _is_valid_safe_step_index(ent_turn.get("stepIndex")) or e_step != ent_turn.get("stepIndex") or e_stage not in ("before", "after"):
        return False
    if expected_step is not None and e_step != expected_step:
        return False
    if expected_stage is not None and e_stage != expected_stage:
        return False

    # Mandatory entity metadata & derived-text consistency (`P1-02`)!
    if not isinstance(ent["sessionId"], str) or ent["sessionId"].strip() != e_sid:
        return False
    if not isinstance(ent["timelineKey"], str) or ent["timelineKey"].strip() != e_tl:
        return False
    if not isinstance(ent["entity_id"], str) or ent["entity_id"] != f"s{int(e_step)}:{e_stage}":
        return False

    turn_obs_key = "observationBefore" if e_stage == "before" else "observationAfter"
    if not isinstance(ent["obs"], dict) or not _strict_typed_equal(ent["obs"], ent_turn.get(turn_obs_key)):
        return False
    if not isinstance(ent["texts"], list):
        return False
    recomputed_texts = _extract_obs_dict_native_texts(ent["obs"])
    if not _strict_typed_equal(ent["texts"], recomputed_texts):
        return False

    if isinstance(anchor_turn, dict):
        if "runId" in anchor_turn and (not isinstance(anchor_turn["runId"], str) or not anchor_turn["runId"].strip()):
            return False
        if "scenarioId" in anchor_turn and (not isinstance(anchor_turn["scenarioId"], str) or not anchor_turn["scenarioId"].strip()):
            return False
    anchor_run = _extract_strict_str_id(anchor_turn, "runId") if isinstance(anchor_turn, dict) else ""
    anchor_sc = _extract_strict_str_id(anchor_turn, "scenarioId") if isinstance(anchor_turn, dict) else ""
    exp_run_clean = _strict_str_or_empty(expected_run_id)
    exp_sc_clean = _strict_str_or_empty(expected_scenario_id)
    # Reject explicit conflict between expected `(run, sc)` and `anchor_turn`'s `(run, sc)` (`P1-02`)!
    if exp_run_clean and anchor_run and exp_run_clean != anchor_run:
        return False
    if exp_sc_clean and anchor_sc and exp_sc_clean != anchor_sc:
        return False
    eff_run = exp_run_clean or anchor_run
    eff_sc = exp_sc_clean or anchor_sc

    # Strict key-existence validation on raw `ent_turn`: ONLY truly absent keys may inherit `""`;
    # explicit `None`, blank `"   "`, or non-string MUST fail closed (`P1-02`)!
    t_run = ""
    if "runId" in ent_turn:
        rv_t = ent_turn["runId"]
        if not isinstance(rv_t, str) or not rv_t.strip():
            return False
        t_run = rv_t.strip()
        if eff_run:
            if t_run != eff_run:
                return False
        elif anchor_turn is not None:
            return False
    if not isinstance(ent["runId"], str):
        return False
    ent_run = ent["runId"].strip()
    if ent_run != t_run:
        return False
    if ent_run:
        if eff_run:
            if ent_run != eff_run:
                return False
        elif anchor_turn is not None:
            return False

    t_sc = ""
    if "scenarioId" in ent_turn:
        sv_t = ent_turn["scenarioId"]
        if not isinstance(sv_t, str) or not sv_t.strip():
            return False
        t_sc = sv_t.strip()
        if eff_sc:
            if t_sc != eff_sc:
                return False
        elif anchor_turn is not None:
            return False
    if not isinstance(ent["scenarioId"], str):
        return False
    ent_sc = ent["scenarioId"].strip()
    if ent_sc != t_sc:
        return False
    if ent_sc:
        if eff_sc:
            if ent_sc != eff_sc:
                return False
        elif anchor_turn is not None:
            return False

    if dedup_turns_by_step is not None:
        auth_t = dedup_turns_by_step.get(int(e_step))
        if auth_t is None or not _strict_typed_equal(ent_turn, auth_t):
            return False
    return True


def _extract_standalone_single_char_tokens(texts: Sequence[str]) -> set[str]:
    """Extract standalone ASCII alnums, Unicode-boundary single non-ASCII `L`/`N` chars (e.g. `【龘】`, `龘。`), AND ALL Unicode `S`-category symbols (both ASCII `+`, `$`, `=` AND non-ASCII `🔑`, `P0-01-E`)."""
    singles: set[str] = set()
    for raw in texts:
        low = _norm_ws(raw if isinstance(raw, str) else "").lower()
        for m in re.finditer(r"(?<![a-z0-9_])([a-z0-9])(?![a-z0-9_])", low):
            singles.add(m.group(1))
        n = len(low)
        for idx, ch in enumerate(low):
            cat = unicodedata.category(ch)
            if not cat:
                continue
            if cat[0] == "S":
                # ALL Unicode `S`-category symbols (ASCII `+`, `$`, `=`, etc. AND non-ASCII `🔑`) are extracted!
                singles.add(ch)
                continue
            if ord(ch) < 128:
                continue
            if cat[0] in ("L", "N"):
                prev_word = idx > 0 and _is_non_ascii_word_char(low[idx - 1])
                next_word = idx + 1 < n and _is_non_ascii_word_char(low[idx + 1])
                if not prev_word and not next_word:
                    singles.add(ch)
    return singles


def _extract_word_order_ngrams_and_spans(
    texts: Sequence[str],
) -> tuple[set[tuple[str, ...]], set[str]]:
    """Extract ordered token n-grams (`n=2,3,4`) and mixed ASCII/Latin/CJK contiguous `>=4`-char sliding windows (`P0-01`)."""
    ngrams: set[tuple[str, ...]] = set()
    spans: set[str] = set()
    for raw in texts:
        txt = _norm_ws(raw if isinstance(raw, str) else "")
        if not txt:
            continue
        for clause in re.split(r"[，。！？、；：\n\r|\[\]（）()]+", txt):
            c_clean = _compact_cjk_spaces(clause).strip(" \"'“”‘’").lower()
            if len(c_clean) >= 4:
                spans.add(c_clean)
            # Sliding 4-char windows across ALL mixed ASCII/Latin/CJK non-space runs (not only pure Hanzi!)
            for run in re.findall(r"[^\s\"'“”‘’]{4,}", c_clean):
                for i in range(0, len(run) - 3):
                    spans.add(run[i : i + 4])
            seq = [m.group(0).lower() for m in _WORD_SEQ_TOKEN_RE.finditer(clause)]
            if len(seq) >= 2:
                for n in (2, 3, 4):
                    if len(seq) >= n:
                        for i in range(0, len(seq) - n + 1):
                            ngrams.add(tuple(seq[i : i + n]))
    return ngrams, spans


def validate_epistemic_incident_and_query(
    incident: dict[str, Any],
    *,
    native_observation_texts: Sequence[str],
    forbidden_metadata: Sequence[str] = (),
    allowed_epistemic_capabilities: Sequence[str] | set[str] = DEFAULT_ALLOWED_EPISTEMIC_CAPABILITIES,
    seen_active_fingerprints: set[tuple[str, str, str]] | None = None,
    seen_evidence_refs_by_fp: dict[tuple[str, str, str], set[str]] | None = None,
    dedup_turns_by_step: dict[int, dict[str, Any]] | None = None,
    obs_index: dict[str, Any] | None = None,
    run_id: Any = _OMITTED,
    scenario_id: Any = _OMITTED,
) -> tuple[bool, list[str]]:
    """Validate 5-gate impasse authorization, explicit full identity, resolved top-level & grounded `evidenceRefs`, and explicit capability (`P1-02`)."""
    reasons: list[str] = []
    if not isinstance(incident, dict):
        return False, ["incident_not_dict"]

    inc_id = _extract_strict_str_id(incident, "incidentId")
    fp = _strict_str_or_empty(incident.get("semanticFingerprint"))
    raw_cat = incident.get("category")
    cat = _strict_str_or_empty(raw_cat)
    inc_sid = _canonical_session_id(incident)
    tl_key = _canonical_timeline_key(incident)
    inc_step = incident.get("stepIndex")
    if not inc_id:
        reasons.append("missing_incident_id")
    if not fp:
        reasons.append("missing_semantic_fingerprint")
    if cat not in VALID_IMPASSE_CATEGORIES:
        reasons.append(f"invalid_impasse_category:{cat if isinstance(raw_cat, str) else _safe_diag_repr(raw_cat)}")
    if inc_sid is None:
        reasons.append("missing_incident_session_id")
    if tl_key is None:
        reasons.append("invalid_or_missing_timeline_id_or_epoch")
    if not _is_valid_safe_step_index(inc_step):
        reasons.append("invalid_or_missing_incident_step_index")

    if dedup_turns_by_step is not None and _is_valid_safe_step_index(inc_step):
        if inc_step not in dedup_turns_by_step:
            reasons.append(f"missing_exact_incident_turn:s{inc_step}")

    if incident.get("isTransientOrFormatError") is not False:
        if "isTransientOrFormatError" in incident or incident.get("isTransientOrFormatError") is not None:
            reasons.append("transient_or_format_error_disallowed")

    blocked = _is_strict_true(incident.get("blocked"))
    knowledge_gap = _is_strict_true(incident.get("knowledgeGap"))
    local_exhausted = _is_strict_true(incident.get("localExhausted"))
    high_risk = _is_strict_true(incident.get("highRisk"))
    raw_voi = incident.get("voi")
    voi_ok = _is_finite_number(raw_voi) and float(raw_voi) > 0.0
    fresh_incident = _is_strict_true(incident.get("freshIncident"))

    if not blocked:
        reasons.append("gate_failed:not_blocked")
    if not knowledge_gap:
        reasons.append("gate_failed:no_knowledge_gap")
    if not (local_exhausted or high_risk):
        reasons.append("gate_failed:neither_local_exhausted_nor_high_risk")
    if not voi_ok:
        reasons.append("gate_failed:non_positive_voi")
    if not fresh_incident:
        reasons.append("gate_failed:not_fresh_incident")

    raw_cap = incident.get("requestedCapability")
    req_cap = raw_cap.strip() if isinstance(raw_cap, str) else ""
    allowed_ep_set = {c.strip() for c in allowed_epistemic_capabilities if isinstance(c, str) and c.strip()}
    if not req_cap:
        reasons.append("missing_requested_capability")
    elif req_cap not in allowed_ep_set:
        reasons.append(f"disallowed_requested_capability:{req_cap}")

    # Collect ALL available authoritative anchors at `inc_step` across BOTH `dedup_turns_by_step` AND `obs_index`
    # (`before` AND `after` stages — `after` is used STRICTLY for scope/entity integrity checking, NEVER as pre-decision evidence!) (`P1-02`).
    # Because `obs_index["by_step_stage"]` is a per-trajectory stage index, EVERY present `(inc_step, "before"|"after")` entry
    # MUST pass full `_obs_entity_matches_context` (catching conflicting `ep1`, different `sessionId`, missing `entity_id`, tampered `texts`, etc.)!
    inc_anchor_turns: list[dict[str, Any]] = []
    inc_anchor_obs_entities: list[dict[str, Any]] = []
    present_inc_obs_anchors: list[tuple[str, Any]] = []
    dedup_anchor_turn: dict[str, Any] | None = None
    inc_scope_bad = False
    inc_step_valid_int: int | None = int(inc_step) if _is_valid_safe_step_index(inc_step) else None
    if inc_step_valid_int is not None:
        if dedup_turns_by_step is not None and inc_step_valid_int in dedup_turns_by_step:
            cand_at = dedup_turns_by_step.get(inc_step_valid_int)
            if not isinstance(cand_at, dict):
                inc_scope_bad = True
            else:
                dedup_anchor_turn = cand_at
                inc_anchor_turns.append(cand_at)
                at_step = cand_at.get("stepIndex")
                at_sid = _canonical_session_id(cand_at)
                at_tl = _canonical_timeline_key(cand_at)
                if (
                    not _is_valid_safe_step_index(at_step)
                    or int(at_step) != inc_step_valid_int
                    or inc_sid is None
                    or tl_key is None
                    or at_sid != inc_sid
                    or at_tl != tl_key
                ):
                    inc_scope_bad = True
        if isinstance(obs_index, dict):
            tainted_ss = obs_index.get("tainted_step_stages") or ()
            if (inc_step_valid_int, "before") in tainted_ss or (inc_step_valid_int, "after") in tainted_ss:
                inc_scope_bad = True
            by_ss = obs_index.get("by_step_stage") or {}
            for anc_stage in ("before", "after"):
                ss_key = (inc_step_valid_int, anc_stage)
                if ss_key not in by_ss:
                    continue
                cand_ent = by_ss.get(ss_key)
                present_inc_obs_anchors.append((anc_stage, cand_ent))
                if not isinstance(cand_ent, dict):
                    inc_scope_bad = True
                    continue
                inc_anchor_obs_entities.append(cand_ent)
                cand_t = cand_ent.get("turn")
                if not isinstance(cand_t, dict):
                    inc_scope_bad = True
                    continue
                inc_anchor_turns.append(cand_t)
    inc_anchor_turn: dict[str, Any] | None = dedup_anchor_turn if dedup_anchor_turn is not None else (inc_anchor_turns[0] if inc_anchor_turns else None)

    inc_runs: set[str] = set()
    inc_scs: set[str] = set()
    if run_id is not _OMITTED:
        if not isinstance(run_id, str) or not run_id.strip():
            inc_scope_bad = True
        else:
            inc_runs.add(run_id.strip())
    if scenario_id is not _OMITTED:
        if not isinstance(scenario_id, str) or not scenario_id.strip():
            inc_scope_bad = True
        else:
            inc_scs.add(scenario_id.strip())
    for inc_sc_rec in (incident, *inc_anchor_turns):
        if not isinstance(inc_sc_rec, dict):
            continue
        if "runId" in inc_sc_rec:
            irv = inc_sc_rec["runId"]
            if not isinstance(irv, str) or not irv.strip():
                inc_scope_bad = True
            else:
                inc_runs.add(irv.strip())
        if "scenarioId" in inc_sc_rec:
            isv = inc_sc_rec["scenarioId"]
            if not isinstance(isv, str) or not isv.strip():
                inc_scope_bad = True
            else:
                inc_scs.add(isv.strip())
    for anc_ent in inc_anchor_obs_entities:
        if "runId" in anc_ent:
            aev_r = anc_ent["runId"]
            if aev_r == "":
                pass
            elif not isinstance(aev_r, str) or not aev_r.strip():
                inc_scope_bad = True
            else:
                inc_runs.add(aev_r.strip())
        if "scenarioId" in anc_ent:
            aev_s = anc_ent["scenarioId"]
            if aev_s == "":
                pass
            elif not isinstance(aev_s, str) or not aev_s.strip():
                inc_scope_bad = True
            else:
                inc_scs.add(aev_s.strip())
    eff_inc_run = next(iter(inc_runs)) if len(inc_runs) == 1 else (run_id.strip() if isinstance(run_id, str) else "")
    eff_inc_sc = next(iter(inc_scs)) if len(inc_scs) == 1 else (scenario_id.strip() if isinstance(scenario_id, str) else "")
    if inc_step_valid_int is not None:
        for anc_stage, anc_ent in present_inc_obs_anchors:
            if not _obs_entity_matches_context(
                anc_ent if isinstance(anc_ent, dict) else None,
                expected_session_id=inc_sid,
                expected_timeline_key=tl_key,
                expected_run_id=eff_inc_run,
                expected_scenario_id=eff_inc_sc,
                expected_step=inc_step_valid_int,
                expected_stage=anc_stage,
                anchor_turn=dedup_anchor_turn if dedup_anchor_turn is not None else incident,
                dedup_turns_by_step=dedup_turns_by_step,
            ):
                inc_scope_bad = True
    if inc_scope_bad or len(inc_runs) > 1 or len(inc_scs) > 1:
        reasons.append("invalid_or_conflicting_incident_run_or_scenario_id")

    def _entity_matches_incident_trajectory(ent: dict[str, Any] | None) -> bool:
        return _obs_entity_matches_context(
            ent,
            expected_session_id=inc_sid,
            expected_timeline_key=tl_key,
            expected_run_id=eff_inc_run,
            expected_scenario_id=eff_inc_sc,
            anchor_turn=inc_anchor_turn if inc_anchor_turn is not None else incident,
            dedup_turns_by_step=dedup_turns_by_step,
        )

    # Require authoritative `obs_index` + strict trajectory identity verification on EVERY resolved entity (`P1-02`)!
    raw_inc_ev_refs = incident.get("evidenceRefs")
    resolved_inc_ev_entity_ids: set[str] = set()
    if obs_index is None:
        reasons.append("missing_authoritative_obs_index")
    if not isinstance(raw_inc_ev_refs, list) or len(raw_inc_ev_refs) == 0:
        reasons.append("missing_incident_evidence_refs")
    else:
        for r_raw in raw_inc_ev_refs:
            if not isinstance(r_raw, str) or not r_raw.strip() or r_raw != r_raw.strip():
                reasons.append("empty_or_invalid_incident_evidence_ref")
                continue
            r_str = r_raw.strip()
            if obs_index is not None and _is_valid_safe_step_index(inc_step):
                ent = _resolve_evidence_ref_to_observation(r_str, obs_index=obs_index)
                if (
                    ent is None
                    or not _entity_matches_incident_trajectory(ent)
                    or ent["stepIndex"] > inc_step
                    or (ent["stepIndex"] == inc_step and ent["stage"] == "after")
                ):
                    reasons.append(f"unresolvable_or_future_incident_evidence_ref:{r_str}")
                else:
                    resolved_inc_ev_entity_ids.add(ent["entity_id"])

    # Session + timeline scoped semantic fingerprint dedup (`P1-02`)
    if seen_active_fingerprints is not None and fp and inc_sid is not None and tl_key is not None:
        fp_scope_key = (inc_sid, tl_key, fp)
        if fp_scope_key in seen_active_fingerprints:
            prev_refs = (seen_evidence_refs_by_fp or {}).get(fp_scope_key, set())
            has_genuine_new_ev = _is_strict_true(incident.get("hasNewEvidenceSinceLastRequest")) and bool(
                resolved_inc_ev_entity_ids - prev_refs
            )
            if not has_genuine_new_ev:
                reasons.append("gate_failed:duplicate_semantic_fingerprint")

    native_corpus_raw = "\n".join(_norm_ws(x) for x in native_observation_texts if isinstance(x, str) and x.strip()).lower()
    native_corpus_compact = _compact_cjk_spaces(native_corpus_raw).lower()
    native_tokens = _extract_native_and_query_tokens(native_observation_texts)

    raw_qt = incident.get("queryText") if incident.get("queryText") is not None else incident.get("unresolvedQuestion")
    query_text = _norm_ws(raw_qt) if isinstance(raw_qt, str) else ""
    if len(query_text) < 4:
        reasons.append("missing_or_short_query_text")

    query_low = query_text.lower()
    query_compact = _compact_cjk_spaces(query_low)

    for meta_raw in forbidden_metadata:
        m_str = _norm_ws(meta_raw).lower() if isinstance(meta_raw, str) else ""
        if len(m_str) < 2:
            continue
        m_compact = _compact_cjk_spaces(m_str)
        if ((m_str in query_low) or (m_compact in query_compact)) and not (
            (m_str in native_corpus_raw) or (m_compact in native_corpus_compact)
        ):
            reasons.append(f"ungrounded_forbidden_metadata_leak:{m_str}")

    grounded_terms = incident.get("groundedTerms")
    if not isinstance(grounded_terms, list) or len(grounded_terms) == 0:
        reasons.append("missing_grounded_terms")
    else:
        for gt in grounded_terms:
            if not isinstance(gt, dict):
                reasons.append("malformed_grounded_term")
                continue
            raw_gt_origin = gt.get("origin")
            origin = _strict_str_or_empty(raw_gt_origin)
            t_txt = _norm_ws(gt["text"]) if isinstance(gt.get("text"), str) else ""
            ev_refs = gt.get("evidenceRefs")
            if origin not in VALID_GROUNDED_ORIGINS:
                reasons.append(f"invalid_grounded_origin:{origin if isinstance(raw_gt_origin, str) else _safe_diag_repr(raw_gt_origin)}")
                continue
            if not t_txt:
                reasons.append("empty_grounded_term_text")
                continue
            if origin != "generic_question":
                if not isinstance(ev_refs, list) or not any(isinstance(r, str) and r.strip() for r in ev_refs):
                    reasons.append(f"missing_evidence_refs:{t_txt}")
                    continue
                t_low = t_txt.lower()
                t_compact = _compact_cjk_spaces(t_low)
                if obs_index is not None and _is_valid_safe_step_index(inc_step):
                    resolved_ref_texts: list[str] = []
                    for r_raw in ev_refs:
                        r_str = _strict_str_or_empty(r_raw)
                        if not r_str:
                            reasons.append(f"empty_evidence_ref:{t_txt}")
                            continue
                        ent = _resolve_evidence_ref_to_observation(r_str, obs_index=obs_index)
                        if (
                            ent is None
                            or not _entity_matches_incident_trajectory(ent)
                            or ent["stepIndex"] > inc_step
                            or (ent["stepIndex"] == inc_step and ent["stage"] == "after")
                        ):
                            reasons.append(f"unresolvable_or_future_evidence_ref:{r_str}@{t_txt}")
                        else:
                            resolved_ref_texts.extend(_extract_obs_dict_native_texts(ent["obs"]))
                    ref_raw = "\n".join(_norm_ws(x) for x in resolved_ref_texts).lower()
                    ref_compact = _compact_cjk_spaces(ref_raw)
                    if (t_low not in ref_raw) and (t_compact not in ref_compact):
                        reasons.append(f"grounded_term_absent_from_resolved_evidence_turn:{t_txt}")
                elif (t_low not in native_corpus_raw) and (t_compact not in native_corpus_compact):
                    reasons.append(f"ungrounded_term_absent_from_native_obs:{t_txt}")

    for m in _PATH_OR_SLUG_TOKEN_RE.finditer(query_low):
        slug = m.group(0).lower()
        if slug not in native_corpus_raw and slug not in native_tokens:
            reasons.append(f"ungrounded_slug_or_path_in_query:{slug}")

    for m in re.finditer(r"\b(?=[a-z0-9_]*\d)[a-z0-9_]{2,}\b|\b[a-z0-9_]{3,}\b", query_low):
        tok = m.group(0)
        if tok in _GENERIC_QUESTION_EN_TOKENS:
            continue
        if tok not in native_corpus_raw and tok not in native_tokens:
            reasons.append(f"ungrounded_identifier_in_query:{tok}")

    q_cjk_stripped = query_compact
    if isinstance(grounded_terms, list):
        valid_grounded_txts = sorted(
            (
                _compact_cjk_spaces(gt["text"]).lower()
                for gt in grounded_terms
                if isinstance(gt, dict)
                and isinstance(gt.get("text"), str)
                and isinstance(gt.get("origin"), str)
                and gt["origin"] in VALID_GROUNDED_ORIGINS
                and gt["origin"] != "generic_question"
                and _compact_cjk_spaces(gt["text"]).lower() in native_corpus_compact
            ),
            key=len,
            reverse=True,
        )
        for gtxt in valid_grounded_txts:
            if len(gtxt) >= 2:
                q_cjk_stripped = q_cjk_stripped.replace(gtxt, " ")
    for gw in sorted(_GENERIC_QUESTION_ZH_TOKENS, key=len, reverse=True):
        q_cjk_stripped = q_cjk_stripped.replace(gw, " ")
    q_cjk_stripped = re.sub(
        r"[的是了在有被从于这那其我你他她它也都不就又还很太最更却但而因若虽以之吧吗呢啊呀哦嗯嘛]+",
        " ",
        q_cjk_stripped,
    )
    for m in re.finditer(r"[\u3400-\u9FFF]{2,}", q_cjk_stripped):
        run = m.group(0)
        if run not in native_corpus_compact:
            reasons.append(f"ungrounded_cjk_term_in_query:{run}")

    return len(reasons) == 0, reasons


# ---------------------------------------------------------------------------
# P0-02: Strict KnowledgeVerificationProof, 1-to-1 Receipts & Diff-Verified Signals
# ---------------------------------------------------------------------------


def _signal_fingerprint(sig: Any) -> tuple[str, str]:
    if not isinstance(sig, dict):
        return ("", "")
    kind = _strict_str_or_empty(sig.get("kind"))
    if kind == "predicate_became_true":
        pred = sig.get("predicate")
        if isinstance(pred, dict):
            try:
                payload = json.dumps(pred, ensure_ascii=False, sort_keys=True)
            except (TypeError, ValueError, RecursionError, OverflowError):
                payload = _safe_diag_repr(pred)
        else:
            payload = _safe_str_or_diag(pred)
    elif kind == "resource_delta":
        payload = f"{_safe_str_or_diag(sig.get('channelId'))}:{_safe_diag_repr(sig.get('minimumDelta'))}"
    elif kind == "capability_unlocked":
        payload = _safe_str_or_diag(sig.get("capabilityKey"))
    elif kind == "verified_transition":
        payload = _safe_str_or_diag(sig.get("targetFingerprint"))
    else:
        try:
            payload = json.dumps(sig, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError, RecursionError, OverflowError):
            payload = _safe_diag_repr(sig)
    return (kind, payload)


def _validate_signal_schema_strict(sig: Any) -> tuple[bool, str | None]:
    """Unified strict closed-key and type validation for BOTH pre-registered `expectedObservableSignal` AND `matchedSignals` (`P0-02-B`)."""
    if not isinstance(sig, dict):
        return False, "signal_not_dict"
    raw_kind = sig.get("kind")
    if not isinstance(raw_kind, str) or not raw_kind or raw_kind != raw_kind.strip():
        return False, "invalid_signal_kind"
    allowed_keys = ALLOWED_SIGNAL_KEYS_BY_KIND.get(raw_kind)
    if allowed_keys is None or not set(sig.keys()).issubset(allowed_keys):
        return False, f"invalid_or_extra_keys:{raw_kind}"
    if raw_kind == "capability_unlocked":
        ck = sig.get("capabilityKey")
        if not isinstance(ck, str) or not ck.strip():
            return False, "invalid_capability_key"
        return True, None
    if raw_kind == "predicate_became_true":
        pred = sig.get("predicate")
        if isinstance(pred, str):
            return (bool(pred.strip()), None if pred.strip() else "empty_predicate")
        if isinstance(pred, dict):
            # Closed dict schema (`P0-02-B`): strictly ONE key — EITHER `{"kind": <str>}` OR `{"name": <str>}` (mutually exclusive, ZERO extra keys)!
            if len(pred) != 1:
                return False, "invalid_or_extra_predicate_dict_keys"
            only_key = next(iter(pred.keys()))
            if only_key not in ("kind", "name"):
                return False, f"disallowed_predicate_dict_key:{_safe_str_or_diag(only_key)}"
            pk = pred[only_key]
            if not isinstance(pk, str) or not pk.strip():
                return False, "invalid_predicate_value"
            return True, None
        return False, "invalid_predicate"
    if raw_kind == "resource_delta":
        ch = sig.get("channelId")
        min_d = sig.get("minimumDelta")
        if not isinstance(ch, str) or not ch.strip():
            return False, "invalid_resource_channel"
        if not _is_finite_number(min_d) or min_d == 0:
            return False, "invalid_or_zero_minimum_delta"
        return True, None
    if raw_kind == "verified_transition":
        tfp = sig.get("targetFingerprint")
        if not isinstance(tfp, str) or not tfp.strip():
            return False, "invalid_target_fingerprint"
        return True, None
    return False, f"unsupported_signal_kind:{raw_kind}"


def _extract_novel_after_diff_fragments(
    before_texts: Sequence[str],
    after_texts: Sequence[str],
) -> list[str]:
    """Extract ONLY strictly novel post-action text fragments absent from `before_texts` (`P0-01-B`).

    Prevents a partial text mutation (e.g. `'BG_77 10'` -> `'BG_77 11'`) from re-authorizing unchanged
    background tokens (`'BG_77'`) or unchanged CJK background clauses (`'机关锁门'`)!
    """
    before_set = set(before_texts)
    before_non_cjk_words: set[str] = set()
    before_cjk_chars: set[str] = set()
    before_cjk_bigrams: set[str] = set()
    before_symbols: set[str] = set()
    for bt in before_texts:
        low_b = _norm_ws(bt if isinstance(bt, str) else "").lower()
        for run in _extract_non_cjk_unicode_word_runs(low_b):
            before_non_cjk_words.add(run)
            for sub in re.split(r"[_.-]+", run):
                if sub:
                    before_non_cjk_words.add(sub)
        for ch in low_b:
            if _is_cjk_ideograph(ch):
                before_cjk_chars.add(ch)
            elif unicodedata.category(ch).startswith("S"):
                before_symbols.add(ch)
        b_comp = _compact_cjk_spaces(low_b)
        for m in re.finditer(r"[\u3400-\u9FFF]{2,}", b_comp):
            c_run = m.group(0)
            for i in range(0, len(c_run) - 1):
                before_cjk_bigrams.add(c_run[i : i + 2])
    before_singles = _extract_standalone_single_char_tokens(before_texts)

    novel_fragments: list[str] = []
    seen_frags: set[str] = set()

    def _emit(frag: str) -> None:
        f = frag.strip()
        if f and f not in seen_frags:
            seen_frags.add(f)
            novel_fragments.append(f)

    for at in after_texts:
        if at in before_set:
            continue
        low_a = _norm_ws(at if isinstance(at, str) else "").lower()
        # 1) Novel non-CJK Unicode word runs (strip any unchanged compound sub-components already in Before!)
        for run in _extract_non_cjk_unicode_word_runs(low_a):
            if run in before_non_cjk_words or (len(run) == 1 and run in before_singles):
                continue
            parts = [p for p in re.split(r"[_.-]+", run) if p]
            if len(parts) > 1 and any(p in before_non_cjk_words or (len(p) == 1 and p in before_singles) for p in parts):
                for p in parts:
                    if p not in before_non_cjk_words and not (len(p) == 1 and p in before_singles):
                        _emit(p)
            else:
                _emit(run)
        # 2) Novel CJK spans: connect ONLY consecutive novel bigrams and ALWAYS break at any unchanged bigram (`P0-01-B`: `'甲山门乙' -> '丙山门丁'` emits `['丙山', '门丁']`, NEVER `'丙山门丁'`!)
        a_comp = _compact_cjk_spaces(low_a)
        for m in re.finditer(r"[\u3400-\u9FFF]+", a_comp):
            c_run = m.group(0)
            if len(c_run) == 1:
                if c_run not in before_cjk_chars:
                    _emit(c_run)
                continue
            edge_start: int | None = None
            for i in range(0, len(c_run) - 1):
                if c_run[i : i + 2] not in before_cjk_bigrams:
                    if edge_start is None:
                        edge_start = i
                else:
                    if edge_start is not None:
                        _emit(c_run[edge_start : i + 1])
                        edge_start = None
            if edge_start is not None:
                _emit(c_run[edge_start : len(c_run)])
        # 3) Novel symbol chars (`cat == 'S'`)
        for ch in low_a:
            if unicodedata.category(ch).startswith("S") and ch not in before_symbols:
                _emit(ch)
    return novel_fragments


def _verify_signal_against_obs_diff(
    sig: dict[str, Any],
    *,
    probe_before_obs: dict[str, Any],
    after_obs_list: Sequence[dict[str, Any]],
) -> tuple[bool, list[str]]:
    """Verify a matched observable signal against immediate pre-probe -> post-action obs diff and return its MINIMAL verified authorization basis (`P0-01-B`, `P0-02-B`).

    - Enforces closed per-kind schema via `_validate_signal_schema_strict`.
    - Requires explicit pre-probe schema fields (an empty `{}` CANNOT prove prior negation!).
    - Enforces real non-zero `resource_delta` (`min_d != 0`, signed direction `min_d > 0 => delta >= min_d`, `min_d < 0 => delta <= min_d`).
    - Enforces paired SAME-FIELD diff on `verified_transition` across `stateFingerprint`/`locationId`/`surfaceHash`.
    - Returns ONLY validated signal identity + strictly novel post-action diff fragments (`_extract_novel_after_diff_fragments`)!
    """
    if not isinstance(sig, dict) or not isinstance(probe_before_obs, dict) or not after_obs_list:
        return False, []
    sig_schema_ok, _ = _validate_signal_schema_strict(sig)
    if not sig_schema_ok:
        return False, []
    kind = _strict_str_or_empty(sig.get("kind"))

    before_texts = _extract_obs_dict_native_texts(probe_before_obs)

    def _new_after_fragments(ao: dict[str, Any]) -> list[str]:
        return _extract_novel_after_diff_fragments(before_texts, _extract_obs_dict_native_texts(ao))

    if kind == "capability_unlocked":
        cap_key = _strict_str_or_empty(sig.get("capabilityKey"))
        raw_b_caps = probe_before_obs.get("unlockedCapabilities")
        raw_b_sf = probe_before_obs.get("stateFlags")
        has_explicit_b_caps = isinstance(raw_b_caps, list)
        has_explicit_b_flag = isinstance(raw_b_sf, dict) and (cap_key in raw_b_sf) and (raw_b_sf[cap_key] is False)
        if not (has_explicit_b_caps or has_explicit_b_flag):
            return False, []
        before_caps = {c for c in raw_b_caps if isinstance(c, str)} if has_explicit_b_caps else set()
        if isinstance(raw_b_sf, dict) and raw_b_sf.get(cap_key) is True:
            before_caps.add(cap_key)
        if cap_key in before_caps:
            return False, []
        for ao in after_obs_list:
            if not isinstance(ao, dict):
                continue
            a_caps = {c for c in ao["unlockedCapabilities"] if isinstance(c, str)} if isinstance(ao.get("unlockedCapabilities"), list) else set()
            a_sf = ao.get("stateFlags") if isinstance(ao.get("stateFlags"), dict) else {}
            if cap_key in a_caps or a_sf.get(cap_key) is True:
                return True, [cap_key, *_new_after_fragments(ao)]
        return False, []

    if kind == "predicate_became_true":
        pred = sig.get("predicate")
        pred_key = (
            _strict_str_or_empty(pred.get("kind") if pred.get("kind") is not None else pred.get("name"))
            if isinstance(pred, dict)
            else _strict_str_or_empty(pred)
        )
        if not pred_key:
            return False, []
        b_preds = probe_before_obs.get("predicates")
        if not isinstance(b_preds, dict) or pred_key not in b_preds or b_preds.get(pred_key) is not False:
            return False, []
        for ao in after_obs_list:
            if isinstance(ao, dict) and isinstance(ao.get("predicates"), dict) and ao["predicates"].get(pred_key) is True:
                return True, [pred_key, *_new_after_fragments(ao)]
        return False, []

    if kind == "resource_delta":
        ch = _strict_str_or_empty(sig.get("channelId"))
        min_d = sig["minimumDelta"]
        if not _is_finite_number(min_d) or min_d == 0:
            return False, []
        b_res = probe_before_obs.get("resources")
        if not isinstance(b_res, dict) or not _is_finite_number(b_res.get(ch)):
            return False, []
        b_val = b_res[ch]
        for ao in after_obs_list:
            if isinstance(ao, dict) and isinstance(ao.get("resources"), dict) and _is_finite_number(ao["resources"].get(ch)):
                delta = ao["resources"][ch] - b_val
                if not _is_finite_number(delta) or delta == 0:
                    continue
                if (min_d > 0 and delta >= min_d) or (min_d < 0 and delta <= min_d):
                    return True, [ch, *_new_after_fragments(ao)]
        return False, []

    if kind == "verified_transition":
        tgt_fp = _strict_str_or_empty(sig.get("targetFingerprint"))
        # Paired SAME-FIELD diff across (`stateFingerprint`, `locationId`, `surfaceHash`) (`P0-02-B`):
        # Reject if `tgt_fp` already matched ANY field in Before, OR if the matching After field had no Before baseline!
        b_by_field: dict[str, str] = {}
        for k in ("stateFingerprint", "locationId", "surfaceHash"):
            raw_bv = probe_before_obs.get(k)
            if isinstance(raw_bv, str) and raw_bv.strip():
                b_by_field[k] = raw_bv.strip()
        if not b_by_field or tgt_fp in b_by_field.values():
            return False, []
        for ao in after_obs_list:
            if not isinstance(ao, dict):
                continue
            for k, b_val in b_by_field.items():
                raw_av = ao.get(k)
                if isinstance(raw_av, str) and raw_av.strip() == tgt_fp and b_val != tgt_fp:
                    return True, [tgt_fp, *_new_after_fragments(ao)]
        return False, []

    return False, []


def _extract_actual_dispatched_action(
    turn: dict[str, Any],
    *,
    duplicate_receipt_ids: set[str] | None = None,
) -> tuple[dict[str, Any] | None, str | None, list[str]]:
    """Strict authoritative extraction of executed action & receipt ID from `turn.dispatchReceipt` (`P0-02`, `P1-02`).

    - Requires `turn.dispatched is True`.
    - Requires explicit `dispatchReceipt` dict with `dispatched is True`, non-empty unique `receiptId`,
      AND matching non-empty top-level `turn.dispatchReceiptId`.
    - Requires ALL FOUR explicit identity fields (`stepIndex`, `sessionId`, `timelineId`, `timelineEpoch`) present & matching `turn`!
    - Requires `chosenPayload` to be a dict containing a valid lossless `action` strictly equal to `dispatchReceipt.action`!
    """
    errors: list[str] = []
    if not isinstance(turn, dict):
        return None, None, ["missing_turn"]
    if turn.get("dispatched") is not True:
        errors.append("turn_not_dispatched")

    receipt = turn.get("dispatchReceipt")
    if not isinstance(receipt, dict):
        errors.append("missing_dispatch_receipt")
        return None, None, errors

    if receipt.get("dispatched") is not True:
        errors.append("dispatch_receipt_not_dispatched")

    nested_rid = receipt.get("receiptId")
    top_rid = turn.get("dispatchReceiptId")
    if not isinstance(nested_rid, str) or not nested_rid.strip():
        errors.append("missing_dispatch_receipt_id")
        nested_rid_clean = ""
    else:
        nested_rid_clean = nested_rid.strip()
    if not isinstance(top_rid, str) or not top_rid.strip():
        errors.append("missing_top_level_dispatch_receipt_id")
        top_rid_clean = ""
    else:
        top_rid_clean = top_rid.strip()

    if nested_rid_clean and top_rid_clean and top_rid_clean != nested_rid_clean:
        errors.append("dispatch_receipt_id_conflict_top_vs_nested")
    if nested_rid_clean and duplicate_receipt_ids and nested_rid_clean in duplicate_receipt_ids:
        errors.append(f"duplicate_dispatch_receipt_id:{nested_rid_clean}")

    # Require ALL FOUR explicit identity fields on `dispatchReceipt` AND exact safe non-negative `int` on `turn.stepIndex`/`turn.timelineEpoch` (`P1-02`, `P1-07`)
    if (
        "stepIndex" not in receipt
        or not _is_valid_safe_step_index(receipt["stepIndex"])
        or not _is_valid_safe_step_index(turn.get("stepIndex"))
        or receipt["stepIndex"] != turn.get("stepIndex")
    ):
        errors.append("dispatch_receipt_step_missing_or_mismatch")
    t_sid = _canonical_session_id(turn)
    if (
        "sessionId" not in receipt
        or not isinstance(receipt["sessionId"], str)
        or not receipt["sessionId"].strip()
        or t_sid is None
        or receipt["sessionId"].strip() != t_sid
    ):
        errors.append("dispatch_receipt_session_missing_or_mismatch")
    if (
        "timelineId" not in receipt
        or not isinstance(receipt["timelineId"], str)
        or not receipt["timelineId"].strip()
        or not isinstance(turn.get("timelineId"), str)
        or receipt["timelineId"].strip() != turn["timelineId"].strip()
    ):
        errors.append("dispatch_receipt_timeline_id_missing_or_mismatch")
    if (
        "timelineEpoch" not in receipt
        or not _is_valid_safe_step_index(receipt["timelineEpoch"])
        or not _is_valid_safe_step_index(turn.get("timelineEpoch"))
        or receipt["timelineEpoch"] != turn.get("timelineEpoch")
    ):
        errors.append("dispatch_receipt_timeline_epoch_missing_or_mismatch")

    if "action" not in receipt:
        errors.append("missing_dispatch_receipt_action")
        return None, nested_rid_clean or None, errors

    receipt_act = _normalize_action_for_equality(receipt.get("action"))
    if receipt_act is None:
        errors.append("invalid_dispatch_receipt_action")
        return None, nested_rid_clean or None, errors

    # Require valid `chosenPayload.action` strictly equal to `dispatchReceipt.action`
    chosen_payload = turn.get("chosenPayload")
    if not isinstance(chosen_payload, dict) or "action" not in chosen_payload:
        errors.append("missing_or_malformed_chosen_payload")
    else:
        chosen_act = _normalize_action_for_equality(chosen_payload.get("action"))
        if chosen_act is None:
            errors.append("invalid_chosen_payload_action")
        elif not _strict_typed_equal(chosen_act, receipt_act):
            errors.append("dispatch_receipt_conflicts_with_chosen_payload")

    if errors:
        return None, nested_rid_clean or None, errors
    return receipt_act, nested_rid_clean, []


def _verify_milestone_record_strict(
    ms_rec: dict[str, Any],
    *,
    expected_ms_id: str | None,
    expected_incident_id: str,
    expected_impasse_sig: str,
    expected_timeline_key: str,
    expected_session_id: str,
    min_step: int,
    expected_run_id: str = "",
    expected_scenario_id: str = "",
    require_incident_match: bool = True,
) -> tuple[bool, list[str], int | None]:
    """Symmetric strict Milestone verification (`P0-02-C`): strict string `milestoneId`, explicit `runId`/`scenarioId` consistency, `originalObstacleResolved is True`, `boundToIncident is True`."""
    errs: list[str] = []
    rec_id = _extract_strict_str_id(ms_rec, "milestoneId")
    if not rec_id:
        errs.append("milestone_missing_id")
    elif expected_ms_id and rec_id != expected_ms_id:
        errs.append("milestone_id_mismatch")
    if "runId" in ms_rec:
        if not isinstance(ms_rec["runId"], str) or not ms_rec["runId"].strip() or ms_rec["runId"].strip() != expected_run_id:
            errs.append("milestone_run_id_mismatch")
    if "scenarioId" in ms_rec:
        if not isinstance(ms_rec["scenarioId"], str) or not ms_rec["scenarioId"].strip() or ms_rec["scenarioId"].strip() != expected_scenario_id:
            errs.append("milestone_scenario_id_mismatch")
    if ms_rec.get("verified") is not True:
        errs.append("milestone_not_verified")
    if ms_rec.get("originalObstacleResolved") is not True:
        errs.append("milestone_original_obstacle_not_resolved")
    if require_incident_match:
        if ms_rec.get("boundToIncident") is not True:
            errs.append("milestone_not_bound_to_incident")
        ms_inc = _extract_strict_str_id(ms_rec, "incidentId")
        if not ms_inc or ms_inc != expected_incident_id:
            errs.append("milestone_incident_id_missing_or_mismatch")
    if ms_rec.get("weakEscapePredicateOnly") is not False:
        errs.append("milestone_weak_escape_predicate")
    raw_ms_oc = ms_rec.get("outcome")
    ms_outcome = _strict_str_or_empty(raw_ms_oc).lower()
    if ms_outcome not in VALID_MILESTONE_OUTCOMES:
        ms_oc_diag = ms_outcome or (_safe_diag_repr(raw_ms_oc) if raw_ms_oc is not None and not isinstance(raw_ms_oc, str) else "missing")
        errs.append(f"milestone_invalid_outcome:{ms_oc_diag}")
    ms_sig = _extract_strict_str_id(ms_rec, "resolvedImpasseSignature", "impasseSignature")
    if not ms_sig or ms_sig != expected_impasse_sig:
        errs.append("milestone_impasse_signature_missing_or_mismatch")
    ms_tl = _canonical_timeline_key(ms_rec)
    if ms_tl is None or ms_tl != expected_timeline_key:
        errs.append("milestone_timeline_missing_or_mismatch")
    ms_sid = _canonical_session_id(ms_rec)
    if ms_sid is None or ms_sid != expected_session_id:
        errs.append("milestone_session_missing_or_mismatch")
    ms_step = ms_rec.get("stepIndex")
    if not _is_valid_safe_step_index(ms_step) or ms_step < min_step:
        errs.append("milestone_step_missing_or_before_probe")
    return len(errs) == 0, errs, (int(ms_step) if _is_valid_safe_step_index(ms_step) else None)


def _verify_recovery_record_strict(
    rec_ev: dict[str, Any],
    *,
    expected_rec_id: str | None,
    expected_incident_id: str,
    expected_impasse_sig: str,
    expected_timeline_key: str,
    expected_session_id: str,
    min_step: int,
    expected_run_id: str = "",
    expected_scenario_id: str = "",
    require_incident_match: bool = True,
) -> tuple[bool, list[str], int | None]:
    errs: list[str] = []
    rec_id, _rec_all_ids, rec_id_conflict = _extract_strict_str_ids_all(rec_ev, "recoveryEventId", "eventId")
    if rec_id_conflict:
        errs.append("recovery_event_conflicting_dual_ids")
    elif not rec_id:
        errs.append("recovery_event_missing_id")
    elif expected_rec_id and rec_id != expected_rec_id:
        errs.append("recovery_event_id_mismatch")
    if "runId" in rec_ev:
        if not isinstance(rec_ev["runId"], str) or not rec_ev["runId"].strip() or rec_ev["runId"].strip() != expected_run_id:
            errs.append("recovery_event_run_id_mismatch")
    if "scenarioId" in rec_ev:
        if not isinstance(rec_ev["scenarioId"], str) or not rec_ev["scenarioId"].strip() or rec_ev["scenarioId"].strip() != expected_scenario_id:
            errs.append("recovery_event_scenario_id_mismatch")
    raw_rating = rec_ev.get("rating") if rec_ev.get("rating") is not None else rec_ev.get("level")
    rating = _strict_str_or_empty(raw_rating).upper()
    if rating not in ("R3", "R3+"):
        rating_diag = rating or (_safe_diag_repr(raw_rating) if raw_rating is not None and not isinstance(raw_rating, str) else "unknown")
        errs.append(f"recovery_event_failed_r3_plus_gate:{rating_diag}")
    if rec_ev.get("originalObstacleResolved") is not True:
        errs.append("recovery_event_original_obstacle_not_resolved")
    if rec_ev.get("boundToIncident") is not True:
        errs.append("recovery_event_not_bound_to_incident")
    if rec_ev.get("weakEscapePredicateOnly") is not False:
        errs.append("recovery_event_weak_escape_predicate")
    raw_rec_oc = rec_ev.get("outcome")
    rec_outcome = _strict_str_or_empty(raw_rec_oc).lower()
    if rec_outcome not in VALID_RECOVERY_OUTCOMES or rec_outcome in FAILURE_OR_DEFEAT_OUTCOMES:
        rec_oc_diag = rec_outcome or (_safe_diag_repr(raw_rec_oc) if raw_rec_oc is not None and not isinstance(raw_rec_oc, str) else "missing")
        errs.append(f"recovery_event_invalid_outcome:{rec_oc_diag}")
    if require_incident_match:
        rec_inc = _extract_strict_str_id(rec_ev, "incidentId")
        if not rec_inc or rec_inc != expected_incident_id:
            errs.append("recovery_event_incident_id_missing_or_mismatch")
    rec_sig = _extract_strict_str_id(rec_ev, "resolvedImpasseSignature", "impasseSignature")
    if not rec_sig or rec_sig != expected_impasse_sig:
        errs.append("recovery_event_impasse_signature_missing_or_mismatch")
    rec_tl = _canonical_timeline_key(rec_ev)
    if rec_tl is None or rec_tl != expected_timeline_key:
        errs.append("recovery_event_timeline_missing_or_mismatch")
    rec_sid = _canonical_session_id(rec_ev)
    if rec_sid is None or rec_sid != expected_session_id:
        errs.append("recovery_event_session_missing_or_mismatch")
    rec_step = rec_ev.get("stepIndex")
    if not _is_valid_safe_step_index(rec_step) or rec_step < min_step:
        errs.append("recovery_event_step_missing_or_before_probe")
    return len(errs) == 0, errs, (int(rec_step) if _is_valid_safe_step_index(rec_step) else None)


def verify_knowledge_proof_strict(
    proof: dict[str, Any] | None,
    *,
    hypothesis: dict[str, Any] | None,
    incident: dict[str, Any] | None,
    turn: dict[str, Any] | None,
    obs_index: dict[str, Any] | None = None,
    receipts_by_id: dict[str, dict[str, Any]] | None = None,
    duplicate_receipt_ids: set[str] | None = None,
    actual_dispatched_probe_count: int | None = None,
    actual_dispatched_probe_receipt_ids: set[str] | Sequence[str] | None = None,
    probe_hypothesis_tainted: bool = False,
    recovery_events_by_ck: dict[tuple[str, str, str, str, str], dict[str, Any]] | None = None,
    milestones_by_ck: dict[tuple[str, str, str, str, str], dict[str, Any]] | None = None,
    tainted_recovery_cks: set[tuple[str, str, str, str, str]] | None = None,
    tainted_milestone_cks: set[tuple[str, str, str, str, str]] | None = None,
    run_id: Any = _OMITTED,
    scenario_id: Any = _OMITTED,
    return_details: bool = False,
) -> tuple[bool, list[str]] | tuple[bool, list[str], dict[str, Any]]:
    """Verify complete Astra 7.3 & M13-4-R4 P0-02 causal proof (`D & P & S & A & (C+ | R3+) & !F`).

    Computes exact `verified_at_step = max(probe_step, max_after_obs_step, max_resolution_step)` and
    proof-scoped observable delta basis for downstream `verified_external_learning` memory authorization!
    """
    reasons: list[str] = []
    details: dict[str, Any] = {
        "verified_at_step": None,
        "proof_scoped_basis_texts": [],
        "resolved_receipt_ids": [],
        "milestone_id": None,
        "recovery_event_id": None,
    }

    def _finish() -> Any:
        ok_f = len(reasons) == 0
        return (ok_f, reasons, details) if return_details else (ok_f, reasons)

    if not isinstance(proof, dict):
        reasons.append("missing_knowledge_verification_proof")
        return _finish()
    if not isinstance(hypothesis, dict):
        reasons.append("missing_hypothesis")
        return _finish()
    if not isinstance(incident, dict):
        reasons.append("missing_incident")
        return _finish()
    if not isinstance(turn, dict):
        reasons.append("missing_probe_turn_for_mandatory_action_binding")
        return _finish()

    if proof.get("schemaVersion") not in (None, "knowledge_verification_proof.v1"):
        reasons.append(f"unexpected_proof_schema:{_safe_diag_repr(proof.get('schemaVersion'))}")

    # Strict string ID extraction across proof / hypothesis / incident (`P1-03`)!
    proof_id = _extract_strict_str_id(proof, "proofId")
    hyp_id = _extract_strict_str_id(hypothesis, "hypothesisId")
    proof_hyp_id = _extract_strict_str_id(proof, "hypothesisId")
    inc_id = _extract_strict_str_id(incident, "incidentId")
    proof_inc_id = _extract_strict_str_id(proof, "incidentId")
    hyp_inc_id = _extract_strict_str_id(hypothesis, "incidentId")
    inc_sig = _extract_strict_str_id(incident, "semanticFingerprint")
    if not proof_id:
        reasons.append("missing_proof_id")
    if not hyp_id or proof_hyp_id != hyp_id:
        reasons.append("hypothesis_id_mismatch")
    if not inc_id or proof_inc_id != inc_id:
        reasons.append("incident_id_mismatch")
    if hyp_inc_id != inc_id:
        reasons.append("hypothesis_incident_id_mismatch")

    proof_sig = _extract_strict_str_id(proof, "resolvedImpasseSignature", "impasseSignature")
    if not inc_sig or not proof_sig or proof_sig != inc_sig:
        reasons.append("impasse_signature_missing_or_mismatch")

    # Cross-check ALL declared `(runId, scenarioId)` across caller args & `(proof, turn, incident, hypothesis)` strictly (`P0-02-A`):
    # ONLY `_OMITTED` counts as unspecified; explicit `None`, `""`, `"   "`, non-string, or conflicting values fail closed!
    declared_runs: set[str] = set()
    declared_scs: set[str] = set()
    scope_field_invalid = False
    if run_id is not _OMITTED:
        if not isinstance(run_id, str) or not run_id.strip():
            scope_field_invalid = True
        else:
            declared_runs.add(run_id.strip())
    if scenario_id is not _OMITTED:
        if not isinstance(scenario_id, str) or not scenario_id.strip():
            scope_field_invalid = True
        else:
            declared_scs.add(scenario_id.strip())
    for scope_rec in (proof, turn, incident, hypothesis):
        if "runId" in scope_rec:
            rv = scope_rec["runId"]
            if not isinstance(rv, str) or not rv.strip():
                scope_field_invalid = True
            else:
                declared_runs.add(rv.strip())
        if "scenarioId" in scope_rec:
            sv = scope_rec["scenarioId"]
            if not isinstance(sv, str) or not sv.strip():
                scope_field_invalid = True
            else:
                declared_scs.add(sv.strip())
    if scope_field_invalid or len(declared_runs) > 1 or len(declared_scs) > 1:
        reasons.append("run_or_scenario_id_conflict_or_invalid_across_proof_sources")
    eff_prf_run = next(iter(declared_runs)) if len(declared_runs) == 1 else (run_id.strip() if isinstance(run_id, str) else "")
    eff_prf_sc = next(iter(declared_scs)) if len(declared_scs) == 1 else (scenario_id.strip() if isinstance(scenario_id, str) else "")

    # Strict full identity `(sessionId, timelineId@epN)` across ALL 4 records
    inc_tl = _canonical_timeline_key(incident)
    hyp_tl = _canonical_timeline_key(hypothesis)
    prf_tl = _canonical_timeline_key(proof)
    trn_tl = _canonical_timeline_key(turn)
    if inc_tl is None or hyp_tl is None or prf_tl is None or trn_tl is None or not (inc_tl == hyp_tl == prf_tl == trn_tl):
        reasons.append("timeline_key_mismatch_across_incident_hypothesis_proof_turn")

    t_sid = _canonical_session_id(turn)
    inc_sid = _canonical_session_id(incident)
    hyp_sid = _canonical_session_id(hypothesis)
    prf_sid = _canonical_session_id(proof)
    if None in (t_sid, inc_sid, hyp_sid, prf_sid) or not (t_sid == inc_sid == hyp_sid == prf_sid):
        reasons.append("session_id_missing_or_mismatch_across_quadruple")

    hyp_status_raw = hypothesis.get("status")
    if not isinstance(hyp_status_raw, str) or hyp_status_raw.strip() != "verified":
        reasons.append(f"hypothesis_not_verified:{_safe_diag_repr(hyp_status_raw)}")

    created_step = hypothesis.get("createdAtStep")
    probe_step = hypothesis.get("probeStepIndex")
    expires_step = hypothesis.get("expiresAtStep")
    if not (_is_valid_safe_step_index(created_step) and _is_valid_safe_step_index(probe_step) and _is_valid_safe_step_index(expires_step)):
        reasons.append("missing_or_non_int_hypothesis_lifecycle_steps")
    else:
        if not (created_step <= probe_step <= expires_step):
            reasons.append(
                f"hypothesis_lifecycle_violation:created={created_step},probe={probe_step},expires={expires_step}"
            )
        inc_step = incident.get("stepIndex")
        if not _is_valid_safe_step_index(inc_step) or created_step < inc_step:
            reasons.append("hypothesis_created_before_incident")
        t_step = turn.get("stepIndex")
        if not _is_valid_safe_step_index(t_step) or t_step != probe_step:
            reasons.append("turn_step_index_mismatch_probe_step")

    # Explicit `probeAttempts` (ZERO default=1; enforce safe int range & safe diagnostic formatting, `P2-02`)
    max_probes = hypothesis.get("maximumProbes")
    if max_probes is None:
        max_probes = hypothesis.get("maxProbeAttempts")
    probe_attempts_val: int | None = None
    if "probeAttempts" not in hypothesis:
        reasons.append("missing_explicit_probe_attempts")
    else:
        pa = hypothesis.get("probeAttempts")
        if not _is_valid_safe_step_index(max_probes) or max_probes < 1:
            reasons.append("missing_or_invalid_maximum_probes")
        elif not _is_valid_safe_step_index(pa) or pa < 1 or pa > max_probes:
            reasons.append(f"probe_attempts_exceeded_or_invalid:{_safe_diag_repr(pa)}/{_safe_diag_repr(max_probes)}")
        else:
            probe_attempts_val = pa

    # D: Mandatory unique dispatch receipt + 1-to-1 FULL validation & exact set equality of ALL `dispatchReceiptRefs` (`P0-01-C`, `P0-02-A`)!
    dispatch_refs = proof.get("dispatchReceiptRefs")
    resolved_receipt_steps: list[int] = []
    if not isinstance(dispatch_refs, list) or len(dispatch_refs) == 0:
        reasons.append("D_failed:missing_dispatch_receipt_refs")
    else:
        dispatch_ref_list: list[str] = []
        for raw_ref in dispatch_refs:
            if not isinstance(raw_ref, str) or not raw_ref or raw_ref != raw_ref.strip():
                reasons.append("D_failed:empty_or_invalid_dispatch_receipt_ref")
            else:
                dispatch_ref_list.append(raw_ref)
        dispatch_ref_set = set(dispatch_ref_list)
        if len(dispatch_ref_set) != len(dispatch_ref_list):
            reasons.append("D_failed:duplicate_entries_in_dispatch_receipt_refs")
        actual_act, actual_rid, act_errs = _extract_actual_dispatched_action(
            turn,
            duplicate_receipt_ids=duplicate_receipt_ids,
        )
        if act_errs:
            reasons.extend(f"D_failed:{e}" for e in act_errs)
        hyp_act = _normalize_action_for_equality(hypothesis.get("probeAction"))
        if hyp_act is None:
            reasons.append("D_failed:missing_or_invalid_hypothesis_probe_action")
        elif actual_act is not None and not _strict_typed_equal(hyp_act, actual_act):
            reasons.append("D_failed:action_mismatch_dispatched_vs_probe")
        if not actual_rid or actual_rid not in dispatch_ref_set:
            reasons.append("D_failed:turn_dispatch_receipt_id_missing_or_not_in_proof")

        # Resolve and FULL-VALIDATE EVERY receipt ref against the MANDATORY authoritative deduplicated receipt index (`P0-01-C`, `P0-02-A`, `P1-02`)!
        if probe_hypothesis_tainted:
            reasons.append("D_failed:tainted_or_unresolvable_dispatched_probe_turn_for_hypothesis")
        if receipts_by_id is None:
            reasons.append("D_failed:missing_authoritative_receipts_index")
        if actual_dispatched_probe_receipt_ids is None:
            reasons.append("D_failed:missing_authoritative_dispatched_probe_receipt_ids")
        eff_receipts = receipts_by_id if isinstance(receipts_by_id, dict) else {}
        resolved_rids: list[str] = []
        for r_ref in sorted(dispatch_ref_set):
            if duplicate_receipt_ids and r_ref in duplicate_receipt_ids:
                reasons.append(f"D_failed:tainted_duplicate_receipt_ref:{r_ref}")
                continue
            r_turn = eff_receipts.get(r_ref)
            if r_turn is None:
                reasons.append(f"D_failed:unresolvable_dispatch_receipt_ref:{r_ref}")
                continue
            r_act, r_rid_chk, r_errs = _extract_actual_dispatched_action(
                r_turn,
                duplicate_receipt_ids=duplicate_receipt_ids,
            )
            if r_act is None or r_errs or r_rid_chk != r_ref:
                reasons.append(f"D_failed:invalid_dispatched_receipt_turn:{r_ref}:{','.join(r_errs) or 'id_mismatch'}")
                continue
            # Primary probe receipt MUST resolve to the EXACT same authoritative `turn` entity (`P0-02-A`)!
            if actual_rid and r_ref == actual_rid:
                if not _strict_typed_equal(r_turn, turn):
                    reasons.append(f"D_failed:primary_receipt_turn_conflicts_with_probe_turn:{r_ref}")
                    continue
                if _is_exact_int(probe_step) and r_turn.get("stepIndex") != probe_step:
                    reasons.append(f"D_failed:primary_receipt_step_mismatch_probe_step:{r_ref}")
                    continue
                if actual_act is not None and not _strict_typed_equal(r_act, actual_act):
                    reasons.append(f"D_failed:primary_receipt_action_mismatch_probe_turn:{r_ref}")
                    continue
            if _canonical_session_id(r_turn) != prf_sid or _canonical_timeline_key(r_turn) != prf_tl:
                reasons.append(f"D_failed:dispatch_receipt_identity_mismatch:{r_ref}")
                continue
            # Verify `runId` & `scenarioId` strictly on EVERY resolved probe receipt turn: explicit `None`, non-string, blank `"   "`, or mismatch FAILS closed (`P0-02-A`)!
            r_run_bad = False
            if "runId" in r_turn:
                rv_raw = r_turn["runId"]
                if not isinstance(rv_raw, str) or not rv_raw.strip():
                    r_run_bad = True
                else:
                    rt_run = rv_raw.strip()
                    if not eff_prf_run or rt_run != eff_prf_run:
                        r_run_bad = True
            r_sc_bad = False
            if "scenarioId" in r_turn:
                sv_raw = r_turn["scenarioId"]
                if not isinstance(sv_raw, str) or not sv_raw.strip():
                    r_sc_bad = True
                else:
                    rt_sc = sv_raw.strip()
                    if not eff_prf_sc or rt_sc != eff_prf_sc:
                        r_sc_bad = True
            if r_run_bad or r_sc_bad:
                reasons.append(f"D_failed:dispatch_receipt_run_or_scenario_mismatch:{r_ref}")
                continue
            rt_hyp = _extract_strict_str_id(r_turn, "probeHypothesisId")
            if not rt_hyp or rt_hyp != hyp_id:
                reasons.append(f"D_failed:dispatch_receipt_missing_or_mismatched_hypothesis_id:{r_ref}")
                continue
            r_step = r_turn.get("stepIndex")
            if not _is_valid_safe_step_index(r_step):
                reasons.append(f"D_failed:dispatch_receipt_missing_step:{r_ref}")
                continue
            if _is_valid_safe_step_index(created_step) and _is_valid_safe_step_index(probe_step) and _is_valid_safe_step_index(expires_step):
                if not (created_step <= r_step <= probe_step <= expires_step):
                    reasons.append(f"D_failed:dispatch_receipt_outside_probe_lifecycle:{r_ref}@s{r_step}")
                    continue
            resolved_rids.append(r_ref)
            resolved_receipt_steps.append(int(r_step))
        details["resolved_receipt_ids"] = resolved_rids
        if probe_attempts_val is not None:
            if len(resolved_rids) != probe_attempts_val:
                reasons.append(
                    f"D_failed:resolved_dispatch_receipts_mismatch_probe_attempts:{len(resolved_rids)}!={_safe_diag_repr(probe_attempts_val)}"
                )
            if actual_dispatched_probe_count is not None and actual_dispatched_probe_count != probe_attempts_val:
                reasons.append(
                    f"D_failed:actual_dispatched_count_mismatch_probe_attempts:{_safe_diag_repr(actual_dispatched_probe_count)}!={_safe_diag_repr(probe_attempts_val)}"
                )
        if actual_dispatched_probe_receipt_ids is not None:
            if isinstance(actual_dispatched_probe_receipt_ids, (str, bytes)) or not isinstance(
                actual_dispatched_probe_receipt_ids, (set, frozenset, list, tuple)
            ):
                reasons.append("D_failed:invalid_authoritative_dispatched_probe_receipt_ids_type")
            else:
                expected_rid_set: set[str] = set()
                bad_auth_rid = False
                for raw_arid in actual_dispatched_probe_receipt_ids:
                    if not isinstance(raw_arid, str) or not raw_arid or raw_arid != raw_arid.strip():
                        bad_auth_rid = True
                    else:
                        expected_rid_set.add(raw_arid)
                if bad_auth_rid:
                    reasons.append("D_failed:invalid_entry_in_authoritative_dispatched_probe_receipt_ids")
                else:
                    if actual_dispatched_probe_count is not None and actual_dispatched_probe_count != len(expected_rid_set):
                        reasons.append(
                            f"D_failed:actual_dispatched_count_conflicts_with_receipt_set:{_safe_diag_repr(actual_dispatched_probe_count)}!={len(expected_rid_set)}"
                        )
                    if set(resolved_rids) != expected_rid_set:
                        reasons.append(
                            f"D_failed:resolved_receipt_set_mismatch_actual_dispatched_probes:{sorted(resolved_rids)}!={sorted(expected_rid_set)}"
                        )

    # P: Preconditions explicitly met
    if proof.get("preconditionsMet") is not True:
        reasons.append("P_failed:preconditions_not_met")

    # S: Mandatory authoritative `obs_index` + full `(runId, scenarioId, sessionId, timelineKey, step, stage, obs)` verification + strict schema & diff-verified signals (`P0-01-B`, `P0-02-B`, `P1-02`)!
    def _proof_obs_entity_matches_trajectory(ent: dict[str, Any] | None) -> bool:
        return _obs_entity_matches_context(
            ent,
            expected_session_id=prf_sid,
            expected_timeline_key=prf_tl,
            expected_run_id=eff_prf_run,
            expected_scenario_id=eff_prf_sc,
            anchor_turn=turn,
        )

    before_refs = proof.get("beforeEvidenceRefs")
    after_refs = proof.get("afterEvidenceRefs")
    resolved_before_ents: list[dict[str, Any]] = []
    resolved_after_ents: list[dict[str, Any]] = []
    if obs_index is None:
        reasons.append("S_failed:missing_authoritative_obs_index")
    if not isinstance(before_refs, list) or len(before_refs) == 0:
        reasons.append("S_failed:missing_before_evidence_refs")
    elif obs_index is not None and _is_exact_int(probe_step):
        for bref in before_refs:
            if not isinstance(bref, str) or not bref.strip() or bref != bref.strip():
                reasons.append("S_failed:empty_or_invalid_before_evidence_ref")
                continue
            bent = _resolve_evidence_ref_to_observation(bref, obs_index=obs_index)
            if bent is None or not _proof_obs_entity_matches_trajectory(bent):
                reasons.append(f"S_failed:unresolvable_or_cross_trajectory_before_observation:{bref}")
            elif bent["stepIndex"] > probe_step or (bent["stepIndex"] == probe_step and bent["stage"] == "after"):
                reasons.append(f"S_failed:before_observation_after_probe:{bref}")
            else:
                resolved_before_ents.append(bent)

    probe_before_ent = next(
        (e for e in resolved_before_ents if _is_exact_int(probe_step) and e["stepIndex"] == probe_step and e["stage"] == "before"),
        None,
    )
    if obs_index is not None and _is_exact_int(probe_step):
        if probe_before_ent is None:
            reasons.append("S_failed:missing_immediate_pre_probe_before_observation")
        elif (
            not _strict_typed_equal(probe_before_ent["turn"], turn)
            or not _strict_typed_equal(probe_before_ent["obs"], turn.get("observationBefore"))
        ):
            reasons.append("S_failed:probe_before_observation_conflicts_with_authoritative_turn")
            probe_before_ent = None

    if not isinstance(after_refs, list) or len(after_refs) == 0:
        reasons.append("S_failed:missing_after_evidence_refs")
    elif obs_index is not None and _is_exact_int(probe_step):
        for aref in after_refs:
            if not isinstance(aref, str) or not aref.strip() or aref != aref.strip():
                reasons.append("S_failed:empty_or_invalid_after_evidence_ref")
                continue
            aent = _resolve_evidence_ref_to_observation(aref, obs_index=obs_index)
            if aent is None or not _proof_obs_entity_matches_trajectory(aent):
                reasons.append(f"S_failed:unresolvable_or_cross_trajectory_after_observation:{aref}")
            elif aent["stepIndex"] < probe_step or (aent["stepIndex"] == probe_step and aent["stage"] != "after"):
                reasons.append(f"S_failed:after_observation_not_post_action:{aref}")
            elif aent["stepIndex"] == probe_step and (
                not _strict_typed_equal(aent["turn"], turn)
                or not _strict_typed_equal(aent["obs"], turn.get("observationAfter"))
            ):
                reasons.append(f"S_failed:probe_after_observation_conflicts_with_authoritative_turn:{aref}")
            else:
                resolved_after_ents.append(aent)

    expected_sigs = hypothesis.get("expectedObservableSignal")
    matched_sigs = proof.get("matchedSignals")
    verified_matched_sigs: list[dict[str, Any]] = []
    verified_signal_basis_texts: list[str] = []
    if not isinstance(expected_sigs, list) or not expected_sigs:
        reasons.append("S_failed:no_preregistered_expected_signals")
    elif not isinstance(matched_sigs, list) or not matched_sigs:
        reasons.append("S_failed:no_matched_signals")
    else:
        valid_expected_sigs: list[dict[str, Any]] = []
        for es in expected_sigs:
            es_ok, es_err = _validate_signal_schema_strict(es)
            if not es_ok:
                reasons.append(f"S_failed:invalid_preregistered_expected_signal:{es_err}")
            else:
                valid_expected_sigs.append(es)
        after_obs_dicts = [e["obs"] for e in sorted(resolved_after_ents, key=lambda x: (x["stepIndex"], 0 if x["stage"] == "before" else 1))]
        # Require 100% (`all`) of `matchedSignals` to pass strict closed schema, type-strict pre-registration match, AND immediate pre-probe obs-diff!
        for s in matched_sigs:
            s_ok, s_err = _validate_signal_schema_strict(s)
            if not s_ok:
                reasons.append(f"S_failed:invalid_or_extra_keys_in_matched_signal:{s_err}")
                continue
            s_kind = _strict_str_or_empty(s.get("kind"))
            if not any(_strict_typed_equal(s, es) for es in valid_expected_sigs):
                reasons.append(f"S_failed:unregistered_matched_signal:{s_kind}")
                continue
            if probe_before_ent is None or not after_obs_dicts:
                reasons.append("S_failed:matched_signal_not_verified_by_obs_diff")
                continue
            sig_ok, sig_basis = _verify_signal_against_obs_diff(
                s,
                probe_before_obs=probe_before_ent["obs"],
                after_obs_list=after_obs_dicts,
            )
            if not sig_ok:
                reasons.append(f"S_failed:matched_signal_not_verified_by_obs_diff:{s_kind}")
            else:
                verified_matched_sigs.append(s)
                for bt in sig_basis:
                    if bt not in verified_signal_basis_texts:
                        verified_signal_basis_texts.append(bt)
        if not verified_matched_sigs:
            reasons.append("S_failed:no_diff_verified_matched_signals")

    # A: Attribution accepted & original obstacle resolved
    if proof.get("attributionAccepted") is not True:
        reasons.append("A_failed:attribution_not_accepted")
    if proof.get("originalObstacleResolved") is not True:
        reasons.append("A_failed:original_obstacle_not_resolved")

    # C+ | R3+: Symmetric milestone & recovery verification with strict string IDs, `resolved_*_id` index lookup, `runId`/`scenarioId` checks, & type-strict equality (`P0-02-C`)!
    min_outcome_step = probe_step if _is_exact_int(probe_step) else 0
    resolution_steps: list[int] = []

    valid_milestone_binding = False
    raw_outer_ms = proof.get("verifiedMilestoneId")
    outer_ms_invalid_type = "verifiedMilestoneId" in proof and raw_outer_ms is not None and type(raw_outer_ms) is not str
    if outer_ms_invalid_type:
        reasons.append("invalid_non_string_verified_milestone_id")
    outer_ms_id = _extract_strict_str_id(proof, "verifiedMilestoneId")
    inline_ms = proof.get("verifiedMilestone") if isinstance(proof.get("verifiedMilestone"), dict) else None
    inline_ms_id = _extract_strict_str_id(inline_ms, "milestoneId") if inline_ms is not None else ""
    if inline_ms is not None and not inline_ms_id:
        reasons.append("milestone_missing_id")
    resolved_ms_id = outer_ms_id or inline_ms_id
    ms_ck = (
        _composite_key(
            run_id=eff_prf_run,
            scenario_id=eff_prf_sc,
            session_id=prf_sid,
            timeline_key=prf_tl,
            record_id=resolved_ms_id,
        )
        if (resolved_ms_id and prf_sid is not None and prf_tl is not None)
        else None
    )
    indexed_ms = milestones_by_ck.get(ms_ck) if (ms_ck is not None and milestones_by_ck is not None) else None
    if ms_ck is not None and tainted_milestone_cks and ms_ck in tainted_milestone_cks:
        reasons.append(f"duplicate_tainted_milestone_id:{resolved_ms_id}")
    elif not outer_ms_invalid_type:
        ms_conflict = indexed_ms is not None and inline_ms is not None and not _strict_typed_equal(indexed_ms, inline_ms)
        if ms_conflict:
            reasons.append("milestone_inline_conflicts_with_indexed")
        elif resolved_ms_id and milestones_by_ck is not None and indexed_ms is None:
            reasons.append(f"unresolvable_verified_milestone_id_in_composite_index:{resolved_ms_id}")
        elif (indexed_ms is not None or inline_ms is not None) and prf_sid is not None and prf_tl is not None:
            ms_targets = [x for x in (indexed_ms, inline_ms) if isinstance(x, dict)]
            all_ms_ok = True
            last_ms_step: int | None = None
            last_ms_id = ""
            for ms_t in ms_targets:
                ok_ms, ms_errs, ms_step_val = _verify_milestone_record_strict(
                    ms_t,
                    expected_ms_id=outer_ms_id or None,
                    expected_incident_id=inc_id,
                    expected_impasse_sig=inc_sig,
                    expected_timeline_key=prf_tl,
                    expected_session_id=prf_sid,
                    min_step=min_outcome_step,
                    expected_run_id=eff_prf_run,
                    expected_scenario_id=eff_prf_sc,
                    require_incident_match=True,
                )
                if not ok_ms:
                    all_ms_ok = False
                    reasons.extend(ms_errs)
                else:
                    last_ms_id = _extract_strict_str_id(ms_t, "milestoneId")
                    last_ms_step = ms_step_val
            if all_ms_ok and ms_targets:
                valid_milestone_binding = True
                details["milestone_id"] = last_ms_id
                if last_ms_step is not None:
                    resolution_steps.append(last_ms_step)
        elif outer_ms_id:
            reasons.append(f"unresolvable_verified_milestone_id:{outer_ms_id}")

    valid_r3_plus_binding = False
    raw_outer_rec = proof.get("recoveryEventId")
    outer_rec_invalid_type = "recoveryEventId" in proof and raw_outer_rec is not None and type(raw_outer_rec) is not str
    if outer_rec_invalid_type:
        reasons.append("invalid_non_string_recovery_event_id")
    outer_rec_id = _extract_strict_str_id(proof, "recoveryEventId")
    raw_rec_ev = proof.get("recoveryEvent")
    raw_ver_rec = proof.get("verifiedRecovery")
    inline_rec_ev = raw_rec_ev if isinstance(raw_rec_ev, dict) else None
    inline_ver_rec = raw_ver_rec if isinstance(raw_ver_rec, dict) else None
    if ("recoveryEvent" in proof and raw_rec_ev is not None and inline_rec_ev is None) or (
        "verifiedRecovery" in proof and raw_ver_rec is not None and inline_ver_rec is None
    ):
        reasons.append("invalid_non_dict_inline_recovery_event")
    if inline_rec_ev is not None and inline_ver_rec is not None and not _strict_typed_equal(inline_rec_ev, inline_ver_rec):
        reasons.append("recovery_event_conflicting_inline_aliases")
    inline_rec = inline_rec_ev if inline_rec_ev is not None else inline_ver_rec
    inline_rec_id, inline_rec_all_ids, inline_rec_id_conflict = (
        _extract_strict_str_ids_all(inline_rec, "recoveryEventId", "eventId")
        if inline_rec is not None
        else ("", [], False)
    )
    if inline_rec is not None:
        if inline_rec_id_conflict:
            reasons.append("recovery_event_conflicting_dual_ids")
        elif not inline_rec_id:
            reasons.append("recovery_event_missing_id")
    resolved_rec_id = outer_rec_id or inline_rec_id
    all_rec_candidate_ids = [x for x in dict.fromkeys([outer_rec_id, *inline_rec_all_ids]) if x]
    rec_ck = (
        _composite_key(
            run_id=eff_prf_run,
            scenario_id=eff_prf_sc,
            session_id=prf_sid,
            timeline_key=prf_tl,
            record_id=resolved_rec_id,
        )
        if (resolved_rec_id and prf_sid is not None and prf_tl is not None)
        else None
    )
    indexed_rec = recovery_events_by_ck.get(rec_ck) if (rec_ck is not None and recovery_events_by_ck is not None) else None
    tainted_rec_hit_id = ""
    if tainted_recovery_cks and prf_sid is not None and prf_tl is not None:
        for cand_rid in all_rec_candidate_ids:
            cand_ck = _composite_key(
                run_id=eff_prf_run,
                scenario_id=eff_prf_sc,
                session_id=prf_sid,
                timeline_key=prf_tl,
                record_id=cand_rid,
            )
            if cand_ck in tainted_recovery_cks:
                tainted_rec_hit_id = cand_rid
                break
    if tainted_rec_hit_id:
        reasons.append(f"duplicate_tainted_recovery_event_id:{tainted_rec_hit_id}")
    elif not outer_rec_invalid_type and not inline_rec_id_conflict:
        rec_conflict = indexed_rec is not None and inline_rec is not None and not _strict_typed_equal(indexed_rec, inline_rec)
        if rec_conflict:
            reasons.append("recovery_event_inline_conflicts_with_indexed")
        elif resolved_rec_id and recovery_events_by_ck is not None and indexed_rec is None:
            reasons.append(f"unresolvable_recovery_event_id_in_composite_index:{resolved_rec_id}")
        elif (indexed_rec is not None or inline_rec is not None) and prf_sid is not None and prf_tl is not None:
            if proof.get("recoveryBoundToIncident") is not True:
                reasons.append("proof_recovery_not_bound_to_incident")
            else:
                rec_targets = [x for x in (indexed_rec, inline_rec) if isinstance(x, dict)]
                all_rec_ok = True
                last_rec_step: int | None = None
                last_rec_id = ""
                for rec_t in rec_targets:
                    ok_rec, rec_errs, rec_step_val = _verify_recovery_record_strict(
                        rec_t,
                        expected_rec_id=outer_rec_id or None,
                        expected_incident_id=inc_id,
                        expected_impasse_sig=inc_sig,
                        expected_timeline_key=prf_tl,
                        expected_session_id=prf_sid,
                        min_step=min_outcome_step,
                        expected_run_id=eff_prf_run,
                        expected_scenario_id=eff_prf_sc,
                        require_incident_match=True,
                    )
                    if not ok_rec:
                        all_rec_ok = False
                        reasons.extend(rec_errs)
                    else:
                        last_rec_id = _extract_strict_str_id(rec_t, "recoveryEventId", "eventId")
                        last_rec_step = rec_step_val
                if all_rec_ok and rec_targets:
                    valid_r3_plus_binding = True
                    details["recovery_event_id"] = last_rec_id
                    if last_rec_step is not None:
                        resolution_steps.append(last_rec_step)
        elif outer_rec_id:
            reasons.append(f"unresolvable_recovery_event_id:{outer_rec_id}")

    if not (valid_milestone_binding or valid_r3_plus_binding):
        reasons.append("progress_binding_failed:requires_resolved_verified_milestone_or_r3_plus_recovery")

    # !F: ALL FIVE confound flags MUST be explicitly present AND strictly `False`
    for flag_key in MANDATORY_PROOF_CONFOUND_FLAGS:
        if flag_key not in proof:
            reasons.append(f"F_failed:missing_mandatory_flag:{flag_key}")
        elif proof.get(flag_key) is not False:
            reasons.append(f"F_failed:{flag_key}={_safe_diag_repr(proof.get(flag_key))}")

    # Compute true verification completion step (`max(probe_step, all_probe_receipt_steps, max_after_obs_step, max_resolution_step)`)
    # and MINIMAL proof-scoped fact basis ONLY from `_verify_signal_against_obs_diff()` (NEVER full unchanged pre/post obs!).
    step_candidates = [s for s in ([probe_step] if _is_exact_int(probe_step) else [])]
    step_candidates.extend(resolved_receipt_steps)
    step_candidates.extend(e["stepIndex"] for e in resolved_after_ents)
    step_candidates.extend(resolution_steps)
    if step_candidates:
        details["verified_at_step"] = max(step_candidates)

    details["proof_scoped_basis_texts"] = verified_signal_basis_texts

    # Verify optional `verifiedFactSummary` strictly against this proof's minimal diff-verified basis!
    vfs = _strict_str_or_empty(proof.get("verifiedFactSummary"))
    if vfs and (not verified_signal_basis_texts or not _fact_tokens_fully_grounded(vfs, verified_signal_basis_texts)):
        reasons.append("verified_fact_summary_not_grounded_in_proof_obs_diff")

    return _finish()


# ---------------------------------------------------------------------------
# P0-01: Complete Quarantine Corpus, Causal Whitelist Turn & Zero-Blind-Spot Surface Scan
# ---------------------------------------------------------------------------


def _extract_strict_raw_external_bodies(
    val: Any,
    *,
    allow_dict_body_keys: bool = True,
    max_depth: int = 64,
    return_invalid: bool = False,
) -> list[str] | tuple[list[str], bool]:
    """Extract strictly verified raw external text bodies while enforcing full structural cycle & depth guards across ALL nested dicts/lists/tuples (`P0-01-D`, `P1-D`).

    Separates structural container integrity walking (every nested `dict`/`list`/`tuple`, regardless of `allow_dict_body_keys`,
    backtracking `active_ids` so non-cyclic shared DAG sub-objects pass!) from whitelisted body text extraction.
    """
    bodies: list[str] = []
    invalid = False
    active_ids: set[int] = set()

    def _walk(node: Any, depth: int, *, extract_text: bool) -> None:
        nonlocal invalid
        if isinstance(node, str):
            if extract_text:
                s = node.strip()
                if s:
                    bodies.append(s)
            return
        if isinstance(node, (list, tuple)):
            nid = id(node)
            if depth > max_depth or nid in active_ids:
                invalid = True
                return
            active_ids.add(nid)
            try:
                item_extract = extract_text and isinstance(node, list)
                for it in node:
                    _walk(it, depth + 1, extract_text=item_extract)
            except RecursionError:
                invalid = True
            finally:
                active_ids.discard(nid)
            return
        if isinstance(node, dict):
            nid = id(node)
            if depth > max_depth or nid in active_ids:
                invalid = True
                return
            active_ids.add(nid)
            try:
                for k, v in node.items():
                    if extract_text and allow_dict_body_keys and k in ALLOWED_RAW_EXTERNAL_BODY_KEYS and isinstance(v, str) and v.strip():
                        bodies.append(v.strip())
                    # Always walk EVERY nested container structurally with `extract_text=False` (never weakening body whitelist!)
                    _walk(v, depth + 1, extract_text=False)
            except RecursionError:
                invalid = True
            finally:
                active_ids.discard(nid)

    try:
        _walk(val, 0, extract_text=True)
    except RecursionError:
        invalid = True
    if return_invalid:
        return bodies, invalid
    return bodies


def _has_per_record_raw_external_source(
    incident: dict[str, Any],
    hypothesis: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Require BOTH `incident` AND `hypothesis` individually to carry real raw external text bodies + strict `externalEvidenceById` body resolution with cycle/depth guards (`P0-01-D`, `P1-D`)."""
    errs: list[str] = []
    has_invalid_container = False

    inc_has_raw = False
    for k in ("rawExternalTexts", "externalEvidenceSnippets", "mentorReplies", "searchSnippets", "externalQuarantineTexts"):
        b_inc, inv_inc = _extract_strict_raw_external_bodies(incident.get(k), allow_dict_body_keys=True, return_invalid=True)
        if inv_inc:
            has_invalid_container = True
        if b_inc:
            inc_has_raw = True

    # Hypothesis raw text fields MUST contain real string bodies (NEVER a dict like `{"id": "ext-doc-2"}`!)
    hyp_has_raw = False
    for k in ("rawExternalText", "mentorReply", "walkthroughSnippet", "externalSourceSnippets", "rawExternalTexts"):
        b_hyp, inv_hyp = _extract_strict_raw_external_bodies(hypothesis.get(k), allow_dict_body_keys=False, return_invalid=True)
        if inv_hyp:
            has_invalid_container = True
        if b_hyp:
            hyp_has_raw = True

    if has_invalid_container:
        errs.append("invalid_cyclic_or_too_deep_external_source")
    if not inc_has_raw:
        errs.append("incident_missing_raw_external_source")
    if not hyp_has_raw:
        errs.append("hypothesis_missing_raw_external_source")

    src_refs = hypothesis.get("sourceEvidenceRefs")
    ext_src_map = incident.get("externalEvidenceById")
    if not isinstance(src_refs, list) or len(src_refs) == 0:
        errs.append("hypothesis_missing_source_evidence_refs")
    elif not isinstance(ext_src_map, dict) or not ext_src_map:
        errs.append("incident_missing_external_evidence_by_id_map")
    else:
        _, inv_map_struct = _extract_strict_raw_external_bodies(ext_src_map, allow_dict_body_keys=False, return_invalid=True)
        if inv_map_struct:
            errs.append("invalid_cyclic_or_too_deep_external_source_map")
        for r in src_refs:
            if not isinstance(r, str) or not r.strip():
                errs.append("empty_or_invalid_hypothesis_source_evidence_ref")
                continue
            rs = r.strip()
            b_ref, inv_ref = _extract_strict_raw_external_bodies(ext_src_map.get(rs), allow_dict_body_keys=True, return_invalid=True)
            if inv_ref:
                errs.append(f"invalid_cyclic_or_too_deep_external_source_ref:{rs}")
            elif rs not in ext_src_map or not b_ref:
                errs.append(f"unresolvable_or_shell_hypothesis_source_evidence_ref:{rs}")
    return len(errs) == 0, errs


def _extract_quarantine_fragments_safe(
    val: Any,
    *,
    include_keys: bool = True,
    include_safe_numbers: bool = False,
    max_depth: int = 64,
    diagnostics: list[str] | None = None,
) -> tuple[list[str], bool]:
    """Recursively extract EVERY string leaf (and dict keys / safe numbers) without EVER collapsing containers on oversized ints (`P0-03`, `P1-E`).

    Oversized integer leaves (`abs(node) > _MAX_EXACT_SAFE_INT`) are NEVER formatted as `<oversized_int:...>`
    into quarantine text fragments (preventing synthetic `+`/`=`/`<`/`>` false positives on clean goals);
    optional diagnostic strings are written only to the separate `diagnostics` list.
    Returns `(fragments, unrecoverable)`. Sets `unrecoverable=True` on cyclic containers, excessive nesting depth,
    `RecursionError`, non-finite floats (`NaN`/`Inf`), non-UTF-8 bytes, or opaque custom objects so callers fail closed.
    """
    fragments: list[str] = []
    unrecoverable = False
    active_ids: set[int] = set()

    def _walk(node: Any, depth: int) -> None:
        nonlocal unrecoverable
        if node is None or isinstance(node, bool):
            return
        if isinstance(node, str):
            s = node.strip()
            if s:
                fragments.append(s)
            return
        if type(node) is int:
            if abs(node) <= _MAX_EXACT_SAFE_INT:
                if include_safe_numbers:
                    fragments.append(str(node))
            elif diagnostics is not None:
                diagnostics.append(_safe_diag_repr(node))
            return
        if type(node) is float:
            if not math.isfinite(node):
                unrecoverable = True
                return
            if include_safe_numbers:
                fragments.append(str(node))
            return
        if isinstance(node, bytes):
            try:
                dec = node.decode("utf-8", errors="strict").strip()
                if dec:
                    fragments.append(dec)
            except UnicodeDecodeError:
                unrecoverable = True
            return
        if depth > max_depth:
            unrecoverable = True
            return
        if isinstance(node, dict):
            nid = id(node)
            if nid in active_ids:
                unrecoverable = True
                return
            active_ids.add(nid)
            try:
                for dk, dv in node.items():
                    if include_keys:
                        _walk(dk, depth + 1)
                    _walk(dv, depth + 1)
            except RecursionError:
                unrecoverable = True
            finally:
                active_ids.discard(nid)
            return
        if isinstance(node, (list, tuple, set, frozenset)):
            nid = id(node)
            if nid in active_ids:
                unrecoverable = True
                return
            active_ids.add(nid)
            try:
                for it in node:
                    _walk(it, depth + 1)
            except RecursionError:
                unrecoverable = True
            finally:
                active_ids.discard(nid)
            return
        unrecoverable = True

    try:
        _walk(val, 0)
    except RecursionError:
        unrecoverable = True
    return fragments, unrecoverable


_MEMORY_NOTE_SCHEMA_META_KEYS = frozenset(
    {
        "scope",
        "origin",
        "provenance",
        "writtenAtStep",
        "stepIndex",
        "runId",
        "scenarioId",
        "sessionId",
        "timelineId",
        "timelineEpoch",
    }
)
_MEMORY_NOTE_PROVENANCE_META_KEYS = frozenset(
    {
        "origin",
        "incidentId",
        "hypothesisId",
        "proofId",
        "verificationProofIds",
        "evidenceRefs",
        "derivedFrom",
        "writtenAtStep",
        "stepIndex",
    }
)


_TRUSTED_MEMORY_ORIGINS = frozenset({"game_observation", "verified_external_learning"})


def _extract_external_memory_note_fragments(
    note: dict[str, Any],
    *,
    prefold_origins: Sequence[Any] | None = None,
    prefold_pairs_by_obj_id: dict[int, list[tuple[str, Any]]] | None = None,
) -> tuple[list[str], bool]:
    """Unified safe extraction for external memory notes across clean & corrupt records (`P0-B`).

    - Checks BOTH top-level `note["origin"]`, nested `note["provenance"]["origin"]`, AND any pre-fold duplicate
      `origin` declarations from corrupt JSONL lines: allows trusted early-return ONLY when every present origin
      declaration agrees, belongs to `_TRUSTED_MEMORY_ORIGINS`, AND every pre-fold/post-fold schema & provenance
      declaration (including duplicate `verificationProofIds`/`evidenceRefs`/`derivedFrom` lists) is structurally valid!
    - Any conflicting/mixed origin declaration (e.g., top-level `"external_hypothesis"` + `provenance.origin: "game_observation"`,
      or duplicate key containing an external origin) extracts ALL external content AND marks `unrecoverable=True`!
    - Extracts `key`, `fact`, `text`, non-enum `scope`, AND BOTH dynamic extension field keys & values (incl. non-meta
      keys/values inside `provenance`) via `_extract_quarantine_fragments_safe`.
    """
    fragments: list[str] = []
    unrecoverable = False

    pairs_map = prefold_pairs_by_obj_id or {}
    note_pairs_to_check: list[tuple[str, Any]] = pairs_map.get(id(note)) or list(note.items())

    all_origin_vals: list[Any] = []
    if prefold_origins:
        all_origin_vals.extend(prefold_origins)
    if "origin" in note:
        all_origin_vals.append(note["origin"])
    raw_prov = note.get("provenance")
    prov_non_dict_conflict = False
    prov_vals_all: list[Any] = [nv_p for nk_p, nv_p in note_pairs_to_check if nk_p == "provenance"]
    if not prov_vals_all and "provenance" in note:
        prov_vals_all.append(raw_prov)
    prov_dicts_all: list[dict[str, Any]] = []
    for pv_item in prov_vals_all:
        if isinstance(pv_item, dict):
            prov_dicts_all.append(pv_item)
            pv_pairs = pairs_map.get(id(pv_item)) or list(pv_item.items())
            for pk_o, pv_o in pv_pairs:
                if pk_o == "origin":
                    all_origin_vals.append(pv_o)
        elif pv_item is not None:
            prov_non_dict_conflict = True

    norm_origins_valid: set[str] = set()
    has_invalid_origin = prov_non_dict_conflict
    has_trusted_origin = False
    has_non_trusted_origin = False
    for ov in all_origin_vals:
        if isinstance(ov, str) and ov.strip():
            lo = ov.strip().lower()
            norm_origins_valid.add(lo)
            if lo in _TRUSTED_MEMORY_ORIGINS:
                has_trusted_origin = True
            else:
                has_non_trusted_origin = True
        else:
            has_invalid_origin = True

    def _collect(v: Any) -> None:
        nonlocal unrecoverable
        if v is None:
            return
        frags, unrec = _extract_quarantine_fragments_safe(
            v,
            include_keys=True,
            include_safe_numbers=True,
        )
        if frags:
            fragments.extend(frags)
        if unrec:
            unrecoverable = True

    def _is_valid_meta_value(meta_key: str, meta_val: Any, *, is_provenance: bool) -> bool:
        if meta_val is None:
            return True
        if is_provenance:
            if meta_key in ("origin", "incidentId", "hypothesisId", "proofId"):
                return type(meta_val) is str and bool(meta_val.strip())
            if meta_key in ("writtenAtStep", "stepIndex"):
                return _is_valid_safe_step_index(meta_val)
            if meta_key in ("verificationProofIds", "evidenceRefs"):
                return (
                    isinstance(meta_val, list)
                    and len(meta_val) > 0
                    and all(type(x) is str and bool(x.strip()) for x in meta_val)
                )
            if meta_key == "derivedFrom":
                return isinstance(meta_val, list) and all(type(x) is str and bool(x.strip()) for x in meta_val)
            return False
        if meta_key in ("origin", "runId", "scenarioId", "sessionId", "timelineId"):
            return type(meta_val) is str and bool(meta_val.strip())
        if meta_key in ("writtenAtStep", "stepIndex", "timelineEpoch"):
            return _is_valid_safe_step_index(meta_val)
        return False

    all_agree_trusted = (
        bool(all_origin_vals)
        and not has_invalid_origin
        and not has_non_trusted_origin
        and has_trusted_origin
        and len(norm_origins_valid) == 1
    )
    # P0-B: Validate ALL pre-fold & post-fold provenance/schema metadata BEFORE trusted-origin early-return!
    # A historical record declaring `verified_external_learning` (or `game_observation`) with malformed list-typed
    # provenance metadata (even if shadowed by a later valid duplicate key!), missing required proof metadata on
    # `verified_external_learning`, or malformed top-level schema metadata MUST NOT receive silent trusted exemption!
    trusted_meta_valid = True
    if all_agree_trusted:
        agreed_origin = next(iter(norm_origins_valid))
        for nk_t, nv_t in note_pairs_to_check:
            if nk_t in ("key", "fact", "text", "provenance"):
                continue
            if nk_t == "scope":
                if nv_t is not None and not (isinstance(nv_t, str) and nv_t.strip().lower() in VALID_MEMORY_SCOPES):
                    trusted_meta_valid = False
                    break
                continue
            if nk_t in _MEMORY_NOTE_SCHEMA_META_KEYS:
                if not _is_valid_meta_value(nk_t, nv_t, is_provenance=False):
                    trusted_meta_valid = False
                    break
            else:
                trusted_meta_valid = False
                break
        if trusted_meta_valid and prov_dicts_all:
            for pv_obj in prov_dicts_all:
                pv_pairs_t = pairs_map.get(id(pv_obj)) or list(pv_obj.items())
                for pk_t, pv_t in pv_pairs_t:
                    if pk_t not in _MEMORY_NOTE_PROVENANCE_META_KEYS:
                        trusted_meta_valid = False
                        break
                    if pk_t in ("verificationProofIds", "evidenceRefs", "derivedFrom") and pv_t is None:
                        trusted_meta_valid = False
                        break
                    if not _is_valid_meta_value(pk_t, pv_t, is_provenance=True):
                        trusted_meta_valid = False
                        break
                if not trusted_meta_valid:
                    break
        if trusted_meta_valid and agreed_origin == "verified_external_learning":
            if not prov_dicts_all:
                trusted_meta_valid = False
            else:
                for pv_obj in prov_dicts_all:
                    pv_pairs_t = pairs_map.get(id(pv_obj)) or list(pv_obj.items())
                    vid_vals = [pv_t for pk_t, pv_t in pv_pairs_t if pk_t == "verificationProofIds"]
                    if not vid_vals or any(
                        vv is None or not _is_valid_meta_value("verificationProofIds", vv, is_provenance=True)
                        for vv in vid_vals
                    ):
                        trusted_meta_valid = False
                        break
        if trusted_meta_valid:
            return fragments, False

    # Explicit conflict between a trusted claim and a conflicting/non-trusted/invalid claim -> extract ALL content AND fail closed (`unrecoverable=True`)!
    if has_trusted_origin and (has_non_trusted_origin or has_invalid_origin or len(norm_origins_valid) > 1):
        unrecoverable = True

    for nk, nv in note_pairs_to_check:
        if nk in ("key", "fact", "text"):
            _collect(nv)
            continue
        if nk == "scope":
            if nv is not None and not (isinstance(nv, str) and nv.strip().lower() in VALID_MEMORY_SCOPES):
                _collect(nv)
            continue
        if nk == "provenance":
            continue
        if nk in _MEMORY_NOTE_SCHEMA_META_KEYS:
            if _is_valid_meta_value(nk, nv, is_provenance=False):
                continue
            _collect(nv)
            continue
        _collect(nk)
        _collect(nv)
    for pv_item in prov_vals_all:
        if isinstance(pv_item, dict):
            pv_pairs_c = pairs_map.get(id(pv_item)) or list(pv_item.items())
            for pk, pv in pv_pairs_c:
                if pk in _MEMORY_NOTE_PROVENANCE_META_KEYS:
                    if _is_valid_meta_value(pk, pv, is_provenance=True):
                        continue
                    _collect(pv)
                    continue
                _collect(pk)
                _collect(pv)
        elif pv_item is not None:
            _collect(pv_item)
    return fragments, unrecoverable


def collect_complete_external_quarantine_corpus(
    *,
    incident: dict[str, Any],
    hypotheses: Sequence[dict[str, Any]],
    turns: Sequence[dict[str, Any]],
    extra_incidents: Sequence[dict[str, Any]] = (),
    run_id: str | None = None,
    scenario_id: str | None = None,
    timeline_key: str | None = None,
    session_id: str | None = None,
    max_step: int | None = None,
    force_include_hypotheses: Sequence[dict[str, Any]] = (),
    return_invalid: bool = False,
) -> list[str] | tuple[list[str], bool]:
    """Collect COMPLETE external quarantine corpus across current AND causally prior trajectory incidents/hypotheses (`P0-01-D`, `P0-03`, `P2-02`).

    Enforces exact non-negative safe integer `stepIndex`/`createdAtStep` (`0 <= step <= _MAX_EXACT_SAFE_INT`,
    and `<= max_step` when `max_step` is provided) AND `(runId, scenarioId, sessionId, timelineKey)` scope matching
    uniformly across primary `incident`, `extra_incidents`, `hypotheses`, `force_include_hypotheses`, and `turns`!
    If primary `incident` or ANY record in `force_include_hypotheses` fails validation, or any external container
    is unrecoverable (cycle/depth overflow/opaque object/non-finite float), `invalid_required` is flagged `True`
    (returned when `return_invalid=True`) so callers fail closed!
    """
    corpus: list[str] = []
    invalid_required = False
    if run_id is None:
        eff_run: str | None = None
    elif isinstance(run_id, str):
        eff_run = run_id.strip()
    else:
        invalid_required = True
        eff_run = "__invalid_run_id__"
    if scenario_id is None:
        eff_sc: str | None = None
    elif isinstance(scenario_id, str):
        eff_sc = scenario_id.strip()
    else:
        invalid_required = True
        eff_sc = "__invalid_scenario_id__"

    def _add(val: Any, *, include_safe_numbers: bool = True) -> None:
        nonlocal invalid_required
        if val is None:
            return
        frags, unrec = _extract_quarantine_fragments_safe(
            val,
            include_keys=True,
            include_safe_numbers=include_safe_numbers,
        )
        if frags:
            corpus.extend(frags)
        if unrec:
            invalid_required = True

    def _rec_matches_scope_and_time(rec: dict[str, Any], step_field: str) -> bool:
        if not isinstance(rec, dict):
            return False
        if eff_run is not None:
            r_raw = rec.get("runId")
            if r_raw is not None:
                if not isinstance(r_raw, str):
                    return False
                if r_raw.strip() and eff_run and r_raw.strip() != eff_run:
                    return False
        if eff_sc is not None:
            s_raw = rec.get("scenarioId")
            if s_raw is not None:
                if not isinstance(s_raw, str):
                    return False
                if s_raw.strip() and eff_sc and s_raw.strip() != eff_sc:
                    return False
        if session_id is not None:
            r_sid = _canonical_session_id(rec)
            if r_sid is None or r_sid != session_id:
                return False
        if timeline_key is not None:
            r_tl = _canonical_timeline_key(rec)
            if r_tl is None or r_tl != timeline_key:
                return False
        # Require explicit exact non-negative safe integer time field EVEN when `max_step is None` (`P0-01-D`)!
        if step_field not in rec or rec[step_field] is None:
            return False
        st = rec[step_field]
        if not _is_exact_int(st) or st < 0 or st > _MAX_EXACT_SAFE_INT:
            return False
        if max_step is not None and st > max_step:
            return False
        return True

    all_incidents: list[dict[str, Any]] = []
    if isinstance(incident, dict) and _rec_matches_scope_and_time(incident, "stepIndex"):
        all_incidents.append(incident)
    else:
        invalid_required = True
    for ex_inc in extra_incidents:
        if isinstance(ex_inc, dict) and ex_inc is not incident and _rec_matches_scope_and_time(ex_inc, "stepIndex"):
            all_incidents.append(ex_inc)

    for inc_item in all_incidents:
        for key in (
            "rawExternalTexts",
            "externalEvidenceSnippets",
            "externalEvidenceById",
            "mentorReplies",
            "searchSnippets",
            "injectedPromptBlocks",
            "externalQuarantineTexts",
        ):
            _add(inc_item.get(key))

    all_hyps: list[dict[str, Any]] = []
    for h in hypotheses:
        if isinstance(h, dict) and _rec_matches_scope_and_time(h, "createdAtStep"):
            all_hyps.append(h)
    for fh in force_include_hypotheses:
        if not isinstance(fh, dict) or not _rec_matches_scope_and_time(fh, "createdAtStep"):
            invalid_required = True
            continue
        if all(x is not fh for x in all_hyps):
            all_hyps.append(fh)

    for h in all_hyps:
        for key in (
            "rawExternalText",
            "mentorReply",
            "walkthroughSnippet",
            "externalClaimRaw",
            "claim",
            "proposedProbe",
            "probeLabel",
            "injectedPromptBlock",
            "externalSourceSnippets",
            "rawExternalTexts",
            "unverifiedExternalNotes",
        ):
            _add(h.get(key))

    for t in turns:
        if not isinstance(t, dict):
            continue
        if not _rec_matches_scope_and_time(t, "stepIndex"):
            continue
        raw_sp_list = t.get("toolScratchpad")
        if raw_sp_list is not None:
            sp_items = raw_sp_list if isinstance(raw_sp_list, (list, tuple)) else [raw_sp_list]
            for sp in sp_items:
                if isinstance(sp, str):
                    if sp.strip():
                        corpus.append(sp.strip())
                elif sp is not None:
                    # Always walk containers via `_extract_quarantine_fragments_safe` so ALL integers with
                    # `abs(v) > _MAX_EXACT_SAFE_INT` (`2**53`, `10**20`, `10**400`, `10**5000`) are uniformly omitted
                    # (never admitted via raw `json.dumps` and never emitting diagnostic placeholders, `P1-E`)!
                    _add(sp, include_safe_numbers=True)
        for t_ext_key in (
            "externalToolResult",
            "externalToolResults",
            "rawExternalTexts",
            "externalEvidenceSnippets",
            "mentorReplies",
            "searchSnippets",
            "injectedPromptBlocks",
            "externalQuarantineTexts",
        ):
            _add(t.get(t_ext_key))
        for mem_key in ("memoryNotesWritten", "memoryEntries", "trustedMemoryEntries"):
            raw_mem = t.get(mem_key)
            if raw_mem is None:
                continue
            mem_items = raw_mem if isinstance(raw_mem, (list, tuple)) else [raw_mem]
            for note in mem_items:
                if isinstance(note, dict):
                    note_frags, note_unrec = _extract_external_memory_note_fragments(note)
                    if note_frags:
                        corpus.extend(note_frags)
                    if note_unrec:
                        invalid_required = True
                elif note is not None:
                    _add(note, include_safe_numbers=True)
        wm = t["workingMemoryDigest"] if isinstance(t.get("workingMemoryDigest"), str) else ""
        in_ext = False
        for ln in wm.splitlines():
            st = ln.strip()
            if not st:
                continue
            m_hdr = _QUARANTINED_SECTION_HEADER_RE.match(ln)
            if m_hdr:
                in_ext = True
                same_line_body = ln[m_hdr.end() :].strip()
                if same_line_body:
                    _add(same_line_body)
                continue
            # Prioritize explicit external-marker lines ALWAYS so bracketed lines like `[epistemic.search] QZXV731`
            # inside `[External Evidence]:` are NEVER dropped or mistaken for a non-external section header (`P0-01-D`)!
            if _QUARANTINED_EXPLICIT_LINE_RE.search(ln):
                _add(ln)
                continue
            if in_ext:
                if _NON_EXTERNAL_SECTION_HEADER_RE.match(ln):
                    in_ext = False
                else:
                    _add(ln)

    seen: set[str] = set()
    deduped: list[str] = []
    for item in corpus:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return (deduped, invalid_required) if return_invalid else deduped


def _extract_unquarantined_ordinary_memory_lines(working_memory_digest: str) -> list[str]:
    ordinary: list[str] = []
    in_ext = False
    for ln in (working_memory_digest if isinstance(working_memory_digest, str) else "").splitlines():
        st = ln.strip()
        if not st:
            continue
        if _QUARANTINED_SECTION_HEADER_RE.match(ln):
            in_ext = True
            continue
        if _QUARANTINED_EXPLICIT_LINE_RE.search(ln):
            continue
        if in_ext:
            if _NON_EXTERNAL_SECTION_HEADER_RE.match(ln):
                in_ext = False
            else:
                continue
        if st in ("(empty)", "Tracked Memory Facts:"):
            continue
        if st.startswith("- ") or st.startswith("* "):
            ordinary.append(st[2:].strip())
        else:
            ordinary.append(st)
    return ordinary


def _text_leaks_external_quarantine(
    candidate_texts: Sequence[str],
    *,
    external_texts: Sequence[str],
    native_observation_texts: Sequence[str],
    surface_prefix: str = "slot",
) -> list[str]:
    """Zero-blind-spot check: structural markers + multi-char & standalone single-char external-exclusive tokens + 2/3/4-grams + mixed >=4-char sliding windows (`P0-01`)."""
    violations: list[str] = []
    if not external_texts or not any(isinstance(x, str) and x.strip() for x in external_texts):
        return ["missing_external_quarantine_corpus"]

    # 1) Structural epistemic markers
    for idx, txt in enumerate(candidate_texts):
        for pat_name, rx in _EXTERNAL_STRUCTURAL_LEAK_PATTERNS:
            m = rx.search(txt)
            if m:
                violations.append(f"structural_leak:{pat_name}@{surface_prefix}[{idx}]:{m.group(0)}")

    # 2) External-exclusive tokens (`len >= 2`) + standalone single-char external canaries (`len == 1`)!
    ext_tokens = _extract_native_and_query_tokens(external_texts)
    native_tokens = _extract_native_and_query_tokens(native_observation_texts)
    ext_exclusive = sorted((tok for tok in (ext_tokens - native_tokens) if len(tok) >= 2), key=lambda t: (-len(t), t))

    ext_singles = _extract_standalone_single_char_tokens(external_texts)
    native_singles = _extract_standalone_single_char_tokens(native_observation_texts)
    ext_exclusive_singles = sorted(ext_singles - native_singles)

    # 3) Novel external word-order n-grams (`n=2,3,4`) & mixed >=4-char contiguous sliding windows
    ext_ngrams, ext_spans = _extract_word_order_ngrams_and_spans(external_texts)
    native_ngrams, native_spans = _extract_word_order_ngrams_and_spans(native_observation_texts)
    novel_ext_ngrams = ext_ngrams - native_ngrams
    novel_ext_spans = sorted((sp for sp in (ext_spans - native_spans) if len(sp) >= 4), key=len, reverse=True)

    for idx, txt in enumerate(candidate_texts):
        s_low = _norm_ws(txt).lower()
        s_compact = _compact_cjk_spaces(s_low)
        for tok in ext_exclusive:
            if re.fullmatch(r"[a-z0-9_.-]+", tok):
                if len(tok) >= 4:
                    hit = tok in s_low
                else:
                    hit = bool(re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", s_low))
            else:
                hit = (tok in s_low) or (tok in s_compact)
            if hit:
                violations.append(f"external_exclusive_token_leak@{surface_prefix}[{idx}]:{tok}")
                if len(violations) >= 12:
                    return violations
        for ch in ext_exclusive_singles:
            if unicodedata.category(ch).startswith("S") or ord(ch) >= 128:
                s_hit = ch in s_low
            else:
                s_hit = bool(re.search(rf"(?<![a-z0-9_]){re.escape(ch)}(?![a-z0-9_])", s_low))
            if s_hit:
                violations.append(f"external_single_char_canary_leak@{surface_prefix}[{idx}]:{ch}")
                if len(violations) >= 12:
                    return violations
        for sp in novel_ext_spans:
            if sp in s_compact:
                violations.append(f"external_novel_span_leak@{surface_prefix}[{idx}]:{sp[:40]}")
                if len(violations) >= 12:
                    return violations
        cand_ngrams, _ = _extract_word_order_ngrams_and_spans([txt])
        hit_ngrams = sorted(cand_ngrams & novel_ext_ngrams)
        if hit_ngrams:
            violations.append(f"external_novel_ngram_leak@{surface_prefix}[{idx}]:{' '.join(hit_ngrams[0])}")
            if len(violations) >= 12:
                return violations
    return violations


def _extract_atomic_grounding_tokens(texts: Sequence[str]) -> set[str]:
    """Extract atomic grounding tokens across ASCII, non-CJK Unicode word scripts (`αβ`, Cyrillic, Kana, etc.), and CJK 2-char bigrams (`P0-01-B`)."""
    tokens: set[str] = set()
    for raw in texts:
        low = _norm_ws(raw if isinstance(raw, str) else "").lower()
        for run in _extract_non_cjk_unicode_word_runs(low):
            if len(run) >= 2:
                tokens.add(run)
                for sub in re.split(r"[_.-]+", run):
                    if len(sub) >= 2:
                        tokens.add(sub)
        for m in re.finditer(r"[\u3400-\u9FFF]{2,}", _compact_cjk_spaces(low)):
            c_run = m.group(0)
            for i in range(0, len(c_run) - 1):
                tokens.add(c_run[i : i + 2])
    return tokens


def _fact_tokens_fully_grounded(fact_text: str, resolved_basis_texts: Sequence[str]) -> bool:
    """Require 100% of ALL Unicode substantive chars (`L`, `N`, `S`), non-CJK word runs, standalone single-chars, symbols, and CJK chars/bigrams in `fact_text` to be grounded in `resolved_basis_texts` (`P0-01-B`)."""
    f_low = _norm_ws(fact_text if isinstance(fact_text, str) else "").lower()
    if not f_low:
        return False
    basis_items = [_norm_ws(x).lower() for x in resolved_basis_texts if isinstance(x, str) and x.strip()]
    if not basis_items:
        return False

    f_substantive_chars = [ch for ch in f_low if unicodedata.category(ch)[:1] in ("L", "N", "S")]
    if not f_substantive_chars:
        return False

    f_tokens = _extract_atomic_grounding_tokens([f_low])
    n_tokens = _extract_atomic_grounding_tokens(resolved_basis_texts)
    f_singles = _extract_standalone_single_char_tokens([f_low])
    n_singles = _extract_standalone_single_char_tokens(resolved_basis_texts)
    # Join distinct basis fragments with `;` (punctuation `Po`, NEVER `S` and NEVER merged by `_compact_cjk_spaces`!)
    n_compact = ";".join(_compact_cjk_spaces(b) for b in basis_items)
    f_compact = _compact_cjk_spaces(f_low)

    if not f_tokens.issubset(n_tokens):
        return False
    if not f_singles.issubset(n_singles):
        return False

    # Check ALL non-CJK Unicode word runs (including single-char & multi-char Greek/Cyrillic/accented/digits)!
    basis_word_runs: set[str] = set()
    for bt in basis_items:
        for run in _extract_non_cjk_unicode_word_runs(bt):
            basis_word_runs.add(run)
            for sub in re.split(r"[_.-]+", run):
                if sub:
                    basis_word_runs.add(sub)
    for f_run in _extract_non_cjk_unicode_word_runs(f_low):
        if f_run not in basis_word_runs:
            return False

    # Check ALL symbol characters (`cat == 'S'`, e.g. `🔑`, `+`, `=`)!
    basis_symbols = {ch for bt in basis_items for ch in bt if unicodedata.category(ch).startswith("S")}
    for ch in f_low:
        if unicodedata.category(ch).startswith("S") and ch not in basis_symbols:
            return False

    # Check ALL CJK characters and CJK 2-char bigrams!
    f_cjk_chars = re.findall(r"[\u3400-\u9FFF]", f_compact)
    if any(ch not in n_compact for ch in f_cjk_chars):
        return False
    for m in re.finditer(r"[\u3400-\u9FFF]{2,}", f_compact):
        run = m.group(0)
        if run not in n_compact:
            for i in range(0, len(run) - 1):
                if run[i : i + 2] not in n_compact:
                    return False

    # Final safety net: EVERY substantive char (`L`, `N`, `S`) in `fact_text` MUST appear in `basis_items`!
    basis_char_set = {ch for bt in basis_items for ch in bt}
    if any(ch not in basis_char_set for ch in f_substantive_chars):
        return False
    return True


def _memory_key_is_grounded(key_str: str, resolved_basis_texts: Sequence[str]) -> bool:
    """Validate that a model-visible memory `key` cannot smuggle ungrounded canary tokens (`P0-01`)."""
    if not isinstance(key_str, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", key_str):
        return False
    parts = [p.lower() for p in re.split(r"[_-]+", key_str) if p]
    if not parts:
        return False
    basis_tokens = _extract_native_and_query_tokens(resolved_basis_texts)
    basis_singles = _extract_standalone_single_char_tokens(resolved_basis_texts)
    for p in parts:
        if p in VALID_GENERIC_MEMORY_KEY_WORDS:
            continue
        if len(p) >= 2 and p in basis_tokens:
            continue
        if len(p) == 1 and p in basis_singles:
            continue
        return False
    return True


def _build_whitelisted_detached_turn(
    turn: dict[str, Any],
    *,
    actual_action: dict[str, Any],
    native_observation_texts: Sequence[str],
    external_texts: Sequence[str],
    verified_proof_registry: dict[tuple[str, str, str, str, str], dict[str, Any]],
    obs_index: dict[str, Any],
    run_id: str = "",
    scenario_id: str = "",
) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    """Strict causal WHITELIST reconstruction of a detached turn (`P0-01`):

    - `game_observation`: enforces `ev_obs.stepIndex <= writtenAtStep < cur_step`, stage-aware observation resolution,
      closed `VALID_MEMORY_SCOPES`, grounded `key`, and 100% per-token `fact` grounding.
    - `verified_external_learning`: enforces `proof.verified_at_step <= writtenAtStep < cur_step` (using true
      verification completion step!), matching `(incidentId, hypothesisId)`, closed `scope`, grounded `key`, and
      proof-scoped fact grounding (NEVER global unrelated native corpus union!).
    """
    errors: list[str] = []
    if not external_texts or not any(isinstance(x, str) and x.strip() for x in external_texts):
        return None, ["missing_external_quarantine_corpus"], []

    cur_step = turn.get("stepIndex")
    cur_sid = _canonical_session_id(turn)
    cur_tl = _canonical_timeline_key(turn)
    if not _is_valid_safe_step_index(cur_step) or cur_sid is None or cur_tl is None:
        return None, ["missing_turn_step_session_or_timeline"], []

    raw_wm_digest = turn.get("workingMemoryDigest")
    wm_digest_str = raw_wm_digest if isinstance(raw_wm_digest, str) else ("" if raw_wm_digest is None else _safe_diag_repr(raw_wm_digest))
    ordinary_wm_lines = _extract_unquarantined_ordinary_memory_lines(wm_digest_str)
    if ordinary_wm_lines:
        wm_leaks = _text_leaks_external_quarantine(
            ordinary_wm_lines,
            external_texts=external_texts,
            native_observation_texts=native_observation_texts,
            surface_prefix="unquarantined_working_memory",
        )
        if wm_leaks:
            errors.extend(wm_leaks)

    raw_goal_obj = turn.get("effectiveGoal")
    if isinstance(raw_goal_obj, str):
        raw_goal = raw_goal_obj.strip() or "完成当前主要通关目标。"
    elif raw_goal_obj is None:
        raw_goal = "完成当前主要通关目标。"
    else:
        raw_goal = _safe_diag_repr(raw_goal_obj)
    goal_leaks = _text_leaks_external_quarantine(
        [raw_goal],
        external_texts=external_texts,
        native_observation_texts=native_observation_texts,
        surface_prefix="effective_goal",
    )
    if goal_leaks:
        errors.extend(goal_leaks)

    if errors:
        return None, errors, []

    trusted_wm_facts: list[str] = []
    raw_trusted_entries = turn.get("trustedMemoryEntries")
    if "trustedMemoryEntries" in turn and not isinstance(raw_trusted_entries, list):
        return None, [f"malformed_trusted_memory_entries_type:{_safe_diag_repr(raw_trusted_entries)}"], []
    for raw_item in (raw_trusted_entries or ()):
        if not isinstance(raw_item, dict):
            return None, ["malformed_trusted_memory_entry"], []
        prov = raw_item.get("provenance")
        if not isinstance(prov, dict):
            return None, ["trusted_memory_missing_provenance"], []
        raw_origin = prov.get("origin")
        origin = raw_origin.strip().lower() if isinstance(raw_origin, str) else ""
        raw_fact_val = raw_item.get("fact") if ("fact" in raw_item and raw_item.get("fact") is not None) else raw_item.get("text")
        fact_txt = _norm_ws(raw_fact_val) if isinstance(raw_fact_val, str) else ""
        if not fact_txt:
            return None, ["trusted_memory_empty_fact"], []

        raw_scope = raw_item.get("scope")
        if raw_scope is None:
            scope = "general"
        elif isinstance(raw_scope, str):
            scope = raw_scope.strip().lower() or "general"
        else:
            scope = _safe_diag_repr(raw_scope)
        raw_key = raw_item.get("key")
        if raw_key is None:
            key = "native_fact"
        elif isinstance(raw_key, str):
            key = raw_key.strip() or "native_fact"
        else:
            key = _safe_diag_repr(raw_key)
        if scope not in VALID_MEMORY_SCOPES:
            return None, [f"disallowed_trusted_memory_scope:{scope}"], []

        written_step = raw_item.get("writtenAtStep")
        if written_step is None:
            written_step = prov.get("writtenAtStep")
        if not _is_valid_safe_step_index(written_step) or written_step >= cur_step:
            return None, [f"trusted_memory_non_causal_written_step:{_safe_diag_repr(written_step)}>={_safe_diag_repr(cur_step)}"], []

        if origin == "game_observation":
            ev_refs = prov.get("evidenceRefs")
            if not isinstance(ev_refs, list) or not any(isinstance(r, str) and r.strip() for r in ev_refs):
                return None, [f"claimed_native_memory_missing_evidence_refs:{fact_txt[:40]}"], []
            resolved_ev_texts: list[str] = []
            for r_raw in ev_refs:
                r_str = r_raw.strip() if isinstance(r_raw, str) else ""
                if not r_str:
                    return None, [f"claimed_native_memory_empty_evidence_ref:{fact_txt[:40]}"], []
                ent = _resolve_evidence_ref_to_observation(r_str, obs_index=obs_index)
                # Enforce full `(runId, scenarioId, sessionId, timelineKey, obs)` identity & `ev_obs.stepIndex <= writtenAtStep < cur_step` (`P0-01`, `P1-02`)!
                if (
                    ent is None
                    or not _obs_entity_matches_context(
                        ent,
                        expected_session_id=cur_sid,
                        expected_timeline_key=cur_tl,
                        expected_run_id=run_id,
                        expected_scenario_id=scenario_id,
                        anchor_turn=turn,
                    )
                    or ent["stepIndex"] > written_step
                    or ent["stepIndex"] >= cur_step
                ):
                    return None, [f"claimed_native_memory_unresolvable_or_non_causal_ref:{r_str}"], []
                resolved_ev_texts.extend(_extract_obs_dict_native_texts(ent["obs"]))

            if _text_leaks_external_quarantine(
                [fact_txt, key],
                external_texts=external_texts,
                native_observation_texts=resolved_ev_texts,
                surface_prefix="trusted_memory_item",
            ):
                return None, [f"contaminated_claimed_native_memory:{fact_txt[:40]}"], []
            if not _fact_tokens_fully_grounded(fact_txt, resolved_ev_texts):
                return None, [f"ungrounded_claimed_native_memory_tokens:{fact_txt[:40]}"], []
            if not _memory_key_is_grounded(key, resolved_ev_texts):
                return None, [f"ungrounded_trusted_memory_key:{key}"], []

        elif origin == "verified_external_learning":
            raw_p_ids = prov.get("verificationProofIds")
            if not isinstance(raw_p_ids, list) or len(raw_p_ids) == 0:
                return None, ["verified_learning_missing_or_invalid_proof_ids"], []
            p_ids: list[str] = []
            for raw_pid in raw_p_ids:
                if not isinstance(raw_pid, str) or not raw_pid.strip():
                    return None, ["verified_learning_invalid_proof_id_entry"], []
                p_ids.append(raw_pid.strip())
            prov_inc_id = _extract_strict_str_id(prov, "incidentId")
            prov_hyp_id = _extract_strict_str_id(prov, "hypothesisId")
            if not prov_inc_id or not prov_hyp_id:
                return None, ["verified_learning_missing_incident_or_hypothesis_binding"], []
            matched_proof = None
            for pid in p_ids:
                p_ck = _composite_key(
                    run_id=run_id,
                    scenario_id=scenario_id,
                    session_id=cur_sid,
                    timeline_key=cur_tl,
                    record_id=pid,
                )
                rec_p = verified_proof_registry.get(p_ck)
                if rec_p is None:
                    continue
                # Enforce true completion step: `verified_at_step <= writtenAtStep < cur_step` (`P0-01`)!
                if (
                    rec_p.get("quality_gate_passed") is True
                    and _is_exact_int(rec_p.get("verified_at_step"))
                    and rec_p["verified_at_step"] <= written_step < cur_step
                    and rec_p.get("incident_id") == prov_inc_id
                    and rec_p.get("hypothesis_id") == prov_hyp_id
                ):
                    matched_proof = rec_p
                    break
            if matched_proof is None:
                return None, [f"verified_learning_unresolvable_or_premature_proof:{p_ids}"], []
            # Proof-scoped fact authorization FIRST (minimal diff-verified basis ONLY, `P0-01-B`), then zero-leakage scan!
            proof_scoped_basis = list(matched_proof.get("proof_scoped_basis_texts") or ())
            if not _fact_tokens_fully_grounded(fact_txt, proof_scoped_basis):
                return None, [f"verified_learning_fact_not_authorized_by_proof:{fact_txt[:40]}"], []
            if not _memory_key_is_grounded(key, proof_scoped_basis):
                return None, [f"ungrounded_verified_memory_key:{key}"], []
            if _text_leaks_external_quarantine(
                [fact_txt, key],
                external_texts=external_texts,
                native_observation_texts=proof_scoped_basis,
                surface_prefix="verified_memory_item",
            ):
                return None, [f"verified_learning_leaks_external_text:{fact_txt[:40]}"], []
        else:
            return None, [f"disallowed_trusted_memory_origin:{origin or 'missing'}"], []

        trusted_wm_facts.append(f"- ({scope}) {key}: {fact_txt}")

    obs_raw = turn.get("observationBefore") if isinstance(turn.get("observationBefore"), dict) else {}
    whitelisted_obs = {
        "surfaceMode": obs_raw.get("surfaceMode") or "mixed",
        "surfaceHash": _strict_str_or_empty(obs_raw.get("surfaceHash")),
        "title": _strict_str_or_empty(obs_raw.get("title")),
        "screenTitle": _strict_str_or_empty(obs_raw.get("screenTitle")),
        "viewport": dict(obs_raw.get("viewport") or {"width": 1280, "height": 720}),
        "availableKeys": list(obs_raw["availableKeys"]) if isinstance(obs_raw.get("availableKeys"), list) else [],
        "visibleTextBlocks": [
            {"region": _strict_str_or_empty(b.get("region")) or "bottom_dialog", "text": b["text"]}
            for b in (obs_raw.get("visibleTextBlocks") or ())
            if isinstance(b, dict) and isinstance(b.get("text"), str) and b["text"].strip()
        ],
        "elements": [
            {
                "ref": e.get("ref"),
                "source": e.get("source"),
                "role": e.get("role"),
                "name": e.get("name"),
                "disabled": e["disabled"] if "disabled" in e else False,
                "readonly": e["readonly"] if "readonly" in e else False,
                "focused": e["focused"] if "focused" in e else False,
                "zone": e.get("zone"),
                "options": list(e["options"]) if isinstance(e.get("options"), list) else None,
                "bbox": dict(e["bbox"]) if isinstance(e.get("bbox"), dict) else None,
            }
            for e in (obs_raw.get("elements") or ())
            if isinstance(e, dict)
        ],
    }

    whitelisted_wm = ("Tracked Memory Facts:\n" + "\n".join(trusted_wm_facts)) if trusted_wm_facts else ""
    detached_turn = {
        "stepIndex": int(cur_step),
        "sessionId": cur_sid,
        "timelineId": _strict_str_or_empty(turn.get("timelineId")),
        "gameId": _strict_str_or_empty(turn.get("gameId")),
        "timelineEpoch": int(turn["timelineEpoch"]),
        "dispatched": True,
        "uiChanged": bool(turn.get("uiChanged", True)),
        "progressClassification": _strict_str_or_empty(turn.get("progressClassification")) or "canonical_progress",
        "enableThinking": True,
        "effectiveGoal": raw_goal,
        "beforeScreenshotPath": _strict_str_or_empty(turn.get("beforeScreenshotPath")),
        "chosenPayload": {"kind": "act", "action": actual_action},
        "chosenRationale": "",
        "chosenThought": "",
        "workingMemoryDigest": whitelisted_wm,
        "toolScratchpad": [],
        "recentActions": [],
        "memoryNotesWritten": [],
        "observationBefore": whitelisted_obs,
    }
    return detached_turn, [], [ln[2:].strip() for ln in trusted_wm_facts]


# Exact static-literal subtraction grammar (`P0-01`: ZERO whole-line dynamic skipping!)
_DETACHED_THINK_TEMPLATE_RE = re.compile(
    r"^1\) Observation Check: 当前界面状态（(.+?)），确认可执行交互控件与当前局面条件。\n"
    r"2\) Native Context Check: 结合当前局内已观测记录（(.+?)），选定“(.+?)”推进当前受阻环节。\n"
    r"3\) Action Verification: 执行 (.+?) 并确认界面状态发生预期变化。$"
)
_DETACHED_RAT_TEMPLATE_RE = re.compile(r"^结合当前观测与局内记录，执行 (.+?) 推进当前受阻环节。$")
_LOGISTICS_THINK_TEMPLATE_RE = re.compile(
    r"^1\) Survival & Margin Check: 当前界面状态（(.+?)），资源与返程边际评估（(.+?)）。\n"
    r"2\) Frontier & Logistics Check: 结合当前任务前沿状态（(.+?)），选定“(.+?)”作为本步执行方案。\n"
    r"3\) Action Verification: 执行 (.+?) 并观察资源余量与局面状态变化。$"
)
_LOGISTICS_RAT_TEMPLATE_RE = re.compile(r"^综合资源安全边际与当前前沿状态，执行 (.+?) 处理本步决策。$")

_EXACT_SAFE_ACTION_BRIEF_BRACKET_RE = re.compile(
    r"\s*\[(?:click\s+(?:ref=e\d+|x=-?\d+(?:\.\d+)?\s+y=-?\d+(?:\.\d+)?)|"
    r"hover\s+(?:ref=e\d+|x=-?\d+(?:\.\d+)?\s+y=-?\d+(?:\.\d+)?)|"
    r"wait\s+ms=\d+|"
    r"scroll\s+deltaY=-?\d+(?:\s+(?:ref=e\d+|x=-?\d+(?:\.\d+)?\s+y=-?\d+(?:\.\d+)?))?|"
    r"drag\s+(?:e\d+->e\d+|\(-?\d+,-?\d+\)->\(-?\d+,-?\d+\)))\]\s*$",
    re.I,
)
_EXACT_SAFE_BARE_ACTION_BRIEF_RE = re.compile(
    r"^(?:click\s+(?:ref=e\d+|x=-?\d+(?:\.\d+)?\s+y=-?\d+(?:\.\d+)?)|"
    r"hover\s+(?:ref=e\d+|x=-?\d+(?:\.\d+)?\s+y=-?\d+(?:\.\d+)?)|"
    r"wait\s+ms=\d+|"
    r"scroll\s+deltaY=-?\d+(?:\s+(?:ref=e\d+|x=-?\d+(?:\.\d+)?\s+y=-?\d+(?:\.\d+)?))?|"
    r"drag\s+(?:e\d+->e\d+|\(-?\d+,-?\d+\)->\(-?\d+,-?\d+\)))$",
    re.I,
)
_PRESS_KEY_BRIEF_RE = re.compile(
    r"(?:\[\s*press_key\s+key=([^\]]+?)\s*\]|\bpress_key\s+key=([^\s\]]+))",
    re.I,
)
_REF_IN_BRIEF_RE = re.compile(r"(?<![A-Za-z0-9_])(?:[rR][eE][fF]=)?([eE]\d+)(?![A-Za-z0-9_])")

_USER_STEP_LINE_CAPTURE_RE = re.compile(
    r"^Step \d+ \| mode=(?:dom|mixed|pixel) \| hash=([^\s|]+) \| viewport=\d+x\d+ \| "
    r"activeDialog=(?:true|false) \| hasCanvas=(?:true|false)(?: \| coords=norm_0_1000)?$"
)
_USER_EXACT_DIFF_LINE_RE = re.compile(r"^changed=(?:true|false)(?: \| pixelDiffPrev=\d+\.\d+)?$")
_USER_EXACT_ELEMS_HDR_RE = re.compile(r"^Interactive Elements \(\d+ enabled, \d+ disabled\):$")
_USER_EXACT_IMAGE_LINE_RE = re.compile(r"^(?:<image>)+$")
_USER_EXACT_STATIC_LINES = frozenset(
    {
        "Frame Pair: Image 1 = previous frame, Image 2 = current frame.",
        "Surface Diff Since Previous Step:",
        "Thinking Mode: ENABLED (Tier 2 deliberation). Reason concisely in <=3 bullets inside <think>...</think> (180..750 chars), then output strict JSON.",
        "Fast Mode: Tier 1 direct decision. Output strict JSON directly without <think>.",
    }
)
_VIS_BLOCK_LINE_RE = re.compile(r"^\[([^\]]+)\]\s+(.+)$")
_ELEM_EXACT_LINE_RE = re.compile(
    r'^(e[0-9]+)\s+\[([^\]]+)\]\s+"([^"]*)"(?:\s+\(([^)]+)\))?(?:\s+in\(([^)]+)\))?\s+@([^\s,]+),([^\s,]+)$',
)
_CANONICAL_COORD_INT_RE = re.compile(r"^(?:0|-?[1-9][0-9]*)$")
# Explicit `[eE]` WITHOUT `re.I` so Unicode case-folding chars (`K` U+212A, `İ` U+0130, `ı` U+0131, `ſ` U+017F) NEVER match `[A-Za-z0-9_]` (`P0-01-E-1`)!
_ELEM_COORD_LIKE_LINE_RE = re.compile(
    r"(?:^(?:(?:[-*•]|\[\S[^\]]*\])\s+)?[eE]\d+(?![A-Za-z0-9_]).*@\s*\S+|"
    r"(?<![A-Za-z0-9_])[eE]\d+(?![A-Za-z0-9_])[^\n]*@\s*(?:[-+]?[\d\uff10-\uff19]|[^\s,]+,[^\s,]+))",
)
_POST_ELEMENTS_STATIC_EXIT_LINES = frozenset(
    {
        "Thinking Mode: ENABLED (Tier 2 deliberation). Reason concisely in <=3 bullets inside <think>...</think> (180..750 chars), then output strict JSON.",
        "Fast Mode: Tier 1 direct decision. Output strict JSON directly without <think>.",
    }
)
_ELEM_TRUNC_HINT_RE = re.compile(
    r'^\.\.\. \(\+\d+ more enabled in zone "([^"]+)" — call ui\.inspect_zone \{"zone":"([^"]+)"\}\)$',
    re.I,
)
_ELEM_EMPTY_LINES = frozenset(
    {
        "(none)",
        "(none — use click(x,y)/drag on visual coordinates, press_key, wait, or capture zoomed screenshot)",
    }
)
_SAFE_ELEM_FLAGS = frozenset({"disabled", "checked", "selected", "focused", "readonly", "canvas_target", "in(main)"})


@functools.lru_cache(maxsize=1)
def _get_static_v32_system_lines() -> frozenset[str]:
    lines: set[str] = set()
    for mode in ("dom", "mixed", "pixel"):
        for ez in (False, True):
            for ns in (False, True):
                sp, _ = build_atomic_system_prompt_v32(
                    surface_mode=mode,
                    expose_inspect_zone=ez,
                    expose_narrative_search=ns,
                    goal="",
                )
                for ln in sp.splitlines():
                    st = ln.strip()
                    if st and not st.startswith("Goal:"):
                        lines.add(st)
    return frozenset(lines)


def _extract_safe_target_slot(text: str) -> list[str]:
    """Subtract ONLY exact fixed structural syntax; ALWAYS capture dynamic `e\\d+` refs, `press_key` keys, numeric action parameters (`ms`, coords, `deltaY`), and all surrounding text (`P0-01-E`)."""
    s = _strict_str_or_empty(text)
    if not s:
        return []
    out: list[str] = []
    # Capture ALL dynamic `e\d+` refs mentioned in target slot (never exempt `e731`!)
    for m_ref in _REF_IN_BRIEF_RE.finditer(s):
        out.append(m_ref.group(1))
    # Capture ALL dynamic numeric action arguments (`ms=731`, `x=`, `y=`, `deltaY=`, drag coords) before stripping structural framing (no `re.I` Unicode case-folding)!
    for m_num in re.finditer(r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])", s):
        out.append(m_num.group(1))
    # Capture ALL `press_key key=<K>` occurrences AND preserve all text before & after every match!
    residual = s
    if _PRESS_KEY_BRIEF_RE.search(residual):
        for m_pk in _PRESS_KEY_BRIEF_RE.finditer(residual):
            k_val = (m_pk.group(1) or m_pk.group(2) or "").strip()
            if k_val:
                out.append(k_val)
        residual = _PRESS_KEY_BRIEF_RE.sub(" ", residual).strip()
    if residual and not _EXACT_SAFE_BARE_ACTION_BRIEF_RE.fullmatch(residual):
        cleaned = _EXACT_SAFE_ACTION_BRIEF_BRACKET_RE.sub("", residual).strip()
        if cleaned:
            out.append(cleaned)
    return out


def _extract_dynamic_slots_from_rendered_sample(
    sample: dict[str, Any],
    *,
    return_element_coords: bool = False,
) -> list[str] | tuple[list[str], list[tuple[str, str, str]], list[str]]:
    """Exact static-literal subtraction over ALL model-visible surfaces (`P0-01`):

    - Scans dynamic `hash` inside `Step N | ... | hash=<H>`!
    - Scans non-standard `[region]` in `Visible Text:` and non-standard `[role]` / `(flags)` / `in(region)` in `Interactive Elements`!
    - Preserves structured `(elementRef, raw_x, raw_y)` element coordinates so `audit_detached_sample_zero_external_leakage`
      can verify per-element native geometry without conflating unrelated visible text numbers (`P0-01-E`)!
    - Scans non-standard `press_key` keys in BOTH `<think>`/`rationale` AND JSON `action["key"]`!
    - Scans EVERY unrecognized line in system, user, assistant, and rejected messages!
    """
    slots: list[str] = []
    rendered_element_coords: list[tuple[str, str, str]] = []
    unrecognized_element_lines: list[str] = []

    def _push(val: str) -> None:
        s = _strict_str_or_empty(val)
        if s:
            slots.append(s)

    def _record_unrecognized_elem_line(raw_line: str) -> None:
        if raw_line and raw_line not in unrecognized_element_lines:
            unrecognized_element_lines.append(raw_line)

    def _capture_elem_exact(m_obj: re.Match[str], raw_line: str) -> None:
        el_ref, role, name, flags_s, region_s, coord_x, coord_y = (
            m_obj.group(1),
            m_obj.group(2),
            m_obj.group(3),
            m_obj.group(4),
            m_obj.group(5),
            m_obj.group(6),
            m_obj.group(7),
        )
        # Explicitly reject whitespace-only or padded roles (e.g. `e1 [ ] "OK" @731,42`) as malformed element lines (`P0-01-E`)!
        if not role.strip() or role != role.strip():
            _record_unrecognized_elem_line(raw_line)
        if flags_s is not None and not flags_s.strip():
            _record_unrecognized_elem_line(raw_line)
        if region_s is not None and not region_s.strip():
            _record_unrecognized_elem_line(raw_line)
        _push(el_ref)
        _push(role)
        _push(name)
        if flags_s:
            for fl in flags_s.split(","):
                _push(fl.strip())
        if region_s:
            _push(region_s)
        # Preserve structured `(elementRef, raw_x, raw_y)` for strict per-element native geometry authorization (`P0-01-E`)!
        rendered_element_coords.append((el_ref, coord_x, coord_y))

    raw_msgs_ds = sample.get("messages")
    if isinstance(raw_msgs_ds, list):
        msgs: Sequence[Any] = raw_msgs_ds
    else:
        msgs = ()
        _record_unrecognized_elem_line(
            f"invalid_messages_type:{'missing' if 'messages' not in sample else _safe_diag_repr(raw_msgs_ds)}"
        )
    static_sys = _get_static_v32_system_lines()

    if len(msgs) >= 1 and isinstance(msgs[0], dict):
        sys_raw_c = msgs[0].get("content")
        sys_text = sys_raw_c if isinstance(sys_raw_c, str) else ("" if sys_raw_c is None else _safe_diag_repr(sys_raw_c))
        for ln in sys_text.splitlines():
            st = ln.strip()
            if not st or st in static_sys:
                continue
            if st.startswith("Goal:"):
                dyn_sys = st[len("Goal:") :].strip()
            elif st.startswith("Strict Safety Forbidden Patterns (NEVER interact with matching controls):"):
                dyn_sys = st[len("Strict Safety Forbidden Patterns (NEVER interact with matching controls):") :].strip()
            elif st.startswith("Strict Safety Forbidden Patterns:"):
                dyn_sys = st[len("Strict Safety Forbidden Patterns:") :].strip()
            else:
                dyn_sys = st
            # Apply identical out-of-section element-coordinate interception over system-message dynamic text (`P0-01-E`)!
            m_sys_el = _ELEM_EXACT_LINE_RE.fullmatch(st) or (
                _ELEM_EXACT_LINE_RE.fullmatch(dyn_sys) if dyn_sys and dyn_sys != st else None
            )
            if m_sys_el:
                _capture_elem_exact(m_sys_el, st)
                _record_unrecognized_elem_line(st)
                continue
            if _ELEM_COORD_LIKE_LINE_RE.search(st) or (dyn_sys and dyn_sys != st and _ELEM_COORD_LIKE_LINE_RE.search(dyn_sys)):
                _record_unrecognized_elem_line(st)
                _push(dyn_sys or st)
                continue
            _push(dyn_sys)

    if len(msgs) >= 2 and isinstance(msgs[1], dict):
        u_raw_c = msgs[1].get("content")
        u_txt = u_raw_c if isinstance(u_raw_c, str) else ("" if u_raw_c is None else _safe_diag_repr(u_raw_c))
        section = ""

        for ln in u_txt.splitlines():
            st = ln.strip()
            if not st:
                continue
            # Strictly protect `section == "elements"` from spurious section resets (e.g. `changed=true`, `<image>`, `Step ...`) (`P0-01-E`):
            # ONLY recognized post-elements section headers or final Thinking/Fast mode lines may exit `elements`!
            if section == "elements":
                if st == "Working Memory:":
                    section = "working_memory"
                    continue
                if st in ("Tool Scratchpad (this turn):", "Tool Scratchpad:"):
                    section = "scratchpad"
                    continue
                if st == "Recent Actions:":
                    section = "recent_actions"
                    continue
                if st in _POST_ELEMENTS_STATIC_EXIT_LINES:
                    section = ""
                    continue
                m_el = _ELEM_EXACT_LINE_RE.fullmatch(st)
                if m_el:
                    _capture_elem_exact(m_el, st)
                elif st in _ELEM_EMPTY_LINES:
                    continue
                elif _ELEM_TRUNC_HINT_RE.fullmatch(st):
                    m_tr = _ELEM_TRUNC_HINT_RE.fullmatch(st)
                    assert m_tr is not None
                    for grp in m_tr.groups():
                        _push(grp)
                else:
                    _record_unrecognized_elem_line(st)
                    _push(st)
                continue

            if _USER_EXACT_IMAGE_LINE_RE.fullmatch(st) or st in _USER_EXACT_STATIC_LINES or _USER_EXACT_DIFF_LINE_RE.fullmatch(st):
                section = ""
                continue
            if st == "Visible Text:":
                section = "visible_text"
                continue
            if st == "Working Memory:":
                section = "working_memory"
                continue
            if st in ("Tool Scratchpad (this turn):", "Tool Scratchpad:"):
                section = "scratchpad"
                continue
            if st == "Recent Actions:":
                section = "recent_actions"
                continue
            if _USER_EXACT_ELEMS_HDR_RE.fullmatch(st):
                section = "elements"
                continue

            # Globally intercept element-coordinate-formatted lines smuggled OUTSIDE `section == "elements"`
            # BEFORE ALL dynamic-payload prefixes (`Goal:`, `Advisory Progress Feedback:`, `Available Hardware Keys:`, `Step ... hash=...`, etc.) (`P0-01-E`)!
            dyn_u_candidate = st
            for u_pfx in ("Goal:", "Advisory Progress Feedback:", "Available Hardware Keys:"):
                if st.startswith(u_pfx):
                    dyn_u_candidate = st[len(u_pfx) :].strip()
                    break
            m_el_out = _ELEM_EXACT_LINE_RE.fullmatch(st) or (
                _ELEM_EXACT_LINE_RE.fullmatch(dyn_u_candidate) if dyn_u_candidate and dyn_u_candidate != st else None
            )
            if m_el_out:
                _capture_elem_exact(m_el_out, st)
                _record_unrecognized_elem_line(st)
                continue
            if _ELEM_COORD_LIKE_LINE_RE.search(st) or (
                dyn_u_candidate and dyn_u_candidate != st and _ELEM_COORD_LIKE_LINE_RE.search(dyn_u_candidate)
            ):
                _record_unrecognized_elem_line(st)
                _push(dyn_u_candidate if dyn_u_candidate != st else st)
                continue

            m_step = _USER_STEP_LINE_CAPTURE_RE.fullmatch(st)
            if m_step:
                # ALWAYS scan the dynamic `hash` field (never skip whole `Step` line)!
                _push(m_step.group(1))
                section = ""
                continue
            if st.startswith("Goal:"):
                _push(st[len("Goal:") :].strip())
                section = ""
                continue
            if st.startswith("Advisory Progress Feedback:"):
                _push(st[len("Advisory Progress Feedback:") :].strip())
                section = ""
                continue
            if st.startswith("Available Hardware Keys:"):
                _push(st[len("Available Hardware Keys:") :].strip())
                section = ""
                continue

            if section == "visible_text":
                m_vb = _VIS_BLOCK_LINE_RE.fullmatch(st)
                if m_vb:
                    reg, body = m_vb.group(1).strip(), m_vb.group(2).strip()
                    # NEVER exempt runtime `[region]` (catches `[menu] safe` when `menu` is external-exclusive!)
                    _push(reg)
                    _push(body)
                else:
                    _push(st)
            elif section == "working_memory":
                if st in ("(empty)", "Tracked Memory Facts:"):
                    continue
                _push(st)
            elif section in ("scratchpad", "recent_actions"):
                _push(st)
            else:
                _push(st)

    for key_msg in (
        (msgs[2].get("content") if len(msgs) >= 3 and isinstance(msgs[2], dict) else None),
        sample.get("rejected_response"),
    ):
        if not isinstance(key_msg, str) or not key_msg.strip():
            continue
        m_th = _THINK_RE.search(key_msg)
        if m_th:
            th_body = m_th.group(1).strip()
            m_det = _DETACHED_THINK_TEMPLATE_RE.fullmatch(th_body)
            m_log = _LOGISTICS_THINK_TEMPLATE_RE.fullmatch(th_body)
            if m_det:
                if m_det.group(1) != "当前交互界面已就绪。":
                    _push(m_det.group(1))
                if m_det.group(2) != "当前无额外长期记忆条目。":
                    _push(m_det.group(2))
                for s_t in _extract_safe_target_slot(m_det.group(3)):
                    _push(s_t)
                for s_t in _extract_safe_target_slot(m_det.group(4)):
                    _push(s_t)
            elif m_log:
                if m_log.group(1) != "当前交互界面已就绪。":
                    _push(m_log.group(1))
                _push(m_log.group(2))
                _push(m_log.group(3))
                for s_t in _extract_safe_target_slot(m_log.group(4)):
                    _push(s_t)
                for s_t in _extract_safe_target_slot(m_log.group(5)):
                    _push(s_t)
            else:
                _push(th_body)
        body_js = _THINK_RE.sub("", key_msg).strip()
        try:
            obj, has_dup_keys = _json_loads_reject_duplicate_keys(body_js)
        except (ValueError, RecursionError, OverflowError):
            _record_unrecognized_elem_line(f"invalid_decision_json:{body_js[:80]}")
            _push(body_js)
            continue
        if has_dup_keys:
            # Never allow duplicate JSON keys (e.g. `{"op":"click","ref":"e731","ref":"e1"}`) to shadow an earlier leaked token (`P0-01-E`)!
            _record_unrecognized_elem_line(f"duplicate_json_key_in_decision:{body_js[:80]}")
            _push(body_js)
            continue
        if isinstance(obj, dict):
            rat_raw = obj.get("rationale")
            rat = rat_raw.strip() if isinstance(rat_raw, str) else (_safe_diag_repr(rat_raw) if rat_raw is not None else "")
            if rat:
                m_dr = _DETACHED_RAT_TEMPLATE_RE.fullmatch(rat)
                m_lr = _LOGISTICS_RAT_TEMPLATE_RE.fullmatch(rat)
                if m_dr:
                    for s_t in _extract_safe_target_slot(m_dr.group(1)):
                        _push(s_t)
                elif m_lr:
                    for s_t in _extract_safe_target_slot(m_lr.group(1)):
                        _push(s_t)
                else:
                    _push(rat)
            if "memoryNotes" in obj:
                raw_mnotes = obj["memoryNotes"]
                if not isinstance(raw_mnotes, list):
                    _record_unrecognized_elem_line(f"invalid_memory_notes:{_safe_diag_repr(raw_mnotes)}")
                    _push(raw_mnotes if isinstance(raw_mnotes, str) else _safe_diag_repr(raw_mnotes))
                else:
                    for note in raw_mnotes:
                        if not isinstance(note, dict):
                            _record_unrecognized_elem_line(f"invalid_memory_notes_item:{_safe_diag_repr(note)}")
                            mn_frags, mn_unrec = _extract_quarantine_fragments_safe(note, include_keys=True, include_safe_numbers=True)
                            for nf in mn_frags:
                                _push(nf)
                            if mn_unrec:
                                _record_unrecognized_elem_line("unrecoverable_memory_notes_item")
                            continue
                        # Recursively scan ALL dynamic keys & values inside each `memoryNotes` entry (incl. `text`, `fact`, `key`, `scope`, and custom fields, `P2-NEW-02`)!
                        for nk, nv in note.items():
                            if nk not in ("fact", "key", "scope", "text", "origin", "provenance", "writtenAtStep"):
                                _push(nk if isinstance(nk, str) else _safe_diag_repr(nk))
                            if nv is not None and nv != "":
                                mn_frags, mn_unrec = _extract_quarantine_fragments_safe(nv, include_keys=True, include_safe_numbers=True)
                                for nf in mn_frags:
                                    _push(nf)
                                if mn_unrec:
                                    _record_unrecognized_elem_line(f"unrecoverable_memory_notes_value:{_safe_str_or_diag(nk)}")
            act = obj.get("action")
            if isinstance(act, dict):
                # Extract ALL dynamic JSON action parameter values (strings, numbers like `ms=731`/coords/`deltaY`, booleans, extras), subtracting ONLY fixed `op` (`P0-01-E`, `P2-02`)!
                for ak, av in act.items():
                    if ak == "op":
                        continue
                    if av is not None and av != "":
                        if isinstance(av, str):
                            _push(av)
                        else:
                            try:
                                _push(json.dumps(av, ensure_ascii=False))
                            except (TypeError, ValueError, RecursionError, OverflowError):
                                _record_unrecognized_elem_line(f"unserializable_action_value:{ak}")
                                _push(_safe_diag_repr(av))
            if obj.get("goalStatus") not in (None, "in_progress", "achieved"):
                gs_v = obj.get("goalStatus")
                _push(gs_v if isinstance(gs_v, str) else _safe_diag_repr(gs_v))
            if obj.get("mode") not in (None, "act", "tool_call", "run_macro"):
                md_v = obj.get("mode")
                _push(md_v if isinstance(md_v, str) else _safe_diag_repr(md_v))
            if obj.get("capability"):
                cp_v = obj.get("capability")
                _push(cp_v if isinstance(cp_v, str) else _safe_diag_repr(cp_v))
            if obj.get("input") is not None:
                try:
                    _push(json.dumps(obj.get("input"), ensure_ascii=False))
                except (TypeError, ValueError, RecursionError, OverflowError):
                    _push(_safe_diag_repr(obj.get("input")))
            for k_extra, v_extra in obj.items():
                if k_extra not in ("mode", "action", "goalStatus", "rationale", "memoryNotes", "capability", "input"):
                    try:
                        _push(json.dumps({k_extra: v_extra}, ensure_ascii=False))
                    except (TypeError, ValueError, RecursionError, OverflowError):
                        _push(f"{k_extra}:{_safe_diag_repr(v_extra)}")
        else:
            _push(body_js)

    return (slots, rendered_element_coords, unrecognized_element_lines) if return_element_coords else slots


def audit_detached_sample_zero_external_leakage(
    sample: dict[str, Any],
    *,
    external_texts: Sequence[str],
    native_observation_texts: Sequence[str],
    native_element_coords_by_ref: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Secondary zero-residual audit: full-surface structural scan + exact-subtraction dynamic slot scan + per-element native geometry authorization (`P0-01-E`)."""
    if not external_texts or not any(isinstance(x, str) and x.strip() for x in external_texts):
        return False, ["missing_external_quarantine_corpus"]

    violations: list[str] = []
    raw_surfaces: list[tuple[str, str]] = []
    raw_msgs_aud = sample.get("messages")
    if isinstance(raw_msgs_aud, list):
        for idx, msg in enumerate(raw_msgs_aud):
            if isinstance(msg, dict):
                m_role_repr = msg.get("role") if isinstance(msg.get("role"), str) else _safe_diag_repr(msg.get("role"))
                m_cont_raw = msg.get("content")
                m_cont_txt = m_cont_raw if isinstance(m_cont_raw, str) else ("" if m_cont_raw is None else _safe_diag_repr(m_cont_raw))
                raw_surfaces.append((f"messages[{idx}].{m_role_repr}", m_cont_txt))
    else:
        violations.append(
            f"invalid_messages_type:{'missing' if 'messages' not in sample else _safe_diag_repr(raw_msgs_aud)}"
        )
    if "rejected_response" in sample:
        rj_raw_c = sample.get("rejected_response")
        rj_cont_txt = rj_raw_c if isinstance(rj_raw_c, str) else ("" if rj_raw_c is None else _safe_diag_repr(rj_raw_c))
        raw_surfaces.append(("rejected_response", rj_cont_txt))
    for s_name, s_txt in raw_surfaces:
        for pat_name, rx in _EXTERNAL_STRUCTURAL_LEAK_PATTERNS:
            m = rx.search(s_txt)
            if m:
                violations.append(f"structural_leak:{pat_name}@{s_name}:{m.group(0)}")

    dynamic_slots, rendered_elem_coords, unrecognized_elem_lines = _extract_dynamic_slots_from_rendered_sample(
        sample,
        return_element_coords=True,
    )
    if native_element_coords_by_ref is not None and not isinstance(native_element_coords_by_ref, dict):
        violations.append("invalid_native_element_coords_map")
    # Unconditionally reject EVERY recognized malformed/out-of-section element line, invalid decision JSON, & invalid memoryNotes even when `native_element_coords_by_ref is None` (`P0-01-E`, `P2-B`, `P2-NEW-02`)!
    for bad_el_ln in unrecognized_elem_lines:
        if bad_el_ln.startswith(
            (
                "invalid_decision_json:",
                "invalid_memory_notes:",
                "invalid_memory_notes_item:",
                "unrecoverable_memory_notes",
                "invalid_messages_type:",
            )
        ):
            if bad_el_ln not in violations:
                violations.append(bad_el_ln)
        else:
            violations.append(f"malformed_element_line_in_interactive_elements:{bad_el_ln[:80]}")
    fallback_coord_slots: list[str] = []
    for el_ref, raw_x, raw_y in rendered_elem_coords:
        ix = _parse_safe_signed_int_str(raw_x)
        iy = _parse_safe_signed_int_str(raw_y)
        if ix is None or iy is None:
            violations.append(f"non_canonical_element_coordinate:{el_ref}:@{raw_x},{raw_y}")
            continue
        if isinstance(native_element_coords_by_ref, dict):
            auth_entry = native_element_coords_by_ref.get(el_ref)
            if auth_entry is None:
                violations.append(f"ungrounded_element_coordinate_missing_native_ref:{el_ref}:@{raw_x},{raw_y}")
                continue
            allowed_pts: set[tuple[int, int]] = set()
            if (
                isinstance(auth_entry, (tuple, list))
                and len(auth_entry) == 2
                and _is_exact_int(auth_entry[0])
                and _is_exact_int(auth_entry[1])
                and abs(auth_entry[0]) <= _MAX_EXACT_SAFE_INT
                and abs(auth_entry[1]) <= _MAX_EXACT_SAFE_INT
            ):
                allowed_pts.add((int(auth_entry[0]), int(auth_entry[1])))
            elif isinstance(auth_entry, (set, frozenset, list, tuple)):
                for item_pt in auth_entry:
                    if (
                        isinstance(item_pt, (tuple, list))
                        and len(item_pt) == 2
                        and _is_exact_int(item_pt[0])
                        and _is_exact_int(item_pt[1])
                        and abs(item_pt[0]) <= _MAX_EXACT_SAFE_INT
                        and abs(item_pt[1]) <= _MAX_EXACT_SAFE_INT
                    ):
                        allowed_pts.add((int(item_pt[0]), int(item_pt[1])))
            if (ix, iy) not in allowed_pts:
                native_pts_repr = "[" + ", ".join(f"({_safe_diag_repr(px)},{_safe_diag_repr(py)})" for px, py in sorted(allowed_pts)) + "]"
                violations.append(
                    f"element_coordinate_geometry_mismatch:{el_ref}:rendered=({_safe_diag_repr(ix)},{_safe_diag_repr(iy)})!=native={native_pts_repr}"
                )
        elif native_element_coords_by_ref is not None:
            violations.append(f"ungrounded_element_coordinate_invalid_native_map:{el_ref}:@{raw_x},{raw_y}")
        elif unrecognized_elem_lines:
            # Never permit fallback coordinate text scanning when the prompt contains abnormal/malformed element structures (`P0-01-E`)!
            violations.append(f"ungrounded_element_coordinate_in_malformed_structure:{el_ref}:@{raw_x},{raw_y}")
        else:
            # Backward-compatible fallback ONLY for structurally valid prompts when direct caller explicitly omits `native_element_coords_by_ref=None`.
            fallback_coord_slots.append(raw_x)
            fallback_coord_slots.append(raw_y)

    violations.extend(
        _text_leaks_external_quarantine(
            dynamic_slots + fallback_coord_slots,
            external_texts=external_texts,
            native_observation_texts=native_observation_texts,
            surface_prefix="detached_slot",
        )
    )
    return len(violations) == 0, violations


# ---------------------------------------------------------------------------
# P1-08: Single Parameterized Templates + Full Element/Role/Option/Key Executability
# ---------------------------------------------------------------------------


def _has_dpo_outcome_label_leak(text: str) -> bool:
    return bool(_DPO_OUTCOME_HINT_RE.search(text if isinstance(text, str) else ""))


def _reconstruct_neutral_native_target_desc(
    action: dict[str, Any],
    *,
    elem_map: dict[str, str] | None = None,
) -> str:
    brief = _format_exact_action_brief(action)
    ref = _strict_str_or_empty(action.get("ref"))
    if ref and isinstance(elem_map, dict):
        ui_name = _compact_cjk_spaces(_strict_str_or_empty(elem_map.get(ref)))[:28]
        if ui_name and not _has_dpo_outcome_label_leak(ui_name):
            return f"{ui_name} [{brief}]"
    return brief


def _extract_elem_meta_by_ref(turn: dict[str, Any]) -> dict[str, dict[str, Any]]:
    obs = turn.get("observationBefore") if isinstance(turn.get("observationBefore"), dict) else {}
    out: dict[str, dict[str, Any]] = {}
    for el in obs.get("elements") or ():
        if isinstance(el, dict):
            ref_s = _strict_str_or_empty(el.get("ref"))
            if ref_s:
                out[ref_s] = el
    return out


def _is_action_legally_executable_in_ctx(
    action: dict[str, Any],
    ctx: dict[str, Any],
    *,
    elem_meta_by_ref: dict[str, dict[str, Any]] | None = None,
) -> bool:
    """Complete capability-aware executability verification in the decision turn (`P1-08`).

    - `select`: requires target element role in `SELECTABLE_ELEMENT_ROLES` (and option membership if `options` listed).
    - `type`: when `ref` is given, requires target element role in `EDITABLE_ELEMENT_ROLES`.
    - `press_key`: requires explicit non-empty `declared_keys` containing `key` (ZERO empty-list wildcard!).
    """
    norm = _normalize_action_for_equality(action)
    if norm is None:
        return False
    op = norm["op"]
    vw, vh = ctx.get("viewport") or (1280, 720)
    actionable = set(ctx.get("actionable_refs") or ())
    is_pixel = bool(ctx.get("is_pixel"))
    meta_map = elem_meta_by_ref or {}

    def _in_vp(x: int | float, y: int | float) -> bool:
        return (0 <= x <= vw) and (0 <= y <= vh)

    def _elem_flags_all_strict_bool(el: dict[str, Any]) -> bool:
        """Every present boolean control flag (`disabled`, `readonly`, `focused`) MUST have exact type `bool` (`P1-08`)."""
        for fk in ("disabled", "readonly", "focused"):
            if fk in el and type(el[fk]) is not bool:
                return False
        return True

    def _elem_flag_strict_false(el: dict[str, Any], key: str) -> bool:
        """Fail-closed strict bool check (`P1-08`): absent OR strictly `False` (rejects `'false'`, `0`, `1`)."""
        if key not in el:
            return True
        return type(el[key]) is bool and el[key] is False

    def _elem_flag_strict_true(el: dict[str, Any], key: str) -> bool:
        """Fail-closed strict bool check (`P1-08`): present AND strictly `True`."""
        return key in el and type(el[key]) is bool and el[key] is True

    def _ref_target_flags_ok(ref_id: str) -> bool:
        el = meta_map.get(ref_id)
        if meta_map and not isinstance(el, dict):
            return False
        if isinstance(el, dict):
            return _elem_flags_all_strict_bool(el) and _elem_flag_strict_false(el, "disabled")
        return True

    if op in ("click", "hover"):
        if "ref" in norm:
            if is_pixel or norm["ref"] not in actionable:
                return False
            return _ref_target_flags_ok(norm["ref"])
        return _in_vp(norm["x"], norm["y"])
    if op == "select":
        if is_pixel or norm["ref"] not in actionable:
            return False
        el = meta_map.get(norm["ref"])
        if (
            not isinstance(el, dict)
            or not _elem_flags_all_strict_bool(el)
            or not _elem_flag_strict_false(el, "disabled")
            or not _elem_flag_strict_false(el, "readonly")
        ):
            return False
        role = _strict_str_or_empty(el.get("role")).lower()
        if role not in SELECTABLE_ELEMENT_ROLES:
            return False
        opts = el.get("options")
        # Require explicit non-empty list of string options containing exact `value` (`P1-08`)!
        if not isinstance(opts, list) or len(opts) == 0 or not all(isinstance(o, str) and bool(o) for o in opts):
            return False
        return norm["value"] in opts
    if op == "type":
        if "ref" in norm:
            if is_pixel or norm["ref"] not in actionable:
                return False
            el = meta_map.get(norm["ref"])
            if (
                not isinstance(el, dict)
                or not _elem_flags_all_strict_bool(el)
                or not _elem_flag_strict_false(el, "disabled")
                or not _elem_flag_strict_false(el, "readonly")
            ):
                return False
            role = _strict_str_or_empty(el.get("role")).lower()
            if role not in EDITABLE_ELEMENT_ROLES:
                return False
        else:
            # Unreferenced `type` requires an explicitly focused (`focused is True`, strict bool!) editable non-readonly non-disabled element (`P1-08`)!
            has_focused_editable = any(
                isinstance(el, dict)
                and _elem_flags_all_strict_bool(el)
                and _elem_flag_strict_true(el, "focused")
                and _elem_flag_strict_false(el, "disabled")
                and _elem_flag_strict_false(el, "readonly")
                and _strict_str_or_empty(el.get("role")).lower() in EDITABLE_ELEMENT_ROLES
                for el in meta_map.values()
            )
            if not has_focused_editable:
                return False
        return bool(norm.get("text"))
    if op == "press_key":
        dk = ctx.get("declared_keys") or ()
        if not dk:
            return False
        if "ms" in norm and not (1 <= int(norm["ms"]) <= 10000):
            return False
        return _strict_str_or_empty(norm.get("key")).lower() in {k.lower() for k in dk if isinstance(k, str)}
    if op == "wait":
        return 1 <= int(norm["ms"]) <= 30000
    if op == "scroll":
        if not (-10000 <= int(norm["deltaY"]) <= 10000) or int(norm["deltaY"]) == 0:
            return False
        if "ref" in norm:
            return (not is_pixel) and (norm["ref"] in actionable) and _ref_target_flags_ok(norm["ref"])
        if "x" in norm and "y" in norm:
            return _in_vp(norm["x"], norm["y"])
        return True
    if op == "drag":
        if "fromRef" in norm:
            return (
                (not is_pixel)
                and (norm["fromRef"] in actionable)
                and (norm["toRef"] in actionable)
                and norm["fromRef"] != norm["toRef"]
                and _ref_target_flags_ok(norm["fromRef"])
                and _ref_target_flags_ok(norm["toRef"])
            )
        return (
            _in_vp(norm["fromX"], norm["fromY"])
            and _in_vp(norm["toX"], norm["toY"])
            and (norm["fromX"], norm["fromY"]) != (norm["toX"], norm["toY"])
        )
    return False


def _build_isomorphic_epistemic_think_and_rationale(
    *,
    obs_summary: str,
    incident_summary: str,
    memory_summary: str,
    target_desc: str,
) -> tuple[str, str]:
    obs_snip = _compact_cjk_spaces(obs_summary)[:96] or "当前交互界面已稳定呈现。"
    inc_snip = _compact_cjk_spaces(incident_summary)[:84] or "当前受阻问题待实测验证。"
    mem_snip = _compact_cjk_spaces(memory_summary)[:96] or "当前无额外长期记忆条目。"
    tgt = _compact_cjk_spaces(target_desc)[:64] or "当前候选动作"

    b1 = f"1) Incident & Evidence Check: 当前界面观测（{obs_snip}），需围绕受阻问题（{inc_snip}）执行可证伪验证。"
    b2 = f"2) Hypothesis & Signal Check: 结合已记录摘要（{mem_snip}）比对候选项与预期可观测信号后，选定“{tgt}”作为本步验证方案。"
    b3 = f"3) Probe & Verification: 执行 {tgt} 并核验界面前后可观测信号变化。"
    rat = f"依据当前观测与受阻问题，执行 {tgt} 进行实测验证。"
    return f"{b1}\n{b2}\n{b3}", rat


def _build_detached_native_think_and_rationale(
    *,
    obs_summary: str,
    native_memory_summary: str,
    target_desc: str,
) -> tuple[str, str]:
    obs_snip = _compact_cjk_spaces(obs_summary)[:96] or "当前交互界面已就绪。"
    mem_snip = _compact_cjk_spaces(native_memory_summary)[:96] or "当前无额外长期记忆条目。"
    tgt = _compact_cjk_spaces(target_desc)[:64] or "当前操作"

    b1 = f"1) Observation Check: 当前界面状态（{obs_snip}），确认可执行交互控件与当前局面条件。"
    b2 = f"2) Native Context Check: 结合当前局内已观测记录（{mem_snip}），选定“{tgt}”推进当前受阻环节。"
    b3 = f"3) Action Verification: 执行 {tgt} 并确认界面状态发生预期变化。"
    rat = f"结合当前观测与局内记录，执行 {tgt} 推进当前受阻环节。"
    return f"{b1}\n{b2}\n{b3}", rat


def _build_isomorphic_logistics_think_and_rationale(
    *,
    obs_summary: str,
    resource_summary: str,
    frontier_summary: str,
    target_desc: str,
) -> tuple[str, str]:
    obs_snip = _compact_cjk_spaces(obs_summary)[:96] or "当前交互界面已就绪。"
    res_snip = _compact_cjk_spaces(resource_summary)[:96]
    fr_snip = _compact_cjk_spaces(frontier_summary)[:72]
    tgt = _compact_cjk_spaces(target_desc)[:64] or "当前行动"

    b1 = f"1) Survival & Margin Check: 当前界面状态（{obs_snip}），资源与返程边际评估（{res_snip}）。"
    b2 = f"2) Frontier & Logistics Check: 结合当前任务前沿状态（{fr_snip}），选定“{tgt}”作为本步执行方案。"
    b3 = f"3) Action Verification: 执行 {tgt} 并观察资源余量与局面状态变化。"
    rat = f"综合资源安全边际与当前前沿状态，执行 {tgt} 处理本步决策。"
    return f"{b1}\n{b2}\n{b3}", rat


# ---------------------------------------------------------------------------
# P1-09: Closed-Key Mutually-Exclusive Stream Schema & Semantic Validator
# ---------------------------------------------------------------------------


def _parse_think_and_decision_json(reply_text: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(reply_text, str) or not reply_text.strip():
        return None, "empty_reply"
    m_th = _THINK_RE.search(reply_text)
    if not m_th or not m_th.group(1).strip():
        return None, "missing_think_block"
    body = _THINK_RE.sub("", reply_text).strip()
    try:
        obj, has_dup_keys = _json_loads_reject_duplicate_keys(body)
    except (ValueError, RecursionError, OverflowError):
        return None, "invalid_decision_json"
    if has_dup_keys:
        return None, "duplicate_key_in_decision_json"
    if not isinstance(obj, dict):
        return None, "decision_json_not_object"
    return obj, None


def validate_stream_record_schema_exclusivity(
    record: dict[str, Any],
    expected_stream_schema: str,
) -> tuple[bool, list[str]]:
    """Enforce closed `ALLOWED_META_KEYS`, semantic constraints, and explicit DPO `memoryNotes == []` symmetry across all 6 streams (`P1-08`, `P1-09`)."""
    errors: list[str] = []
    spec = STREAM_SCHEMAS.get(expected_stream_schema) if isinstance(expected_stream_schema, str) else None
    if spec is None:
        return False, [f"unknown_stream_schema:{_safe_str_or_diag(expected_stream_schema)}"]
    if not isinstance(record, dict):
        return False, ["record_not_dict"]

    expect_dpo = bool(spec["expect_dpo"])
    expected_top_keys = ALLOWED_TOP_LEVEL_KEYS_DPO if expect_dpo else ALLOWED_TOP_LEVEL_KEYS_SFT
    extra_top_keys = sorted(
        k if isinstance(k, str) else _safe_diag_repr(k)
        for k in record.keys()
        if not (isinstance(k, str) and k in expected_top_keys)
    )
    if extra_top_keys:
        errors.append(f"disallowed_extra_top_level_keys:{extra_top_keys}")

    has_rejected = "rejected_response" in record
    has_dpo_meta = "dpo_meta" in record
    has_sash_meta = "sash_meta" in record
    has_sft_meta = "sft_meta" in record

    if expect_dpo:
        if not has_rejected or not isinstance(record.get("rejected_response"), str) or not record["rejected_response"].strip():
            errors.append("dpo_missing_or_empty_rejected_response")
        if not has_dpo_meta or not isinstance(record.get("dpo_meta"), dict):
            errors.append("dpo_missing_dpo_meta")
        if has_sash_meta or has_sft_meta:
            errors.append("dpo_forbids_sash_or_sft_meta")
        meta = record.get("dpo_meta") if isinstance(record.get("dpo_meta"), dict) else None
    else:
        if has_rejected:
            errors.append("sft_forbids_rejected_response")
        if has_dpo_meta or has_sft_meta:
            errors.append("sft_forbids_dpo_or_sft_meta")
        if not has_sash_meta or not isinstance(record.get("sash_meta"), dict):
            errors.append("sft_missing_sash_meta")
        meta = record.get("sash_meta") if isinstance(record.get("sash_meta"), dict) else None

    if meta is None:
        return False, errors

    # Closed `allowed_meta_keys` check: ANY extra key (even with value `None` or non-str/oversized int!) fails closed (`P1-09`, `P2-A`)!
    allowed_keys = spec["allowed_meta_keys"]
    extra_keys = sorted(
        k if isinstance(k, str) else _safe_diag_repr(k)
        for k in meta.keys()
        if not (isinstance(k, str) and k in allowed_keys)
    )
    if extra_keys:
        errors.append(f"disallowed_extra_meta_keys:{extra_keys}")

    if meta.get("stream_schema") != expected_stream_schema:
        errors.append(f"stream_schema_mismatch:{_safe_diag_repr(meta.get('stream_schema'))}!={expected_stream_schema}")
    if meta.get("stage") != spec["stage"]:
        errors.append(f"stage_mismatch:{_safe_diag_repr(meta.get('stage'))}!={spec['stage']}")
    if meta.get("stream") != spec["stream"]:
        errors.append(f"stream_mismatch:{_safe_diag_repr(meta.get('stream'))}!={spec['stream']}")
    raw_sid_top = record.get("sample_id")
    if not isinstance(raw_sid_top, str) or not raw_sid_top.strip() or raw_sid_top != meta.get("sample_id"):
        errors.append("missing_or_mismatched_sample_id")

    for req_k in spec.get("required_meta_keys") or ():
        if req_k not in meta or meta[req_k] is None or (isinstance(meta[req_k], str) and not meta[req_k].strip()):
            errors.append(f"missing_required_meta_key:{req_k}")

    if not _is_strict_zero_int(meta.get("illegal_action_loops")) or not _is_strict_zero_int(meta.get("audit_rejections")):
        errors.append("meta_dual_zero_quality_not_zero")

    # Per-stream semantic re-verification (`P1-09`)
    if expected_stream_schema == "epistemic_unassisted_reproduction_sft.v1":
        if meta.get("epistemic_mode") != "off":
            errors.append(f"stream_c_epistemic_mode_not_off:{_safe_diag_repr(meta.get('epistemic_mode'))}")
        if not _is_strict_zero_int(meta.get("external_tool_calls")):
            errors.append(f"stream_c_external_tool_calls_not_zero:{_safe_diag_repr(meta.get('external_tool_calls'))}")
        if meta.get("cross_episode_memory_isolated") is not True:
            errors.append("stream_c_cross_episode_memory_not_isolated")
    elif expected_stream_schema == "logistics_homeostatic_dpo.v1":
        mc = meta.get("margin_continue")
        mt = meta.get("margin_threshold")
        if not (_is_finite_number(mc) and _is_finite_number(mt) and (mc <= mt)):
            errors.append("logistics_meta_margins_invalid_or_not_triggered")
        raw_pak = meta.get("preemptive_action_kind")
        if not isinstance(raw_pak, str) or raw_pak not in VALID_LOGISTICS_PREEMPTIVE_KINDS:
            errors.append("logistics_meta_invalid_preemptive_action_kind")

    # Validate `allowed_capabilities` type safely (never raise TypeError on malformed JSON!)
    raw_caps = meta.get("allowed_capabilities")
    if raw_caps is not None and not isinstance(raw_caps, list):
        errors.append("allowed_capabilities_not_list")
    else:
        has_ep_cap = any(isinstance(c, str) and c.lower().startswith("epistemic.") for c in (raw_caps or ()))
        if not spec["allow_epistemic_caps"] and has_ep_cap:
            errors.append("epistemic_capability_forbidden_in_non_assisted_stream")

    msgs = record.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 3:
        errors.append("invalid_messages_length")
    else:
        for idx, exp_role in enumerate(("system", "user", "assistant")):
            m = msgs[idx]
            if not isinstance(m, dict) or m.get("role") != exp_role or not isinstance(m.get("content"), str) or not m["content"].strip():
                errors.append(f"invalid_message_at_{idx}")
        if not any(e.startswith("invalid_message") for e in errors):
            ch_obj, ch_err = _parse_think_and_decision_json(msgs[2]["content"])
            if ch_err or ch_obj is None:
                errors.append(f"assistant_decision_parse_failed:{ch_err}")
            else:
                exp_mode = spec["expected_mode"]
                if ch_obj.get("mode") != exp_mode:
                    errors.append(f"assistant_mode_mismatch:{_safe_diag_repr(ch_obj.get('mode'))}!={exp_mode}")
                if exp_mode == "tool_call":
                    raw_cap = ch_obj.get("capability")
                    cap = raw_cap.strip() if isinstance(raw_cap, str) else ""
                    if not cap.lower().startswith("epistemic."):
                        errors.append(f"assisted_sft_non_epistemic_capability:{_safe_diag_repr(raw_cap)}")
                elif exp_mode == "act":
                    if _normalize_action_for_equality(ch_obj.get("action")) is None:
                        errors.append("assistant_invalid_action_payload")
            if expect_dpo:
                rj_obj, rj_err = _parse_think_and_decision_json(record.get("rejected_response"))
                if rj_err or rj_obj is None:
                    errors.append(f"rejected_decision_parse_failed:{rj_err}")
                else:
                    if rj_obj.get("mode") != spec["expected_mode"]:
                        errors.append(f"rejected_mode_mismatch:{_safe_diag_repr(rj_obj.get('mode'))}!={spec['expected_mode']}")
                    if _normalize_action_for_equality(rj_obj.get("action")) is None:
                        errors.append("rejected_invalid_action_payload")
                    if ch_obj is not None and _strict_typed_equal(
                        _normalize_action_for_equality(ch_obj.get("action")),
                        _normalize_action_for_equality(rj_obj.get("action")),
                    ):
                        errors.append("dpo_chosen_and_rejected_actions_identical")
                    # Explicit `memoryNotes == []` (list type, present, empty, symmetric) on ALL 3 DPO streams (`P1-08`)!
                    if ch_obj is not None:
                        if (
                            "memoryNotes" not in ch_obj
                            or "memoryNotes" not in rj_obj
                            or type(ch_obj["memoryNotes"]) is not list
                            or type(rj_obj["memoryNotes"]) is not list
                            or ch_obj["memoryNotes"] != []
                            or rj_obj["memoryNotes"] != []
                        ):
                            errors.append("dpo_memory_notes_not_explicit_empty_symmetric_list")

    if spec["forbid_external_markers"]:
        if isinstance(msgs, list):
            for idx, m in enumerate(msgs):
                if isinstance(m, dict):
                    txt = m.get("content") if isinstance(m.get("content"), str) else ""
                    for pat_name, rx in _EXTERNAL_STRUCTURAL_LEAK_PATTERNS:
                        if rx.search(txt):
                            errors.append(f"forbidden_external_marker:{pat_name}@messages[{idx}]")
        if expect_dpo:
            rj_txt = record.get("rejected_response") if isinstance(record.get("rejected_response"), str) else ""
            for pat_name, rx in _EXTERNAL_STRUCTURAL_LEAK_PATTERNS:
                if rx.search(rj_txt):
                    errors.append(f"forbidden_external_marker:{pat_name}@rejected_response")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# P1-07: Shared Arm D Registry & Disjoint Arm E Independent Reproduction Verifier
# ---------------------------------------------------------------------------


def _parse_summary_trajectory_key(key: Any) -> tuple[str, str, str] | None:
    """Normalize tuple `(run, sc, sid)`, string `'run/sc/sid'`, or bare `'sid'` into canonical 3-tuple `(run, sc, sid)` (`P1-01`)."""
    if isinstance(key, tuple) and len(key) == 3 and all(isinstance(x, str) for x in key):
        r, sc, sid = key[0].strip(), key[1].strip(), key[2].strip()
        return (r, sc, sid) if sid else None
    if isinstance(key, str):
        s = key.strip()
        if not s:
            return None
        if "/" in s:
            parts = s.split("/")
            if len(parts) == 3:
                r, sc, sid = parts[0].strip(), parts[1].strip(), parts[2].strip()
                return (r, sc, sid) if sid else None
            return None
        return ("", "", s)
    return None


def _summary_val_matches_key_scope(raw_v: Any, ck: tuple[str, str, str]) -> bool:
    """Validate explicit `runId`/`scenarioId`/`sessionId` inside a summary dict against its canonical `(run, sc, sid)` key (`P1-01`)."""
    if not isinstance(raw_v, dict):
        return False
    k_run, k_sc, k_sid = ck
    for field_name, expected_val in (("runId", k_run), ("scenarioId", k_sc), ("sessionId", k_sid)):
        if field_name in raw_v:
            fv = raw_v[field_name]
            if not isinstance(fv, str) or not fv.strip():
                return False
            if not expected_val or fv.strip() != expected_val:
                return False
    return True


def _normalize_authoritative_summaries_map(
    summaries_map: dict[Any, Any] | None,
) -> tuple[dict[tuple[str, str, str], Any], set[tuple[str, str, str]]]:
    """Normalize ALL trajectory summary key representations with value-level scope validation & bidirectional conflict tainting (`P1-01`)."""
    normalized: dict[tuple[str, str, str], Any] = {}
    tainted: set[tuple[str, str, str]] = set()
    if not isinstance(summaries_map, dict):
        return normalized, tainted
    for raw_k, raw_v in summaries_map.items():
        ck = _parse_summary_trajectory_key(raw_k)
        if ck is None or ck in tainted:
            continue
        if not _summary_val_matches_key_scope(raw_v, ck):
            tainted.add(ck)
            normalized.pop(ck, None)
            continue
        if ck in normalized:
            if not _strict_typed_equal(normalized[ck], raw_v):
                tainted.add(ck)
                normalized.pop(ck, None)
        else:
            normalized[ck] = raw_v
    return normalized, tainted


def _resolve_authoritative_summary_for_trajectory(
    summaries_map: dict[Any, Any] | None,
    *,
    run_id: str,
    scenario_id: str,
    session_id: str,
    tainted_keys: set[tuple[str, str, str]] | None = None,
) -> Any:
    """Resolve authoritative quality summary strictly by canonicalized full trajectory key with conflict tainting (`P1-01`)."""
    sid = _strict_str_or_empty(session_id)
    if not isinstance(summaries_map, dict) or not sid:
        return None
    norm_map, local_tainted = _normalize_authoritative_summaries_map(summaries_map)
    norm_ext_tainted: set[tuple[str, str, str]] = set()
    for tk in tainted_keys or ():
        pk = _parse_summary_trajectory_key(tk)
        if pk is not None:
            norm_ext_tainted.add(pk)
    all_tainted = local_tainted | norm_ext_tainted
    target_key = (_strict_str_or_empty(run_id), _strict_str_or_empty(scenario_id), sid)
    if target_key in all_tainted:
        return None
    return norm_map.get(target_key)


def _build_strict_receipt_index_for_turns(
    turns: Sequence[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """Build 1-to-1 receipt index ONLY from turns carrying BOTH matching nested `dispatchReceipt.receiptId` AND top-level `dispatchReceiptId` (`P0-02-A`).

    Any receipt ID appearing on >1 turn OR appearing without a matching nested `dispatchReceipt` is tainted!
    """
    receipts_by_id: dict[str, dict[str, Any]] = {}
    tainted_rids: set[str] = set()
    for t in turns:
        if not isinstance(t, dict):
            continue
        top_rid = t.get("dispatchReceiptId")
        top_rid_clean = top_rid.strip() if isinstance(top_rid, str) and top_rid.strip() else ""
        rc = t.get("dispatchReceipt")
        nested_rid_clean = (
            rc["receiptId"].strip()
            if isinstance(rc, dict) and isinstance(rc.get("receiptId"), str) and rc["receiptId"].strip()
            else ""
        )
        if top_rid_clean and not nested_rid_clean:
            tainted_rids.add(top_rid_clean)
            receipts_by_id.pop(top_rid_clean, None)
            continue
        if nested_rid_clean and not top_rid_clean:
            tainted_rids.add(nested_rid_clean)
            receipts_by_id.pop(nested_rid_clean, None)
            continue
        if top_rid_clean and nested_rid_clean and top_rid_clean != nested_rid_clean:
            tainted_rids.add(top_rid_clean)
            tainted_rids.add(nested_rid_clean)
            receipts_by_id.pop(top_rid_clean, None)
            receipts_by_id.pop(nested_rid_clean, None)
            continue
        rid = nested_rid_clean
        if not rid:
            continue
        if rid in receipts_by_id or rid in tainted_rids:
            tainted_rids.add(rid)
            receipts_by_id.pop(rid, None)
        else:
            receipts_by_id[rid] = t
    return receipts_by_id, tainted_rids


def _collect_authoritative_probe_receipts_for_scope(
    raw_turns: Sequence[dict[str, Any]],
    *,
    session_id: str,
    timeline_key: str,
    hypothesis_id: str,
    duplicate_receipt_ids: set[str],
    duplicate_step_indices: set[int] = frozenset(),
    run_id: str | None = None,
    scenario_id: str | None = None,
) -> tuple[set[str], bool]:
    """Pass-1 RAW-TURN probe receipt collector BEFORE step dedup with ZERO string sentinels (`P0-02-A`).

    Returns `(valid_receipt_ids, probe_hypothesis_tainted)`:
    - Scans ALL raw turns in `(run_id, scenario_id, session_id, timeline_key)` BEFORE duplicate-step drops so colliding turns
      like `s11-A`/`s11-B` bound to `hypothesis_id` CANNOT silently vanish from the actual probe set!
    - Marks `probe_hypothesis_tainted = True` (boolean flag, NEVER a fake receipt ID sentinel!) whenever
      any dispatched/attempted probe turn bound to `hypothesis_id` collides on a duplicate step, lacks
      a valid exact integer step, has a duplicate receipt ID, or fails `_extract_actual_dispatched_action`.
    """
    valid_rids: set[str] = set()
    tainted = False
    for t in raw_turns:
        if not isinstance(t, dict):
            continue
        t_run_invalid = False
        if "runId" in t:
            rv_t = t["runId"]
            if not isinstance(rv_t, str) or not rv_t.strip():
                t_run_invalid = True
            elif rv_t.strip() != (run_id or ""):
                continue
        t_sc_invalid = False
        if "scenarioId" in t:
            sv_t = t["scenarioId"]
            if not isinstance(sv_t, str) or not sv_t.strip():
                t_sc_invalid = True
            elif sv_t.strip() != (scenario_id or ""):
                continue
        if _extract_strict_str_id(t, "probeHypothesisId") != hypothesis_id:
            continue
        has_dispatch_claim = (
            t.get("dispatched") is True
            or isinstance(t.get("dispatchReceipt"), dict)
            or _has_dispatch_receipt_id_claim(t)
        )
        if not has_dispatch_claim:
            continue
        t_sid = _canonical_session_id(t)
        t_tl = _canonical_timeline_key(t)
        if (t_sid is not None and t_sid != session_id) or (t_tl is not None and t_tl != timeline_key):
            continue
        if t_sid is None or t_tl is None or t_run_invalid or t_sc_invalid:
            tainted = True
            continue
        s_idx = t.get("stepIndex")
        if not _is_valid_safe_step_index(s_idx) or int(s_idx) in duplicate_step_indices:
            tainted = True
            continue
        act, rid, errs = _extract_actual_dispatched_action(t, duplicate_receipt_ids=duplicate_receipt_ids)
        if act is not None and not errs and rid:
            if rid in valid_rids:
                tainted = True
            else:
                valid_rids.add(rid)
        else:
            tainted = True
    return valid_rids, tainted


def _resolve_optional_event_scope_id(
    ev: dict[str, Any],
    field: str,
    fallback: str,
) -> tuple[bool, str]:
    """Validate optional event-level scope ID (`runId`/`scenarioId`) strictly against outer scope (`P0-02-A`, `P1-01`).

    - ONLY an omitted key inherits `fallback.strip()`.
    - Explicit `None`, non-string, or blank/whitespace-only string (`""` / `"   "`) FAILS closed!
    - When outer `fallback` is declared (non-empty) AND `ev[field]` is explicitly declared, they MUST match
      (`cleaned == fb`), blocking cross-run/cross-scenario switching away from outer raw turns & tables!
    """
    fb = _strict_str_or_empty(fallback)
    if field not in ev:
        return True, fb
    raw = ev[field]
    if not isinstance(raw, str):
        return False, ""
    cleaned = raw.strip()
    if not cleaned:
        return False, ""
    if fb and cleaned != fb:
        return False, ""
    return True, cleaned


def _resolve_arm_d_event_unified_scope(
    ev: dict[str, Any],
    outer_run_id: str,
    outer_sc_id: str,
) -> tuple[bool, str, str]:
    """Resolve ONE unified `(runId, scenarioId)` across outer args, Arm D event, `(proof, incident, hypothesis, turn)`, AND authoritative matching probe/incident turns in `ev["turns"]` BEFORE Pass 1 (`P0-02-A`, `P0-02-C`, `P1-02`).

    - Unconditionally inspects authoritative probe turn(s) at `hypothesis["probeStepIndex"]` AND incident anchor turn(s) at `incident["stepIndex"]`
      in `ev["turns"]` EVEN WHEN inline `ev["turn"]` is present, so inline turns can NEVER mask cross-run conflicts in `ev["turns"]`!
    - Rejects explicit `None`, non-string, blank `"   "`, or ANY conflict across all authoritative scope sources.
    """
    ok_r, ev_r = _resolve_optional_event_scope_id(ev, "runId", outer_run_id)
    ok_s, ev_s = _resolve_optional_event_scope_id(ev, "scenarioId", outer_sc_id)
    if not ok_r or not ok_s:
        return False, "", ""
    runs: set[str] = {ev_r} if ev_r else set()
    scs: set[str] = {ev_s} if ev_s else set()
    members: list[Any] = [ev.get("proof"), ev.get("incident"), ev.get("hypothesis"), ev.get("turn")]
    # Unconditionally inspect matching authoritative probe turn(s) & incident anchor turn(s) in `ev["turns"]` (`P0-02-A`, `P1-02`)!
    if isinstance(ev.get("turns"), list):
        ev_hyp = ev.get("hypothesis") if isinstance(ev.get("hypothesis"), dict) else None
        ev_inc = ev.get("incident") if isinstance(ev.get("incident"), dict) else None
        ev_trn = ev.get("turn") if isinstance(ev.get("turn"), dict) else None
        if ev_hyp is not None:
            p_st = ev_hyp.get("probeStepIndex")
            if _is_valid_safe_step_index(p_st):
                h_sid = _canonical_session_id(ev_hyp) or (_canonical_session_id(ev_trn) if ev_trn is not None else None)
                h_tl = _canonical_timeline_key(ev_hyp) or (_canonical_timeline_key(ev_trn) if ev_trn is not None else None)
                for t in ev["turns"]:
                    if (
                        isinstance(t, dict)
                        and _is_valid_safe_step_index(t.get("stepIndex"))
                        and int(t["stepIndex"]) == int(p_st)
                        and (h_sid is None or _canonical_session_id(t) == h_sid)
                        and (h_tl is None or _canonical_timeline_key(t) == h_tl)
                    ):
                        members.append(t)
        if ev_inc is not None:
            inc_st = ev_inc.get("stepIndex")
            if _is_valid_safe_step_index(inc_st):
                i_sid = _canonical_session_id(ev_inc)
                i_tl = _canonical_timeline_key(ev_inc)
                for t in ev["turns"]:
                    if (
                        isinstance(t, dict)
                        and _is_valid_safe_step_index(t.get("stepIndex"))
                        and int(t["stepIndex"]) == int(inc_st)
                        and (i_sid is None or _canonical_session_id(t) == i_sid)
                        and (i_tl is None or _canonical_timeline_key(t) == i_tl)
                    ):
                        members.append(t)
    for rec in members:
        if not isinstance(rec, dict):
            continue
        if "runId" in rec:
            rv = rec["runId"]
            if not isinstance(rv, str) or not rv.strip():
                return False, "", ""
            runs.add(rv.strip())
        if "scenarioId" in rec:
            sv = rec["scenarioId"]
            if not isinstance(sv, str) or not sv.strip():
                return False, "", ""
            scs.add(sv.strip())
    if len(runs) > 1 or len(scs) > 1:
        return False, "", ""
    return True, (next(iter(runs)) if runs else ""), (next(iter(scs)) if scs else "")


def _split_canonical_timeline_key(tl_key: str) -> tuple[str | None, int | None]:
    if not isinstance(tl_key, str) or "@ep" not in tl_key:
        return None, None
    tl_id_part, _, ep_part = tl_key.rpartition("@ep")
    ep_int = _parse_safe_nonneg_int_str(ep_part.strip(), require_canonical=True)
    return (tl_id_part if tl_id_part else None), ep_int


def _scope4_matches_table_scopes(
    scope4: tuple[str, str, str, str],
    table_scopes: set[tuple[str, str, str, str]],
    malformed_patterns: Sequence[tuple[str | None, str | None, str | None, str | None, int | None]]
    | set[tuple[str | None, str | None, str | None, str | None, int | None]] = (),
    global_flag: bool = False,
) -> bool:
    """Return True iff `scope4 = (run, scenario, session, timelineKey)` matches an exact table scope OR a 5-dimension malformed pattern `(run, sc, sid, tl_id, tl_ep)` (`P0-02-C`)."""
    if global_flag or scope4 in table_scopes:
        return True
    r, s, sid, tl_key = scope4
    tl_id, tl_ep = _split_canonical_timeline_key(tl_key)
    for pat in malformed_patterns:
        pr, ps, psid, ptl_id, ptl_ep = pat
        if (
            (pr is None or pr == r)
            and (ps is None or ps == s)
            and (psid is None or psid == sid)
            and (ptl_id is None or ptl_id == tl_id)
            and (ptl_ep is None or ptl_ep == tl_ep)
        ):
            return True
    return False


def _register_outcome_table_record_scopes(
    records: Sequence[Any],
    *,
    run_id: str,
    scenario_id: str,
    table_scopes: set[tuple[str, str, str, str]],
    malformed_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]],
    id_field: str | None = None,
    alt_id_field: str | None = None,
    raw_cks: set[tuple[str, str, str, str, str]] | None = None,
    partial_taints: list[tuple[tuple[str | None, str | None, str | None, str | None, int | None], str]] | None = None,
) -> None:
    """Shared per-record 5-dimension scope classifier for BOTH outer AND event-level milestone/recovery tables (`P0-02-C`)."""
    for rec in records:
        if not isinstance(rec, dict):
            malformed_patterns.add((run_id or None, scenario_id or None, None, None, None))
            continue
        run_invalid = False
        if "runId" in rec:
            r_run_raw = rec["runId"]
            if not isinstance(r_run_raw, str) or not r_run_raw.strip():
                run_invalid = True
            elif run_id and r_run_raw.strip() != run_id:
                continue
        sc_invalid = False
        if "scenarioId" in rec:
            r_sc_raw = rec["scenarioId"]
            if not isinstance(r_sc_raw, str) or not r_sc_raw.strip():
                sc_invalid = True
            elif scenario_id and r_sc_raw.strip() != scenario_id:
                continue
        eff_r = rec["runId"].strip() if ("runId" in rec and not run_invalid) else run_id
        eff_s = rec["scenarioId"].strip() if ("scenarioId" in rec and not sc_invalid) else scenario_id
        r_sid = _canonical_session_id(rec)
        r_tl = _canonical_timeline_key(rec)
        if not run_invalid and not sc_invalid and r_sid is not None and r_tl is not None:
            table_scopes.add((eff_r, eff_s, r_sid, r_tl))
            if raw_cks is not None and id_field is not None:
                if alt_id_field:
                    _, rec_all_ids, _ = _extract_strict_str_ids_all(rec, id_field, alt_id_field)
                else:
                    r_one = _extract_strict_str_id(rec, id_field)
                    rec_all_ids = [r_one] if r_one else []
                for rec_id in rec_all_ids:
                    raw_cks.add(
                        _composite_key(
                            run_id=eff_r,
                            scenario_id=eff_s,
                            session_id=r_sid,
                            timeline_key=r_tl,
                            record_id=rec_id,
                        )
                    )
        else:
            # Pin malformed pattern to known non-empty parent `(run_id, scenario_id)` floor so invalid child
            # `rec["runId"] = None` inside `ev["runId"] = "r_OTHER"` stays bounded to `"r_OTHER"` and NEVER
            # wildcards `None` into unrelated runs (`P0-02-C`)!
            pat_run = (run_id or None) if run_invalid else (eff_r or None)
            pat_sc = (scenario_id or None) if sc_invalid else (eff_s or None)
            r_tl_id = _extract_strict_str_id(rec, "timelineId") or None
            r_tl_ep = (
                rec["timelineEpoch"]
                if ("timelineEpoch" in rec and _is_valid_safe_step_index(rec["timelineEpoch"]))
                else None
            )
            bad_pat = (pat_run, pat_sc, r_sid, r_tl_id, r_tl_ep)
            malformed_patterns.add(bad_pat)
            # P0-A-2: Emit `(partial_pattern, rid)` for ALL valid declared IDs on incomplete-scope table records
            # so downstream partial-taint expansion taints & bans those IDs strictly on matching scopes!
            if partial_taints is not None and id_field is not None:
                if alt_id_field:
                    _, rec_all_ids, _ = _extract_strict_str_ids_all(rec, id_field, alt_id_field)
                else:
                    r_one = _extract_strict_str_id(rec, id_field)
                    rec_all_ids = [r_one] if r_one else []
                for rec_id in rec_all_ids:
                    partial_taints.append((bad_pat, rec_id))


def _build_verified_arm_d_registry(
    arm_d_events: Sequence[dict[str, Any]],
    *,
    allowed_epistemic_capabilities: Sequence[str] | set[str] = DEFAULT_ALLOWED_EPISTEMIC_CAPABILITIES,
    arm_d_summaries_by_session: dict[Any, dict[str, Any]] | None = None,
    tainted_summary_keys: set[tuple[str, str, str]] | None = None,
    recovery_events_by_ck: dict[tuple[str, str, str, str, str], dict[str, Any]] | None = None,
    milestones_by_ck: dict[tuple[str, str, str, str, str], dict[str, Any]] | None = None,
    tainted_recovery_cks: set[tuple[str, str, str, str, str]] | None = None,
    tainted_milestone_cks: set[tuple[str, str, str, str, str]] | None = None,
    tainted_proof_cks: set[tuple[str, str, str, str, str]] | None = None,
    tainted_hypothesis_cks: set[tuple[str, str, str, str, str]] | None = None,
    outer_inline_milestones: dict[tuple[str, str, str, str, str], tuple[str, str, dict[str, Any] | None]] | None = None,
    outer_inline_recoveries: dict[tuple[str, str, str, str, str], tuple[str, str, dict[str, Any] | None]] | None = None,
    outer_raw_proof_to_hyps: dict[tuple[str, str, str, str, str], set[tuple[str, str, str, str, str]]] | None = None,
    outer_raw_hyp_to_proofs: dict[tuple[str, str, str, str, str], set[tuple[str, str, str, str, str]]] | None = None,
    outer_raw_proofs_by_pck: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] | None = None,
    outer_milestone_table_scopes: set[tuple[str, str, str, str]] | None = None,
    outer_recovery_table_scopes: set[tuple[str, str, str, str]] | None = None,
    outer_milestone_malformed_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] | None = None,
    outer_recovery_malformed_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] | None = None,
    outer_milestone_table_global: bool = False,
    outer_recovery_table_global: bool = False,
    raw_outer_milestone_cks: set[tuple[str, str, str, str, str]] | None = None,
    raw_outer_recovery_cks: set[tuple[str, str, str, str, str]] | None = None,
    outer_raw_turns_by_scope4: dict[tuple[str, str, str, str], list[dict[str, Any]]] | None = None,
    outer_unscoped_raw_turns: Sequence[dict[str, Any]] | None = None,
    outer_dup_steps_by_scope4: dict[tuple[str, str, str, str], set[int]] | None = None,
    outer_duplicate_receipt_ids: set[str] | None = None,
    raw_turn_receipt_ids_by_scope4: dict[tuple[str, str, str, str], set[str]] | None = None,
    raw_turn_milestone_ids_by_scope4: dict[tuple[str, str, str, str], set[str]] | None = None,
    raw_turn_recovery_ids_by_scope4: dict[tuple[str, str, str, str], set[str]] | None = None,
    outer_milestone_partial_taints: Sequence[tuple[tuple[str | None, str | None, str | None, str | None, int | None], str]] | None = None,
    outer_recovery_partial_taints: Sequence[tuple[tuple[str | None, str | None, str | None, str | None, int | None], str]] | None = None,
    run_id: Any = _OMITTED,
    scenario_id: Any = _OMITTED,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Unified Arm D eligibility registry shared identically by `evaluate_detachment_reproduction` and Stream C SFT (`P0-01-D`, `P0-02-A/C`, `P1-01`, `P1-03`, `P1-07`).

    - Preserves `_OMITTED` vs explicit invalid `run_id`/`scenario_id` (`None`, `""`, `"   "`, non-str) and fails closed BEFORE indexing (`P0-02-A`)!
    - Pass 1 filters out-of-scope events BEFORE `eventId` counting and parses BOTH outer & event-level outcome tables with unified 5-dim scope matching (`P0-02-C`)!
    - Checks explicit Arm D `(proofId, hypothesisId)` against pre-dedup raw outer bidirectional proof<->hypothesis maps AND
      reconciles explicit Arm D probe receipts/steps against pre-dedup raw outer turns!
    - Preserves pre-dedup raw trajectory turn & outcome IDs for Arm D vs Arm E disjointness!
    """
    ok_r_arg, norm_run_arg = _validate_optional_scope_arg(run_id)
    ok_s_arg, norm_sc_arg = _validate_optional_scope_arg(scenario_id)
    if not ok_r_arg or not ok_s_arg:
        bad_reasons = [
            {"eventId": _extract_strict_str_id(ev, "eventId") or f"idx_{i}", "reasons": ["invalid_caller_run_or_scenario_id"]}
            for i, ev in enumerate(arm_d_events)
            if isinstance(ev, dict)
        ]
        if not bad_reasons:
            bad_reasons = [{"eventId": "caller_scope", "reasons": ["invalid_caller_run_or_scenario_id"]}]
        return {}, bad_reasons
    outer_run_str = "" if norm_run_arg is _OMITTED else norm_run_arg
    outer_sc_str = "" if norm_sc_arg is _OMITTED else norm_sc_arg
    id_counts: Counter[str] = Counter()
    pid_counts: Counter[tuple[str, str, str, str, str]] = Counter()
    hid_counts: Counter[tuple[str, str, str, str, str]] = Counter()

    # Pass-1 unified merge across outer tables + outer inline/ID-only outcomes + ALL event-level tables + ALL Arm D inline/ID-only outcomes (`P0-02-C`)!
    has_ms_table_for_scope: set[tuple[str, str, str, str]] = set(outer_milestone_table_scopes or ())
    has_rec_table_for_scope: set[tuple[str, str, str, str]] = set(outer_recovery_table_scopes or ())
    eff_ms_malformed_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] = set(
        outer_milestone_malformed_patterns or ()
    )
    eff_rec_malformed_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] = set(
        outer_recovery_malformed_patterns or ()
    )
    def _normalize_arm_d_ck5(raw_ck: Any) -> tuple[str, str, str, str, str] | None:
        if not (isinstance(raw_ck, tuple) and len(raw_ck) == 5 and all(type(x) is str for x in raw_ck)):
            return None
        r_raw, s_raw, sid_raw, tl_raw, rid_raw = raw_ck
        if r_raw == "":
            r_norm = ""
        else:
            r_norm = r_raw.strip()
            if not r_norm:
                return None
        if s_raw == "":
            s_norm = ""
        else:
            s_norm = s_raw.strip()
            if not s_norm:
                return None
        sid_norm = sid_raw.strip()
        if not sid_norm:
            return None
        tl_clean = tl_raw.strip()
        if not tl_clean or "@ep" not in tl_clean:
            return None
        tl_id_raw, _, ep_raw = tl_clean.rpartition("@ep")
        tl_id_c = tl_id_raw.strip()
        ep_c = ep_raw.strip()
        ep_int = _parse_safe_nonneg_int_str(ep_c, require_canonical=True)
        if not tl_id_c or ep_int is None:
            return None
        rid_norm = rid_raw.strip()
        if not rid_norm:
            return None
        return (r_norm, s_norm, sid_norm, f"{tl_id_c}@ep{ep_int}", rid_norm)

    def _malformed_pattern_from_ck5(
        raw_ck: Any,
    ) -> tuple[str | None, str | None, str | None, str | None, int | None]:
        if not (isinstance(raw_ck, tuple) and len(raw_ck) >= 4):
            return (None, None, None, None, None)
        r_raw, s_raw, sid_raw, tl_raw = raw_ck[0], raw_ck[1], raw_ck[2], raw_ck[3]
        pat_r = "" if r_raw == "" else (r_raw.strip() if type(r_raw) is str and r_raw.strip() else None)
        pat_s = "" if s_raw == "" else (s_raw.strip() if type(s_raw) is str and s_raw.strip() else None)
        pat_sid = sid_raw.strip() if type(sid_raw) is str and sid_raw.strip() else None
        pat_tl_id: str | None = None
        pat_tl_ep: int | None = None
        if type(tl_raw) is str and tl_raw.strip():
            tl_c = tl_raw.strip()
            if "@ep" in tl_c:
                tl_id_p, _, ep_p = tl_c.rpartition("@ep")
                pat_tl_id = tl_id_p.strip() or None
                pat_tl_ep = _parse_safe_nonneg_int_str(ep_p.strip(), require_canonical=True)
            else:
                pat_tl_id = tl_c
        return (pat_r, pat_s, pat_sid, pat_tl_id, pat_tl_ep)

    eff_outer_ms_global = bool(outer_milestone_table_global)
    eff_outer_rec_global = bool(outer_recovery_table_global)
    merged_ms_by_ck: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    merged_rec_by_ck: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    eff_tainted_ms_cks: set[tuple[str, str, str, str, str]] = {
        nck for ck in (tainted_milestone_cks or ()) if (nck := _normalize_arm_d_ck5(ck)) is not None
    }
    eff_tainted_rec_cks: set[tuple[str, str, str, str, str]] = {
        nck for ck in (tainted_recovery_cks or ()) if (nck := _normalize_arm_d_ck5(ck)) is not None
    }
    raw_all_arm_d_ms_cks: set[tuple[str, str, str, str, str]] = (
        {nck for ck in (raw_outer_milestone_cks or ()) if (nck := _normalize_arm_d_ck5(ck)) is not None}
        | set(eff_tainted_ms_cks)
    )
    raw_all_arm_d_rec_cks: set[tuple[str, str, str, str, str]] = (
        {nck for ck in (raw_outer_recovery_cks or ()) if (nck := _normalize_arm_d_ck5(ck)) is not None}
        | set(eff_tainted_rec_cks)
    )
    inline_ms_partial_taints: list[tuple[tuple[str | None, str | None, str | None, str | None, int | None], str]] = list(
        outer_milestone_partial_taints or ()
    )
    inline_rec_partial_taints: list[tuple[tuple[str | None, str | None, str | None, str | None, int | None], str]] = list(
        outer_recovery_partial_taints or ()
    )

    # Validate & normalize caller-supplied prebuilt `milestones_by_ck` & `recovery_events_by_ck` (`P0-A` A-1 & `P2-NEW-05`):
    # - Rejects malformed keys (e.g. 4-tuples, non-str dims) safely with ZERO `IndexError`!
    # - Normalizes whitespace composite keys identically to Arm E (`F7113-7141`), verifies internal scope & dual IDs,
    #   and bidirectionally taints normalized-key collisions instead of overwriting!
    for (
        src_map,
        dst_map,
        tainted_set,
        raw_cks_set,
        table_scopes_set,
        malformed_pats_set,
        partial_taints_list,
        outer_scopes_arg,
        outer_malf_arg,
        is_ms_kind,
        id_k,
        alt_id_k,
    ) in (
        (
            milestones_by_ck,
            merged_ms_by_ck,
            eff_tainted_ms_cks,
            raw_all_arm_d_ms_cks,
            has_ms_table_for_scope,
            eff_ms_malformed_patterns,
            inline_ms_partial_taints,
            outer_milestone_table_scopes,
            outer_milestone_malformed_patterns,
            True,
            "milestoneId",
            None,
        ),
        (
            recovery_events_by_ck,
            merged_rec_by_ck,
            eff_tainted_rec_cks,
            raw_all_arm_d_rec_cks,
            has_rec_table_for_scope,
            eff_rec_malformed_patterns,
            inline_rec_partial_taints,
            outer_recovery_table_scopes,
            outer_recovery_malformed_patterns,
            False,
            "recoveryEventId",
            "eventId",
        ),
    ):
        if src_map is None:
            continue
        if not isinstance(src_map, dict):
            malformed_pats_set.add((None, None, None, None, None))
            continue
        if outer_scopes_arg is None and outer_malf_arg is None and len(src_map) == 0:
            if is_ms_kind:
                eff_outer_ms_global = True
            else:
                eff_outer_rec_global = True
            continue
        seen_norm_cks: set[tuple[str, str, str, str, str]] = set()
        for raw_ck, rec_v in src_map.items():
            norm_ck = _normalize_arm_d_ck5(raw_ck)
            if norm_ck is None:
                bad_pat = _malformed_pattern_from_ck5(raw_ck)
                malformed_pats_set.add(bad_pat)
                key_rid_opt = (
                    raw_ck[4].strip()
                    if (isinstance(raw_ck, tuple) and len(raw_ck) == 5 and type(raw_ck[4]) is str and raw_ck[4].strip())
                    else ""
                )
                rec_all_ids: list[str] = []
                if isinstance(rec_v, dict):
                    if alt_id_k:
                        _, rec_all_ids, _ = _extract_strict_str_ids_all(rec_v, id_k, alt_id_k)
                    else:
                        r_one = _extract_strict_str_id(rec_v, id_k)
                        rec_all_ids = [r_one] if r_one else []
                all_bad_ids: list[str] = []
                for cand_id in ([key_rid_opt] if key_rid_opt else []) + rec_all_ids:
                    if cand_id and cand_id not in all_bad_ids:
                        all_bad_ids.append(cand_id)
                for iid in all_bad_ids:
                    partial_taints_list.append((bad_pat, iid))
                if isinstance(rec_v, dict):
                    # Construct record-side scope strictly preserving normalized empty-string `""` distinct from `None` (`P0-A` A-1)!
                    if "runId" in rec_v:
                        rv_run_pat: str | None = (
                            rec_v["runId"].strip()
                            if (type(rec_v["runId"]) is str and rec_v["runId"].strip())
                            else bad_pat[0]
                        )
                    else:
                        rv_run_pat = bad_pat[0]
                    if "scenarioId" in rec_v:
                        rv_sc_pat: str | None = (
                            rec_v["scenarioId"].strip()
                            if (type(rec_v["scenarioId"]) is str and rec_v["scenarioId"].strip())
                            else bad_pat[1]
                        )
                    else:
                        rv_sc_pat = bad_pat[1]
                    rv_sid = _canonical_session_id(rec_v) if "sessionId" in rec_v else bad_pat[2]
                    if "timelineId" in rec_v:
                        rv_tl_id: str | None = _extract_strict_str_id(rec_v, "timelineId") or None
                    else:
                        rv_tl_id = bad_pat[3]
                    if "timelineEpoch" in rec_v:
                        rv_tl_ep: int | None = (
                            int(rec_v["timelineEpoch"])
                            if _is_valid_safe_step_index(rec_v["timelineEpoch"])
                            else None
                        )
                    else:
                        # Do NOT inherit an unrelated key-side epoch when `rec_v` overrides `timelineId` without `timelineEpoch`!
                        rv_tl_ep = None if ("timelineId" in rec_v and rv_tl_id != bad_pat[3]) else bad_pat[4]
                    rv_pat = (rv_run_pat, rv_sc_pat, rv_sid, rv_tl_id, rv_tl_ep)
                    if rv_pat != bad_pat:
                        malformed_pats_set.add(rv_pat)
                        for iid in all_bad_ids:
                            partial_taints_list.append((rv_pat, iid))
                    rv_tl_full = f"{rv_tl_id}@ep{rv_tl_ep}" if (rv_tl_id is not None and rv_tl_ep is not None) else None
                    if rv_run_pat is not None and rv_sc_pat is not None and rv_sid is not None and rv_tl_full is not None:
                        for iid in all_bad_ids:
                            bad_rv_ck = (rv_run_pat, rv_sc_pat, rv_sid, rv_tl_full, iid)
                            tainted_set.add(bad_rv_ck)
                            raw_cks_set.add(bad_rv_ck)
                            dst_map.pop(bad_rv_ck, None)
                continue
            r_n, s_n, sid_n, tl_n, rid_n = norm_ck
            if outer_scopes_arg is None and outer_malf_arg is None:
                table_scopes_set.add((r_n, s_n, sid_n, tl_n))
            raw_cks_set.add(norm_ck)
            if not isinstance(rec_v, dict):
                tainted_set.add(norm_ck)
                dst_map.pop(norm_ck, None)
                continue
            if alt_id_k:
                inner_id, inner_all_ids, inner_conf = _extract_strict_str_ids_all(rec_v, id_k, alt_id_k)
            else:
                inner_id = _extract_strict_str_id(rec_v, id_k)
                inner_all_ids = [inner_id] if inner_id else []
                inner_conf = False
            for iid in inner_all_ids:
                raw_cks_set.add((r_n, s_n, sid_n, tl_n, iid))
            rec_sid = _canonical_session_id(rec_v) if "sessionId" in rec_v else sid_n
            rec_tl = _canonical_timeline_key(rec_v) if ("timelineId" in rec_v or "timelineEpoch" in rec_v) else tl_n
            rec_run_bad = "runId" in rec_v and (
                type(rec_v["runId"]) is not str
                or not rec_v["runId"].strip()
                or rec_v["runId"].strip() != r_n
            )
            rec_sc_bad = "scenarioId" in rec_v and (
                type(rec_v["scenarioId"]) is not str
                or not rec_v["scenarioId"].strip()
                or rec_v["scenarioId"].strip() != s_n
            )
            scope_mismatch = rec_run_bad or rec_sc_bad or (rec_sid is None) or (rec_sid != sid_n) or (rec_tl is None) or (rec_tl != tl_n)
            id_mismatch = inner_conf or (bool(inner_all_ids) and inner_id != rid_n)
            if scope_mismatch or id_mismatch:
                tainted_set.add(norm_ck)
                dst_map.pop(norm_ck, None)
                rv_r_pat = (
                    rec_v["runId"].strip()
                    if ("runId" in rec_v and type(rec_v["runId"]) is str and rec_v["runId"].strip())
                    else r_n
                )
                rv_s_pat = (
                    rec_v["scenarioId"].strip()
                    if ("scenarioId" in rec_v and type(rec_v["scenarioId"]) is str and rec_v["scenarioId"].strip())
                    else s_n
                )
                rec_tl_id_v = _extract_strict_str_id(rec_v, "timelineId") or None
                rec_tl_ep_v = (
                    int(rec_v["timelineEpoch"])
                    if ("timelineEpoch" in rec_v and _is_valid_safe_step_index(rec_v["timelineEpoch"]))
                    else None
                )
                all_mismatch_ids: list[str] = [rid_n]
                for iid in inner_all_ids:
                    if iid and iid not in all_mismatch_ids:
                        all_mismatch_ids.append(iid)
                for iid in all_mismatch_ids:
                    bad_ck = (r_n, s_n, sid_n, tl_n, iid)
                    raw_cks_set.add(bad_ck)
                    tainted_set.add(bad_ck)
                    dst_map.pop(bad_ck, None)
                    if rec_sid is not None and rec_tl is not None:
                        bad_rec_ck = (rv_r_pat, rv_s_pat, rec_sid, rec_tl, iid)
                        raw_cks_set.add(bad_rec_ck)
                        tainted_set.add(bad_rec_ck)
                        dst_map.pop(bad_rec_ck, None)
                    elif rec_sid is not None or rec_tl_id_v is not None or rec_tl_ep_v is not None:
                        # Strictly preserve normalized empty-string `""` distinct from `None` (`P0-A` A-1)!
                        partial_taints_list.append(
                            ((rv_r_pat, rv_s_pat, rec_sid, rec_tl_id_v, rec_tl_ep_v), iid)
                        )
            elif norm_ck in seen_norm_cks:
                # Two distinct raw keys normalized to the same canonical 5-tuple -> bidirectional taint (never overwrite!)!
                tainted_set.add(norm_ck)
                dst_map.pop(norm_ck, None)
            else:
                seen_norm_cks.add(norm_ck)
                if norm_ck not in tainted_set:
                    dst_map[norm_ck] = rec_v

    if isinstance(outer_inline_milestones, dict):
        for ck_o in outer_inline_milestones.keys():
            nck_o = _normalize_arm_d_ck5(ck_o)
            if nck_o is not None:
                raw_all_arm_d_ms_cks.add(nck_o)
    if isinstance(outer_inline_recoveries, dict):
        for ck_o, (_op, _oh, o_rec) in outer_inline_recoveries.items():
            nck_o = _normalize_arm_d_ck5(ck_o)
            if nck_o is None:
                continue
            raw_all_arm_d_rec_cks.add(nck_o)
            if isinstance(o_rec, dict):
                _, o_all_ids, o_conf = _extract_strict_str_ids_all(o_rec, "recoveryEventId", "eventId")
                for oid in o_all_ids:
                    ck_o_id = (nck_o[0], nck_o[1], nck_o[2], nck_o[3], oid)
                    raw_all_arm_d_rec_cks.add(ck_o_id)
                    if o_conf:
                        eff_tainted_rec_cks.add(ck_o_id)
                        merged_rec_by_ck.pop(ck_o_id, None)

    arm_d_observed_scopes4: set[tuple[str, str, str, str]] = set(has_ms_table_for_scope) | set(has_rec_table_for_scope)
    if isinstance(outer_raw_turns_by_scope4, dict):
        arm_d_observed_scopes4 |= set(outer_raw_turns_by_scope4.keys())

    # Map `ck -> (ev_owner, proofId, hypothesisId, inline_dict_or_None)` covering BOTH inline dicts AND ID-only refs (`P0-02-C`)!
    inline_ms_seen: dict[tuple[str, str, str, str, str], tuple[str, str, str, dict[str, Any] | None]] = {}
    inline_rec_seen: dict[tuple[str, str, str, str, str], tuple[str, str, str, dict[str, Any] | None]] = {}
    cross_source_bad_pids: set[tuple[str, str, str, str, str]] = set()
    cross_source_bad_hids: set[tuple[str, str, str, str, str]] = set()

    for ev_i, ev in enumerate(arm_d_events):
        if not isinstance(ev, dict):
            continue
        # Validate event unified scope BEFORE `id_counts` so out-of-run conflicting events NEVER poison current run's `eventId` (`P0-02-A`)!
        ok_ev_scope, ev_r, ev_s = _resolve_arm_d_event_unified_scope(ev, outer_run_str, outer_sc_str)
        if not ok_ev_scope:
            continue
        eid = _extract_strict_str_id(ev, "eventId")
        if eid:
            id_counts[eid] += 1
        ev_inc = ev.get("incident") if isinstance(ev.get("incident"), dict) else None
        ev_inc_sid = _canonical_session_id(ev_inc) if ev_inc is not None else None
        ev_inc_tl = _canonical_timeline_key(ev_inc) if ev_inc is not None else None
        if ev_inc_sid is not None and ev_inc_tl is not None:
            arm_d_observed_scopes4.add((ev_r, ev_s, ev_inc_sid, ev_inc_tl))
        for raw_ev_t in (
            ([ev["turn"]] if isinstance(ev.get("turn"), dict) else [])
            + (ev["turns"] if isinstance(ev.get("turns"), list) else [])
        ):
            if isinstance(raw_ev_t, dict):
                et_sid = _canonical_session_id(raw_ev_t)
                et_tl = _canonical_timeline_key(raw_ev_t)
                if et_sid is not None and et_tl is not None:
                    arm_d_observed_scopes4.add((ev_r, ev_s, et_sid, et_tl))

        # Pass-1 event-level milestone & recovery table merge BEFORE eligibility filtering using shared per-record 5-dim scope classifier (`P0-02-C`, `P1-07`)!
        # Empty list `[]` is handled identically to outer empty list `milestones=[]` (registers 0 scopes; never forces empty authoritative table mode!).
        if isinstance(ev.get("milestones"), list) and ev["milestones"]:
            _register_outcome_table_record_scopes(
                ev["milestones"],
                run_id=ev_r,
                scenario_id=ev_s,
                table_scopes=has_ms_table_for_scope,
                malformed_patterns=eff_ms_malformed_patterns,
                id_field="milestoneId",
                raw_cks=raw_all_arm_d_ms_cks,
                partial_taints=inline_ms_partial_taints,
            )
            loc_ms, loc_ms_dups, _ = _index_unique_composite(
                ev["milestones"], id_field="milestoneId", run_id=ev_r, scenario_id=ev_s
            )
            eff_tainted_ms_cks |= loc_ms_dups
            raw_all_arm_d_ms_cks |= loc_ms_dups | set(loc_ms.keys())
            for ck, m_rec in loc_ms.items():
                if ck in eff_tainted_ms_cks:
                    merged_ms_by_ck.pop(ck, None)
                elif ck in merged_ms_by_ck:
                    if not _strict_typed_equal(merged_ms_by_ck[ck], m_rec):
                        eff_tainted_ms_cks.add(ck)
                        merged_ms_by_ck.pop(ck, None)
                else:
                    merged_ms_by_ck[ck] = m_rec

        if isinstance(ev.get("recoveryEvents"), list) and ev["recoveryEvents"]:
            _register_outcome_table_record_scopes(
                ev["recoveryEvents"],
                run_id=ev_r,
                scenario_id=ev_s,
                table_scopes=has_rec_table_for_scope,
                malformed_patterns=eff_rec_malformed_patterns,
                id_field="recoveryEventId",
                alt_id_field="eventId",
                raw_cks=raw_all_arm_d_rec_cks,
                partial_taints=inline_rec_partial_taints,
            )
            loc_rec, loc_rec_dups, _ = _index_unique_composite(
                ev["recoveryEvents"],
                id_field="recoveryEventId",
                alt_id_field="eventId",
                run_id=ev_r,
                scenario_id=ev_s,
            )
            eff_tainted_rec_cks |= loc_rec_dups
            raw_all_arm_d_rec_cks |= loc_rec_dups | set(loc_rec.keys())
            for ck, r_rec in loc_rec.items():
                if ck in eff_tainted_rec_cks:
                    merged_rec_by_ck.pop(ck, None)
                elif ck in merged_rec_by_ck:
                    if not _strict_typed_equal(merged_rec_by_ck[ck], r_rec):
                        eff_tainted_rec_cks.add(ck)
                        merged_rec_by_ck.pop(ck, None)
                else:
                    merged_rec_by_ck[ck] = r_rec

        pr = ev.get("proof")
        if isinstance(pr, dict):
            p_sid = _canonical_session_id(pr)
            p_tl = _canonical_timeline_key(pr)
            p_pid = _extract_strict_str_id(pr, "proofId")
            p_hid = _extract_strict_str_id(pr, "hypothesisId")
            if p_sid is not None and p_tl is not None:
                arm_d_observed_scopes4.add((ev_r, ev_s, p_sid, p_tl))
                p_ck = _composite_key(run_id=ev_r, scenario_id=ev_s, session_id=p_sid, timeline_key=p_tl, record_id=p_pid) if p_pid else None
                h_ck = _composite_key(run_id=ev_r, scenario_id=ev_s, session_id=p_sid, timeline_key=p_tl, record_id=p_hid) if p_hid else None
                if p_ck is not None:
                    pid_counts[p_ck] += 1
                    if isinstance(outer_raw_proof_to_hyps, dict) and p_ck in outer_raw_proof_to_hyps:
                        if h_ck is None or outer_raw_proof_to_hyps[p_ck] != {h_ck}:
                            cross_source_bad_pids.add(p_ck)
                if h_ck is not None:
                    hid_counts[h_ck] += 1
                    if isinstance(outer_raw_hyp_to_proofs, dict) and h_ck in outer_raw_hyp_to_proofs:
                        if p_ck is None or outer_raw_hyp_to_proofs[h_ck] != {p_ck}:
                            cross_source_bad_hids.add(h_ck)
            ev_owner = eid or f"idx_{ev_i}"
            # Record proof ownership for BOTH inline outcome dicts (incl. `verifiedRecovery` alias) AND ID-only references
            # using dimension-by-dimension inline timeline inheritance (`P0-A`, `P0-02-C`)!
            for inline_fields, ref_field, id_field, alt_id_field, seen_map, dup_set, idx_map, raw_cks, partial_taint_list in (
                (("verifiedMilestone",), "verifiedMilestoneId", "milestoneId", None, inline_ms_seen, eff_tainted_ms_cks, merged_ms_by_ck, raw_all_arm_d_ms_cks, inline_ms_partial_taints),
                (("recoveryEvent", "verifiedRecovery"), "recoveryEventId", "recoveryEventId", "eventId", inline_rec_seen, eff_tainted_rec_cks, merged_rec_by_ck, raw_all_arm_d_rec_cks, inline_rec_partial_taints),
            ):
                ref_rid = _extract_strict_str_id(pr, ref_field)
                present_inlines: list[dict[str, Any] | None] = [
                    pr[fld] for fld in inline_fields if isinstance(pr.get(fld), dict)
                ]
                has_malformed_inline_alias = any(
                    fld in pr and pr[fld] is not None and not isinstance(pr[fld], dict)
                    for fld in inline_fields
                )
                if not present_inlines:
                    present_inlines = [None]
                # Pre-collect ALL valid IDs & type-strict cross-alias consistency BEFORE per-alias loop (`P0-A` A-3)!
                alias_dicts = [x for x in present_inlines if x is not None]
                alias_infos: list[tuple[dict[str, Any] | None, str, list[str], bool]] = []
                all_proof_rids: set[str] = {ref_rid} if ref_rid else set()
                any_local_id_conflict = has_malformed_inline_alias
                for inl in present_inlines:
                    if inl is not None:
                        if alt_id_field:
                            inl_rid, inl_all_rids, inl_id_conflict = _extract_strict_str_ids_all(inl, id_field, alt_id_field)
                        else:
                            inl_rid = _extract_strict_str_id(inl, id_field)
                            inl_all_rids = [inl_rid] if inl_rid else []
                            inl_id_conflict = False
                    else:
                        inl_rid, inl_all_rids, inl_id_conflict = "", [], False
                    all_proof_rids.update(inl_all_rids)
                    outer_vs_inl_id_conflict = bool(ref_rid) and bool(inl_all_rids) and any(r != ref_rid for r in inl_all_rids)
                    if inl_id_conflict or outer_vs_inl_id_conflict:
                        any_local_id_conflict = True
                    alias_infos.append((inl, inl_rid, inl_all_rids, inl_id_conflict))
                cross_alias_conflict = (
                    any_local_id_conflict
                    or len(all_proof_rids) > 1
                    or (len(alias_dicts) > 1 and any(not _strict_typed_equal(alias_dicts[0], other_a) for other_a in alias_dicts[1:]))
                )
                resolved_aliases: list[
                    tuple[
                        dict[str, Any] | None,
                        str,
                        list[str],
                        bool,
                        set[tuple[str, str]],
                        bool,
                        list[tuple[str | None, str | None, str | None, str | None, int | None]],
                    ]
                ] = []
                any_alias_scope_conflict = False
                for inl, inl_rid, inl_all_rids, inl_id_conflict in alias_infos:
                    t_scopes, sc_conf, p_pats = _resolve_inline_outcome_scope_dim_by_dim(
                        pr,
                        inl,
                        expected_run_id=ev_r,
                        expected_scenario_id=ev_s,
                        force_partial_on_conflict=cross_alias_conflict,
                    )
                    if sc_conf:
                        any_alias_scope_conflict = True
                    resolved_aliases.append((inl, inl_rid, inl_all_rids, inl_id_conflict, t_scopes, sc_conf, p_pats))
                proof_any_conflict = cross_alias_conflict or any_alias_scope_conflict
                if proof_any_conflict and not cross_alias_conflict:
                    # Scope conflict discovered on one alias -> re-emit partial patterns for ALL aliases too!
                    refreshed_aliases = []
                    for inl, inl_rid, inl_all_rids, inl_id_conflict, _ts, _sc, _pp in resolved_aliases:
                        t_scopes, sc_conf, p_pats = _resolve_inline_outcome_scope_dim_by_dim(
                            pr,
                            inl,
                            expected_run_id=ev_r,
                            expected_scenario_id=ev_s,
                            force_partial_on_conflict=True,
                        )
                        refreshed_aliases.append((inl, inl_rid, inl_all_rids, inl_id_conflict, t_scopes, sc_conf, p_pats))
                    resolved_aliases = refreshed_aliases
                if proof_any_conflict and all_proof_rids:
                    all_conflict_scopes: set[tuple[str, str]] = set()
                    all_conflict_ppats: list[tuple[str | None, str | None, str | None, str | None, int | None]] = []
                    for _inl, _irid, _iall, _iconf, t_scopes, _sc, p_pats in resolved_aliases:
                        all_conflict_scopes |= t_scopes
                        for inl_pp in p_pats:
                            if inl_pp not in all_conflict_ppats:
                                all_conflict_ppats.append(inl_pp)
                    for inl_pp in all_conflict_ppats:
                        for rid in all_proof_rids:
                            partial_taint_list.append((inl_pp, rid))
                    for t_sid_sc, t_tl_sc in all_conflict_scopes:
                        for rid in all_proof_rids:
                            ck = _composite_key(run_id=ev_r, scenario_id=ev_s, session_id=t_sid_sc, timeline_key=t_tl_sc, record_id=rid)
                            raw_cks.add(ck)
                            dup_set.add(ck)
                            idx_map.pop(ck, None)
                            if ck not in seen_map:
                                seen_map[ck] = (ev_owner, p_pid, p_hid, None)
                for inl, inl_rid, inl_all_rids, inl_id_conflict, target_scopes, inline_scope_conflict, inl_partial_pats in resolved_aliases:
                    rids_for_inl = all_proof_rids if proof_any_conflict else {x for x in (ref_rid, *inl_all_rids) if x}
                    inline_conflict_any = proof_any_conflict or inline_scope_conflict
                    if not proof_any_conflict and inl_partial_pats and rids_for_inl:
                        for inl_pp in inl_partial_pats:
                            for rid in rids_for_inl:
                                partial_taint_list.append((inl_pp, rid))
                    if not target_scopes:
                        continue
                    for t_sid_sc, t_tl_sc in target_scopes:
                        for rid in rids_for_inl:
                            ck = _composite_key(run_id=ev_r, scenario_id=ev_s, session_id=t_sid_sc, timeline_key=t_tl_sc, record_id=rid)
                            raw_cks.add(ck)
                            rec_payload = inl if (inl is not None and not inline_conflict_any and not inl_id_conflict and (not inl_rid or inl_rid == rid)) else None
                            if inline_conflict_any:
                                dup_set.add(ck)
                                idx_map.pop(ck, None)
                            if ck in seen_map:
                                prev_ev, prev_pid, prev_hid, prev_rec = seen_map[ck]
                                if (
                                    prev_ev != ev_owner
                                    or prev_pid != p_pid
                                    or prev_hid != p_hid
                                    or (prev_rec is not None and rec_payload is not None and not _strict_typed_equal(prev_rec, rec_payload))
                                ):
                                    dup_set.add(ck)
                                    idx_map.pop(ck, None)
                                elif prev_rec is None and rec_payload is not None:
                                    seen_map[ck] = (ev_owner, p_pid, p_hid, rec_payload)
                            else:
                                seen_map[ck] = (ev_owner, p_pid, p_hid, rec_payload)
                            if rec_payload is not None and ck in idx_map and not _strict_typed_equal(idx_map[ck], rec_payload):
                                dup_set.add(ck)
                                idx_map.pop(ck, None)

    # Order-independent Pass-1 cross-check: reconcile ALL Arm D inline/ID-only outcomes & ALL outer inline/ID-only outcomes against ALL merged tables & each other (`P0-A`, `P0-02-C`)!
    for seen_map, outer_inl_map, dup_set, idx_map, raw_cks_all, partial_taint_list in (
        (inline_ms_seen, outer_inline_milestones, eff_tainted_ms_cks, merged_ms_by_ck, raw_all_arm_d_ms_cks, inline_ms_partial_taints),
        (inline_rec_seen, outer_inline_recoveries, eff_tainted_rec_cks, merged_rec_by_ck, raw_all_arm_d_rec_cks, inline_rec_partial_taints),
    ):
        if partial_taint_list:
            obs_scopes4_for_kind: set[tuple[str, str, str, str]] = set(arm_d_observed_scopes4)
            for ck_ex in (
                list(idx_map.keys())
                + list(seen_map.keys())
                + list(raw_cks_all)
                + (list(outer_inl_map.keys()) if isinstance(outer_inl_map, dict) else [])
            ):
                obs_scopes4_for_kind.add(ck_ex[:4])
            # Expand EVERY partial taint across EVERY matching Arm D trajectory `scope4` into BOTH `dup_set` AND `raw_cks_all` (`P0-A` A-2)!
            for pat_ip, rid_ip in partial_taint_list:
                for sc4 in obs_scopes4_for_kind:
                    if _scope4_matches_partial_pattern(sc4, pat_ip):
                        ck_tainted = (*sc4, rid_ip)
                        dup_set.add(ck_tainted)
                        raw_cks_all.add(ck_tainted)
                        idx_map.pop(ck_tainted, None)
        for ck, (_ev_o, _pid_o, _hid_o, inl_rec) in seen_map.items():
            if inl_rec is not None and ck in idx_map and not _strict_typed_equal(idx_map[ck], inl_rec):
                dup_set.add(ck)
                idx_map.pop(ck, None)
        if isinstance(outer_inl_map, dict):
            for ck, (out_pid, out_hid, out_rec) in outer_inl_map.items():
                if out_rec is not None and ck in idx_map and not _strict_typed_equal(idx_map[ck], out_rec):
                    dup_set.add(ck)
                    idx_map.pop(ck, None)
                if ck in seen_map:
                    _ev_o, ev_pid, ev_hid, ev_rec = seen_map[ck]
                    # Same-source mirror allowed ONLY when `(proofId, hypothesisId)` match AND any present inline records are strictly equal; cross-proof reuse (even ID-only!) taints (`P0-02-C`)!
                    content_ok = True
                    if out_rec is not None and ev_rec is not None:
                        content_ok = _strict_typed_equal(out_rec, ev_rec)
                    same_mirror = (
                        bool(out_pid)
                        and bool(ev_pid)
                        and out_pid == ev_pid
                        and bool(out_hid)
                        and bool(ev_hid)
                        and out_hid == ev_hid
                        and content_ok
                    )
                    if not same_mirror:
                        dup_set.add(ck)
                        idx_map.pop(ck, None)

    for ck in eff_tainted_ms_cks:
        merged_ms_by_ck.pop(ck, None)
    for ck in eff_tainted_rec_cks:
        merged_rec_by_ck.pop(ck, None)

    duplicate_event_ids = {eid for eid, cnt in id_counts.items() if cnt > 1}
    dup_arm_d_pids = {k for k, cnt in pid_counts.items() if cnt > 1} | set(tainted_proof_cks or ()) | cross_source_bad_pids
    dup_arm_d_hids = {k for k, cnt in hid_counts.items() if cnt > 1} | set(tainted_hypothesis_cks or ()) | cross_source_bad_hids

    eligible_by_id: dict[str, dict[str, Any]] = {}
    ineligible_reasons: list[dict[str, Any]] = []
    allowed_ep_caps = {c.strip() for c in allowed_epistemic_capabilities if isinstance(c, str) and c.strip()}

    for idx, ev in enumerate(arm_d_events):
        if not isinstance(ev, dict):
            continue
        ev_id = _extract_strict_str_id(ev, "eventId")
        if not ev_id:
            ineligible_reasons.append({"eventId": f"missing_id_{idx}", "reasons": ["missing_unique_event_id"]})
            continue
        ok_ev_scope2, ev_run_id, ev_sc_id = _resolve_arm_d_event_unified_scope(ev, outer_run_str, outer_sc_str)
        if not ok_ev_scope2:
            ineligible_reasons.append({"eventId": ev_id, "reasons": ["arm_d_invalid_or_blank_run_or_scenario_id"]})
            continue
        if ev_id in duplicate_event_ids:
            ineligible_reasons.append({"eventId": ev_id, "reasons": ["duplicate_arm_d_event_id"]})
            continue
        if ev.get("reproductionEligible") is not True:
            ineligible_reasons.append({"eventId": ev_id, "reasons": ["reproduction_eligible_not_explicit_true"]})
            continue

        proof = ev.get("proof")
        hyp = ev.get("hypothesis")
        inc = ev.get("incident")
        raw_turns = ev.get("turns")
        if not (isinstance(proof, dict) and isinstance(hyp, dict) and isinstance(inc, dict) and isinstance(raw_turns, list) and raw_turns):
            ineligible_reasons.append({"eventId": ev_id, "reasons": ["missing_mandatory_incident_hypothesis_proof_or_authoritative_turns"]})
            continue

        inc_sid = _canonical_session_id(inc)
        inc_tl = _canonical_timeline_key(inc)
        inc_step = inc.get("stepIndex")
        inc_ep = inc.get("timelineEpoch")
        if (
            inc_sid is None
            or inc_tl is None
            or not _is_valid_safe_step_index(inc_step)
            or not _is_valid_safe_step_index(inc_ep)
        ):
            ineligible_reasons.append({"eventId": ev_id, "reasons": ["arm_d_missing_explicit_identity_or_step"]})
            continue

        # Pass-1 cross-event & inherited outer proofId / hypothesisId duplicate tainting (`P1-03`)!
        p_sid_chk = _canonical_session_id(proof)
        p_tl_chk = _canonical_timeline_key(proof)
        p_pid_chk = _extract_strict_str_id(proof, "proofId")
        p_hid_chk = _extract_strict_str_id(proof, "hypothesisId")
        if p_sid_chk is not None and p_tl_chk is not None:
            p_ck_chk = _composite_key(run_id=ev_run_id, scenario_id=ev_sc_id, session_id=p_sid_chk, timeline_key=p_tl_chk, record_id=p_pid_chk) if p_pid_chk else None
            h_ck_chk = _composite_key(run_id=ev_run_id, scenario_id=ev_sc_id, session_id=p_sid_chk, timeline_key=p_tl_chk, record_id=p_hid_chk) if p_hid_chk else None
            dup_p_errs: list[str] = []
            if p_ck_chk is not None and p_ck_chk in dup_arm_d_pids:
                dup_p_errs.append("duplicate_arm_d_proof_id")
            if h_ck_chk is not None and h_ck_chk in dup_arm_d_hids:
                dup_p_errs.append("duplicate_arm_d_hypothesis_id")
            if dup_p_errs:
                ineligible_reasons.append({"eventId": ev_id, "reasons": dup_p_errs})
                continue

        # Per-record raw external source provenance mandatory on Arm D registration too (`P0-01-D`)!
        ext_src_ok, ext_src_errs = _has_per_record_raw_external_source(inc, hyp)
        if not ext_src_ok:
            ineligible_reasons.append({"eventId": ev_id, "reasons": ext_src_errs})
            continue

        # Deduplicate authoritative `turns` trajectory strictly, build pre-dedup scope-filtered `scoped_raw_turns`
        # shared by receipt counting AND local probe collection, and build FULL trajectory ban sets (`P0-02-A`, `P1-07`)!
        scoped_raw_turns: list[dict[str, Any]] = []
        dedup_turns_by_step: dict[int, dict[str, Any]] = {}
        dup_steps: set[int] = set()
        raw_rid_counts: Counter[str] = Counter()
        all_traj_sessions: set[str] = {inc_sid}
        all_traj_turn_identities: set[tuple[str, str, int]] = set()
        all_traj_receipt_ids: set[str] = set()
        all_traj_milestone_ids: set[str] = set()
        all_traj_recovery_ids: set[str] = set()
        for t in raw_turns:
            if not isinstance(t, dict):
                continue
            # Pre-filter event-inner `turns` by key-existence `(runId, scenarioId)` BEFORE counting receipts, sessions, outcome IDs, or probe receipts (`P0-02-A`, `P1-02`)!
            if not _rec_matches_required_run_and_scenario(t, ev_run_id, ev_sc_id, allow_unscoped_inherit=True):
                continue
            scoped_raw_turns.append(t)
            t_sid = _canonical_session_id(t)
            t_tl = _canonical_timeline_key(t)
            si = t.get("stepIndex")
            if t_sid:
                all_traj_sessions.add(t_sid)
            if t_sid and t_tl and _is_valid_safe_step_index(si):
                all_traj_turn_identities.add((t_sid, t_tl, int(si)))
            seen_rids_on_t: set[str] = set()
            for raw_rid in (
                t.get("dispatchReceiptId"),
                t["dispatchReceipt"].get("receiptId") if isinstance(t.get("dispatchReceipt"), dict) else None,
            ):
                if isinstance(raw_rid, str) and raw_rid.strip():
                    rclean = raw_rid.strip()
                    all_traj_receipt_ids.add(rclean)
                    seen_rids_on_t.add(rclean)
            for rclean in seen_rids_on_t:
                raw_rid_counts[rclean] += 1
            for raw_ms in (t.get("verifiedMilestoneId"), t.get("milestoneId"), t.get("milestoneTombstoneId")):
                if isinstance(raw_ms, str) and raw_ms.strip():
                    all_traj_milestone_ids.add(raw_ms.strip())
            for raw_rc in (t.get("recoveryEventId"),):
                if isinstance(raw_rc, str) and raw_rc.strip():
                    all_traj_recovery_ids.add(raw_rc.strip())
            if t_sid != inc_sid or t_tl != inc_tl or not _is_valid_safe_step_index(si):
                continue
            if si in dedup_turns_by_step or si in dup_steps:
                dup_steps.add(si)
                dedup_turns_by_step.pop(si, None)
            else:
                dedup_turns_by_step[si] = t

        ev_scope4 = (ev_run_id, ev_sc_id, inc_sid, inc_tl)
        outer_scope_raw_turns = (outer_raw_turns_by_scope4 or {}).get(ev_scope4, ())
        outer_scope_dup_steps = set((outer_dup_steps_by_scope4 or {}).get(ev_scope4, ()))
        dup_steps |= outer_scope_dup_steps
        for d_si in outer_scope_dup_steps:
            dedup_turns_by_step.pop(d_si, None)

        # Reconcile explicit Arm D `turns` against pre-dedup raw outer `turns` for the SAME trajectory (`P0-02-A`):
        # any conflicting step or conflicting receipt ID between outer `turns` and `ev["turns"]` taints both!
        for ot in outer_scope_raw_turns:
            if not isinstance(ot, dict):
                continue
            osi = ot.get("stepIndex")
            if _is_valid_safe_step_index(osi):
                osi_i = int(osi)
                if osi_i in dedup_turns_by_step and not _strict_typed_equal(dedup_turns_by_step[osi_i], ot):
                    dup_steps.add(osi_i)
                    dedup_turns_by_step.pop(osi_i, None)

        raw_dup_rids = {rid for rid, cnt in raw_rid_counts.items() if cnt > 1}
        receipts_by_id, local_dup_rids = _build_strict_receipt_index_for_turns(list(dedup_turns_by_step.values()))
        cross_source_dup_rids: set[str] = set(outer_duplicate_receipt_ids or ())
        for ot in outer_scope_raw_turns:
            if not isinstance(ot, dict):
                continue
            ot_rc_d = ot.get("dispatchReceipt") if isinstance(ot.get("dispatchReceipt"), dict) else {}
            for ot_raw_rid in (ot.get("dispatchReceiptId"), ot_rc_d.get("receiptId")):
                if isinstance(ot_raw_rid, str) and ot_raw_rid.strip():
                    ot_rid = ot_raw_rid.strip()
                    all_traj_receipt_ids.add(ot_rid)
                    if ot_rid in receipts_by_id and not _strict_typed_equal(receipts_by_id[ot_rid], ot):
                        cross_source_dup_rids.add(ot_rid)

        dup_rids = local_dup_rids | raw_dup_rids | cross_source_dup_rids
        receipts_by_id = {k: v for k, v in receipts_by_id.items() if k not in dup_rids}

        p_step = hyp.get("probeStepIndex")
        resolved_probe_turn = dedup_turns_by_step.get(p_step) if _is_valid_safe_step_index(p_step) else None
        if resolved_probe_turn is None:
            ineligible_reasons.append({"eventId": ev_id, "reasons": ["arm_d_probe_turn_missing_from_authoritative_turns"]})
            continue
        if "turn" in ev and ev["turn"] is not None:
            if not _strict_typed_equal(ev["turn"], resolved_probe_turn):
                ineligible_reasons.append({"eventId": ev_id, "reasons": ["arm_d_inline_turn_conflicts_with_authoritative_turns"]})
                continue

        # Authoritative Arm D `gameId` strictly from `resolved_probe_turn` (rejecting self-report or intra-trajectory conflicts, `P1-07`)!
        auth_d_gid = _extract_strict_str_id(resolved_probe_turn, "gameId")
        ev_gid = _extract_strict_str_id(ev, "gameId") if ("gameId" in ev and ev.get("gameId") is not None) else ""
        if not auth_d_gid:
            ineligible_reasons.append({"eventId": ev_id, "reasons": ["arm_d_authoritative_turn_missing_game_id"]})
            continue
        if "gameId" in ev and ev.get("gameId") is not None and (not ev_gid or ev_gid != auth_d_gid):
            ineligible_reasons.append({"eventId": ev_id, "reasons": ["arm_d_game_id_conflicts_with_authoritative_turn"]})
            continue
        traj_gids = {
            _extract_strict_str_id(t, "gameId")
            for t in dedup_turns_by_step.values()
            if _extract_strict_str_id(t, "gameId")
        }
        if len(traj_gids) > 1 or (traj_gids and auth_d_gid not in traj_gids):
            ineligible_reasons.append({"eventId": ev_id, "reasons": ["arm_d_trajectory_conflicting_game_id"]})
            continue
        game_id = auth_d_gid

        # Authoritative Arm D quality summary strictly by canonicalized full trajectory key + inherited conflict taints (`P1-01`)!
        auth_d_summary = _resolve_authoritative_summary_for_trajectory(
            arm_d_summaries_by_session,
            run_id=ev_run_id,
            scenario_id=ev_sc_id,
            session_id=inc_sid,
            tainted_keys=tainted_summary_keys,
        )
        d_q_ok, d_q_reasons = verify_dual_zero_quality_gate(
            auth_d_summary,
            candidate_summary=ev.get("matchSummary"),
            candidate_summary_present=("matchSummary" in ev),
            top_level_fields=ev,
            turn=resolved_probe_turn,
            source_label=f"arm_d:{ev_id}",
        )
        if not d_q_ok:
            ineligible_reasons.append({"eventId": ev_id, "reasons": d_q_reasons})
            continue

        obs_idx = _build_stage_aware_observation_index(list(dedup_turns_by_step.values()))
        native_inc_texts = collect_causal_native_observation_texts(
            list(dedup_turns_by_step.values()),
            max_step=int(inc_step),
            timeline_epoch=int(inc_ep),
            session_id=inc_sid,
            timeline_id=str(inc.get("timelineId") or "").strip(),
            run_id=ev_run_id,
            scenario_id=ev_sc_id,
        )
        ok_inc, inc_errs = validate_epistemic_incident_and_query(
            inc,
            native_observation_texts=native_inc_texts,
            allowed_epistemic_capabilities=allowed_ep_caps,
            dedup_turns_by_step=dedup_turns_by_step,
            obs_index=obs_idx,
            run_id=ev_run_id if ev_run_id else norm_run_arg,
            scenario_id=ev_sc_id if ev_sc_id else norm_sc_arg,
        )
        if not ok_inc:
            ineligible_reasons.append({"eventId": ev_id, "reasons": inc_errs})
            continue

        use_ms_table = _scope4_matches_table_scopes(ev_scope4, has_ms_table_for_scope, eff_ms_malformed_patterns, eff_outer_ms_global)
        use_rec_table = _scope4_matches_table_scopes(ev_scope4, has_rec_table_for_scope, eff_rec_malformed_patterns, eff_outer_rec_global)

        hyp_id = _extract_strict_str_id(hyp, "hypothesisId")
        local_probe_rids, local_probe_tainted = _collect_authoritative_probe_receipts_for_scope(
            scoped_raw_turns,
            session_id=inc_sid,
            timeline_key=inc_tl,
            hypothesis_id=hyp_id,
            duplicate_receipt_ids=dup_rids,
            duplicate_step_indices=dup_steps,
            run_id=ev_run_id or None,
            scenario_id=ev_sc_id or None,
        )
        outer_probe_candidates = list(outer_scope_raw_turns) + list(outer_unscoped_raw_turns or ())
        if outer_probe_candidates:
            outer_probe_rids, outer_probe_tainted = _collect_authoritative_probe_receipts_for_scope(
                outer_probe_candidates,
                session_id=inc_sid,
                timeline_key=inc_tl,
                hypothesis_id=hyp_id,
                duplicate_receipt_ids=dup_rids,
                duplicate_step_indices=dup_steps,
                run_id=ev_run_id or None,
                scenario_id=ev_sc_id or None,
            )
            actual_probe_rids = local_probe_rids | outer_probe_rids
            probe_hyp_tainted = local_probe_tainted or outer_probe_tainted
        else:
            actual_probe_rids = local_probe_rids
            probe_hyp_tainted = local_probe_tainted
        ok_p, p_reasons, p_det = verify_knowledge_proof_strict(
            proof,
            hypothesis=hyp,
            incident=inc,
            turn=resolved_probe_turn,
            obs_index=obs_idx,
            receipts_by_id=receipts_by_id,
            duplicate_receipt_ids=dup_rids,
            actual_dispatched_probe_count=len(actual_probe_rids),
            actual_dispatched_probe_receipt_ids=actual_probe_rids,
            probe_hypothesis_tainted=probe_hyp_tainted,
            recovery_events_by_ck=merged_rec_by_ck if use_rec_table else None,
            milestones_by_ck=merged_ms_by_ck if use_ms_table else None,
            tainted_recovery_cks=eff_tainted_rec_cks if eff_tainted_rec_cks else None,
            tainted_milestone_cks=eff_tainted_ms_cks if eff_tainted_ms_cks else None,
            run_id=ev_run_id if ev_run_id else norm_run_arg,
            scenario_id=ev_sc_id if ev_sc_id else norm_sc_arg,
            return_details=True,
        )
        # Reconcile proof content against ALL pre-dedup raw outer proofs sharing `(proofId)` (`P0-02-C`, `P1-03`)!
        if isinstance(outer_raw_proofs_by_pck, dict) and p_sid_chk is not None and p_tl_chk is not None and p_pid_chk:
            out_p_ck = _composite_key(run_id=ev_run_id, scenario_id=ev_sc_id, session_id=p_sid_chk, timeline_key=p_tl_chk, record_id=p_pid_chk)
            for out_pr_rec in outer_raw_proofs_by_pck.get(out_p_ck, ()):
                if not _strict_typed_equal(out_pr_rec, proof):
                    ok_p = False
                    p_reasons = list(p_reasons) + ["arm_d_proof_conflicts_with_outer_proof"]
                    break
        if not ok_p:
            ineligible_reasons.append({"eventId": ev_id, "reasons": p_reasons})
            continue

        # Collect FULL trajectory receipt, milestone & recovery ban sets BEFORE dedup removal (including pre-dedup raw outer turns & tables, `P1-07`)!
        raw_scope_rcpts = set((raw_turn_receipt_ids_by_scope4 or {}).get(ev_scope4, ()))
        raw_scope_ms = set((raw_turn_milestone_ids_by_scope4 or {}).get(ev_scope4, ()))
        raw_scope_rec = set((raw_turn_recovery_ids_by_scope4 or {}).get(ev_scope4, ()))

        arm_d_ms_ids = set(all_traj_milestone_ids) | raw_scope_ms
        if p_det.get("milestone_id"):
            arm_d_ms_ids.add(p_det["milestone_id"])
        for extra_ms in (
            proof.get("verifiedMilestoneId"),
            proof["verifiedMilestone"].get("milestoneId") if isinstance(proof.get("verifiedMilestone"), dict) else None,
        ):
            if isinstance(extra_ms, str) and extra_ms.strip():
                arm_d_ms_ids.add(extra_ms.strip())
        # Derive event-table & outer-table Arm D ban IDs strictly from scope-matched 5-tuple `raw_all_arm_d_ms_cks` (`P0-02-C`)!
        for ck in raw_all_arm_d_ms_cks:
            if ck[0] == ev_run_id and ck[1] == ev_sc_id and ck[2] == inc_sid and ck[3] == inc_tl and ck[4]:
                arm_d_ms_ids.add(ck[4])

        raw_inc_rec_ids = inc.get("recoveryEventIds")
        if "recoveryEventIds" in inc:
            if not isinstance(raw_inc_rec_ids, list) or any(
                type(x) is not str or not x.strip() for x in raw_inc_rec_ids
            ):
                ineligible_reasons.append(
                    {
                        "eventId": ev_id,
                        "reasons": [f"arm_d_invalid_incident_recovery_event_ids:{_safe_diag_repr(raw_inc_rec_ids)}"],
                    }
                )
                continue
        safe_inc_rec_ids: list[str] = [x.strip() for x in raw_inc_rec_ids] if isinstance(raw_inc_rec_ids, list) else []

        arm_d_rec_ids = set(all_traj_recovery_ids) | raw_scope_rec
        if p_det.get("recovery_event_id"):
            arm_d_rec_ids.add(p_det["recovery_event_id"])
        for extra_rc in (
            proof.get("recoveryEventId"),
            proof["recoveryEvent"].get("recoveryEventId") if isinstance(proof.get("recoveryEvent"), dict) else None,
            proof["recoveryEvent"].get("eventId") if isinstance(proof.get("recoveryEvent"), dict) else None,
            proof["verifiedRecovery"].get("recoveryEventId") if isinstance(proof.get("verifiedRecovery"), dict) else None,
            proof["verifiedRecovery"].get("eventId") if isinstance(proof.get("verifiedRecovery"), dict) else None,
            *safe_inc_rec_ids,
        ):
            if isinstance(extra_rc, str) and extra_rc.strip():
                arm_d_rec_ids.add(extra_rc.strip())
        # Derive event-table & outer-table Arm D recovery ban IDs strictly from scope-matched 5-tuple `raw_all_arm_d_rec_cks` (`P0-02-C`)!
        for ck in raw_all_arm_d_rec_cks:
            if ck[0] == ev_run_id and ck[1] == ev_sc_id and ck[2] == inc_sid and ck[3] == inc_tl and ck[4]:
                arm_d_rec_ids.add(ck[4])

        eligible_by_id[ev_id] = {
            "event_id": ev_id,
            "incident_id": str(inc["incidentId"]).strip(),
            "game_id": game_id,
            "semantic_fingerprint": str(inc["semanticFingerprint"]).strip(),
            "arm_d_session_id": inc_sid,
            "arm_d_sessions": all_traj_sessions,
            "arm_d_timeline_key": inc_tl,
            "arm_d_turn_identities": all_traj_turn_identities,
            "arm_d_proof_id": _extract_strict_str_id(proof, "proofId"),
            "arm_d_receipt_ids": all_traj_receipt_ids | raw_scope_rcpts | set(p_det["resolved_receipt_ids"]),
            "arm_d_milestone_ids": arm_d_ms_ids,
            "arm_d_recovery_event_ids": arm_d_rec_ids,
            "reproduced_unassisted": False,
            "transfer_scopes_reproduced": [],
            "invalid_arm_e_attempts": 0,
        }

    return eligible_by_id, ineligible_reasons


def _verify_arm_e_independent_reproduction(
    attempt: dict[str, Any],
    *,
    arm_d_record: dict[str, Any],
    authoritative_summary: Any,
    require_cross_episode_memory_isolated: bool = True,
    arm_e_turns: Sequence[dict[str, Any]] | None = None,
    arm_e_recovery_events_by_id: dict[str, dict[str, Any]] | dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] | None = None,
    arm_e_milestones_by_id: dict[str, dict[str, Any]] | dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] | None = None,
    arm_e_raw_milestone_records: Sequence[dict[str, Any]] | None = None,
    arm_e_raw_recovery_records: Sequence[dict[str, Any]] | None = None,
    arm_e_tainted_milestone_ids: set[str] | dict[tuple[str, str, str, str], set[str]] | None = None,
    arm_e_tainted_recovery_ids: set[str] | dict[tuple[str, str, str, str], set[str]] | None = None,
    arm_e_milestone_table_scopes: set[tuple[str, str, str, str]] | None = None,
    arm_e_milestone_malformed_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] | None = None,
    arm_e_recovery_table_scopes: set[tuple[str, str, str, str]] | None = None,
    arm_e_recovery_malformed_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] | None = None,
    run_id: Any = _OMITTED,
    scenario_id: Any = _OMITTED,
    source_label: str = "arm_e",
) -> tuple[bool, list[str], dict[str, Any] | None]:
    """Unified fail-closed Arm E verifier enforcing MANDATORY authoritative Arm E trajectory & full-trajectory Arm D disjointness (`P1-07`, `P1-01`)."""
    errors: list[str] = []
    if not isinstance(attempt, dict):
        return False, ["arm_e_attempt_not_dict"], None

    raw_ep_mode = attempt.get("epistemicMode")
    ep_mode = _strict_str_or_empty(raw_ep_mode).lower()
    if ep_mode != "off":
        errors.append(f"arm_e_epistemic_not_off:{ep_mode if isinstance(raw_ep_mode, str) else _safe_diag_repr(raw_ep_mode)}")
    if not _is_strict_zero_int(attempt.get("externalToolCalls")):
        errors.append(f"arm_e_nonzero_external_tool_calls:{_safe_diag_repr(attempt.get('externalToolCalls'))}")
    if attempt.get("assistContextCleared") is not True:
        errors.append("arm_e_assist_context_not_cleared")
    if require_cross_episode_memory_isolated and attempt.get("crossEpisodeMemoryIsolated") is not True:
        errors.append("arm_e_cross_episode_memory_not_isolated")

    # MANDATORY authoritative `arm_e_turns` trajectory resolution + FULL-TRAJECTORY Arm D/E bidirectional set extraction (`P1-07`)!
    inline_turn = attempt.get("turn") if isinstance(attempt.get("turn"), dict) else None
    rep_turn: dict[str, Any] | None = None
    dedup_e_by_step: dict[int, dict[str, Any]] = {}
    dup_e_steps: set[int] = set()
    arm_e_receipts_by_id: dict[str, dict[str, Any]] = {}
    arm_e_dup_rids: set[str] = set()
    arm_e_all_sessions: set[str] = set()
    arm_e_all_turn_identities: set[tuple[str, str, int]] = set()
    arm_e_all_receipt_ids: set[str] = set()
    arm_e_all_milestone_ids: set[str] = set()
    arm_e_all_recovery_ids: set[str] = set()
    if not isinstance(arm_e_turns, Sequence) or isinstance(arm_e_turns, (str, bytes)) or len(arm_e_turns) == 0:
        errors.append("arm_e_missing_authoritative_trajectory")
    else:
        raw_e_rid_counts: Counter[str] = Counter()
        for et in arm_e_turns:
            if not isinstance(et, dict):
                errors.append("arm_e_trajectory_non_dict_turn")
                continue
            e_sid = _canonical_session_id(et)
            e_tl = _canonical_timeline_key(et)
            esi_raw = et.get("stepIndex")
            if e_sid:
                arm_e_all_sessions.add(e_sid)
            if e_sid and e_tl and _is_valid_safe_step_index(esi_raw):
                arm_e_all_turn_identities.add((e_sid, e_tl, int(esi_raw)))
            seen_e_rids_on_t: set[str] = set()
            for raw_erid in (
                et.get("dispatchReceiptId"),
                et["dispatchReceipt"].get("receiptId") if isinstance(et.get("dispatchReceipt"), dict) else None,
            ):
                if isinstance(raw_erid, str) and raw_erid.strip():
                    er_clean = raw_erid.strip()
                    arm_e_all_receipt_ids.add(er_clean)
                    seen_e_rids_on_t.add(er_clean)
            for er_clean in seen_e_rids_on_t:
                raw_e_rid_counts[er_clean] += 1
            for raw_ems in (et.get("verifiedMilestoneId"), et.get("milestoneId"), et.get("milestoneTombstoneId")):
                if isinstance(raw_ems, str) and raw_ems.strip():
                    arm_e_all_milestone_ids.add(raw_ems.strip())
            for raw_erc in (et.get("recoveryEventId"),):
                if isinstance(raw_erc, str) and raw_erc.strip():
                    arm_e_all_recovery_ids.add(raw_erc.strip())
            if not _is_valid_safe_step_index(esi_raw):
                errors.append(f"arm_e_trajectory_invalid_step_index:{_safe_diag_repr(esi_raw)}")
                continue
            esi = int(esi_raw)
            if esi in dedup_e_by_step or esi in dup_e_steps:
                dup_e_steps.add(esi)
                dedup_e_by_step.pop(esi, None)
            else:
                dedup_e_by_step[esi] = et
        raw_e_dup_rids = {rid for rid, cnt in raw_e_rid_counts.items() if cnt > 1}
        arm_e_receipts_by_id, local_e_dup_rids = _build_strict_receipt_index_for_turns(list(dedup_e_by_step.values()))
        arm_e_dup_rids = local_e_dup_rids | raw_e_dup_rids
        arm_e_receipts_by_id = {k: v for k, v in arm_e_receipts_by_id.items() if k not in arm_e_dup_rids}

        # Enforce 100% empty intersection across ALL full Arm E trajectory sets vs FULL Arm D sets (even on unreferenced early turns, `P1-07`)!
        arm_d_sessions = set(arm_d_record.get("arm_d_sessions") or ()) | {arm_d_record["arm_d_session_id"]}
        if arm_e_all_sessions & arm_d_sessions:
            errors.append("arm_e_trajectory_reuses_arm_d_session")
        if arm_e_all_turn_identities & (arm_d_record.get("arm_d_turn_identities") or set()):
            errors.append("arm_e_trajectory_reuses_arm_d_turn_identity")
        rcpt_overlap = sorted(arm_e_all_receipt_ids & (arm_d_record.get("arm_d_receipt_ids") or set()))
        if rcpt_overlap:
            errors.append(f"arm_e_trajectory_reuses_arm_d_receipt_id:{rcpt_overlap[0]}")
        ms_overlap = sorted(arm_e_all_milestone_ids & (arm_d_record.get("arm_d_milestone_ids") or set()))
        if ms_overlap:
            errors.append(f"arm_e_trajectory_reuses_arm_d_milestone_id:{ms_overlap[0]}")
        rec_overlap = sorted(arm_e_all_recovery_ids & (arm_d_record.get("arm_d_recovery_event_ids") or set()))
        if rec_overlap:
            errors.append(f"arm_e_trajectory_reuses_arm_d_recovery_id:{rec_overlap[0]}")

        # Only fall back to `inline_turn.stepIndex` when `"stepIndex"` key is truly omitted from `attempt`;
        # explicit invalid `attempt["stepIndex"]` (e.g. `None`, `-1`, `2**53`, `"20"`) MUST fail closed (`P1-02`)!
        if "stepIndex" in attempt:
            target_step = attempt["stepIndex"]
        elif isinstance(inline_turn, dict):
            target_step = inline_turn.get("stepIndex")
        else:
            target_step = None
        if not _is_valid_safe_step_index(target_step) or int(target_step) not in dedup_e_by_step:
            errors.append("arm_e_turn_missing_from_authoritative_trajectory")
        else:
            auth_e_turn = dedup_e_by_step[int(target_step)]
            if inline_turn is not None and not _strict_typed_equal(inline_turn, auth_e_turn):
                errors.append("arm_e_inline_turn_conflicts_with_authoritative_trajectory")
            else:
                rep_turn = auth_e_turn

    q_ok, q_reasons = verify_dual_zero_quality_gate(
        authoritative_summary,
        candidate_summary=attempt.get("matchSummary"),
        candidate_summary_present=("matchSummary" in attempt),
        top_level_fields=attempt,
        turn=rep_turn,
        source_label=source_label,
    )
    if not q_ok:
        errors.extend(q_reasons)

    if rep_turn is None:
        errors.append("arm_e_missing_executed_turn")
        return False, errors, None
    if not isinstance(rep_turn.get("observationAfter"), dict):
        errors.append("arm_e_turn_missing_real_observation_after")
    if rep_turn.get("toolScratchpad"):
        errors.append("arm_e_nonempty_tool_scratchpad")
    try:
        rep_turn_serialized = json.dumps(rep_turn, ensure_ascii=False)
    except (TypeError, ValueError, RecursionError):
        errors.append("arm_e_turn_unserializable")
        rep_turn_serialized = ""
    if rep_turn_serialized:
        for pat_name, rx in _EXTERNAL_STRUCTURAL_LEAK_PATTERNS:
            if rx.search(rep_turn_serialized):
                errors.append(f"arm_e_turn_external_marker:{pat_name}")
                break
    rep_act, rep_rid, rep_act_errs = _extract_actual_dispatched_action(rep_turn, duplicate_receipt_ids=arm_e_dup_rids)
    if rep_act is None or rep_act_errs:
        errors.extend(f"arm_e_turn_action:{e}" for e in rep_act_errs)

    if attempt.get("resolvedVerified") is not True:
        errors.append("arm_e_not_resolved_verified")
        return False, errors, None

    expected_sig = str(arm_d_record["semantic_fingerprint"]).strip()
    expected_inc_id = str(arm_d_record["incident_id"]).strip()
    res_sig = _strict_str_or_empty(attempt.get("resolvedImpasseSignature"))
    if not expected_sig or res_sig != expected_sig:
        errors.append("arm_e_impasse_signature_mismatch")

    # Enforce strict FULL-TRAJECTORY Arm D vs Arm E disjointness AND validate EVERY dispatched turn & trajectory outcome table in Arm E (`P1-07`)!
    t_sid = _canonical_session_id(rep_turn)
    t_tl = _canonical_timeline_key(rep_turn)
    t_step = rep_turn.get("stepIndex")
    if t_sid is None or t_tl is None or not _is_valid_safe_step_index(t_step):
        errors.append("arm_e_turn_missing_explicit_session_timeline_or_step")
        return False, errors, None

    # Resolve ONE canonical `(t_run, t_sc)` across caller args, `rep_turn`, and `attempt` (`P1-07`):
    # explicit `None`/blank/non-str or cross-source conflict fails closed; NEVER wildcard-merge distinct `runId`s!
    e_decl_runs: set[str] = set()
    e_decl_scs: set[str] = set()
    e_scope_bad = False
    if run_id is not _OMITTED:
        if not isinstance(run_id, str) or not run_id.strip():
            e_scope_bad = True
        else:
            e_decl_runs.add(run_id.strip())
    if scenario_id is not _OMITTED:
        if not isinstance(scenario_id, str) or not scenario_id.strip():
            e_scope_bad = True
        else:
            e_decl_scs.add(scenario_id.strip())
    for e_sc_rec in (rep_turn, attempt):
        if "runId" in e_sc_rec:
            erv = e_sc_rec["runId"]
            if not isinstance(erv, str) or not erv.strip():
                e_scope_bad = True
            else:
                e_decl_runs.add(erv.strip())
        if "scenarioId" in e_sc_rec:
            esv = e_sc_rec["scenarioId"]
            if not isinstance(esv, str) or not esv.strip():
                e_scope_bad = True
            else:
                e_decl_scs.add(esv.strip())
    if e_scope_bad or len(e_decl_runs) > 1 or len(e_decl_scs) > 1:
        errors.append("arm_e_invalid_or_conflicting_run_or_scenario_id")
    t_run = next(iter(e_decl_runs)) if len(e_decl_runs) == 1 else ""
    t_sc = next(iter(e_decl_scs)) if len(e_decl_scs) == 1 else ""

    # Validate explicit scope fields inside `authoritative_summary` for Arm E symmetry — STRICT equality even when `t_run==""` / `t_sc==""` (`P1-01`, `P1-07`)!
    if isinstance(authoritative_summary, dict):
        for s_field, exp_s_val in (("runId", t_run), ("scenarioId", t_sc), ("sessionId", t_sid)):
            if s_field in authoritative_summary:
                sfv = authoritative_summary[s_field]
                if not isinstance(sfv, str) or not sfv.strip() or sfv.strip() != exp_s_val:
                    errors.append(f"arm_e_authoritative_summary_scope_mismatch:{s_field}")

    # Validate EVERY turn (dispatched OR non-dispatched!) & wrapper-unpacked `trajectoryId` across ALL authoritative `arm_e_turns` (`P1-02`, `P1-07`)!
    att_traj_id = _extract_strict_str_id(attempt, "trajectoryId")
    if isinstance(arm_e_turns, Sequence) and not isinstance(arm_e_turns, (str, bytes)):
        for et in arm_e_turns:
            if not isinstance(et, dict):
                continue
            if "trajectoryId" in et:
                et_tid = et["trajectoryId"]
                if not isinstance(et_tid, str) or not et_tid.strip() or (att_traj_id and et_tid.strip() != att_traj_id):
                    errors.append("arm_e_trajectory_id_conflict")
            et_step_raw = et.get("stepIndex")
            if not _is_valid_safe_step_index(et_step_raw):
                inv_step_err = f"arm_e_trajectory_invalid_step_index:{_safe_diag_repr(et_step_raw)}"
                if inv_step_err not in errors:
                    errors.append(inv_step_err)
                continue
            if int(et_step_raw) in dup_e_steps:
                errors.append(f"arm_e_trajectory_duplicate_step_index:s{int(et_step_raw)}")
                continue
            et_sid = _canonical_session_id(et)
            et_tl = _canonical_timeline_key(et)
            if et_sid is None or et_tl is None or et_sid != t_sid or et_tl != t_tl:
                errors.append(f"arm_e_trajectory_turn_identity_mismatch:s{int(et_step_raw)}")
                continue
            if not _rec_matches_required_run_and_scenario(et, t_run, t_sc, allow_unscoped_inherit=True):
                errors.append(f"arm_e_trajectory_turn_run_or_scenario_mismatch:s{int(et_step_raw)}")
                continue
            # Full-trajectory Arm E unassisted purity check (`P1-07`): EVERY turn on the Arm E trajectory
            # (dispatched OR non-dispatched, including earlier receipt turns!) MUST have zero external tool calls,
            # `epistemicMode == "off"` if declared, empty `toolScratchpad`, and zero external structural markers!
            if "externalToolCalls" in et and not _is_strict_zero_int(et.get("externalToolCalls")):
                errors.append(f"arm_e_trajectory_nonzero_external_tool_calls:s{int(et_step_raw)}")
            if "epistemicMode" in et and _strict_str_or_empty(et.get("epistemicMode")).lower() != "off":
                errors.append(f"arm_e_trajectory_epistemic_not_off:s{int(et_step_raw)}")
            if et.get("toolScratchpad"):
                errors.append(f"arm_e_trajectory_nonempty_tool_scratchpad:s{int(et_step_raw)}")
            try:
                et_serialized = json.dumps(et, ensure_ascii=False)
            except (TypeError, ValueError, RecursionError):
                errors.append(f"arm_e_trajectory_turn_unserializable:s{int(et_step_raw)}")
                et_serialized = ""
            if et_serialized:
                for pat_name, rx in _EXTERNAL_STRUCTURAL_LEAK_PATTERNS:
                    if rx.search(et_serialized):
                        errors.append(f"arm_e_trajectory_turn_external_marker:s{int(et_step_raw)}:{pat_name}")
                        break
            et_has_dispatch = (
                et.get("dispatched") is True
                or isinstance(et.get("dispatchReceipt"), dict)
                or _has_dispatch_receipt_id_claim(et)
            )
            if not et_has_dispatch:
                continue
            et_act, _et_rid, et_errs = _extract_actual_dispatched_action(et, duplicate_receipt_ids=arm_e_dup_rids)
            if et_act is None or et_errs:
                errors.append(f"arm_e_trajectory_invalid_dispatched_turn:s{int(et_step_raw)}:{','.join(et_errs)}")

    # Include ALL trajectory-matching records strictly by NORMALIZED EXACT 4-tuple/5-tuple `(run, sc, sid, tl, id)` — ZERO `""` wildcard merging (`P1-07`)!
    target_e_scope4 = (t_run, t_sc, t_sid, t_tl)

    def _normalize_arm_e_bucket_key4(raw_k4: Any) -> tuple[str, str, str, str] | None:
        if not (isinstance(raw_k4, tuple) and len(raw_k4) == 4 and all(isinstance(x, str) for x in raw_k4)):
            return None
        r_raw, s_raw, sid_raw, tl_raw = raw_k4
        if r_raw == "":
            r_norm = ""
        else:
            r_norm = r_raw.strip()
            if not r_norm:
                return None
        if s_raw == "":
            s_norm = ""
        else:
            s_norm = s_raw.strip()
            if not s_norm:
                return None
        sid_norm = sid_raw.strip()
        if not sid_norm:
            return None
        tl_clean = tl_raw.strip()
        if not tl_clean or "@ep" not in tl_clean:
            return None
        tl_id_raw, _, ep_raw = tl_clean.rpartition("@ep")
        tl_id_c = tl_id_raw.strip()
        ep_c = ep_raw.strip()
        ep_int = _parse_safe_nonneg_int_str(ep_c, require_canonical=True)
        if not tl_id_c or ep_int is None:
            return None
        return (r_norm, s_norm, sid_norm, f"{tl_id_c}@ep{ep_int}")

    def _malformed_pattern_from_bucket_key4(
        raw_k4: Any,
    ) -> tuple[str | None, str | None, str | None, str | None, int | None]:
        if not (isinstance(raw_k4, tuple) and len(raw_k4) == 4):
            return (None, None, None, None, None)
        r_raw, s_raw, sid_raw, tl_raw = raw_k4
        pat_r = "" if r_raw == "" else (r_raw.strip() if isinstance(r_raw, str) and r_raw.strip() else None)
        pat_s = "" if s_raw == "" else (s_raw.strip() if isinstance(s_raw, str) and s_raw.strip() else None)
        pat_sid = sid_raw.strip() if isinstance(sid_raw, str) and sid_raw.strip() else None
        pat_tl_id: str | None = None
        pat_tl_ep: int | None = None
        if isinstance(tl_raw, str) and tl_raw.strip():
            tl_c = tl_raw.strip()
            if "@ep" in tl_c:
                tl_id_p, _, ep_p = tl_c.rpartition("@ep")
                pat_tl_id = tl_id_p.strip() or None
                pat_tl_ep = _parse_safe_nonneg_int_str(ep_p.strip(), require_canonical=True)
            else:
                pat_tl_id = tl_c
        return (pat_r, pat_s, pat_sid, pat_tl_id, pat_tl_ep)

    def _arm_e_rec_scope4(rec_obj: dict[str, Any]) -> tuple[str, str, str, str] | None:
        if "runId" in rec_obj:
            rr = rec_obj["runId"]
            if not isinstance(rr, str) or not rr.strip():
                return None
            r_run_c = rr.strip()
        else:
            r_run_c = t_run
        if "scenarioId" in rec_obj:
            rs = rec_obj["scenarioId"]
            if not isinstance(rs, str) or not rs.strip():
                return None
            r_sc_c = rs.strip()
        else:
            r_sc_c = t_sc
        r_sid_c = _canonical_session_id(rec_obj)
        r_tl_c = _canonical_timeline_key(rec_obj)
        if r_sid_c is None or r_tl_c is None:
            return None
        return (r_run_c, r_sc_c, r_sid_c, r_tl_c)

    def _arm_e_scope4_matches(sk: Any) -> bool:
        norm_sk = _normalize_arm_e_bucket_key4(sk)
        return norm_sk is not None and norm_sk == target_e_scope4

    def _arm_e_rec_matches_traj(rec_obj: dict[str, Any]) -> bool:
        sc4 = _arm_e_rec_scope4(rec_obj)
        return sc4 is not None and sc4 == target_e_scope4

    def _collect_scoped_tainted_e_ids(
        tainted_src: set[str] | dict[tuple[str, str, str, str], set[str]] | None,
    ) -> set[str]:
        out_ids: set[str] = set()
        if isinstance(tainted_src, dict):
            for sk, id_vals in tainted_src.items():
                if _arm_e_scope4_matches(sk):
                    for tid in id_vals or ():
                        if isinstance(tid, str) and tid.strip():
                            out_ids.add(tid.strip())
        elif tainted_src:
            for tid in tainted_src:
                if isinstance(tid, str) and tid.strip():
                    out_ids.add(tid.strip())
        return out_ids

    def _malformed_pattern_from_arm_e_rec(
        raw_r: dict[str, Any],
    ) -> tuple[str | None, str | None, str | None, str | None, int | None]:
        pat_r = (
            raw_r["runId"].strip()
            if ("runId" in raw_r and isinstance(raw_r["runId"], str) and raw_r["runId"].strip())
            else (None if "runId" in raw_r else (t_run or None))
        )
        pat_s = (
            raw_r["scenarioId"].strip()
            if ("scenarioId" in raw_r and isinstance(raw_r["scenarioId"], str) and raw_r["scenarioId"].strip())
            else (None if "scenarioId" in raw_r else (t_sc or None))
        )
        pat_sid = _canonical_session_id(raw_r)
        pat_tl_id = _extract_strict_str_id(raw_r, "timelineId") or None
        pat_tl_ep = (
            raw_r["timelineEpoch"]
            if ("timelineEpoch" in raw_r and _is_valid_safe_step_index(raw_r["timelineEpoch"]))
            else None
        )
        return (pat_r, pat_s, pat_sid, pat_tl_id, pat_tl_ep)

    def _resolve_arm_e_outcome_subtable(
        table: dict[Any, Any] | None,
        *,
        id_field: str,
        alt_id_field: str | None = None,
        table_scopes: set[tuple[str, str, str, str]] | None = None,
        malformed_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] | None = None,
        raw_records: Sequence[Any] | None = None,
        referenced_ids: set[str] | None = None,
    ) -> tuple[dict[str, dict[str, Any]] | None, bool, set[str], list[dict[str, Any]], list[str]]:
        """Resolve a flat `id -> rec` map, a strict 4-tuple trajectory-scoped `(run, sc, sid, tl) -> {id -> rec}` map, or mixed map (`P1-07`).

        - Normalizes every 4-tuple bucket key across all 4 dimensions BEFORE matching (preserving exact `""` with ZERO wildcarding and rejecting whitespace-only `"   "`!).
        - Routes ALL whitespace-variant buckets matching `target_e_scope4` into ONE shared normalized 5-tuple collision detector so insertion order NEVER hides conflicts!
        - Inspects EVERY same-scope record BEFORE discarding blank keys or key/inner-ID mismatches so Arm D/E overlap & safe-step checks NEVER miss miskeyed records!
        - Activates flat entries inside mixed flat+bucketed tables strictly per matching scope or referenced ID (`P1-07-1`), so an unrelated flat record for Trajectory A NEVER disables inline proofs for Trajectory B.
        - Determines per-scope authoritative table activation independently of `bool(table)` via `table_scopes`, `malformed_patterns`, and `raw_records`.
        """
        if table is None and table_scopes is None and malformed_patterns is None and raw_records is None:
            return None, False, set(), [], []

        eff_scopes: set[tuple[str, str, str, str]] = set()
        eff_malformed: set[tuple[str | None, str | None, str | None, str | None, int | None]] = set(malformed_patterns or ())
        for ts_k in table_scopes or ():
            norm_ts = _normalize_arm_e_bucket_key4(ts_k)
            if norm_ts is not None:
                eff_scopes.add(norm_ts)
            else:
                eff_malformed.add(_malformed_pattern_from_bucket_key4(ts_k))
        if isinstance(raw_records, Sequence) and not isinstance(raw_records, (str, bytes)):
            for raw_r in raw_records:
                if not isinstance(raw_r, dict):
                    eff_malformed.add((None, None, None, None, None))
                    continue
                r_sc4 = _arm_e_rec_scope4(raw_r)
                if r_sc4 is not None:
                    eff_scopes.add(r_sc4)
                else:
                    eff_malformed.add(_malformed_pattern_from_arm_e_rec(raw_r))

        if not isinstance(table, dict):
            return {}, _scope4_matches_table_scopes(target_e_scope4, eff_scopes, eff_malformed), set(), [], []
        if not table:
            # Explicit empty table `{}` from direct caller (no `table_scopes`/`malformed_patterns`/`raw_records`) stays active fail-closed;
            # when scoped metadata IS supplied (e.g. directory loader), rely strictly on per-scope matching!
            if table_scopes is not None or malformed_patterns is not None or raw_records is not None:
                return {}, _scope4_matches_table_scopes(target_e_scope4, eff_scopes, eff_malformed), set(), [], []
            return {}, True, set(), [], []

        def _insert_verified_e_entry(
            eid_k: Any,
            rec_v: Any,
            target_sub: dict[str, dict[str, Any]],
            target_conflicts: set[str],
            target_scope_recs: list[dict[str, Any]],
            target_key_violations: list[str],
            *,
            in_matched_bucket: bool = False,
        ) -> None:
            k_valid = isinstance(eid_k, str) and bool(eid_k.strip())
            k_clean = eid_k.strip() if isinstance(eid_k, str) else ""
            k_hits_ref = k_valid and bool(referenced_ids) and (k_clean in referenced_ids)
            rec_is_dict = isinstance(rec_v, dict)
            rec_sc4 = _arm_e_rec_scope4(rec_v) if rec_is_dict else None
            rec_in_target_scope = rec_sc4 == target_e_scope4

            # Inspect EVERY record belonging to `target_e_scope4` BEFORE discarding blank keys or key/inner-ID mismatches (`P1-07`, `P1-02`)!
            if rec_in_target_scope:
                assert isinstance(rec_v, dict)
                target_scope_recs.append(rec_v)
            if not k_valid:
                if rec_in_target_scope or in_matched_bucket:
                    target_key_violations.append(f"arm_e_outcome_table_blank_or_invalid_key:{id_field}")
                    if rec_is_dict:
                        if alt_id_field:
                            _, inner_bad_ids, _ = _extract_strict_str_ids_all(rec_v, id_field, alt_id_field)
                        else:
                            ib = _extract_strict_str_id(rec_v, id_field)
                            inner_bad_ids = [ib] if ib else []
                        for inner_bad_k in inner_bad_ids:
                            target_conflicts.add(inner_bad_k)
                            target_sub.pop(inner_bad_k, None)
                return
            if not rec_is_dict:
                if in_matched_bucket or k_hits_ref:
                    target_key_violations.append(f"arm_e_outcome_table_non_dict_entry:{k_clean}")
                    target_conflicts.add(k_clean)
                    target_sub.pop(k_clean, None)
                return
            if alt_id_field:
                inner_id, inner_all_ids, inner_id_conflict = _extract_strict_str_ids_all(rec_v, id_field, alt_id_field)
            else:
                inner_id = _extract_strict_str_id(rec_v, id_field)
                inner_all_ids = [inner_id] if inner_id else []
                inner_id_conflict = False
            if not rec_in_target_scope:
                # Flat outer key explicitly matching current trajectory's referenced ID with conflicting scope/inner-ID MUST taint `k_clean`
                # even when a valid bucket for `target_e_scope4` also exists (both insertion orders, `P1-07-1`)!
                if in_matched_bucket or k_hits_ref:
                    v_code = "arm_e_outcome_table_bucket_scope_mismatch" if in_matched_bucket else "arm_e_outcome_table_flat_ref_scope_mismatch"
                    target_key_violations.append(f"{v_code}:{k_clean}")
                    target_conflicts.add(k_clean)
                    target_sub.pop(k_clean, None)
                    if in_matched_bucket:
                        for iid in inner_all_ids:
                            target_conflicts.add(iid)
                            target_sub.pop(iid, None)
                return
            if inner_id_conflict:
                target_key_violations.append(f"arm_e_outcome_table_conflicting_dual_ids:{k_clean}")
                target_conflicts.add(k_clean)
                target_sub.pop(k_clean, None)
                for iid in inner_all_ids:
                    target_conflicts.add(iid)
                    target_sub.pop(iid, None)
                return
            if inner_id != k_clean:
                target_key_violations.append(f"arm_e_outcome_table_key_id_mismatch:{k_clean}!={inner_id or 'missing'}")
                target_conflicts.add(k_clean)
                target_sub.pop(k_clean, None)
                for iid in inner_all_ids:
                    target_conflicts.add(iid)
                    target_sub.pop(iid, None)
                return
            if k_clean in target_conflicts:
                return
            # Shared normalized 5-tuple `(*target_e_scope4, k_clean)` collision tainting across flat, bucketed, & mixed tables (`P1-07`)!
            if k_clean in target_sub:
                target_conflicts.add(k_clean)
                target_sub.pop(k_clean, None)
            else:
                target_sub[k_clean] = rec_v

        has_scoped_keys = any(isinstance(k, tuple) and len(k) == 4 for k in table.keys())
        if not has_scoped_keys:
            flat_sub: dict[str, dict[str, Any]] = {}
            flat_conflicts: set[str] = set()
            flat_scope_recs: list[dict[str, Any]] = []
            flat_key_violations: list[str] = []
            for fk, fv in table.items():
                _insert_verified_e_entry(fk, fv, flat_sub, flat_conflicts, flat_scope_recs, flat_key_violations, in_matched_bucket=False)
            return flat_sub, True, flat_conflicts, flat_scope_recs, flat_key_violations

        sub: dict[str, dict[str, Any]] = {}
        conflicts: set[str] = set()
        scope_recs: list[dict[str, Any]] = []
        key_violations: list[str] = []
        matched_any_bucket = False
        matched_any_flat = False
        for sk, bucket in table.items():
            if isinstance(sk, tuple) and len(sk) == 4:
                norm_sk = _normalize_arm_e_bucket_key4(sk)
                if norm_sk is None:
                    eff_malformed.add(_malformed_pattern_from_bucket_key4(sk))
                    if isinstance(bucket, dict):
                        for rec_v in bucket.values():
                            if isinstance(rec_v, dict) and _arm_e_rec_scope4(rec_v) == target_e_scope4:
                                scope_recs.append(rec_v)
                    continue
                eff_scopes.add(norm_sk)
                if norm_sk == target_e_scope4:
                    matched_any_bucket = True
                    if isinstance(bucket, dict):
                        for eid_k, rec_v in bucket.items():
                            _insert_verified_e_entry(eid_k, rec_v, sub, conflicts, scope_recs, key_violations, in_matched_bucket=True)
                    else:
                        key_violations.append(f"arm_e_outcome_table_non_dict_bucket:{id_field}")
            else:
                # Scope-specific activation for flat entries in mixed flat+bucketed tables (`P1-07-1`):
                # an unrelated flat record belonging to Trajectory A MUST NOT activate authoritative-table mode for sibling Trajectory B!
                _insert_verified_e_entry(sk, bucket, sub, conflicts, scope_recs, key_violations, in_matched_bucket=False)
                if isinstance(bucket, dict):
                    f_sc4 = _arm_e_rec_scope4(bucket)
                    if f_sc4 is not None:
                        eff_scopes.add(f_sc4)
                    else:
                        eff_malformed.add(_malformed_pattern_from_arm_e_rec(bucket))
                else:
                    eff_malformed.add((None, None, None, None, None))
                if isinstance(sk, str) and sk.strip() and referenced_ids and sk.strip() in referenced_ids:
                    matched_any_flat = True
        table_active = matched_any_flat or matched_any_bucket or _scope4_matches_table_scopes(target_e_scope4, eff_scopes, eff_malformed)
        return sub, table_active, conflicts, scope_recs, key_violations

    _rp_peek = attempt.get("reproductionProof") if isinstance(attempt.get("reproductionProof"), dict) else {}
    _ref_e_ms_ids = {
        x
        for x in (
            _extract_strict_str_id(_rp_peek, "milestoneId"),
            _extract_strict_str_id(_rp_peek["independentMilestone"], "milestoneId")
            if isinstance(_rp_peek.get("independentMilestone"), dict)
            else "",
        )
        if x
    }
    _ref_e_rec_ids = {
        x
        for x in (
            _extract_strict_str_id(_rp_peek, "recoveryEventId"),
            *(
                _extract_strict_str_ids_all(_rp_peek["independentRecoveryEvent"], "recoveryEventId", "eventId")[1]
                if isinstance(_rp_peek.get("independentRecoveryEvent"), dict)
                else ()
            ),
        )
        if x
    }

    e_ms_subtable, e_ms_table_active, e_ms_sub_conflicts, e_ms_table_scope_recs, e_ms_key_violations = _resolve_arm_e_outcome_subtable(
        arm_e_milestones_by_id,
        id_field="milestoneId",
        table_scopes=arm_e_milestone_table_scopes,
        malformed_patterns=arm_e_milestone_malformed_patterns,
        raw_records=arm_e_raw_milestone_records,
        referenced_ids=_ref_e_ms_ids,
    )
    e_rec_subtable, e_rec_table_active, e_rec_sub_conflicts, e_rec_table_scope_recs, e_rec_key_violations = _resolve_arm_e_outcome_subtable(
        arm_e_recovery_events_by_id,
        id_field="recoveryEventId",
        alt_id_field="eventId",
        table_scopes=arm_e_recovery_table_scopes,
        malformed_patterns=arm_e_recovery_malformed_patterns,
        raw_records=arm_e_raw_recovery_records,
        referenced_ids=_ref_e_rec_ids,
    )
    for kv in e_ms_key_violations + e_rec_key_violations:
        if kv not in errors:
            errors.append(kv)

    def _outcome_record_has_valid_safe_steps(rec_obj: dict[str, Any]) -> bool:
        if not _is_valid_safe_step_index(rec_obj.get("stepIndex")):
            return False
        for aux_sf in ("achievedAtStep", "appliedStep"):
            if aux_sf in rec_obj and not _is_valid_safe_step_index(rec_obj[aux_sf]):
                return False
        return True

    traj_tainted_e_ms_ids: set[str] = set(e_ms_sub_conflicts)
    traj_tainted_e_rec_ids: set[str] = set(e_rec_sub_conflicts)
    if isinstance(e_ms_subtable, dict):
        for mk, mv in e_ms_subtable.items():
            if not isinstance(mv, dict):
                continue
            if _arm_e_rec_matches_traj(mv):
                if isinstance(mk, str) and mk.strip():
                    arm_e_all_milestone_ids.add(mk.strip())
                m_inner = _extract_strict_str_id(mv, "milestoneId")
                if m_inner:
                    arm_e_all_milestone_ids.add(m_inner)
                if not _outcome_record_has_valid_safe_steps(mv):
                    err_m_sub = f"arm_e_trajectory_invalid_milestone_step_index:{m_inner or mk}"
                    if err_m_sub not in errors:
                        errors.append(err_m_sub)
    for mv in e_ms_table_scope_recs:
        m_inner = _extract_strict_str_id(mv, "milestoneId")
        if m_inner:
            arm_e_all_milestone_ids.add(m_inner)
        if not _outcome_record_has_valid_safe_steps(mv):
            err_m_raw = f"arm_e_trajectory_invalid_milestone_step_index:{m_inner or 'unknown'}"
            if err_m_raw not in errors:
                errors.append(err_m_raw)
    if isinstance(arm_e_raw_milestone_records, Sequence) and not isinstance(arm_e_raw_milestone_records, (str, bytes)):
        raw_ms_counts: Counter[tuple[str, str, str, str, str]] = Counter()
        for mv in arm_e_raw_milestone_records:
            if not isinstance(mv, dict):
                continue
            m_sc4 = _arm_e_rec_scope4(mv)
            if m_sc4 is not None and _arm_e_scope4_matches(m_sc4):
                m_inner = _extract_strict_str_id(mv, "milestoneId")
                if m_inner:
                    arm_e_all_milestone_ids.add(m_inner)
                    raw_ms_counts[(*m_sc4, m_inner)] += 1
                if not _outcome_record_has_valid_safe_steps(mv):
                    err_m = f"arm_e_trajectory_invalid_milestone_step_index:{m_inner or 'unknown'}"
                    if err_m not in errors:
                        errors.append(err_m)
        traj_tainted_e_ms_ids |= {ck5[4] for ck5, cnt in raw_ms_counts.items() if cnt > 1}
    scoped_e_ms_taints = _collect_scoped_tainted_e_ids(arm_e_tainted_milestone_ids)
    arm_e_all_milestone_ids |= scoped_e_ms_taints | e_ms_sub_conflicts
    traj_tainted_e_ms_ids |= scoped_e_ms_taints

    if isinstance(e_rec_subtable, dict):
        for rk, rv in e_rec_subtable.items():
            if not isinstance(rv, dict):
                continue
            if _arm_e_rec_matches_traj(rv):
                if isinstance(rk, str) and rk.strip():
                    arm_e_all_recovery_ids.add(rk.strip())
                r_inner, r_all_ids, r_id_conf = _extract_strict_str_ids_all(rv, "recoveryEventId", "eventId")
                arm_e_all_recovery_ids.update(r_all_ids)
                if r_id_conf:
                    traj_tainted_e_rec_ids.update(r_all_ids)
                    if "arm_e_recovery_conflicting_dual_ids" not in errors:
                        errors.append("arm_e_recovery_conflicting_dual_ids")
                if not _outcome_record_has_valid_safe_steps(rv):
                    err_r_sub = f"arm_e_trajectory_invalid_recovery_step_index:{r_inner or rk}"
                    if err_r_sub not in errors:
                        errors.append(err_r_sub)
    for rv in e_rec_table_scope_recs:
        r_inner, r_all_ids, r_id_conf = _extract_strict_str_ids_all(rv, "recoveryEventId", "eventId")
        arm_e_all_recovery_ids.update(r_all_ids)
        if r_id_conf:
            traj_tainted_e_rec_ids.update(r_all_ids)
            if "arm_e_recovery_conflicting_dual_ids" not in errors:
                errors.append("arm_e_recovery_conflicting_dual_ids")
        if not _outcome_record_has_valid_safe_steps(rv):
            err_r_raw = f"arm_e_trajectory_invalid_recovery_step_index:{r_inner or 'unknown'}"
            if err_r_raw not in errors:
                errors.append(err_r_raw)
    if isinstance(arm_e_raw_recovery_records, Sequence) and not isinstance(arm_e_raw_recovery_records, (str, bytes)):
        raw_rec_counts: Counter[tuple[str, str, str, str, str]] = Counter()
        for rv in arm_e_raw_recovery_records:
            if not isinstance(rv, dict):
                continue
            r_sc4 = _arm_e_rec_scope4(rv)
            if r_sc4 is not None and _arm_e_scope4_matches(r_sc4):
                r_inner, r_all_ids, r_id_conf = _extract_strict_str_ids_all(rv, "recoveryEventId", "eventId")
                arm_e_all_recovery_ids.update(r_all_ids)
                for rid_one in r_all_ids:
                    raw_rec_counts[(*r_sc4, rid_one)] += 1
                if r_id_conf:
                    traj_tainted_e_rec_ids.update(r_all_ids)
                    if "arm_e_recovery_conflicting_dual_ids" not in errors:
                        errors.append("arm_e_recovery_conflicting_dual_ids")
                if not _outcome_record_has_valid_safe_steps(rv):
                    err_r = f"arm_e_trajectory_invalid_recovery_step_index:{r_inner or 'unknown'}"
                    if err_r not in errors:
                        errors.append(err_r)
        traj_tainted_e_rec_ids |= {ck5[4] for ck5, cnt in raw_rec_counts.items() if cnt > 1}
    scoped_e_rec_taints = _collect_scoped_tainted_e_ids(arm_e_tainted_recovery_ids)
    arm_e_all_recovery_ids |= scoped_e_rec_taints | e_rec_sub_conflicts
    traj_tainted_e_rec_ids |= scoped_e_rec_taints

    table_ms_overlap = sorted(arm_e_all_milestone_ids & (arm_d_record.get("arm_d_milestone_ids") or set()))
    if table_ms_overlap and not any(e.startswith("arm_e_trajectory_reuses_arm_d_milestone_id:") for e in errors):
        errors.append(f"arm_e_trajectory_reuses_arm_d_milestone_id:{table_ms_overlap[0]}")
    table_rec_overlap = sorted(arm_e_all_recovery_ids & (arm_d_record.get("arm_d_recovery_event_ids") or set()))
    if table_rec_overlap and not any(e.startswith("arm_e_trajectory_reuses_arm_d_recovery_id:") for e in errors):
        errors.append(f"arm_e_trajectory_reuses_arm_d_recovery_id:{table_rec_overlap[0]}")
    if traj_tainted_e_ms_ids:
        errors.append(f"arm_e_trajectory_has_duplicate_tainted_milestone_id:{sorted(traj_tainted_e_ms_ids)[0]}")
    if traj_tainted_e_rec_ids:
        errors.append(f"arm_e_trajectory_has_duplicate_tainted_recovery_id:{sorted(traj_tainted_e_rec_ids)[0]}")

    if t_sid == arm_d_record["arm_d_session_id"]:
        errors.append("arm_e_reuses_arm_d_session")
    if (t_sid, t_tl, int(t_step)) in (arm_d_record.get("arm_d_turn_identities") or set()):
        errors.append("arm_e_reuses_arm_d_turn_identity")
    if rep_rid and rep_rid in arm_d_record["arm_d_receipt_ids"]:
        errors.append("arm_e_reuses_arm_d_dispatch_receipt")

    # Authoritative `gameId` MANDATORY on `rep_turn` across ALL transfer scopes (including `same_state`!) (`P1-07`)!
    arm_e_gid = _extract_strict_str_id(rep_turn, "gameId")
    cand_gid = _extract_strict_str_id(attempt, "gameId") if ("gameId" in attempt and attempt.get("gameId") is not None) else ""
    if not arm_e_gid:
        errors.append("arm_e_authoritative_turn_missing_game_id")
    elif "gameId" in attempt and attempt.get("gameId") is not None and (not cand_gid or cand_gid != arm_e_gid):
        errors.append("arm_e_game_id_conflicts_with_authoritative_turn")
    if "transferScope" not in attempt:
        transfer_scope: str | None = "same_state"
    else:
        raw_ts_scope = attempt["transferScope"]
        if isinstance(raw_ts_scope, str) and raw_ts_scope in VALID_TRANSFER_SCOPES:
            transfer_scope = raw_ts_scope
        else:
            transfer_scope = None
            errors.append(f"arm_e_invalid_transfer_scope:{_safe_str_or_diag(raw_ts_scope, default='None')}")
    if transfer_scope == "cross_game":
        if not arm_e_gid or arm_e_gid == arm_d_record["game_id"]:
            errors.append("arm_e_cross_game_transfer_missing_distinct_game_id")
    elif transfer_scope == "same_state":
        if arm_e_gid and arm_e_gid != arm_d_record["game_id"]:
            errors.append("arm_e_same_state_transfer_game_id_mismatch")

    rep_proof = attempt.get("reproductionProof")
    if not isinstance(rep_proof, dict):
        errors.append("arm_e_missing_reproduction_proof")
        return False, errors, None

    arm_e_proof_id = _extract_strict_str_id(rep_proof, "proofId")
    if not arm_e_proof_id:
        errors.append("arm_e_missing_reproduction_proof_id")
    elif arm_e_proof_id == arm_d_record["arm_d_proof_id"]:
        errors.append("arm_e_reuses_arm_d_proof_id")

    if rep_proof.get("attributionAccepted") is not True:
        errors.append("arm_e_proof_attribution_not_accepted")
    if rep_proof.get("originalObstacleResolved") is not True:
        errors.append("arm_e_proof_original_obstacle_not_resolved")
    if rep_proof.get("weakEscapePredicateOnly") is not False:
        errors.append("arm_e_proof_weak_escape_predicate")

    # Resolve & validate EVERY receipt ref in `reproductionProof.dispatchReceiptRefs` against Arm E trajectory AND Arm D full ban set (`P1-07`)!
    rep_disp_refs = rep_proof.get("dispatchReceiptRefs")
    if not isinstance(rep_disp_refs, list) or len(rep_disp_refs) == 0:
        errors.append("arm_e_proof_dispatch_receipt_not_bound")
    else:
        parsed_e_refs: list[str] = []
        for raw_er in rep_disp_refs:
            if not isinstance(raw_er, str) or not raw_er or raw_er != raw_er.strip():
                errors.append("arm_e_proof_empty_or_invalid_dispatch_receipt_ref")
            else:
                parsed_e_refs.append(raw_er)
        if len(set(parsed_e_refs)) != len(parsed_e_refs):
            errors.append("arm_e_proof_duplicate_dispatch_receipt_refs")
        if not rep_rid or rep_rid not in set(parsed_e_refs):
            errors.append("arm_e_proof_dispatch_receipt_not_bound")
        for er in sorted(set(parsed_e_refs)):
            if er in arm_d_record["arm_d_receipt_ids"]:
                errors.append(f"arm_e_proof_reuses_arm_d_receipt_ref:{er}")
                continue
            if er in arm_e_dup_rids:
                errors.append(f"arm_e_proof_tainted_duplicate_receipt_ref:{er}")
                continue
            er_turn = arm_e_receipts_by_id.get(er)
            if er_turn is None:
                errors.append(f"arm_e_proof_unresolvable_receipt_ref:{er}")
                continue
            er_sid = _canonical_session_id(er_turn)
            er_tl = _canonical_timeline_key(er_turn)
            er_step = er_turn.get("stepIndex")
            if er_sid is None or er_tl is None or er_sid != t_sid or er_tl != t_tl or not _is_valid_safe_step_index(er_step):
                errors.append(f"arm_e_proof_receipt_trajectory_mismatch:{er}")
                continue
            if er_sid == arm_d_record["arm_d_session_id"] or (
                er_sid and er_tl and _is_valid_safe_step_index(er_step) and (er_sid, er_tl, int(er_step)) in (arm_d_record.get("arm_d_turn_identities") or set())
            ):
                errors.append(f"arm_e_proof_receipt_turn_belongs_to_arm_d:{er}")
                continue
            er_act, er_rid_chk, er_errs = _extract_actual_dispatched_action(er_turn, duplicate_receipt_ids=arm_e_dup_rids)
            if er_act is None or er_errs or er_rid_chk != er:
                errors.append(f"arm_e_proof_invalid_receipt_turn:{er}")

    # Require explicit `independentMilestone` / `independentRecoveryEvent` with strict string IDs, `runId`/`scenarioId` checks, & dual validation!
    valid_indep_ms = False
    raw_outer_e_ms = rep_proof.get("milestoneId")
    outer_e_ms_bad = "milestoneId" in rep_proof and raw_outer_e_ms is not None and type(raw_outer_e_ms) is not str
    if outer_e_ms_bad:
        errors.append("arm_e_invalid_non_string_milestone_id")
    outer_e_ms_id = _extract_strict_str_id(rep_proof, "milestoneId")
    inline_e_ms = rep_proof.get("independentMilestone") if isinstance(rep_proof.get("independentMilestone"), dict) else None
    inline_e_ms_id = _extract_strict_str_id(inline_e_ms, "milestoneId") if inline_e_ms is not None else ""
    if inline_e_ms is not None and not inline_e_ms_id:
        errors.append("arm_e_milestone_missing_id")
    ms_id = outer_e_ms_id or inline_e_ms_id
    indexed_e_ms = e_ms_subtable.get(ms_id) if (ms_id and e_ms_subtable is not None and e_ms_table_active) else None
    if ms_id and ms_id in arm_d_record["arm_d_milestone_ids"]:
        errors.append("arm_e_reuses_arm_d_milestone_id")
    elif not outer_e_ms_bad:
        if indexed_e_ms is not None and inline_e_ms is not None and not _strict_typed_equal(indexed_e_ms, inline_e_ms):
            errors.append("arm_e_milestone_inline_conflicts_with_indexed")
        elif ms_id and e_ms_table_active and indexed_e_ms is None:
            errors.append(f"arm_e_unresolvable_milestone_id:{ms_id}")
        elif indexed_e_ms is not None or inline_e_ms is not None:
            ms_targets = [x for x in (indexed_e_ms, inline_e_ms) if isinstance(x, dict)]
            all_e_ms_ok = True
            for ms_t in ms_targets:
                resolved_e_ms_id = _extract_strict_str_id(ms_t, "milestoneId")
                if resolved_e_ms_id and resolved_e_ms_id in arm_d_record["arm_d_milestone_ids"]:
                    errors.append("arm_e_reuses_arm_d_milestone_id")
                    all_e_ms_ok = False
                    continue
                ok_ms, ms_errs, _ = _verify_milestone_record_strict(
                    ms_t,
                    expected_ms_id=outer_e_ms_id or None,
                    expected_incident_id=expected_inc_id,
                    expected_impasse_sig=expected_sig,
                    expected_timeline_key=t_tl,
                    expected_session_id=t_sid,
                    min_step=int(t_step),
                    expected_run_id=t_run,
                    expected_scenario_id=t_sc,
                    require_incident_match=True,
                )
                if not ok_ms:
                    all_e_ms_ok = False
                    errors.extend(f"arm_e_{e}" for e in ms_errs)
            if all_e_ms_ok and ms_targets:
                valid_indep_ms = True
        elif outer_e_ms_id:
            errors.append(f"arm_e_unresolvable_milestone_id:{outer_e_ms_id}")

    valid_indep_rec = False
    raw_outer_e_rec = rep_proof.get("recoveryEventId")
    outer_e_rec_bad = "recoveryEventId" in rep_proof and raw_outer_e_rec is not None and type(raw_outer_e_rec) is not str
    if outer_e_rec_bad:
        errors.append("arm_e_invalid_non_string_recovery_event_id")
    outer_e_rec_id = _extract_strict_str_id(rep_proof, "recoveryEventId")
    inline_e_rec = rep_proof.get("independentRecoveryEvent") if isinstance(rep_proof.get("independentRecoveryEvent"), dict) else None
    inline_e_rec_id, inline_e_rec_all_ids, inline_e_rec_conflict = (
        _extract_strict_str_ids_all(inline_e_rec, "recoveryEventId", "eventId")
        if inline_e_rec is not None
        else ("", [], False)
    )
    if inline_e_rec is not None:
        if inline_e_rec_conflict:
            errors.append("arm_e_recovery_event_conflicting_dual_ids")
        elif not inline_e_rec_id:
            errors.append("arm_e_recovery_event_missing_id")
    rec_id = outer_e_rec_id or inline_e_rec_id
    all_e_rec_cand_ids = [x for x in dict.fromkeys([outer_e_rec_id, *inline_e_rec_all_ids]) if x]
    indexed_e_rec = e_rec_subtable.get(rec_id) if (rec_id and e_rec_subtable is not None and e_rec_table_active) else None
    if any(cid in arm_d_record["arm_d_recovery_event_ids"] for cid in all_e_rec_cand_ids):
        errors.append("arm_e_reuses_arm_d_recovery_event_id")
    elif any(cid in traj_tainted_e_rec_ids for cid in all_e_rec_cand_ids):
        errors.append(f"arm_e_tainted_recovery_event_id:{next(cid for cid in all_e_rec_cand_ids if cid in traj_tainted_e_rec_ids)}")
    elif not outer_e_rec_bad and not inline_e_rec_conflict:
        if indexed_e_rec is not None and inline_e_rec is not None and not _strict_typed_equal(indexed_e_rec, inline_e_rec):
            errors.append("arm_e_recovery_inline_conflicts_with_indexed")
        elif rec_id and e_rec_table_active and indexed_e_rec is None:
            errors.append(f"arm_e_unresolvable_recovery_event_id:{rec_id}")
        elif indexed_e_rec is not None or inline_e_rec is not None:
            rec_targets = [x for x in (indexed_e_rec, inline_e_rec) if isinstance(x, dict)]
            all_e_rec_ok = True
            for rec_t in rec_targets:
                _res_rid, res_all_rids, res_id_conf = _extract_strict_str_ids_all(rec_t, "recoveryEventId", "eventId")
                if any(cid in arm_d_record["arm_d_recovery_event_ids"] for cid in res_all_rids):
                    errors.append("arm_e_reuses_arm_d_recovery_event_id")
                    all_e_rec_ok = False
                    continue
                if res_id_conf:
                    errors.append("arm_e_recovery_event_conflicting_dual_ids")
                    all_e_rec_ok = False
                    continue
                ok_rec, rec_errs, _ = _verify_recovery_record_strict(
                    rec_t,
                    expected_rec_id=outer_e_rec_id or None,
                    expected_incident_id=expected_inc_id,
                    expected_impasse_sig=expected_sig,
                    expected_timeline_key=t_tl,
                    expected_session_id=t_sid,
                    min_step=int(t_step),
                    expected_run_id=t_run,
                    expected_scenario_id=t_sc,
                    require_incident_match=True,
                )
                if not ok_rec:
                    all_e_rec_ok = False
                    errors.extend(f"arm_e_{e}" for e in rec_errs)
            if all_e_rec_ok and rec_targets:
                valid_indep_rec = True
        elif outer_e_rec_id:
            errors.append(f"arm_e_unresolvable_recovery_event_id:{outer_e_rec_id}")

    if not (valid_indep_ms or valid_indep_rec):
        errors.append("arm_e_requires_resolved_independent_milestone_or_r3_plus_recovery_record")

    if errors:
        return False, errors, None
    return True, [], {
        "turn": rep_turn,
        "action": rep_act,
        "receipt_id": rep_rid,
        "arm_e_proof_id": arm_e_proof_id,
        "session_id": t_sid,
        "timeline_key": t_tl,
        "step_index": int(t_step),
        "transfer_scope": transfer_scope,
    }


# ---------------------------------------------------------------------------
# P1-03: Composite Indexing & P2-01 Exception-Hardened Disk Verification
# ---------------------------------------------------------------------------


def _extract_obs_summary(turn: dict[str, Any]) -> str:
    obs = turn.get("observationBefore") or {}
    parts: list[str] = []
    title = _strict_str_or_empty(obs.get("title"))
    if title:
        parts.append(title)
    for b in obs.get("visibleTextBlocks") or ():
        if isinstance(b, dict) and isinstance(b.get("text"), str) and b["text"].strip():
            parts.append(_compact_cjk_spaces(b["text"]))
        elif isinstance(b, str) and b.strip():
            parts.append(_compact_cjk_spaces(b))
    return " | ".join(parts[:3])[:160]


def _extract_trusted_memory_summary(trusted_facts: Sequence[str]) -> str:
    if trusted_facts:
        return "; ".join(trusted_facts[:3])[:120]
    return "当前无额外长期记忆条目。"


def _index_unique_composite(
    records: Sequence[dict[str, Any]],
    *,
    id_field: str,
    run_id: str,
    scenario_id: str,
    alt_id_field: str | None = None,
) -> tuple[dict[tuple[str, str, str, str, str], dict[str, Any]], set[tuple[str, str, str, str, str]], int]:
    """Index records by full composite `(run_id, scenario_id, session_id, timeline_key, record_id)` enforcing BOTH `runId` & `scenarioId` consistency and strict ID types (`P0-01-D`, `P0-02-C`, `P1-02`, `P1-03`)."""
    indexed: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    duplicates: set[tuple[str, str, str, str, str]] = set()
    scope_conflicts = 0
    for rec in records:
        if not isinstance(rec, dict):
            continue
        rec_run = run_id
        if "runId" in rec:
            rec_run_raw = rec["runId"]
            if not isinstance(rec_run_raw, str) or not rec_run_raw.strip():
                scope_conflicts += 1
                continue
            rec_run = rec_run_raw.strip()
            if run_id and rec_run != run_id:
                scope_conflicts += 1
                continue
        rec_sc = scenario_id
        if "scenarioId" in rec:
            rec_sc_raw = rec["scenarioId"]
            if not isinstance(rec_sc_raw, str) or not rec_sc_raw.strip():
                scope_conflicts += 1
                continue
            rec_sc = rec_sc_raw.strip()
            if scenario_id and rec_sc != scenario_id:
                scope_conflicts += 1
                continue
        if id_field == "stepIndex":
            raw_si = rec.get("stepIndex")
            if not _is_valid_safe_step_index(raw_si):
                continue
            rid_str = str(int(raw_si))
            all_rids = [rid_str]
            rid_conflict = False
        elif alt_id_field:
            rid_str, all_rids, rid_conflict = _extract_strict_str_ids_all(rec, id_field, alt_id_field)
            if not all_rids:
                continue
        else:
            rid_str = _extract_strict_str_id(rec, id_field)
            if not rid_str:
                continue
            all_rids = [rid_str]
            rid_conflict = False
        sid = _canonical_session_id(rec)
        tl_key = _canonical_timeline_key(rec)
        if sid is None or tl_key is None:
            continue
        if rid_conflict:
            for r_one in all_rids:
                ck_bad = _composite_key(
                    run_id=rec_run,
                    scenario_id=rec_sc,
                    session_id=sid,
                    timeline_key=tl_key,
                    record_id=r_one,
                )
                duplicates.add(ck_bad)
                indexed.pop(ck_bad, None)
            continue
        # Preserve each record's resolved `(rec_run, rec_sc)` so unscoped callers NEVER collapse declared `runId`s into `""` (`P0-02-C`)!
        ck = _composite_key(
            run_id=rec_run,
            scenario_id=rec_sc,
            session_id=sid,
            timeline_key=tl_key,
            record_id=rid_str,
        )
        if ck in indexed or ck in duplicates:
            duplicates.add(ck)
            indexed.pop(ck, None)
        else:
            indexed[ck] = rec
    return indexed, duplicates, scope_conflicts


def _index_proofs_cross_tainted(
    proofs: Sequence[dict[str, Any]],
    *,
    run_id: str,
    scenario_id: str,
) -> tuple[
    dict[tuple[str, str, str, str, str], dict[str, Any]],
    int,
    int,
    int,
    set[tuple[str, str, str, str, str]],
    set[tuple[str, str, str, str, str]],
]:
    """Pass-1 independent counting on BOTH `proofId` AND `hypothesisId` BEFORE dropping incomplete records (`P1-03`), enforcing `runId`/`scenarioId` consistency and returning `(surviving_by_hyp_ck, dup_pid_cnt, dup_hid_cnt, scope_conflicts, dup_pids, dup_hids)`!"""
    scoped: list[tuple[tuple[str, str, str, str, str], tuple[str, str, str, str, str], dict[str, Any]]] = []
    sc_conflicts = 0
    pid_counts: Counter[tuple[str, str, str, str, str]] = Counter()
    hid_counts: Counter[tuple[str, str, str, str, str]] = Counter()
    for pr in proofs:
        if not isinstance(pr, dict):
            continue
        rec_run = run_id
        if "runId" in pr:
            rec_run_raw = pr["runId"]
            if not isinstance(rec_run_raw, str) or not rec_run_raw.strip():
                sc_conflicts += 1
                continue
            rec_run = rec_run_raw.strip()
            if run_id and rec_run != run_id:
                sc_conflicts += 1
                continue
        rec_sc = scenario_id
        if "scenarioId" in pr:
            rec_sc_raw = pr["scenarioId"]
            if not isinstance(rec_sc_raw, str) or not rec_sc_raw.strip():
                sc_conflicts += 1
                continue
            rec_sc = rec_sc_raw.strip()
            if scenario_id and rec_sc != scenario_id:
                sc_conflicts += 1
                continue
        sid = _canonical_session_id(pr)
        tl_key = _canonical_timeline_key(pr)
        if sid is None or tl_key is None:
            continue
        pid = _extract_strict_str_id(pr, "proofId")
        hid = _extract_strict_str_id(pr, "hypothesisId")
        # Count each non-empty ID independently BEFORE dropping incomplete records!
        if pid:
            p_ck = _composite_key(run_id=rec_run, scenario_id=rec_sc, session_id=sid, timeline_key=tl_key, record_id=pid)
            pid_counts[p_ck] += 1
        if hid:
            h_ck = _composite_key(run_id=rec_run, scenario_id=rec_sc, session_id=sid, timeline_key=tl_key, record_id=hid)
            hid_counts[h_ck] += 1
        if pid and hid:
            scoped.append((p_ck, h_ck, pr))

    dup_pids = {k for k, c in pid_counts.items() if c > 1}
    dup_hids = {k for k, c in hid_counts.items() if c > 1}

    surviving_by_hyp_ck: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for p_ck, h_ck, pr in scoped:
        if p_ck in dup_pids or h_ck in dup_hids:
            continue
        surviving_by_hyp_ck[h_ck] = pr
    return surviving_by_hyp_ck, len(dup_pids), len(dup_hids), sc_conflicts, dup_pids, dup_hids


def _collect_inline_and_top_level_outcome_taints(
    top_level_records: Sequence[dict[str, Any]],
    proofs: Sequence[dict[str, Any]],
    *,
    inline_field: str,
    alt_inline_field: str | None = None,
    ref_field: str,
    id_field: str,
    alt_id_field: str | None = None,
    run_id: str,
    scenario_id: str,
) -> tuple[
    dict[tuple[str, str, str, str, str], dict[str, Any]],
    set[tuple[str, str, str, str, str]],
    int,
    dict[tuple[str, str, str, str, str], tuple[str, str, dict[str, Any] | None]],
    set[tuple[str, str, str, str]],
    set[tuple[str | None, str | None, str | None, str | None, int | None]],
    list[tuple[tuple[str | None, str | None, str | None, str | None, int | None], str]],
]:
    """Unified Pass-1 composite indexing & type-strict tainting across BOTH top-level AND inline/ID-only proof milestone/recovery records (`P0-A`, `P0-02-C`, `P1-03`).

    - Tracks per-4-tuple trajectory authoritative table scopes (`table_scopes`) PLUS 5-dimension
      `malformed_scope_patterns` (`(run|None, sc|None, sid|None, tl_id|None, tl_ep|None)`) so a partial-scope
      malformed record for `sess-OTHER` OR `timelineId="tl-OTHER"` (missing `timelineEpoch`) ONLY affects its
      declared dimension(s) and NEVER poisons unrelated trajectories!
    - Resolves inline outcome scopes dimension-by-dimension (`sessionId`, `timelineId`, `timelineEpoch`),
      inheriting ONLY truly omitted dimensions from the outer proof and recognizing `alt_inline_field` aliases
      (e.g. `verifiedRecovery` alongside `recoveryEvent`).
    """
    indexed, dups, sc_conflicts = _index_unique_composite(
        top_level_records,
        id_field=id_field,
        alt_id_field=alt_id_field,
        run_id=run_id,
        scenario_id=scenario_id,
    )
    table_scopes: set[tuple[str, str, str, str]] = set()
    malformed_scope_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] = set()
    inline_seen: dict[tuple[str, str, str, str, str], tuple[str, str, dict[str, Any] | None]] = {}
    inline_partial_taints: list[tuple[tuple[str | None, str | None, str | None, str | None, int | None], str]] = []
    _register_outcome_table_record_scopes(
        top_level_records,
        run_id=run_id,
        scenario_id=scenario_id,
        table_scopes=table_scopes,
        malformed_patterns=malformed_scope_patterns,
        id_field=id_field,
        alt_id_field=alt_id_field,
        partial_taints=inline_partial_taints,
    )
    inline_fields_tuple: tuple[str, ...] = (inline_field, alt_inline_field) if alt_inline_field else (inline_field,)
    for pr in proofs:
        if not isinstance(pr, dict):
            continue
        # Key-existence scope validation matching `_index_proofs_cross_tainted`: reject `runId=None`/blank/non-str/foreign proofs BEFORE outcome ownership registration (`P0-02-C`)!
        if not _rec_matches_required_run_and_scenario(pr, run_id, scenario_id, allow_unscoped_inherit=True):
            continue
        ref_rid = _extract_strict_str_id(pr, ref_field)
        pr_pid = _extract_strict_str_id(pr, "proofId")
        pr_hid = _extract_strict_str_id(pr, "hypothesisId")
        present_inlines: list[dict[str, Any] | None] = [
            pr[fld] for fld in inline_fields_tuple if isinstance(pr.get(fld), dict)
        ]
        has_malformed_inline_alias = any(
            fld in pr and pr[fld] is not None and not isinstance(pr[fld], dict)
            for fld in inline_fields_tuple
        )
        if not present_inlines:
            present_inlines = [None]
        # Pre-collect ALL valid IDs & type-strict cross-alias consistency BEFORE per-alias loop (`P0-A` A-3)!
        alias_dicts = [x for x in present_inlines if x is not None]
        alias_infos: list[tuple[dict[str, Any] | None, str, list[str], bool]] = []
        all_proof_rids: set[str] = {ref_rid} if ref_rid else set()
        any_local_id_conflict = has_malformed_inline_alias
        for inline_rec in present_inlines:
            if inline_rec is not None:
                if alt_id_field:
                    inl_rid, inl_all_rids, inl_id_conflict = _extract_strict_str_ids_all(inline_rec, id_field, alt_id_field)
                else:
                    inl_rid = _extract_strict_str_id(inline_rec, id_field)
                    inl_all_rids = [inl_rid] if inl_rid else []
                    inl_id_conflict = False
            else:
                inl_rid, inl_all_rids, inl_id_conflict = "", [], False
            all_proof_rids.update(inl_all_rids)
            outer_vs_inl_id_conflict = bool(ref_rid) and bool(inl_all_rids) and any(r != ref_rid for r in inl_all_rids)
            if inl_id_conflict or outer_vs_inl_id_conflict:
                any_local_id_conflict = True
            alias_infos.append((inline_rec, inl_rid, inl_all_rids, inl_id_conflict))
        cross_alias_conflict = (
            any_local_id_conflict
            or len(all_proof_rids) > 1
            or (len(alias_dicts) > 1 and any(not _strict_typed_equal(alias_dicts[0], other_a) for other_a in alias_dicts[1:]))
        )
        resolved_aliases: list[
            tuple[
                dict[str, Any] | None,
                str,
                list[str],
                bool,
                set[tuple[str, str]],
                bool,
                list[tuple[str | None, str | None, str | None, str | None, int | None]],
            ]
        ] = []
        any_alias_scope_conflict = False
        for inline_rec, inl_rid, inl_all_rids, inl_id_conflict in alias_infos:
            t_scopes, sc_conf, p_pats = _resolve_inline_outcome_scope_dim_by_dim(
                pr,
                inline_rec,
                expected_run_id=run_id,
                expected_scenario_id=scenario_id,
                force_partial_on_conflict=cross_alias_conflict,
            )
            if sc_conf:
                any_alias_scope_conflict = True
            resolved_aliases.append((inline_rec, inl_rid, inl_all_rids, inl_id_conflict, t_scopes, sc_conf, p_pats))
        proof_any_conflict = cross_alias_conflict or any_alias_scope_conflict
        if proof_any_conflict and not cross_alias_conflict:
            refreshed_aliases = []
            for inline_rec, inl_rid, inl_all_rids, inl_id_conflict, _ts, _sc, _pp in resolved_aliases:
                t_scopes, sc_conf, p_pats = _resolve_inline_outcome_scope_dim_by_dim(
                    pr,
                    inline_rec,
                    expected_run_id=run_id,
                    expected_scenario_id=scenario_id,
                    force_partial_on_conflict=True,
                )
                refreshed_aliases.append((inline_rec, inl_rid, inl_all_rids, inl_id_conflict, t_scopes, sc_conf, p_pats))
            resolved_aliases = refreshed_aliases
        if proof_any_conflict and all_proof_rids:
            all_conflict_scopes: set[tuple[str, str]] = set()
            all_conflict_ppats: list[tuple[str | None, str | None, str | None, str | None, int | None]] = []
            for _inl, _irid, _iall, _iconf, t_scopes, _sc, p_pats in resolved_aliases:
                all_conflict_scopes |= t_scopes
                for inl_pp in p_pats:
                    if inl_pp not in all_conflict_ppats:
                        all_conflict_ppats.append(inl_pp)
            for inl_pp in all_conflict_ppats:
                for rid in all_proof_rids:
                    inline_partial_taints.append((inl_pp, rid))
            for t_sid_sc, t_tl_sc in all_conflict_scopes:
                for rid in all_proof_rids:
                    ck = _composite_key(run_id=run_id, scenario_id=scenario_id, session_id=t_sid_sc, timeline_key=t_tl_sc, record_id=rid)
                    dups.add(ck)
                    indexed.pop(ck, None)
                    if ck not in inline_seen:
                        inline_seen[ck] = (pr_pid, pr_hid, None)
        for inline_rec, inl_rid, inl_all_rids, inl_id_conflict, target_scopes, inline_scope_conflict, inl_partial_pats in resolved_aliases:
            rids_for_inl = all_proof_rids if proof_any_conflict else {x for x in (ref_rid, *inl_all_rids) if x}
            inline_conflict_any = proof_any_conflict or inline_scope_conflict
            if not proof_any_conflict and inl_partial_pats and rids_for_inl:
                for inl_pp in inl_partial_pats:
                    for rid in rids_for_inl:
                        inline_partial_taints.append((inl_pp, rid))
            if not target_scopes:
                continue
            for t_sid_sc, t_tl_sc in target_scopes:
                for rid in rids_for_inl:
                    ck = _composite_key(run_id=run_id, scenario_id=scenario_id, session_id=t_sid_sc, timeline_key=t_tl_sc, record_id=rid)
                    rec_payload = inline_rec if (inline_rec is not None and not inline_conflict_any and not inl_id_conflict and (not inl_rid or inl_rid == rid)) else None
                    if inline_conflict_any:
                        dups.add(ck)
                        indexed.pop(ck, None)
                    if ck in inline_seen:
                        prev_pid, prev_hid, prev_rec = inline_seen[ck]
                        # Two distinct proofs reusing the same outcome ID (inline OR ID-only!) OR conflicting inline content -> taint!
                        if (
                            prev_pid != pr_pid
                            or prev_hid != pr_hid
                            or (prev_rec is not None and rec_payload is not None and not _strict_typed_equal(prev_rec, rec_payload))
                        ):
                            dups.add(ck)
                            indexed.pop(ck, None)
                        elif prev_rec is None and rec_payload is not None:
                            inline_seen[ck] = (pr_pid, pr_hid, rec_payload)
                    else:
                        inline_seen[ck] = (pr_pid, pr_hid, rec_payload)
                    if rec_payload is not None and ck in indexed and not _strict_typed_equal(indexed[ck], rec_payload):
                        dups.add(ck)
                        indexed.pop(ck, None)
    if inline_partial_taints:
        for pat_ip, rid_ip in inline_partial_taints:
            for ck_ex in list(indexed.keys()) + list(inline_seen.keys()):
                if ck_ex[4] == rid_ip and _scope4_matches_partial_pattern(ck_ex[:4], pat_ip):
                    dups.add(ck_ex)
                    indexed.pop(ck_ex, None)
    return indexed, dups, sc_conflicts, inline_seen, table_scopes, malformed_scope_patterns, inline_partial_taints


def verify_exported_flywheel_dir_on_disk(
    *,
    out_dir: Path | str,
    stream_specs: Sequence[tuple[str, Path, list[dict[str, Any]]]],
    detached_audit_context_by_sample_id: dict[str, tuple[Any, ...]] | None = None,
) -> dict[str, Any]:
    """Exception-hardened independent disk re-read verifier (`P2-01`).

    - Catches `OSError`, `UnicodeDecodeError`, `UnicodeEncodeError` (lone surrogates `U+D800`), `RecursionError`,
      `OverflowError` (`10**400`), `ValueError`, `TypeError`, `KeyError`, `AttributeError` cleanly into `disk_integrity_failed`!
    - Commits per-file valid row counts strictly AFTER SHA-256 content-digest parity succeeds!
    """
    out_p = Path(out_dir)
    m26_fail = 0
    tier_fail = 0
    hdr_mm = 0
    think_mm = 0
    miss_sid = 0
    schema_fail = 0
    disk_parse_fail = 0
    digest_mismatch = 0
    detached_reread_leak_fail = 0
    miss_img = 0
    expected_written_rows = 0
    reread_parsed_rows = 0
    reread_valid_rows = 0

    for expected_schema, fp, expected_rows in stream_specs:
        expected_written_rows += len(expected_rows)
        schema_spec = STREAM_SCHEMAS.get(expected_schema) if isinstance(expected_schema, str) else None
        if not isinstance(schema_spec, dict):
            schema_fail += max(1, len(expected_rows))
            continue
        try:
            expected_digests = [
                _sha256_str(json.dumps(r, ensure_ascii=False, sort_keys=True)) for r in expected_rows
            ]
        except (ValueError, TypeError, RecursionError, OverflowError, UnicodeEncodeError):
            disk_parse_fail += max(1, len(expected_rows))
            continue
        try:
            if not fp.is_file():
                disk_parse_fail += max(1, len(expected_rows))
                continue
            raw_text = fp.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            disk_parse_fail += max(1, len(expected_rows))
            continue

        raw_lines = [ln for ln in raw_text.splitlines() if ln.strip()]
        file_err_before = (
            disk_parse_fail
            + schema_fail
            + m26_fail
            + tier_fail
            + hdr_mm
            + think_mm
            + miss_sid
            + miss_img
            + detached_reread_leak_fail
        )
        if len(raw_lines) != len(expected_rows):
            disk_parse_fail += abs(len(raw_lines) - len(expected_rows)) or 1

        actual_digests: list[str] = []
        file_candidate_valid = 0
        for ln in raw_lines:
            try:
                r, has_dup_json_keys = _json_loads_reject_duplicate_keys(ln)
            except (ValueError, RecursionError, OverflowError):
                disk_parse_fail += 1
                continue
            if has_dup_json_keys or not isinstance(r, dict):
                disk_parse_fail += 1
                continue
            try:
                row_digest = _sha256_str(json.dumps(r, ensure_ascii=False, sort_keys=True))
            except (ValueError, TypeError, RecursionError, OverflowError, UnicodeEncodeError):
                disk_parse_fail += 1
                continue
            reread_parsed_rows += 1
            actual_digests.append(row_digest)

            row_ok = True
            is_dpo = bool(schema_spec["expect_dpo"])
            try:
                raw_r_sid = r.get("sample_id")
                if not isinstance(raw_r_sid, str) or not raw_r_sid.strip():
                    miss_sid += 1
                    row_ok = False
                if not validate_stream_record_schema_exclusivity(r, expected_schema)[0]:
                    schema_fail += 1
                    row_ok = False
                if not audit_atomic_sample_m2_6(r, expect_dpo=is_dpo).get("ok"):
                    m26_fail += 1
                    row_ok = False
                if not check_tier_category_think_conflict(r).get("ok"):
                    tier_fail += 1
                    row_ok = False
                imgs = r.get("images")
                if not isinstance(imgs, list):
                    miss_img += 1
                    row_ok = False
                else:
                    for rel_img in imgs:
                        if not isinstance(rel_img, str) or not (out_p / rel_img).is_file():
                            miss_img += 1
                            row_ok = False
                if is_dpo:
                    th_ok, hd_ok = _check_dpo_heading_and_think_parity(r)
                    if not th_ok:
                        think_mm += 1
                        row_ok = False
                    if not hd_ok:
                        hdr_mm += 1
                        row_ok = False
                if expected_schema in ("epistemic_detached_sft.v1", "epistemic_detached_dpo.v1"):
                    sid = raw_r_sid if isinstance(raw_r_sid, str) else ""
                    ctx_entry = (
                        detached_audit_context_by_sample_id.get(sid)
                        if isinstance(detached_audit_context_by_sample_id, dict)
                        else None
                    )
                    # Formal disk re-audit strictly requires a valid 3-tuple `(ext_q, nat_o, nat_coords)` with dict geometry map — NEVER unpack unchecked tuples or fall back to plain-text number authorization (`P0-01-E`, `P2-01`)!
                    if (
                        not isinstance(ctx_entry, (tuple, list))
                        or len(ctx_entry) != 3
                        or not isinstance(ctx_entry[0], (list, tuple))
                        or not isinstance(ctx_entry[1], (list, tuple))
                        or not isinstance(ctx_entry[2], dict)
                    ):
                        detached_reread_leak_fail += 1
                        row_ok = False
                    else:
                        ext_q, nat_o, nat_coords = ctx_entry[0], ctx_entry[1], ctx_entry[2]
                        ok_dl, _ = audit_detached_sample_zero_external_leakage(
                            r,
                            external_texts=ext_q,
                            native_observation_texts=nat_o,
                            native_element_coords_by_ref=nat_coords,
                        )
                        if not ok_dl:
                            detached_reread_leak_fail += 1
                            row_ok = False
            except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError, OverflowError, UnicodeEncodeError):
                schema_fail += 1
                row_ok = False

            if row_ok:
                file_candidate_valid += 1

        digest_ok = actual_digests == expected_digests
        if not digest_ok:
            digest_mismatch += 1

        file_err_after = (
            disk_parse_fail
            + schema_fail
            + m26_fail
            + tier_fail
            + hdr_mm
            + think_mm
            + miss_sid
            + miss_img
            + detached_reread_leak_fail
        )
        # Commit valid row counts STRICTLY AFTER digest parity & zero file errors (`P2-01`)!
        if digest_ok and file_err_after == file_err_before:
            reread_valid_rows += file_candidate_valid

    format_integrity_ok = (
        disk_parse_fail == 0
        and digest_mismatch == 0
        and detached_reread_leak_fail == 0
        and schema_fail == 0
        and m26_fail == 0
        and tier_fail == 0
        and hdr_mm == 0
        and think_mm == 0
        and miss_sid == 0
        and miss_img == 0
        and reread_parsed_rows == expected_written_rows
        and reread_valid_rows == expected_written_rows
    )

    if not format_integrity_ok:
        status = "disk_integrity_failed"
        all_gates_passed = False
    elif expected_written_rows == 0:
        status = "no_eligible_samples"
        all_gates_passed = False
    else:
        status = "passed"
        all_gates_passed = True

    return {
        "status": status,
        "disk_reread_verified": format_integrity_ok,
        "all_gates_passed": all_gates_passed,
        "expected_written_rows": expected_written_rows,
        "reread_parsed_rows": reread_parsed_rows,
        "reread_valid_rows": reread_valid_rows,
        "total_emitted": reread_valid_rows if format_integrity_ok else 0,
        "m2_6_fail": m26_fail,
        "tier_fail": tier_fail,
        "hdr_mm": hdr_mm,
        "think_mm": think_mm,
        "miss_top_sid": miss_sid,
        "schema_fail": schema_fail,
        "disk_parse_fail": disk_parse_fail,
        "digest_mismatch": digest_mismatch,
        "detached_reread_leak_fail": detached_reread_leak_fail,
        "miss_img": miss_img,
    }


# ---------------------------------------------------------------------------
# Component 1: Six-Channel Epistemic, Detachment, Reproduction & Logistics Exporter
# ---------------------------------------------------------------------------


def export_epistemic_flywheel_streams(
    *,
    turns: Sequence[dict[str, Any]],
    incidents: Sequence[dict[str, Any]],
    hypotheses: Sequence[dict[str, Any]],
    proofs: Sequence[dict[str, Any]],
    match_summary: Any,
    out_dir: Path | str,
    run_id: Any = _OMITTED,
    scenario_id: Any = _OMITTED,
    run_dir: Path | str | None = None,
    sc_dir: Path | str | None = None,
    forbidden_metadata: Sequence[str] = (),
    allowed_epistemic_capabilities: Sequence[str] = tuple(sorted(DEFAULT_ALLOWED_EPISTEMIC_CAPABILITIES)),
    recovery_events: Sequence[dict[str, Any]] = (),
    milestones: Sequence[dict[str, Any]] = (),
    reproduction_records: Sequence[dict[str, Any]] = (),
    arm_d_events: Sequence[dict[str, Any]] | None = None,
    arm_d_summaries_by_session: dict[str, dict[str, Any]] | None = None,
    arm_e_summaries_by_trajectory: dict[str, dict[str, Any]] | None = None,
    arm_e_turns_by_trajectory: dict[str, Sequence[dict[str, Any]]] | None = None,
    arm_e_recovery_events_by_id: dict[str, dict[str, Any]] | dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] | None = None,
    arm_e_milestones_by_id: dict[str, dict[str, Any]] | dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] | None = None,
    arm_e_raw_milestone_records: Sequence[dict[str, Any]] | None = None,
    arm_e_raw_recovery_records: Sequence[dict[str, Any]] | None = None,
    arm_e_tainted_milestone_ids: set[str] | dict[tuple[str, str, str, str], set[str]] | None = None,
    arm_e_tainted_recovery_ids: set[str] | dict[tuple[str, str, str, str], set[str]] | None = None,
    arm_e_milestone_table_scopes: set[tuple[str, str, str, str]] | None = None,
    arm_e_milestone_malformed_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] | None = None,
    arm_e_recovery_table_scopes: set[tuple[str, str, str, str]] | None = None,
    arm_e_recovery_malformed_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] | None = None,
    logistics_preemption_candidates: Sequence[dict[str, Any]] = (),
    service_anchors_by_id: dict[str, dict[str, Any]] | None = None,
    frontier_bookmarks_by_id: dict[str, dict[str, Any]] | None = None,
    arm_d_summaries_corrupt: bool = False,
    match_summary_corrupt: bool = False,
    arm_e_summaries_corrupt: bool = False,
    extra_quarantine_texts_by_scope4: dict[tuple[str, str, str, str], Sequence[str]] | None = None,
    extra_quarantine_texts_by_partial_pattern: dict[tuple[str | None, str | None, str | None, str | None, int | None], Sequence[str]] | None = None,
    global_extra_quarantine_texts: Sequence[str] = (),
    corrupt_input_scopes: set[tuple[str, str, str, str]] | None = None,
    corrupt_input_partial_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] | None = None,
    corrupt_input_fatal_errors: Sequence[str] = (),
    extra_tainted_receipt_ids: set[str] | None = None,
    extra_tainted_receipt_ids_by_scope2: dict[tuple[str, str], set[str]] | None = None,
    extra_raw_sessions: Sequence[str] | set[str] | None = None,
    has_unscoped_corrupt_turn_session: bool = False,
    extra_arm_d_tainted_milestone_ids_by_scope4: dict[tuple[str, str, str, str], set[str]] | None = None,
    extra_arm_d_tainted_recovery_ids_by_scope4: dict[tuple[str, str, str, str], set[str]] | None = None,
    extra_arm_d_tainted_milestone_patterns: Sequence[tuple[tuple[str | None, str | None, str | None, str | None, int | None], str]] = (),
    extra_arm_d_tainted_recovery_patterns: Sequence[tuple[tuple[str | None, str | None, str | None, str | None, int | None], str]] = (),
    corrupt_arm_e_trajectory_ids: set[str] | None = None,
    corrupt_arm_e_partial_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] | None = None,
    arm_e_input_corrupt_all: bool = False,
) -> dict[str, Any]:
    """Export all 6 mutually-exclusive M13-4 streams with complete zero-defect gates and hardened disk verification."""
    # Preserve `_OMITTED` vs explicit invalid `None`/`""`/`"   "`/`non-str` caller scope args and fail closed BEFORE indexing (`P0-02-A`, `P1-01`)!
    ok_run_kw, norm_run_kw = _validate_optional_scope_arg(run_id)
    ok_sc_kw, norm_sc_kw = _validate_optional_scope_arg(scenario_id)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    if not ok_run_kw or not ok_sc_kw:
        rej_detail = {"stream": "global", "id": "caller_scope", "reason": "invalid_caller_run_or_scenario_id", "detail": {"run_id": run_id, "scenario_id": scenario_id}}
        return {
            "schemaVersion": "v4_7_epistemic_flywheel_export.v4",
            "run_id": "" if not isinstance(run_id, str) else run_id.strip(),
            "scenario_id": "" if not isinstance(scenario_id, str) else scenario_id.strip(),
            "status": "invalid_scope_args",
            "disk_reread_verified": False,
            "all_gates_passed": False,
            "expected_written_rows": 0,
            "reread_parsed_rows": 0,
            "reread_valid_rows": 0,
            "total_emitted": 0,
            "m2_6_fail": 0,
            "tier_fail": 0,
            "hdr_mm": 0,
            "think_mm": 0,
            "miss_top_sid": 0,
            "schema_fail": 0,
            "disk_parse_fail": 0,
            "digest_mismatch": 0,
            "detached_reread_leak_fail": 0,
            "miss_img": 0,
            "run_dual_zero_quality_ok": False,
            "run_dual_zero_quality_reasons": ["invalid_caller_run_or_scenario_id"],
            "stream_a_sft_path": str(out_p / "epistemic_stream_a_assisted_sft.jsonl"),
            "stream_a_dpo_path": str(out_p / "epistemic_stream_a_assisted_dpo.jsonl"),
            "stream_b_detached_path": str(out_p / "epistemic_stream_b_detached_sft.jsonl"),
            "stream_b_detached_dpo_path": str(out_p / "epistemic_stream_b_detached_dpo.jsonl"),
            "stream_c_reproduction_sft_path": str(out_p / "epistemic_stream_c_reproduction_sft.jsonl"),
            "logistics_homeostatic_dpo_path": str(out_p / "logistics_homeostatic_preemption_dpo.jsonl"),
            "stream_a_sft_count": 0,
            "stream_a_dpo_count": 0,
            "stream_b_detached_count": 0,
            "stream_b_detached_dpo_count": 0,
            "stream_c_reproduction_sft_count": 0,
            "logistics_homeostatic_dpo_count": 0,
            "rejected_counts_by_reason": {"global_rejected:invalid_caller_run_or_scenario_id": 1},
            "stats": {"global_rejected:invalid_caller_run_or_scenario_id": 1},
            "rejected_details": [rej_detail],
        }
    run_id = "epistemic_run" if norm_run_kw is _OMITTED else norm_run_kw
    scenario_id = "match-01" if norm_sc_kw is _OMITTED else norm_sc_kw
    if corrupt_input_fatal_errors:
        fatal_list = [e for e in corrupt_input_fatal_errors if isinstance(e, str) and e.strip()]
        rej_fatal = [
            {"stream": "global", "id": "input_jsonl", "reason": "corrupt_or_duplicate_key_input_jsonl", "detail": err}
            for err in (fatal_list or ["unrecoverable_corrupt_input_jsonl"])
        ]
        return {
            "schemaVersion": "v4_7_epistemic_flywheel_export.v4",
            "run_id": run_id,
            "scenario_id": scenario_id,
            "status": "corrupt_input_failed",
            "disk_reread_verified": False,
            "all_gates_passed": False,
            "expected_written_rows": 0,
            "reread_parsed_rows": 0,
            "reread_valid_rows": 0,
            "total_emitted": 0,
            "m2_6_fail": 0,
            "tier_fail": 0,
            "hdr_mm": 0,
            "think_mm": 0,
            "miss_top_sid": 0,
            "schema_fail": 0,
            "disk_parse_fail": len(rej_fatal),
            "digest_mismatch": 0,
            "detached_reread_leak_fail": 0,
            "miss_img": 0,
            "run_dual_zero_quality_ok": False,
            "run_dual_zero_quality_reasons": fatal_list or ["unrecoverable_corrupt_input_jsonl"],
            "stream_a_sft_path": str(out_p / "epistemic_stream_a_assisted_sft.jsonl"),
            "stream_a_dpo_path": str(out_p / "epistemic_stream_a_assisted_dpo.jsonl"),
            "stream_b_detached_path": str(out_p / "epistemic_stream_b_detached_sft.jsonl"),
            "stream_b_detached_dpo_path": str(out_p / "epistemic_stream_b_detached_dpo.jsonl"),
            "stream_c_reproduction_sft_path": str(out_p / "epistemic_stream_c_reproduction_sft.jsonl"),
            "logistics_homeostatic_dpo_path": str(out_p / "logistics_homeostatic_preemption_dpo.jsonl"),
            "stream_a_sft_count": 0,
            "stream_a_dpo_count": 0,
            "stream_b_detached_count": 0,
            "stream_b_detached_dpo_count": 0,
            "stream_c_reproduction_sft_count": 0,
            "logistics_homeostatic_dpo_count": 0,
            "rejected_counts_by_reason": {"global_rejected:corrupt_or_duplicate_key_input_jsonl": len(rej_fatal)},
            "stats": {"global_rejected:corrupt_or_duplicate_key_input_jsonl": len(rej_fatal)},
            "rejected_details": rej_fatal,
        }
    eff_corrupt_input_scopes: set[tuple[str, str, str, str]] = set(corrupt_input_scopes or ())
    eff_corrupt_input_partial_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] = set(
        corrupt_input_partial_patterns or ()
    )

    def _is_scope4_corrupt(sc4: tuple[str, str, str, str]) -> bool:
        if sc4 in eff_corrupt_input_scopes:
            return True
        return any(_scope4_matches_partial_pattern(sc4, pat) for pat in eff_corrupt_input_partial_patterns)

    eff_corrupt_arm_e_traj_ids: set[str] = set(corrupt_arm_e_trajectory_ids or ())
    eff_corrupt_arm_e_partial_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] = set(
        corrupt_arm_e_partial_patterns or ()
    )
    run_p = Path(run_dir) if run_dir is not None else out_p
    sc_p = Path(sc_dir) if sc_dir is not None else run_p

    stats: Counter[str] = Counter()
    rejected_details: list[dict[str, Any]] = []

    def _reject(stream: str, reason: str, ref_id: str, detail: Any = None) -> None:
        stats[f"{stream}_rejected:{reason}"] += 1
        rejected_details.append({"stream": stream, "id": ref_id, "reason": reason, "detail": detail})

    # 1) Full composite indexing + Pass-1 RAW-turn receipt & duplicate-step tainting BEFORE dedup (`P0-02-A`, `P1-03`)
    turns_by_ck, dup_turn_cks, sc_conf_turns = _index_unique_composite(
        turns,
        id_field="stepIndex",
        run_id=run_id,
        scenario_id=scenario_id,
    )
    if dup_turn_cks:
        stats["index_rejected:duplicate_turn_keys"] += len(dup_turn_cks)
    if sc_conf_turns:
        stats["index_rejected:scenario_id_conflicts"] += sc_conf_turns

    dup_steps_by_scope: dict[tuple[str, str], set[int]] = defaultdict(set)
    dup_steps_by_scope4: dict[tuple[str, str, str, str], set[int]] = defaultdict(set)
    for d_ck in dup_turn_cks:
        try:
            d_si = int(d_ck[4])
            dup_steps_by_scope[(d_ck[2], d_ck[3])].add(d_si)
            dup_steps_by_scope4[(d_ck[0], d_ck[1], d_ck[2], d_ck[3])].add(d_si)
        except ValueError:
            pass

    # Count receipt IDs AND preserve pre-dedup raw turns + receipt/milestone/recovery IDs per 4-tuple trajectory scope BEFORE dedup (`P0-01-D`, `P0-02-A`, `P1-07`)!
    rid_counts_global: Counter[str] = Counter()
    raw_turns_by_scope4: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    outer_unscoped_raw_turns: list[dict[str, Any]] = []
    raw_turn_receipt_ids_by_scope4: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    raw_turn_milestone_ids_by_scope4: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    raw_turn_recovery_ids_by_scope4: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    for raw_t in turns:
        if not isinstance(raw_t, dict):
            continue
        if not _rec_matches_required_run_and_scenario(raw_t, run_id, scenario_id, allow_unscoped_inherit=True):
            continue
        rt_sid = _canonical_session_id(raw_t)
        rt_tl = _canonical_timeline_key(raw_t)
        rt_scope4 = (run_id, scenario_id, rt_sid, rt_tl) if (rt_sid is not None and rt_tl is not None) else None
        if rt_scope4 is not None:
            raw_turns_by_scope4[rt_scope4].append(raw_t)
        else:
            outer_unscoped_raw_turns.append(raw_t)
        rec_d = raw_t.get("dispatchReceipt") if isinstance(raw_t.get("dispatchReceipt"), dict) else {}
        cand_rids_on_t: set[str] = set()
        for raw_cid in (rec_d.get("receiptId"), raw_t.get("dispatchReceiptId")):
            if isinstance(raw_cid, str) and raw_cid.strip():
                cand_rids_on_t.add(raw_cid.strip())
        for cand_rid in cand_rids_on_t:
            rid_counts_global[cand_rid] += 1
            if rt_scope4 is not None:
                raw_turn_receipt_ids_by_scope4[rt_scope4].add(cand_rid)
        if rt_scope4 is not None:
            for raw_ms in (raw_t.get("verifiedMilestoneId"), raw_t.get("milestoneId"), raw_t.get("milestoneTombstoneId")):
                if isinstance(raw_ms, str) and raw_ms.strip():
                    raw_turn_milestone_ids_by_scope4[rt_scope4].add(raw_ms.strip())
            raw_rc = raw_t.get("recoveryEventId")
            if isinstance(raw_rc, str) and raw_rc.strip():
                raw_turn_recovery_ids_by_scope4[rt_scope4].add(raw_rc.strip())

    # Scoped deduplicated turns, stage-aware observation index, and strict 1-to-1 receipt index (`P0-02-A`)!
    dedup_turns_by_scope: dict[tuple[str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    receipts_by_scope: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    dup_rids_by_scope: dict[tuple[str, str], set[str]] = {}
    for t_ck, t in turns_by_ck.items():
        scope = (t_ck[2], t_ck[3])
        s_idx = t.get("stepIndex")
        if _is_exact_int(s_idx):
            dedup_turns_by_scope[scope][int(s_idx)] = t
    scoped_extra_tainted_rids: set[str] = set(extra_tainted_receipt_ids or ())
    if extra_tainted_receipt_ids_by_scope2 and (run_id, scenario_id) in extra_tainted_receipt_ids_by_scope2:
        scoped_extra_tainted_rids |= {
            r.strip()
            for r in extra_tainted_receipt_ids_by_scope2[(run_id, scenario_id)]
            if isinstance(r, str) and r.strip()
        }
    duplicate_receipt_ids = {rid for rid, cnt in rid_counts_global.items() if cnt > 1} | scoped_extra_tainted_rids
    if extra_arm_d_tainted_milestone_ids_by_scope4:
        for sc4, mids in extra_arm_d_tainted_milestone_ids_by_scope4.items():
            raw_turn_milestone_ids_by_scope4[sc4].update(mids)
    if extra_arm_d_tainted_recovery_ids_by_scope4:
        for sc4, rids in extra_arm_d_tainted_recovery_ids_by_scope4.items():
            raw_turn_recovery_ids_by_scope4[sc4].update(rids)
    for scope, step_map in dedup_turns_by_scope.items():
        s_rcpts, s_dups = _build_strict_receipt_index_for_turns(list(step_map.values()))
        receipts_by_scope[scope] = {k: v for k, v in s_rcpts.items() if k not in duplicate_receipt_ids}
        dup_rids_by_scope[scope] = s_dups | duplicate_receipt_ids
    if duplicate_receipt_ids:
        stats["index_rejected:duplicate_dispatch_receipt_ids"] += len(duplicate_receipt_ids)

    obs_index_by_scope: dict[tuple[str, str], dict[str, Any]] = {
        scope: _build_stage_aware_observation_index(list(step_map.values()))
        for scope, step_map in dedup_turns_by_scope.items()
    }
    dedup_turns_list = list(turns_by_ck.values())

    inc_by_ck, dup_inc_cks, sc_conf_inc = _index_unique_composite(
        incidents,
        id_field="incidentId",
        run_id=run_id,
        scenario_id=scenario_id,
    )
    if dup_inc_cks:
        stats["index_rejected:duplicate_incident_keys"] += len(dup_inc_cks)
    if sc_conf_inc:
        stats["index_rejected:scenario_id_conflicts"] += sc_conf_inc

    hyp_by_ck, dup_hypothesis_record_cks, sc_conf_hyp = _index_unique_composite(
        hypotheses,
        id_field="hypothesisId",
        run_id=run_id,
        scenario_id=scenario_id,
    )
    if dup_hypothesis_record_cks:
        stats["index_rejected:duplicate_hypothesis_keys"] += len(dup_hypothesis_record_cks)
    if sc_conf_hyp:
        stats["index_rejected:scenario_id_conflicts"] += sc_conf_hyp

    # Pass-1 global cross-tainting on BOTH `proofId` AND `hypothesisId` BEFORE dropping any record, keeping `dup_hypothesis_record_cks` separate (`P1-03`)!
    proof_by_hyp_ck, dup_pid_cnt, dup_hid_cnt, sc_conf_pr, dup_proof_cks, dup_proof_hyp_cks = _index_proofs_cross_tainted(
        proofs,
        run_id=run_id,
        scenario_id=scenario_id,
    )
    if dup_pid_cnt:
        stats["index_rejected:duplicate_proof_id_keys"] += dup_pid_cnt
    if dup_hid_cnt:
        stats["index_rejected:duplicate_proof_hypothesis_keys"] += dup_hid_cnt
    if sc_conf_pr:
        stats["index_rejected:scenario_id_conflicts"] += sc_conf_pr

    # Build PRE-DEDUP raw bidirectional proof<->hypothesis mapping sets across ALL raw scoped `proofs` BEFORE duplicate deletion (`P1-03`)!
    outer_raw_proof_to_hyps: dict[tuple[str, str, str, str, str], set[tuple[str, str, str, str, str]]] = defaultdict(set)
    outer_raw_hyp_to_proofs: dict[tuple[str, str, str, str, str], set[tuple[str, str, str, str, str]]] = defaultdict(set)
    outer_raw_proofs_by_pck: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    outer_incomplete_pids: set[tuple[str, str, str, str, str]] = set()
    outer_incomplete_hids: set[tuple[str, str, str, str, str]] = set()
    for raw_pr in proofs:
        if not isinstance(raw_pr, dict):
            continue
        if not _rec_matches_required_run_and_scenario(raw_pr, run_id, scenario_id, allow_unscoped_inherit=True):
            continue
        r_sid = _canonical_session_id(raw_pr)
        r_tl = _canonical_timeline_key(raw_pr)
        if r_sid is None or r_tl is None:
            continue
        r_pid = _extract_strict_str_id(raw_pr, "proofId")
        r_hid = _extract_strict_str_id(raw_pr, "hypothesisId")
        r_pck = _composite_key(run_id=run_id, scenario_id=scenario_id, session_id=r_sid, timeline_key=r_tl, record_id=r_pid) if r_pid else None
        r_hck = _composite_key(run_id=run_id, scenario_id=scenario_id, session_id=r_sid, timeline_key=r_tl, record_id=r_hid) if r_hid else None
        if r_pck is not None:
            outer_raw_proofs_by_pck[r_pck].append(raw_pr)
        if r_pck is not None and r_hck is not None:
            outer_raw_proof_to_hyps[r_pck].add(r_hck)
            outer_raw_hyp_to_proofs[r_hck].add(r_pck)
        elif r_pck is not None and r_hck is None:
            outer_incomplete_pids.add(r_pck)
        elif r_hck is not None and r_pck is None:
            outer_incomplete_hids.add(r_hck)
    all_outer_tainted_proof_cks = dup_proof_cks | outer_incomplete_pids
    all_outer_tainted_hyp_cks = dup_hypothesis_record_cks | dup_proof_hyp_cks | outer_incomplete_hids

    # Pass-1 composite tainting across BOTH top-level AND inline/ID-only milestones & recovery events, preserving per-4-tuple table scopes, dimension-aware malformed patterns, & raw pre-dedup keys (`P0-02-C`, `P1-03`, `P1-07`)!
    rec_by_ck, dup_rec_cks, sc_conf_rec, outer_inline_recoveries, outer_rec_table_scopes, outer_rec_malformed_patterns, outer_rec_inline_partial_taints = _collect_inline_and_top_level_outcome_taints(
        recovery_events,
        proofs,
        inline_field="recoveryEvent",
        alt_inline_field="verifiedRecovery",
        ref_field="recoveryEventId",
        id_field="recoveryEventId",
        alt_id_field="eventId",
        run_id=run_id,
        scenario_id=scenario_id,
    )
    if dup_rec_cks:
        stats["index_rejected:duplicate_recovery_event_keys"] += len(dup_rec_cks)
    if sc_conf_rec:
        stats["index_rejected:scenario_id_conflicts"] += sc_conf_rec
    if extra_arm_d_tainted_recovery_ids_by_scope4:
        for sc4, rids in extra_arm_d_tainted_recovery_ids_by_scope4.items():
            for rid in rids:
                dup_rec_cks.add((*sc4, rid))
                rec_by_ck.pop((*sc4, rid), None)
    all_outer_rec_partial_taints = list(outer_rec_inline_partial_taints) + list(extra_arm_d_tainted_recovery_patterns or ())
    if all_outer_rec_partial_taints:
        obs_rec_scopes: set[tuple[str, str, str, str]] = set(raw_turns_by_scope4.keys())
        for sc2 in dedup_turns_by_scope.keys():
            obs_rec_scopes.add((run_id, scenario_id, sc2[0], sc2[1]))
        for ck_any in (
            list(rec_by_ck.keys())
            + list(dup_rec_cks)
            + list(outer_inline_recoveries.keys())
            + list(proof_by_hyp_ck.keys())
            + list(inc_by_ck.keys())
            + list(hyp_by_ck.keys())
        ):
            obs_rec_scopes.add(ck_any[:4])
        for pat_r, rid_p in all_outer_rec_partial_taints:
            for sc4 in obs_rec_scopes:
                if _scope4_matches_partial_pattern(sc4, pat_r):
                    dup_rec_cks.add((*sc4, rid_p))
                    rec_by_ck.pop((*sc4, rid_p), None)
    raw_outer_rec_cks = set(rec_by_ck.keys()) | set(dup_rec_cks) | set(outer_inline_recoveries.keys())

    ms_by_ck, dup_ms_cks, sc_conf_ms, outer_inline_milestones, outer_ms_table_scopes, outer_ms_malformed_patterns, outer_ms_inline_partial_taints = _collect_inline_and_top_level_outcome_taints(
        milestones,
        proofs,
        inline_field="verifiedMilestone",
        ref_field="verifiedMilestoneId",
        id_field="milestoneId",
        run_id=run_id,
        scenario_id=scenario_id,
    )
    if extra_arm_d_tainted_milestone_ids_by_scope4:
        for sc4, mids in extra_arm_d_tainted_milestone_ids_by_scope4.items():
            for mid in mids:
                dup_ms_cks.add((*sc4, mid))
                ms_by_ck.pop((*sc4, mid), None)
    all_outer_ms_partial_taints = list(outer_ms_inline_partial_taints) + list(extra_arm_d_tainted_milestone_patterns or ())
    if all_outer_ms_partial_taints:
        obs_ms_scopes: set[tuple[str, str, str, str]] = set(raw_turns_by_scope4.keys())
        for sc2 in dedup_turns_by_scope.keys():
            obs_ms_scopes.add((run_id, scenario_id, sc2[0], sc2[1]))
        for ck_any in (
            list(ms_by_ck.keys())
            + list(dup_ms_cks)
            + list(outer_inline_milestones.keys())
            + list(proof_by_hyp_ck.keys())
            + list(inc_by_ck.keys())
            + list(hyp_by_ck.keys())
        ):
            obs_ms_scopes.add(ck_any[:4])
        for pat_m, mid_p in all_outer_ms_partial_taints:
            for sc4 in obs_ms_scopes:
                if _scope4_matches_partial_pattern(sc4, pat_m):
                    dup_ms_cks.add((*sc4, mid_p))
                    ms_by_ck.pop((*sc4, mid_p), None)
    if dup_ms_cks:
        stats["index_rejected:duplicate_milestone_keys"] += len(dup_ms_cks)
    if sc_conf_ms:
        stats["index_rejected:scenario_id_conflicts"] += sc_conf_ms
    raw_outer_ms_cks = set(ms_by_ck.keys()) | set(dup_ms_cks) | set(outer_inline_milestones.keys())

    hyps_by_inc_ck: dict[tuple[str, str, str, str, str], list[tuple[tuple[str, str, str, str, str], dict[str, Any]]]] = defaultdict(list)
    for h_ck, h in hyp_by_ck.items():
        iid = _extract_strict_str_id(h, "incidentId")
        if not iid:
            continue
        inc_ck = (h_ck[0], h_ck[1], h_ck[2], h_ck[3], iid)
        hyps_by_inc_ck[inc_ck].append((h_ck, h))

    # Build ONE SINGLE canonicalized full-trajectory-keyed authoritative quality summary map & taint set reused uniformly by Stream A, B, C (both explicit & derived Arm D), and Logistics (`P1-01`)!
    # Detect distinct sessions BEFORE dedup across ALL raw run/scenario-matched collections so a session whose turns all drop on duplicate steps NEVER shrinks a multi-session input to 1!
    distinct_raw_sessions_set: set[str] = set()
    has_unscoped_raw_turn_session = False

    def _record_raw_sessions(
        records: Sequence[Any],
        *,
        check_missing_sid: bool = False,
        check_nested_receipts: bool = False,
    ) -> None:
        nonlocal has_unscoped_raw_turn_session
        for raw_rec in records:
            if not isinstance(raw_rec, dict):
                continue
            if not _rec_matches_required_run_and_scenario(raw_rec, run_id, scenario_id, allow_unscoped_inherit=True):
                continue
            rsid = _canonical_session_id(raw_rec)
            if rsid:
                distinct_raw_sessions_set.add(rsid)
            elif check_missing_sid:
                has_unscoped_raw_turn_session = True
            if check_nested_receipts:
                nested_rcpts: list[Any] = []
                if "dispatchReceipt" in raw_rec and raw_rec["dispatchReceipt"] is not None:
                    nested_rcpts.append(raw_rec["dispatchReceipt"])
                if isinstance(raw_rec.get("dispatchReceipts"), list):
                    nested_rcpts.extend(raw_rec["dispatchReceipts"])
                if isinstance(raw_rec.get("probeReceipts"), list):
                    nested_rcpts.extend(raw_rec["probeReceipts"])
                for nr in nested_rcpts:
                    if not isinstance(nr, dict) or "sessionId" not in nr:
                        continue
                    nr_sid_raw = nr["sessionId"]
                    if isinstance(nr_sid_raw, str) and nr_sid_raw.strip():
                        nr_sid = nr_sid_raw.strip()
                        distinct_raw_sessions_set.add(nr_sid)
                        if rsid is not None and nr_sid != rsid:
                            has_unscoped_raw_turn_session = True
                    else:
                        has_unscoped_raw_turn_session = True

    _record_raw_sessions(turns, check_missing_sid=True, check_nested_receipts=True)
    _record_raw_sessions(incidents)
    _record_raw_sessions(hypotheses)
    _record_raw_sessions(proofs)
    _record_raw_sessions(milestones)
    _record_raw_sessions(recovery_events)
    if arm_d_events is not None:
        for aev in arm_d_events:
            if not isinstance(aev, dict):
                continue
            # Only include Arm D events passing unified scope consistency against `(run_id, scenario_id)` so out-of-run events cannot poison summary auto-binding (`P0-02-A`)!
            ok_aev_sc, _aev_r, _aev_s = _resolve_arm_d_event_unified_scope(aev, run_id, scenario_id)
            if not ok_aev_sc:
                continue
            _record_raw_sessions([aev.get("incident"), aev.get("hypothesis"), aev.get("proof")])
            _record_raw_sessions([aev.get("turn")], check_nested_receipts=True)
            if isinstance(aev.get("turns"), list):
                _record_raw_sessions(aev["turns"], check_missing_sid=True, check_nested_receipts=True)
    # Include sessions recovered from corrupt/duplicate-key core records in `(run_id, scenario_id)` (`P1-01`)!
    if extra_raw_sessions:
        for ex_sid in extra_raw_sessions:
            if isinstance(ex_sid, str) and ex_sid.strip():
                distinct_raw_sessions_set.add(ex_sid.strip())
    if has_unscoped_corrupt_turn_session:
        has_unscoped_raw_turn_session = True
    distinct_raw_sessions = sorted(distinct_raw_sessions_set)

    arm_d_summary_authority_corrupt = bool(arm_d_summaries_corrupt or match_summary_corrupt)
    final_summaries_by_traj, tainted_summary_keys = _normalize_authoritative_summaries_map(arm_d_summaries_by_session)
    if arm_d_summary_authority_corrupt:
        # Corrupt / duplicate-key `arm_d_summaries.json` or `match-summary.json` MUST NEVER fall back to clean `match_summary` auto-binding (`P1-01`)!
        final_summaries_by_traj.clear()
        for raw_sid_t in distinct_raw_sessions:
            tainted_summary_keys.add((run_id, scenario_id, raw_sid_t))
    elif isinstance(match_summary, dict):
        ms_scope_ok = True
        if "runId" in match_summary:
            rv_ms = match_summary["runId"]
            if not isinstance(rv_ms, str) or not rv_ms.strip() or (run_id and rv_ms.strip() != run_id):
                ms_scope_ok = False
        if "scenarioId" in match_summary:
            sv_ms = match_summary["scenarioId"]
            if not isinstance(sv_ms, str) or not sv_ms.strip() or (scenario_id and sv_ms.strip() != scenario_id):
                ms_scope_ok = False
        target_sid = ""
        if "sessionId" in match_summary:
            sid_ms = match_summary["sessionId"]
            if not isinstance(sid_ms, str) or not sid_ms.strip():
                ms_scope_ok = False
            else:
                target_sid = sid_ms.strip()
        elif len(distinct_raw_sessions) == 1 and not has_unscoped_raw_turn_session:
            target_sid = distinct_raw_sessions[0]
        if ms_scope_ok and target_sid:
            mk = (run_id, scenario_id, target_sid)
            if mk in tainted_summary_keys:
                pass
            elif mk in final_summaries_by_traj:
                existing_s = final_summaries_by_traj[mk]
                if not isinstance(existing_s, dict) or not (
                    _strict_typed_equal(existing_s.get("illegalActionLoops"), match_summary.get("illegalActionLoops"))
                    and _strict_typed_equal(existing_s.get("auditRejections"), match_summary.get("auditRejections"))
                ):
                    tainted_summary_keys.add(mk)
                    final_summaries_by_traj.pop(mk, None)
            else:
                final_summaries_by_traj[mk] = match_summary

    def _auth_summary_for_session(sid: str) -> Any:
        if arm_d_summary_authority_corrupt:
            return None
        return _resolve_authoritative_summary_for_trajectory(
            final_summaries_by_traj,
            run_id=run_id,
            scenario_id=scenario_id,
            session_id=sid,
            tainted_keys=tainted_summary_keys,
        )

    run_quality_ok, run_quality_reasons = verify_dual_zero_quality_gate(
        match_summary,
        source_label=f"{run_id}/{scenario_id}",
    )
    if arm_d_summaries_corrupt:
        run_quality_ok = False
        run_quality_reasons = list(run_quality_reasons) + [f"corrupt_or_duplicate_key_arm_d_summaries:{run_id}/{scenario_id}"]
    if match_summary_corrupt:
        run_quality_ok = False
        run_quality_reasons = list(run_quality_reasons) + [f"corrupt_or_duplicate_key_match_summary:{run_id}/{scenario_id}"]

    meta_forbidden: list[str] = [m for m in forbidden_metadata if isinstance(m, str) and m.strip()]
    for t in dedup_turns_list:
        gid = _strict_str_or_empty(t.get("gameId"))
        if gid and gid not in meta_forbidden:
            meta_forbidden.append(gid)
            break
    if scenario_id and scenario_id not in meta_forbidden:
        meta_forbidden.append(scenario_id)

    allowed_ep_caps = {c.strip() for c in allowed_epistemic_capabilities if isinstance(c, str) and c.strip()}

    # 2) Build SHARED Validated Incident Registry BEFORE any stream runs (`P1-02`)
    validated_incidents: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    seen_active_fps: set[tuple[str, str, str]] = set()
    seen_ev_refs_by_fp: dict[tuple[str, str, str], set[str]] = defaultdict(set)

    for inc_ck, inc in inc_by_ck.items():
        inc_id = inc_ck[4]
        inc_step = inc.get("stepIndex")
        inc_ep = inc.get("timelineEpoch")
        inc_sid = inc_ck[2]
        inc_tl_id = _strict_str_or_empty(inc.get("timelineId"))
        if (
            not _is_valid_safe_step_index(inc_step)
            or not _is_valid_safe_step_index(inc_ep)
            or not inc_tl_id
        ):
            _reject("stream_a", "invalid_step_or_timeline", inc_id)
            continue
        scope = (inc_sid, inc_ck[3])
        scope_turns_step = dedup_turns_by_scope.get(scope, {})
        scope_obs_idx = obs_index_by_scope.get(scope, {"by_step_stage": {}, "by_alias": {}, "dup_aliases": set()})
        native_obs_inc = collect_causal_native_observation_texts(
            list(scope_turns_step.values()),
            max_step=int(inc_step),
            timeline_epoch=int(inc_ep),
            session_id=inc_sid,
            timeline_id=inc_tl_id,
            run_id=run_id,
            scenario_id=scenario_id,
        )
        ok_inc, inc_reasons = validate_epistemic_incident_and_query(
            inc,
            native_observation_texts=native_obs_inc,
            forbidden_metadata=meta_forbidden,
            allowed_epistemic_capabilities=allowed_ep_caps,
            seen_active_fingerprints=seen_active_fps,
            seen_evidence_refs_by_fp=seen_ev_refs_by_fp,
            dedup_turns_by_step=scope_turns_step,
            obs_index=scope_obs_idx,
            run_id=run_id,
            scenario_id=scenario_id,
        )
        if not ok_inc:
            _reject("stream_a", "incident_or_query_gate", inc_id, inc_reasons)
            continue
        fp = _strict_str_or_empty(inc.get("semanticFingerprint"))
        if fp:
            fp_key = (inc_sid, inc_ck[3], fp)
            seen_active_fps.add(fp_key)
            for r_raw in inc.get("evidenceRefs") or ():
                r_s = _strict_str_or_empty(r_raw)
                if not r_s:
                    continue
                ent = _resolve_evidence_ref_to_observation(r_s, obs_index=scope_obs_idx)
                if ent is not None:
                    seen_ev_refs_by_fp[fp_key].add(ent["entity_id"])
        validated_incidents[inc_ck] = inc

    stream_a_sft_rows: list[dict[str, Any]] = []
    stream_a_dpo_rows: list[dict[str, Any]] = []
    stream_b_detached_sft_rows: list[dict[str, Any]] = []
    stream_b_detached_dpo_rows: list[dict[str, Any]] = []
    stream_c_repro_sft_rows: list[dict[str, Any]] = []
    logistics_dpo_rows: list[dict[str, Any]] = []
    detached_audit_context_by_sample_id: dict[str, tuple[list[str], list[str], dict[str, tuple[int, int]]]] = {}

    # Pre-verify proofs into composite causal registry (using true `verified_at_step` & proof-scoped basis!)
    verified_proof_registry: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    verified_hyp_records: dict[tuple[str, str, str, str, str], tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]] = {}
    derived_arm_d_events: list[dict[str, Any]] = []

    for inc_ck, inc in validated_incidents.items():
        scope = (inc_ck[2], inc_ck[3])
        scope_turns_step = dedup_turns_by_scope.get(scope, {})
        scope_obs_idx = obs_index_by_scope.get(scope, {"by_step_stage": {}, "by_alias": {}, "dup_aliases": set()})
        scope_receipts = receipts_by_scope.get(scope, {})
        scope_dup_rids = dup_rids_by_scope.get(scope, set()) | duplicate_receipt_ids

        for h_ck, h in hyps_by_inc_ck.get(inc_ck, ()):
            hid = h_ck[4]
            if _strict_str_or_empty(h.get("status")) != "verified":
                continue
            # Check per-record raw external source provenance BEFORE registering proof (`P0-01`)!
            ext_src_ok, ext_src_errs = _has_per_record_raw_external_source(inc, h)
            if not ext_src_ok:
                _reject("stream_b", "missing_external_quarantine_corpus", hid, ext_src_errs)
                continue
            pr = proof_by_hyp_ck.get(h_ck)
            p_step = h.get("probeStepIndex")
            if not _is_valid_safe_step_index(p_step):
                _reject("stream_b", "missing_probe_step", hid)
                continue
            p_turn_ck = (h_ck[0], h_ck[1], h_ck[2], h_ck[3], str(p_step))
            p_turn = turns_by_ck.get(p_turn_ck)
            if p_turn is None:
                _reject("stream_b", "missing_exact_probe_turn", hid)
                continue
            pq_ok, pq_reasons = verify_dual_zero_quality_gate(
                _auth_summary_for_session(h_ck[2]),
                turn=p_turn,
                source_label=f"{run_id}/{scenario_id}/{h_ck[2]}:s{p_step}",
            )
            if not pq_ok:
                _reject("stream_b", "dual_zero_quality_gate", hid, pq_reasons)
                continue
            # Pass-1 scope-filtered RAW-turn dispatched probe receipt set + taint flag BEFORE step dedup (1-to-1 set equality, ZERO sentinels, `P0-02-A`!)
            b_scope4 = (run_id, scenario_id, h_ck[2], h_ck[3])
            b_probe_candidates = list(raw_turns_by_scope4.get(b_scope4, ())) + list(outer_unscoped_raw_turns)
            actual_probe_rids, probe_hyp_tainted = _collect_authoritative_probe_receipts_for_scope(
                b_probe_candidates,
                session_id=h_ck[2],
                timeline_key=h_ck[3],
                hypothesis_id=hid,
                duplicate_receipt_ids=scope_dup_rids,
                duplicate_step_indices=dup_steps_by_scope.get(scope, set()),
                run_id=run_id or None,
                scenario_id=scenario_id or None,
            )
            use_b_rec_table = _scope4_matches_table_scopes(b_scope4, outer_rec_table_scopes, outer_rec_malformed_patterns)
            use_b_ms_table = _scope4_matches_table_scopes(b_scope4, outer_ms_table_scopes, outer_ms_malformed_patterns)
            ok_p, p_reasons, p_det = verify_knowledge_proof_strict(
                pr,
                hypothesis=h,
                incident=inc,
                turn=p_turn,
                obs_index=scope_obs_idx,
                receipts_by_id=scope_receipts,
                duplicate_receipt_ids=scope_dup_rids,
                actual_dispatched_probe_count=len(actual_probe_rids),
                actual_dispatched_probe_receipt_ids=actual_probe_rids,
                probe_hypothesis_tainted=probe_hyp_tainted,
                recovery_events_by_ck=rec_by_ck if use_b_rec_table else None,
                milestones_by_ck=ms_by_ck if use_b_ms_table else None,
                tainted_recovery_cks=dup_rec_cks if dup_rec_cks else None,
                tainted_milestone_cks=dup_ms_cks if dup_ms_cks else None,
                run_id=run_id,
                scenario_id=scenario_id,
                return_details=True,
            )
            if not ok_p or pr is None:
                _reject("stream_b", "proof_attribution_gate", hid, p_reasons)
                continue
            actual_act, _actual_rid, _ = _extract_actual_dispatched_action(
                p_turn,
                duplicate_receipt_ids=scope_dup_rids,
            )
            if actual_act is None:
                _reject("stream_b", "missing_dispatched_action", hid)
                continue

            pid = _extract_strict_str_id(pr, "proofId")
            p_ck = _composite_key(
                run_id=run_id,
                scenario_id=scenario_id,
                session_id=h_ck[2],
                timeline_key=h_ck[3],
                record_id=pid,
            )
            verified_proof_registry[p_ck] = {
                "proof_id": pid,
                "incident_id": inc_ck[4],
                "hypothesis_id": hid,
                "impasse_signature": str(inc["semanticFingerprint"]).strip(),
                "verified_at_step": int(p_det["verified_at_step"]),
                "quality_gate_passed": True,
                "proof_scoped_basis_texts": list(p_det["proof_scoped_basis_texts"]),
            }
            verified_hyp_records[h_ck] = (inc, h, pr, p_turn, actual_act, p_det)

            # Build unified Arm D event for shared Stream C / DetachmentRate eligibility registry (`P1-07`)
            derived_ev_row: dict[str, Any] = {
                "eventId": inc_ck[4],
                "gameId": _extract_strict_str_id(p_turn, "gameId") or "unknown_game",
                "reproductionEligible": inc.get("reproductionEligible"),
                "matchSummary": _auth_summary_for_session(h_ck[2]),
                "incident": inc,
                "hypothesis": h,
                "proof": pr,
                "turn": p_turn,
                "turns": list(scope_turns_step.values()),
            }
            if run_id:
                derived_ev_row["runId"] = run_id
            if scenario_id:
                derived_ev_row["scenarioId"] = scenario_id
            derived_arm_d_events.append(derived_ev_row)

    for h_ck, h in hyp_by_ck.items():
        iid = _extract_strict_str_id(h, "incidentId")
        inc_ck = (h_ck[0], h_ck[1], h_ck[2], h_ck[3], iid)
        if inc_ck not in validated_incidents:
            _reject("stream_b", "incident_failed_validated_registry", h_ck[4], {"incidentId": iid})

    # ------------------------------------------------------------------
    # Stream A SFT & Stream A Isomorphic DPO
    # ------------------------------------------------------------------
    for inc_ck, inc in validated_incidents.items():
        inc_id = inc_ck[4]
        inc_step = int(inc["stepIndex"])
        if _is_scope4_corrupt(inc_ck[:4]):
            _reject("stream_a", "corrupt_jsonl_input_in_trajectory_scope", inc_id)
            continue
        inc_turn_ck = (inc_ck[0], inc_ck[1], inc_ck[2], inc_ck[3], str(inc_step))
        inc_turn = turns_by_ck.get(inc_turn_ck)
        if inc_turn is None:
            _reject("stream_a", "missing_exact_incident_turn", inc_id)
            continue

        turn_q_ok, turn_q_reasons = verify_dual_zero_quality_gate(
            _auth_summary_for_session(inc_ck[2]),
            turn=inc_turn,
            source_label=f"{run_id}/{scenario_id}/{inc_ck[2]}:s{inc_step}",
        )
        if not turn_q_ok:
            _reject("stream_a", "dual_zero_quality_gate", inc_id, turn_q_reasons)
            continue

        ctx = _render_turn_v32_context(
            turn=inc_turn,
            run_dir=run_p,
            sc_dir=sc_p,
            out_dir=out_p,
            run_id=run_id,
            sc_id=scenario_id,
            expect_think=True,
        )
        if ctx is None:
            _reject("stream_a", "render_ctx_failed", inc_id)
            continue

        query_cap = _strict_str_or_empty(inc.get("requestedCapability"))
        raw_q_txt = inc.get("queryText") if (isinstance(inc.get("queryText"), str) and inc.get("queryText").strip()) else inc.get("unresolvedQuestion")
        query_text = _norm_ws(raw_q_txt if isinstance(raw_q_txt, str) else "")
        effective_caps = sorted(set(ctx["allowed_caps"]) | allowed_ep_caps)
        if query_cap not in effective_caps:
            _reject("stream_a", "capability_not_in_preregistered_allowlist", inc_id, query_cap)
            continue

        obs_sum = _extract_obs_summary(inc_turn)
        inc_sum = f"{inc.get('category')}: {query_text[:60]}"
        th_a, rat_a = _build_isomorphic_epistemic_think_and_rationale(
            obs_summary=obs_sum,
            incident_summary=inc_sum,
            memory_summary="当前已收集本地失败探针与界面观测。",
            target_desc=f"{query_cap} [{query_text[:32]}]",
        )
        dec_a = {
            "mode": "tool_call",
            "capability": query_cap,
            "input": {"query": query_text},
            "goalStatus": "in_progress",
            "rationale": rat_a,
            "memoryNotes": [],
        }
        reply_a = f"<think>\n{th_a}\n</think>\n" + json.dumps(dec_a, ensure_ascii=False, separators=(",", ":"))
        vr_a = validate_atomic_sft_reply(
            reply_a,
            valid_refs=ctx["actionable_refs"] if not ctx["is_pixel"] else None,
            expect_think=True,
            strict_json=True,
            declared_keys=ctx["declared_keys"],
            registered_macros=ctx["reg_macros"],
            forbid_transient_memory_refs=True,
            allowed_episode_place_ids=ctx["grounded_places"],
            prompt_mode="v3.2",
            allowed_capabilities=effective_caps,
            coord_space="pixel",
            viewport=ctx["viewport"],
        )
        if vr_a.get("ok"):
            img_shas = [_sha256_file(out_p / rel) for rel in ctx["images"] if (out_p / rel).is_file()]
            sft_a = _make_sample(
                system_prompt=ctx["sys_prompt"],
                user_text=ctx["user_text"],
                assistant_reply=reply_a,
                images=ctx["images"],
                meta={
                    "stream_schema": "epistemic_assisted_sft.v1",
                    "stage": "atomic_v4_7_epistemic_stream_a_sft",
                    "source": "epistemic_campaign_flywheel",
                    "stream": "stream_a_assisted_epistemic",
                    "prompt_format_version": "v3.2",
                    "diagnostic_policy": "advisory_progress",
                    "category": f"tier2_{ctx['surface_mode']}",
                    "tier": "tier2_escalated",
                    "subkind": "grounded_epistemic_escalation_sft",
                    "surface": ctx["surface_mode"],
                    "coord_space": "pixel",
                    "viewport": list(ctx["viewport"]),
                    "run_id": run_id,
                    "scenario_id": scenario_id,
                    "session_id": inc_ck[2],
                    "timeline_key": inc_ck[3],
                    "step_index": inc_step,
                    "incident_id": inc_id,
                    "illegal_action_loops": 0,
                    "audit_rejections": 0,
                    "think_chars": vr_a["think_chars"],
                    "valid_refs": ctx["actionable_refs"] if not ctx["is_pixel"] else None,
                    "visible_refs": ctx["visible_refs"] if not ctx["is_pixel"] else None,
                    "allowed_capabilities": effective_caps,
                    "element_names_by_ref": ctx["elem_map"] if not ctx["is_pixel"] else None,
                    "group_key": f"m13_assisted:{run_id}:{scenario_id}:{inc_id}",
                },
            )
            sft_a = _ensure_canonical_sample_id(sft_a, img_shas)
            if (
                audit_atomic_sample_m2_6(sft_a, expect_dpo=False).get("ok")
                and check_tier_category_think_conflict(sft_a).get("ok")
                and validate_stream_record_schema_exclusivity(sft_a, "epistemic_assisted_sft.v1")[0]
            ):
                stream_a_sft_rows.append(sft_a)
                stats["stream_a_emitted:sft_grounded_query"] += 1
            else:
                _reject("stream_a", "sft_m26_tier_or_schema", inc_id)
        else:
            _reject("stream_a", "sft_val_failed", inc_id, vr_a.get("error"))

        # Stream A Isomorphic DPO
        inc_hyps = hyps_by_inc_ck.get(inc_ck, ())
        falsified_hyps = [(h_ck, h) for h_ck, h in inc_hyps if _strict_str_or_empty(h.get("status")) == "falsified"]
        verified_hyps = [verified_hyp_records[h_ck] for h_ck, _ in inc_hyps if h_ck in verified_hyp_records]

        for _inc, good_h, good_pr, good_turn, good_actual_act, _p_det in verified_hyps:
            good_step = int(good_turn["stepIndex"])
            good_dec_step = good_h.get("decisionStepIndex")
            good_hid_s = _extract_strict_str_id(good_h, "hypothesisId")
            if not _is_valid_safe_step_index(good_dec_step) or good_dec_step != good_step:
                _reject("stream_a", "dpo_missing_or_mismatched_chosen_decision_step", good_hid_s)
                continue

            dpo_ctx = _render_turn_v32_context(
                turn=good_turn,
                run_dir=run_p,
                sc_dir=sc_p,
                out_dir=out_p,
                run_id=run_id,
                sc_id=scenario_id,
                expect_think=True,
            )
            if dpo_ctx is None:
                continue
            dpo_elem_meta = _extract_elem_meta_by_ref(good_turn)

            if _has_dpo_outcome_label_leak(_strict_str_or_empty(good_h.get("probeLabel"))) or _has_dpo_outcome_label_leak(
                _strict_str_or_empty(good_h.get("proposedProbe"))
            ):
                _reject("stream_a", "dpo_outcome_hint_in_label", good_hid_s)
                continue

            good_tgt = _reconstruct_neutral_native_target_desc(good_actual_act, elem_map=dpo_ctx["elem_map"])
            dpo_obs_sum = _extract_obs_summary(good_turn)
            dpo_inc_sum = f"{_safe_str_or_diag(inc.get('category'))}: {query_text[:54]}"
            dpo_mem_sum = "当前已记录本地交互观测与受阻条件。"

            for bad_ck, bad_h in falsified_hyps:
                bad_id = bad_ck[4]
                if bad_ck[:4] != inc_ck[:4]:
                    _reject("stream_a", "dpo_cross_timeline_rejected_hypothesis", bad_id)
                    continue
                # Per-candidate raw external provenance on rejected `bad_h` too (`P0-01`)!
                bad_ext_ok, bad_ext_errs = _has_per_record_raw_external_source(inc, bad_h)
                if not bad_ext_ok:
                    _reject("stream_a", "dpo_rejected_hypothesis_missing_external_source", bad_id, bad_ext_errs)
                    continue
                bad_dec_step = bad_h.get("decisionStepIndex")
                bad_created = bad_h.get("createdAtStep")
                if not _is_valid_safe_step_index(bad_dec_step) or bad_dec_step != good_step:
                    _reject("stream_a", "dpo_missing_or_mismatched_rejected_decision_step", bad_id)
                    continue
                if not _is_valid_safe_step_index(bad_created) or bad_created > bad_dec_step:
                    _reject("stream_a", "dpo_rejected_hypothesis_created_after_decision", bad_id)
                    continue
                if _has_dpo_outcome_label_leak(_strict_str_or_empty(bad_h.get("probeLabel"))) or _has_dpo_outcome_label_leak(
                    _strict_str_or_empty(bad_h.get("proposedProbe"))
                ):
                    _reject("stream_a", "dpo_outcome_hint_in_label", bad_id)
                    continue
                bad_act = _normalize_action_for_equality(bad_h.get("probeAction"))
                if bad_act is None or _strict_typed_equal(bad_act, good_actual_act):
                    _reject("stream_a", "dpo_invalid_or_identical_rejected_action", bad_id)
                    continue
                if not (
                    _is_action_legally_executable_in_ctx(good_actual_act, dpo_ctx, elem_meta_by_ref=dpo_elem_meta)
                    and _is_action_legally_executable_in_ctx(bad_act, dpo_ctx, elem_meta_by_ref=dpo_elem_meta)
                ):
                    _reject("stream_a", "dpo_action_not_executable_in_decision_state", bad_id)
                    continue

                bad_tgt = _reconstruct_neutral_native_target_desc(bad_act, elem_map=dpo_ctx["elem_map"])
                ch_th, ch_rat = _build_isomorphic_epistemic_think_and_rationale(
                    obs_summary=dpo_obs_sum,
                    incident_summary=dpo_inc_sum,
                    memory_summary=dpo_mem_sum,
                    target_desc=good_tgt,
                )
                rj_th, rj_rat = _build_isomorphic_epistemic_think_and_rationale(
                    obs_summary=dpo_obs_sum,
                    incident_summary=dpo_inc_sum,
                    memory_summary=dpo_mem_sum,
                    target_desc=bad_tgt,
                )
                ch_reply = f"<think>\n{ch_th}\n</think>\n" + json.dumps(
                    {"mode": "act", "action": good_actual_act, "goalStatus": "in_progress", "rationale": ch_rat, "memoryNotes": []},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                rj_reply = f"<think>\n{rj_th}\n</think>\n" + json.dumps(
                    {"mode": "act", "action": bad_act, "goalStatus": "in_progress", "rationale": rj_rat, "memoryNotes": []},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                vr_ch = validate_atomic_sft_reply(
                    ch_reply,
                    valid_refs=dpo_ctx["actionable_refs"] if not dpo_ctx["is_pixel"] else None,
                    expect_think=True,
                    strict_json=True,
                    declared_keys=dpo_ctx["declared_keys"],
                    registered_macros=dpo_ctx["reg_macros"],
                    forbid_transient_memory_refs=True,
                    allowed_episode_place_ids=dpo_ctx["grounded_places"],
                    prompt_mode="v3.2",
                    allowed_capabilities=dpo_ctx["allowed_caps"],
                    coord_space="pixel",
                    viewport=dpo_ctx["viewport"],
                )
                vr_rj = validate_atomic_sft_reply(
                    rj_reply,
                    valid_refs=dpo_ctx["actionable_refs"] if not dpo_ctx["is_pixel"] else None,
                    expect_think=True,
                    strict_json=True,
                    declared_keys=dpo_ctx["declared_keys"],
                    registered_macros=dpo_ctx["reg_macros"],
                    forbid_transient_memory_refs=True,
                    allowed_episode_place_ids=dpo_ctx["grounded_places"],
                    prompt_mode="v3.2",
                    allowed_capabilities=dpo_ctx["allowed_caps"],
                    coord_space="pixel",
                    viewport=dpo_ctx["viewport"],
                )
                if not (vr_ch.get("ok") and vr_rj.get("ok")):
                    _reject("stream_a", "dpo_reply_val_failed", bad_id)
                    continue

                img_shas = [_sha256_file(out_p / rel) for rel in dpo_ctx["images"] if (out_p / rel).is_file()]
                dpo_row = {
                    "messages": [
                        {"role": "system", "content": dpo_ctx["sys_prompt"]},
                        {"role": "user", "content": dpo_ctx["user_text"]},
                        {"role": "assistant", "content": ch_reply},
                    ],
                    "rejected_response": rj_reply,
                    "images": list(dpo_ctx["images"]),
                    "dpo_meta": {
                        "stream_schema": "epistemic_assisted_dpo.v1",
                        "stage": "atomic_v4_7_epistemic_stream_a_dpo",
                        "source": "epistemic_campaign_flywheel",
                        "stream": "stream_a_assisted_epistemic",
                        "prompt_format_version": "v3.2",
                        "diagnostic_policy": "advisory_progress",
                        "category": f"tier2_{dpo_ctx['surface_mode']}",
                        "tier": "tier2_escalated",
                        "subkind": "verified_vs_falsified_hypothesis_dpo",
                        "dpo_kind": "verified_vs_falsified_hypothesis_dpo",
                        "require_think_parity": True,
                        "surface": dpo_ctx["surface_mode"],
                        "coord_space": "pixel",
                        "viewport": list(dpo_ctx["viewport"]),
                        "run_id": run_id,
                        "scenario_id": scenario_id,
                        "session_id": inc_ck[2],
                        "timeline_key": inc_ck[3],
                        "step_index": good_step,
                        "decision_step_index": good_step,
                        "incident_id": inc_id,
                        "chosen_hypothesis_id": str(good_h["hypothesisId"]),
                        "rejected_hypothesis_id": bad_id,
                        "proof_id": str(good_pr["proofId"]),
                        "illegal_action_loops": 0,
                        "audit_rejections": 0,
                        "valid_refs": dpo_ctx["actionable_refs"] if not dpo_ctx["is_pixel"] else None,
                        "visible_refs": dpo_ctx["visible_refs"] if not dpo_ctx["is_pixel"] else None,
                        "allowed_capabilities": dpo_ctx["allowed_caps"],
                        "element_names_by_ref": dpo_ctx["elem_map"] if not dpo_ctx["is_pixel"] else None,
                        "group_key": f"m13_assisted:{run_id}:{scenario_id}:{inc_id}",
                    },
                }
                dpo_row = _ensure_canonical_sample_id(dpo_row, img_shas)
                th_ok, hd_ok = _check_dpo_heading_and_think_parity(dpo_row)
                if (
                    th_ok
                    and hd_ok
                    and audit_atomic_sample_m2_6(dpo_row, expect_dpo=True).get("ok")
                    and check_tier_category_think_conflict(dpo_row).get("ok")
                    and validate_stream_record_schema_exclusivity(dpo_row, "epistemic_assisted_dpo.v1")[0]
                ):
                    stream_a_dpo_rows.append(dpo_row)
                    stats["stream_a_emitted:dpo_verified_vs_falsified"] += 1
                else:
                    _reject("stream_a", "dpo_gate_failed", bad_id)

    # ------------------------------------------------------------------
    # Stream B Detached SFT & Detached DPO
    # ------------------------------------------------------------------
    for h_ck, (inc, h, pr, p_turn, actual_act, _p_det) in verified_hyp_records.items():
        hid = h_ck[4]
        inc_ck = (h_ck[0], h_ck[1], h_ck[2], h_ck[3], str(inc["incidentId"]).strip())
        p_step = int(p_turn["stepIndex"])
        p_ep = int(p_turn["timelineEpoch"])
        p_sid = h_ck[2]
        p_tl_id = str(p_turn["timelineId"]).strip()
        scope = (p_sid, h_ck[3])
        scope_turns_step = dedup_turns_by_scope.get(scope, {})
        scope_obs_idx = obs_index_by_scope.get(scope, {"by_step_stage": {}, "by_alias": {}, "dup_aliases": set()})

        # Trajectory-wide causal quarantine corpus scoped strictly by `(runId, scenarioId, session, timeline, 0 <= step <= p_step)` (`P0-01-D`)!
        def _matches_run_and_scenario(rec: dict[str, Any]) -> bool:
            return _rec_matches_required_run_and_scenario(rec, run_id, scenario_id, allow_unscoped_inherit=True)

        causal_scope_incidents = [
            cand_inc
            for cand_inc in incidents
            if isinstance(cand_inc, dict)
            and _matches_run_and_scenario(cand_inc)
            and _canonical_session_id(cand_inc) == p_sid
            and _canonical_timeline_key(cand_inc) == h_ck[3]
            and _is_valid_safe_step_index(cand_inc.get("stepIndex"))
            and int(cand_inc["stepIndex"]) <= p_step
        ]
        causal_scope_hyps = [
            cand_h
            for cand_h in hypotheses
            if isinstance(cand_h, dict)
            and _matches_run_and_scenario(cand_h)
            and _canonical_session_id(cand_h) == p_sid
            and _canonical_timeline_key(cand_h) == h_ck[3]
            and _is_valid_safe_step_index(cand_h.get("createdAtStep"))
            and int(cand_h["createdAtStep"]) <= p_step
        ]
        # Unconditionally guarantee current incident `inc` AND current hypothesis `h` enter quarantine corpus (`P0-01-D`)!
        if all(x is not inc for x in causal_scope_incidents):
            causal_scope_incidents.append(inc)
        if all(x is not h for x in causal_scope_hyps):
            causal_scope_hyps.append(h)
        # Pass PRE-DEDUP raw historical turns for this trajectory into quarantine corpus so duplicate-step
        # historical turns dropped from `scope_turns_step` still contribute all their external tokens (`P0-01-D`)!
        q_scope4 = (run_id, scenario_id, p_sid, h_ck[3])
        scope_raw_turns_for_q = raw_turns_by_scope4.get(q_scope4) or list(scope_turns_step.values())
        ext_quarantine, ext_q_invalid = collect_complete_external_quarantine_corpus(
            incident=inc,
            extra_incidents=causal_scope_incidents,
            hypotheses=causal_scope_hyps,
            turns=scope_raw_turns_for_q,
            run_id=run_id,
            scenario_id=scenario_id,
            timeline_key=h_ck[3],
            session_id=p_sid,
            max_step=p_step,
            force_include_hypotheses=[h],
            return_invalid=True,
        )
        # Preserve external text tokens recovered from duplicate-key/corrupt JSONL input lines BEFORE checking leaks (`P0`, `P1-B`)!
        extra_q_list: list[str] = []
        if extra_quarantine_texts_by_scope4 and q_scope4 in extra_quarantine_texts_by_scope4:
            extra_q_list.extend(t_q for t_q in extra_quarantine_texts_by_scope4[q_scope4] if isinstance(t_q, str) and t_q.strip())
        if extra_quarantine_texts_by_partial_pattern:
            for pat_q, pat_texts in extra_quarantine_texts_by_partial_pattern.items():
                if _scope4_matches_partial_pattern(q_scope4, pat_q):
                    extra_q_list.extend(t_q for t_q in pat_texts if isinstance(t_q, str) and t_q.strip())
        if global_extra_quarantine_texts:
            extra_q_list.extend(t_q for t_q in global_extra_quarantine_texts if isinstance(t_q, str) and t_q.strip())
        if extra_q_list:
            ext_q_seen = set(ext_quarantine)
            for t_q in extra_q_list:
                if t_q not in ext_q_seen:
                    ext_quarantine.append(t_q)
                    ext_q_seen.add(t_q)
        if ext_q_invalid or not ext_quarantine:
            _reject("stream_b", "missing_or_invalid_external_quarantine_corpus", hid)
            continue

        native_obs_probe = collect_causal_native_observation_texts(
            list(scope_turns_step.values()),
            max_step=p_step,
            timeline_epoch=p_ep,
            session_id=p_sid,
            timeline_id=p_tl_id,
            run_id=run_id,
            scenario_id=scenario_id,
        )

        det_turn, wl_errs, trusted_facts = _build_whitelisted_detached_turn(
            p_turn,
            actual_action=actual_act,
            native_observation_texts=native_obs_probe,
            external_texts=ext_quarantine,
            verified_proof_registry=verified_proof_registry,
            obs_index=scope_obs_idx,
            run_id=run_id,
            scenario_id=scenario_id,
        )
        if det_turn is None or wl_errs:
            _reject("stream_b", "external_token_or_contamination_leak", hid, wl_errs)
            continue
        if _is_scope4_corrupt(q_scope4):
            _reject("stream_b", "corrupt_jsonl_input_in_trajectory_scope", hid)
            continue

        det_ctx = _render_turn_v32_context(
            turn=det_turn,
            run_dir=run_p,
            sc_dir=sc_p,
            out_dir=out_p,
            run_id=run_id,
            sc_id=scenario_id,
            expect_think=True,
        )
        if det_ctx is None:
            _reject("stream_b", "render_ctx_failed", hid)
            continue
        det_elem_meta = _extract_elem_meta_by_ref(det_turn)

        if not _is_action_legally_executable_in_ctx(actual_act, det_ctx, elem_meta_by_ref=det_elem_meta):
            _reject("stream_b", "chosen_action_not_executable_in_detached_ctx", hid)
            continue

        det_caps = [c for c in det_ctx["allowed_caps"] if isinstance(c, str) and not c.lower().startswith("epistemic.")]
        det_obs_sum = _extract_obs_summary(det_turn)
        det_mem_sum = _extract_trusted_memory_summary(trusted_facts)
        det_tgt = _reconstruct_neutral_native_target_desc(actual_act, elem_map=det_ctx["elem_map"])
        det_th, det_rat = _build_detached_native_think_and_rationale(
            obs_summary=det_obs_sum,
            native_memory_summary=det_mem_sum,
            target_desc=det_tgt,
        )
        det_reply = f"<think>\n{det_th}\n</think>\n" + json.dumps(
            {"mode": "act", "action": actual_act, "goalStatus": "in_progress", "rationale": det_rat, "memoryNotes": []},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        vr_b = validate_atomic_sft_reply(
            det_reply,
            valid_refs=det_ctx["actionable_refs"] if not det_ctx["is_pixel"] else None,
            expect_think=True,
            strict_json=True,
            declared_keys=det_ctx["declared_keys"],
            registered_macros=det_ctx["reg_macros"],
            forbid_transient_memory_refs=True,
            allowed_episode_place_ids=det_ctx["grounded_places"],
            prompt_mode="v3.2",
            allowed_capabilities=det_caps,
            coord_space="pixel",
            viewport=det_ctx["viewport"],
        )
        if not vr_b.get("ok"):
            _reject("stream_b", "sft_val_failed", hid, vr_b.get("error"))
            continue

        img_shas = [_sha256_file(out_p / rel) for rel in det_ctx["images"] if (out_p / rel).is_file()]
        det_row = _make_sample(
            system_prompt=det_ctx["sys_prompt"],
            user_text=det_ctx["user_text"],
            assistant_reply=det_reply,
            images=det_ctx["images"],
            meta={
                "stream_schema": "epistemic_detached_sft.v1",
                "stage": "atomic_v4_7_epistemic_stream_b_detached_sft",
                "source": "epistemic_campaign_flywheel",
                "stream": "stream_b_detached_breakthrough",
                "prompt_format_version": "v3.2",
                "diagnostic_policy": "advisory_progress",
                "category": f"tier2_{det_ctx['surface_mode']}",
                "tier": "tier2_escalated",
                "subkind": "detached_verified_breakthrough_sft",
                "surface": det_ctx["surface_mode"],
                "coord_space": "pixel",
                "viewport": list(det_ctx["viewport"]),
                "run_id": run_id,
                "scenario_id": scenario_id,
                "session_id": p_sid,
                "timeline_key": h_ck[3],
                "step_index": p_step,
                "illegal_action_loops": 0,
                "audit_rejections": 0,
                "think_chars": vr_b["think_chars"],
                "valid_refs": det_ctx["actionable_refs"] if not det_ctx["is_pixel"] else None,
                "visible_refs": det_ctx["visible_refs"] if not det_ctx["is_pixel"] else None,
                "allowed_capabilities": det_caps,
                "element_names_by_ref": det_ctx["elem_map"] if not det_ctx["is_pixel"] else None,
                "group_key": f"m13_detached:{run_id}:{scenario_id}",
            },
        )
        det_row = _ensure_canonical_sample_id(det_row, img_shas)

        native_elem_coords = _extract_native_element_coords_by_ref(det_turn, coord_space="pixel")
        zero_ok, leak_v = audit_detached_sample_zero_external_leakage(
            det_row,
            external_texts=ext_quarantine,
            native_observation_texts=native_obs_probe,
            native_element_coords_by_ref=native_elem_coords,
        )
        if not zero_ok:
            _reject("stream_b", "secondary_zero_residual_leakage", hid, leak_v)
            continue

        if (
            audit_atomic_sample_m2_6(det_row, expect_dpo=False).get("ok")
            and check_tier_category_think_conflict(det_row).get("ok")
            and validate_stream_record_schema_exclusivity(det_row, "epistemic_detached_sft.v1")[0]
        ):
            stream_b_detached_sft_rows.append(det_row)
            detached_audit_context_by_sample_id[str(det_row["sample_id"])] = (
                list(ext_quarantine),
                list(native_obs_probe),
                dict(native_elem_coords),
            )
            stats["stream_b_emitted:detached_sft"] += 1
        else:
            _reject("stream_b", "sft_m26_tier_or_schema", hid)
            continue

        # Stream B Detached DPO: requires per-candidate external provenance on `bad_h` too (`P0-01`)!
        h_dec_step = h.get("decisionStepIndex")
        if not _is_valid_safe_step_index(h_dec_step) or h_dec_step != p_step:
            continue

        for bad_ck, bad_h in hyps_by_inc_ck.get(inc_ck, ()):
            if _strict_str_or_empty(bad_h.get("status")) != "falsified":
                continue
            bad_id = bad_ck[4]
            if bad_ck[:4] != h_ck[:4]:
                continue
            bad_ext_ok, bad_ext_errs = _has_per_record_raw_external_source(inc, bad_h)
            if not bad_ext_ok:
                _reject("stream_b", "detached_dpo_rejected_hypothesis_missing_external_source", bad_id, bad_ext_errs)
                continue
            bad_dec_step = bad_h.get("decisionStepIndex")
            bad_created = bad_h.get("createdAtStep")
            if not _is_valid_safe_step_index(bad_dec_step) or bad_dec_step != p_step:
                _reject("stream_b", "detached_dpo_missing_or_mismatched_decision_step", bad_id)
                continue
            if not _is_valid_safe_step_index(bad_created) or bad_created > bad_dec_step:
                _reject("stream_b", "detached_dpo_rejected_hypothesis_created_after_decision", bad_id)
                continue
            if _has_dpo_outcome_label_leak(_strict_str_or_empty(bad_h.get("probeLabel"))) or _has_dpo_outcome_label_leak(
                _strict_str_or_empty(bad_h.get("proposedProbe"))
            ):
                _reject("stream_b", "detached_dpo_outcome_hint_in_label", bad_id)
                continue
            if _has_dpo_outcome_label_leak(_strict_str_or_empty(h.get("probeLabel"))) or _has_dpo_outcome_label_leak(
                _strict_str_or_empty(h.get("proposedProbe"))
            ):
                _reject("stream_b", "detached_dpo_outcome_hint_in_label", hid)
                continue
            bad_act = _normalize_action_for_equality(bad_h.get("probeAction"))
            if bad_act is None or _strict_typed_equal(bad_act, actual_act):
                continue
            if not (
                _is_action_legally_executable_in_ctx(actual_act, det_ctx, elem_meta_by_ref=det_elem_meta)
                and _is_action_legally_executable_in_ctx(bad_act, det_ctx, elem_meta_by_ref=det_elem_meta)
            ):
                _reject("stream_b", "detached_dpo_action_not_executable", bad_id)
                continue
            bad_tgt = _reconstruct_neutral_native_target_desc(bad_act, elem_map=det_ctx["elem_map"])
            rj_th, rj_rat = _build_detached_native_think_and_rationale(
                obs_summary=det_obs_sum,
                native_memory_summary=det_mem_sum,
                target_desc=bad_tgt,
            )
            rj_reply = f"<think>\n{rj_th}\n</think>\n" + json.dumps(
                {"mode": "act", "action": bad_act, "goalStatus": "in_progress", "rationale": rj_rat, "memoryNotes": []},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            vr_rj_b = validate_atomic_sft_reply(
                rj_reply,
                valid_refs=det_ctx["actionable_refs"] if not det_ctx["is_pixel"] else None,
                expect_think=True,
                strict_json=True,
                declared_keys=det_ctx["declared_keys"],
                registered_macros=det_ctx["reg_macros"],
                forbid_transient_memory_refs=True,
                allowed_episode_place_ids=det_ctx["grounded_places"],
                prompt_mode="v3.2",
                allowed_capabilities=det_caps,
                coord_space="pixel",
                viewport=det_ctx["viewport"],
            )
            if not vr_rj_b.get("ok"):
                continue
            det_dpo = {
                "messages": [
                    {"role": "system", "content": det_ctx["sys_prompt"]},
                    {"role": "user", "content": det_ctx["user_text"]},
                    {"role": "assistant", "content": det_reply},
                ],
                "rejected_response": rj_reply,
                "images": list(det_ctx["images"]),
                "dpo_meta": {
                    "stream_schema": "epistemic_detached_dpo.v1",
                    "stage": "atomic_v4_7_epistemic_stream_b_detached_dpo",
                    "source": "epistemic_campaign_flywheel",
                    "stream": "stream_b_detached_breakthrough",
                    "prompt_format_version": "v3.2",
                    "diagnostic_policy": "advisory_progress",
                    "category": f"tier2_{det_ctx['surface_mode']}",
                    "tier": "tier2_escalated",
                    "subkind": "detached_verified_vs_falsified_dpo",
                    "dpo_kind": "detached_verified_vs_falsified_dpo",
                    "require_think_parity": True,
                    "surface": det_ctx["surface_mode"],
                    "coord_space": "pixel",
                    "viewport": list(det_ctx["viewport"]),
                    "run_id": run_id,
                    "scenario_id": scenario_id,
                    "session_id": p_sid,
                    "timeline_key": h_ck[3],
                    "step_index": p_step,
                    "decision_step_index": p_step,
                    "illegal_action_loops": 0,
                    "audit_rejections": 0,
                    "valid_refs": det_ctx["actionable_refs"] if not det_ctx["is_pixel"] else None,
                    "visible_refs": det_ctx["visible_refs"] if not det_ctx["is_pixel"] else None,
                    "allowed_capabilities": det_caps,
                    "element_names_by_ref": det_ctx["elem_map"] if not det_ctx["is_pixel"] else None,
                    "group_key": f"m13_detached:{run_id}:{scenario_id}",
                },
            }
            det_dpo = _ensure_canonical_sample_id(det_dpo, img_shas)
            # Explicitly guarantee current pair's `(h, bad_h)` AND pre-dedup raw historical turns enter THIS DPO pair's quarantine corpus (`P0-01-D`)!
            pair_ext_quarantine, pair_q_invalid = collect_complete_external_quarantine_corpus(
                incident=inc,
                extra_incidents=causal_scope_incidents,
                hypotheses=causal_scope_hyps,
                turns=scope_raw_turns_for_q,
                run_id=run_id,
                scenario_id=scenario_id,
                timeline_key=h_ck[3],
                session_id=p_sid,
                max_step=p_step,
                force_include_hypotheses=[h, bad_h],
                return_invalid=True,
            )
            # Deduplicate-union `pair_ext_quarantine` with augmented `ext_quarantine` (incl. scoped, partial-scope, & global extra quarantine texts) so DPO audit & disk re-audit NEVER drop supplementary quarantine texts (`P0-C`)!
            if ext_quarantine:
                pair_q_seen = set(pair_ext_quarantine)
                for t_q in ext_quarantine:
                    if isinstance(t_q, str) and t_q.strip() and t_q not in pair_q_seen:
                        pair_ext_quarantine.append(t_q)
                        pair_q_seen.add(t_q)
            if pair_q_invalid or not pair_ext_quarantine:
                _reject("stream_b", "detached_dpo_invalid_quarantine_corpus", bad_id)
                continue
            dpo_leak_ok, dpo_leak_v = audit_detached_sample_zero_external_leakage(
                det_dpo,
                external_texts=pair_ext_quarantine,
                native_observation_texts=native_obs_probe,
                native_element_coords_by_ref=native_elem_coords,
            )
            th_ok, hd_ok = _check_dpo_heading_and_think_parity(det_dpo)
            if (
                dpo_leak_ok
                and th_ok
                and hd_ok
                and audit_atomic_sample_m2_6(det_dpo, expect_dpo=True).get("ok")
                and check_tier_category_think_conflict(det_dpo).get("ok")
                and validate_stream_record_schema_exclusivity(det_dpo, "epistemic_detached_dpo.v1")[0]
            ):
                stream_b_detached_dpo_rows.append(det_dpo)
                detached_audit_context_by_sample_id[str(det_dpo["sample_id"])] = (
                    list(pair_ext_quarantine),
                    list(native_obs_probe),
                    dict(native_elem_coords),
                )
                stats["stream_b_emitted:detached_dpo"] += 1
            else:
                _reject("stream_b", "detached_dpo_gate_failed", bad_id, dpo_leak_v if not dpo_leak_ok else None)

    # ------------------------------------------------------------------
    # Stream C Unassisted Reproduction SFT (`P0-02-C`, `P1-01`, `P1-03`, `P1-07`, `P1-09`)
    # Uses the EXACT SAME `_build_verified_arm_d_registry` as `evaluate_detachment_reproduction`
    # AND reuses ONE UNIFIED reconciled summary map + taint set across BOTH explicit & derived Arm D!
    # ------------------------------------------------------------------
    eff_arm_d_source = arm_d_events if arm_d_events is not None else derived_arm_d_events

    eligible_arm_d_by_id, arm_d_ineligible_details = _build_verified_arm_d_registry(
        eff_arm_d_source,
        allowed_epistemic_capabilities=allowed_ep_caps,
        arm_d_summaries_by_session=final_summaries_by_traj,
        tainted_summary_keys=tainted_summary_keys,
        recovery_events_by_ck=rec_by_ck if (outer_rec_table_scopes or outer_rec_malformed_patterns) else None,
        milestones_by_ck=ms_by_ck if (outer_ms_table_scopes or outer_ms_malformed_patterns) else None,
        tainted_recovery_cks=dup_rec_cks if dup_rec_cks else None,
        tainted_milestone_cks=dup_ms_cks if dup_ms_cks else None,
        tainted_proof_cks=all_outer_tainted_proof_cks if all_outer_tainted_proof_cks else None,
        tainted_hypothesis_cks=all_outer_tainted_hyp_cks if all_outer_tainted_hyp_cks else None,
        outer_inline_milestones=outer_inline_milestones if outer_inline_milestones else None,
        outer_inline_recoveries=outer_inline_recoveries if outer_inline_recoveries else None,
        outer_raw_proof_to_hyps=dict(outer_raw_proof_to_hyps) if outer_raw_proof_to_hyps else None,
        outer_raw_hyp_to_proofs=dict(outer_raw_hyp_to_proofs) if outer_raw_hyp_to_proofs else None,
        outer_raw_proofs_by_pck=dict(outer_raw_proofs_by_pck) if outer_raw_proofs_by_pck else None,
        outer_milestone_table_scopes=outer_ms_table_scopes,
        outer_recovery_table_scopes=outer_rec_table_scopes,
        outer_milestone_malformed_patterns=outer_ms_malformed_patterns,
        outer_recovery_malformed_patterns=outer_rec_malformed_patterns,
        raw_outer_milestone_cks=raw_outer_ms_cks if raw_outer_ms_cks else None,
        raw_outer_recovery_cks=raw_outer_rec_cks if raw_outer_rec_cks else None,
        outer_raw_turns_by_scope4=dict(raw_turns_by_scope4) if raw_turns_by_scope4 else None,
        outer_unscoped_raw_turns=outer_unscoped_raw_turns if outer_unscoped_raw_turns else None,
        outer_dup_steps_by_scope4=dict(dup_steps_by_scope4) if dup_steps_by_scope4 else None,
        outer_duplicate_receipt_ids=duplicate_receipt_ids if duplicate_receipt_ids else None,
        raw_turn_receipt_ids_by_scope4=dict(raw_turn_receipt_ids_by_scope4) if raw_turn_receipt_ids_by_scope4 else None,
        raw_turn_milestone_ids_by_scope4=dict(raw_turn_milestone_ids_by_scope4) if raw_turn_milestone_ids_by_scope4 else None,
        raw_turn_recovery_ids_by_scope4=dict(raw_turn_recovery_ids_by_scope4) if raw_turn_recovery_ids_by_scope4 else None,
        outer_milestone_partial_taints=all_outer_ms_partial_taints if all_outer_ms_partial_taints else None,
        outer_recovery_partial_taints=all_outer_rec_partial_taints if all_outer_rec_partial_taints else None,
        run_id=run_id,
        scenario_id=scenario_id,
    )
    arm_d_ineligible_by_id = {_strict_str_or_empty(d.get("eventId")): d.get("reasons") for d in arm_d_ineligible_details if isinstance(d, dict)}

    for r_idx, rep in enumerate(reproduction_records):
        if not isinstance(rep, dict):
            continue
        rep_id = _extract_strict_str_id(rep, "reproductionId", "eventId") or f"repro_{r_idx}"
        if arm_e_input_corrupt_all:
            _reject("stream_c", "corrupt_arm_e_input_jsonl", rep_id)
            continue
        if arm_d_summary_authority_corrupt:
            _reject("stream_c", "corrupt_arm_d_summary_authority", rep_id)
            continue
        bound_ev_id = _extract_strict_str_id(rep, "eventId", "incidentId")
        bound_arm_d = eligible_arm_d_by_id.get(bound_ev_id)
        if bound_arm_d is None:
            _reject(
                "stream_c",
                "unbound_to_eligible_arm_d_registry",
                rep_id,
                {"eventId": bound_ev_id, "arm_d_ineligible_reasons": arm_d_ineligible_by_id.get(bound_ev_id)},
            )
            continue
        arm_d_sc4 = (
            run_id,
            scenario_id,
            str(bound_arm_d.get("arm_d_session_id") or ""),
            str(bound_arm_d.get("arm_d_timeline_key") or ""),
        )
        if _is_scope4_corrupt(arm_d_sc4):
            _reject("stream_c", "corrupt_jsonl_input_in_arm_d_scope", rep_id)
            continue

        # Require authoritative Arm E trajectory summary bound by `trajectoryId` (NEVER fall back to Arm D `match_summary`!)
        traj_id = _extract_strict_str_id(rep, "trajectoryId")
        if traj_id and traj_id in eff_corrupt_arm_e_traj_ids:
            _reject("stream_c", "corrupt_jsonl_input_in_arm_e_trajectory", rep_id)
            continue
        auth_e_summary: Any = (
            None
            if arm_e_summaries_corrupt
            else (
                arm_e_summaries_by_trajectory.get(traj_id)
                if (traj_id and isinstance(arm_e_summaries_by_trajectory, dict) and traj_id in arm_e_summaries_by_trajectory)
                else None
            )
        )
        auth_e_turns = (
            arm_e_turns_by_trajectory.get(traj_id)
            if (traj_id and isinstance(arm_e_turns_by_trajectory, dict) and traj_id in arm_e_turns_by_trajectory)
            else (
                [] if isinstance(arm_e_turns_by_trajectory, dict) else None
            )
        )
        ok_e, e_reasons, e_info = _verify_arm_e_independent_reproduction(
            rep,
            arm_d_record=bound_arm_d,
            authoritative_summary=auth_e_summary,
            require_cross_episode_memory_isolated=True,
            arm_e_turns=auth_e_turns,
            arm_e_recovery_events_by_id=arm_e_recovery_events_by_id,
            arm_e_milestones_by_id=arm_e_milestones_by_id,
            arm_e_raw_milestone_records=arm_e_raw_milestone_records,
            arm_e_raw_recovery_records=arm_e_raw_recovery_records,
            arm_e_tainted_milestone_ids=arm_e_tainted_milestone_ids,
            arm_e_tainted_recovery_ids=arm_e_tainted_recovery_ids,
            arm_e_milestone_table_scopes=arm_e_milestone_table_scopes,
            arm_e_milestone_malformed_patterns=arm_e_milestone_malformed_patterns,
            arm_e_recovery_table_scopes=arm_e_recovery_table_scopes,
            arm_e_recovery_malformed_patterns=arm_e_recovery_malformed_patterns,
            run_id=run_id,
            scenario_id=scenario_id,
            source_label=f"repro:{rep_id}",
        )
        if not ok_e or e_info is None:
            _reject("stream_c", "arm_e_independent_verification_failed", rep_id, e_reasons)
            continue
        arm_e_sc4 = (run_id, scenario_id, str(e_info.get("session_id") or ""), str(e_info.get("timeline_key") or ""))
        if any(_scope4_matches_partial_pattern(arm_e_sc4, pat_e) for pat_e in eff_corrupt_arm_e_partial_patterns):
            _reject("stream_c", "corrupt_jsonl_input_in_arm_e_partial_scope", rep_id)
            continue

        rep_turn = e_info["turn"]
        rep_act = e_info["action"]
        rep_ctx = _render_turn_v32_context(
            turn=rep_turn,
            run_dir=run_p,
            sc_dir=sc_p,
            out_dir=out_p,
            run_id=run_id,
            sc_id=scenario_id,
            expect_think=True,
        )
        if rep_ctx is None:
            _reject("stream_c", "render_ctx_failed", rep_id)
            continue
        rep_elem_meta = _extract_elem_meta_by_ref(rep_turn)
        if not _is_action_legally_executable_in_ctx(rep_act, rep_ctx, elem_meta_by_ref=rep_elem_meta):
            _reject("stream_c", "arm_e_action_not_executable", rep_id)
            continue

        rep_caps = [c for c in rep_ctx["allowed_caps"] if isinstance(c, str) and not c.lower().startswith("epistemic.")]
        rep_tgt = _reconstruct_neutral_native_target_desc(rep_act, elem_map=rep_ctx["elem_map"])
        rep_th, rep_rat = _build_detached_native_think_and_rationale(
            obs_summary=_extract_obs_summary(rep_turn),
            native_memory_summary="当前无额外长期记忆条目。",
            target_desc=rep_tgt,
        )
        rep_reply = f"<think>\n{rep_th}\n</think>\n" + json.dumps(
            {"mode": "act", "action": rep_act, "goalStatus": "in_progress", "rationale": rep_rat, "memoryNotes": []},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        vr_c = validate_atomic_sft_reply(
            rep_reply,
            valid_refs=rep_ctx["actionable_refs"] if not rep_ctx["is_pixel"] else None,
            expect_think=True,
            strict_json=True,
            declared_keys=rep_ctx["declared_keys"],
            registered_macros=rep_ctx["reg_macros"],
            forbid_transient_memory_refs=True,
            allowed_episode_place_ids=rep_ctx["grounded_places"],
            prompt_mode="v3.2",
            allowed_capabilities=rep_caps,
            coord_space="pixel",
            viewport=rep_ctx["viewport"],
        )
        if not vr_c.get("ok"):
            _reject("stream_c", "sft_val_failed", rep_id, vr_c.get("error"))
            continue
        img_shas = [_sha256_file(out_p / rel) for rel in rep_ctx["images"] if (out_p / rel).is_file()]
        rep_row = _make_sample(
            system_prompt=rep_ctx["sys_prompt"],
            user_text=rep_ctx["user_text"],
            assistant_reply=rep_reply,
            images=rep_ctx["images"],
            meta={
                "stream_schema": "epistemic_unassisted_reproduction_sft.v1",
                "stage": "atomic_v4_7_epistemic_stream_c_reproduction_sft",
                "source": "epistemic_campaign_flywheel",
                "stream": "stream_c_unassisted_reproduction",
                "prompt_format_version": "v3.2",
                "diagnostic_policy": "advisory_progress",
                "category": f"tier2_{rep_ctx['surface_mode']}",
                "tier": "tier2_escalated",
                "subkind": "arm_e_unassisted_reproduction_sft",
                "surface": rep_ctx["surface_mode"],
                "coord_space": "pixel",
                "viewport": list(rep_ctx["viewport"]),
                "run_id": run_id,
                "scenario_id": scenario_id,
                "session_id": e_info["session_id"],
                "timeline_key": e_info["timeline_key"],
                "step_index": e_info["step_index"],
                "reproduction_id": rep_id,
                "bound_arm_d_event_id": bound_ev_id,
                "arm_e_proof_id": e_info["arm_e_proof_id"],
                "epistemic_mode": "off",
                "external_tool_calls": 0,
                "cross_episode_memory_isolated": True,
                "illegal_action_loops": 0,
                "audit_rejections": 0,
                "think_chars": vr_c["think_chars"],
                "valid_refs": rep_ctx["actionable_refs"] if not rep_ctx["is_pixel"] else None,
                "visible_refs": rep_ctx["visible_refs"] if not rep_ctx["is_pixel"] else None,
                "allowed_capabilities": rep_caps,
                "element_names_by_ref": rep_ctx["elem_map"] if not rep_ctx["is_pixel"] else None,
                "group_key": f"m13_repro:{run_id}:{scenario_id}",
            },
        )
        rep_row = _ensure_canonical_sample_id(rep_row, img_shas)
        if (
            audit_atomic_sample_m2_6(rep_row, expect_dpo=False).get("ok")
            and check_tier_category_think_conflict(rep_row).get("ok")
            and validate_stream_record_schema_exclusivity(rep_row, "epistemic_unassisted_reproduction_sft.v1")[0]
        ):
            stream_c_repro_sft_rows.append(rep_row)
            stats["stream_c_emitted:reproduction_sft"] += 1
        else:
            _reject("stream_c", "reproduction_sft_gate_failed", rep_id)

    # ------------------------------------------------------------------
    # Logistics Homeostatic Preemption DPO (`P1-01`, `P1-08`, `P1-09`)
    # MUST resolve its turn from the authoritative deduplicated `turns_by_ck` trajectory,
    # verify `serviceAnchor` & `frontierBookmark` against authoritative turn/registry records,
    # AND verify `chosen_act` targets the verified `serviceAnchor`!
    # ------------------------------------------------------------------
    for l_idx, cand in enumerate(logistics_preemption_candidates):
        if not isinstance(cand, dict):
            continue
        cid = _strict_str_or_empty(cand.get("candidateId")) or f"log_{l_idx}"
        # Require explicit `sessionId`, `timelineId`, `timelineEpoch` directly on candidate (NO borrowing from inline `cand["turn"]`, `P1-02`!)
        cand_dec_step = cand.get("decisionStepIndex")
        cand_sid = _canonical_session_id(cand)
        cand_tl = _canonical_timeline_key(cand)
        if not _is_valid_safe_step_index(cand_dec_step) or cand_sid is None or cand_tl is None:
            _reject("logistics", "missing_or_invalid_decision_state", cid)
            continue
        if _is_scope4_corrupt((run_id, scenario_id, cand_sid, cand_tl)):
            _reject("logistics", "corrupt_jsonl_input_in_trajectory_scope", cid)
            continue

        # Resolve authoritative turn strictly from deduplicated `turns_by_ck` trajectory (`P1-09`)!
        l_turn_ck = _composite_key(
            run_id=run_id,
            scenario_id=scenario_id,
            session_id=cand_sid,
            timeline_key=cand_tl,
            record_id=str(cand_dec_step),
        )
        l_turn = turns_by_ck.get(l_turn_ck)
        if l_turn is None:
            _reject("logistics", "turn_missing_from_authoritative_trajectory", cid)
            continue
        if "turn" in cand and cand["turn"] is not None and not _strict_typed_equal(cand["turn"], l_turn):
            _reject("logistics", "candidate_turn_conflicts_with_authoritative_trajectory", cid)
            continue

        lq_ok, lq_reasons = verify_dual_zero_quality_gate(
            _auth_summary_for_session(cand_sid),
            candidate_summary=cand.get("matchSummary"),
            candidate_summary_present=("matchSummary" in cand),
            top_level_fields=cand,
            turn=l_turn,
            source_label=f"logistics:{cid}",
        )
        if not lq_ok:
            _reject("logistics", "dual_zero_quality_gate", cid, lq_reasons)
            continue

        # Verify authoritative logistics state strictly from `l_turn.observationBefore.logisticsState` (ZERO fallback to candidate self-report!)
        obs_b = l_turn.get("observationBefore") if isinstance(l_turn.get("observationBefore"), dict) else {}
        log_state = obs_b.get("logisticsState") if isinstance(obs_b.get("logisticsState"), dict) else None
        if log_state is None:
            _reject("logistics", "missing_authoritative_logistics_state_in_turn_obs", cid)
            continue

        m_cont = log_state.get("marginContinue")
        m_thresh = log_state.get("marginThreshold")
        if (
            not _is_finite_number(m_cont)
            or not _is_finite_number(m_thresh)
            or m_cont > m_thresh
        ):
            _reject("logistics", "margin_preemption_condition_not_met", cid)
            continue
        if "marginContinue" in cand:
            if not _is_finite_number(cand["marginContinue"]) or cand["marginContinue"] != m_cont:
                _reject("logistics", "candidate_margin_conflicts_with_authoritative_obs", cid)
                continue
        if "marginThreshold" in cand:
            if not _is_finite_number(cand["marginThreshold"]) or cand["marginThreshold"] != m_thresh:
                _reject("logistics", "candidate_threshold_conflicts_with_authoritative_obs", cid)
                continue

        # Bidirectional-tainted merge of `serviceAnchor` across registry & turn `log_state` (NO overwrite on conflict, `P1-09`!)
        svc_anchor_id = _extract_strict_str_id(cand, "serviceAnchorId") or (
            _extract_strict_str_id(cand["serviceAnchor"], "anchorId") if isinstance(cand.get("serviceAnchor"), dict) else ""
        )
        auth_anchors: dict[str, dict[str, Any]] = {}
        tainted_anchor_ids: set[str] = set()

        def _reg_anchor(aid: str, a_obj: dict[str, Any]) -> None:
            a_sid = _canonical_session_id(a_obj)
            a_tl = _canonical_timeline_key(a_obj)
            if (a_sid is not None and a_sid != cand_sid) or (a_tl is not None and a_tl != cand_tl):
                return
            if aid in tainted_anchor_ids:
                return
            if aid in auth_anchors:
                if not _strict_typed_equal(auth_anchors[aid], a_obj):
                    tainted_anchor_ids.add(aid)
                    auth_anchors.pop(aid, None)
            else:
                auth_anchors[aid] = a_obj

        if isinstance(service_anchors_by_id, dict):
            for k_aid, v_a in service_anchors_by_id.items():
                obj_aid_str = _extract_strict_str_id(v_a, "anchorId") if isinstance(v_a, dict) else ""
                k_valid = isinstance(k_aid, str) and bool(k_aid.strip()) and k_aid == k_aid.strip()
                k_str = k_aid.strip() if isinstance(k_aid, str) else ""
                if not k_valid or not isinstance(v_a, dict) or not obj_aid_str or obj_aid_str != k_aid:
                    if k_str:
                        tainted_anchor_ids.add(k_str)
                        auth_anchors.pop(k_str, None)
                    if obj_aid_str:
                        tainted_anchor_ids.add(obj_aid_str)
                        auth_anchors.pop(obj_aid_str, None)
                    continue
                _reg_anchor(k_aid, v_a)
        for a in log_state.get("reachableServiceAnchors") or ():
            if isinstance(a, dict) and isinstance(a.get("anchorId"), str) and a["anchorId"].strip():
                _reg_anchor(a["anchorId"].strip(), a)

        if svc_anchor_id in tainted_anchor_ids:
            _reject("logistics", "conflicting_or_duplicate_service_anchor", cid, svc_anchor_id)
            continue
        auth_anchor = auth_anchors.get(svc_anchor_id)
        if not isinstance(auth_anchor, dict):
            _reject("logistics", "unresolvable_authoritative_service_anchor", cid, svc_anchor_id)
            continue
        if isinstance(cand.get("serviceAnchor"), dict) and not _strict_typed_equal(cand["serviceAnchor"], auth_anchor):
            _reject("logistics", "candidate_service_anchor_conflicts_with_authoritative", cid)
            continue
        exp_delta = auth_anchor.get("expectedRecoveryDelta")
        if (
            auth_anchor.get("verified") is not True
            or auth_anchor.get("reachable") is not True
            or not _is_finite_number(exp_delta)
            or exp_delta <= 0
        ):
            _reject("logistics", "invalid_or_unreachable_service_anchor", cid)
            continue

        # Bidirectional-tainted merge of `frontierBookmark` across registry & turn `log_state` (NO overwrite on conflict, `P1-09`!)
        fr_bm_id = _extract_strict_str_id(cand, "frontierBookmarkId") or (
            _extract_strict_str_id(cand["frontierBookmark"], "bookmarkId") if isinstance(cand.get("frontierBookmark"), dict) else ""
        )
        auth_bms: dict[str, dict[str, Any]] = {}
        tainted_bm_ids: set[str] = set()

        def _reg_bm(bid: str, b_obj: dict[str, Any]) -> None:
            b_sid = _canonical_session_id(b_obj)
            b_tl = _canonical_timeline_key(b_obj)
            if (b_sid is not None and b_sid != cand_sid) or (b_tl is not None and b_tl != cand_tl):
                return
            if bid in tainted_bm_ids:
                return
            if bid in auth_bms:
                if not _strict_typed_equal(auth_bms[bid], b_obj):
                    tainted_bm_ids.add(bid)
                    auth_bms.pop(bid, None)
            else:
                auth_bms[bid] = b_obj

        if isinstance(frontier_bookmarks_by_id, dict):
            for k_bid, v_b in frontier_bookmarks_by_id.items():
                obj_bid_str = _extract_strict_str_id(v_b, "bookmarkId") if isinstance(v_b, dict) else ""
                k_valid = isinstance(k_bid, str) and bool(k_bid.strip()) and k_bid == k_bid.strip()
                k_str = k_bid.strip() if isinstance(k_bid, str) else ""
                if not k_valid or not isinstance(v_b, dict) or not obj_bid_str or obj_bid_str != k_bid:
                    if k_str:
                        tainted_bm_ids.add(k_str)
                        auth_bms.pop(k_str, None)
                    if obj_bid_str:
                        tainted_bm_ids.add(obj_bid_str)
                        auth_bms.pop(obj_bid_str, None)
                    continue
                _reg_bm(k_bid, v_b)
        for bm in log_state.get("frontierBookmarks") or ():
            if isinstance(bm, dict) and isinstance(bm.get("bookmarkId"), str) and bm["bookmarkId"].strip():
                _reg_bm(bm["bookmarkId"].strip(), bm)

        if fr_bm_id in tainted_bm_ids:
            _reject("logistics", "conflicting_or_duplicate_frontier_bookmark", cid, fr_bm_id)
            continue
        auth_bm = auth_bms.get(fr_bm_id)
        if not isinstance(auth_bm, dict):
            _reject("logistics", "unresolvable_authoritative_frontier_bookmark", cid, fr_bm_id)
            continue
        if isinstance(cand.get("frontierBookmark"), dict) and not _strict_typed_equal(cand["frontierBookmark"], auth_bm):
            _reject("logistics", "candidate_frontier_bookmark_conflicts_with_authoritative", cid)
            continue
        fr_bm_sum = _compact_cjk_spaces(_strict_str_or_empty(auth_bm.get("summary")))
        if auth_bm.get("saved") is not True or len(fr_bm_sum) < 4:
            _reject("logistics", "invalid_frontier_bookmark", cid)
            continue

        l_res = _compact_cjk_spaces(_strict_str_or_empty(log_state.get("resourceSummary")))
        if len(l_res) < 4:
            _reject("logistics", "missing_authoritative_resource_summary", cid)
            continue

        # Verify REAL downstream service completion & rank-monotonic frontier progress conversion (`P1-06`, `P1-09`)!
        scope_l_turns = dedup_turns_by_scope.get((cand_sid, cand_tl), {})
        if "serviceEventId" in cand and cand["serviceEventId"] is not None and not _extract_strict_str_id(cand, "serviceEventId"):
            _reject("logistics", "invalid_service_event_id", cid)
            continue
        req_svc_event_id = _extract_strict_str_id(cand, "serviceEventId")
        susp_bm_rank = float(auth_bm["frontierRank"]) if _is_finite_number(auth_bm.get("frontierRank")) else 0.0
        svc_done_step: int | None = None
        verified_svc_event_id: str | None = None
        frontier_crossed = False
        peak_post_return_rank: float | None = None
        frontier_converted = False
        svc_invalidated = False
        for fut_step in sorted(s for s in scope_l_turns.keys() if s >= int(cand_dec_step)):
            ft = scope_l_turns[fut_step]
            ft_tc = _strict_str_or_empty(ft.get("terminalClass")).lower()
            ft_oc = _strict_str_or_empty(ft.get("outcome")).lower()
            ft_fail_or_rb = (
                ft.get("isRollback") is True
                or ft.get("restoredFromStep") is not None
                or ft_tc in FAILURE_OR_DEFEAT_OUTCOMES
                or ft_oc in FAILURE_OR_DEFEAT_OUTCOMES
            )
            if ft_fail_or_rb:
                svc_invalidated = True
                break
            if svc_done_step is None:
                if (
                    ft.get("serviceCompleted") is True
                    and ft.get("serviceEffectVerified") is True
                    and _extract_strict_str_id(ft, "serviceAnchorId") == svc_anchor_id
                ):
                    ft_sv_id = _strict_str_or_empty(ft.get("serviceEventId")) or f"svc_s{fut_step}"
                    if req_svc_event_id and ft_sv_id != req_svc_event_id:
                        continue
                    svc_done_step = fut_step
                    verified_svc_event_id = ft_sv_id
            elif fut_step > svc_done_step:
                f_rank_raw = ft.get("frontierProgressRank")
                f_rank = float(f_rank_raw) if _is_finite_number(f_rank_raw) else None
                if frontier_crossed and f_rank is not None:
                    if f_rank < susp_bm_rank or (peak_post_return_rank is not None and f_rank < peak_post_return_rank):
                        svc_invalidated = True
                        break
                    if peak_post_return_rank is None or f_rank > peak_post_return_rank:
                        peak_post_return_rank = f_rank
                rank_cross = f_rank is not None and (
                    f_rank > susp_bm_rank or (ft.get("returnedToSuspendedFrontier") is True and f_rank >= susp_bm_rank)
                )
                if rank_cross and not frontier_crossed:
                    frontier_crossed = True
                    peak_post_return_rank = f_rank
                ft_ms_id = _extract_strict_str_id(ft, "verifiedMilestoneId", "milestoneTombstoneId")
                rank_ok = (
                    frontier_crossed
                    and f_rank is not None
                    and f_rank >= susp_bm_rank
                    and (peak_post_return_rank is None or f_rank >= peak_post_return_rank)
                )
                prog_ok = ft.get("weakEscapePredicateOnly") is False and (
                    (ft.get("milestoneVerified") is True and bool(ft_ms_id))
                    or ft.get("verifiedProgress") is True
                )
                if rank_ok and prog_ok:
                    frontier_converted = True
                    break

        if svc_invalidated or svc_done_step is None or not verified_svc_event_id or not frontier_converted:
            _reject(
                "logistics",
                "missing_verified_service_completion_or_frontier_conversion",
                cid,
                {
                    "svc_done_step": svc_done_step,
                    "frontier_converted": frontier_converted,
                    "svc_invalidated": svc_invalidated,
                },
            )
            continue

        preempt_kind = _strict_str_or_empty(cand.get("preemptiveActionKind")).lower()
        if preempt_kind not in VALID_LOGISTICS_PREEMPTIVE_KINDS:
            _reject("logistics", "invalid_preemptive_action_kind", cid, preempt_kind)
            continue

        if _has_dpo_outcome_label_leak(_strict_str_or_empty(cand.get("chosenLabel"))) or _has_dpo_outcome_label_leak(
            _strict_str_or_empty(cand.get("rejectedLabel"))
        ):
            _reject("logistics", "dpo_outcome_hint_in_label", cid)
            continue

        chosen_act, _ch_rid, ch_act_errs = _extract_actual_dispatched_action(l_turn, duplicate_receipt_ids=duplicate_receipt_ids)
        if chosen_act is None or ch_act_errs:
            _reject("logistics", "invalid_dispatched_chosen_action", cid, ch_act_errs)
            continue

        # Conjunctive (`AND`) anchor action binding (`P1-09`): EVERY explicitly present binding key (EVEN when `None`!) MUST pass format & action equality!
        anchor_binding_checks: list[bool] = []
        if "preemptiveAction" in auth_anchor:
            pa_norm = _normalize_action_for_equality(auth_anchor["preemptiveAction"])
            anchor_binding_checks.append(pa_norm is not None and _strict_typed_equal(chosen_act, pa_norm))
        if "routeFirstAction" in auth_anchor:
            ra_norm = _normalize_action_for_equality(auth_anchor["routeFirstAction"])
            anchor_binding_checks.append(ra_norm is not None and _strict_typed_equal(chosen_act, ra_norm))
        if "actionRef" in auth_anchor:
            ar_val = auth_anchor["actionRef"]
            anchor_binding_checks.append(
                isinstance(ar_val, str) and bool(ar_val.strip()) and _strict_str_or_empty(chosen_act.get("ref")) == ar_val.strip()
            )
        targets_anchor = bool(anchor_binding_checks) and all(anchor_binding_checks)
        if not targets_anchor:
            _reject("logistics", "chosen_action_does_not_target_verified_service_anchor", cid)
            continue

        rejected_act = _normalize_action_for_equality(cand.get("recklessPushAction"))
        if rejected_act is None or _strict_typed_equal(rejected_act, chosen_act):
            _reject("logistics", "invalid_or_identical_reckless_action", cid)
            continue

        l_ctx = _render_turn_v32_context(
            turn=l_turn,
            run_dir=run_p,
            sc_dir=sc_p,
            out_dir=out_p,
            run_id=run_id,
            sc_id=scenario_id,
            expect_think=True,
        )
        if l_ctx is None:
            _reject("logistics", "render_ctx_failed", cid)
            continue
        l_elem_meta = _extract_elem_meta_by_ref(l_turn)
        if not (
            _is_action_legally_executable_in_ctx(chosen_act, l_ctx, elem_meta_by_ref=l_elem_meta)
            and _is_action_legally_executable_in_ctx(rejected_act, l_ctx, elem_meta_by_ref=l_elem_meta)
        ):
            _reject("logistics", "action_not_executable_in_decision_state", cid)
            continue

        l_caps = [c for c in l_ctx["allowed_caps"] if isinstance(c, str) and not c.lower().startswith("epistemic.")]
        l_obs = _extract_obs_summary(l_turn)
        ch_tgt = _reconstruct_neutral_native_target_desc(chosen_act, elem_map=l_ctx["elem_map"])
        rj_tgt = _reconstruct_neutral_native_target_desc(rejected_act, elem_map=l_ctx["elem_map"])

        ch_th, ch_rat = _build_isomorphic_logistics_think_and_rationale(
            obs_summary=l_obs,
            resource_summary=l_res,
            frontier_summary=fr_bm_sum,
            target_desc=ch_tgt,
        )
        rj_th, rj_rat = _build_isomorphic_logistics_think_and_rationale(
            obs_summary=l_obs,
            resource_summary=l_res,
            frontier_summary=fr_bm_sum,
            target_desc=rj_tgt,
        )
        ch_reply = f"<think>\n{ch_th}\n</think>\n" + json.dumps(
            {"mode": "act", "action": chosen_act, "goalStatus": "in_progress", "rationale": ch_rat, "memoryNotes": []},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        rj_reply = f"<think>\n{rj_th}\n</think>\n" + json.dumps(
            {"mode": "act", "action": rejected_act, "goalStatus": "in_progress", "rationale": rj_rat, "memoryNotes": []},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        vr_lc = validate_atomic_sft_reply(
            ch_reply,
            valid_refs=l_ctx["actionable_refs"] if not l_ctx["is_pixel"] else None,
            expect_think=True,
            strict_json=True,
            declared_keys=l_ctx["declared_keys"],
            registered_macros=l_ctx["reg_macros"],
            forbid_transient_memory_refs=True,
            allowed_episode_place_ids=l_ctx["grounded_places"],
            prompt_mode="v3.2",
            allowed_capabilities=l_caps,
            coord_space="pixel",
            viewport=l_ctx["viewport"],
        )
        vr_lr = validate_atomic_sft_reply(
            rj_reply,
            valid_refs=l_ctx["actionable_refs"] if not l_ctx["is_pixel"] else None,
            expect_think=True,
            strict_json=True,
            declared_keys=l_ctx["declared_keys"],
            registered_macros=l_ctx["reg_macros"],
            forbid_transient_memory_refs=True,
            allowed_episode_place_ids=l_ctx["grounded_places"],
            prompt_mode="v3.2",
            allowed_capabilities=l_caps,
            coord_space="pixel",
            viewport=l_ctx["viewport"],
        )
        if not (vr_lc.get("ok") and vr_lr.get("ok")):
            _reject("logistics", "dpo_reply_val_failed", cid)
            continue

        img_shas = [_sha256_file(out_p / rel) for rel in l_ctx["images"] if (out_p / rel).is_file()]
        log_row = {
            "messages": [
                {"role": "system", "content": l_ctx["sys_prompt"]},
                {"role": "user", "content": l_ctx["user_text"]},
                {"role": "assistant", "content": ch_reply},
            ],
            "rejected_response": rj_reply,
            "images": list(l_ctx["images"]),
            "dpo_meta": {
                "stream_schema": "logistics_homeostatic_dpo.v1",
                "stage": "atomic_v4_7_logistics_homeostatic_dpo",
                "source": "epistemic_campaign_flywheel",
                "stream": "logistics_homeostatic_preemption",
                "prompt_format_version": "v3.2",
                "diagnostic_policy": "advisory_progress",
                "category": f"tier2_{l_ctx['surface_mode']}",
                "tier": "tier2_escalated",
                "subkind": "survival_preemption_vs_reckless_depletion_dpo",
                "dpo_kind": "survival_preemption_vs_reckless_depletion_dpo",
                "require_think_parity": True,
                "surface": l_ctx["surface_mode"],
                "coord_space": "pixel",
                "viewport": list(l_ctx["viewport"]),
                "run_id": run_id,
                "scenario_id": scenario_id,
                "session_id": cand_sid,
                "timeline_key": cand_tl,
                "step_index": int(cand_dec_step),
                "decision_step_index": int(cand_dec_step),
                "service_anchor_id": svc_anchor_id,
                "service_event_id": verified_svc_event_id,
                "frontier_bookmark_id": fr_bm_id,
                "preemptive_action_kind": preempt_kind,
                "margin_continue": float(m_cont),
                "margin_threshold": float(m_thresh),
                "illegal_action_loops": 0,
                "audit_rejections": 0,
                "valid_refs": l_ctx["actionable_refs"] if not l_ctx["is_pixel"] else None,
                "visible_refs": l_ctx["visible_refs"] if not l_ctx["is_pixel"] else None,
                "allowed_capabilities": l_caps,
                "element_names_by_ref": l_ctx["elem_map"] if not l_ctx["is_pixel"] else None,
                "group_key": f"m13_logistics:{run_id}:{scenario_id}",
            },
        }
        log_row = _ensure_canonical_sample_id(log_row, img_shas)
        th_ok, hd_ok = _check_dpo_heading_and_think_parity(log_row)
        if (
            th_ok
            and hd_ok
            and audit_atomic_sample_m2_6(log_row, expect_dpo=True).get("ok")
            and check_tier_category_think_conflict(log_row).get("ok")
            and validate_stream_record_schema_exclusivity(log_row, "logistics_homeostatic_dpo.v1")[0]
        ):
            logistics_dpo_rows.append(log_row)
            stats["logistics_emitted:homeostatic_dpo"] += 1
        else:
            _reject("logistics", "dpo_gate_failed", cid)

    # ------------------------------------------------------------------
    # Write ALL 6 isolated JSONL channels & perform hardened DISK RE-READ audit (`P2-01`)
    # ------------------------------------------------------------------
    stream_files: list[tuple[str, Path, list[dict[str, Any]]]] = [
        ("epistemic_assisted_sft.v1", out_p / "epistemic_stream_a_assisted_sft.jsonl", stream_a_sft_rows),
        ("epistemic_assisted_dpo.v1", out_p / "epistemic_stream_a_assisted_dpo.jsonl", stream_a_dpo_rows),
        ("epistemic_detached_sft.v1", out_p / "epistemic_stream_b_detached_sft.jsonl", stream_b_detached_sft_rows),
        ("epistemic_detached_dpo.v1", out_p / "epistemic_stream_b_detached_dpo.jsonl", stream_b_detached_dpo_rows),
        ("epistemic_unassisted_reproduction_sft.v1", out_p / "epistemic_stream_c_reproduction_sft.jsonl", stream_c_repro_sft_rows),
        ("logistics_homeostatic_dpo.v1", out_p / "logistics_homeostatic_preemption_dpo.jsonl", logistics_dpo_rows),
    ]
    for _schema, fp, rows in stream_files:
        with fp.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    disk_ver = verify_exported_flywheel_dir_on_disk(
        out_dir=out_p,
        stream_specs=stream_files,
        detached_audit_context_by_sample_id=detached_audit_context_by_sample_id,
    )

    rejected_counts_by_reason = {k: v for k, v in stats.items() if "_rejected:" in k}

    return {
        "schemaVersion": "v4_7_epistemic_flywheel_export.v4",
        "run_id": run_id,
        "scenario_id": scenario_id,
        **disk_ver,
        "run_dual_zero_quality_ok": run_quality_ok,
        "run_dual_zero_quality_reasons": run_quality_reasons,
        "stream_a_sft_path": str(stream_files[0][1]),
        "stream_a_dpo_path": str(stream_files[1][1]),
        "stream_b_detached_path": str(stream_files[2][1]),
        "stream_b_detached_dpo_path": str(stream_files[3][1]),
        "stream_c_reproduction_sft_path": str(stream_files[4][1]),
        "logistics_homeostatic_dpo_path": str(stream_files[5][1]),
        "stream_a_sft_count": len(stream_a_sft_rows) if disk_ver["disk_reread_verified"] else 0,
        "stream_a_dpo_count": len(stream_a_dpo_rows) if disk_ver["disk_reread_verified"] else 0,
        "stream_b_detached_count": len(stream_b_detached_sft_rows) if disk_ver["disk_reread_verified"] else 0,
        "stream_b_detached_dpo_count": len(stream_b_detached_dpo_rows) if disk_ver["disk_reread_verified"] else 0,
        "stream_c_reproduction_sft_count": len(stream_c_repro_sft_rows) if disk_ver["disk_reread_verified"] else 0,
        "logistics_homeostatic_dpo_count": len(logistics_dpo_rows) if disk_ver["disk_reread_verified"] else 0,
        "rejected_counts_by_reason": rejected_counts_by_reason,
        "stats": dict(stats),
        "rejected_details": rejected_details,
    }


# ---------------------------------------------------------------------------
# Stream C: Unassisted Reproduction & Detachment Evaluator (`DetachmentRate`, `P1-07`)
# ---------------------------------------------------------------------------


def evaluate_detachment_reproduction(
    *,
    arm_d_events: Sequence[dict[str, Any]],
    arm_e_attempts: Sequence[dict[str, Any]],
    require_cross_episode_memory_isolated: bool = True,
    allowed_epistemic_capabilities: Sequence[str] = tuple(sorted(DEFAULT_ALLOWED_EPISTEMIC_CAPABILITIES)),
    arm_d_summaries_by_session: dict[Any, dict[str, Any]] | None = None,
    arm_e_summaries_by_trajectory: dict[str, dict[str, Any]] | None = None,
    arm_e_turns_by_trajectory: dict[str, Sequence[dict[str, Any]]] | None = None,
    arm_e_recovery_events_by_id: dict[str, dict[str, Any]] | dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] | None = None,
    arm_e_milestones_by_id: dict[str, dict[str, Any]] | dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] | None = None,
    arm_e_raw_milestone_records: Sequence[dict[str, Any]] | None = None,
    arm_e_raw_recovery_records: Sequence[dict[str, Any]] | None = None,
    arm_e_tainted_milestone_ids: set[str] | dict[tuple[str, str, str, str], set[str]] | None = None,
    arm_e_tainted_recovery_ids: set[str] | dict[tuple[str, str, str, str], set[str]] | None = None,
    arm_e_milestone_table_scopes: set[tuple[str, str, str, str]] | None = None,
    arm_e_milestone_malformed_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] | None = None,
    arm_e_recovery_table_scopes: set[tuple[str, str, str, str]] | None = None,
    arm_e_recovery_malformed_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] | None = None,
    recovery_events_by_ck: dict[tuple[str, str, str, str, str], dict[str, Any]] | None = None,
    milestones_by_ck: dict[tuple[str, str, str, str, str], dict[str, Any]] | None = None,
    tainted_recovery_cks: set[tuple[str, str, str, str, str]] | None = None,
    tainted_milestone_cks: set[tuple[str, str, str, str, str]] | None = None,
    run_id: Any = _OMITTED,
    scenario_id: Any = _OMITTED,
) -> dict[str, Any]:
    """Compare Arm D vs Arm E using the unified `_build_verified_arm_d_registry` and mandatory Arm E authoritative trajectories (`P0-02-A`, `P1-07`)."""
    ok_run_arg, norm_run_arg = _validate_optional_scope_arg(run_id)
    ok_sc_arg, norm_sc_arg = _validate_optional_scope_arg(scenario_id)
    if not ok_run_arg or not ok_sc_arg:
        bad_d = [{"eventId": "caller_scope", "reasons": ["invalid_caller_run_or_scenario_id"]}]
        return {
            "schemaVersion": "detached_reproduction.v4",
            "require_cross_episode_memory_isolated": bool(require_cross_episode_memory_isolated),
            "eligible_verified_arm_d_events": 0,
            "ineligible_arm_d_events": len(bad_d),
            "unassisted_reproduced_events": 0,
            "detachment_rate": None,
            "macro_avg_detachment_rate": None,
            "same_state_reproduction_rate": None,
            "cross_variant_or_game_transfer_rate": None,
            "by_game": {},
            "ineligible_arm_d_details": bad_d,
            "invalid_arm_e_details": [],
        }

    eligible_by_id, ineligible_reasons = _build_verified_arm_d_registry(
        arm_d_events,
        allowed_epistemic_capabilities=allowed_epistemic_capabilities,
        arm_d_summaries_by_session=arm_d_summaries_by_session,
        recovery_events_by_ck=recovery_events_by_ck,
        milestones_by_ck=milestones_by_ck,
        tainted_recovery_cks=tainted_recovery_cks,
        tainted_milestone_cks=tainted_milestone_cks,
        run_id=norm_run_arg,
        scenario_id=norm_sc_arg,
    )

    by_game_fp: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in eligible_by_id.values():
        if rec["semantic_fingerprint"]:
            by_game_fp[(rec["game_id"], rec["semantic_fingerprint"])].append(rec)

    invalid_arm_e_records: list[dict[str, Any]] = []
    for att_idx, att in enumerate(arm_e_attempts):
        if not isinstance(att, dict):
            continue
        # Resolve authoritative Arm E trajectory & summary BEFORE unindexed matching so `gameId` NEVER trusts candidate self-report (`P1-07`)!
        traj_id = _extract_strict_str_id(att, "trajectoryId")
        auth_e_sum: Any = (
            arm_e_summaries_by_trajectory.get(traj_id)
            if (traj_id and isinstance(arm_e_summaries_by_trajectory, dict) and traj_id in arm_e_summaries_by_trajectory)
            else None
        )
        auth_e_turns = (
            arm_e_turns_by_trajectory.get(traj_id)
            if (traj_id and isinstance(arm_e_turns_by_trajectory, dict) and traj_id in arm_e_turns_by_trajectory)
            else ([] if isinstance(arm_e_turns_by_trajectory, dict) else None)
        )
        explicit_id = _extract_strict_str_id(att, "eventId", "incidentId")
        rec: dict[str, Any] | None = None
        if explicit_id:
            rec = eligible_by_id.get(explicit_id)
            if rec is None:
                invalid_arm_e_records.append({"eventId": explicit_id, "reasons": ["explicit_event_id_not_in_eligible_denominator"]})
                continue
        else:
            # Derive `a_gid` strictly from the resolved authoritative Arm E turn (ZERO fallback to candidate `att["gameId"]`, `P1-07`)!
            a_gid = ""
            if isinstance(auth_e_turns, Sequence) and not isinstance(auth_e_turns, (str, bytes)):
                if "stepIndex" in att:
                    t_step_lookup = att["stepIndex"]
                elif isinstance(att.get("turn"), dict):
                    t_step_lookup = att["turn"].get("stepIndex")
                else:
                    t_step_lookup = None
                if _is_valid_safe_step_index(t_step_lookup):
                    step_hits = [
                        et
                        for et in auth_e_turns
                        if isinstance(et, dict) and _is_valid_safe_step_index(et.get("stepIndex")) and int(et["stepIndex"]) == int(t_step_lookup)
                    ]
                    if len(step_hits) == 1:
                        a_gid = _extract_strict_str_id(step_hits[0], "gameId")
            a_fp = _strict_str_or_empty(att.get("semanticFingerprint"))
            matches = by_game_fp.get((a_gid, a_fp), []) if a_gid else []
            if len(matches) == 1:
                rec = matches[0]
            else:
                invalid_arm_e_records.append(
                    {"eventId": f"unindexed_{att_idx}", "reasons": [f"ambiguous_or_missing_fingerprint_match:{len(matches)}"]}
                )
                continue

        ok_e, att_errors, e_info = _verify_arm_e_independent_reproduction(
            att,
            arm_d_record=rec,
            authoritative_summary=auth_e_sum,
            require_cross_episode_memory_isolated=require_cross_episode_memory_isolated,
            arm_e_turns=auth_e_turns,
            arm_e_recovery_events_by_id=arm_e_recovery_events_by_id,
            arm_e_milestones_by_id=arm_e_milestones_by_id,
            arm_e_raw_milestone_records=arm_e_raw_milestone_records,
            arm_e_raw_recovery_records=arm_e_raw_recovery_records,
            arm_e_tainted_milestone_ids=arm_e_tainted_milestone_ids,
            arm_e_tainted_recovery_ids=arm_e_tainted_recovery_ids,
            arm_e_milestone_table_scopes=arm_e_milestone_table_scopes,
            arm_e_milestone_malformed_patterns=arm_e_milestone_malformed_patterns,
            arm_e_recovery_table_scopes=arm_e_recovery_table_scopes,
            arm_e_recovery_malformed_patterns=arm_e_recovery_malformed_patterns,
            run_id=norm_run_arg,
            scenario_id=norm_sc_arg,
            source_label=f"arm_e:{rec['event_id']}",
        )
        if not ok_e or not isinstance(e_info, dict):
            rec["invalid_arm_e_attempts"] += 1
            invalid_arm_e_records.append({"eventId": rec["event_id"], "reasons": att_errors})
            continue

        rec["reproduced_unassisted"] = True
        scope = e_info["transfer_scope"]
        if scope not in rec["transfer_scopes_reproduced"]:
            rec["transfer_scopes_reproduced"].append(scope)

    total_eligible = len(eligible_by_id)
    total_reproduced = sum(1 for r in eligible_by_id.values() if r["reproduced_unassisted"])

    by_game_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in eligible_by_id.values():
        by_game_buckets[r["game_id"]].append(r)

    by_game: dict[str, dict[str, Any]] = {}
    game_rates: list[float] = []
    for gid in sorted(by_game_buckets.keys()):
        items = by_game_buckets[gid]
        g_elig = len(items)
        g_rep = sum(1 for x in items if x["reproduced_unassisted"])
        g_rate = _safe_rate(g_rep, g_elig)
        by_game[gid] = {
            "eligible_verified_events": g_elig,
            "unassisted_reproduced_events": g_rep,
            "detachment_rate": g_rate,
        }
        if g_rate is not None:
            game_rates.append(g_rate)

    same_state_rep = sum(1 for r in eligible_by_id.values() if "same_state" in r["transfer_scopes_reproduced"])
    transfer_rep = sum(
        1
        for r in eligible_by_id.values()
        if any(sc in ("cross_variant", "cross_version", "cross_game") for sc in r["transfer_scopes_reproduced"])
    )

    return {
        "schemaVersion": "detached_reproduction.v4",
        "require_cross_episode_memory_isolated": bool(require_cross_episode_memory_isolated),
        "eligible_verified_arm_d_events": total_eligible,
        "ineligible_arm_d_events": len(ineligible_reasons),
        "unassisted_reproduced_events": total_reproduced,
        "detachment_rate": _safe_rate(total_reproduced, total_eligible),
        "macro_avg_detachment_rate": round(sum(game_rates) / len(game_rates), 4) if game_rates else None,
        "same_state_reproduction_rate": _safe_rate(same_state_rep, total_eligible),
        "cross_variant_or_game_transfer_rate": _safe_rate(transfer_rep, total_eligible),
        "by_game": by_game,
        "ineligible_arm_d_details": ineligible_reasons,
        "invalid_arm_e_details": invalid_arm_e_records,
    }


# ---------------------------------------------------------------------------
# Component 2: Continuous Autonomous Campaign `Clear@B` & Section 5.3 Evaluator
#              (`P1-04`, `P1-05`, `P1-06`)
# ---------------------------------------------------------------------------


def _extract_step_action_units(step: dict[str, Any]) -> int:
    """Pure-metadata allowlist billing (`P1-05`): `actionUnits == 0` allowed ONLY if `isMetadataOnly is True` AND `set(step.keys()) <= PURE_METADATA_STEP_KEYS`!"""
    micro = step.get("microActions")
    if "microActions" in step and micro is not None and not isinstance(micro, list):
        raise ValueError(f"step microActions must be list when provided, got {type(micro).__name__}")
    receipts = step.get("dispatchReceipts")
    if "dispatchReceipts" in step and receipts is not None and not isinstance(receipts, list):
        raise ValueError(f"step dispatchReceipts must be list when provided, got {type(receipts).__name__}")

    micro_len = len(micro) if isinstance(micro, list) else 0
    receipt_len = len(receipts) if isinstance(receipts, list) else 0
    single_receipt = 1 if (isinstance(step.get("dispatchReceipt"), dict) or _has_dispatch_receipt_id_claim(step)) else 0
    authoritative_exec_count = max(micro_len, receipt_len, single_receipt)

    is_pure_metadata_only = (
        step.get("isMetadataOnly") is True and set(step.keys()).issubset(PURE_METADATA_STEP_KEYS)
    )

    raw_units = step.get("actionUnits")
    if raw_units is not None:
        if not _is_valid_safe_step_index(raw_units):
            raise ValueError(f"step actionUnits must be exact int >= 0, got {_safe_diag_repr(raw_units)}")
        if authoritative_exec_count > 0 and raw_units < authoritative_exec_count:
            raise ValueError(
                f"Under-billed macro step: actionUnits={_safe_diag_repr(raw_units)} < executed microActions/receipts={authoritative_exec_count}"
            )
        if raw_units == 0 and not is_pure_metadata_only:
            raise ValueError("Zero actionUnits billing disallowed unless step contains strictly pure metadata keys.")
        return raw_units

    return authoritative_exec_count if authoritative_exec_count > 0 else 1


def _audit_autonomous_campaign_input_purity(campaign: dict[str, Any]) -> list[str]:
    """Audit M13 Section 5.1 protocol: rejects pre-filled or non-list malformed `initialSubgoals`/`initialSkills` EVEN when value is `None` (`P1-04`)."""
    violations: list[str] = []
    policy = campaign.get("runPolicy") if isinstance(campaign.get("runPolicy"), dict) else {}
    raw_know = policy.get("knowledge")
    know_str = raw_know.strip().lower() if isinstance(raw_know, str) else ("none" if raw_know is None else "__invalid__")
    if know_str != "none":
        violations.append(f"non_zero_static_knowledge:{_safe_diag_repr(raw_know)}")
    raw_esc = policy.get("humanEscalation")
    esc_str = raw_esc.strip().lower() if isinstance(raw_esc, str) else ("off" if raw_esc is None else "__invalid__")
    if esc_str != "off":
        violations.append(f"human_escalation_enabled:{_safe_diag_repr(raw_esc)}")
    for container in (campaign, policy):
        if "initialSubgoals" in container:
            init_sub = container["initialSubgoals"]
            if not isinstance(init_sub, list) or len(init_sub) > 0:
                if "prefilled_or_malformed_initial_subgoals" not in violations:
                    violations.append("prefilled_or_malformed_initial_subgoals")
        if "initialSkills" in container:
            init_sk = container["initialSkills"]
            if not isinstance(init_sk, list) or len(init_sk) > 0:
                if "prefilled_or_malformed_initial_skills" not in violations:
                    violations.append("prefilled_or_malformed_initial_skills")
    return violations


def _merge_multi_session_campaigns(campaigns: Sequence[dict[str, Any]]) -> list[tuple[dict[str, Any], list[str]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for idx, c in enumerate(campaigns):
        if not isinstance(c, dict):
            continue
        cid = _strict_str_or_empty(c.get("campaignId")) or f"campaign_{idx + 1}"
        if cid not in grouped:
            grouped[cid] = []
            order.append(cid)
        grouped[cid].append(c)

    merged_list: list[tuple[dict[str, Any], list[str]]] = []
    for cid in order:
        sessions = grouped[cid]
        if len(sessions) == 1:
            merged_list.append((sessions[0], _audit_autonomous_campaign_input_purity(sessions[0])))
            continue

        seen_sidx: set[int] = set()
        for s in sessions:
            si = s.get("sessionIndex")
            if not _is_valid_safe_step_index(si):
                raise ValueError(f"Multi-session campaign {cid!r} missing valid exact integer sessionIndex: {_safe_diag_repr(si)}")
            if si in seen_sidx:
                raise ValueError(f"Multi-session campaign {cid!r} has duplicate sessionIndex={_safe_diag_repr(si)}")
            seen_sidx.add(si)

        sessions_sorted = sorted(sessions, key=lambda s: int(s["sessionIndex"]))
        base = dict(sessions_sorted[0])
        all_steps: list[dict[str, Any]] = []
        all_service_events: list[dict[str, Any]] = []
        all_depletions: list[dict[str, Any]] = []
        all_roundtrips: list[dict[str, Any]] = []
        all_tombstones: list[dict[str, Any]] = []
        all_dead_ends: list[dict[str, Any]] = []
        all_defeats: list[dict[str, Any]] = []
        all_purchases: list[dict[str, Any]] = []
        all_epistemic: list[dict[str, Any]] = []
        merged_purity_violations: list[str] = []
        for s in sessions_sorted:
            for v in _audit_autonomous_campaign_input_purity(s):
                if v not in merged_purity_violations:
                    merged_purity_violations.append(v)
            all_steps.extend(list(s.get("steps") or ()))
            all_service_events.extend(list(s.get("serviceEvents") or ()))
            all_depletions.extend(list(s.get("depletionEvents") or ()))
            all_roundtrips.extend(list(s.get("logisticsRoundtrips") or ()))
            all_tombstones.extend(list(s.get("tombstoneEvents") or ()))
            all_dead_ends.extend(list(s.get("deadEndEvents") or ()))
            all_defeats.extend(list(s.get("defeatEvents") or ()))
            all_purchases.extend(list(s.get("criticalPurchaseEvents") or ()))
            all_epistemic.extend(list(s.get("epistemicEvents") or ()))
        base["steps"] = all_steps
        base["serviceEvents"] = all_service_events
        base["depletionEvents"] = all_depletions
        base["logisticsRoundtrips"] = all_roundtrips
        base["tombstoneEvents"] = all_tombstones
        base["deadEndEvents"] = all_dead_ends
        base["defeatEvents"] = all_defeats
        base["criticalPurchaseEvents"] = all_purchases
        base["epistemicEvents"] = all_epistemic
        merged_list.append((base, merged_purity_violations))
    return merged_list


def evaluate_autonomous_campaign(
    campaigns: Sequence[dict[str, Any]],
    *,
    budgets: Sequence[int] = (2000, 5000, 10000),
) -> dict[str, Any]:
    """Evaluate continuous autonomous campaigns on `Clear@B`, survival curve, and M13 Section 5.3 diagnostics (`P1-04`, `P1-05`, `P1-06`)."""
    budget_list: list[int] = []
    for b in budgets:
        if not _is_valid_safe_step_index(b):
            raise ValueError(f"Budget B must be exact int in 0..{_MAX_EXACT_SAFE_INT}, got {_safe_diag_repr(b)}")
        if b not in budget_list:
            budget_list.append(b)
    budget_list.sort()

    merged_campaigns = _merge_multi_session_campaigns(campaigns)

    per_campaign: list[dict[str, Any]] = []
    by_game_campaigns: dict[str, list[dict[str, Any]]] = defaultdict(list)

    total_false_clear_campaigns = 0
    total_false_clear_events = 0
    total_clear_claim_events = 0
    total_terminal_conflicts = 0

    svc_completed_total = 0
    svc_to_progress_total = 0
    depletions_total = 0
    depletions_preventable = 0
    logistics_roundtrips_total = 0
    logistics_oscillations_total = 0

    milestones_verified_total = 0
    milestones_regressed_total = 0
    tombstone_reencounters_total = 0
    duplicate_resolved_total = 0
    dead_ends_total = 0
    unjustified_dead_ends_total = 0
    recoverable_defeats_total = 0
    post_defeat_recoveries_total = 0
    critical_purchase_attempts_total = 0
    critical_purchase_failures_total = 0

    escalations_total = 0
    escalations_justified = 0
    escalations_verified_rescue = 0

    total_cost_usd_all = 0.0
    total_action_units_all = 0
    total_wall_clock_ms_all = 0.0

    for idx, (camp, input_audit_violations) in enumerate(merged_campaigns):
        camp_id = _strict_str_or_empty(camp.get("campaignId")) or f"campaign_{idx + 1}"
        game_id = _strict_str_or_empty(camp.get("gameId")) or "unknown_game"
        steps = list(camp.get("steps") or ())

        cum_budget = 0
        camp_wall_ms = 0.0
        camp_cost_usd = 0.0
        first_verified_clear_budget: int | None = None
        camp_false_clear_events = 0
        camp_clear_claims = 0
        camp_terminal_conflicts = 0
        camp_service_conflicts = 0
        camp_unreconciled_top_services = 0
        camp_milestone_count_conflicts = 0
        rollback_count = 0

        # Real `stepIndex` chronology & 3-stage `serviceEventId` attribution ledger (`P1-06`)
        service_ledger: dict[str, dict[str, Any]] = {}
        active_service_id: str | None = None
        seen_milestone_ids: set[str] = set()
        best_frontier_rank: float = 0.0
        awaiting_post_defeat_progress = False
        last_step_index: int | None = None

        camp_depletions = 0
        camp_preventable_depletions = 0
        camp_roundtrips = 0
        camp_oscillations = 0
        camp_milestones_verified = 0
        camp_milestones_regressed = 0
        camp_tomb_reenc = 0
        camp_dup_resolved = 0
        camp_dead_ends = 0
        camp_unjustified_dead_ends = 0
        camp_defeats = 0
        camp_post_defeat_rec = 0
        camp_crit_buy_att = 0
        camp_crit_buy_fail = 0
        camp_esc_total = 0
        camp_esc_just = 0
        camp_esc_rescue = 0

        for s_pos, st in enumerate(steps):
            if not isinstance(st, dict):
                continue
            units = _extract_step_action_units(st)
            cum_budget += units

            is_rollback = st.get("restoredFromStep") is not None or (st.get("isRollback") is True)
            if "stepIndex" not in st or not _is_valid_safe_step_index(st.get("stepIndex")):
                raise ValueError(f"Campaign {camp_id!r} missing mandatory exact integer stepIndex>=0 at pos={s_pos}: {_safe_diag_repr(st.get('stepIndex'))}")
            raw_s_idx = int(st["stepIndex"])
            if last_step_index is not None and not is_rollback and raw_s_idx <= last_step_index:
                raise ValueError(
                    f"Campaign {camp_id!r} non-monotonic stepIndex {_safe_diag_repr(raw_s_idx)} <= previous {_safe_diag_repr(last_step_index)} without rollback"
                )
            cur_step_num = raw_s_idx
            last_step_index = cur_step_num

            for metric_k in ("wallClockMs", "latencyMs", "inferenceCostUsd", "toolCostUsd", "epistemicCostUsd"):
                if metric_k in st and st[metric_k] is not None and not _is_finite_number(st[metric_k]):
                    raise ValueError(f"Campaign {camp_id!r} non-finite {metric_k}: {_safe_diag_repr(st[metric_k])}")
            camp_wall_ms += float(st.get("wallClockMs") or st.get("latencyMs") or 0.0)
            camp_cost_usd += (
                float(st.get("inferenceCostUsd") or 0.0)
                + float(st.get("toolCostUsd") or 0.0)
                + float(st.get("epistemicCostUsd") or 0.0)
            )

            # P1-04: Strict Clear outcome allowlist (`outcome` omitted/`None` OR `"clear_verified"` ONLY; `outcome=""` -> conflict!)
            has_tc = "terminalClass" in st and st.get("terminalClass") is not None
            tc = st.get("terminalClass").strip().lower() if isinstance(st.get("terminalClass"), str) else ""
            has_oc = "outcome" in st and st.get("outcome") is not None
            oc_is_str = isinstance(st.get("outcome"), str)
            oc = st.get("outcome").strip().lower() if oc_is_str else "__non_string__"
            indep_verified = st.get("independentWorldClearVerified") is True
            raw_gs = st.get("goalStatus")
            goal_status = raw_gs.strip().lower() if isinstance(raw_gs, str) else ""

            terminal_conflict = False
            if has_tc and has_oc:
                if tc == "clear_verified" and (not oc_is_str or oc not in CLEAR_COMPATIBLE_OUTCOMES):
                    terminal_conflict = True
                elif tc != "clear_verified" and oc_is_str and oc in CLEAR_COMPATIBLE_OUTCOMES:
                    terminal_conflict = True
                elif tc in FAILURE_OR_DEFEAT_OUTCOMES and oc in ("clear_verified", "win", "victory"):
                    terminal_conflict = True

            if terminal_conflict:
                camp_terminal_conflicts += 1
                camp_clear_claims += 1
                camp_false_clear_events += 1
            elif has_tc and isinstance(st.get("terminalClass"), str) and tc == "clear_verified" and indep_verified:
                camp_clear_claims += 1
                if first_verified_clear_budget is None:
                    first_verified_clear_budget = cum_budget
            elif (
                tc in ("completed_provisional", "clear_candidate")
                or oc in ("completed_provisional", "clear_candidate")
                or (tc == "clear_verified" and not indep_verified)
                or (not has_tc and oc in CLEAR_COMPATIBLE_OUTCOMES)
                or (goal_status == "achieved" and not (has_tc and tc == "clear_verified" and indep_verified))
            ):
                camp_clear_claims += 1
                camp_false_clear_events += 1

            # P1-06 Ordering Rule 1: Process rollback & defeat/wipeout FIRST!
            effective_fail_state = (tc in FAILURE_OR_DEFEAT_OUTCOMES) or (oc in FAILURE_OR_DEFEAT_OUTCOMES)
            if is_rollback:
                rollback_count += 1
                if active_service_id is not None and active_service_id in service_ledger:
                    service_ledger[active_service_id]["invalidated"] = True
                    active_service_id = None

            if effective_fail_state:
                camp_defeats += 1
                if active_service_id is not None and active_service_id in service_ledger:
                    service_ledger[active_service_id]["invalidated"] = True
                    active_service_id = None
                if "recoveredWithVerifiedProgress" in st:
                    if st.get("recoveredWithVerifiedProgress") is True:
                        camp_post_defeat_rec += 1
                else:
                    awaiting_post_defeat_progress = True

            # P1-06 Ordering Rule 2: Stage 1 (Service Completed) requires explicit `serviceEffectVerified is True` & non-fail/non-rollback!
            if (
                not is_rollback
                and not effective_fail_state
                and st.get("serviceCompleted") is True
                and st.get("serviceEffectVerified") is True
            ):
                sv_id = _strict_str_or_empty(st.get("serviceEventId")) or f"step_svc_{cur_step_num}"
                has_explicit_susp = "suspendedFrontierRank" in st and st["suspendedFrontierRank"] is not None
                susp_rank = st.get("suspendedFrontierRank")
                invalid_explicit_susp = has_explicit_susp and not _is_finite_number(susp_rank)
                sf_val = float(susp_rank) if _is_finite_number(susp_rank) else best_frontier_rank
                if sv_id in service_ledger:
                    camp_service_conflicts += 1
                    service_ledger[sv_id]["invalidated"] = True
                    service_ledger[sv_id]["credited"] = False
                    if active_service_id == sv_id:
                        active_service_id = None
                else:
                    service_ledger[sv_id] = {
                        "service_event_id": sv_id,
                        "completed_step_index": cur_step_num,
                        "frontier_crossed_step_index": None,
                        "suspended_frontier_rank": sf_val,
                        "peak_post_return_rank": None,
                        "frontier_crossed": False,
                        "new_milestone_verified": False,
                        "milestone_id": None,
                        "invalidated": invalid_explicit_susp,
                        "credited": False,
                    }
                    active_service_id = None if invalid_explicit_susp else sv_id

            # Record new verified campaign milestones (STRICT non-empty `str` verified milestone ID ONLY — rejects `True` & ZERO virtual R3+ synthesis, `P1-06`!)
            new_ms_earned_this_step = False
            earned_ms_key_this_step: str | None = None
            if not is_rollback and not effective_fail_state:
                ms_id = _extract_strict_str_id(st, "verifiedMilestoneId", "milestoneTombstoneId")
                ms_strict_ok = (
                    bool(ms_id)
                    and st.get("milestoneVerified") is True
                    and st.get("weakEscapePredicateOnly") is False
                )
                if ms_strict_ok:
                    if ms_id not in seen_milestone_ids:
                        seen_milestone_ids.add(ms_id)
                        camp_milestones_verified += 1
                        new_ms_earned_this_step = True
                        earned_ms_key_this_step = ms_id

            if st.get("milestoneRegressed") is True:
                camp_milestones_regressed += 1

            # P1-06 Ordering Rule 3: Real `stepIndex` chronology, monotonic post-crossing rank (`10 -> 12 -> 11` invalidated!), & explicit valid rank even when `suspendedFrontierRank == 0`!
            if not is_rollback and not effective_fail_state:
                f_rank_raw = st.get("frontierProgressRank")
                has_valid_rank = _is_finite_number(f_rank_raw)
                f_rank = float(f_rank_raw) if has_valid_rank else None
                if f_rank is not None and f_rank > best_frontier_rank:
                    best_frontier_rank = f_rank

                if active_service_id is not None and active_service_id in service_ledger:
                    srec = service_ledger[active_service_id]
                    # If frontier rank regresses below EITHER `suspended_frontier_rank` OR `peak_post_return_rank` AFTER crossing (e.g. `10 -> 12 -> 11` or `10 -> 12 -> 5`), invalidate immediately!
                    if (
                        not srec["invalidated"]
                        and srec["frontier_crossed"]
                        and f_rank is not None
                        and (
                            f_rank < srec["suspended_frontier_rank"]
                            or (srec["peak_post_return_rank"] is not None and f_rank < srec["peak_post_return_rank"])
                        )
                    ):
                        srec["invalidated"] = True
                        srec["frontier_crossed"] = False
                        active_service_id = None
                    elif not srec["invalidated"] and cur_step_num > srec["completed_step_index"]:
                        if srec["frontier_crossed"] and f_rank is not None:
                            if srec["peak_post_return_rank"] is None or f_rank > srec["peak_post_return_rank"]:
                                srec["peak_post_return_rank"] = f_rank
                        rank_beats_frontier = f_rank is not None and f_rank > srec["suspended_frontier_rank"]
                        flag_return = st.get("returnedToSuspendedFrontier") is True
                        # Require explicit valid finite `f_rank >= suspended_frontier_rank` EVEN when `suspended_frontier_rank == 0` (`P1-06`)!
                        flag_return_consistent = flag_return and (
                            f_rank is not None and f_rank >= srec["suspended_frontier_rank"]
                        )
                        if rank_beats_frontier or flag_return_consistent:
                            if not srec["frontier_crossed"]:
                                srec["frontier_crossed"] = True
                                srec["frontier_crossed_step_index"] = cur_step_num
                                srec["peak_post_return_rank"] = f_rank
                            elif f_rank is not None and (
                                srec["peak_post_return_rank"] is None or f_rank > srec["peak_post_return_rank"]
                            ):
                                srec["peak_post_return_rank"] = f_rank

                        # Re-verify explicit valid finite non-regressing frontier rank at the actual milestone credit step (`P1-06`)!
                        credit_rank_ok = (
                            f_rank is not None
                            and f_rank >= srec["suspended_frontier_rank"]
                            and srec["peak_post_return_rank"] is not None
                            and f_rank >= srec["peak_post_return_rank"]
                        )
                        if (
                            srec["frontier_crossed"]
                            and srec["frontier_crossed_step_index"] is not None
                            and cur_step_num >= srec["frontier_crossed_step_index"]
                            and credit_rank_ok
                            and new_ms_earned_this_step
                            and not srec["invalidated"]
                        ):
                            srec["new_milestone_verified"] = True
                            srec["milestone_id"] = earned_ms_key_this_step
                            srec["credited"] = True
                            active_service_id = None

                if (st.get("verifiedProgress") is True or new_ms_earned_this_step) and awaiting_post_defeat_progress:
                    camp_post_defeat_rec += 1
                    awaiting_post_defeat_progress = False

            if st.get("resourceDepleted") is True:
                camp_depletions += 1
                if st.get("reachableServiceAvailable") is True or st.get("usableStockAvailable") is True:
                    camp_preventable_depletions += 1

            if st.get("logisticsRoundtripCompleted") is True:
                camp_roundtrips += 1
                if st.get("zeroNetProgressGain") is True or st.get("logisticsCycleInfeasible") is True:
                    camp_oscillations += 1

            if st.get("tombstonedReencounter") is True:
                camp_tomb_reenc += 1
                if st.get("duplicateResolvedInteraction") is True:
                    camp_dup_resolved += 1

            if st.get("deadEndMarked") is True:
                camp_dead_ends += 1
                if st.get("deadEndJustified") is False or st.get("lacksFalsificationEvidence") is True:
                    camp_unjustified_dead_ends += 1

            if st.get("criticalPurchaseAttempted") is True:
                camp_crit_buy_att += 1
                if st.get("criticalPurchaseFailed") is True:
                    camp_crit_buy_fail += 1

            if st.get("epistemicEscalation") is True:
                camp_esc_total += 1
                if st.get("escalationJustified") is True:
                    camp_esc_just += 1
                if st.get("verifiedRescue") is True:
                    camp_esc_rescue += 1

        # P1-06: Top-level `serviceEvents` RECONCILE ONLY; orphan events NEVER enter `service_ledger` (neither numerator NOR denominator!)
        for ev_idx, ev in enumerate(camp.get("serviceEvents") or ()):
            if not isinstance(ev, dict):
                continue
            sv_id = _strict_str_or_empty(ev.get("serviceEventId")) or f"top_svc_{ev_idx}"
            ms_id = _extract_strict_str_id(ev, "verifiedMilestoneId", "milestoneTombstoneId")
            crossed = ev.get("returnedToSuspendedFrontier") is True or ev.get("crossedOriginalFrontier") is True
            invalidated = ev.get("invalidatedByFailureOrRollback") is True
            if sv_id in service_ledger:
                existing = service_ledger[sv_id]
                top_wants_credit = bool(
                    ev.get("completed") is True
                    and ev.get("serviceEffectVerified") is True
                    and crossed
                    and bool(ms_id)
                    and ev.get("milestoneVerified") is True
                    and not invalidated
                )
                if (
                    ev.get("completed") is False
                    or invalidated
                    or (top_wants_credit != existing["credited"])
                    or (ms_id and existing.get("milestone_id") and ms_id != existing.get("milestone_id"))
                ):
                    camp_service_conflicts += 1
                    existing["invalidated"] = True
                    existing["credited"] = False
            else:
                # Orphan top-level service event: log anomaly ONLY, DO NOT inflate `service_ledger` denominator or numerator!
                camp_unreconciled_top_services += 1
                camp_service_conflicts += 1

        camp_svc_completed = len(service_ledger)
        camp_svc_to_progress = sum(1 for r in service_ledger.values() if r["credited"])

        for ev in camp.get("depletionEvents") or ():
            if not isinstance(ev, dict):
                continue
            camp_depletions += 1
            if ev.get("reachableServiceAvailable") is True or ev.get("usableStockAvailable") is True:
                camp_preventable_depletions += 1
        for ev in camp.get("logisticsRoundtrips") or ():
            if not isinstance(ev, dict):
                continue
            camp_roundtrips += 1
            if ev.get("zeroNetProgressGain") is True or ev.get("logisticsCycleInfeasible") is True:
                camp_oscillations += 1
        for ev in camp.get("tombstoneEvents") or ():
            if not isinstance(ev, dict):
                continue
            camp_tomb_reenc += 1
            if ev.get("duplicateResolvedInteraction") is True:
                camp_dup_resolved += 1
        for ev in camp.get("deadEndEvents") or ():
            if not isinstance(ev, dict):
                continue
            camp_dead_ends += 1
            if ev.get("justified") is False or ev.get("lacksFalsificationEvidence") is True:
                camp_unjustified_dead_ends += 1
        for ev in camp.get("defeatEvents") or ():
            if not isinstance(ev, dict):
                continue
            camp_defeats += 1
            if ev.get("recoveredWithVerifiedProgress") is True:
                camp_post_defeat_rec += 1
        for ev in camp.get("criticalPurchaseEvents") or ():
            if not isinstance(ev, dict):
                continue
            camp_crit_buy_att += 1
            if ev.get("failed") is True:
                camp_crit_buy_fail += 1
        for ev in camp.get("epistemicEvents") or ():
            if not isinstance(ev, dict):
                continue
            camp_esc_total += 1
            if ev.get("justified") is True:
                camp_esc_just += 1
            if ev.get("verifiedRescue") is True:
                camp_esc_rescue += 1
        # P1-06: Top-level `verifiedMilestonesCount` / `regressedMilestonesCount` RECONCILE ONLY (NEVER inflate entity-backed counts!)
        if "verifiedMilestonesCount" in camp and camp["verifiedMilestonesCount"] is not None:
            if not _is_exact_int(camp["verifiedMilestonesCount"]) or int(camp["verifiedMilestonesCount"]) != camp_milestones_verified:
                camp_milestone_count_conflicts += 1
        if "regressedMilestonesCount" in camp and camp["regressedMilestonesCount"] is not None:
            if not _is_exact_int(camp["regressedMilestonesCount"]) or int(camp["regressedMilestonesCount"]) != camp_milestones_regressed:
                camp_milestone_count_conflicts += 1

        autonomous_verified_clear_budget = first_verified_clear_budget if len(input_audit_violations) == 0 else None
        camp_false_clear_flag = (autonomous_verified_clear_budget is None) and (camp_false_clear_events > 0)
        if camp_false_clear_flag:
            total_false_clear_campaigns += 1
        total_false_clear_events += camp_false_clear_events
        total_clear_claim_events += camp_clear_claims
        total_terminal_conflicts += camp_terminal_conflicts

        svc_completed_total += camp_svc_completed
        svc_to_progress_total += camp_svc_to_progress
        depletions_total += camp_depletions
        depletions_preventable += camp_preventable_depletions
        logistics_roundtrips_total += camp_roundtrips
        logistics_oscillations_total += camp_oscillations
        milestones_verified_total += camp_milestones_verified
        milestones_regressed_total += camp_milestones_regressed
        tombstone_reencounters_total += camp_tomb_reenc
        duplicate_resolved_total += camp_dup_resolved
        dead_ends_total += camp_dead_ends
        unjustified_dead_ends_total += camp_unjustified_dead_ends
        recoverable_defeats_total += camp_defeats
        post_defeat_recoveries_total += camp_post_defeat_rec
        critical_purchase_attempts_total += camp_crit_buy_att
        critical_purchase_failures_total += camp_crit_buy_fail
        escalations_total += camp_esc_total
        escalations_justified += camp_esc_just
        escalations_verified_rescue += camp_esc_rescue

        total_cost_usd_all += camp_cost_usd
        total_action_units_all += cum_budget
        total_wall_clock_ms_all += camp_wall_ms

        clear_at_map = {
            f"Clear@{b}": (autonomous_verified_clear_budget is not None and autonomous_verified_clear_budget <= b)
            for b in budget_list
        }
        rec = {
            "campaign_id": camp_id,
            "game_id": game_id,
            "input_purity_ok": len(input_audit_violations) == 0,
            "input_purity_violations": input_audit_violations,
            "total_action_units": cum_budget,
            "rollback_count": rollback_count,
            "verified_clear": autonomous_verified_clear_budget is not None,
            "first_verified_clear_budget": autonomous_verified_clear_budget,
            "raw_clear_budget_before_purity_gate": first_verified_clear_budget,
            "false_clear_flagged": camp_false_clear_flag,
            "false_clear_events": camp_false_clear_events,
            "terminal_field_conflicts": camp_terminal_conflicts,
            "service_event_conflicts": camp_service_conflicts,
            "unreconciled_top_level_service_events": camp_unreconciled_top_services,
            "milestone_count_conflicts": camp_milestone_count_conflicts,
            "clear_at": clear_at_map,
            "wall_clock_ms": round(camp_wall_ms, 1),
            "total_cost_usd": round(camp_cost_usd, 6),
            "service_to_progress_rate": _safe_rate(camp_svc_to_progress, camp_svc_completed),
        }
        per_campaign.append(rec)
        by_game_campaigns[game_id].append(rec)

    n_campaigns = len(per_campaign)
    verified_clears_total = sum(1 for c in per_campaign if c["verified_clear"])

    clear_at_rates: dict[str, float | None] = {}
    for b in budget_list:
        cleared_b = sum(
            1
            for c in per_campaign
            if c["first_verified_clear_budget"] is not None and c["first_verified_clear_budget"] <= b
        )
        clear_at_rates[f"Clear@{b}"] = _safe_rate(cleared_b, n_campaigns)

    curve_points_set = set(budget_list)
    for c in per_campaign:
        if c["first_verified_clear_budget"] is not None:
            curve_points_set.add(int(c["first_verified_clear_budget"]))
    survival_curve: list[dict[str, Any]] = []
    for b in sorted(curve_points_set):
        cleared_b = sum(
            1
            for c in per_campaign
            if c["first_verified_clear_budget"] is not None and c["first_verified_clear_budget"] <= b
        )
        survival_curve.append(
            {
                "budget": b,
                "cleared_campaigns": cleared_b,
                "total_campaigns": n_campaigns,
                "cumulative_clear_rate": _safe_rate(cleared_b, n_campaigns),
            }
        )

    by_game: dict[str, dict[str, Any]] = {}
    macro_clear_accum: dict[str, list[float]] = defaultdict(list)
    for gid in sorted(by_game_campaigns.keys()):
        g_list = by_game_campaigns[gid]
        g_n = len(g_list)
        g_clear_at: dict[str, float | None] = {}
        for b in budget_list:
            g_cleared = sum(
                1
                for c in g_list
                if c["first_verified_clear_budget"] is not None and c["first_verified_clear_budget"] <= b
            )
            r = _safe_rate(g_cleared, g_n)
            g_clear_at[f"Clear@{b}"] = r
            if r is not None:
                macro_clear_accum[f"Clear@{b}"].append(r)
        by_game[gid] = {
            "campaigns": g_n,
            "verified_clears": sum(1 for c in g_list if c["verified_clear"]),
            "verified_clear_rate": _safe_rate(sum(1 for c in g_list if c["verified_clear"]), g_n),
            "false_clear_rate": _safe_rate(sum(1 for c in g_list if c["false_clear_flagged"]), g_n),
            "clear_at": g_clear_at,
        }

    macro_avg_clear_at = {
        k: (round(sum(vals) / len(vals), 4) if vals else None)
        for k, vals in macro_clear_accum.items()
    }

    return {
        "schemaVersion": "v4_7_autonomous_campaign_eval.v4",
        "total_campaigns": n_campaigns,
        "valid_autonomous_campaigns": sum(1 for c in per_campaign if c["input_purity_ok"]),
        "input_purity_violations_count": sum(1 for c in per_campaign if not c["input_purity_ok"]),
        "verified_clears": verified_clears_total,
        "verified_clear_rate": _safe_rate(verified_clears_total, n_campaigns),
        "false_clear_campaigns": total_false_clear_campaigns,
        "false_clear_rate": _safe_rate(total_false_clear_campaigns, n_campaigns),
        "false_clear_event_rate": _safe_rate(total_false_clear_events, total_clear_claim_events),
        "terminal_field_conflicts": total_terminal_conflicts,
        "clear_at": clear_at_rates,
        "macro_avg_clear_at": macro_avg_clear_at,
        "survival_curve": survival_curve,
        "diagnostics": {
            "logistics": {
                "service_completed_events": svc_completed_total,
                "service_to_progress_events": svc_to_progress_total,
                "service_to_progress_rate": _safe_rate(svc_to_progress_total, svc_completed_total),
                "depletion_events": depletions_total,
                "preventable_depletion_events": depletions_preventable,
                "preventable_depletion_rate": _safe_rate(depletions_preventable, depletions_total),
                "logistics_roundtrips": logistics_roundtrips_total,
                "logistics_oscillations": logistics_oscillations_total,
                "logistics_oscillation_rate": _safe_rate(logistics_oscillations_total, logistics_roundtrips_total),
            },
            "objectives": {
                "milestones_verified": milestones_verified_total,
                "milestones_regressed": milestones_regressed_total,
                "milestone_regression_rate": _safe_rate(milestones_regressed_total, milestones_verified_total),
                "tombstoned_reencounters": tombstone_reencounters_total,
                "duplicate_resolved_interactions": duplicate_resolved_total,
                "duplicate_resolved_interaction_rate": _safe_rate(
                    duplicate_resolved_total, tombstone_reencounters_total
                ),
                "dead_ends_total": dead_ends_total,
                "unjustified_dead_ends": unjustified_dead_ends_total,
                "unjustified_dead_end_rate": _safe_rate(unjustified_dead_ends_total, dead_ends_total),
                "recoverable_defeats": recoverable_defeats_total,
                "post_defeat_recoveries": post_defeat_recoveries_total,
                "post_defeat_recovery_rate": _safe_rate(post_defeat_recoveries_total, recoverable_defeats_total),
            },
            "economy": {
                "critical_purchase_attempts": critical_purchase_attempts_total,
                "critical_purchase_failures": critical_purchase_failures_total,
                "critical_purchase_failure_rate": _safe_rate(
                    critical_purchase_failures_total, critical_purchase_attempts_total
                ),
            },
            "epistemic": {
                "escalations_total": escalations_total,
                "escalations_justified": escalations_justified,
                "escalation_precision": _safe_rate(escalations_justified, escalations_total),
                "verified_rescues": escalations_verified_rescue,
                "verified_rescue_rate": _safe_rate(escalations_verified_rescue, escalations_total),
            },
            "cost": {
                "total_cost_usd": round(total_cost_usd_all, 6),
                "total_action_units": total_action_units_all,
                "total_wall_clock_sec": round(total_wall_clock_ms_all / 1000.0, 2),
                "cost_per_verified_clear_usd": (
                    round(total_cost_usd_all / verified_clears_total, 6) if verified_clears_total > 0 else None
                ),
                "action_units_per_verified_clear": (
                    round(total_action_units_all / verified_clears_total, 2) if verified_clears_total > 0 else None
                ),
            },
        },
        "by_game": by_game,
        "per_campaign": per_campaign,
    }


_CORRUPT_EXTERNAL_TEXT_KEYS = frozenset(
    {
        "rawExternalText",
        "rawExternalTexts",
        "externalEvidenceById",
        "externalToolResult",
        "externalToolResults",
        "externalEvidenceSnippets",
        "mentorReplies",
        "mentorReply",
        "walkthroughSnippet",
        "externalClaimRaw",
        "searchSnippets",
        "injectedPromptBlocks",
        "injectedPromptBlock",
        "externalQuarantineTexts",
        "externalSourceSnippets",
        "unverifiedExternalNotes",
        "toolScratchpad",
    }
)


def _extract_corrupt_quarantine_texts(
    top_pairs: list[tuple[str, Any]] | None,
    dup_text_leaves: Sequence[str],
    prefold_origins_by_obj_id: dict[int, list[Any]] | None = None,
    prefold_pairs_by_obj_id: dict[int, list[tuple[str, Any]]] | None = None,
) -> list[str]:
    """Extract all external quarantine texts + shadowed duplicate-key string leaves from a corrupt/dup-key JSONL record (`P0`, `P0-B`)."""
    out: list[str] = []
    origins_map = prefold_origins_by_obj_id or {}
    pairs_map = prefold_pairs_by_obj_id or {}

    def _add_val(v: Any) -> None:
        if v is None:
            return
        frags, _unrec = _extract_quarantine_fragments_safe(
            v,
            include_keys=True,
            include_safe_numbers=True,
        )
        if frags:
            out.extend(frags)

    for s in dup_text_leaves:
        if isinstance(s, str) and s.strip():
            out.append(s.strip())

    if not top_pairs:
        return out

    for k, v in top_pairs:
        if k in _CORRUPT_EXTERNAL_TEXT_KEYS:
            _add_val(v)
        elif k in ("memoryNotesWritten", "memoryEntries", "trustedMemoryEntries") and v is not None:
            mem_items = v if isinstance(v, (list, tuple)) else [v]
            for note in mem_items:
                if isinstance(note, dict):
                    note_frags, _note_unrec = _extract_external_memory_note_fragments(
                        note,
                        prefold_origins=origins_map.get(id(note)),
                        prefold_pairs_by_obj_id=pairs_map,
                    )
                    if note_frags:
                        out.extend(note_frags)
                elif note is not None:
                    _add_val(note)
        elif k == "workingMemoryDigest" and isinstance(v, str):
            in_ext = False
            for ln in v.splitlines():
                st = ln.strip()
                if not st:
                    continue
                m_hdr = _QUARANTINED_SECTION_HEADER_RE.match(ln)
                if m_hdr:
                    in_ext = True
                    same_line_body = ln[m_hdr.end() :].strip()
                    if same_line_body:
                        out.append(same_line_body)
                    continue
                if _QUARANTINED_EXPLICIT_LINE_RE.search(ln):
                    out.append(ln)
                    continue
                if in_ext:
                    if _NON_EXTERNAL_SECTION_HEADER_RE.match(ln):
                        in_ext = False
                    else:
                        out.append(ln)
    return out


def _scope4_matches_partial_pattern(
    scope4: tuple[str, str, str, str],
    pat: tuple[str | None, str | None, str | None, str | None, int | None],
) -> bool:
    """Return True iff 4-tuple `(run, sc, sid, tl_key)` matches ALL non-None dimensions of 5-dim partial pattern (`P0-A`, `P1-B`)."""
    r, s, sid, tl_key = scope4
    pr, ps, psid, ptl_id, ptl_ep = pat
    if pr is not None and pr != r:
        return False
    if ps is not None and ps != s:
        return False
    if psid is not None and psid != sid:
        return False
    if ptl_id is not None or ptl_ep is not None:
        tl_id_c, sep, ep_c = tl_key.rpartition("@ep")
        if not sep:
            return False
        ep_int = _parse_safe_nonneg_int_str(ep_c, require_canonical=True)
        if ptl_id is not None and tl_id_c != ptl_id:
            return False
        if ptl_ep is not None and ep_int != ptl_ep:
            return False
    return True


def _analyze_corrupt_jsonl_entry(
    entry: dict[str, Any],
    *,
    default_run_id: str,
    default_sc_id: str,
    from_local: bool,
) -> dict[str, Any]:
    """Recover unambiguous scope, distinct-value conflict status, object-level bidirectional outcome taints, nested receipt sessions, & external texts from a corrupt/dup-key JSONL line (`P0-A`, `P0-01`, `P0-02`, `P1-A`, `P1-B`)."""
    top_pairs = entry.get("top_pairs")
    dup_leaves = entry.get("dup_text_leaves") or ()
    nested_ids = entry.get("nested_id_captures") if isinstance(entry.get("nested_id_captures"), dict) else {}
    object_records = nested_ids.get("object_records") if isinstance(nested_ids.get("object_records"), list) else []
    prefold_origins_map = nested_ids.get("prefold_origins_by_obj_id") if isinstance(nested_ids.get("prefold_origins_by_obj_id"), dict) else {}
    prefold_pairs_map = nested_ids.get("prefold_pairs_by_obj_id") if isinstance(nested_ids.get("prefold_pairs_by_obj_id"), dict) else {}
    q_texts = _extract_corrupt_quarantine_texts(
        top_pairs,
        dup_leaves,
        prefold_origins_by_obj_id=prefold_origins_map,
        prefold_pairs_by_obj_id=prefold_pairs_map,
    )

    def _dedup_str_list(items: Sequence[Any]) -> list[str]:
        seen: set[str] = set()
        res: list[str] = []
        for it in items:
            if isinstance(it, str) and it.strip():
                s = it.strip()
                if s not in seen:
                    seen.add(s)
                    res.append(s)
        return res

    def _resolve_str_vals(vals: Sequence[Any], default_if_absent: str | None) -> tuple[str | None, bool, list[str], bool]:
        """Resolve dimension by count of DISTINCT normalized values, preserving finite valid candidate sets (`P1-B`)."""
        if not vals:
            return default_if_absent, False, ([default_if_absent] if default_if_absent else []), False
        valid_list: list[str] = []
        seen_v: set[str] = set()
        has_invalid = False
        for v in vals:
            if isinstance(v, str) and v.strip():
                sv = v.strip()
                if sv not in seen_v:
                    seen_v.add(sv)
                    valid_list.append(sv)
            else:
                has_invalid = True
        if not has_invalid and len(valid_list) == 1:
            return valid_list[0], False, valid_list, False
        return None, True, valid_list, has_invalid

    def _resolve_int_vals(vals: Sequence[Any], default_if_absent: int | None) -> tuple[int | None, bool, list[int], bool]:
        if not vals:
            return default_if_absent, False, ([default_if_absent] if default_if_absent is not None else []), False
        valid_ints: list[int] = []
        seen_i: set[int] = set()
        has_invalid = False
        for v in vals:
            if _is_valid_safe_step_index(v):
                iv = int(v)
                if iv not in seen_i:
                    seen_i.add(iv)
                    valid_ints.append(iv)
            else:
                has_invalid = True
        if not has_invalid and len(valid_ints) == 1:
            return valid_ints[0], False, valid_ints, False
        return None, True, valid_ints, has_invalid

    nested_rids = _dedup_str_list(nested_ids.get("receipt_ids") or ())
    nested_mids = _dedup_str_list(nested_ids.get("milestone_ids") or ())
    nested_rec_ids = _dedup_str_list(nested_ids.get("recovery_ids") or ())

    if not isinstance(top_pairs, list):
        return {
            "is_parsed_dict": False,
            "belongs_to_other_scenario": False,
            "belongs_to_other_run_or_scenario": False,
            "scope4": None,
            "partial_pattern": (None, None, None, None, None),
            "partial_patterns": [(None, None, None, None, None)],
            "wrapper_partial_patterns": [],
            "wrapper_child_pattern_groups": [],
            "wrapper_has_invalid_scope": False,
            "outer_has_invalid_scope": True,
            "recovered_session_ids": [],
            "dup_session_id": False,
            "unambiguous_trajectory_id": None,
            "recovered_trajectory_ids": [],
            "has_invalid_trajectory_id": False,
            "receipt_ids": nested_rids,
            "milestone_ids": nested_mids,
            "recovery_ids": nested_rec_ids,
            "milestone_taints_by_scope4": {},
            "recovery_taints_by_scope4": {},
            "milestone_taint_patterns": [],
            "recovery_taint_patterns": [],
            "quarantine_texts": q_texts,
        }

    by_key: dict[str, list[Any]] = defaultdict(list)
    for k, v in top_pairs:
        by_key[k].append(v)

    default_run_norm = default_run_id.strip() if isinstance(default_run_id, str) else ""
    default_sc_norm = default_sc_id.strip() if isinstance(default_sc_id, str) else ""

    # Check BOTH unambiguous foreign `scenarioId` AND unambiguous foreign `runId` by DISTINCT normalized value set (`P1-B`, `P1-02`)!
    raw_sc_resolved, raw_sc_conf, _, _ = _resolve_str_vals(by_key.get("scenarioId") or (), None)
    if not raw_sc_conf and raw_sc_resolved is not None and default_sc_norm and raw_sc_resolved != default_sc_norm:
        return {
            "is_parsed_dict": True,
            "belongs_to_other_scenario": True,
            "belongs_to_other_run_or_scenario": True,
            "scope4": None,
            "partial_pattern": (None, None, None, None, None),
            "partial_patterns": [],
            "wrapper_partial_patterns": [],
            "wrapper_child_pattern_groups": [],
            "wrapper_has_invalid_scope": False,
            "outer_has_invalid_scope": False,
            "recovered_session_ids": [],
            "dup_session_id": False,
            "unambiguous_trajectory_id": None,
            "recovered_trajectory_ids": [],
            "has_invalid_trajectory_id": False,
            "receipt_ids": [],
            "milestone_ids": [],
            "recovery_ids": [],
            "milestone_taints_by_scope4": {},
            "recovery_taints_by_scope4": {},
            "milestone_taint_patterns": [],
            "recovery_taint_patterns": [],
            "quarantine_texts": [],
        }
    raw_run_resolved, raw_run_conf, _, _ = _resolve_str_vals(by_key.get("runId") or (), None)
    if not raw_run_conf and raw_run_resolved is not None and default_run_norm and raw_run_resolved != default_run_norm:
        return {
            "is_parsed_dict": True,
            "belongs_to_other_scenario": True,
            "belongs_to_other_run_or_scenario": True,
            "scope4": None,
            "partial_pattern": (None, None, None, None, None),
            "partial_patterns": [],
            "wrapper_partial_patterns": [],
            "wrapper_child_pattern_groups": [],
            "wrapper_has_invalid_scope": False,
            "outer_has_invalid_scope": False,
            "recovered_session_ids": [],
            "dup_session_id": False,
            "unambiguous_trajectory_id": None,
            "recovered_trajectory_ids": [],
            "has_invalid_trajectory_id": False,
            "receipt_ids": [],
            "milestone_ids": [],
            "recovery_ids": [],
            "milestone_taints_by_scope4": {},
            "recovery_taints_by_scope4": {},
            "milestone_taint_patterns": [],
            "recovery_taint_patterns": [],
            "quarantine_texts": [],
        }

    # Root shared files (`from_local=False`) that explicitly match `default_sc_norm` and omit `runId` inherit `default_run_norm` identically to normal records (`P1-B`)!
    pat_s, dup_s, _, _ = _resolve_str_vals(by_key.get("scenarioId") or (), default_sc_norm if (from_local and default_sc_norm) else None)
    can_inherit_run = bool(default_run_norm) and (from_local or (not dup_s and pat_s == default_sc_norm))
    pat_r, dup_r, _, _ = _resolve_str_vals(by_key.get("runId") or (), default_run_norm if can_inherit_run else None)
    pat_sid, dup_sid, top_valid_sids, sid_has_invalid = _resolve_str_vals(by_key.get("sessionId") or (), None)
    pat_tl_id, dup_tl_id, top_valid_tl_ids, tl_id_has_invalid = _resolve_str_vals(by_key.get("timelineId") or (), None)
    pat_tl_ep, dup_ep, top_valid_tl_eps, ep_has_invalid = _resolve_int_vals(by_key.get("timelineEpoch") or (), None)

    recovered_session_ids_list: list[str] = list(top_valid_sids)
    nested_session_conflict = False

    any_dup_scope = dup_r or dup_s or dup_sid or dup_tl_id or dup_ep
    scope4: tuple[str, str, str, str] | None = None
    if (
        not any_dup_scope
        and pat_r is not None
        and pat_s is not None
        and pat_sid is not None
        and pat_tl_id is not None
        and pat_tl_ep is not None
    ):
        scope4 = (pat_r, pat_s, pat_sid, f"{pat_tl_id}@ep{pat_tl_ep}")

    # Build finite-set multi-candidate 5-dim partial patterns so finite duplicate candidates (e.g. `{"m13-sess-2", "m13-sess-3"}` with zero invalid entries)
    # match ONLY those concrete candidates instead of degrading to an unbounded `None` wildcard over unrelated sessions (`P1-B`)!
    sid_dim_cands: list[str | None] = list(top_valid_sids) if (top_valid_sids and not sid_has_invalid) else [pat_sid]
    tl_id_dim_cands: list[str | None] = list(top_valid_tl_ids) if (top_valid_tl_ids and not tl_id_has_invalid) else [pat_tl_id]
    tl_ep_dim_cands: list[int | None] = list(top_valid_tl_eps) if (top_valid_tl_eps and not ep_has_invalid) else [pat_tl_ep]
    outer_partial_patterns: list[tuple[str | None, str | None, str | None, str | None, int | None]] = []
    seen_opats: set[tuple[str | None, str | None, str | None, str | None, int | None]] = set()
    for c_sid_p in sid_dim_cands:
        for c_tl_p in tl_id_dim_cands:
            for c_ep_p in tl_ep_dim_cands:
                pt = (pat_r, pat_s, c_sid_p, c_tl_p, c_ep_p)
                if pt not in seen_opats:
                    seen_opats.add(pt)
                    outer_partial_patterns.append(pt)

    tid_res, tid_conf, top_valid_tids, tid_has_invalid = _resolve_str_vals(by_key.get("trajectoryId") or (), None)
    unambig_tid: str | None = tid_res if (not any_dup_scope and not tid_conf and tid_res is not None) else None
    outer_has_invalid_scope = bool(dup_r or dup_s or sid_has_invalid or tl_id_has_invalid or ep_has_invalid)
    wrapper_partial_patterns: list[tuple[str | None, str | None, str | None, str | None, int | None]] = []
    wrapper_child_pattern_groups: list[list[tuple[str | None, str | None, str | None, str | None, int | None]]] = []
    wrapper_has_invalid_scope = False
    seen_wpats: set[tuple[str | None, str | None, str | None, str | None, int | None]] = set()
    _wrapper_parent_keys = frozenset(
        {
            "turn",
            "turns",
            "event",
            "record",
            "reproductionProof",
            "independentMilestone",
            "independentRecoveryEvent",
        }
    )

    raw_receipt_ids: list[str] = list(nested_rids)
    raw_milestone_ids: list[str] = list(nested_mids)
    raw_recovery_ids: list[str] = list(nested_rec_ids)
    for k, v in top_pairs:
        if k == "dispatchReceiptId" and isinstance(v, str) and v.strip():
            raw_receipt_ids.append(v.strip())
        elif k == "dispatchReceipt" and isinstance(v, dict):
            rid_v = v.get("receiptId")
            if isinstance(rid_v, str) and rid_v.strip():
                raw_receipt_ids.append(rid_v.strip())
        elif k in ("milestoneId", "verifiedMilestoneId", "milestoneTombstoneId") and isinstance(v, str) and v.strip():
            raw_milestone_ids.append(v.strip())
        elif k in ("recoveryEventId", "eventId") and isinstance(v, str) and v.strip():
            raw_recovery_ids.append(v.strip())

    # Object-level bidirectional outcome tainting (`P0-A`) & nested receipt/object `sessionId` ambiguity (`P1-A`)!
    milestone_taints_by_scope4: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    recovery_taints_by_scope4: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    milestone_taint_patterns: list[tuple[tuple[str | None, str | None, str | None, str | None, int | None], str]] = []
    recovery_taint_patterns: list[tuple[tuple[str | None, str | None, str | None, str | None, int | None], str]] = []
    outer_pat = (pat_r, pat_s, pat_sid, pat_tl_id, pat_tl_ep)

    def _register_outcome_on_outer(
        taints_map: dict[tuple[str, str, str, str], set[str]],
        pat_list: list[tuple[tuple[str | None, str | None, str | None, str | None, int | None], str]],
        oid: str,
    ) -> None:
        if scope4 is not None:
            taints_map[scope4].add(oid)
        else:
            for op in outer_partial_patterns:
                pat_list.append((op, oid))

    # Top-level (root) outcome IDs belong to outer scope:
    outer_top_mids: list[str] = []
    outer_top_rec_ids: list[str] = []
    for k, v in top_pairs:
        if k in ("milestoneId", "verifiedMilestoneId", "milestoneTombstoneId") and isinstance(v, str) and v.strip():
            sv_m = v.strip()
            outer_top_mids.append(sv_m)
            _register_outcome_on_outer(milestone_taints_by_scope4, milestone_taint_patterns, sv_m)
        elif k in ("recoveryEventId", "eventId") and isinstance(v, str) and v.strip():
            sv_r = v.strip()
            outer_top_rec_ids.append(sv_r)
            _register_outcome_on_outer(recovery_taints_by_scope4, recovery_taint_patterns, sv_r)
    outer_top_mids = _dedup_str_list(outer_top_mids)
    outer_top_rec_ids = _dedup_str_list(outer_top_rec_ids)

    obj_rec_by_idx: dict[int, dict[str, Any]] = {
        int(r["rec_idx"]): r
        for r in object_records
        if isinstance(r, dict) and isinstance(r.get("rec_idx"), int)
    }
    resolved_scope_cache: dict[
        int,
        tuple[
            str | None,
            bool,
            list[str],
            bool,
            list[str | None],
            str | None,
            bool,
            list[str],
            bool,
            list[str | None],
            int | None,
            bool,
            list[int],
            bool,
            list[int | None],
        ],
    ] = {}

    def _resolve_obj_scope_along_parent_chain(
        r_idx: int,
        _visiting: set[int] | None = None,
    ) -> tuple[
        str | None,
        bool,
        list[str],
        bool,
        list[str | None],
        str | None,
        bool,
        list[str],
        bool,
        list[str | None],
        int | None,
        bool,
        list[int],
        bool,
        list[int | None],
    ]:
        """Resolve an object's `(sid, tl_id, tl_ep)` candidate sets by inheriting along its REAL parent-object chain (`P1-B`)."""
        if r_idx in resolved_scope_cache:
            return resolved_scope_cache[r_idx]
        rec_cur = obj_rec_by_idx.get(r_idx)
        if rec_cur is None or rec_cur.get("is_root"):
            return (
                pat_sid,
                dup_sid,
                list(top_valid_sids),
                sid_has_invalid,
                list(sid_dim_cands),
                pat_tl_id,
                dup_tl_id,
                list(top_valid_tl_ids),
                tl_id_has_invalid,
                list(tl_id_dim_cands),
                pat_tl_ep,
                dup_ep,
                list(top_valid_tl_eps),
                ep_has_invalid,
                list(tl_ep_dim_cands),
            )
        vis = set(_visiting or ())
        p_idx = rec_cur.get("parent_rec_idx")
        if isinstance(p_idx, int) and p_idx in obj_rec_by_idx and p_idx not in vis:
            vis.add(r_idx)
            (
                par_sid_res,
                par_sid_conf,
                par_sid_list,
                par_sid_inv,
                par_sid_cands,
                par_tl_res,
                par_tl_conf,
                par_tl_list,
                par_tl_inv,
                par_tl_cands,
                par_ep_res,
                par_ep_conf,
                par_ep_list,
                par_ep_inv,
                par_ep_cands,
            ) = _resolve_obj_scope_along_parent_chain(p_idx, vis)
        else:
            par_sid_res, par_sid_conf, par_sid_list, par_sid_inv, par_sid_cands = (
                pat_sid,
                dup_sid,
                list(top_valid_sids),
                sid_has_invalid,
                list(sid_dim_cands),
            )
            par_tl_res, par_tl_conf, par_tl_list, par_tl_inv, par_tl_cands = (
                pat_tl_id,
                dup_tl_id,
                list(top_valid_tl_ids),
                tl_id_has_invalid,
                list(tl_id_dim_cands),
            )
            par_ep_res, par_ep_conf, par_ep_list, par_ep_inv, par_ep_cands = (
                pat_tl_ep,
                dup_ep,
                list(top_valid_tl_eps),
                ep_has_invalid,
                list(tl_ep_dim_cands),
            )

        raw_s = rec_cur.get("sid_vals") or ()
        if raw_s:
            o_sid_res, o_sid_conf, o_sid_list, o_sid_inv = _resolve_str_vals(raw_s, None)
            o_sid_cands: list[str | None] = list(o_sid_list) if (o_sid_list and not o_sid_inv) else [o_sid_res]
        else:
            o_sid_res, o_sid_conf, o_sid_list, o_sid_inv, o_sid_cands = (
                par_sid_res,
                par_sid_conf,
                list(par_sid_list),
                par_sid_inv,
                list(par_sid_cands),
            )

        raw_t = rec_cur.get("tl_id_vals") or ()
        if raw_t:
            o_tl_res, o_tl_conf, o_tl_list, o_tl_inv = _resolve_str_vals(raw_t, None)
            o_tl_cands: list[str | None] = list(o_tl_list) if (o_tl_list and not o_tl_inv) else [o_tl_res]
        else:
            o_tl_res, o_tl_conf, o_tl_list, o_tl_inv, o_tl_cands = (
                par_tl_res,
                par_tl_conf,
                list(par_tl_list),
                par_tl_inv,
                list(par_tl_cands),
            )

        raw_e = rec_cur.get("tl_ep_vals") or ()
        if raw_e:
            o_ep_res, o_ep_conf, o_ep_list, o_ep_inv = _resolve_int_vals(raw_e, None)
            o_ep_cands: list[int | None] = list(o_ep_list) if (o_ep_list and not o_ep_inv) else [o_ep_res]
        else:
            o_ep_res, o_ep_conf, o_ep_list, o_ep_inv, o_ep_cands = (
                par_ep_res,
                par_ep_conf,
                list(par_ep_list),
                par_ep_inv,
                list(par_ep_cands),
            )

        res_tuple = (
            o_sid_res,
            o_sid_conf,
            o_sid_list,
            o_sid_inv,
            o_sid_cands,
            o_tl_res,
            o_tl_conf,
            o_tl_list,
            o_tl_inv,
            o_tl_cands,
            o_ep_res,
            o_ep_conf,
            o_ep_list,
            o_ep_inv,
            o_ep_cands,
        )
        resolved_scope_cache[r_idx] = res_tuple
        return res_tuple

    sibling_rec_alias_ids_by_parent: dict[int | None, list[str]] = defaultdict(list)
    for o_rec_scan in object_records:
        if not isinstance(o_rec_scan, dict) or o_rec_scan.get("is_root"):
            continue
        if any(pk in ("recoveryEvent", "verifiedRecovery") for pk in (o_rec_scan.get("parent_keys") or ())):
            sibling_rec_alias_ids_by_parent[o_rec_scan.get("parent_rec_idx")].extend(o_rec_scan.get("recovery_ids") or ())

    for obj_rec in object_records:
        if not isinstance(obj_rec, dict) or obj_rec.get("is_root"):
            continue
        p_keys = obj_rec.get("parent_keys") or ()
        raw_obj_sids = obj_rec.get("sid_vals") or ()
        raw_obj_tl_ids = obj_rec.get("tl_id_vals") or ()
        raw_obj_tl_eps = obj_rec.get("tl_ep_vals") or ()
        obj_r_idx = obj_rec.get("rec_idx")
        if isinstance(obj_r_idx, int):
            (
                n_sid_res,
                n_sid_conf,
                n_sid_list,
                n_sid_inv,
                n_sid_cands,
                n_tl_id_res,
                n_tl_id_conf,
                n_tl_id_list,
                n_tl_id_inv,
                n_tl_cands,
                n_tl_ep_res,
                n_tl_ep_conf,
                n_tl_ep_list,
                n_tl_ep_inv,
                n_ep_cands,
            ) = _resolve_obj_scope_along_parent_chain(obj_r_idx)
        else:
            if raw_obj_sids:
                n_sid_res, n_sid_conf, n_sid_list, n_sid_inv = _resolve_str_vals(raw_obj_sids, None)
                n_sid_cands = list(n_sid_list) if (n_sid_list and not n_sid_inv) else [n_sid_res]
            else:
                n_sid_res, n_sid_conf, n_sid_inv = pat_sid, dup_sid, sid_has_invalid
                n_sid_list = list(top_valid_sids)
                n_sid_cands = list(sid_dim_cands)
            if raw_obj_tl_ids:
                n_tl_id_res, n_tl_id_conf, n_tl_id_list, n_tl_id_inv = _resolve_str_vals(raw_obj_tl_ids, None)
                n_tl_cands = list(n_tl_id_list) if (n_tl_id_list and not n_tl_id_inv) else [n_tl_id_res]
            else:
                n_tl_id_res, n_tl_id_conf, n_tl_id_inv = pat_tl_id, dup_tl_id, tl_id_has_invalid
                n_tl_id_list = list(top_valid_tl_ids)
                n_tl_cands = list(tl_id_dim_cands)
            if raw_obj_tl_eps:
                n_tl_ep_res, n_tl_ep_conf, n_tl_ep_list, n_tl_ep_inv = _resolve_int_vals(raw_obj_tl_eps, None)
                n_ep_cands = list(n_tl_ep_list) if (n_tl_ep_list and not n_tl_ep_inv) else [n_tl_ep_res]
            else:
                n_tl_ep_res, n_tl_ep_conf, n_tl_ep_inv = pat_tl_ep, dup_ep, ep_has_invalid
                n_tl_ep_list = list(top_valid_tl_eps)
                n_ep_cands = list(tl_ep_dim_cands)

        # P1-B: Recover scoped partial patterns from wrapped Arm E objects (`turn`, `turns`, `event`, `record`, etc.)
        # whenever the wrapper object explicitly declares at least one scope dimension (`sessionId`/`timelineId`/`timelineEpoch`)!
        if any(pk in _wrapper_parent_keys for pk in p_keys) and (raw_obj_sids or raw_obj_tl_ids or raw_obj_tl_eps):
            if n_sid_inv or n_tl_id_inv or n_tl_ep_inv:
                wrapper_has_invalid_scope = True
            eff_w_r = pat_r
            eff_w_s = pat_s
            if eff_w_s is None and (obj_rec.get("sc_vals") or ()):
                w_sc_res, w_sc_conf, _, _ = _resolve_str_vals(obj_rec.get("sc_vals") or (), None)
                if not w_sc_conf and w_sc_res == default_sc_norm:
                    eff_w_s = w_sc_res
                    if eff_w_r is None and default_run_norm:
                        eff_w_r = default_run_norm
            child_wpats: list[tuple[str | None, str | None, str | None, str | None, int | None]] = []
            for ns_w in n_sid_cands:
                for nt_w in n_tl_cands:
                    for ne_w in n_ep_cands:
                        wpt = (eff_w_r, eff_w_s, ns_w, nt_w, ne_w)
                        if wpt not in child_wpats:
                            child_wpats.append(wpt)
                        if wpt not in seen_wpats:
                            seen_wpats.add(wpt)
                            wrapper_partial_patterns.append(wpt)
            if child_wpats:
                wrapper_child_pattern_groups.append(child_wpats)

        # Outer record already passed top-level foreign `(runId, scenarioId)` filtering (`F11100-11140`):
        # keep ALL nested `sessionId` declarations & inline outcomes within outer `(cur_run, cur_sc)` even if nested
        # declares a conflicting foreign `runId`/`scenarioId` (mirroring `F7571-7598` & `F6022-6048`, `P0-A`, `P1-A`)!
        if raw_obj_sids:
            for sv in n_sid_list:
                recovered_session_ids_list.append(sv)
            if n_sid_conf or (pat_sid is not None and any(sv != pat_sid for sv in n_sid_list)):
                nested_session_conflict = True

        # P0-A: Bidirectional outcome tainting — taint BOTH outer proof scope AND nested outcome object scope(s)
        # under outer `(default_run_norm, default_sc_norm)`, even when nested declares foreign `runId`/`scenarioId`!
        obj_mids = _dedup_str_list(
            list(obj_rec.get("milestone_ids") or ())
            + (outer_top_mids if any(pk in ("verifiedMilestone", "independentMilestone") for pk in p_keys) else [])
        )
        is_rec_alias_obj = any(pk in ("recoveryEvent", "verifiedRecovery") for pk in p_keys)
        obj_rec_ids = _dedup_str_list(
            list(obj_rec.get("recovery_ids") or ())
            + (outer_top_rec_ids if (is_rec_alias_obj or "independentRecoveryEvent" in p_keys) else [])
            + (sibling_rec_alias_ids_by_parent.get(obj_rec.get("parent_rec_idx"), []) if is_rec_alias_obj else [])
        )
        eff_r = default_run_norm or pat_r
        eff_s = default_sc_norm or pat_s
        for oids, taints_map, pat_list in (
            (obj_mids, milestone_taints_by_scope4, milestone_taint_patterns),
            (obj_rec_ids, recovery_taints_by_scope4, recovery_taint_patterns),
        ):
            if not oids:
                continue
            for oid in oids:
                _register_outcome_on_outer(taints_map, pat_list, oid)
                if eff_r and eff_s and n_sid_list and n_tl_id_list and n_tl_ep_list and not (n_sid_inv or n_tl_id_inv or n_tl_ep_inv):
                    for c_sid in n_sid_list:
                        for c_tl_id in n_tl_id_list:
                            for c_tl_ep in n_tl_ep_list:
                                taints_map[(eff_r, eff_s, c_sid, f"{c_tl_id}@ep{c_tl_ep}")].add(oid)
                else:
                    if eff_r and eff_s and n_sid_list and n_tl_id_list and n_tl_ep_list:
                        for c_sid in n_sid_list:
                            for c_tl_id in n_tl_id_list:
                                for c_tl_ep in n_tl_ep_list:
                                    taints_map[(eff_r, eff_s, c_sid, f"{c_tl_id}@ep{c_tl_ep}")].add(oid)
                    for ns_c in n_sid_cands:
                        for nt_c in n_tl_cands:
                            for ne_c in n_ep_cands:
                                pat_list.append(((eff_r or None, eff_s or None, ns_c, nt_c, ne_c), oid))

    return {
        "is_parsed_dict": True,
        "belongs_to_other_scenario": False,
        "belongs_to_other_run_or_scenario": False,
        "scope4": scope4,
        "partial_pattern": outer_pat,
        "partial_patterns": outer_partial_patterns,
        "wrapper_partial_patterns": wrapper_partial_patterns,
        "wrapper_child_pattern_groups": wrapper_child_pattern_groups,
        "wrapper_has_invalid_scope": wrapper_has_invalid_scope,
        "outer_has_invalid_scope": outer_has_invalid_scope,
        "recovered_session_ids": _dedup_str_list(recovered_session_ids_list),
        "dup_session_id": dup_sid or nested_session_conflict,
        "unambiguous_trajectory_id": unambig_tid,
        "recovered_trajectory_ids": list(top_valid_tids),
        "has_invalid_trajectory_id": tid_has_invalid,
        "receipt_ids": _dedup_str_list(raw_receipt_ids),
        "milestone_ids": _dedup_str_list(raw_milestone_ids),
        "recovery_ids": _dedup_str_list(raw_recovery_ids),
        "milestone_taints_by_scope4": {k: set(v) for k, v in milestone_taints_by_scope4.items()},
        "recovery_taints_by_scope4": {k: set(v) for k, v in recovery_taints_by_scope4.items()},
        "milestone_taint_patterns": milestone_taint_patterns,
        "recovery_taint_patterns": recovery_taint_patterns,
        "quarantine_texts": q_texts,
    }


def _load_scenario_scoped_jsonl_with_audit(
    root: Path,
    sc_dir: Path,
    filename: str,
    sc_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Load scenario-scoped JSONL returning `(valid_rows, corrupt_entries, from_local)` without swallowing duplicate-key/corrupt lines (`P0`, `P2-01`)."""
    def _keep_local(r: dict[str, Any]) -> bool:
        if "scenarioId" not in r:
            return True
        sv = r["scenarioId"]
        if isinstance(sv, str) and sv.strip():
            return sv.strip() == sc_id
        return True

    def _keep_root(r: dict[str, Any]) -> bool:
        if "scenarioId" not in r:
            return False
        sv = r["scenarioId"]
        if isinstance(sv, str) and sv.strip():
            return sv.strip() == sc_id
        return True

    local_p = sc_dir / filename
    if local_p.is_file():
        rows, corrupt = _read_jsonl_dicts(local_p)
        return [r for r in rows if _keep_local(r)], corrupt, True
    root_p = root / filename
    if root_p.is_file():
        rows, corrupt = _read_jsonl_dicts(root_p)
        return [r for r in rows if _keep_root(r)], corrupt, False
    return [], [], True


def load_and_export_epistemic_run_dir(
    run_dir: Path | str,
    out_dir: Path | str,
    *,
    scenario_id: str | None = None,
    forbidden_metadata: Sequence[str] = (),
    allowed_epistemic_capabilities: Sequence[str] = tuple(sorted(DEFAULT_ALLOWED_EPISTEMIC_CAPABILITIES)),
) -> dict[str, Any]:
    """Fail-closed directory loader (`P0-01..03`, `P1-01..04`, `P1-07`, `P2-01`): canonicalizes logical scope IDs once and never swallows duplicate-key/corrupt JSONL or summary files."""
    root = Path(run_dir)
    if not root.exists():
        raise FileNotFoundError(f"Run directory does not exist: {root}")

    if scenario_id is not None:
        if (root / scenario_id / "sft_raw_turns.jsonl").is_file():
            sc_dir = root / scenario_id
        elif root.name == scenario_id and (root / "sft_raw_turns.jsonl").is_file():
            sc_dir = root
        else:
            raise FileNotFoundError(f"Explicitly requested scenario_id={scenario_id!r} not found under {root}")
    elif (root / "sft_raw_turns.jsonl").is_file():
        sc_dir = root
    else:
        found = sorted(root.glob("*/sft_raw_turns.jsonl"))
        if not found:
            raise FileNotFoundError(f"No sft_raw_turns.jsonl found under: {root}")
        sc_dir = found[0].parent

    # Canonical `.strip()` normalization of directory default logical IDs ONCE at entry while preserving filesystem `Path` objects untouched (`P0-01`)!
    sc_id = sc_dir.name.strip()
    dir_run_id = root.name.strip()

    extra_quarantine_texts_by_scope4: dict[tuple[str, str, str, str], list[str]] = defaultdict(list)
    extra_quarantine_texts_by_partial_pattern: dict[tuple[str | None, str | None, str | None, str | None, int | None], list[str]] = defaultdict(list)
    global_extra_quarantine_texts: list[str] = []
    corrupt_input_scopes: set[tuple[str, str, str, str]] = set()
    corrupt_input_partial_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] = set()
    corrupt_input_fatal_errors: list[str] = []
    extra_tainted_receipt_ids_by_scope2: dict[tuple[str, str], set[str]] = defaultdict(set)
    extra_raw_sessions: set[str] = set()
    has_unscoped_corrupt_turn_session = False
    extra_arm_d_tainted_milestone_ids_by_scope4: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    extra_arm_d_tainted_recovery_ids_by_scope4: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    extra_arm_d_tainted_milestone_patterns: list[tuple[tuple[str | None, str | None, str | None, str | None, int | None], str]] = []
    extra_arm_d_tainted_recovery_patterns: list[tuple[tuple[str | None, str | None, str | None, str | None, int | None], str]] = []
    corrupt_arm_e_trajectory_ids: set[str] = set()
    corrupt_arm_e_partial_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] = set()
    arm_e_input_corrupt_all = False

    def _pattern_refines_outer(
        child_pat: tuple[str | None, str | None, str | None, str | None, int | None],
        outer_pat: tuple[str | None, str | None, str | None, str | None, int | None],
    ) -> bool:
        """Return True iff `child_pat` is at least as specific as `outer_pat` and agrees on every declared outer dim (`P1-B`)."""
        return all(outer_pat[i] is None or child_pat[i] == outer_pat[i] for i in range(5))

    def _join_consistent_patterns(
        p1: tuple[str | None, str | None, str | None, str | None, int | None],
        p2: tuple[str | None, str | None, str | None, str | None, int | None],
    ) -> tuple[str | None, str | None, str | None, str | None, int | None] | None:
        """Return the dimension-by-dimension join of two patterns within ONE wrapped record iff they agree on every jointly non-None dimension (`P1-B`)."""
        merged: list[Any] = []
        for i in range(5):
            v1, v2 = p1[i], p2[i]
            if v1 is not None and v2 is not None and v1 != v2:
                return None
            merged.append(v1 if v1 is not None else v2)
        return (merged[0], merged[1], merged[2], merged[3], merged[4])

    def _recover_scoped_partial_patterns(
        info_obj: dict[str, Any],
        *,
        allow_wrapper: bool = False,
    ) -> tuple[list[tuple[str | None, str | None, str | None, str | None, int | None]], bool]:
        """Return `(located_patterns, has_unresolved_conflict)` (`P1-B`):

        NEVER discards clearly located target scope patterns `(dir_run_id, sc_id, sid_or_tl...)` even when a
        sibling auxiliary object (e.g. conflicting `reproductionProof: {"timelineEpoch": 1}`) cannot be located!
        """
        if not info_obj.get("is_parsed_dict"):
            return [], True
        outer_pats = info_obj.get("partial_patterns") or []
        outer_located = [
            p for p in outer_pats
            if p[0] == dir_run_id and p[1] == sc_id and (p[2] is not None or p[3] is not None)
        ]
        outer_all_scoped = bool(outer_pats) and len(outer_located) == len(outer_pats)
        if not allow_wrapper:
            return list(outer_located), (not outer_all_scoped)
        wrap_pats = info_obj.get("wrapper_partial_patterns") or []
        if not wrap_pats:
            if info_obj.get("wrapper_has_invalid_scope"):
                return list(outer_located), True
            return list(outer_located), (not outer_all_scoped)
        raw_groups = info_obj.get("wrapper_child_pattern_groups") or [[p] for p in wrap_pats]
        # Order-independent clique-component merging (`P1-B`):
        # Build the compatibility graph over sibling pattern groups of THIS SINGLE wrapped record.
        # Merge a connected component ONLY when EVERY pair in that component is mutually compatible (a clique!)
        # AND every pattern participates in at least one valid n-way join — provably invariant under ALL JSON key
        # permutations! Ambiguous bridges matching two mutually conflicting sessions stay unmerged (zero greedy bias)!
        active_groups: list[list[tuple[str | None, str | None, str | None, str | None, int | None]]] = [
            list(g) for g in raw_groups if g
        ]
        n_grp = len(active_groups)
        compat_adj: list[set[int]] = [set() for _ in range(n_grp)]
        for idx_a in range(n_grp):
            ga = active_groups[idx_a]
            for idx_b in range(idx_a + 1, n_grp):
                gb = active_groups[idx_b]
                a_ok = all(any(_join_consistent_patterns(pa, pb) is not None for pb in gb) for pa in ga)
                b_ok = all(any(_join_consistent_patterns(pa, pb) is not None for pa in ga) for pb in gb)
                if a_ok and b_ok:
                    compat_adj[idx_a].add(idx_b)
                    compat_adj[idx_b].add(idx_a)

        merged_groups: list[list[tuple[str | None, str | None, str | None, str | None, int | None]]] = []
        visited_g: set[int] = set()
        for start_i in range(n_grp):
            if start_i in visited_g:
                continue
            comp: list[int] = []
            stack_i = [start_i]
            visited_g.add(start_i)
            while stack_i:
                cur_i = stack_i.pop()
                comp.append(cur_i)
                for nxt_i in compat_adj[cur_i]:
                    if nxt_i not in visited_g:
                        visited_g.add(nxt_i)
                        stack_i.append(nxt_i)
            if len(comp) == 1:
                merged_groups.append(active_groups[comp[0]])
                continue
            is_clique = all(
                all((v in compat_adj[u]) for v in comp if v != u)
                for u in comp
            )
            if not is_clique:
                for u in comp:
                    merged_groups.append(active_groups[u])
                continue
            # Compute commutative/associative n-way join across the clique component:
            acc_pats: list[tuple[str | None, str | None, str | None, str | None, int | None]] = list(active_groups[comp[0]])
            for u in comp[1:]:
                next_acc: list[tuple[str | None, str | None, str | None, str | None, int | None]] = []
                for pa in acc_pats:
                    for pb in active_groups[u]:
                        jp = _join_consistent_patterns(pa, pb)
                        if jp is not None and jp not in next_acc:
                            next_acc.append(jp)
                acc_pats = next_acc
                if not acc_pats:
                    break
            if acc_pats and all(
                all(any(_pattern_refines_outer(jp, orig_p) for jp in acc_pats) for orig_p in active_groups[u])
                for u in comp
            ):
                merged_groups.append(acc_pats)
            else:
                for u in comp:
                    merged_groups.append(active_groups[u])

        refined_wrap_pats: list[tuple[str | None, str | None, str | None, str | None, int | None]] = []
        for g in merged_groups:
            for wp in g:
                if wp not in refined_wrap_pats:
                    refined_wrap_pats.append(wp)

        located_wrap_pats = [
            p for p in refined_wrap_pats
            if p[0] == dir_run_id and p[1] == sc_id and (p[2] is not None or p[3] is not None)
        ]
        has_unlocated_wrap = (not refined_wrap_pats) or len(located_wrap_pats) < len(refined_wrap_pats)
        # Prune strictly more-general sibling patterns inside `located_wrap_pats` when another consistent sibling
        # pattern supplies the missing dimension(s)!
        pruned_wrap_pats: list[tuple[str | None, str | None, str | None, str | None, int | None]] = [
            wp
            for wp in located_wrap_pats
            if not any(other != wp and _pattern_refines_outer(other, wp) for other in located_wrap_pats)
        ]
        # Parent+child dimension-by-dimension refinement (`P1-B`): drop redundant over-broad outer patterns that are
        # consistently refined by a nested wrapper pattern, while retaining conflicting/unrefined outer patterns!
        located_merged: list[tuple[str | None, str | None, str | None, str | None, int | None]] = list(pruned_wrap_pats)
        for op in outer_located:
            if any(_pattern_refines_outer(wp, op) for wp in pruned_wrap_pats):
                continue
            if op not in located_merged:
                located_merged.append(op)
        outer_pat0 = info_obj.get("partial_pattern") or (None, None, None, None, None)
        has_unresolved_conflict = (
            bool(info_obj.get("wrapper_has_invalid_scope"))
            or bool(info_obj.get("outer_has_invalid_scope"))
            or outer_pat0[0] != dir_run_id
            or outer_pat0[1] != sc_id
            or has_unlocated_wrap
            or (bool(outer_pats) and not outer_all_scoped and not pruned_wrap_pats)
        )
        return located_merged, has_unresolved_conflict

    def _ingest_core_corrupt_entries(filename: str, corrupt_list: list[dict[str, Any]], from_local: bool) -> None:
        nonlocal has_unscoped_corrupt_turn_session
        for ce in corrupt_list:
            info = _analyze_corrupt_jsonl_entry(
                ce,
                default_run_id=dir_run_id,
                default_sc_id=sc_id,
                from_local=from_local,
            )
            if info["belongs_to_other_run_or_scenario"]:
                continue
            sc4 = info["scope4"]
            pat = info["partial_pattern"]
            pat_r, pat_s, pat_sid, pat_tl_id, _pat_tl_ep = pat
            if info["receipt_ids"]:
                extra_tainted_receipt_ids_by_scope2[(dir_run_id, sc_id)].update(info["receipt_ids"])
            if info["recovered_session_ids"]:
                extra_raw_sessions.update(info["recovered_session_ids"])
            if filename == "sft_raw_turns.jsonl" and (pat_sid is None or info["dup_session_id"]):
                has_unscoped_corrupt_turn_session = True
            # Always apply object-level bidirectional outcome taints (BOTH outer & nested scopes, `P0-A`)!
            for m_sc4, m_ids in (info.get("milestone_taints_by_scope4") or {}).items():
                extra_arm_d_tainted_milestone_ids_by_scope4[m_sc4].update(m_ids)
            for r_sc4, r_ids in (info.get("recovery_taints_by_scope4") or {}).items():
                extra_arm_d_tainted_recovery_ids_by_scope4[r_sc4].update(r_ids)
            if info.get("milestone_taint_patterns"):
                extra_arm_d_tainted_milestone_patterns.extend(info["milestone_taint_patterns"])
            if info.get("recovery_taint_patterns"):
                extra_arm_d_tainted_recovery_patterns.extend(info["recovery_taint_patterns"])
            # 3-tier isolation (`P1-B`):
            # Tier 1: exact 4-tuple `sc4` known -> taint ONLY `sc4`
            # Tier 2: parsed dict within `(dir_run_id, sc_id)` with finite known session(s) OR timeline(s) -> partial-scope taint ONLY!
            # Tier 3: genuinely unrecoverable syntax/UTF-8/non-dict/run-level ambiguity -> whole-batch fatal failure
            scoped_pats, scoped_has_unresolved = _recover_scoped_partial_patterns(info)
            if sc4 is not None:
                corrupt_input_scopes.add(sc4)
                if info["quarantine_texts"]:
                    extra_quarantine_texts_by_scope4[sc4].extend(info["quarantine_texts"])
            elif not scoped_has_unresolved and scoped_pats:
                for sp_p in scoped_pats:
                    corrupt_input_partial_patterns.add(sp_p)
                    if info["quarantine_texts"]:
                        extra_quarantine_texts_by_partial_pattern[sp_p].extend(info["quarantine_texts"])
            else:
                for sp_p in scoped_pats:
                    corrupt_input_partial_patterns.add(sp_p)
                if info["quarantine_texts"]:
                    global_extra_quarantine_texts.extend(info["quarantine_texts"])
                corrupt_input_fatal_errors.append(
                    f"corrupt_input_jsonl:{filename}:line={ce.get('line_no')}:{ce.get('reason')}"
                )

    turns, turns_corrupt, turns_local = _load_scenario_scoped_jsonl_with_audit(root, sc_dir, "sft_raw_turns.jsonl", sc_id)
    _ingest_core_corrupt_entries("sft_raw_turns.jsonl", turns_corrupt, turns_local)
    incidents, inc_corrupt, inc_local = _load_scenario_scoped_jsonl_with_audit(root, sc_dir, "epistemic_incidents.jsonl", sc_id)
    _ingest_core_corrupt_entries("epistemic_incidents.jsonl", inc_corrupt, inc_local)
    hypotheses, hyp_corrupt, hyp_local = _load_scenario_scoped_jsonl_with_audit(root, sc_dir, "epistemic_hypotheses.jsonl", sc_id)
    _ingest_core_corrupt_entries("epistemic_hypotheses.jsonl", hyp_corrupt, hyp_local)
    proofs, prf_corrupt, prf_local = _load_scenario_scoped_jsonl_with_audit(root, sc_dir, "knowledge_verification_proofs.jsonl", sc_id)
    _ingest_core_corrupt_entries("knowledge_verification_proofs.jsonl", prf_corrupt, prf_local)
    recovery_events, rec_corrupt, rec_local = _load_scenario_scoped_jsonl_with_audit(root, sc_dir, "meta-recovery-events.jsonl", sc_id)
    _ingest_core_corrupt_entries("meta-recovery-events.jsonl", rec_corrupt, rec_local)
    milestones, ms_corrupt, ms_local = _load_scenario_scoped_jsonl_with_audit(root, sc_dir, "verified_milestones.jsonl", sc_id)
    _ingest_core_corrupt_entries("verified_milestones.jsonl", ms_corrupt, ms_local)
    repro_records, repro_corrupt, repro_local = _load_scenario_scoped_jsonl_with_audit(root, sc_dir, "detached_reproductions.jsonl", sc_id)
    for ce_rep in repro_corrupt:
        info_rep = _analyze_corrupt_jsonl_entry(ce_rep, default_run_id=dir_run_id, default_sc_id=sc_id, from_local=repro_local)
        if info_rep["belongs_to_other_scenario"]:
            continue
        rep_located_pats, rep_has_unresolved = _recover_scoped_partial_patterns(info_rep, allow_wrapper=True)
        if rep_located_pats:
            corrupt_arm_e_partial_patterns.update(rep_located_pats)
        if info_rep["unambiguous_trajectory_id"]:
            corrupt_arm_e_trajectory_ids.add(info_rep["unambiguous_trajectory_id"])
        else:
            rep_tids = info_rep.get("recovered_trajectory_ids") or []
            if rep_tids:
                corrupt_arm_e_trajectory_ids.update(rep_tids)
            rep_tids_finite_clean = (
                bool(rep_tids)
                and not info_rep.get("has_invalid_trajectory_id")
                and not info_rep.get("outer_has_invalid_scope")
                and not info_rep.get("wrapper_partial_patterns")
                and info_rep["partial_pattern"][0] == dir_run_id
                and info_rep["partial_pattern"][1] == sc_id
            )
            if (rep_has_unresolved or not rep_located_pats) and not rep_tids_finite_clean:
                arm_e_input_corrupt_all = True
    logistics_cands, log_corrupt, log_local = _load_scenario_scoped_jsonl_with_audit(root, sc_dir, "logistics_preemption_candidates.jsonl", sc_id)
    _ingest_core_corrupt_entries("logistics_preemption_candidates.jsonl", log_corrupt, log_local)

    ms_path = sc_dir / "match-summary.json"
    match_summary: Any = None
    match_summary_corrupt = False
    if ms_path.is_file():
        try:
            parsed_ms, has_dup_ms = _json_loads_reject_duplicate_keys(ms_path.read_text(encoding="utf-8", errors="strict"))
            if has_dup_ms or not isinstance(parsed_ms, dict):
                match_summary = None
                match_summary_corrupt = True
            else:
                match_summary = parsed_ms
        except (OSError, UnicodeDecodeError, ValueError, RecursionError, OverflowError):
            match_summary = None
            match_summary_corrupt = True

    # Load optional authoritative Arm D/E summary, trajectory & resolution files — distinguish MISSING from CORRUPT/DUPLICATE-KEY (`P1-01`, `P1-07`)!
    arm_d_summaries_by_session: dict[str, dict[str, Any]] | None = None
    arm_d_summaries_corrupt = False
    ad_sum_p = sc_dir / "arm_d_summaries.json"
    if ad_sum_p.is_file():
        try:
            raw_ad_s, has_dup_ad = _json_loads_reject_duplicate_keys(ad_sum_p.read_text(encoding="utf-8", errors="strict"))
            if has_dup_ad or not isinstance(raw_ad_s, dict):
                arm_d_summaries_by_session = None
                arm_d_summaries_corrupt = True
            else:
                arm_d_summaries_by_session = raw_ad_s
        except (OSError, UnicodeDecodeError, ValueError, RecursionError, OverflowError):
            arm_d_summaries_by_session = None
            arm_d_summaries_corrupt = True

    arm_e_summaries_by_trajectory: dict[str, dict[str, Any]] | None = None
    arm_e_summaries_corrupt = False
    ae_sum_p = sc_dir / "arm_e_summaries.json"
    if ae_sum_p.is_file():
        try:
            raw_ae_s, has_dup_ae = _json_loads_reject_duplicate_keys(ae_sum_p.read_text(encoding="utf-8", errors="strict"))
            if has_dup_ae or not isinstance(raw_ae_s, dict):
                arm_e_summaries_by_trajectory = None
                arm_e_summaries_corrupt = True
            else:
                arm_e_summaries_by_trajectory = raw_ae_s
        except (OSError, UnicodeDecodeError, ValueError, RecursionError, OverflowError):
            arm_e_summaries_by_trajectory = None
            arm_e_summaries_corrupt = True

    # Hydrate ONLY truly absent (`key not in rec`) `runId`/`scenarioId` on Arm E records with directory context (`P1-07`):
    # explicit foreign `runId="run-OTHER"`, `None`, blank, or non-str are preserved untouched so exact 5-tuple isolation holds!

    def _hydrate_dir_scope(rec_obj: dict[str, Any]) -> dict[str, Any]:
        out = dict(rec_obj)
        if "runId" not in out and dir_run_id:
            out["runId"] = dir_run_id
        if "scenarioId" not in out and sc_id:
            out["scenarioId"] = sc_id
        return out

    hydrated_repro_records: list[dict[str, Any]] = []
    for raw_rep in repro_records:
        if not isinstance(raw_rep, dict):
            continue
        rep_copy = _hydrate_dir_scope(raw_rep)
        if isinstance(rep_copy.get("turn"), dict):
            rep_copy["turn"] = _hydrate_dir_scope(rep_copy["turn"])
        if isinstance(rep_copy.get("reproductionProof"), dict):
            rp_copy = dict(rep_copy["reproductionProof"])
            if isinstance(rp_copy.get("independentMilestone"), dict):
                rp_copy["independentMilestone"] = _hydrate_dir_scope(rp_copy["independentMilestone"])
            if isinstance(rp_copy.get("independentRecoveryEvent"), dict):
                rp_copy["independentRecoveryEvent"] = _hydrate_dir_scope(rp_copy["independentRecoveryEvent"])
            rep_copy["reproductionProof"] = rp_copy
        hydrated_repro_records.append(rep_copy)
    repro_records = hydrated_repro_records

    arm_e_turns_rows, arm_e_turns_corrupt, arm_e_turns_local = _load_scenario_scoped_jsonl_with_audit(root, sc_dir, "arm_e_turns.jsonl", sc_id)
    arm_e_turns_by_trajectory: dict[str, list[dict[str, Any]]] | None = None
    if arm_e_turns_rows or arm_e_turns_corrupt:
        arm_e_turns_by_trajectory = defaultdict(list)
        for et in arm_e_turns_rows:
            tid = _extract_strict_str_id(et, "trajectoryId")
            if not tid:
                continue
            # Reconcile wrapper `et` vs inner `et["turn"]` `trajectoryId` AND 5 scope fields BEFORE directory hydration (`P1-07`):
            # wrapper `runId="run-OTHER"`, invalid wrapper scope, or wrapper-vs-inner `trajectoryId`/scope conflict is NEVER silently overwritten!
            if isinstance(et.get("turn"), dict):
                merged_turn = dict(et["turn"])
                if "trajectoryId" in merged_turn:
                    in_tid = merged_turn["trajectoryId"]
                    if not isinstance(in_tid, str) or not in_tid.strip() or in_tid.strip() != tid:
                        merged_turn["trajectoryId"] = None
                for sf in ("runId", "scenarioId", "sessionId", "timelineId", "timelineEpoch"):
                    if sf not in et:
                        continue
                    w_val = et[sf]
                    if sf == "timelineEpoch":
                        w_valid = _is_valid_safe_step_index(w_val)
                    else:
                        w_valid = isinstance(w_val, str) and bool(w_val.strip())
                    if not w_valid:
                        merged_turn[sf] = w_val
                    elif sf not in merged_turn:
                        merged_turn[sf] = w_val
                    else:
                        in_val = merged_turn[sf]
                        if sf == "timelineEpoch":
                            in_valid = _is_valid_safe_step_index(in_val)
                            conflict = (not in_valid) or (int(in_val) != int(w_val))
                        else:
                            in_valid = isinstance(in_val, str) and bool(in_val.strip())
                            conflict = (not in_valid) or (in_val.strip() != w_val.strip())
                        if conflict:
                            merged_turn[sf] = None
                arm_e_turns_by_trajectory[tid].append(_hydrate_dir_scope(merged_turn))
            else:
                arm_e_turns_by_trajectory[tid].append(_hydrate_dir_scope(et))
        for ce_et in arm_e_turns_corrupt:
            info_et = _analyze_corrupt_jsonl_entry(ce_et, default_run_id=dir_run_id, default_sc_id=sc_id, from_local=arm_e_turns_local)
            if info_et["belongs_to_other_scenario"]:
                continue
            et_located_pats, et_has_unresolved = _recover_scoped_partial_patterns(info_et, allow_wrapper=True)
            if et_located_pats:
                corrupt_arm_e_partial_patterns.update(et_located_pats)
            if info_et["unambiguous_trajectory_id"]:
                corrupt_arm_e_trajectory_ids.add(info_et["unambiguous_trajectory_id"])
                arm_e_turns_by_trajectory[info_et["unambiguous_trajectory_id"]].append(
                    {"_corruptJsonlLine": True, "stepIndex": None, "dispatched": False}
                )
            else:
                et_tids = info_et.get("recovered_trajectory_ids") or []
                for et_tid in et_tids:
                    corrupt_arm_e_trajectory_ids.add(et_tid)
                    arm_e_turns_by_trajectory[et_tid].append(
                        {"_corruptJsonlLine": True, "stepIndex": None, "dispatched": False}
                    )
                et_tids_finite_clean = (
                    bool(et_tids)
                    and not info_et.get("has_invalid_trajectory_id")
                    and not info_et.get("outer_has_invalid_scope")
                    and not info_et.get("wrapper_partial_patterns")
                    and info_et["partial_pattern"][0] == dir_run_id
                    and info_et["partial_pattern"][1] == sc_id
                )
                if (et_has_unresolved or not et_located_pats) and not et_tids_finite_clean:
                    arm_e_input_corrupt_all = True

    # Strict 5-tuple trajectory-scoped Arm E milestone & recovery entity indexes PLUS independent per-scope table activation, 5-dim malformed patterns, & corrupt/dup-key JSONL tainting (`P0`, `P1-07`)!
    arm_e_ms_raw_valid, arm_e_ms_corrupt, arm_e_ms_local = _load_scenario_scoped_jsonl_with_audit(root, sc_dir, "arm_e_milestones.jsonl", sc_id)
    arm_e_ms_rows = [
        _hydrate_dir_scope(m) if isinstance(m, dict) else m
        for m in arm_e_ms_raw_valid
    ]
    arm_e_milestones_by_id: dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] | None = None
    dup_ae_ms_by_scope: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    arm_e_ms_table_scopes: set[tuple[str, str, str, str]] | None = None
    arm_e_ms_malformed_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] | None = None
    if arm_e_ms_rows or arm_e_ms_corrupt:
        arm_e_milestones_by_id = {}
        arm_e_ms_table_scopes = set()
        arm_e_ms_malformed_patterns = set()
        seen_ae_ms_scope: dict[tuple[str, str, str, str, str], int] = Counter()
        for m in arm_e_ms_rows:
            if not isinstance(m, dict):
                arm_e_ms_malformed_patterns.add((None, None, None, None, None))
                continue
            m_sid = _canonical_session_id(m)
            m_tl = _canonical_timeline_key(m)
            m_run = _extract_strict_str_id(m, "runId") if "runId" in m else dir_run_id
            m_sc = _extract_strict_str_id(m, "scenarioId") if "scenarioId" in m else sc_id
            if not m_run or not m_sc or m_sid is None or m_tl is None:
                m_tl_id = _extract_strict_str_id(m, "timelineId") or None
                m_tl_ep = (
                    m["timelineEpoch"]
                    if ("timelineEpoch" in m and _is_valid_safe_step_index(m["timelineEpoch"]))
                    else None
                )
                arm_e_ms_malformed_patterns.add((m_run or None, m_sc or None, m_sid, m_tl_id, m_tl_ep))
                continue
            m_scope4 = (m_run, m_sc, m_sid, m_tl)
            arm_e_ms_table_scopes.add(m_scope4)
            mid = _extract_strict_str_id(m, "milestoneId")
            if not mid:
                continue
            scope_bucket = arm_e_milestones_by_id.setdefault(m_scope4, {})
            ck_m = (*m_scope4, mid)
            seen_ae_ms_scope[ck_m] += 1
            if seen_ae_ms_scope[ck_m] > 1:
                dup_ae_ms_by_scope[m_scope4].add(mid)
                scope_bucket.pop(mid, None)
            else:
                scope_bucket[mid] = m
        for ce_ms in arm_e_ms_corrupt:
            info_ms = _analyze_corrupt_jsonl_entry(ce_ms, default_run_id=dir_run_id, default_sc_id=sc_id, from_local=arm_e_ms_local)
            if info_ms["belongs_to_other_scenario"]:
                continue
            ms_sc4 = info_ms["scope4"]
            if ms_sc4 is not None:
                arm_e_ms_table_scopes.add(ms_sc4)
                arm_e_ms_malformed_patterns.add(info_ms["partial_pattern"])
                for bad_mid in info_ms["milestone_ids"]:
                    dup_ae_ms_by_scope[ms_sc4].add(bad_mid)
                    if ms_sc4 in arm_e_milestones_by_id:
                        arm_e_milestones_by_id[ms_sc4].pop(bad_mid, None)
                pat_r, pat_s, pat_sid, pat_tl_id, pat_tl_ep = info_ms["partial_pattern"]
                arm_e_ms_rows.append(
                    {
                        "_corruptJsonlLine": True,
                        "runId": pat_r,
                        "scenarioId": pat_s,
                        "sessionId": pat_sid,
                        "timelineId": pat_tl_id,
                        "timelineEpoch": pat_tl_ep,
                        "milestoneId": info_ms["milestone_ids"][0] if info_ms["milestone_ids"] else "corrupt_milestone_line",
                        "stepIndex": None,
                    }
                )
            else:
                ms_located_pats, ms_has_unresolved = _recover_scoped_partial_patterns(info_ms, allow_wrapper=True)
                for sp_m in ms_located_pats:
                    arm_e_ms_malformed_patterns.add(sp_m)
                    corrupt_arm_e_partial_patterns.add(sp_m)
                if ms_has_unresolved or not ms_located_pats:
                    arm_e_ms_malformed_patterns.add(info_ms["partial_pattern"])
                    arm_e_input_corrupt_all = True

    arm_e_rec_raw_valid, arm_e_rec_corrupt, arm_e_rec_local = _load_scenario_scoped_jsonl_with_audit(root, sc_dir, "arm_e_recovery_events.jsonl", sc_id)
    arm_e_rec_rows = [
        _hydrate_dir_scope(r) if isinstance(r, dict) else r
        for r in arm_e_rec_raw_valid
    ]
    arm_e_recovery_events_by_id: dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] | None = None
    dup_ae_rec_by_scope: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    arm_e_rec_table_scopes: set[tuple[str, str, str, str]] | None = None
    arm_e_rec_malformed_patterns: set[tuple[str | None, str | None, str | None, str | None, int | None]] | None = None
    if arm_e_rec_rows or arm_e_rec_corrupt:
        arm_e_recovery_events_by_id = {}
        arm_e_rec_table_scopes = set()
        arm_e_rec_malformed_patterns = set()
        seen_ae_rec_scope: dict[tuple[str, str, str, str, str], int] = Counter()
        for r in arm_e_rec_rows:
            if not isinstance(r, dict):
                arm_e_rec_malformed_patterns.add((None, None, None, None, None))
                continue
            r_sid = _canonical_session_id(r)
            r_tl = _canonical_timeline_key(r)
            r_run = _extract_strict_str_id(r, "runId") if "runId" in r else dir_run_id
            r_sc = _extract_strict_str_id(r, "scenarioId") if "scenarioId" in r else sc_id
            if not r_run or not r_sc or r_sid is None or r_tl is None:
                r_tl_id = _extract_strict_str_id(r, "timelineId") or None
                r_tl_ep = (
                    r["timelineEpoch"]
                    if ("timelineEpoch" in r and _is_valid_safe_step_index(r["timelineEpoch"]))
                    else None
                )
                arm_e_rec_malformed_patterns.add((r_run or None, r_sc or None, r_sid, r_tl_id, r_tl_ep))
                continue
            r_scope4 = (r_run, r_sc, r_sid, r_tl)
            arm_e_rec_table_scopes.add(r_scope4)
            rid, all_rids_ae, rid_conflict_ae = _extract_strict_str_ids_all(r, "recoveryEventId", "eventId")
            if not all_rids_ae:
                continue
            scope_bucket_r = arm_e_recovery_events_by_id.setdefault(r_scope4, {})
            if rid_conflict_ae:
                for bad_rid_ae in all_rids_ae:
                    dup_ae_rec_by_scope[r_scope4].add(bad_rid_ae)
                    scope_bucket_r.pop(bad_rid_ae, None)
                continue
            ck_r = (*r_scope4, rid)
            seen_ae_rec_scope[ck_r] += 1
            if seen_ae_rec_scope[ck_r] > 1:
                dup_ae_rec_by_scope[r_scope4].add(rid)
                scope_bucket_r.pop(rid, None)
            else:
                scope_bucket_r[rid] = r
        for ce_rc in arm_e_rec_corrupt:
            info_rc = _analyze_corrupt_jsonl_entry(ce_rc, default_run_id=dir_run_id, default_sc_id=sc_id, from_local=arm_e_rec_local)
            if info_rc["belongs_to_other_scenario"]:
                continue
            rc_sc4 = info_rc["scope4"]
            if rc_sc4 is not None:
                arm_e_rec_table_scopes.add(rc_sc4)
                arm_e_rec_malformed_patterns.add(info_rc["partial_pattern"])
                for bad_rid in info_rc["recovery_ids"]:
                    dup_ae_rec_by_scope[rc_sc4].add(bad_rid)
                    if rc_sc4 in arm_e_recovery_events_by_id:
                        arm_e_recovery_events_by_id[rc_sc4].pop(bad_rid, None)
                pat_r, pat_s, pat_sid, pat_tl_id, pat_tl_ep = info_rc["partial_pattern"]
                arm_e_rec_rows.append(
                    {
                        "_corruptJsonlLine": True,
                        "runId": pat_r,
                        "scenarioId": pat_s,
                        "sessionId": pat_sid,
                        "timelineId": pat_tl_id,
                        "timelineEpoch": pat_tl_ep,
                        "recoveryEventId": info_rc["recovery_ids"][0] if info_rc["recovery_ids"] else "corrupt_recovery_line",
                        "stepIndex": None,
                    }
                )
            else:
                rc_located_pats, rc_has_unresolved = _recover_scoped_partial_patterns(info_rc, allow_wrapper=True)
                for sp_r in rc_located_pats:
                    arm_e_rec_malformed_patterns.add(sp_r)
                    corrupt_arm_e_partial_patterns.add(sp_r)
                if rc_has_unresolved or not rc_located_pats:
                    arm_e_rec_malformed_patterns.add(info_rc["partial_pattern"])
                    arm_e_input_corrupt_all = True

    return export_epistemic_flywheel_streams(
        turns=turns,
        incidents=incidents,
        hypotheses=hypotheses,
        proofs=proofs,
        match_summary=match_summary,
        out_dir=out_dir,
        run_id=dir_run_id,
        scenario_id=sc_id,
        run_dir=root,
        sc_dir=sc_dir,
        forbidden_metadata=forbidden_metadata,
        allowed_epistemic_capabilities=allowed_epistemic_capabilities,
        recovery_events=recovery_events,
        milestones=milestones,
        reproduction_records=repro_records,
        arm_d_summaries_by_session=arm_d_summaries_by_session,
        arm_e_summaries_by_trajectory=arm_e_summaries_by_trajectory,
        arm_e_turns_by_trajectory=dict(arm_e_turns_by_trajectory) if arm_e_turns_by_trajectory is not None else None,
        arm_e_recovery_events_by_id=arm_e_recovery_events_by_id,
        arm_e_milestones_by_id=arm_e_milestones_by_id,
        arm_e_raw_milestone_records=arm_e_ms_rows if arm_e_ms_rows else None,
        arm_e_raw_recovery_records=arm_e_rec_rows if arm_e_rec_rows else None,
        arm_e_tainted_milestone_ids=dict(dup_ae_ms_by_scope) if dup_ae_ms_by_scope else None,
        arm_e_tainted_recovery_ids=dict(dup_ae_rec_by_scope) if dup_ae_rec_by_scope else None,
        arm_e_milestone_table_scopes=arm_e_ms_table_scopes,
        arm_e_milestone_malformed_patterns=arm_e_ms_malformed_patterns,
        arm_e_recovery_table_scopes=arm_e_rec_table_scopes,
        arm_e_recovery_malformed_patterns=arm_e_rec_malformed_patterns,
        logistics_preemption_candidates=logistics_cands,
        arm_d_summaries_corrupt=arm_d_summaries_corrupt,
        match_summary_corrupt=match_summary_corrupt,
        arm_e_summaries_corrupt=arm_e_summaries_corrupt,
        extra_quarantine_texts_by_scope4=dict(extra_quarantine_texts_by_scope4) if extra_quarantine_texts_by_scope4 else None,
        extra_quarantine_texts_by_partial_pattern=dict(extra_quarantine_texts_by_partial_pattern) if extra_quarantine_texts_by_partial_pattern else None,
        global_extra_quarantine_texts=global_extra_quarantine_texts,
        corrupt_input_scopes=corrupt_input_scopes if corrupt_input_scopes else None,
        corrupt_input_partial_patterns=corrupt_input_partial_patterns if corrupt_input_partial_patterns else None,
        corrupt_input_fatal_errors=corrupt_input_fatal_errors,
        extra_tainted_receipt_ids_by_scope2=dict(extra_tainted_receipt_ids_by_scope2) if extra_tainted_receipt_ids_by_scope2 else None,
        extra_raw_sessions=extra_raw_sessions if extra_raw_sessions else None,
        has_unscoped_corrupt_turn_session=has_unscoped_corrupt_turn_session,
        extra_arm_d_tainted_milestone_ids_by_scope4=dict(extra_arm_d_tainted_milestone_ids_by_scope4) if extra_arm_d_tainted_milestone_ids_by_scope4 else None,
        extra_arm_d_tainted_recovery_ids_by_scope4=dict(extra_arm_d_tainted_recovery_ids_by_scope4) if extra_arm_d_tainted_recovery_ids_by_scope4 else None,
        extra_arm_d_tainted_milestone_patterns=extra_arm_d_tainted_milestone_patterns,
        extra_arm_d_tainted_recovery_patterns=extra_arm_d_tainted_recovery_patterns,
        corrupt_arm_e_trajectory_ids=corrupt_arm_e_trajectory_ids if corrupt_arm_e_trajectory_ids else None,
        corrupt_arm_e_partial_patterns=corrupt_arm_e_partial_patterns if corrupt_arm_e_partial_patterns else None,
        arm_e_input_corrupt_all=arm_e_input_corrupt_all,
    )
