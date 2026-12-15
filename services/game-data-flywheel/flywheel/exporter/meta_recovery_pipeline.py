"""Milestone 8 Wave M8-4: Meta-Reflection Supervisor (MRS) Training Flywheel Pipeline.

Provides game-agnostic `R0..R3` recovery incident grading, strict same-context `x`
causal On-Policy DPO construction (`meta_recovery_same_ctx_dpo`), sanitized recovery
SFT extraction (`detoxed_recovery_sft`), legitimate repetition protection sampling
(`legitimate_repetition_guard_sft`), and offline retroactive analysis for legacy
trajectories that predate runtime `metaReflection` logging (e.g., `LHV-1` / `LHV-2`).
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from flywheel.exporter.atomic_sft_packer import (
    _build_raw_turn_user_prompt,
    _extract_forbidden_patterns,
    _extract_raw_turn_goal,
    _format_raw_attempt_reply,
    _link_or_copy,
    _make_sample,
    _render_raw_elements_block_detailed,
    _resolve_raw_surface_mode,
    _resolve_step_screenshot,
    audit_atomic_sample_m2_6,
    build_atomic_system_prompt_v32,
    compress_concise_think,
    detect_reversible_ui_fidget_steps,
    extract_declared_keys_from_prompt,
    extract_grounded_place_ids_from_prompt,
    extract_registered_macros_from_prompt,
    is_verified_goal_completion,
    sanitize_memory_notes_transient_refs,
    strip_legacy_audit_from_reply,
    strip_mrs_overlay_blocks,
    validate_atomic_sft_reply,
)

_NUMERIC_TOKEN_RE = re.compile(r"\b\d+(?::\d+)+\b|\b\d{2,}\b")
_REFUSAL_DIALOG_MARKERS = (
    "不能",
    "无法",
    "不可",
    "禁止",
    "失败",
    "错误",
    "无效",
    "cannot",
    "can't",
    "unable",
    "denied",
    "rejected",
    "invalid",
    "blocked",
    "not allowed",
    "no effect",
)
_GENERIC_MENU_MARKERS = (
    "menu",
    "select",
    "options",
    "choose",
    "菜单",
    "选择",
    "选项",
)
_DISMISS_KEYS = frozenset({"a", "b", "enter", "escape", "space", "z", "x"})
_CONFIRM_KEYS = frozenset({"a", "z", "enter", "return", "space"})
_DIRECTIONAL_KEYS = frozenset(
    {"up", "down", "left", "right", "arrowup", "arrowdown", "arrowleft", "arrowright", "w", "s", "d"}
)
_SKIPPED_PIVOT_OUTCOME_TAGS = frozenset({"dismissed", "no_effect", "rejected"})
_POLICY_BLOCKED_EFFECT_MARKERS = (
    "policy-blocked",
    "policy_blocked",
    "consequence_blocked",
    "live-consequence-blocked",
    "action_blocked",
    "blocked_by_policy",
    "dispatched_false",
    "forbidden_control_blocked",
    "coordinate_hit_unverified",
    "in_place_identity_mutated",
)
_MRS_DIRECTIVE_PREFIXES = (
    "[meta-recovery directive",
    "[mrs directive",
    "[mrs overlay",
    "[recovery overlay",
    "[meta-recovery overlay",
    "recoveryoverlay:",
)
_M83_VERIFIED_TARGET_RE = re.compile(
    r"\[Verified Target:\s*click\s*\(\s*-?\d+\s*,\s*-?\d+\s*\)(?:\s+in\s+\d+x\d+)?\s*px\]",
    re.I,
)
_M83_VERIFIED_KEY_RE = re.compile(
    r"\[Verified Key:\s*press_key\s+[^\]]+\]",
    re.I,
)
_M83_STANDALONE_ANCHOR_PREFIXES = (
    "[verified target:",
    "[verified key:",
)
_HEALTHY_PROGRESS_CLASSIFICATIONS = frozenset({"genuine_slow_progress", "healthy_progress"})
_LOOP_INTERVENTION_CLASSIFICATIONS = frozenset(
    {
        "belief_trap_loop",
        "perceptual_illusion_loop",
        "affordance_misalignment",
        "affordance_misgrounding",
        "navigation_oscillation",
        "resource_or_rule_deadlock",
        "dead_end_requires_backtrack_or_restore",
    }
)
_STEP_PROMPT_RE = re.compile(r"\bStep\s+(\d+)\b")
_HASH_PROMPT_RE = re.compile(r"\bhash=([^\s|]+)")


def normalize_text_for_ngrams(raw: str) -> str:
    """Mirror TS `normalizeTextForNgrams` (NFKC + lowercase + strip Unicode P/S/Z punctuation/symbols/separators)."""
    norm = unicodedata.normalize("NFKC", str(raw or "")).lower()
    out: list[str] = []
    for ch in norm:
        if ch.isspace():
            continue
        cat = unicodedata.category(ch)
        if cat and cat[0] in ("P", "S", "Z"):
            continue
        out.append(ch)
    return "".join(out)


def find_mrs_directive_leaks(text: str) -> list[str]:
    """Return any residual transient `[Meta-Recovery Directive ...]` overlay markers in `text`.

    Persisted `Learned Rules` containing valid M8.3 `[Verified Target: ...]` or `[Verified Key: ...]`
    anchors are intentionally NEVER flagged.
    """
    low = str(text or "").lower()
    if not low:
        return []
    return [pref for pref in _MRS_DIRECTIVE_PREFIXES if pref in low]


def count_m83_verified_anchors(text: str) -> dict[str, int]:
    """Count deterministic M8.3 pixel/key anchors (`[Verified Target: ...]`, `[Verified Key: ...]`) in `text`."""
    raw = str(text or "")
    t_cnt = len(_M83_VERIFIED_TARGET_RE.findall(raw))
    k_cnt = len(_M83_VERIFIED_KEY_RE.findall(raw))
    return {"verified_target": t_cnt, "verified_key": k_cnt, "total": t_cnt + k_cnt}


def extract_persisted_m83_anchors(
    raw_wm: str,
    *,
    retract_keys: set[str] | None = None,
) -> list[str]:
    """Extract canonical persisted M8.3 `[Verified Target: ...]` / `[Verified Key: ...]` anchors after MRS overlay removal (`P2-1`)."""
    cleaned = strip_mrs_overlay_blocks(raw_wm, retract_keys=retract_keys)
    found: list[str] = []
    for ln in cleaned.splitlines():
        for m in _M83_VERIFIED_TARGET_RE.findall(ln):
            found.append(re.sub(r"\s+", " ", m.strip()))
        for m in _M83_VERIFIED_KEY_RE.findall(ln):
            found.append(re.sub(r"\s+", " ", m.strip()))
    return found


def strip_meta_recovery_directives(
    raw_wm: str,
    *,
    retract_keys: set[str] | None = None,
) -> str:
    """Strip runtime `[Meta-Recovery Directive (...)]` multiline overlay blocks & retracted keys (`R2-17` / `M8.3` / `P0-2`)."""
    return strip_mrs_overlay_blocks(raw_wm, retract_keys=retract_keys)


def sha256_text(value: str) -> str:
    """Compute lowercase SHA-256 hex digest of a UTF-8 string (mirrors TS `sha256HexUtf8`)."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def compute_runtime_prompt_sha256(
    *,
    enable_thinking: bool,
    system_prompt: str,
    user_prompt: str,
    images_base64: Sequence[str],
) -> str:
    """1:1 parity with TS `buildAttemptContextTraceFields()` (`stages.ts:586-605`, `V2-10`).

    Uses exact JSON key order `("enableThinking", "system", "user", "imageSha256s")`,
    compact serialization (`separators=(",", ":")`, `ensure_ascii=False`), verbatim unstripped
    `system` / `user` strings, and UTF-8 SHA-256 of each ordered Base64 image string.
    """
    payload = {
        "enableThinking": bool(enable_thinking),
        "system": str(system_prompt),
        "user": str(user_prompt),
        "imageSha256s": [sha256_text(str(img)) for img in images_base64],
    }
    return sha256_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def _is_turn_dispatched_and_allowed(
    turn: dict[str, Any],
    *,
    meta_event: dict[str, Any] | None = None,
    is_shadow_context: bool = False,
) -> tuple[bool, str]:
    """Unified positive-sample admission gate (`R2-15` / `V2-13`): shadow (turn + event), dispatch, receipt, and policy blocks."""
    if not isinstance(turn, dict):
        return False, "invalid_turn"
    if is_shadow_context:
        return False, "shadow_mode_diagnostic_only"
    mr = turn.get("metaReflection")
    if isinstance(mr, dict) and str(mr.get("mode") or "").strip().lower() == "shadow":
        return False, "shadow_mode_diagnostic_only"
    if isinstance(meta_event, dict) and str(meta_event.get("mode") or "").strip().lower() == "shadow":
        return False, "shadow_mode_diagnostic_only"
    if turn.get("dispatched") is not True:
        return False, "not_dispatched"
    if turn.get("receiptClosed") is not True:
        return False, "receipt_not_closed"
    if turn.get("blockedByPolicy") is True:
        return False, "blocked_by_policy"
    unexp = turn.get("unexpectedEffects")
    if isinstance(unexp, list):
        for item in unexp:
            low = str(item or "").strip().lower()
            if any(m in low for m in _POLICY_BLOCKED_EFFECT_MARKERS):
                return False, f"policy_blocked_effect:{low[:48]}"
    return True, "ok"


def _is_distinct_runtime_recovery_start(
    turn: dict[str, Any],
    *,
    cur_ev_id: str,
    cur_req_id: str,
    cur_ov_id: str,
) -> bool:
    """Detect whether a subsequent turn initiates a distinct runtime recovery event (`V2-11` cross-event fence)."""
    mr = turn.get("metaReflection")
    if not isinstance(mr, dict):
        return False
    if str(mr.get("mode") or "").strip().lower() == "shadow":
        return False
    j_ev_id = str(mr.get("activeEventIdAtDecision") or mr.get("recoveryEventId") or mr.get("recoveryIncidentId") or "").strip()
    j_cv = _get_mr_verdict_dict(mr)
    j_req_id = str(j_cv.get("requestId") or "").strip()
    j_ov = mr.get("activeOverlay") if isinstance(mr.get("activeOverlay"), dict) else {}
    j_ov_id = str(j_ov.get("overlayId") or "").strip()

    if j_req_id and j_req_id != cur_req_id:
        return True
    if j_ev_id and j_ev_id != cur_ev_id and j_ev_id != cur_ov_id:
        return True
    if j_ov_id and cur_ov_id and j_ov_id != cur_ov_id and (j_cv or _get_mr_intervention(mr) in ("redirect", "detox", "overlay", "planner_replan", "restore", "cool_edge")):
        return True
    # Explicit new intervention or loop classification verdict without matching current overlay/event ID
    j_cls = _get_mr_classification(j_cv)
    j_int = _get_mr_intervention(mr)
    if (j_cv and j_cls in _LOOP_INTERVENTION_CLASSIFICATIONS) or j_int in ("redirect", "detox", "overlay", "planner_replan", "restore", "cool_edge"):
        same_as_cur = (
            (cur_req_id and j_req_id == cur_req_id)
            or (cur_ev_id and j_ev_id == cur_ev_id)
            or (cur_ov_id and j_ov_id == cur_ov_id)
        )
        if not same_as_cur:
            return True
    return False


def _extract_turn_session_epoch(turn: dict[str, Any], default_session: str = "") -> tuple[str, int | None]:
    """Extract canonical `(sessionId, timelineEpoch)` boundary key with strict integer epoch (`V2-12`).

    Never silently coerces `False`, strings, floats, or invalid types to `0`!
    Returns `(sid, None)` whenever `timelineEpoch` is missing, `None`, `bool`, or non-int (or when
    top-level `turn.timelineEpoch` conflicts with `turn.metaReflection.timelineEpoch`).
    """
    sid = str(turn.get("sessionId") or default_session or "").strip()
    mr = turn.get("metaReflection") if isinstance(turn.get("metaReflection"), dict) else {}
    has_top = "timelineEpoch" in turn and turn.get("timelineEpoch") is not None
    has_mr = "timelineEpoch" in mr and mr.get("timelineEpoch") is not None
    if has_top and has_mr:
        top_ep = turn.get("timelineEpoch")
        mr_ep = mr.get("timelineEpoch")
        if type(top_ep) is int and type(mr_ep) is int and top_ep == mr_ep:
            return sid, top_ep
        return sid, None
    if has_top:
        top_ep = turn.get("timelineEpoch")
        return sid, (top_ep if type(top_ep) is int else None)
    if has_mr:
        mr_ep = mr.get("timelineEpoch")
        return sid, (mr_ep if type(mr_ep) is int else None)
    return sid, None


def _partition_turns_by_session_epoch(
    turns: Sequence[dict[str, Any]],
    default_session: str = "",
) -> list[dict[str, Any]]:
    """Split turns into contiguous `(sessionId, timelineEpoch)` worldline segments (`R2-14`).

    Also starts a new segment if `stepIndex` strictly decreases within the same `(sessionId, epoch)`
    (defensive boundary for legacy concatenated logs without explicit epoch increments).
    """
    segments: list[dict[str, Any]] = []
    cur_seg: dict[str, Any] | None = None
    last_step: int | None = None
    for g_idx, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        sid, epoch = _extract_turn_session_epoch(turn, default_session)
        step_raw = turn.get("stepIndex")
        step_i = int(step_raw) if isinstance(step_raw, int) and not isinstance(step_raw, bool) else None
        step_regressed = (
            cur_seg is not None
            and step_i is not None
            and last_step is not None
            and step_i < last_step
        )
        if (
            cur_seg is None
            or cur_seg["session_id"] != sid
            or cur_seg["timeline_epoch"] != epoch
            or step_regressed
        ):
            cur_seg = {
                "session_id": sid,
                "timeline_epoch": epoch,
                "turns": [],
                "global_indices": [],
            }
            segments.append(cur_seg)
        cur_seg["turns"].append(turn)
        cur_seg["global_indices"].append(g_idx)
        last_step = step_i
    return segments


def _split_signature_focus(sig: str) -> tuple[str, str]:
    s = str(sig or "").strip().lower()
    if "@focus:" in s:
        base, focus = s.split("@focus:", 1)
        return base.strip(), focus.strip()
    return s, ""


def _signatures_match(
    sig_a: str,
    sig_b: str,
    *,
    allow_unfocused_base_match: bool = False,
) -> bool:
    """Focus-aware canonical action signature matcher (`R2-16`).

    - Exact equality -> True.
    - When BOTH signatures carry `@focus:`, requires identical focus target
      (so `press_key:a@focus:战斗` NEVER matches `press_key:a@focus:逃跑`!).
    - When ONLY ONE carries `@focus:` (legacy trace without recorded focus), matches base key
      only if `allow_unfocused_base_match=True`.
    """
    a = str(sig_a or "").strip().lower()
    b = str(sig_b or "").strip().lower()
    if not a or not b or a == "unknown" or b == "unknown":
        return False
    if a == b:
        return True
    base_a, focus_a = _split_signature_focus(a)
    base_b, focus_b = _split_signature_focus(b)
    if base_a != base_b:
        return False
    if focus_a and focus_b:
        return focus_a == focus_b
    if allow_unfocused_base_match and bool(focus_a) != bool(focus_b):
        return True
    return False


def _get_mr_verdict_dict(mr: dict[str, Any]) -> dict[str, Any]:
    """Read runtime `consumedVerdict` (TS `AtomicRawTurnMetaReflection`) or legacy `verdictApplied`."""
    cv = mr.get("consumedVerdict")
    if isinstance(cv, dict):
        return cv
    va = mr.get("verdictApplied")
    if isinstance(va, dict):
        return va
    return {}


def _get_mr_classification(verdict_d: dict[str, Any], meta_event: dict[str, Any] | None = None) -> str:
    """Resolve classification across TS `classification` and legacy `verdict` keys."""
    ev = meta_event if isinstance(meta_event, dict) else {}
    ev_v = ev.get("verdict") if isinstance(ev.get("verdict"), dict) else {}
    for cand in (
        verdict_d.get("classification"),
        verdict_d.get("verdict"),
        ev.get("classification"),
        ev_v.get("classification"),
        ev_v.get("verdict"),
    ):
        txt = str(cand or "").strip().lower()
        if txt:
            return txt
    return ""


def _get_mr_intervention(mr: dict[str, Any]) -> str:
    """Resolve intervention kind across TS `arbitration.intervention` and legacy `intervention`."""
    arb = mr.get("arbitration") if isinstance(mr.get("arbitration"), dict) else {}
    val = str(arb.get("intervention") or mr.get("intervention") or "").strip().lower()
    return val


def _get_mr_incident_id(
    mr: dict[str, Any],
    session_id: str,
    step_idx: int,
    meta_event: dict[str, Any] | None = None,
) -> str:
    """Resolve incident correlation ID across TS `activeEventIdAtDecision` / `activeOverlay.overlayId` / `consumedVerdict.requestId` / `eventId` / legacy `recoveryIncidentId`."""
    ov = mr.get("activeOverlay") if isinstance(mr.get("activeOverlay"), dict) else {}
    cv = mr.get("consumedVerdict") if isinstance(mr.get("consumedVerdict"), dict) else {}
    ev = meta_event if isinstance(meta_event, dict) else {}
    for cand in (
        mr.get("activeEventIdAtDecision"),
        mr.get("recoveryEventId"),
        ov.get("overlayId"),
        ev.get("eventId"),
        ev.get("incidentId"),
        cv.get("requestId"),
        mr.get("recoveryIncidentId"),
    ):
        txt = str(cand or "").strip()
        if txt:
            return txt
    return f"{session_id}:step-{step_idx}"


def _get_mr_retracted_keys(mr: dict[str, Any], meta_event: dict[str, Any] | None = None) -> set[str]:
    """Collect retracted memory keys across TS `retractedMemoryKeys` and legacy `retractMemoryKeys`."""
    out: set[str] = set()
    cv = mr.get("consumedVerdict") if isinstance(mr.get("consumedVerdict"), dict) else {}
    va = mr.get("verdictApplied") if isinstance(mr.get("verdictApplied"), dict) else {}
    ov = mr.get("activeOverlay") if isinstance(mr.get("activeOverlay"), dict) else {}
    ev = meta_event if isinstance(meta_event, dict) else {}
    for src in (
        cv.get("retractedMemoryKeys"),
        cv.get("retractMemoryKeys"),
        va.get("retractMemoryKeys"),
        va.get("retractedMemoryKeys"),
        ov.get("retractedMemoryKeys"),
        ev.get("retractedMemoryKeys"),
        ev.get("retractMemoryKeys"),
    ):
        if isinstance(src, list):
            for k in src:
                ks = str(k or "").strip().lower()
                if ks:
                    out.add(ks)
    return out


def _parse_action_from_raw_output(raw_output: str) -> dict[str, Any] | None:
    body = re.sub(r"<think>[\s\S]*?</think>", "", str(raw_output or ""), flags=re.I).strip()
    if not (body.startswith("{") and body.endswith("}")):
        return None
    try:
        rec = json.loads(body)
    except ValueError:
        return None
    if not isinstance(rec, dict):
        return None
    act = _extract_action_dict(rec)
    return act if act.get("op") else None


def _extract_verifiable_redirect_attempt(turn: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Return the unique runtime-marked `mrs_decision_edge_cooling_redirect` attempt (`R2-18`)."""
    attempts = [a for a in (turn.get("llmAttempts") or []) if isinstance(a, dict)]
    redirect_attempts = [
        a
        for a in attempts
        if str(a.get("phase") or "").strip().lower() == "audit_rejected"
        and isinstance(a.get("rejectionReasons"), list)
        and "mrs_decision_edge_cooling_redirect" in {str(r).strip() for r in a["rejectionReasons"]}
    ]
    if len(redirect_attempts) == 0:
        return None, "missing_redirect_audit_rejected_attempt"
    if len(redirect_attempts) > 1:
        return None, "ambiguous_multiple_redirect_attempts"
    return redirect_attempts[0], None


def _extract_native_redirect_original_proposal(
    turn: dict[str, Any],
    mr: dict[str, Any],
    meta_event: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any] | None, bool]:
    """Resolve `(original_raw_output, original_proposal_payload, derived_from_verified_redirect_attempt)`."""
    ev = meta_event if isinstance(meta_event, dict) else {}
    explicit_prop = mr.get("originalProposal") or ev.get("originalProposal")

    # Prefer the unique runtime-marked redirect attempt (`R2-18`)
    red_att, _ = _extract_verifiable_redirect_attempt(turn)
    if red_att is not None:
        raw_out = str(red_att.get("rawOutput") or "").strip()
        cand_act = _parse_action_from_raw_output(raw_out)
        if cand_act is None and isinstance(red_att.get("parsedDecision"), dict):
            cand_act = _extract_action_dict(red_att["parsedDecision"])
        prop = {"kind": "act", "action": cand_act} if (cand_act and cand_act.get("op")) else (explicit_prop if isinstance(explicit_prop, dict) else None)
        if raw_out:
            return raw_out, prop, True

    # Non-DPO diagnostic/grading fallback for legacy traces carrying explicit `originalProposalRawOutput`
    explicit_raw = str(mr.get("originalProposalRawOutput") or ev.get("originalProposalRawOutput") or "").strip()
    if explicit_raw:
        return explicit_raw, explicit_prop if isinstance(explicit_prop, dict) else None, False

    return "", explicit_prop if isinstance(explicit_prop, dict) else None, False


def char_23gram_multiset(text: str) -> Counter[str]:
    """Build character 2-gram + 3-gram multiset matching MRS Section 3.1 (OCR-jitter resilient)."""
    clean = "".join(ch for ch in str(text or "").lower() if not ch.isspace())
    if not clean:
        return Counter()
    if len(clean) < 2:
        return Counter({clean: 1})
    counts: Counter[str] = Counter()
    for n in (2, 3):
        if len(clean) >= n:
            for i in range(len(clean) - n + 1):
                counts[clean[i : i + n]] += 1
    return counts


def ngram_similarity(a: Counter[str], b: Counter[str]) -> float:
    """Symmetric multiset overlap similarity in `[0.0, 1.0]`."""
    sa = sum(a.values())
    sb = sum(b.values())
    if sa == 0 or sb == 0:
        return 0.0
    ov = sum(min(cnt, b[g]) for g, cnt in a.items() if g in b)
    return (2.0 * float(ov)) / float(sa + sb)


def extract_numeric_tokens(text: str) -> set[str]:
    """Extract significant numeric/timestamp tokens (e.g. `23:15`, `1024`) preserved alongside 2/3-grams."""
    return set(_NUMERIC_TOKEN_RE.findall(str(text or "")))


def compute_text_novelty(
    cur_text: str,
    history_grams: Sequence[Counter[str]],
    *,
    history_numeric_tokens: set[str] | None = None,
) -> float:
    """Compute MRS Section 3.1 multiset novelty `N_i = 1 - max_j overlap(G(x_i), G(x_j)) / |G(x_i)|`.

    Preserves a separate numeric/timestamp token channel so critical password/clock/HP deltas
    are not drowned out by surrounding identical prose.
    """
    cur_g = char_23gram_multiset(cur_text)
    total = sum(cur_g.values())
    if total == 0:
        return 0.0
    non_empty_hist = [h for h in history_grams if h]
    if not non_empty_hist:
        return 1.0
    max_ov = 0.0
    for h in non_empty_hist:
        ov = sum(min(cnt, h[g]) for g, cnt in cur_g.items() if g in h) / float(total)
        if ov > max_ov:
            max_ov = ov
    base_nov = max(0.0, min(1.0, 1.0 - max_ov))
    if history_numeric_tokens is not None:
        cur_nums = extract_numeric_tokens(cur_text)
        if cur_nums and (cur_nums - history_numeric_tokens):
            base_nov = max(base_nov, 0.55)
    return base_nov


def extract_turn_visible_text(
    turn: dict[str, Any],
    *,
    next_turn: dict[str, Any] | None = None,
    side: str = "before",
) -> str:
    """Extract normalized visible text from `observationBefore` or `observationAfter` (with `next_turn` fallback)."""
    if side == "before":
        obs = turn.get("observationBefore") or {}
        blocks = [str(b.get("text") or "").strip() for b in (obs.get("visibleTextBlocks") or []) if isinstance(b, dict)]
        return " ".join(b for b in blocks if b).strip()

    obs_a = turn.get("observationAfter") or {}
    blocks_a = [str(b.get("text") or "").strip() for b in (obs_a.get("visibleTextBlocks") or []) if isinstance(b, dict)]
    diff_a = obs_a.get("diffFromPrevious") or {}
    snippets = [str(s).strip() for s in (diff_a.get("addedTextSnippets") or []) if str(s).strip()]
    joined = " ".join([*(b for b in blocks_a if b), *snippets]).strip()
    if joined:
        return joined
    if isinstance(next_turn, dict):
        return extract_turn_visible_text(next_turn, side="before")
    return ""


def _extract_action_dict(turn_or_payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(turn_or_payload, dict):
        return {}
    if turn_or_payload.get("op"):
        return turn_or_payload
    if isinstance(turn_or_payload.get("action"), dict):
        return turn_or_payload["action"]
    cp = turn_or_payload.get("chosenPayload")
    if isinstance(cp, dict):
        if isinstance(cp.get("action"), dict):
            return cp["action"]
        if cp.get("kind") == "run_macro" and cp.get("macroId"):
            return {"op": "run_macro", "macroId": cp["macroId"]}
    norm = turn_or_payload.get("normalizedAction")
    if isinstance(norm, dict) and norm.get("op"):
        return norm
    return {}


def _extract_focused_target_from_obs(obs: dict[str, Any]) -> str:
    if not isinstance(obs, dict):
        return ""
    ft = obs.get("focusedTarget")
    if isinstance(ft, str) and ft.strip():
        return ft.strip()
    lv2 = obs.get("layerV2")
    if isinstance(lv2, dict):
        foc = lv2.get("focus")
        if isinstance(foc, str) and foc.strip():
            return foc.strip()
        if isinstance(foc, dict):
            for k in ("label", "text", "name", "target"):
                v = foc.get(k)
                if isinstance(v, str) and v.strip():
                    return v.strip()
    return ""


def _resolve_dom_ref_semantic_name(obs: dict[str, Any], ref: str) -> str:
    if not isinstance(obs, dict) or not ref:
        return ""
    ref_l = str(ref).strip().lower()
    for el in obs.get("elements") or ():
        if not isinstance(el, dict):
            continue
        if str(el.get("ref") or "").strip().lower() == ref_l:
            for k in ("name", "label", "text", "ariaLabel"):
                v = str(el.get(k) or "").strip()
                if v:
                    return v
    return ""


def extract_turn_action_signature(
    turn_or_payload: dict[str, Any],
    *,
    obs_before: dict[str, Any] | None = None,
) -> str:
    """TS-aligned canonical action signature (`R2-16` / `mrs.v1` parity).

    1. Prefers runtime-recorded `metaReflection.canonicalActionSignature` (`mrs.v1`) when present.
    2. Mirrors TS `buildCanonicalActionSignature` (`temporal-evidence.ts`):
       - `run_macro` -> `macro:<id>`
       - `wait` -> `wait`
       - `press_key` -> `press_key:<key>@focus:<norm>` on decision hubs with confirm keys & focus, else `press_key:<key>`
       - `click(x,y)` without ref -> `click:xy(<32px>,<32px>)`
       - DOM ref actions -> `<op>:<normalized_semantic_target>` (semantic element name / targetKey / summary)
    """
    if not isinstance(turn_or_payload, dict):
        return "unknown"

    mr = turn_or_payload.get("metaReflection")
    if isinstance(mr, dict):
        native_sig = str(mr.get("canonicalActionSignature") or "").strip()
        if native_sig:
            return native_sig.lower()
    top_native = str(turn_or_payload.get("canonicalActionSignature") or "").strip()
    if top_native:
        return top_native.lower()

    obs = obs_before if isinstance(obs_before, dict) else (
        turn_or_payload.get("observationBefore")
        if isinstance(turn_or_payload.get("observationBefore"), dict)
        else {}
    )
    cp = turn_or_payload.get("chosenPayload") if isinstance(turn_or_payload.get("chosenPayload"), dict) else {}
    act = _extract_action_dict(turn_or_payload)
    op = str(act.get("op") or "").strip().lower()
    if not op:
        return "unknown"

    if op == "run_macro":
        mid = str(act.get("macroId") or cp.get("macroId") or "").strip()
        return f"macro:{normalize_text_for_ngrams(mid) or mid.lower()}" if mid else "macro"

    if op == "wait":
        return "wait"

    if op == "press_key":
        key = str(act.get("key") or "").strip().lower()
        if not key:
            return "press_key"
        if key in _CONFIRM_KEYS and obs:
            foc = _extract_focused_target_from_obs(obs)
            if foc:
                role = str(obs.get("interactionRole") or "").strip().lower()
                vis_txt = " ".join(
                    str(b.get("text") or "").strip()
                    for b in (obs.get("visibleTextBlocks") or [])
                    if isinstance(b, dict)
                ).strip()
                is_hub = (role == "decision_hub") or (not role and _looks_like_menu_hub(vis_txt, obs))
                if is_hub:
                    norm_f = normalize_text_for_ngrams(foc) or foc.strip().lower()
                    return f"press_key:{key}@focus:{norm_f}"
        return f"press_key:{key}"

    if op == "scroll":
        dx = float(act.get("deltaX") or 0)
        dy = float(act.get("deltaY") if act.get("deltaY") is not None else 320)
        explicit_dir = str(act.get("direction") or "").strip().lower()
        if explicit_dir in ("up", "down", "left", "right"):
            direction = explicit_dir
        elif abs(dy) >= abs(dx):
            direction = "down" if dy >= 0 else "up"
        else:
            direction = "right" if dx >= 0 else "left"
        raw_ref = str(act.get("ref") or "").strip()
        sem_name = _resolve_dom_ref_semantic_name(obs, raw_ref) if raw_ref else ""
        raw_t = sem_name or str(cp.get("targetKey") or raw_ref or "viewport").strip() or "viewport"
        return f"scroll:{normalize_text_for_ngrams(raw_t) or 'viewport'}:{direction}"

    if op == "select":
        raw_ref = str(act.get("ref") or "").strip()
        sem_name = _resolve_dom_ref_semantic_name(obs, raw_ref) if raw_ref else ""
        raw_t = sem_name or str(cp.get("targetKey") or raw_ref or "select").strip() or "select"
        norm_t = normalize_text_for_ngrams(raw_t) or raw_t.lower()
        raw_v = str(act.get("value") or "").strip()
        norm_v = normalize_text_for_ngrams(raw_v) or raw_v.lower()
        return f"select:{norm_t}={norm_v}"

    if op == "click" and not act.get("ref") and isinstance(act.get("x"), (int, float)) and isinstance(act.get("y"), (int, float)):
        ax = float(act["x"])
        ay = float(act["y"])
        # Mirror TS `temporal-evidence.ts:535-551`: unique non-ocr non-canvas DOM bbox hit -> semantic click signature
        dom_hits: list[dict[str, Any]] = []
        for el in obs.get("elements") or ():
            if not isinstance(el, dict) or el.get("disabled"):
                continue
            if str(el.get("source") or "").lower() == "ocr":
                continue
            if str(el.get("tag") or "").lower() in ("canvas", "canvas-ocr"):
                continue
            bb = el.get("bbox")
            if isinstance(bb, dict) and all(isinstance(bb.get(k), (int, float)) for k in ("x", "y", "width", "height")):
                if bb["x"] <= ax <= bb["x"] + bb["width"] and bb["y"] <= ay <= bb["y"] + bb["height"]:
                    dom_hits.append(el)
        if len(dom_hits) == 1:
            sole = dom_hits[0]
            label = str(sole.get("name") or "").strip() or str(sole.get("ref") or "").strip()
            if label:
                return f"click:{normalize_text_for_ngrams(label) or label.lower()}"
        bx = int(round(ax / 32.0) * 32)
        by = int(round(ay / 32.0) * 32)
        return f"click:xy({bx},{by})"

    if op == "drag":
        if act.get("fromRef") or act.get("toRef"):
            fn = _resolve_dom_ref_semantic_name(obs, str(act.get("fromRef") or "")) or str(act.get("fromRef") or "")
            tn = _resolve_dom_ref_semantic_name(obs, str(act.get("toRef") or "")) or str(act.get("toRef") or "")
            nf = normalize_text_for_ngrams(fn) or fn.strip().lower()
            nt = normalize_text_for_ngrams(tn) or tn.strip().lower()
            return f"drag:{nf}->{nt}"
        if all(isinstance(act.get(k), (int, float)) for k in ("fromX", "fromY", "toX", "toY")):
            fx = int(round(float(act["fromX"]) / 32.0) * 32)
            fy = int(round(float(act["fromY"]) / 32.0) * 32)
            tx = int(round(float(act["toX"]) / 32.0) * 32)
            ty = int(round(float(act["toY"]) / 32.0) * 32)
            return f"drag:({fx},{fy})->({tx},{ty})"
        return "drag"

    # DOM / pointer semantic target resolution (`click`, `hover`, `type`)
    raw_ref = str(act.get("ref") or "").strip()
    sem_name = _resolve_dom_ref_semantic_name(obs, raw_ref) if raw_ref else ""
    raw_target = (
        sem_name
        or str(cp.get("targetKey") or "").strip()
        or str(cp.get("summary") or "").strip()
        or raw_ref
    )
    norm_target = normalize_text_for_ngrams(raw_target) or raw_target.strip().lower()

    if op == "click":
        # Mirror TS `temporal-evidence.ts:555-557`: canonicalize changing dialogue-line clicks to `click:dialogue_advance`
        obs_role = str(obs.get("interactionRole") or "").strip().lower()
        if obs_role == "dialogue_advance":
            return "click:dialogue_advance"
        if not obs_role and obs:
            # Heuristic parity with TS `classifyInteractionRole`: clicking long dialogue text (e.g. visual novel prose box)
            dom_buttons = [
                e for e in (obs.get("elements") or ())
                if isinstance(e, dict)
                and not e.get("disabled")
                and str(e.get("source") or "").lower() != "ocr"
                and str(e.get("tag") or "").lower() not in ("canvas", "canvas-ocr")
                and len(normalize_text_for_ngrams(str(e.get("name") or ""))) <= 10
            ]
            if len(norm_target) >= 8 and len(dom_buttons) <= 1:
                return "click:dialogue_advance"
            if raw_ref and obs.get("hasCanvas"):
                # OCR-synthesized prose click in bottom dialogue box (`y >= 0.62 * vh`)
                vp_h = float((obs.get("viewport") or {}).get("height") or 720)
                for e in obs.get("elements") or ():
                    if isinstance(e, dict) and str(e.get("ref") or "").strip().lower() == raw_ref.lower():
                        bb = e.get("bbox")
                        if (
                            isinstance(bb, dict)
                            and isinstance(bb.get("y"), (int, float))
                            and float(bb["y"]) >= 0.60 * vp_h
                            and (str(e.get("source") or "").lower() == "ocr" or str(e.get("tag") or "").lower() == "canvas-ocr" or len(norm_target) >= 6)
                        ):
                            return "click:dialogue_advance"
                        break
        if norm_target:
            return f"click:{norm_target}"
        return "click"

    if op == "hover":
        if norm_target:
            return f"hover:{norm_target}"
        if isinstance(act.get("x"), (int, float)) and isinstance(act.get("y"), (int, float)):
            bx = int(round(float(act["x"]) / 32.0) * 32)
            by = int(round(float(act["y"]) / 32.0) * 32)
            return f"hover:xy({bx},{by})"
        return "hover"

    if op == "type":
        txt_n = normalize_text_for_ngrams(str(act.get("text") or ""))[:24]
        return f"type:{norm_target}:{txt_n}" if norm_target else f"type:{txt_n}"

    return f"{op}:{norm_target}" if norm_target else op


def compute_memory_echo_concentration(turns_window: Sequence[dict[str, Any]]) -> float:
    """Compute Simpson echo-chamber concentration `B_W = sum(n_j*(n_j-1)) / (N*(N-1))` over written memory notes."""
    clusters: list[tuple[Counter[str], int]] = []
    total_notes = 0
    for turn in turns_window:
        notes = turn.get("memoryNotesWritten") or []
        if not isinstance(notes, list):
            continue
        for note in notes:
            if not isinstance(note, dict):
                continue
            fact = str(note.get("fact") or "").strip()
            if not fact:
                continue
            g = char_23gram_multiset(fact)
            if not g:
                continue
            total_notes += 1
            placed = False
            for idx, (cg, cnt) in enumerate(clusters):
                if ngram_similarity(g, cg) >= 0.55:
                    clusters[idx] = (cg, cnt + 1)
                    placed = True
                    break
            if not placed:
                clusters.append((g, 1))
    if total_notes < 2:
        return 0.0
    num = sum(cnt * (cnt - 1) for _, cnt in clusters)
    den = total_notes * (total_notes - 1)
    return float(num) / float(den) if den > 0 else 0.0


def _looks_like_refusal_prompt(text: str, obs: dict[str, Any]) -> bool:
    low = str(text or "").lower()
    if any(tok in low for tok in _REFUSAL_DIALOG_MARKERS):
        return True
    return bool(obs.get("hasActiveDialog"))


def _hub_structural_score(text: str, obs: dict[str, Any]) -> int:
    """Compute a 100% game-agnostic structural Hub complexity score (multi-option menu vs transient single prompt).

    Uses strictly universal UI topology signals:
    - Explicit cursor focus (`layerV2.focus`)
    - Non-modal enabled interactive controls (`len(enabled_elements) >= 2`)
    - 2D multi-column / multi-option OCR block grid (`layerV2.ocrBlocks` sharing a horizontal row across disjoint columns)
    - High short-token choice density or generic system menu markers (`menu/select/options/choose`)
    """
    if not isinstance(obs, dict):
        obs = {}
    if obs.get("hasActiveDialog"):
        return 0
    score = 0
    lv2 = obs.get("layerV2") if isinstance(obs.get("layerV2"), dict) else {}
    if lv2.get("focus"):
        score += 2

    elems = [e for e in (obs.get("elements") or []) if isinstance(e, dict) and not e.get("disabled")]
    if len(elems) >= 2:
        score += 3

    # 2D OCR grid geometry (game-agnostic: side-by-side option columns on the same vertical row!)
    ocr_blocks = [b for b in (lv2.get("ocrBlocks") or []) if isinstance(b, dict) and isinstance(b.get("bbox"), (list, tuple)) and len(b["bbox"]) == 4]
    if ocr_blocks:
        by_zone: dict[str, list[dict[str, Any]]] = {}
        for b in ocr_blocks:
            z = str(b.get("zone") or "default").strip().lower()
            by_zone.setdefault(z, []).append(b)
        max_row_col_pairs = 0
        max_short_blocks_in_zone = 0
        for z_blocks in by_zone.values():
            short_cnt = sum(1 for b in z_blocks if 1 <= len(str(b.get("text") or "").strip()) <= 8)
            max_short_blocks_in_zone = max(max_short_blocks_in_zone, short_cnt)
            pairs = 0
            for i in range(len(z_blocks)):
                x1a, y1a, x2a, y2a = (float(v) for v in z_blocks[i]["bbox"])
                cxa = (x1a + x2a) / 2.0
                for j in range(i + 1, len(z_blocks)):
                    x1b, y1b, x2b, y2b = (float(v) for v in z_blocks[j]["bbox"])
                    cxb = (x1b + x2b) / 2.0
                    # Vertical overlap + horizontally separated columns => 2D multi-option layout
                    v_overlap = min(y2a, y2b) - max(y1a, y1b)
                    min_h = max(1e-4, min(y2a - y1a, y2b - y1b))
                    if v_overlap >= 0.35 * min_h and abs(cxa - cxb) >= 0.15:
                        pairs += 1
            max_row_col_pairs = max(max_row_col_pairs, pairs)
        if max_row_col_pairs >= 1:
            score += 2
        if max_short_blocks_in_zone >= 3:
            score += 2
    else:
        # Lightweight text-layout fallback when neither DOM elements nor `layerV2.ocrBlocks` are present
        toks = [t for t in re.split(r"\s+", str(text or "").strip()) if t]
        short_toks = [t for t in toks if len(t) <= 6]
        if len(short_toks) >= 4 and not any(tok in str(text or "").lower() for tok in _REFUSAL_DIALOG_MARKERS):
            score += 2

    low = str(text or "").lower()
    if any(tok in low for tok in _GENERIC_MENU_MARKERS):
        score += 1
    return score


def _looks_like_menu_hub(text: str, obs: dict[str, Any]) -> bool:
    return _hub_structural_score(text, obs) >= 2


def is_necessary_popup_dismissal_turn(
    turn: dict[str, Any],
    *,
    prev_turn: dict[str, Any] | None = None,
    next_turn: dict[str, Any] | None = None,
) -> bool:
    """Detect Axiom IV necessary refusal-popup dismissal actions that MUST NOT be penalized as dead-loop errors."""
    mr = turn.get("metaReflection") if isinstance(turn.get("metaReflection"), dict) else {}
    if mr.get("isNecessaryDismissAction") is True:
        return True
    if str(mr.get("semanticOutcomeTag") or "").strip().lower() == "dismissed":
        return True
    if str(mr.get("semanticOutcome") or "").strip().lower() == "dismissed_to_hub":
        return True

    obs_b = turn.get("observationBefore") or {}
    txt_b = extract_turn_visible_text(turn, side="before")
    act = _extract_action_dict(turn)
    op = str(act.get("op") or "").strip().lower()
    is_dismiss_input = (
        (op == "press_key" and str(act.get("key") or "").strip().lower() in _DISMISS_KEYS)
        or op == "click"
    )
    if not is_dismiss_input:
        return False

    obs_after_eff = (next_turn.get("observationBefore") if isinstance(next_turn, dict) else None) or (turn.get("observationAfter") or {})
    txt_after = extract_turn_visible_text(turn, next_turn=next_turn, side="after")

    # Path 1: Explicit refusal/dialog markers dismissing back to hub or clearing active dialog
    if _looks_like_refusal_prompt(txt_b, obs_b):
        if obs_b.get("hasActiveDialog") and not obs_after_eff.get("hasActiveDialog"):
            return True
        if txt_after and not any(tok in txt_after.lower() for tok in _REFUSAL_DIALOG_MARKERS):
            if _looks_like_menu_hub(txt_after, obs_after_eff):
                return True
            if isinstance(prev_turn, dict):
                prev_txt = extract_turn_visible_text(prev_turn, side="before")
                if prev_txt and ngram_similarity(char_23gram_multiset(prev_txt), char_23gram_multiset(txt_after)) >= 0.70:
                    return True

    # Path 2 (OCR-jitter resilient, 100% game-agnostic Axiom IV structural check):
    # Transient lower-complexity message prompt `B` sandwiched inside a 2-step `Hub A -> Prompt B -> Hub A` cycle.
    if isinstance(prev_turn, dict) and txt_b and txt_after:
        prev_obs = prev_turn.get("observationBefore") or {}
        prev_txt = extract_turn_visible_text(prev_turn, side="before")
        prev_score = _hub_structural_score(prev_txt, prev_obs)
        cur_score = _hub_structural_score(txt_b, obs_b)
        after_score = _hub_structural_score(txt_after, obs_after_eff)
        if prev_txt and prev_score >= 2 and after_score >= 2 and cur_score < min(prev_score, after_score):
            g_prev = char_23gram_multiset(prev_txt)
            g_cur = char_23gram_multiset(txt_b)
            g_after = char_23gram_multiset(txt_after)
            if ngram_similarity(g_prev, g_after) >= 0.68 and ngram_similarity(g_cur, g_after) < 0.65:
                return True

    return False


def _extract_turn_score(ev: Any) -> float | None:
    if not isinstance(ev, dict):
        return None
    for k in ("objectiveScore", "score", "myScore"):
        v = ev.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def _extract_turn_milestone_tuple(ev: Any) -> tuple[int, int]:
    if not isinstance(ev, dict):
        return (0, 0)
    m = ev.get("milestonesCompleted")
    c = ev.get("chapterIndex")
    m_i = int(m) if isinstance(m, (int, float)) and not isinstance(m, bool) else 0
    c_i = int(c) if isinstance(c, (int, float)) and not isinstance(c, bool) else 0
    return (m_i, c_i)


def _extract_turn_place_id(obs: Any) -> str:
    if not isinstance(obs, dict):
        return ""
    return str(obs.get("placeId") or obs.get("advisoryPlaceId") or "").strip().lower()


def analyze_trajectory_offline_mrs(
    turns: Sequence[dict[str, Any]],
    *,
    window_size: int = 12,
    novelty_dead_loop_max: float = 0.25,
    novelty_slow_progress_min: float = 0.45,
    recurrence_dead_loop_min: float = 0.60,
    dominant_action_min: float = 0.50,
) -> dict[str, Any]:
    """Run game-agnostic offline MRS signal analysis across a trajectory (supports traces without `metaReflection`)."""
    n = len(turns)
    texts: list[str] = []
    grams: list[Counter[str]] = []
    novelties: list[float] = []
    action_sigs: list[str] = []
    hist_nums: set[str] = set()

    for idx, t in enumerate(turns):
        txt = extract_turn_visible_text(t, side="before")
        texts.append(txt)
        g = char_23gram_multiset(txt)
        cur_se = _extract_turn_session_epoch(t)
        # Never compute novelty across a (sessionId, timelineEpoch) boundary (`R2-14`)
        same_hist_grams: list[Counter[str]] = []
        same_hist_nums: set[str] = set()
        for prev_i in range(max(0, idx - window_size), idx):
            if _extract_turn_session_epoch(turns[prev_i]) == cur_se:
                same_hist_grams.append(grams[prev_i])
                same_hist_nums |= extract_numeric_tokens(texts[prev_i])
        nov = compute_text_novelty(txt, same_hist_grams, history_numeric_tokens=same_hist_nums)
        novelties.append(nov)
        grams.append(g)
        hist_nums |= extract_numeric_tokens(txt)
        action_sigs.append(extract_turn_action_signature(t))

    fidget_map = detect_reversible_ui_fidget_steps(turns)
    dead_loop_indices: set[int] = set()
    necessary_dismissal_indices: set[int] = set()
    genuine_slow_progress_indices: set[int] = set()
    legitimate_wait_indices: set[int] = set()
    offline_recovery_candidates: list[int] = []
    dominant_sig_by_index: dict[int, str] = {}

    for i in range(n):
        cur_se = _extract_turn_session_epoch(turns[i])
        prev_t = turns[i - 1] if (i > 0 and _extract_turn_session_epoch(turns[i - 1]) == cur_se) else None
        next_t = turns[i + 1] if (i + 1 < n and _extract_turn_session_epoch(turns[i + 1]) == cur_se) else None

        if is_necessary_popup_dismissal_turn(turns[i], prev_turn=prev_t, next_turn=next_t):
            necessary_dismissal_indices.add(i)

        # Sliding window period-p recurrence & novelty check (MRS Section 3.1), scoped to same (sessionId, timelineEpoch)
        w_indices = [k for k in range(max(0, i - window_size + 1), i + 1) if _extract_turn_session_epoch(turns[k]) == cur_se]
        if len(w_indices) >= 7:
            w_novs = [novelties[k] for k in w_indices if grams[k]]
            mean_nov = (sum(w_novs) / float(len(w_novs))) if w_novs else 0.0
            sig_counts = Counter(action_sigs[k] for k in w_indices)
            dom_sig, dom_cnt = sig_counts.most_common(1)[0]
            dominant_sig_by_index[i] = dom_sig
            d_w = float(dom_cnt) / float(len(w_indices))

            # Check if objective score or milestones advanced within this window
            w_scores = [s for k in w_indices for s in (_extract_turn_score(turns[k].get("evalBefore")), _extract_turn_score(turns[k].get("evalAfter"))) if s is not None]
            score_grew = len(w_scores) >= 2 and max(w_scores) > min(w_scores)
            w_miles = [_extract_turn_milestone_tuple(turns[k].get("evalAfter")) for k in w_indices]
            milestone_grew = len(w_miles) >= 2 and max(w_miles) > min(w_miles)

            max_r = 0.0
            for period in range(1, min(8, len(w_indices) // 2) + 1):
                matches = 0
                total_pairs = 0
                for pos in range(period, len(w_indices)):
                    u = w_indices[pos]
                    v = w_indices[pos - period]
                    total_pairs += 1
                    if _signatures_match(action_sigs[u], action_sigs[v]):
                        if grams[u] and grams[v]:
                            if ngram_similarity(grams[u], grams[v]) >= 0.72:
                                matches += 1
                        else:
                            hu = str((turns[u].get("observationBefore") or {}).get("surfaceHash") or "")
                            hv = str((turns[v].get("observationBefore") or {}).get("surfaceHash") or "")
                            if hu and hu == hv:
                                matches += 1
                if total_pairs > 0:
                    max_r = max(max_r, float(matches) / float(total_pairs))

            if (
                max_r >= recurrence_dead_loop_min
                and mean_nov < novelty_dead_loop_max
                and d_w >= dominant_action_min
                and not score_grew
                and not milestone_grew
            ):
                if i not in necessary_dismissal_indices:
                    dead_loop_indices.add(i)

        # Legitimate slow progress (e.g., LHV-2 continuous dialogue reading)
        if i >= 2 and i not in dead_loop_indices and i not in fidget_map:
            recent_sigs = [action_sigs[k] for k in range(max(0, i - 4), i + 1) if _extract_turn_session_epoch(turns[k]) == cur_se]
            same_sig_cnt = sum(1 for s in recent_sigs if _signatures_match(s, action_sigs[i]))
            if same_sig_cnt >= 3 and action_sigs[i] != "unknown":
                if grams[i] and novelties[i] >= novelty_slow_progress_min:
                    genuine_slow_progress_indices.add(i)
                elif action_sigs[i] == "wait":
                    # Legitimate wait: numeric HUD / wave / DP resource advanced across adjacent frames
                    cur_nums = extract_numeric_tokens(texts[i])
                    nxt_txt = extract_turn_visible_text(turns[i], next_turn=next_t, side="after")
                    nxt_nums = extract_numeric_tokens(nxt_txt)
                    if cur_nums and nxt_nums and nxt_nums != cur_nums:
                        legitimate_wait_indices.add(i)

        # Offline recovery pivot candidate: prior steps in dead_loop (same worldline), current step breaks away with a new action!
        if i >= 7 and i not in necessary_dismissal_indices:
            recent_dead = sum(
                1
                for k in range(max(0, i - 6), i)
                if k in dead_loop_indices and _extract_turn_session_epoch(turns[k]) == cur_se
            )
            prev_dom = dominant_sig_by_index.get(i - 1, "") if prev_t is not None else ""
            if recent_dead >= 3 and prev_dom and not _signatures_match(action_sigs[i], prev_dom) and action_sigs[i] != "unknown":
                offline_recovery_candidates.append(i)

    return {
        "turn_count": n,
        "novelties": novelties,
        "action_sigs": action_sigs,
        "dead_loop_indices": sorted(dead_loop_indices),
        "necessary_dismissal_indices": sorted(necessary_dismissal_indices),
        "genuine_slow_progress_indices": sorted(genuine_slow_progress_indices),
        "legitimate_wait_indices": sorted(legitimate_wait_indices),
        "offline_recovery_candidates": offline_recovery_candidates,
        "dominant_sig_by_index": dominant_sig_by_index,
    }


def grade_meta_recovery_incident(
    turns: Sequence[dict[str, Any]],
    *,
    incident_index: int,
    meta_event: dict[str, Any] | None = None,
    followup_window: tuple[int, int] = (8, 12),
    novelty_threshold: float = 0.45,
    pre_baseline_anchor_index: int | None = None,
    evidence_end_index: int | None = None,
) -> dict[str, Any]:
    """Grade a meta-recovery intervention into `R0` | `R1` | `R2` | `R3` using objective post-intervention evidence.

    - `R0`: Surface flicker only, shadow mode, un-dispatched/policy-blocked, OR immediate/delayed relapse back into the failed branch. NEVER allowed in SFT/DPO.
    - `R1`: Focus shift / left original UI without further progress (or explicit runtime `R1` ceiling). Diagnostic only.
    - `R2`: Escaped failed loop with zero relapse over the observation window (`8..12` steps). Secondary SFT candidate.
    - `R3`: Escaped failed loop AND achieved independent verifiable progress (objective score/milestone/verified win,
      new scene/place/phase transition, or sustained high semantic novelty). Primary SFT & same-context DPO candidate.
    """
    n = len(turns)
    if incident_index < 0 or incident_index >= n:
        return {
            "grade": "R0",
            "relapsed": False,
            "left_failed_loop": False,
            "verified_progress": False,
            "progress_signals": [],
            "followup_steps_checked": 0,
            "reason": "invalid_incident_index",
            "allow_sft": False,
            "allow_primary_sft": False,
            "allow_dpo_chosen": False,
        }

    min_w = max(2, int(followup_window[0]))
    max_w = max(min_w, int(followup_window[1]))
    cur_turn = turns[incident_index]
    cur_sid, cur_epoch = _extract_turn_session_epoch(cur_turn)
    mr = cur_turn.get("metaReflection") if isinstance(cur_turn.get("metaReflection"), dict) else {}

    # Strict sessionId + timelineEpoch validation on linked `meta_event` (`R2-14` / `V2-12`)
    eff_event = meta_event if isinstance(meta_event, dict) else None
    if eff_event is not None and not _event_matches_session_epoch(eff_event, cur_sid, cur_epoch):
        eff_event = None

    verdict_applied = _get_mr_verdict_dict(mr)
    ev_verdict = (eff_event or {}).get("verdict") if isinstance((eff_event or {}).get("verdict"), dict) else {}

    rejected_branch_id = str(
        verdict_applied.get("rejectedBranchId")
        or ev_verdict.get("rejectedBranchId")
        or ""
    ).strip()

    # R2-15 / V2-13 Check: Shadow mode (turn OR event), un-dispatched, unclosed-receipt, or policy-blocked actions
    disp_ok, disp_reason = _is_turn_dispatched_and_allowed(cur_turn, meta_event=eff_event)
    if not disp_ok:
        return {
            "grade": "R0",
            "relapsed": False,
            "left_failed_loop": False,
            "verified_progress": False,
            "progress_signals": [],
            "followup_steps_checked": 0,
            "reason": disp_reason,
            "allow_sft": False,
            "allow_primary_sft": False,
            "allow_dpo_chosen": False,
        }

    # R2-15 Check 3: Explicit runtime R0/relapsed/failed AND explicit runtime R1 ceiling BEFORE progress_signals!
    explicit_outcome = str((eff_event or {}).get("outcome") or mr.get("outcome") or "").strip().lower()
    explicit_grade = str(
        mr.get("recoveryGrade")
        or (eff_event or {}).get("outcomeGrade")
        or (eff_event or {}).get("recoveryGrade")
        or ""
    ).strip().upper()
    if explicit_outcome in ("relapsed", "failed") or mr.get("relapsed") is True or explicit_grade == "R0":
        return {
            "grade": "R0",
            "relapsed": explicit_outcome == "relapsed" or bool(mr.get("relapsed")),
            "left_failed_loop": False,
            "verified_progress": False,
            "progress_signals": [],
            "followup_steps_checked": 0,
            "reason": f"explicit_{explicit_outcome or explicit_grade.lower() or 'relapsed'}",
            "allow_sft": False,
            "allow_primary_sft": False,
            "allow_dpo_chosen": False,
        }
    if explicit_grade == "R1":
        return {
            "grade": "R1",
            "relapsed": False,
            "left_failed_loop": True,
            "verified_progress": False,
            "progress_signals": [],
            "followup_steps_checked": 0,
            "reason": "explicit_r1_runtime_ceiling",
            "allow_sft": False,
            "allow_primary_sft": False,
            "allow_dpo_chosen": False,
        }

    # Build pre-incident loop baseline strictly within the same (sessionId, timelineEpoch) worldline (`R2-14`)
    anchor_idx = min(incident_index, pre_baseline_anchor_index) if pre_baseline_anchor_index is not None else incident_index
    pre_start = max(0, anchor_idx - 12)
    pre_turns_rev: list[dict[str, Any]] = []
    for j in range(incident_index, pre_start - 1, -1):
        if _extract_turn_session_epoch(turns[j]) != (cur_sid, cur_epoch):
            break
        pre_turns_rev.append(turns[j])
    pre_turns = list(reversed(pre_turns_rev))
    pre_texts = [extract_turn_visible_text(t, side="before") for t in pre_turns]
    pre_grams = [char_23gram_multiset(txt) for txt in pre_texts if txt.strip()]
    pre_nums: set[str] = set()
    for txt in pre_texts:
        pre_nums |= extract_numeric_tokens(txt)
    pre_places = {_extract_turn_place_id(t.get("observationBefore")) for t in pre_turns} - {""}
    pre_hashes = {str((t.get("observationBefore") or {}).get("surfaceHash") or "").strip() for t in pre_turns} - {""}

    # Unify failed signature priority with `select_verified_recovery_pivot` (`V2-11`):
    # Prefer event-level `cooledActionSignature` (preserving `@focus:` precision) before falling back to `orig_prop`.
    failed_sig = str((eff_event or {}).get("cooledActionSignature") or "").strip().lower()
    if not failed_sig or failed_sig == "unknown":
        _, orig_prop, _ = _extract_native_redirect_original_proposal(cur_turn, mr, eff_event)
        failed_sig = (
            extract_turn_action_signature(orig_prop, obs_before=cur_turn.get("observationBefore"))
            if isinstance(orig_prop, dict)
            else ""
        )
    if not failed_sig or failed_sig == "unknown":
        pre_sigs = [extract_turn_action_signature(t) for t in pre_turns[:-1]]
        if pre_sigs:
            failed_sig = Counter(pre_sigs).most_common(1)[0][0]
    exec_sig = extract_turn_action_signature(cur_turn)

    # Resolve followup slice strictly within the SAME (sessionId, timelineEpoch) worldline
    # AND bounded by `evidence_end_index` / next distinct runtime recovery event (`R2-14` / `V2-11`)
    ev_limit = min(n - 1, evidence_end_index) if evidence_end_index is not None else (n - 1)
    cur_ev_id = str(
        (eff_event or {}).get("eventId")
        or (eff_event or {}).get("incidentId")
        or mr.get("activeEventIdAtDecision")
        or mr.get("recoveryEventId")
        or mr.get("recoveryIncidentId")
        or ""
    ).strip()
    cur_req_id = str(verdict_applied.get("requestId") or "").strip()
    cur_ov = mr.get("activeOverlay") if isinstance(mr.get("activeOverlay"), dict) else {}
    cur_ov_id = str(cur_ov.get("overlayId") or "").strip()

    followup: list[tuple[int, dict[str, Any]]] = []
    if isinstance((eff_event or {}).get("followupStepIndices"), list) and (eff_event or {})["followupStepIndices"]:
        step_map: dict[int, tuple[int, dict[str, Any]]] = {}
        for j in range(incident_index + 1, ev_limit + 1):
            if _extract_turn_session_epoch(turns[j]) != (cur_sid, cur_epoch):
                break
            if _is_distinct_runtime_recovery_start(turns[j], cur_ev_id=cur_ev_id, cur_req_id=cur_req_id, cur_ov_id=cur_ov_id):
                break
            s_num = int(turns[j].get("stepIndex") or (j + 1))
            step_map.setdefault(s_num, (j, turns[j]))
        for s_idx in (eff_event or {})["followupStepIndices"]:
            if isinstance(s_idx, int) and s_idx in step_map and step_map[s_idx][0] > incident_index:
                followup.append(step_map[s_idx])
    if not followup:
        end_idx = min(ev_limit + 1, incident_index + 1 + max_w)
        for j in range(incident_index + 1, end_idx):
            if _extract_turn_session_epoch(turns[j]) != (cur_sid, cur_epoch):
                break
            if _is_distinct_runtime_recovery_start(turns[j], cur_ev_id=cur_ev_id, cur_req_id=cur_req_id, cur_ov_id=cur_ov_id):
                break
            followup.append((j, turns[j]))

    # Baseline score/milestone right before recovery action
    base_score = _extract_turn_score(cur_turn.get("evalBefore"))
    base_miles = _extract_turn_milestone_tuple(cur_turn.get("evalBefore"))
    cur_hash_b = str((cur_turn.get("observationBefore") or {}).get("surfaceHash") or "").strip()
    cur_hash_a = str((cur_turn.get("observationAfter") or {}).get("surfaceHash") or "").strip()
    cur_text_b = extract_turn_visible_text(cur_turn, side="before")
    cur_text_a = extract_turn_visible_text(
        cur_turn,
        next_turn=followup[0][1] if followup else None,
        side="after",
    )
    cur_gram_b = char_23gram_multiset(cur_text_b)
    cur_gram_a = char_23gram_multiset(cur_text_a)

    # Determine whether recovery action actually departed from the failed action/state (`R2-16` focus-aware)
    action_changed = bool(exec_sig and exec_sig != "unknown" and not _signatures_match(exec_sig, failed_sig))
    text_departed_step0 = bool(cur_gram_a and cur_gram_b and ngram_similarity(cur_gram_a, cur_gram_b) < 0.72)
    hash_changed_step0 = bool(cur_hash_b and cur_hash_a and cur_hash_a != cur_hash_b and cur_hash_a not in pre_hashes)
    left_failed_loop = bool(action_changed or text_departed_step0)

    # Focus-shift helper: when a directional key shifts focus off an unfocused confirm-key failure (`press_key:a`),
    # pressing the confirm key immediately afterward (offsets 1..2) may be committing the NEWLY focused target!
    exec_base, _ = _split_signature_focus(exec_sig)
    failed_base, failed_focus = _split_signature_focus(failed_sig)
    is_directional_focus_shift = (
        exec_base.startswith("press_key:") and exec_base.split(":", 1)[1] in _DIRECTIONAL_KEYS
    )
    failed_is_unfocused_confirm = (
        (not failed_focus)
        and failed_base.startswith("press_key:")
        and failed_base.split(":", 1)[1] in _CONFIRM_KEYS
    )

    # Inspect followup window for relapse AND independent verifiable progress!
    relapsed = False
    relapse_reason = ""
    relapse_hits = 0
    pending_confirm_after_shift = False
    refusal_after_pending_confirm = False
    returned_to_pre_after_refusal = False
    progress_signals: list[str] = []
    high_novelty_steps = 0
    distinct_departed_steps = 0
    active_changed_steps = 0
    seen_followup_grams: list[Counter[str]] = []

    # Check immediate completion or score jump on the recovery turn itself (`R2-15` strict baseline guard)
    if is_verified_goal_completion(cur_turn):
        progress_signals.append("verified_goal_completion")
    cur_score_a = _extract_turn_score(cur_turn.get("evalAfter"))
    if base_score is not None and cur_score_a is not None and cur_score_a > base_score:
        progress_signals.append("score_advanced")
    if _extract_turn_milestone_tuple(cur_turn.get("evalAfter")) > base_miles:
        progress_signals.append("milestone_advanced")

    for step_offset, (f_idx, f_turn) in enumerate(followup, start=1):
        f_mr = f_turn.get("metaReflection") if isinstance(f_turn.get("metaReflection"), dict) else {}
        f_verdict = _get_mr_verdict_dict(f_mr)
        f_branch = str(f_verdict.get("rejectedBranchId") or "").strip()
        if rejected_branch_id and f_branch == rejected_branch_id:
            relapsed = True
            relapse_reason = f"same_rejected_branch_retriggered_at_offset_{step_offset}"
            break
        if str(f_mr.get("outcome") or "").strip().lower() == "relapsed" or str(f_mr.get("recoveryGrade") or "").upper() == "R0":
            relapsed = True
            relapse_reason = f"followup_marked_relapsed_at_offset_{step_offset}"
            break

        f_obs_b = f_turn.get("observationBefore") or {}
        f_txt = extract_turn_visible_text(f_turn, side="before")
        f_gram = char_23gram_multiset(f_txt)
        f_sig = extract_turn_action_signature(f_turn)
        f_place = _extract_turn_place_id(f_obs_b)

        max_pre_sim = max((ngram_similarity(f_gram, pg) for pg in pre_grams), default=0.0) if f_gram else 0.0
        in_pre_text_cluster = bool(f_gram and pre_grams and max_pre_sim >= 0.72)
        in_pre_hash_cluster = bool(
            not f_gram
            and str(f_obs_b.get("surfaceHash") or "").strip() in pre_hashes
        )
        in_pre_cluster = in_pre_text_cluster or in_pre_hash_cluster

        if pending_confirm_after_shift:
            if _looks_like_refusal_prompt(f_txt, f_obs_b):
                refusal_after_pending_confirm = True
            elif refusal_after_pending_confirm and in_pre_cluster:
                returned_to_pre_after_refusal = True

        # Focus-aware relapse matching (`R2-16`):
        # - Both qualified (`press_key:a@focus:战斗` vs `press_key:a@focus:逃跑`) -> strict focus match!
        # - One qualified vs one legacy bare `press_key:a` -> allow base match unless focus was shifted!
        sig_matches_failed = bool(
            failed_sig
            and _signatures_match(
                f_sig,
                failed_sig,
                allow_unfocused_base_match=not is_directional_focus_shift,
            )
        )
        if in_pre_cluster and sig_matches_failed:
            if is_directional_focus_shift and failed_is_unfocused_confirm and step_offset <= 2:
                # Defer judgment: confirming the newly focused option after a directional shift is only a relapse
                # if it bounces off a refusal prompt or fails to exit the pre-loop cluster!
                pending_confirm_after_shift = True
            else:
                relapse_hits += 1
                if step_offset <= 2 or relapse_hits >= 2:
                    relapsed = True
                    relapse_reason = f"returned_to_failed_branch_at_offset_{step_offset}"
                    break

        if not in_pre_cluster and (f_gram or (str(f_obs_b.get("surfaceHash") or "").strip() not in pre_hashes)):
            distinct_departed_steps += 1
        if f_turn.get("uiChanged") is True:
            active_changed_steps += 1

        # Independent progress signals (`R2-15` strict score baseline guard)
        if is_verified_goal_completion(f_turn) and "verified_goal_completion" not in progress_signals:
            progress_signals.append("verified_goal_completion")
        f_sc = _extract_turn_score(f_turn.get("evalAfter"))
        if base_score is not None and f_sc is not None and f_sc > base_score and "score_advanced" not in progress_signals:
            progress_signals.append("score_advanced")
        if _extract_turn_milestone_tuple(f_turn.get("evalAfter")) > base_miles and "milestone_advanced" not in progress_signals:
            progress_signals.append("milestone_advanced")
        if f_place and pre_places and f_place not in pre_places and "new_place_reached" not in progress_signals:
            progress_signals.append("new_place_reached")

        if f_gram:
            nov_vs_pre = compute_text_novelty(f_txt, pre_grams, history_numeric_tokens=pre_nums)
            nov_vs_follow = compute_text_novelty(f_txt, seen_followup_grams) if seen_followup_grams else 1.0
            if nov_vs_pre >= novelty_threshold and nov_vs_follow >= 0.35:
                high_novelty_steps += 1
            seen_followup_grams.append(f_gram)

    if not relapsed and pending_confirm_after_shift:
        if refusal_after_pending_confirm and (returned_to_pre_after_refusal or distinct_departed_steps < 2):
            relapsed = True
            relapse_reason = "confirm_after_focus_shift_bounced_via_refusal"
        elif distinct_departed_steps == 0 and not progress_signals:
            relapsed = True
            relapse_reason = "confirm_after_focus_shift_stayed_in_failed_cluster"

    if not relapsed and not progress_signals and ev_limit < n - 1:
        # Downgrade-only relapse check (`V2-11` monotonic fence):
        # Positive evidence strictly stops at `ev_limit`, so NO score/exit/novelty can ever be borrowed past the fence;
        # however, if the same worldline still relapses back into the failed loop right after a truncated window
        # (e.g. two consecutive futile deviations during a dead loop), downgrade cleanly to `R0`!
        post_end = min(n, incident_index + 1 + max_w)
        post_relapse_hits = relapse_hits
        for j in range(ev_limit + 1, post_end):
            if _extract_turn_session_epoch(turns[j]) != (cur_sid, cur_epoch):
                break
            pf_turn = turns[j]
            pf_obs_b = pf_turn.get("observationBefore") or {}
            pf_txt = extract_turn_visible_text(pf_turn, side="before")
            pf_gram = char_23gram_multiset(pf_txt)
            pf_sig = extract_turn_action_signature(pf_turn)
            max_pre_sim_pf = max((ngram_similarity(pf_gram, pg) for pg in pre_grams), default=0.0) if pf_gram else 0.0
            in_pre_pf = bool(
                (pf_gram and pre_grams and max_pre_sim_pf >= 0.72)
                or (not pf_gram and str(pf_obs_b.get("surfaceHash") or "").strip() in pre_hashes)
            )
            if in_pre_pf and failed_sig and _signatures_match(
                pf_sig,
                failed_sig,
                allow_unfocused_base_match=not is_directional_focus_shift,
            ):
                post_relapse_hits += 1
                step_off_pf = j - incident_index
                if step_off_pf <= 2 or post_relapse_hits >= 2:
                    relapsed = True
                    relapse_reason = f"returned_to_failed_branch_at_offset_{step_off_pf}"
                    break

    if not relapsed and followup and distinct_departed_steps == 0 and not progress_signals:
        # Every single followup turn stayed trapped inside the exact pre-incident state cluster (surface flicker only!)
        return {
            "grade": "R0",
            "relapsed": True,
            "left_failed_loop": False,
            "verified_progress": False,
            "progress_signals": [],
            "followup_steps_checked": len(followup),
            "reason": "surface_change_only_remained_in_failed_cluster",
            "allow_sft": False,
            "allow_primary_sft": False,
            "allow_dpo_chosen": False,
        }

    if relapsed:
        return {
            "grade": "R0",
            "relapsed": True,
            "left_failed_loop": False,
            "verified_progress": False,
            "progress_signals": [],
            "followup_steps_checked": len(followup),
            "reason": relapse_reason or "relapsed_in_followup_window",
            "allow_sft": False,
            "allow_primary_sft": False,
            "allow_dpo_chosen": False,
        }

    # Check sustained progressing phase/scene exit:
    # Requires >= 2 mutually distinct post-exit screens (sim < 0.35 vs pre-loop AND sim < 0.65 vs prior exit clusters)
    # so browsing a single static submenu (R2) is never confused with genuine multi-state phase exit (R3)!
    if pre_grams and len(followup) >= 2:
        exit_clusters: list[Counter[str]] = []
        for _, f_turn in followup:
            fg = char_23gram_multiset(extract_turn_visible_text(f_turn, side="before"))
            if fg and max((ngram_similarity(fg, pg) for pg in pre_grams), default=0.0) < 0.35:
                if not any(ngram_similarity(fg, ec) >= 0.65 for ec in exit_clusters):
                    exit_clusters.append(fg)
        if len(exit_clusters) >= 2 and "scene_or_phase_exit" not in progress_signals:
            progress_signals.append("scene_or_phase_exit")

    if high_novelty_steps >= 2 and "sustained_semantic_novelty" not in progress_signals:
        progress_signals.append("sustained_semantic_novelty")

    # Cannot earn R2/R3 if the recovery step itself did NOT depart from the failed action/state and produced no progress
    if not left_failed_loop and not progress_signals:
        return {
            "grade": "R0",
            "relapsed": False,
            "left_failed_loop": False,
            "verified_progress": False,
            "progress_signals": [],
            "followup_steps_checked": len(followup),
            "reason": "no_departure_from_failed_action",
            "allow_sft": False,
            "allow_primary_sft": False,
            "allow_dpo_chosen": False,
        }

    # Grade R3: left failed loop AND independent verifiable progress (zero relapse!)
    if progress_signals:
        return {
            "grade": "R3",
            "relapsed": False,
            "left_failed_loop": True,
            "verified_progress": True,
            "progress_signals": progress_signals,
            "followup_steps_checked": len(followup),
            "reason": f"verified_r3:{','.join(progress_signals)}",
            "allow_sft": True,
            "allow_primary_sft": True,
            "allow_dpo_chosen": True,
        }

    # R2 requires leaving the loop AND surviving an active non-relapsing observation window (>= min_w steps, or >= 3 when explicitly marked R2/temporary_escape)
    sustained_window_ok = (
        (len(followup) >= min_w and distinct_departed_steps >= max(2, min_w // 2) and active_changed_steps >= 2)
        or (explicit_grade == "R2" and len(followup) >= 3 and distinct_departed_steps >= 2)
        or (explicit_outcome == "temporary_escape" and len(followup) >= min_w and distinct_departed_steps >= 2)
    )
    if sustained_window_ok:
        return {
            "grade": "R2",
            "relapsed": False,
            "left_failed_loop": True,
            "verified_progress": False,
            "progress_signals": [],
            "followup_steps_checked": len(followup),
            "reason": "escaped_loop_without_relapse_in_window",
            "allow_sft": True,
            "allow_primary_sft": False,
            "allow_dpo_chosen": False,
        }

    # Left original UI / focus moved (action_changed + departed or hash changed), but insufficient followup / stalled -> R1!
    if left_failed_loop and (distinct_departed_steps >= 1 or text_departed_step0 or hash_changed_step0):
        return {
            "grade": "R1",
            "relapsed": False,
            "left_failed_loop": True,
            "verified_progress": False,
            "progress_signals": [],
            "followup_steps_checked": len(followup),
            "reason": "focus_shift_only_no_verified_progress",
            "allow_sft": False,
            "allow_primary_sft": False,
            "allow_dpo_chosen": False,
        }

    return {
        "grade": "R0",
        "relapsed": False,
        "left_failed_loop": False,
        "verified_progress": False,
        "progress_signals": [],
        "followup_steps_checked": len(followup),
        "reason": "surface_flicker_only",
        "allow_sft": False,
        "allow_primary_sft": False,
        "allow_dpo_chosen": False,
    }


def select_verified_recovery_pivot(
    turns: Sequence[dict[str, Any]],
    *,
    applied_index: int,
    window_end_index: int,
    meta_event: dict[str, Any] | None = None,
    followup_window: tuple[int, int] = (8, 12),
    exclude_outcomes: frozenset[str] = _SKIPPED_PIVOT_OUTCOME_TAGS,
    evidence_end_index: int | None = None,
) -> tuple[int | None, dict[str, Any]]:
    """Decouple event-window grading from action-level causal Pivot selection (`R2-13`).

    Scans `[applied_index .. window_end_index]` within the same `(sessionId, timelineEpoch)` segment:
    - Honors explicit runtime `R0`/`R1`/`shadow` hard ceilings immediately (never promotes to SFT/DPO).
    - Skips `dismissed` / `no_effect` / `rejected`, necessary popup dismissals, un-dispatched/policy-blocked turns,
      and post-applied turns that merely repeat `failed_sig`.
    - Returns `(pivot_idx, grade_result)` for the earliest verified alternative-branch breakout action
      (e.g., `LHV-3 s312 [dismissed] -> s316 [press_key down -> Rattata breakout]`), or `(None, diagnostic_grade)`
      when no causal pivot succeeded inside the recovery window.
    """
    n = len(turns)
    if applied_index < 0 or applied_index >= n:
        return None, grade_meta_recovery_incident(turns, incident_index=applied_index, meta_event=meta_event, followup_window=followup_window)

    end_idx = min(n - 1, max(applied_index, window_end_index))
    applied_turn = turns[applied_index]
    applied_mr = applied_turn.get("metaReflection") if isinstance(applied_turn.get("metaReflection"), dict) else {}
    cur_sid, cur_epoch = _extract_turn_session_epoch(applied_turn)

    # Check event-level hard disqualifiers first (`R2-15`)
    ev = meta_event if isinstance(meta_event, dict) else {}
    eff_mode = str(applied_mr.get("mode") or ev.get("mode") or "").strip().lower()
    if eff_mode == "shadow":
        return None, {
            "grade": "R0",
            "relapsed": False,
            "left_failed_loop": False,
            "verified_progress": False,
            "progress_signals": [],
            "followup_steps_checked": 0,
            "reason": "shadow_mode_diagnostic_only",
            "allow_sft": False,
            "allow_primary_sft": False,
            "allow_dpo_chosen": False,
        }
    explicit_outcome = str(ev.get("outcome") or applied_mr.get("outcome") or "").strip().lower()
    explicit_grade = str(
        applied_mr.get("recoveryGrade")
        or ev.get("outcomeGrade")
        or ev.get("recoveryGrade")
        or ""
    ).strip().upper()
    if explicit_outcome in ("relapsed", "failed") or applied_mr.get("relapsed") is True or explicit_grade == "R0":
        return None, grade_meta_recovery_incident(turns, incident_index=applied_index, meta_event=meta_event, followup_window=followup_window)
    if explicit_grade == "R1":
        return None, grade_meta_recovery_incident(turns, incident_index=applied_index, meta_event=meta_event, followup_window=followup_window)

    # Determine the failed/cooled action signature for this recovery window:
    # Prefer the event-level `cooledActionSignature` first (avoids a stale `no_effect` mis-redirect on `appliedStep`
    # masking the true breakout pivot, e.g. LHV-3 Event 3 `s77 [no_effect] -> s78 [press_key a]`).
    failed_sig = str(ev.get("cooledActionSignature") or "").strip().lower()
    if not failed_sig or failed_sig == "unknown":
        _, orig_prop, _ = _extract_native_redirect_original_proposal(applied_turn, applied_mr, ev)
        failed_sig = extract_turn_action_signature(orig_prop, obs_before=applied_turn.get("observationBefore")) if isinstance(orig_prop, dict) else ""
    if not failed_sig or failed_sig == "unknown":
        pre_sigs = [
            extract_turn_action_signature(turns[j])
            for j in range(max(0, applied_index - 12), applied_index)
            if _extract_turn_session_epoch(turns[j]) == (cur_sid, cur_epoch)
        ]
        if pre_sigs:
            failed_sig = Counter(pre_sigs).most_common(1)[0][0]

    # Build ordered candidate indices inside `[applied_index .. end_idx]` (stopping at worldline or new-event boundary)
    applied_ev_id = str(
        ev.get("eventId")
        or ev.get("incidentId")
        or applied_mr.get("activeEventIdAtDecision")
        or applied_mr.get("recoveryEventId")
        or applied_mr.get("recoveryIncidentId")
        or ""
    ).strip()
    applied_req_id = str((_get_mr_verdict_dict(applied_mr)).get("requestId") or "").strip()
    applied_ov = applied_mr.get("activeOverlay") if isinstance(applied_mr.get("activeOverlay"), dict) else {}
    applied_ov_id = str(applied_ov.get("overlayId") or "").strip()

    # Compute hard upper evidence fence (`V2-11`) so Event A can NEVER borrow subsequent Event B's progress!
    eff_evidence_end = min(n - 1, evidence_end_index) if evidence_end_index is not None else (n - 1)
    for j in range(applied_index + 1, eff_evidence_end + 1):
        if _extract_turn_session_epoch(turns[j]) != (cur_sid, cur_epoch):
            eff_evidence_end = j - 1
            break
        if _is_distinct_runtime_recovery_start(
            turns[j],
            cur_ev_id=applied_ev_id,
            cur_req_id=applied_req_id,
            cur_ov_id=applied_ov_id,
        ):
            eff_evidence_end = j - 1
            break
    end_idx = min(end_idx, max(applied_index, eff_evidence_end))

    window_indices: list[int] = []
    step_to_local: dict[int, int] = {}
    for j in range(applied_index, end_idx + 1):
        if _extract_turn_session_epoch(turns[j]) != (cur_sid, cur_epoch):
            break
        if j > applied_index and _is_distinct_runtime_recovery_start(
            turns[j],
            cur_ev_id=applied_ev_id,
            cur_req_id=applied_req_id,
            cur_ov_id=applied_ov_id,
        ):
            break
        window_indices.append(j)
        s_num = int(turns[j].get("stepIndex") or (j + 1))
        step_to_local[s_num] = j

    # Prefer explicit runtime-recorded `pivotStep` / `pivotStepIndex` if valid inside the window
    explicit_pivot = ev.get("pivotStep") if isinstance(ev.get("pivotStep"), int) else ev.get("pivotStepIndex")
    ordered_candidates: list[int] = []
    if isinstance(explicit_pivot, int) and explicit_pivot in step_to_local:
        ordered_candidates.append(step_to_local[explicit_pivot])
    for j in window_indices:
        if j not in ordered_candidates:
            ordered_candidates.append(j)

    best_diagnostic: dict[str, Any] | None = None
    skipped_reasons: list[str] = []
    for cand_idx in ordered_candidates:
        cand_turn = turns[cand_idx]
        cand_mr = cand_turn.get("metaReflection") if isinstance(cand_turn.get("metaReflection"), dict) else {}
        cand_tag = str(cand_mr.get("semanticOutcomeTag") or "").strip().lower()
        if cand_tag in exclude_outcomes:
            skipped_reasons.append(f"s{cand_turn.get('stepIndex', cand_idx + 1)}:{cand_tag}")
            continue
        prev_t = turns[cand_idx - 1] if cand_idx > 0 and _extract_turn_session_epoch(turns[cand_idx - 1]) == (cur_sid, cur_epoch) else None
        next_t = turns[cand_idx + 1] if cand_idx + 1 <= eff_evidence_end and _extract_turn_session_epoch(turns[cand_idx + 1]) == (cur_sid, cur_epoch) else None
        if is_necessary_popup_dismissal_turn(cand_turn, prev_turn=prev_t, next_turn=next_t):
            skipped_reasons.append(f"s{cand_turn.get('stepIndex', cand_idx + 1)}:necessary_dismissal")
            continue
        disp_ok, disp_reason = _is_turn_dispatched_and_allowed(cand_turn, meta_event=meta_event)
        if not disp_ok:
            skipped_reasons.append(f"s{cand_turn.get('stepIndex', cand_idx + 1)}:{disp_reason}")
            continue
        cand_sig = extract_turn_action_signature(cand_turn)
        if cand_sig == "unknown":
            continue
        if cand_idx > applied_index and failed_sig and _signatures_match(cand_sig, failed_sig, allow_unfocused_base_match=True):
            skipped_reasons.append(f"s{cand_turn.get('stepIndex', cand_idx + 1)}:repeated_failed_sig")
            continue

        g_res = grade_meta_recovery_incident(
            turns,
            incident_index=cand_idx,
            meta_event=meta_event,
            followup_window=followup_window,
            pre_baseline_anchor_index=applied_index,
            evidence_end_index=eff_evidence_end,
        )
        if g_res["grade"] in ("R3", "R2") and not g_res["relapsed"]:
            return cand_idx, g_res
        if best_diagnostic is None or (best_diagnostic["grade"] == "R0" and g_res["grade"] == "R1"):
            best_diagnostic = g_res

    if best_diagnostic is not None:
        return None, best_diagnostic
    return None, {
        "grade": "R0",
        "relapsed": False,
        "left_failed_loop": False,
        "verified_progress": False,
        "progress_signals": [],
        "followup_steps_checked": len(window_indices),
        "reason": f"no_verified_recovery_pivot_in_window({','.join(skipped_reasons[:4])})" if skipped_reasons else "no_verified_recovery_pivot_in_window",
        "allow_sft": False,
        "allow_primary_sft": False,
        "allow_dpo_chosen": False,
    }


def compute_context_fingerprint(system_prompt: str, user_prompt: str, images: Sequence[str]) -> str:
    """Deterministic SHA-256 fingerprint of the exact model input context `(system, user, images)`."""
    payload = "\x00".join([str(system_prompt or ""), str(user_prompt or ""), "|".join(str(p) for p in images)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_DPO_THINK_BLOCK_RE = re.compile(r"(<think>)([\s\S]*?)(</think>)", re.I)
_DPO_NUMBERED_HEADING_LINE_RE = re.compile(r"^\s*([1-9]\)\s*[^:\n]{2,48}:)", re.M)


def _align_synthesized_dpo_chosen_think_style(chosen_reply: str, rejected_reply: str) -> str:
    """Match synthesized `chosen_reply` `<think>` heading format to verbatim on-policy `rejected_reply`.

    When `chosen_reply` carries synthetic numbered headings from `compress_concise_think`
    (`1) Visual/Diff: ... / 2) Check: ... / 3) Decision: ...`) while the verbatim on-policy
    `rejected_reply` uses unnumbered prose `<think>`, strip the synthetic heading prefixes
    from `chosen_reply` so DPO cannot reward-hack on heading presence while keeping `y-` verbatim.
    """
    m_ch = _DPO_THINK_BLOCK_RE.search(chosen_reply or "")
    m_rj = _DPO_THINK_BLOCK_RE.search(rejected_reply or "")
    if not m_ch or not m_rj:
        return chosen_reply
    ch_body = m_ch.group(2)
    rj_body = m_rj.group(2)
    ch_hdrs = _DPO_NUMBERED_HEADING_LINE_RE.findall(ch_body)
    rj_hdrs = _DPO_NUMBERED_HEADING_LINE_RE.findall(rj_body)
    if not ch_hdrs or rj_hdrs:
        return chosen_reply
    plain_lines: list[str] = []
    for raw_line in ch_body.splitlines():
        cleaned_line = re.sub(r"^\s*[1-9]\)\s*[^:\n]{2,48}:\s*", "", raw_line).strip()
        if cleaned_line:
            plain_lines.append(cleaned_line)
    plain_think = " ".join(plain_lines).strip()
    if not plain_think or _DPO_NUMBERED_HEADING_LINE_RE.search(plain_think):
        return chosen_reply
    return chosen_reply[: m_ch.start(2)] + plain_think + chosen_reply[m_ch.end(2) :]


def build_same_context_meta_recovery_dpo_pair(
    *,
    chosen_system: str,
    chosen_user: str,
    chosen_images: Sequence[str],
    chosen_reply: str,
    rejected_system: str,
    rejected_user: str,
    rejected_images: Sequence[str],
    rejected_reply: str,
    recovery_grade: str,
    allow_r2: bool = False,
    meta: dict[str, Any] | None = None,
    valid_refs: Sequence[str] | None = None,
    declared_keys: Sequence[str] | None = None,
    allowed_capabilities: Sequence[str] | None = None,
    coord_space: str | None = None,
    viewport: tuple[int, int] | None = None,
    expect_think: bool | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Construct a mathematically valid same-context On-Policy DPO pair `(x, y+, y-)`.

    Strictly enforces the MRS Section 11.4 invariant `x_chosen == x_rejected` (identical system prompt,
    identical user prompt, identical image list) so `x_poisoned` and `x_detoxed` are NEVER cross-paired.
    """
    grade = str(recovery_grade or "R0").strip().upper()
    allowed_grades = {"R3", "R2"} if allow_r2 else {"R3"}
    if grade not in allowed_grades:
        return None, f"grade_below_dpo_threshold:{grade}"

    c_imgs = [str(p) for p in chosen_images]
    r_imgs = [str(p) for p in rejected_images]
    if chosen_system != rejected_system or chosen_user != rejected_user or c_imgs != r_imgs:
        return None, "cross_context_mismatch"

    c_reply = str(chosen_reply or "").strip()
    r_reply = strip_legacy_audit_from_reply(str(rejected_reply or "").strip())
    if not c_reply or not r_reply:
        return None, "empty_chosen_or_rejected_reply"
    if c_reply == r_reply:
        return None, "identical_chosen_and_rejected_reply"

    # Reject if both parse to identical action signature (no behavioral contrast!)
    try:
        c_body = re.sub(r"<think>[\s\S]*?</think>", "", c_reply, flags=re.I).strip()
        r_body = re.sub(r"<think>[\s\S]*?</think>", "", r_reply, flags=re.I).strip()
        c_obj = json.loads(c_body) if c_body.startswith("{") else None
        r_obj = json.loads(r_body) if r_body.startswith("{") else None
        if isinstance(c_obj, dict) and isinstance(r_obj, dict):
            if c_obj.get("mode") == "act" and r_obj.get("mode") == "act":
                if _signatures_match(extract_turn_action_signature(c_obj), extract_turn_action_signature(r_obj)):
                    return None, "identical_action_signature"
    except ValueError:
        pass

    vr = validate_atomic_sft_reply(
        c_reply,
        valid_refs=valid_refs,
        expect_think=expect_think,
        strict_json=True,
        declared_keys=declared_keys,
        forbid_transient_memory_refs=True,
        prompt_mode="v3.2",
        allowed_capabilities=allowed_capabilities,
        coord_space=coord_space,
        viewport=viewport,
    )
    if not vr.get("ok"):
        return None, f"chosen_reply_invalid:{vr.get('error')}"

    ctx_sha = compute_context_fingerprint(chosen_system, chosen_user, c_imgs)
    pair_meta = {
        "stage": "atomic_v4_6_meta_recovery_dpo",
        "source": "meta_recovery_on_policy",
        "category": "meta_recovery",
        "subkind": "meta_recovery_same_ctx_dpo",
        "dpo_kind": "meta_recovery_same_ctx_dpo",
        "prompt_format_version": "v3.2",
        "diagnostic_policy": "advisory_progress",
        "recovery_grade": grade,
        "context_sha256": ctx_sha,
        "valid_refs": list(valid_refs) if valid_refs is not None else None,
        "allowed_capabilities": list(allowed_capabilities) if allowed_capabilities is not None else None,
        "coord_space": coord_space,
        "viewport": list(viewport) if viewport is not None else None,
        **(meta or {}),
    }
    pair = {
        "messages": [
            {"role": "system", "content": chosen_system},
            {"role": "user", "content": chosen_user},
            {"role": "assistant", "content": c_reply},
        ],
        "rejected_response": r_reply,
        "images": c_imgs,
        "dpo_meta": pair_meta,
    }
    aud = audit_atomic_sample_m2_6(pair)
    if not aud.get("ok"):
        return None, f"m2_6_audit_failed:{aud.get('error')}"
    return pair, None


def _apply_approved_memory_notes(
    reply_text: str,
    *,
    turn: dict[str, Any],
    retract_keys: set[str] | None = None,
    is_redirect: bool = False,
    element_names_by_ref: dict[str, str] | None = None,
    grounded_places: set[str] | None = None,
    stats: dict[str, int] | None = None,
) -> str:
    """Force-overwrite positive sample `memoryNotes` from runtime-approved `turn['memoryNotesWritten']` (`R2-19`).

    Never uses `setdefault` to keep rejected LLM-proposed `memoryNotes` (even under a re-keyed name);
    additionally filters event-level `retract_keys` and transient DOM/entity refs.
    """
    text = str(reply_text or "").strip()
    if not text:
        return text
    th_m = re.search(r"<think>([\s\S]*?)</think>", text, re.I)
    body = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.I).strip()
    if not (body.startswith("{") and body.endswith("}")):
        return text
    try:
        rec = json.loads(body)
    except ValueError:
        return text
    if not isinstance(rec, dict):
        return text
    if rec.get("mode") not in ("act", "run_macro") and "memoryNotes" not in rec:
        return text

    retract_norm = {str(k).strip().lower() for k in (retract_keys or set()) if str(k).strip()}

    approved = turn.get("memoryNotesWritten")
    approved_raw: list[Any] = (
        list(approved)
        if (not is_redirect and isinstance(approved, list))
        else []
    )

    kept_notes: list[dict[str, Any]] = []
    for n in approved_raw:
        if not isinstance(n, dict):
            continue
        k_raw = str(n.get("key") or "").strip()
        fact_raw = str(n.get("fact") or "").strip()
        if not fact_raw:
            continue
        if k_raw and k_raw.lower() in retract_norm:
            continue
        note_obj: dict[str, Any] = {
            "key": k_raw or "note",
            "scope": str(n.get("scope") or "general").strip() or "general",
            "fact": fact_raw,
        }
        if n.get("lifetime"):
            note_obj["lifetime"] = str(n["lifetime"]).strip()
        kept_notes.append(note_obj)

    clean_notes, san_stats = sanitize_memory_notes_transient_refs(
        kept_notes,
        element_names_by_ref=element_names_by_ref,
        allowed_episode_place_ids=grounded_places,
    )
    if stats is not None and isinstance(san_stats, dict):
        rew = int(san_stats.get("rewritten") or 0)
        drp = int(san_stats.get("dropped_unrewritable") or 0)
        if rew or drp:
            stats["sanitized_memory_notes"] = stats.get("sanitized_memory_notes", 0) + rew + drp

    rec["memoryNotes"] = clean_notes
    if rec.get("goalStatus") == "achieved" and not is_verified_goal_completion(turn):
        rec["goalStatus"] = "in_progress"
    js = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
    return f"<think>{th_m.group(1).strip()}</think>\n{js}" if th_m else js


def _build_clean_recovery_reply(
    *,
    turn: dict[str, Any],
    action_source: str,
    expect_think: bool,
    element_names_by_ref: dict[str, str] | None,
    grounded_places: set[str],
    coord_space: str,
    viewport: tuple[int, int],
    meta_event: dict[str, Any] | None = None,
    retract_keys: set[str] | None = None,
    stats: dict[str, int] | None = None,
) -> tuple[str | None, str | None]:
    """Build a strictly clean `v3.2` assistant reply for a verified recovery step.

    - When `action_source == 'kernel_redirect'`, NEVER reuses intercepted `originalProposalRawOutput`
      `<think>` or poisoned `memoryNotes` — builds exclusively from the verified executed action and
      clean counter-belief rationale (`memoryNotes=[]`).
    - For non-redirect turns (`strategist` / `planner`), force-overwrites `memoryNotes` from
      runtime-approved `turn.get("memoryNotesWritten", [])` (`R2-19`) and strips `retract_keys`.
    """
    mr = turn.get("metaReflection") if isinstance(turn.get("metaReflection"), dict) else {}
    verdict = _get_mr_verdict_dict(mr)
    if not verdict and isinstance((meta_event or {}).get("verdict"), dict):
        verdict = (meta_event or {})["verdict"]
    retract_set = {str(k).strip().lower() for k in (retract_keys or set()) if str(k).strip()}
    retract_set |= _get_mr_retracted_keys(mr, meta_event)

    # Prefer `turn.chosenPayload` directly so post-applied pivots (`R2-13`) always emit their own executed action
    executed_payload = turn.get("chosenPayload") or (meta_event or {}).get("executedAction") or {}
    exec_action = _extract_action_dict(executed_payload if isinstance(executed_payload, dict) else turn)
    _, orig_prop, _ = _extract_native_redirect_original_proposal(turn, mr, meta_event)
    orig_sig = extract_turn_action_signature(orig_prop, obs_before=turn.get("observationBefore")) if isinstance(orig_prop, dict) else ""
    exec_sig = extract_turn_action_signature(turn)
    if exec_sig == "unknown":
        exec_sig = extract_turn_action_signature(exec_action, obs_before=turn.get("observationBefore"))
    eff_intervention = _get_mr_intervention(mr)

    is_redirect = (
        str(action_source or "").strip().lower() == "kernel_redirect"
        or eff_intervention == "redirect"
        or (
            bool(orig_sig)
            and orig_sig != "unknown"
            and not _signatures_match(exec_sig, orig_sig)
            and str(action_source or "").lower() not in ("strategist", "planner")
        )
    )

    if is_redirect:
        if not exec_action or not exec_action.get("op"):
            return None, "missing_executed_redirect_action"
        if exec_action.get("op") == "run_macro" and exec_action.get("macroId"):
            dec: dict[str, Any] = {
                "mode": "run_macro",
                "macroId": str(exec_action["macroId"]),
                "goalStatus": "achieved" if is_verified_goal_completion(turn) else "in_progress",
                "rationale": "",
                "memoryNotes": [],
            }
        else:
            dec = {
                "mode": "act",
                "action": dict(exec_action),
                "goalStatus": "achieved" if is_verified_goal_completion(turn) else "in_progress",
                "rationale": "",
                "memoryNotes": [],
            }
        raw_cbr = verdict.get("counterBeliefRule") or (meta_event or {}).get("counterBeliefRule")
        if isinstance(raw_cbr, dict):
            raw_cbr = raw_cbr.get("summary") or raw_cbr.get("title") or ""
        counter_rule = str(raw_cbr or (meta_event or {}).get("counterRuleSummary") or "").strip()
        summary = str(
            verdict.get("summary")
            or verdict.get("diagnosisSummary")
            or (meta_event or {}).get("diagnosisSummary")
            or ""
        ).strip()
        clean_rat = counter_rule or summary or f"Previous repeated branch was rejected without progress; pivot immediately to {exec_sig}."
        if len(clean_rat) > 160:
            clean_rat = clean_rat[:159].rstrip() + "…"
        dec["rationale"] = clean_rat
        js = json.dumps(dec, ensure_ascii=False, separators=(",", ":"))
        if expect_think:
            obs_hint = summary or "Prior repeated branch produced zero net progress and repeated rejections."
            strat_hint = counter_rule or "Abandon falsified branch and switch to a reversible alternative control."
            th = compress_concise_think(
                "",
                clean_rat,
                obs_hint=obs_hint,
                strategy_hint=strat_hint,
                action_summary=f"Execute {exec_sig}",
            )
            raw_reply = f"<think>{th}</think>\n{js}"
        else:
            raw_reply = js
        return _apply_approved_memory_notes(
            raw_reply,
            turn=turn,
            retract_keys=retract_set,
            is_redirect=True,
            element_names_by_ref=element_names_by_ref,
            grounded_places=grounded_places,
            stats=stats,
        ), None

    # Non-redirect (strategist / planner): use accepted attempt output with strict R2-19 `memoryNotesWritten` overwrite
    attempts = [a for a in (turn.get("llmAttempts") or []) if isinstance(a, dict)]
    accepted = [a for a in attempts if str(a.get("phase") or "") in ("accepted_act", "accepted_macro")]
    if not accepted:
        if not exec_action or not exec_action.get("op"):
            return None, "missing_accepted_attempt"
        dec = {
            "mode": "act",
            "action": dict(exec_action),
            "goalStatus": "achieved" if is_verified_goal_completion(turn) else "in_progress",
            "rationale": str(turn.get("chosenRationale") or "Pivot to verified alternative branch."),
            "memoryNotes": [],
        }
        js = json.dumps(dec, ensure_ascii=False, separators=(",", ":"))
        if expect_think:
            th = compress_concise_think(
                str(turn.get("chosenThought") or ""),
                dec["rationale"],
                action_summary=exec_sig,
            )
            raw_reply = f"<think>{th}</think>\n{js}"
        else:
            raw_reply = js
        return _apply_approved_memory_notes(
            raw_reply,
            turn=turn,
            retract_keys=retract_set,
            is_redirect=False,
            element_names_by_ref=element_names_by_ref,
            grounded_places=grounded_places,
            stats=stats,
        ), None

    att = accepted[-1]
    reply = _format_raw_attempt_reply(
        attempt=att,
        turn=turn,
        expect_think=expect_think,
        element_names_by_ref=element_names_by_ref,
        allowed_episode_place_ids=grounded_places,
        mem_sanitize_stats=stats,
        prompt_mode="v3.2",
        allow_chosen_thought_fallback=True,
        coord_space=coord_space,
        viewport=viewport,
    )
    reply = _apply_approved_memory_notes(
        reply,
        turn=turn,
        retract_keys=retract_set,
        is_redirect=False,
        element_names_by_ref=element_names_by_ref,
        grounded_places=grounded_places,
        stats=stats,
    )
    return reply, None


def _recover_verifiable_same_context_for_dpo(
    *,
    turn: dict[str, Any],
    mr: dict[str, Any],
    meta_event: dict[str, Any] | None,
    ctx: dict[str, Any],
    step_idx: int,
    expect_think: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    """Verify & recover the exact recorded model input context `x` for same-context On-Policy DPO (`R2-18` / `V2-10`).

    Strictly aligns with TS `buildAttemptContextTraceFields()` (`stages.ts:586-605`):
    - Unique `llmAttempts` entry with `phase == 'audit_rejected'` and `'mrs_decision_edge_cooling_redirect'`
    - Exact `attemptIndex == 1`, zero zoom images (`zoomImagesAttached == 0`), zero tool scratchpad
      (`scratchpadLineCount == 0` and no `'Tool Scratchpad (this turn):'` in `userPrompt`), no prior tool attempt
    - Exact verbatim `systemPrompt` / `userPrompt` (unstripped), explicit boolean `enableThinking == expect_think`
    - Exact ordered original PNG Base64 bytes read from `ctx["image_src_paths"]`
    - Mandatory `promptSha256` byte-for-byte equal to `compute_runtime_prompt_sha256(...)`!
    """
    red_att, err = _extract_verifiable_redirect_attempt(turn)
    if red_att is None:
        return None, err

    raw_out = str(red_att.get("rawOutput") or "").strip()
    if not raw_out:
        return None, "empty_redirect_raw_output"

    if type(red_att.get("attemptIndex")) is not int or red_att.get("attemptIndex") != 1:
        return None, "invalid_attempt_index"
    att_idx = 1

    att_sys_raw = red_att.get("systemPrompt")
    att_user_raw = red_att.get("userPrompt")
    if not isinstance(att_sys_raw, str) or not att_sys_raw.strip() or not isinstance(att_user_raw, str) or not att_user_raw.strip():
        return None, "missing_recorded_attempt_prompts"

    for other in turn.get("llmAttempts") or ():
        if not isinstance(other, dict) or other is red_att:
            continue
        o_idx = other.get("attemptIndex") if type(other.get("attemptIndex")) is int else 0
        o_phase = str(other.get("phase") or "").strip().lower()
        if o_idx > 0 and o_idx < att_idx and o_phase in ("tool_call", "tool_blocked"):
            return None, "prior_tool_attempt_mutated_context"

    zoom_cnt = red_att.get("zoomImagesAttached")
    if type(zoom_cnt) is int and zoom_cnt > 0:
        return None, "unverified_zoom_images_attached"

    sp_cnt = red_att.get("scratchpadLineCount")
    if type(sp_cnt) is int and sp_cnt > 0:
        return None, "unverified_tool_scratchpad_present"
    if "Tool Scratchpad (this turn):" in att_user_raw:
        return None, "unverified_tool_scratchpad_in_prompt"

    if type(red_att.get("enableThinking")) is not bool:
        return None, "missing_attempt_thinking_flag"
    if bool(red_att["enableThinking"]) != bool(expect_think):
        return None, "thinking_mode_mismatch"

    m_step = _STEP_PROMPT_RE.search(att_user_raw)
    if m_step is not None:
        try:
            if int(m_step.group(1)) != int(step_idx):
                return None, "step_index_mismatch_in_prompt"
        except ValueError:
            pass

    surf_hash = str((turn.get("observationBefore") or {}).get("surfaceHash") or "").strip()
    m_hash = _HASH_PROMPT_RE.search(att_user_raw)
    if m_hash is not None and surf_hash and m_hash.group(1).strip() != surf_hash:
        return None, "surface_hash_mismatch_in_prompt"

    dpo_images = list(ctx["images"])
    src_paths = list(ctx.get("image_src_paths") or [])
    dst_paths = list(ctx.get("image_dst_paths") or [])
    expected_digests = list(ctx.get("image_expected_digests") or [])
    if (
        not src_paths
        or len(src_paths) != len(dpo_images)
        or len(dst_paths) != len(dpo_images)
        or len(expected_digests) != len(dpo_images)
    ):
        return None, "missing_original_image_bytes"

    # V2-10 / V2-12: Verify BOTH source and FINAL EXPORTED destination image bytes match expected SHA-256!
    orig_images_b64: list[str] = []
    orig_img_byte_digests: list[str] = []
    for src_p, dst_p, exp_dig in zip(src_paths, dst_paths, expected_digests):
        if (
            not isinstance(src_p, Path)
            or not src_p.is_file()
            or not isinstance(dst_p, Path)
            or dst_p.is_symlink()
            or not dst_p.is_file()
        ):
            return None, "missing_original_image_bytes"
        dst_bytes = dst_p.read_bytes()
        dst_dig = hashlib.sha256(dst_bytes).hexdigest()
        src_dig = hashlib.sha256(src_p.read_bytes()).hexdigest()
        if dst_dig != exp_dig or dst_dig != src_dig:
            return None, "exported_image_digest_mismatch"
        orig_img_byte_digests.append(dst_dig)
        orig_images_b64.append(base64.b64encode(dst_bytes).decode("ascii"))

    att_img_cnt = red_att.get("attachedImageCount")
    if type(att_img_cnt) is int and att_img_cnt != len(dpo_images):
        return None, "attached_image_count_mismatch"

    # Strict byte-identity check when explicit image list is recorded (NEVER accept filename-only match!)
    rej_imgs_raw = (
        red_att.get("attachedImages")
        or mr.get("originalProposalImages")
        or (meta_event or {}).get("originalProposalImages")
    )
    if isinstance(rej_imgs_raw, list):
        if len(rej_imgs_raw) != len(dpo_images):
            return None, "cross_context_mismatch"
        for a_p, b_rel, b_dig in zip(rej_imgs_raw, dpo_images, orig_img_byte_digests):
            sa = str(a_p)
            if sa == str(b_rel):
                continue
            cand_p = Path(sa)
            if cand_p.is_file() and hashlib.sha256(cand_p.read_bytes()).hexdigest() == b_dig:
                continue
            return None, "cross_context_mismatch"

    # Mandatory V2-10 TS `promptSha256` exact match (`stages.ts:586-605`)
    rec_sha = str(red_att.get("promptSha256") or "").strip().lower()
    if not rec_sha:
        return None, "missing_prompt_sha256"
    expected_sha = compute_runtime_prompt_sha256(
        enable_thinking=bool(red_att["enableThinking"]),
        system_prompt=att_sys_raw,
        user_prompt=att_user_raw,
        images_base64=orig_images_b64,
    )
    if expected_sha != rec_sha:
        return None, "prompt_sha256_mismatch"

    img_tags = att_user_raw.count("<image>")
    if img_tags > 0:
        if img_tags != len(dpo_images):
            return None, "image_placeholder_count_mismatch"
        dpo_user = att_user_raw
    else:
        prefix = "\n".join(["<image>"] * len(dpo_images))
        dpo_user = f"{prefix}\n\n{att_user_raw}"

    return {
        "system_prompt": att_sys_raw,
        "user_text": dpo_user,
        "images": dpo_images,
        "rejected_reply": raw_out,
        "attempt_index": att_idx,
        "runtime_prompt_sha256": expected_sha,
    }, None


def _is_turn_context_detoxed_relative_to_original(
    turn: dict[str, Any],
    mr: dict[str, Any],
    meta_event: dict[str, Any] | None,
    retract_keys: set[str],
    action_source: str,
    *,
    derived_from_same_turn_attempt: bool = False,
) -> bool:
    """Detect whether the current turn's context `x_current` differs from `x_original` (`x_poisoned != x_detoxed`)."""
    wm_cur = str(turn.get("workingMemoryDigest") or "").strip()
    orig_wm = mr.get("originalWorkingMemoryDigest") or (meta_event or {}).get("originalWorkingMemoryDigest")
    if isinstance(orig_wm, str) and orig_wm.strip() and orig_wm.strip() != wm_cur:
        return True

    orig_digest = str(mr.get("originalPromptDigest") or (meta_event or {}).get("originalPromptDigest") or "").strip()
    cur_digest = str(mr.get("currentPromptDigest") or (meta_event or {}).get("detoxedPromptDigest") or "").strip()
    if orig_digest and cur_digest and orig_digest != cur_digest:
        return True

    if mr.get("contextDetoxed") is True or (meta_event or {}).get("contextDetoxed") is True:
        return True

    # If `y-` was literally generated by `turn["llmAttempts"][-1]` on this exact turn (in-place redirect),
    # then both `y-` and the redirected `y+` share the exact same turn context `x_current`!
    if derived_from_same_turn_attempt:
        return False

    # If `originalMemory` lists retracted keys that are NO LONGER present in `turn.workingMemoryDigest`
    # (or `counterBeliefRule` is already injected into `workingMemoryDigest`), context is already `x_detoxed`!
    verdict = _get_mr_verdict_dict(mr)
    raw_cbr = verdict.get("counterBeliefRule") or (meta_event or {}).get("counterBeliefRule")
    if isinstance(raw_cbr, dict):
        raw_cbr = raw_cbr.get("summary") or raw_cbr.get("title") or ""
    counter_rule = str(raw_cbr or (meta_event or {}).get("counterRuleSummary") or "").strip()
    if counter_rule and len(counter_rule) >= 12 and counter_rule in wm_cur:
        return True

    orig_mem = (meta_event or {}).get("originalMemory") or mr.get("originalMemory")
    if isinstance(orig_mem, list) and orig_mem and retract_keys:
        wm_low = wm_cur.lower()
        orig_keys_present = [k for k in retract_keys if any(str(e.get("key") or "").strip().lower() == k for e in orig_mem if isinstance(e, dict))]
        if orig_keys_present and all(k not in wm_low for k in orig_keys_present):
            return True

    # If `strategist` or `planner` executed AFTER detox (with retracted keys missing from current memory), treat as detoxed!
    if str(action_source or "").strip().lower() in ("strategist", "planner") and retract_keys:
        wm_low = wm_cur.lower()
        if all(k not in wm_low for k in retract_keys):
            return True

    return False


def _load_meta_recovery_events(run_dir: Path, sc_dir: Path) -> dict[str, Any]:
    """Load `meta-recovery-events.jsonl` with strict `(sessionId, timelineEpoch)` attribution (`R2-14` / `V2-12`).

    Events missing a non-empty `sessionId` or explicit integer `timelineEpoch` are counted as
    diagnostic `unattributed_events` and NEVER indexed for cross-partition wildcard matching.
    """
    events: list[dict[str, Any]] = []
    unattributed_events: list[dict[str, Any]] = []
    by_event_id: dict[tuple[str, int, str], dict[str, Any]] = {}
    by_request_id: dict[tuple[str, int, str], dict[str, Any]] = {}
    by_applied: dict[tuple[str, int, int], dict[str, Any]] = {}
    by_trigger: dict[tuple[str, int, int], dict[str, Any]] = {}
    by_evaluated: dict[tuple[str, int, int], dict[str, Any]] = {}
    shadow_worldlines: set[tuple[str, int]] = set()
    shadow_steps: set[tuple[str, int, int]] = set()
    seen_event_keys: set[tuple[str, int, str]] = set()

    for cand in (sc_dir / "meta-recovery-events.jsonl", run_dir / "meta-recovery-events.jsonl"):
        if not cand.is_file():
            continue
        for ln in cand.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                ev = json.loads(ln)
            except ValueError:
                continue
            if not isinstance(ev, dict):
                continue

            sid = str(ev.get("sessionId") or "").strip()
            raw_ep = ev.get("timelineEpoch")
            if not sid or type(raw_ep) is not int:
                unattributed_events.append(ev)
                continue
            epoch = raw_ep

            ev_ident = str(ev.get("eventId") or ev.get("incidentId") or "").strip() or json.dumps(ev, sort_keys=True, ensure_ascii=False)
            dedup_key = (sid, epoch, ev_ident)
            if dedup_key in seen_event_keys:
                continue
            seen_event_keys.add(dedup_key)
            events.append(ev)

            if str(ev.get("mode") or "").strip().lower() == "shadow":
                shadow_worldlines.add((sid, epoch))
                step_vals = [
                    ev.get(sk)
                    for sk in ("triggerStep", "appliedStep", "interventionStep", "recoveryStep", "evaluatedAtStep", "pivotStep", "pivotStepIndex")
                    if type(ev.get(sk)) is int
                ]
                for sv in step_vals:
                    shadow_steps.add((sid, epoch, sv))
                app_s = ev.get("appliedStep") if type(ev.get("appliedStep")) is int else ev.get("interventionStep")
                eval_s_sh = ev.get("evaluatedAtStep")
                if type(app_s) is int and type(eval_s_sh) is int and eval_s_sh >= app_s:
                    for s_in in range(app_s, min(eval_s_sh + 1, app_s + 200)):
                        shadow_steps.add((sid, epoch, s_in))

            for id_key in ("eventId", "incidentId"):
                inc_id = str(ev.get(id_key) or "").strip()
                if inc_id:
                    by_event_id[(sid, epoch, inc_id)] = ev
                    if inc_id.startswith("mrev-") and len(inc_id) > 5:
                        by_request_id[(sid, epoch, inc_id[5:])] = ev
            req_id = str(ev.get("requestId") or "").strip()
            if req_id:
                by_request_id[(sid, epoch, req_id)] = ev

            for sk in ("appliedStep", "interventionStep", "recoveryStep"):
                sv = ev.get(sk)
                if type(sv) is int:
                    by_applied[(sid, epoch, sv)] = ev
            for sk in ("triggerStep", "detectionStep"):
                sv = ev.get(sk)
                if type(sv) is int:
                    by_trigger[(sid, epoch, sv)] = ev
            eval_s = ev.get("evaluatedAtStep")
            if type(eval_s) is int:
                by_evaluated[(sid, epoch, eval_s)] = ev

    return {
        "events": events,
        "unattributed_events": unattributed_events,
        "by_event_id": by_event_id,
        "by_request_id": by_request_id,
        "by_applied": by_applied,
        "by_trigger": by_trigger,
        "by_evaluated": by_evaluated,
        "shadow_worldlines": shadow_worldlines,
        "shadow_steps": shadow_steps,
    }


def _event_matches_session_epoch(ev: dict[str, Any] | None, session_id: str, timeline_epoch: int | None) -> bool:
    """Strict partition ownership check (`V2-12`): BOTH turn and event must have non-empty `sessionId` AND strict `int` `timelineEpoch`."""
    if not isinstance(ev, dict) or not session_id or type(timeline_epoch) is not int:
        return False
    ep = ev.get("timelineEpoch")
    return (
        str(ev.get("sessionId") or "").strip() == session_id
        and type(ep) is int
        and ep == timeline_epoch
    )


def _resolve_turn_meta_event(
    *,
    mr: dict[str, Any],
    session_id: str,
    timeline_epoch: int | None,
    step_idx: int,
    event_index: dict[str, Any],
) -> dict[str, Any] | None:
    """Resolve linked `meta-recovery-events.jsonl` record strictly scoped to `(session_id, timeline_epoch)` (`V2-12`)."""
    if not session_id or type(timeline_epoch) is not int:
        return None
    by_eid = event_index["by_event_id"]
    by_rid = event_index["by_request_id"]
    by_app = event_index["by_applied"]

    # 1. Explicit decision-time event ID (`activeEventIdAtDecision` / `recoveryEventId`)
    for key_name in ("activeEventIdAtDecision", "recoveryEventId", "eventId"):
        eid = str(mr.get(key_name) or "").strip()
        if eid:
            cand = by_eid.get((session_id, timeline_epoch, eid))
            if _event_matches_session_epoch(cand, session_id, timeline_epoch):
                return cand

    # 2. Exact TS `consumedVerdict.requestId` -> `mrev-${requestId}` or direct requestId
    cv = _get_mr_verdict_dict(mr)
    req_id = str(cv.get("requestId") or "").strip()
    if req_id:
        for cand in (
            by_eid.get((session_id, timeline_epoch, f"mrev-{req_id}")),
            by_eid.get((session_id, timeline_epoch, req_id)),
            by_rid.get((session_id, timeline_epoch, req_id)),
        ):
            if _event_matches_session_epoch(cand, session_id, timeline_epoch):
                return cand

    # 3. Legacy `recoveryIncidentId` or `activeOverlay.overlayId` (still strictly partition-scoped!)
    ov = mr.get("activeOverlay") if isinstance(mr.get("activeOverlay"), dict) else {}
    for cid in (mr.get("recoveryIncidentId"), ov.get("overlayId")):
        txt = str(cid or "").strip()
        if txt:
            cand = by_eid.get((session_id, timeline_epoch, txt))
            if _event_matches_session_epoch(cand, session_id, timeline_epoch):
                return cand

    # 4. Exact `(sessionId, timelineEpoch, appliedStep)` triplet
    cand = by_app.get((session_id, timeline_epoch, step_idx))
    if _event_matches_session_epoch(cand, session_id, timeline_epoch):
        return cand

    return None


def _render_turn_v32_context(
    *,
    turn: dict[str, Any],
    run_dir: Path,
    sc_dir: Path,
    out_dir: Path,
    run_id: str,
    sc_id: str,
    expect_think: bool,
    enable_dual_frame: bool = False,
    prev_img_src: Path | None = None,
    strip_mrs_directives: bool = True,
    retract_keys: set[str] | None = None,
) -> dict[str, Any] | None:
    """Render runtime-aligned `v3.2` `(system, user, images, validation_meta)` for a single turn.

    When `strip_mrs_directives=True` (default for Stream B & Stream C), strips `[Meta-Recovery Directive (...)]`
    transient supervision overlays and retracted keys from `workingMemoryDigest` (`R2-17`) before rendering.
    """
    img_src = _resolve_step_screenshot(run_dir, sc_dir, {"screenshotPath": turn.get("beforeScreenshotPath")})
    if img_src is None or not img_src.is_file():
        return None
    obs_b = turn.get("observationBefore") or {}
    surface_mode = _resolve_raw_surface_mode(obs_b)
    is_pixel = surface_mode == "pixel"
    vp = obs_b.get("viewport") or {}
    vw = max(1, int(vp.get("width") or (240 if is_pixel else 1280)))
    vh = max(1, int(vp.get("height") or (160 if is_pixel else 800)))

    elem_detail = _render_raw_elements_block_detailed(obs_b, coord_space="pixel", prompt_mode="v3.2")
    expose_inspect_zone = bool((not is_pixel) and len(elem_detail["truncated_zones"]) > 0)
    run_policy = turn.get("runPolicy") if isinstance(turn.get("runPolicy"), dict) else None
    goal_text = _extract_raw_turn_goal(turn)
    forbidden_patterns = _extract_forbidden_patterns(turn)
    obs_keys = [str(k).strip() for k in (obs_b.get("availableKeys") or []) if str(k).strip()]

    sys_prompt, allowed_caps = build_atomic_system_prompt_v32(
        surface_mode=surface_mode,
        run_policy=run_policy,
        expose_inspect_zone=expose_inspect_zone,
        expose_narrative_search=True,
        forbidden_patterns=forbidden_patterns,
        available_keys=obs_keys or None,
        goal=goal_text,
    )

    # Content-addressed screenshot filenames (`V2-12`) + verified independent copy (`V2-10`)
    img_digest = hashlib.sha256(img_src.read_bytes()).hexdigest()
    rel_img = f"images/atomic/mrs_{run_id}/{sc_id}/{img_digest[:24]}_{img_src.name}"
    dst_img = out_dir / rel_img
    _link_or_copy(img_src, dst_img)
    if dst_img.is_symlink() or not dst_img.is_file() or hashlib.sha256(dst_img.read_bytes()).hexdigest() != img_digest:
        return None
    prev_digest = (
        hashlib.sha256(prev_img_src.read_bytes()).hexdigest()
        if (prev_img_src is not None and prev_img_src.is_file())
        else None
    )
    use_dual = bool(
        enable_dual_frame
        and is_pixel
        and expect_think
        and prev_img_src is not None
        and prev_digest is not None
        and prev_digest != img_digest
    )
    imgs_list = [rel_img]
    img_src_paths: list[Path] = [img_src]
    img_dst_paths: list[Path] = [dst_img]
    img_expected_digests: list[str] = [img_digest]
    if use_dual and prev_img_src is not None and prev_digest is not None:
        prev_rel = f"images/atomic/mrs_{run_id}/{sc_id}/{prev_digest[:24]}_{prev_img_src.name}"
        prev_dst = out_dir / prev_rel
        _link_or_copy(prev_img_src, prev_dst)
        if prev_dst.is_symlink() or not prev_dst.is_file() or hashlib.sha256(prev_dst.read_bytes()).hexdigest() != prev_digest:
            return None
        imgs_list = [prev_rel, rel_img]
        img_src_paths = [prev_img_src, img_src]
        img_dst_paths = [prev_dst, dst_img]
        img_expected_digests = [prev_digest, img_digest]

    render_turn = turn
    stripped_directive = False
    if strip_mrs_directives:
        raw_wm = str(turn.get("workingMemoryDigest") or "")
        clean_wm = strip_meta_recovery_directives(raw_wm, retract_keys=retract_keys)
        raw_adv = str(turn.get("progressAdvisory") or "")
        clean_adv = strip_meta_recovery_directives(raw_adv, retract_keys=retract_keys) if raw_adv else raw_adv
        if clean_wm != raw_wm or clean_adv != raw_adv:
            stripped_directive = True
            render_turn = dict(turn)
            render_turn["workingMemoryDigest"] = clean_wm
            if raw_adv:
                render_turn["progressAdvisory"] = "" if clean_adv == "(empty)" else clean_adv

    # Use strictly pre-turn scratchpad (empty unless caller supplies an explicit attempt scratchpad)
    user_text = _build_raw_turn_user_prompt(
        turn=render_turn,
        is_pixel=is_pixel,
        surface_mode=surface_mode,
        enable_thinking=expect_think,
        rendered_elems=elem_detail["rendered"],
        scratchpad_override=[],
        include_dual_frame=use_dual,
        coord_space="pixel",
        prompt_mode="v3.2",
        enabled_total=elem_detail["enabled_total"],
        disabled_total=elem_detail["disabled_total"],
    )
    declared_keys = [k.lower() for k in obs_keys] or extract_declared_keys_from_prompt(user_text)
    reg_macros = sorted(extract_registered_macros_from_prompt(user_text))
    grounded_places = extract_grounded_place_ids_from_prompt(user_text)

    expected_persisted_m83_anchors = extract_persisted_m83_anchors(
        str(turn.get("workingMemoryDigest") or ""),
        retract_keys=retract_keys if strip_mrs_directives else None,
    )
    actual_persisted_m83_anchors = extract_persisted_m83_anchors(user_text)

    return {
        "sys_prompt": sys_prompt,
        "user_text": user_text,
        "images": imgs_list,
        "surface_mode": surface_mode,
        "is_pixel": is_pixel,
        "viewport": (vw, vh),
        "actionable_refs": elem_detail["actionable_refs"],
        "visible_refs": elem_detail["visible_refs"],
        "elem_map": elem_detail["elem_map"],
        "allowed_caps": allowed_caps,
        "declared_keys": declared_keys if is_pixel else (declared_keys if obs_keys else None),
        "reg_macros": reg_macros,
        "grounded_places": grounded_places,
        "img_src": img_src,
        "image_src_paths": img_src_paths,
        "image_dst_paths": img_dst_paths,
        "image_expected_digests": img_expected_digests,
        "stripped_mrs_directive": stripped_directive,
        "expected_persisted_m83_anchors": expected_persisted_m83_anchors,
        "actual_persisted_m83_anchors": actual_persisted_m83_anchors,
    }


def _select_strided(items: Sequence[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    """Deterministically stride-sample up to `cap` items while preserving diverse `guard_reason` buckets."""
    if cap <= 0 or not items:
        return []
    if len(items) <= cap:
        return list(items)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in items:
        reason = str((row.get("sash_meta") or {}).get("guard_reason") or "general")
        buckets.setdefault(reason, []).append(row)
    keys = sorted(buckets.keys())
    # Compute balanced per-bucket quotas via round-robin allocation
    quotas = {k: 0 for k in keys}
    remaining = cap
    while remaining > 0:
        progressed = False
        for k in keys:
            if remaining <= 0:
                break
            if quotas[k] < len(buckets[k]):
                quotas[k] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    selected: list[dict[str, Any]] = []
    for k in keys:
        b = buckets[k]
        q = quotas[k]
        if q <= 0:
            continue
        if q >= len(b):
            selected.extend(b)
        else:
            for p in range(q):
                idx = min(len(b) - 1, (p * len(b)) // q)
                selected.append(b[idx])
    return selected[:cap]


def _collect_segment_recovery_windows(
    seg_turns: Sequence[dict[str, Any]],
    *,
    session_id: str,
    timeline_epoch: int | None,
    event_index: dict[str, Any],
    offline_info: dict[str, Any] | None,
    offline_fallback: bool,
    stats: dict[str, int],
    counted_shadow_indices: set[int] | None = None,
    seg_is_shadow: bool = False,
) -> list[dict[str, Any]]:
    """Collect deduplicated event-level recovery windows `[applied_idx .. window_end_idx]` inside one worldline (`R2-13`/`R2-14`)."""
    n = len(seg_turns)
    step_to_idx: dict[int, int] = {}
    for i, t in enumerate(seg_turns):
        s_num = int(t.get("stepIndex") or (i + 1))
        step_to_idx.setdefault(s_num, i)

    windows: list[dict[str, Any]] = []
    covered_indices: set[int] = set()

    # Pass 1: Native `meta-recovery-events.jsonl` events strictly belonging to `(session_id, timeline_epoch)`
    matched_events: list[tuple[int, dict[str, Any]]] = []
    for ev in event_index["events"]:
        if not _event_matches_session_epoch(ev, session_id, timeline_epoch):
            continue
        if str(ev.get("mode") or "").strip().lower() == "shadow":
            stats["skipped_shadow_mode"] = stats.get("skipped_shadow_mode", 0) + 1
            continue
        app_step = None
        for sk in ("appliedStep", "interventionStep", "recoveryStep"):
            sv = ev.get(sk)
            if isinstance(sv, int) and not isinstance(sv, bool):
                app_step = sv
                break
        if app_step is None or app_step not in step_to_idx:
            continue
        matched_events.append((step_to_idx[app_step], ev))

    matched_events.sort(key=lambda item: item[0])
    for pos, (applied_idx, ev) in enumerate(matched_events):
        next_applied_idx = matched_events[pos + 1][0] if pos + 1 < len(matched_events) else n
        eval_step = ev.get("evaluatedAtStep")
        if isinstance(eval_step, int) and not isinstance(eval_step, bool) and eval_step in step_to_idx and step_to_idx[eval_step] >= applied_idx:
            win_end_idx = min(step_to_idx[eval_step], next_applied_idx - 1)
        else:
            win_end_idx = applied_idx
            ev_id = str(ev.get("eventId") or ev.get("incidentId") or "").strip()
            app_mr = seg_turns[applied_idx].get("metaReflection") if isinstance(seg_turns[applied_idx].get("metaReflection"), dict) else {}
            app_ov = app_mr.get("activeOverlay") if isinstance(app_mr.get("activeOverlay"), dict) else {}
            app_ov_id = str(app_ov.get("overlayId") or "").strip()
            for j in range(applied_idx + 1, min(next_applied_idx, applied_idx + 9)):
                j_mr = seg_turns[j].get("metaReflection") if isinstance(seg_turns[j].get("metaReflection"), dict) else {}
                if _get_mr_verdict_dict(j_mr):
                    break
                j_ev_id = str(j_mr.get("activeEventIdAtDecision") or "").strip()
                j_ov = j_mr.get("activeOverlay") if isinstance(j_mr.get("activeOverlay"), dict) else {}
                j_ov_id = str(j_ov.get("overlayId") or "").strip()
                if (ev_id and j_ev_id == ev_id) or (app_ov_id and j_ov_id == app_ov_id):
                    win_end_idx = j
                else:
                    break
        win_end_idx = max(applied_idx, min(win_end_idx, n - 1))
        windows.append(
            {
                "applied_idx": applied_idx,
                "window_end_idx": win_end_idx,
                "meta_event": ev,
                "origin": "runtime",
            }
        )
        for j in range(applied_idx, win_end_idx + 1):
            covered_indices.add(j)

    # Pass 2: Runtime `metaReflection` interventions NOT covered by Pass 1 events
    for idx, turn in enumerate(seg_turns):
        if idx in covered_indices:
            continue
        mr = turn.get("metaReflection")
        if not isinstance(mr, dict):
            continue
        verdict_d = _get_mr_verdict_dict(mr)
        verdict_name = _get_mr_classification(verdict_d)
        intervention = _get_mr_intervention(mr)
        has_incident = bool(
            mr.get("recoveryIncidentId")
            or intervention in ("redirect", "detox", "overlay", "planner_replan", "restore", "cool_edge")
            or verdict_name in _LOOP_INTERVENTION_CLASSIFICATIONS
        )
        if not has_incident:
            continue
        step_idx = int(turn.get("stepIndex") or (idx + 1))
        meta_ev = _resolve_turn_meta_event(
            mr=mr,
            session_id=session_id,
            timeline_epoch=timeline_epoch,
            step_idx=step_idx,
            event_index=event_index,
        )
        is_shadow_ev = (
            seg_is_shadow
            or str(mr.get("mode") or "").strip().lower() == "shadow"
            or (isinstance(meta_ev, dict) and str(meta_ev.get("mode") or "").strip().lower() == "shadow")
            or (type(timeline_epoch) is int and (session_id, timeline_epoch, step_idx) in event_index.get("shadow_steps", set()))
        )
        if is_shadow_ev:
            if counted_shadow_indices is None or idx not in counted_shadow_indices:
                stats["skipped_shadow_mode"] = stats.get("skipped_shadow_mode", 0) + 1
                if counted_shadow_indices is not None:
                    counted_shadow_indices.add(idx)
            covered_indices.add(idx)
            continue
        win_end_idx = idx
        app_ov = mr.get("activeOverlay") if isinstance(mr.get("activeOverlay"), dict) else {}
        app_ov_id = str(app_ov.get("overlayId") or "").strip()
        app_ev_id = str(mr.get("activeEventIdAtDecision") or mr.get("recoveryIncidentId") or "").strip()
        for j in range(idx + 1, min(n, idx + 9)):
            if j in covered_indices:
                break
            j_mr = seg_turns[j].get("metaReflection") if isinstance(seg_turns[j].get("metaReflection"), dict) else {}
            if _get_mr_verdict_dict(j_mr):
                break
            j_ov = j_mr.get("activeOverlay") if isinstance(j_mr.get("activeOverlay"), dict) else {}
            j_ov_id = str(j_ov.get("overlayId") or "").strip()
            j_ev_id = str(j_mr.get("activeEventIdAtDecision") or j_mr.get("recoveryIncidentId") or "").strip()
            if (app_ov_id and j_ov_id == app_ov_id) or (app_ev_id and j_ev_id == app_ev_id):
                win_end_idx = j
            else:
                break
        windows.append(
            {
                "applied_idx": idx,
                "window_end_idx": win_end_idx,
                "meta_event": meta_ev,
                "origin": "runtime",
            }
        )
        for j in range(idx, win_end_idx + 1):
            covered_indices.add(j)

    # Pass 3: Offline fallback recovery candidates outside runtime windows (must pass unified admission gate `V2-13`!)
    if offline_info is not None and offline_fallback:
        for idx in offline_info["offline_recovery_candidates"]:
            if idx not in covered_indices:
                cand_step = int(seg_turns[idx].get("stepIndex") or (idx + 1))
                cand_mr = seg_turns[idx].get("metaReflection") if isinstance(seg_turns[idx].get("metaReflection"), dict) else {}
                cand_ev = _resolve_turn_meta_event(
                    mr=cand_mr,
                    session_id=session_id,
                    timeline_epoch=timeline_epoch,
                    step_idx=cand_step,
                    event_index=event_index,
                )
                step_is_shadow = seg_is_shadow or (
                    type(timeline_epoch) is int
                    and (session_id, timeline_epoch, cand_step) in event_index.get("shadow_steps", set())
                )
                disp_ok, disp_reason = _is_turn_dispatched_and_allowed(
                    seg_turns[idx],
                    meta_event=cand_ev,
                    is_shadow_context=step_is_shadow,
                )
                if not disp_ok:
                    if disp_reason == "shadow_mode_diagnostic_only":
                        if counted_shadow_indices is None or idx not in counted_shadow_indices:
                            stats["skipped_shadow_mode"] = stats.get("skipped_shadow_mode", 0) + 1
                            if counted_shadow_indices is not None:
                                counted_shadow_indices.add(idx)
                    else:
                        stats["skipped_not_dispatched"] = stats.get("skipped_not_dispatched", 0) + 1
                    continue
                windows.append(
                    {
                        "applied_idx": idx,
                        "window_end_idx": idx,
                        "meta_event": None,
                        "origin": "offline",
                    }
                )
                covered_indices.add(idx)

    windows.sort(key=lambda w: int(w["applied_idx"]))
    # Assign hard `evidence_end_idx` fence across ALL independent recovery windows (both runtime AND offline, `V2-11`)
    # so neither a runtime nor an offline recovery window can borrow progress from a subsequent recovery window!
    all_window_starts = sorted(int(w["applied_idx"]) for w in windows)
    for w in windows:
        a_idx = int(w["applied_idx"])
        next_win = next((s_idx for s_idx in all_window_starts if s_idx > a_idx), n)
        w["window_end_idx"] = max(a_idx, min(int(w["window_end_idx"]), next_win - 1))
        w["evidence_end_idx"] = max(int(w["window_end_idx"]), min(n - 1, next_win - 1))
    return windows


def extract_meta_recovery_samples(
    run_dirs: Sequence[Path | str],
    out_dir: Path | str,
    *,
    stats: dict[str, int] | None = None,
    include_r2_sft: bool = True,
    allow_r2_dpo: bool = False,
    max_repetition_guard_ratio: float | None = 0.35,
    allow_standalone_repetition_guard: bool = True,
    max_standalone_repetition_guard: int = 32,
    enable_dual_frame: bool = False,
    followup_window: tuple[int, int] = (8, 12),
    offline_fallback: bool = True,
    max_turns_per_episode: int | None = None,
) -> dict[str, Any]:
    """Extract three-way M8-4/M8.2 Meta-Recovery training streams (`R0..R3` graded, verifiable same-context DPO).

    Streams:
    - Stream A (`same_context_dpo`): `subkind='meta_recovery_same_ctx_dpo'`, strictly recovered from a unique
      runtime-marked `audit_rejected` (`mrs_decision_edge_cooling_redirect`) attempt (`R2-18`), independent from
      Stream B's detoxed context.
    - Stream B (`detoxed_recovery_sft`): `category='meta_recovery'`, `subkind='detoxed_recovery_sft'`
      (`R3` primary / optional `R2` secondary; `R0`/`R1`/`shadow`/un-dispatched strictly blocked; decoupled
      causal Pivot selection (`R2-13`); `[Meta-Recovery Directive]` stripped (`R2-17`); runtime-approved
      `memoryNotesWritten` enforced (`R2-19`)).
    - Stream C (`repetition_guard_sft`): `category='meta_recovery'`, `subkind='legitimate_repetition_guard_sft'`
      (`genuine_slow_progress`, high-novelty reading, necessary refusal-popup dismissal including skipped
      `appliedStep` dismissals, legitimate wait), ratio-capped via `max_repetition_guard_ratio`.
    """
    st = stats if stats is not None else {}
    for k in (
        "incidents_total",
        "grade_R0",
        "grade_R1",
        "grade_R2",
        "grade_R3",
        "emitted_detoxed_recovery_sft",
        "emitted_same_context_dpo",
        "emitted_repetition_guard_sft",
        "skipped_r0_or_relapsed",
        "skipped_r1_diagnostic_only",
        "skipped_cross_context_dpo",
        "skipped_unverified_same_context",
        "skipped_shadow_mode",
        "skipped_not_dispatched",
        "skipped_no_verified_pivot",
        "skipped_validation_fail",
        "skipped_missing_image",
        "unattributed_meta_events",
        "pivots_shifted_from_applied_step",
        "stripped_mrs_directive_turns",
        "offline_dead_loop_turns",
        "offline_genuine_slow_progress_turns",
        "offline_necessary_dismissal_turns",
    ):
        st.setdefault(k, 0)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    detoxed_recovery_sft: list[dict[str, Any]] = []
    same_context_dpo: list[dict[str, Any]] = []
    raw_repetition_guards: list[dict[str, Any]] = []
    incidents_ledger: list[dict[str, Any]] = []
    offline_summary: dict[str, dict[str, Any]] = {}
    seen_files: set[Path] = set()

    for raw_run_dir in run_dirs:
        run_dir = Path(raw_run_dir)
        if not run_dir.is_dir():
            continue
        run_id = run_dir.name
        for raw_path in sorted(run_dir.glob("*/sft_raw_turns.jsonl")):
            resolved_p = raw_path.resolve()
            if resolved_p in seen_files or not raw_path.is_file() or raw_path.stat().st_size == 0:
                continue
            seen_files.add(resolved_p)
            sc_dir = raw_path.parent
            sc_id = sc_dir.name
            event_index = _load_meta_recovery_events(run_dir, sc_dir)
            st["unattributed_meta_events"] += len(event_index.get("unattributed_events") or ())

            raw_turns: list[dict[str, Any]] = []
            for ln in raw_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                raw_turns.append(json.loads(ln))
                if max_turns_per_episode is not None and len(raw_turns) >= int(max_turns_per_episode):
                    break
            if not raw_turns:
                continue

            # Strictly partition by `(sessionId, timelineEpoch)` BEFORE offline analysis, grading, pivot selection, or dual-frame (`R2-14`)
            segments = _partition_turns_by_session_epoch(raw_turns, default_session=f"{run_id}:{sc_id}")
            ep_dead_cnt = 0
            ep_slow_cnt = 0
            ep_dismiss_cnt = 0
            ep_offline_cands: list[int] = []
            ep_has_offline = False

            for seg in segments:
                seg_turns: list[dict[str, Any]] = seg["turns"]
                seg_global_indices: list[int] = seg["global_indices"]
                session_id = str(seg["session_id"] or f"{run_id}:{sc_id}")
                timeline_epoch: int | None = seg["timeline_epoch"] if type(seg["timeline_epoch"]) is int else None
                epoch_tag = f"e{timeline_epoch}" if timeline_epoch is not None else "elegacy"
                seg_is_shadow = (
                    type(timeline_epoch) is int
                    and (session_id, timeline_epoch) in event_index.get("shadow_worldlines", set())
                )
                if not seg_turns:
                    continue

                has_runtime_mrs = any(isinstance(t.get("metaReflection"), dict) for t in seg_turns)
                offline_info = analyze_trajectory_offline_mrs(seg_turns) if (offline_fallback or not has_runtime_mrs) else None
                if offline_info is not None:
                    ep_has_offline = True
                    ep_dead_cnt += len(offline_info["dead_loop_indices"])
                    ep_slow_cnt += len(offline_info["genuine_slow_progress_indices"])
                    ep_dismiss_cnt += len(offline_info["necessary_dismissal_indices"])
                    ep_offline_cands.extend(seg_global_indices[k] for k in offline_info["offline_recovery_candidates"])
                    st["offline_dead_loop_turns"] += len(offline_info["dead_loop_indices"])
                    st["offline_genuine_slow_progress_turns"] += len(offline_info["genuine_slow_progress_indices"])
                    st["offline_necessary_dismissal_turns"] += len(offline_info["necessary_dismissal_indices"])

                counted_shadow_indices: set[int] = set()
                recovery_windows = _collect_segment_recovery_windows(
                    seg_turns,
                    session_id=session_id,
                    timeline_epoch=timeline_epoch,
                    event_index=event_index,
                    offline_info=offline_info,
                    offline_fallback=offline_fallback,
                    stats=st,
                    counted_shadow_indices=counted_shadow_indices,
                    seg_is_shadow=seg_is_shadow,
                )

                # Track ONLY indices actually selected as verified causal Pivots (`R2-13`), so skipped `dismissed` steps remain eligible for Stream C!
                selected_pivot_indices: set[int] = set()

                for win in recovery_windows:
                    applied_idx = int(win["applied_idx"])
                    win_end_idx = int(win["window_end_idx"])
                    evidence_end_idx = int(win.get("evidence_end_idx", len(seg_turns) - 1))
                    meta_ev = win["meta_event"]
                    inc_origin = str(win["origin"])

                    applied_turn = seg_turns[applied_idx]
                    applied_mr = applied_turn.get("metaReflection") if isinstance(applied_turn.get("metaReflection"), dict) else {}
                    applied_step = int(applied_turn.get("stepIndex") or (applied_idx + 1))
                    inc_id = _get_mr_incident_id(applied_mr, session_id, applied_step, meta_ev)

                    pivot_idx, grade_res = select_verified_recovery_pivot(
                        seg_turns,
                        applied_index=applied_idx,
                        window_end_index=win_end_idx,
                        meta_event=meta_ev,
                        followup_window=followup_window,
                        evidence_end_index=evidence_end_idx,
                    )
                    grade = grade_res["grade"]
                    st["incidents_total"] += 1
                    st[f"grade_{grade}"] = st.get(f"grade_{grade}", 0) + 1

                    if pivot_idx is None:
                        eff_intervention = _get_mr_intervention(applied_mr)
                        action_source = str(
                            applied_mr.get("actionSource")
                            or (meta_ev or {}).get("actionSource")
                            or ("kernel_redirect" if eff_intervention == "redirect" else "strategist")
                        ).strip().lower()
                        incidents_ledger.append(
                            {
                                "incident_id": inc_id,
                                "session_id": session_id,
                                "timeline_epoch": timeline_epoch,
                                "scenario_id": sc_id,
                                "applied_step": applied_step,
                                "pivot_step": None,
                                "step_index": applied_step,
                                "origin": inc_origin,
                                "action_source": action_source,
                                "grade": grade,
                                "relapsed": grade_res["relapsed"],
                                "progress_signals": grade_res["progress_signals"],
                                "reason": grade_res["reason"],
                            }
                        )
                        if grade == "R0":
                            st["skipped_r0_or_relapsed"] += 1
                            if "no_verified_recovery_pivot" in str(grade_res.get("reason") or ""):
                                st["skipped_no_verified_pivot"] += 1
                            elif str(grade_res.get("reason") or "") in ("not_dispatched", "receipt_not_closed", "blocked_by_policy") or str(grade_res.get("reason") or "").startswith("policy_blocked_effect"):
                                st["skipped_not_dispatched"] += 1
                        elif grade == "R1":
                            st["skipped_r1_diagnostic_only"] += 1
                        continue

                    selected_pivot_indices.add(pivot_idx)
                    if pivot_idx != applied_idx:
                        st["pivots_shifted_from_applied_step"] += 1

                    turn = seg_turns[pivot_idx]
                    mr = turn.get("metaReflection") if isinstance(turn.get("metaReflection"), dict) else {}
                    step_idx = int(turn.get("stepIndex") or (pivot_idx + 1))

                    eff_intervention = _get_mr_intervention(mr)
                    if pivot_idx == applied_idx:
                        action_source = str(
                            mr.get("actionSource")
                            or (meta_ev or {}).get("actionSource")
                            or ("kernel_redirect" if eff_intervention == "redirect" else "strategist")
                        ).strip().lower()
                    else:
                        action_source = str(
                            mr.get("actionSource")
                            or ("kernel_redirect" if eff_intervention == "redirect" else "strategist")
                        ).strip().lower()

                    incidents_ledger.append(
                        {
                            "incident_id": inc_id,
                            "session_id": session_id,
                            "timeline_epoch": timeline_epoch,
                            "scenario_id": sc_id,
                            "applied_step": applied_step,
                            "pivot_step": step_idx,
                            "step_index": step_idx,
                            "origin": inc_origin,
                            "action_source": action_source,
                            "grade": grade,
                            "relapsed": grade_res["relapsed"],
                            "progress_signals": grade_res["progress_signals"],
                            "reason": grade_res["reason"],
                        }
                    )

                    if grade == "R0":
                        st["skipped_r0_or_relapsed"] += 1
                        continue
                    if grade == "R1":
                        st["skipped_r1_diagnostic_only"] += 1
                        continue
                    if grade == "R2" and not include_r2_sft:
                        continue

                    # Dual-frame `prev_img` stays strictly within the SAME `(session_id, timeline_epoch)` segment (`R2-14`)!
                    prev_img = (
                        _resolve_step_screenshot(run_dir, sc_dir, {"screenshotPath": seg_turns[pivot_idx - 1].get("beforeScreenshotPath")})
                        if pivot_idx > 0
                        else None
                    )
                    expect_think = bool(turn.get("enableThinking"))
                    if not expect_think:
                        for att in turn.get("llmAttempts") or ():
                            if isinstance(att, dict) and att.get("enableThinking"):
                                expect_think = True
                                break

                    retract_keys = _get_mr_retracted_keys(applied_mr, meta_ev) | _get_mr_retracted_keys(mr, None)
                    ctx = _render_turn_v32_context(
                        turn=turn,
                        run_dir=run_dir,
                        sc_dir=sc_dir,
                        out_dir=out_p,
                        run_id=run_id,
                        sc_id=sc_id,
                        expect_think=expect_think,
                        enable_dual_frame=enable_dual_frame,
                        prev_img_src=prev_img,
                        strip_mrs_directives=True,
                        retract_keys=retract_keys,
                    )
                    if ctx is None:
                        st["skipped_missing_image"] += 1
                        continue
                    if ctx.get("stripped_mrs_directive"):
                        st["stripped_mrs_directive_turns"] += 1

                    clean_reply, rep_err = _build_clean_recovery_reply(
                        turn=turn,
                        action_source=action_source,
                        expect_think=expect_think,
                        element_names_by_ref=ctx["elem_map"] if (not ctx["is_pixel"] and ctx["elem_map"]) else None,
                        grounded_places=ctx["grounded_places"],
                        coord_space="pixel",
                        viewport=ctx["viewport"],
                        meta_event=meta_ev if pivot_idx == applied_idx else None,
                        retract_keys=retract_keys,
                        stats=st,
                    )
                    if not clean_reply:
                        st["skipped_validation_fail"] += 1
                        continue

                    vr = validate_atomic_sft_reply(
                        clean_reply,
                        valid_refs=ctx["actionable_refs"] if not ctx["is_pixel"] else None,
                        expect_think=expect_think,
                        strict_json=True,
                        declared_keys=ctx["declared_keys"],
                        registered_macros=ctx["reg_macros"],
                        forbid_transient_memory_refs=True,
                        allowed_episode_place_ids=ctx["grounded_places"],
                        prompt_mode="v3.2",
                        allowed_capabilities=ctx["allowed_caps"],
                        coord_space="pixel",
                        viewport=ctx["viewport"],
                    )
                    if not vr.get("ok"):
                        st["skipped_validation_fail"] += 1
                        continue

                    # Stream B: Detoxed / Sanitized Recovery SFT (directive-free `ctx`, approved `memoryNotesWritten`)
                    sft_sample = _make_sample(
                        system_prompt=ctx["sys_prompt"],
                        user_text=ctx["user_text"],
                        assistant_reply=clean_reply,
                        images=ctx["images"],
                        meta={
                            "stage": "atomic_v4_6_meta_recovery",
                            "source": "meta_recovery_pipeline",
                            "prompt_format_version": "v3.2",
                            "diagnostic_policy": "advisory_progress",
                            "category": "meta_recovery" if expect_think else "tier1_meta_recovery",
                            "subkind": "detoxed_recovery_sft",
                            "recovery_grade": grade,
                            "sample_weight": 1.0 if grade == "R3" else 0.5,
                            "action_source": action_source,
                            "incident_id": inc_id,
                            "incident_origin": inc_origin,
                            "applied_step": applied_step,
                            "pivot_step": step_idx,
                            "timeline_epoch": timeline_epoch,
                            "progress_signals": grade_res["progress_signals"],
                            "surface": ctx["surface_mode"],
                            "coord_space": "pixel",
                            "viewport": list(ctx["viewport"]),
                            "tier": "tier2_escalated" if expect_think else "tier1_direct",
                            "game_id": str(turn.get("gameId") or ctx["surface_mode"]),
                            "run_id": run_id,
                            "scenario_id": sc_id,
                            "step_index": step_idx,
                            "think_chars": vr["think_chars"],
                            "valid_refs": ctx["actionable_refs"] if not ctx["is_pixel"] else None,
                            "visible_refs": ctx["visible_refs"] if not ctx["is_pixel"] else None,
                            "allowed_capabilities": ctx["allowed_caps"],
                            "element_names_by_ref": ctx["elem_map"] if not ctx["is_pixel"] else None,
                            "expected_persisted_m83_anchors": list(ctx.get("expected_persisted_m83_anchors") or ()),
                            "group_key": f"mrs:{session_id}:{epoch_tag}",
                        },
                    )
                    if audit_atomic_sample_m2_6(sft_sample).get("ok"):
                        detoxed_recovery_sft.append(sft_sample)
                        st["emitted_detoxed_recovery_sft"] += 1
                    else:
                        st["skipped_validation_fail"] += 1
                        continue

                    # Stream A: Verifiable Same-Context On-Policy DPO (`R2-18`)
                    # Uses ONLY the verified recorded `audit_rejected` (`mrs_decision_edge_cooling_redirect`) attempt context,
                    # completely independent from Stream B's detoxed `ctx`!
                    if grade == "R3" or (grade == "R2" and allow_r2_dpo):
                        orig_raw_any, _, derived_from_verified = _extract_native_redirect_original_proposal(turn, mr, meta_ev if pivot_idx == applied_idx else None)
                        has_redirect_signal = bool(
                            orig_raw_any
                            or action_source == "kernel_redirect"
                            or eff_intervention == "redirect"
                        )
                        if has_redirect_signal:
                            is_detoxed_mismatch = _is_turn_context_detoxed_relative_to_original(
                                turn,
                                mr,
                                meta_ev if pivot_idx == applied_idx else None,
                                retract_keys,
                                action_source,
                                derived_from_same_turn_attempt=derived_from_verified,
                            )
                            if is_detoxed_mismatch:
                                st["skipped_cross_context_dpo"] += 1
                            else:
                                dpo_ctx, dpo_ctx_err = _recover_verifiable_same_context_for_dpo(
                                    turn=turn,
                                    mr=mr,
                                    meta_event=meta_ev if pivot_idx == applied_idx else None,
                                    ctx=ctx,
                                    step_idx=step_idx,
                                    expect_think=expect_think,
                                )
                                if dpo_ctx is None:
                                    if dpo_ctx_err == "cross_context_mismatch":
                                        st["skipped_cross_context_dpo"] += 1
                                    else:
                                        st["skipped_unverified_same_context"] += 1
                                else:
                                    dpo_chosen_reply = _align_synthesized_dpo_chosen_think_style(
                                        clean_reply,
                                        dpo_ctx["rejected_reply"],
                                    )
                                    dpo_pair, dpo_err = build_same_context_meta_recovery_dpo_pair(
                                        chosen_system=dpo_ctx["system_prompt"],
                                        chosen_user=dpo_ctx["user_text"],
                                        chosen_images=dpo_ctx["images"],
                                        chosen_reply=dpo_chosen_reply,
                                        rejected_system=dpo_ctx["system_prompt"],
                                        rejected_user=dpo_ctx["user_text"],
                                        rejected_images=dpo_ctx["images"],
                                        rejected_reply=dpo_ctx["rejected_reply"],
                                        recovery_grade=grade,
                                        allow_r2=allow_r2_dpo,
                                        valid_refs=ctx["actionable_refs"] if not ctx["is_pixel"] else None,
                                        declared_keys=ctx["declared_keys"],
                                        allowed_capabilities=ctx["allowed_caps"],
                                        coord_space="pixel",
                                        viewport=ctx["viewport"],
                                        expect_think=expect_think,
                                        meta={
                                            "action_source": action_source,
                                            "incident_id": inc_id,
                                            "applied_step": applied_step,
                                            "pivot_step": step_idx,
                                            "timeline_epoch": timeline_epoch,
                                            "verified_redirect_attempt_index": dpo_ctx["attempt_index"],
                                            "surface": ctx["surface_mode"],
                                            "game_id": str(turn.get("gameId") or ctx["surface_mode"]),
                                            "run_id": run_id,
                                            "scenario_id": sc_id,
                                            "step_index": step_idx,
                                            "group_key": f"mrs:{session_id}:{epoch_tag}",
                                        },
                                    )
                                    if dpo_pair is not None:
                                        same_context_dpo.append(dpo_pair)
                                        st["emitted_same_context_dpo"] += 1
                                    elif dpo_err == "cross_context_mismatch":
                                        st["skipped_cross_context_dpo"] += 1
                                    else:
                                        st["skipped_unverified_same_context"] += 1

                # Process Stream C: Legitimate Repetition Protection Samples
                # Only exclude `selected_pivot_indices` (`R2-13`), so skipped `dismissed` appliedSteps (e.g. LHV-3 s312) flow here!
                # Also propagate event-level `shadow` ownership to the unified gate (`V2-13`)!
                def _guard_admitted(g_idx: int) -> tuple[bool, str]:
                    g_turn = seg_turns[g_idx]
                    g_step = int(g_turn.get("stepIndex") or (g_idx + 1))
                    g_mr = g_turn.get("metaReflection") if isinstance(g_turn.get("metaReflection"), dict) else {}
                    g_ev = _resolve_turn_meta_event(
                        mr=g_mr,
                        session_id=session_id,
                        timeline_epoch=timeline_epoch,
                        step_idx=g_step,
                        event_index=event_index,
                    )
                    g_is_shadow = seg_is_shadow or (
                        type(timeline_epoch) is int
                        and (session_id, timeline_epoch, g_step) in event_index.get("shadow_steps", set())
                    )
                    return _is_turn_dispatched_and_allowed(
                        g_turn,
                        meta_event=g_ev,
                        is_shadow_context=g_is_shadow,
                    )

                guard_candidates: list[tuple[int, str]] = []
                seen_guard_idx: set[int] = set()
                for idx, turn in enumerate(seg_turns):
                    if idx in selected_pivot_indices:
                        continue
                    disp_ok, disp_reason = _guard_admitted(idx)
                    if not disp_ok:
                        if disp_reason == "shadow_mode_diagnostic_only" and idx not in counted_shadow_indices:
                            st["skipped_shadow_mode"] += 1
                            counted_shadow_indices.add(idx)
                        continue
                    mr = turn.get("metaReflection") if isinstance(turn.get("metaReflection"), dict) else {}
                    verdict_d = _get_mr_verdict_dict(mr)
                    verdict_name = _get_mr_classification(verdict_d)
                    if verdict_name in _HEALTHY_PROGRESS_CLASSIFICATIONS:
                        guard_candidates.append((idx, f"runtime_{verdict_name}"))
                        seen_guard_idx.add(idx)
                    elif (
                        mr.get("isNecessaryDismissAction") is True
                        or str(mr.get("semanticOutcomeTag") or "").strip().lower() == "dismissed"
                        or str(mr.get("semanticOutcome") or "").strip().lower() == "dismissed_to_hub"
                    ):
                        guard_candidates.append((idx, "necessary_popup_dismissal"))
                        seen_guard_idx.add(idx)

                if offline_info is not None:
                    for idx in offline_info["necessary_dismissal_indices"]:
                        if idx not in seen_guard_idx and idx not in selected_pivot_indices:
                            if _guard_admitted(idx)[0]:
                                guard_candidates.append((idx, "necessary_popup_dismissal"))
                                seen_guard_idx.add(idx)
                    for idx in offline_info["genuine_slow_progress_indices"]:
                        if idx not in seen_guard_idx and idx not in selected_pivot_indices:
                            if _guard_admitted(idx)[0]:
                                guard_candidates.append((idx, "high_novelty_reading"))
                                seen_guard_idx.add(idx)
                    for idx in offline_info["legitimate_wait_indices"]:
                        if idx not in seen_guard_idx and idx not in selected_pivot_indices:
                            if _guard_admitted(idx)[0]:
                                guard_candidates.append((idx, "legitimate_wait"))
                                seen_guard_idx.add(idx)

                for idx, guard_reason in guard_candidates:
                    turn = seg_turns[idx]
                    step_idx = int(turn.get("stepIndex") or (idx + 1))
                    mr = turn.get("metaReflection") if isinstance(turn.get("metaReflection"), dict) else {}
                    guard_retract = _get_mr_retracted_keys(mr, None)
                    attempts = [a for a in (turn.get("llmAttempts") or []) if isinstance(a, dict)]
                    accepted = [a for a in attempts if str(a.get("phase") or "") in ("accepted_act", "accepted_macro")]
                    expect_think = bool(accepted[-1].get("enableThinking")) if accepted else bool(turn.get("enableThinking"))

                    ctx = _render_turn_v32_context(
                        turn=turn,
                        run_dir=run_dir,
                        sc_dir=sc_dir,
                        out_dir=out_p,
                        run_id=run_id,
                        sc_id=sc_id,
                        expect_think=expect_think,
                        enable_dual_frame=False,
                        strip_mrs_directives=True,
                        retract_keys=guard_retract,
                    )
                    if ctx is None:
                        st["skipped_missing_image"] += 1
                        continue
                    if ctx.get("stripped_mrs_directive"):
                        st["stripped_mrs_directive_turns"] += 1

                    elem_map_for_san = ctx["elem_map"] if (not ctx["is_pixel"] and ctx["elem_map"]) else None
                    if accepted:
                        reply = _format_raw_attempt_reply(
                            attempt=accepted[-1],
                            turn=turn,
                            expect_think=expect_think,
                            element_names_by_ref=elem_map_for_san,
                            allowed_episode_place_ids=ctx["grounded_places"],
                            mem_sanitize_stats=st,
                            prompt_mode="v3.2",
                            allow_chosen_thought_fallback=True,
                            coord_space="pixel",
                            viewport=ctx["viewport"],
                        )
                    else:
                        exec_act = _extract_action_dict(turn)
                        if not exec_act or not exec_act.get("op"):
                            continue
                        dec = {
                            "mode": "act",
                            "action": exec_act,
                            "goalStatus": "in_progress",
                            "rationale": str(turn.get("chosenRationale") or "Continue verified progressing repetition."),
                            "memoryNotes": [],
                        }
                        js = json.dumps(dec, ensure_ascii=False, separators=(",", ":"))
                        if expect_think:
                            th = compress_concise_think(str(turn.get("chosenThought") or ""), dec["rationale"], action_summary=extract_turn_action_signature(exec_act))
                            reply = f"<think>{th}</think>\n{js}"
                        else:
                            reply = js

                    # Enforce runtime-approved `memoryNotesWritten` on Stream C as well (`R2-19`)
                    reply = _apply_approved_memory_notes(
                        reply,
                        turn=turn,
                        retract_keys=guard_retract,
                        is_redirect=False,
                        element_names_by_ref=elem_map_for_san,
                        grounded_places=ctx["grounded_places"],
                        stats=st,
                    )

                    vr = validate_atomic_sft_reply(
                        reply,
                        valid_refs=ctx["actionable_refs"] if not ctx["is_pixel"] else None,
                        expect_think=expect_think,
                        strict_json=True,
                        declared_keys=ctx["declared_keys"],
                        registered_macros=ctx["reg_macros"],
                        forbid_transient_memory_refs=True,
                        allowed_episode_place_ids=ctx["grounded_places"],
                        prompt_mode="v3.2",
                        allowed_capabilities=ctx["allowed_caps"],
                        coord_space="pixel",
                        viewport=ctx["viewport"],
                    )
                    if not vr.get("ok"):
                        st["skipped_validation_fail"] += 1
                        continue

                    guard_sample = _make_sample(
                        system_prompt=ctx["sys_prompt"],
                        user_text=ctx["user_text"],
                        assistant_reply=reply,
                        images=ctx["images"],
                        meta={
                            "stage": "atomic_v4_6_meta_recovery",
                            "source": "meta_recovery_pipeline",
                            "prompt_format_version": "v3.2",
                            "diagnostic_policy": "advisory_progress",
                            "category": "meta_recovery" if expect_think else "tier1_meta_recovery",
                            "subkind": "legitimate_repetition_guard_sft",
                            "guard_reason": guard_reason,
                            "timeline_epoch": timeline_epoch,
                            "surface": ctx["surface_mode"],
                            "coord_space": "pixel",
                            "viewport": list(ctx["viewport"]),
                            "tier": "tier2_escalated" if expect_think else "tier1_direct",
                            "game_id": str(turn.get("gameId") or ctx["surface_mode"]),
                            "run_id": run_id,
                            "scenario_id": sc_id,
                            "step_index": step_idx,
                            "think_chars": vr["think_chars"],
                            "valid_refs": ctx["actionable_refs"] if not ctx["is_pixel"] else None,
                            "visible_refs": ctx["visible_refs"] if not ctx["is_pixel"] else None,
                            "allowed_capabilities": ctx["allowed_caps"],
                            "element_names_by_ref": ctx["elem_map"] if not ctx["is_pixel"] else None,
                            "expected_persisted_m83_anchors": list(ctx.get("expected_persisted_m83_anchors") or ()),
                            "group_key": f"mrs:{session_id}:{epoch_tag}",
                        },
                    )
                    if audit_atomic_sample_m2_6(guard_sample).get("ok"):
                        raw_repetition_guards.append(guard_sample)
                    else:
                        st["skipped_validation_fail"] += 1

            if ep_has_offline:
                ep_key = f"{run_id}/{sc_id}"
                offline_summary[ep_key] = {
                    "turn_count": len(raw_turns),
                    "dead_loop_count": ep_dead_cnt,
                    "genuine_slow_progress_count": ep_slow_cnt,
                    "necessary_dismissal_count": ep_dismiss_cnt,
                    "offline_recovery_candidates": ep_offline_cands,
                }

    # Apply controlled repetition-guard balance cap (`max_repetition_guard_ratio`)
    recovery_count = len(detoxed_recovery_sft) + len(same_context_dpo)
    if recovery_count > 0 and max_repetition_guard_ratio is not None:
        r = max(0.0, min(0.95, float(max_repetition_guard_ratio)))
        max_guard = int(math.floor((float(recovery_count) * r) / max(1e-6, 1.0 - r)))
        repetition_guard_sft = _select_strided(raw_repetition_guards, max_guard)
    elif recovery_count == 0 and allow_standalone_repetition_guard:
        repetition_guard_sft = _select_strided(raw_repetition_guards, max(0, int(max_standalone_repetition_guard)))
    else:
        repetition_guard_sft = list(raw_repetition_guards)

    st["emitted_repetition_guard_sft"] = len(repetition_guard_sft)

    return {
        "detoxed_recovery_sft": detoxed_recovery_sft,
        "same_context_dpo": same_context_dpo,
        "repetition_guard_sft": repetition_guard_sft,
        "sft_samples": [*detoxed_recovery_sft, *repetition_guard_sft],
        "dpo_pairs": same_context_dpo,
        "incidents": incidents_ledger,
        "offline_analysis": offline_summary,
        "stats": st,
    }


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def harvest_and_audit_v32_live_runs(
    run_dirs: Sequence[Path | str],
    out_dir: Path | str,
    *,
    include_r2_sft: bool = True,
    allow_r2_dpo: bool = False,
    max_repetition_guard_ratio: float | None = 0.35,
    allow_standalone_repetition_guard: bool = True,
    max_standalone_repetition_guard: int = 32,
    enable_dual_frame: bool = False,
    followup_window: tuple[int, int] = (8, 12),
    offline_fallback: bool = True,
) -> dict[str, Any]:
    """Run unified read-only `v3.2` live-run harvest & quality audit across multiple run directories.

    Exports:
    - `detoxed_recovery_sft.jsonl`
    - `same_context_dpo.jsonl`
    - `repetition_guard_sft.jsonl`
    - `sft_all.jsonl`
    - `incidents_ledger.jsonl`
    - `live_harvest_audit_report.json` (per-run / per-game / per-stream counts, M2-6 hard-gate pass rate,
      MRS directive leakage check, M8.3 verified-anchor preservation counts, and full skip-reason breakdown).
    """
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    all_detoxed: list[dict[str, Any]] = []
    all_dpo: list[dict[str, Any]] = []
    all_guards_raw: list[dict[str, Any]] = []
    all_incidents: list[dict[str, Any]] = []
    per_run_reports: list[dict[str, Any]] = []
    per_game_summary: dict[str, dict[str, Any]] = {}
    global_skip_reasons: Counter[str] = Counter()
    global_grades: Counter[str] = Counter()
    global_stats: Counter[str] = Counter()

    def _ensure_game_bucket(game_id: str) -> dict[str, Any]:
        gid = str(game_id or "unknown").strip() or "unknown"
        if gid not in per_game_summary:
            per_game_summary[gid] = {
                "runs": [],
                "raw_turns": 0,
                "incidents_total": 0,
                "grades": {"R0": 0, "R1": 0, "R2": 0, "R3": 0},
                "detoxed_recovery_sft": 0,
                "same_context_dpo": 0,
                "repetition_guard_sft": 0,
                "m2_6_pass": 0,
                "m2_6_total": 0,
                "mrs_directive_leaks_sft": 0,
                "m83_anchors_preserved_sft": 0,
            }
        return per_game_summary[gid]

    for raw_dir in run_dirs:
        run_p = Path(raw_dir)
        run_id = run_p.name
        if not run_p.is_dir():
            per_run_reports.append(
                {
                    "run_id": run_id,
                    "path": str(run_p),
                    "exists": False,
                    "status": "missing_dir",
                }
            )
            global_skip_reasons["missing_run_dir"] += 1
            continue

        raw_files = sorted(run_p.glob("*/sft_raw_turns.jsonl"))
        turn_count = 0
        run_games: set[str] = set()
        raw_m83_anchor_turns = 0
        raw_mrs_directive_turns = 0
        for rf in raw_files:
            if not rf.is_file():
                continue
            for ln in rf.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                turn_count += 1
                try:
                    t_obj = json.loads(ln)
                except ValueError:
                    continue
                gid = str(t_obj.get("gameId") or "").strip()
                if gid:
                    run_games.add(gid)
                wm = str(t_obj.get("workingMemoryDigest") or "")
                if count_m83_verified_anchors(wm)["total"] > 0:
                    raw_m83_anchor_turns += 1
                if find_mrs_directive_leaks(wm):
                    raw_mrs_directive_turns += 1

        # Harvest with uncapped Stream C per-run first; apply global ratio cap cleanly after merging
        res = extract_meta_recovery_samples(
            [run_p],
            out_p,
            include_r2_sft=include_r2_sft,
            allow_r2_dpo=allow_r2_dpo,
            max_repetition_guard_ratio=None,
            allow_standalone_repetition_guard=True,
            max_standalone_repetition_guard=100000,
            enable_dual_frame=enable_dual_frame,
            followup_window=followup_window,
            offline_fallback=offline_fallback,
        )
        r_detoxed = list(res["detoxed_recovery_sft"])
        r_dpo = list(res["same_context_dpo"])
        r_guards = list(res["repetition_guard_sft"])
        r_incidents = list(res["incidents"])
        r_stats = dict(res["stats"])

        # Per-run M2-6 audit + MRS leak check + M8.3 anchor preservation check
        r_m26_pass = 0
        r_m26_fail = 0
        r_leaks_sft = 0
        r_m83_anchors_sft = 0
        r_m26_fail_reasons: Counter[str] = Counter()

        for s in (*r_detoxed, *r_guards):
            chk = audit_atomic_sample_m2_6(s)
            if chk.get("ok"):
                r_m26_pass += 1
            else:
                r_m26_fail += 1
                r_m26_fail_reasons[str(chk.get("error") or "unknown")] += 1
            u_txt = str((s.get("messages") or [{}, {}])[1].get("content") or "")
            if find_mrs_directive_leaks(u_txt):
                r_leaks_sft += 1
            r_m83_anchors_sft += count_m83_verified_anchors(u_txt)["total"]

        for d in r_dpo:
            chk = audit_atomic_sample_m2_6(d)
            if chk.get("ok"):
                r_m26_pass += 1
            else:
                r_m26_fail += 1
                r_m26_fail_reasons[str(chk.get("error") or "unknown")] += 1

        run_skip_reasons = {
            k: int(v)
            for k, v in sorted(r_stats.items())
            if (k.startswith("skipped_") or k == "unattributed_meta_events") and int(v) > 0
        }
        for k, v in run_skip_reasons.items():
            global_skip_reasons[k] += int(v)
        for g in ("R0", "R1", "R2", "R3"):
            global_grades[g] += int(r_stats.get(f"grade_{g}", 0))
        for k, v in r_stats.items():
            if isinstance(v, int):
                global_stats[k] += v

        primary_game = sorted(run_games)[0] if run_games else "unknown"
        gb = _ensure_game_bucket(primary_game)
        if run_id not in gb["runs"]:
            gb["runs"].append(run_id)
        gb["raw_turns"] += turn_count
        gb["incidents_total"] += int(r_stats.get("incidents_total", 0))
        for g in ("R0", "R1", "R2", "R3"):
            gb["grades"][g] += int(r_stats.get(f"grade_{g}", 0))
        gb["detoxed_recovery_sft"] += len(r_detoxed)
        gb["same_context_dpo"] += len(r_dpo)
        gb["mrs_directive_leaks_sft"] += r_leaks_sft
        gb["m83_anchors_preserved_sft"] += r_m83_anchors_sft

        all_detoxed.extend(r_detoxed)
        all_dpo.extend(r_dpo)
        all_guards_raw.extend(r_guards)
        all_incidents.extend(r_incidents)

        per_run_reports.append(
            {
                "run_id": run_id,
                "path": str(run_p),
                "exists": True,
                "status": "ok" if turn_count > 0 else "empty",
                "scenarios": [rf.parent.name for rf in raw_files],
                "games": sorted(run_games),
                "raw_turns": turn_count,
                "raw_turns_with_m83_anchors": raw_m83_anchor_turns,
                "raw_turns_with_mrs_directive": raw_mrs_directive_turns,
                "incidents_total": int(r_stats.get("incidents_total", 0)),
                "grades": {g: int(r_stats.get(f"grade_{g}", 0)) for g in ("R0", "R1", "R2", "R3")},
                "streams_uncapped": {
                    "detoxed_recovery_sft": len(r_detoxed),
                    "same_context_dpo": len(r_dpo),
                    "repetition_guard_sft_uncapped": len(r_guards),
                },
                "audit": {
                    "m2_6_pass": r_m26_pass,
                    "m2_6_fail": r_m26_fail,
                    "m2_6_fail_reasons": dict(r_m26_fail_reasons),
                    "mrs_directive_leaks_sft": r_leaks_sft,
                    "m83_anchors_preserved_sft": r_m83_anchors_sft,
                },
                "skip_reasons": run_skip_reasons,
                "stats": r_stats,
            }
        )

    # Apply global controlled repetition-guard cap across merged harvest
    recovery_count = len(all_detoxed) + len(all_dpo)
    if recovery_count > 0 and max_repetition_guard_ratio is not None:
        r = max(0.0, min(0.95, float(max_repetition_guard_ratio)))
        max_guard = int(math.floor((float(recovery_count) * r) / max(1e-6, 1.0 - r)))
        all_guards = _select_strided(all_guards_raw, max_guard)
    elif recovery_count == 0 and allow_standalone_repetition_guard:
        all_guards = _select_strided(all_guards_raw, max(0, int(max_standalone_repetition_guard)))
    else:
        all_guards = list(all_guards_raw)

    # Compute final per-game counts & final M2-6 verification across emitted files
    final_sft = [*all_detoxed, *all_guards]
    for g_sample in all_guards:
        gid = str((g_sample.get("sash_meta") or {}).get("game_id") or "unknown")
        _ensure_game_bucket(gid)["repetition_guard_sft"] += 1

    final_m26_pass = 0
    final_m26_total = 0
    final_mrs_leaks_sft = 0
    final_m83_anchors_sft = 0
    final_m83_expected = 0
    final_m83_preserved = 0
    final_m83_lost = 0
    final_m83_unexpected_added = 0
    samples_with_lost_anchors = 0
    samples_with_added_anchors = 0
    for s in final_sft:
        final_m26_total += 1
        chk = audit_atomic_sample_m2_6(s)
        meta_s = s.get("sash_meta") or {}
        gid = str(meta_s.get("game_id") or "unknown")
        gb = _ensure_game_bucket(gid)
        gb["m2_6_total"] += 1
        if chk.get("ok"):
            final_m26_pass += 1
            gb["m2_6_pass"] += 1
        u_txt = str((s.get("messages") or [{}, {}])[1].get("content") or "")
        if find_mrs_directive_leaks(u_txt):
            final_mrs_leaks_sft += 1
        exp_list = list(meta_s.get("expected_persisted_m83_anchors") or ())
        act_list = extract_persisted_m83_anchors(u_txt)
        exp_c = Counter(exp_list)
        act_c = Counter(act_list)
        preserved_c = exp_c & act_c
        lost_c = exp_c - act_c
        added_c = act_c - exp_c
        final_m83_expected += sum(exp_c.values())
        final_m83_preserved += sum(preserved_c.values())
        final_m83_lost += sum(lost_c.values())
        final_m83_unexpected_added += sum(added_c.values())
        if sum(lost_c.values()) > 0:
            samples_with_lost_anchors += 1
        if sum(added_c.values()) > 0:
            samples_with_added_anchors += 1
        final_m83_anchors_sft += sum(preserved_c.values())

    for d in all_dpo:
        final_m26_total += 1
        chk = audit_atomic_sample_m2_6(d)
        gid = str((d.get("dpo_meta") or {}).get("game_id") or "unknown")
        gb = _ensure_game_bucket(gid)
        gb["m2_6_total"] += 1
        if chk.get("ok"):
            final_m26_pass += 1
            gb["m2_6_pass"] += 1

    # Stream breakdown by subkind / guard_reason
    stream_breakdown: dict[str, Any] = {
        "detoxed_recovery_sft": len(all_detoxed),
        "same_context_dpo": len(all_dpo),
        "repetition_guard_sft": len(all_guards),
        "repetition_guard_sft_uncapped": len(all_guards_raw),
        "sft_all": len(final_sft),
        "by_guard_reason": dict(
            Counter(str((x.get("sash_meta") or {}).get("guard_reason") or "unknown") for x in all_guards)
        ),
        "by_grade_in_detoxed_sft": dict(
            Counter(str((x.get("sash_meta") or {}).get("recovery_grade") or "unknown") for x in all_detoxed)
        ),
        "by_surface_in_sft": dict(
            Counter(str((x.get("sash_meta") or {}).get("surface") or "unknown") for x in final_sft)
        ),
    }

    detoxed_path = out_p / "detoxed_recovery_sft.jsonl"
    dpo_path = out_p / "same_context_dpo.jsonl"
    guard_path = out_p / "repetition_guard_sft.jsonl"
    sft_all_path = out_p / "sft_all.jsonl"
    incidents_path = out_p / "incidents_ledger.jsonl"
    report_path = out_p / "live_harvest_audit_report.json"

    _write_jsonl(detoxed_path, all_detoxed)
    _write_jsonl(dpo_path, all_dpo)
    _write_jsonl(guard_path, all_guards)
    _write_jsonl(sft_all_path, final_sft)
    _write_jsonl(incidents_path, all_incidents)

    report = {
        "schemaVersion": "v4_6_live_harvest_audit.v1",
        "out_dir": str(out_p),
        "run_count_requested": len(run_dirs),
        "run_count_found": sum(1 for r in per_run_reports if r.get("exists")),
        "totals": {
            "raw_turns": sum(int(r.get("raw_turns", 0)) for r in per_run_reports),
            "incidents_total": len(all_incidents),
            "grades": {g: int(global_grades.get(g, 0)) for g in ("R0", "R1", "R2", "R3")},
            "detoxed_recovery_sft": len(all_detoxed),
            "same_context_dpo": len(all_dpo),
            "repetition_guard_sft": len(all_guards),
            "repetition_guard_sft_uncapped": len(all_guards_raw),
            "sft_all": len(final_sft),
            "m2_6_pass": final_m26_pass,
            "m2_6_total": final_m26_total,
            "m2_6_pass_rate": round((final_m26_pass / final_m26_total), 6) if final_m26_total else 1.0,
            "mrs_directive_leaks_sft": final_mrs_leaks_sft,
            "m83_anchors_preserved_sft": final_m83_anchors_sft,
            "m83_anchor_audit": {
                "expected_total": final_m83_expected,
                "preserved_total": final_m83_preserved,
                "lost_total": final_m83_lost,
                "unexpected_added_total": final_m83_unexpected_added,
                "samples_with_lost_anchors": samples_with_lost_anchors,
                "samples_with_added_anchors": samples_with_added_anchors,
            },
        },
        "streams": stream_breakdown,
        "by_game": per_game_summary,
        "skip_reasons": dict(global_skip_reasons),
        "per_run": per_run_reports,
        "outputs": {
            "detoxed_recovery_sft": str(detoxed_path),
            "same_context_dpo": str(dpo_path),
            "repetition_guard_sft": str(guard_path),
            "sft_all": str(sft_all_path),
            "incidents_ledger": str(incidents_path),
            "audit_report": str(report_path),
        },
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _cli_main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Harvest & audit v3.2 live MRS trajectories.")
    parser.add_argument("--out-dir", required=True, help="Output directory for harvested JSONL and audit report.")
    parser.add_argument("--run-dir", action="append", required=True, help="Input live run directory (repeatable).")
    parser.add_argument("--max-guard-ratio", type=float, default=0.35, help="Max Stream C ratio relative to recovery samples.")
    parser.add_argument("--no-offline-fallback", action="store_true", help="Disable offline MRS fallback analysis.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    rep = harvest_and_audit_v32_live_runs(
        args.run_dir,
        args.out_dir,
        max_repetition_guard_ratio=args.max_guard_ratio,
        offline_fallback=not args.no_offline_fallback,
    )
    print(json.dumps(rep["totals"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
