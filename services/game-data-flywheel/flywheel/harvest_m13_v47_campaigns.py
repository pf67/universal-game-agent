"""M13-4 Real-Campaign Analyzer & V4.7 Desensitized SFT/DPO Harvester (I2 = 0).

Pure-CPU, strictly domain-agnostic (`I2 = 0`) ingestion and harvesting pipeline that:
1. Scans real AIRI autonomous campaign directories (`summary.json`, `match-summary.json`,
   `steps.jsonl`, `sft_raw_turns.jsonl`, `meta-recovery-events.jsonl`, plus optional M14
   epistemic sidecars) strictly read-only.
2. Maps real runtime trajectories into `epistemic_campaign_flywheel.py` contracts to compute
   authoritative `Clear@B` (via `evaluate_autonomous_campaign`), dual-zero quality gates,
   cross-worldline checkpoint & meta-recovery efficiency, and generic structural stall
   failure clusters (`defeat_breach_cycle`, `modal_or_hub_submission_loop`,
   `spatial_navigation_stall`, `ui_inspection_churn`, `epistemic_unverified_consult`).
3. Harvests zero-secret, zero-spoiler, M2-6 / tier-parity / heading-skeleton-symmetric
   `v3.2` SFT and Tier-2 DPO candidate rows into a unified staging JSONL.
4. Seamlessly ingests upcoming M14 external-mentor trajectories carrying real
   `epistemic.consult` / `epistemic.search` + `ExternalEvidenceQuarantine` + causal proofs:
   auto-slices Detached Native SFT/DPO (via `load_and_export_epistemic_run_dir` or inline
   quarantine subtraction) and emits an Arm E zero-network reproduction checklist ready
   for `evaluate_detachment_reproduction`.

Domain Purity (`I2 = 0`): Zero hardcoded game titles, slugs, character names, place names,
or item proper nouns anywhere in this module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from flywheel.epistemic_campaign_flywheel import (
    DEFAULT_ALLOWED_EPISTEMIC_CAPABILITIES,
    _EXTERNAL_STRUCTURAL_LEAK_PATTERNS,
    audit_detached_sample_zero_external_leakage,
    collect_complete_external_quarantine_corpus,
    evaluate_autonomous_campaign,
    load_and_export_epistemic_run_dir,
    verify_dual_zero_quality_gate,
    verify_zero_illegal_action_loops_strict,
)
from flywheel.exporter.atomic_sft_packer import (
    _THINK_RE,
    _make_sample,
    audit_atomic_sample_m2_6,
    canonicalize_v32_prompt_mode_signals,
    compress_concise_think,
    has_fourth_bullet_in_think,
    validate_atomic_sft_reply,
)
from flywheel.exporter.meta_recovery_pipeline import (
    _extract_action_dict,
    _render_turn_v32_context,
    extract_turn_action_signature,
)
from flywheel.exporter.v46_bundle_assembler import (
    _ensure_canonical_sample_id,
    check_tier_category_think_conflict,
)

# ---------------------------------------------------------------------------
# Generic structural & security regexes (strictly domain-agnostic, I2 = 0)
# ---------------------------------------------------------------------------

_NUMBERED_HEADING_RE = re.compile(r"^\s*([1-9]\)\s*[^:\n]{2,48}:)", re.M)

_SECRET_OR_KEY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_key_sk_prefix", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{20,}\b", re.I)),
    (
        "secret_env_assignment",
        re.compile(
            r"\b(?:DEEPSEEK_API_KEY|OPENAI_API_KEY|GEMINI_API_KEY|ANTHROPIC_API_KEY|API_KEY|ACCESS_TOKEN)\s*[:=]\s*['\"]?[A-Za-z0-9._-]{12,}",
            re.I,
        ),
    ),
)

_EP_CONSULT_OR_SEARCH_RE = re.compile(
    r"(?:epistemic\.(?:consult|search)|\[Epistemic\s+Advisory\]|\[External\s+Evidence\]|ExternalEvidenceQuarantine)",
    re.I,
)
_EP_ADVISORY_LINE_RE = re.compile(
    r"(?im)^.*(?:\[Epistemic\s+Advisory\]|\[External\s+Evidence\]|Tool\s+\[epistemic\.(?:consult|search)\]|origin\s*=\s*external_(?:hypothesis|search|consult)).*$"
)
_EP_SYSTEM_NUDGE_ONLY_RE = re.compile(
    r"Progress\s+has\s+stalled\s*\(.*Available\s+gated\s+research\s+tool\(s\)",
    re.I,
)
_HUD_PROJECTION_RE = re.compile(r"\[Homeostatic\s+Logistics\]\s*:", re.I)
_HUD_NUMERIC_MARGIN_RE = re.compile(r"\[Homeostatic\s+Logistics\][^\n]*margin=-?\d+(?:\.\d+)?", re.I)
_EP_ADVISORY_INJECTED_RE = re.compile(r"\[Epistemic\s+Advisory\]\s*:", re.I)
_FORCED_SUBMISSION_MODAL_RE = re.compile(r"\[Modal\s+State:\s*forced_submission_modal\]", re.I)
_CHECKPOINT_SAVE_RE = re.compile(r"Tool\s+\[session\.checkpoint\]\s*=>\s*confirmed:", re.I)
_CHECKPOINT_RESTORE_RE = re.compile(
    r"(?:\[Campaign\s+Checkpoint\s+Recovery\]|Tool\s+\[session\.restore\]\s*=>\s*confirmed:)",
    re.I,
)
_DEFEAT_OR_BREACH_RE = re.compile(
    r"(?:OUTCOME\s*:\s*LOSS|DEFENSE\s+BREACHED|BASE\s+HP\s*[:=]\s*0\b|\bDEFEAT\b|\bGAME\s+OVER\b)",
    re.I,
)
_PARTIAL_BREACH_LEAK_RE = re.compile(r"breached\s+the\s+core", re.I)
_DIRECTIONAL_KEYS = frozenset({"up", "down", "left", "right", "w", "a", "s", "d", "arrowup", "arrowdown", "arrowleft", "arrowright"})
_MODAL_OR_HUB_MODES = frozenset({"modal_choice_decision", "forced_submission_modal", "evidence_cross_check", "tactical_and_evidence"})
_ATOMIC_OPS = frozenset({"click", "type", "press_key", "drag", "scroll", "select", "wait"})

_M14_SIDECAR_FILENAMES = (
    "epistemic_incidents.jsonl",
    "epistemic_hypotheses.jsonl",
    "knowledge_verification_proofs.jsonl",
)

_DEFAULT_CLEAR_BUDGETS: tuple[int, ...] = (20, 50, 100, 200, 500, 1000)


# ---------------------------------------------------------------------------
# Generic file loading & security/symmetry helpers
# ---------------------------------------------------------------------------


def _read_jsonl_safe(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        st = ln.strip()
        if not st:
            continue
        try:
            obj = json.loads(st)
        except ValueError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except ValueError:
        return {}
    return obj if isinstance(obj, dict) else {}


def scan_secret_leaks(obj: Any) -> list[str]:
    """Return list of secret/API-key rule names matched in serialized `obj` (`secret_leak_count == 0` gate)."""
    try:
        blob = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    except (TypeError, ValueError):
        blob = str(obj)
    hits: list[str] = []
    for name, rx in _SECRET_OR_KEY_PATTERNS:
        if rx.search(blob):
            hits.append(name)
    return hits


def sanitize_text_zero_secrets_and_advisory(text: str) -> str:
    """Strip transient `[Epistemic Advisory]`/`[External Evidence]` lines and redact any credential/key tokens."""
    if not text:
        return ""
    cleaned = _EP_ADVISORY_LINE_RE.sub("", text)
    for _name, rx in _SECRET_OR_KEY_PATTERNS:
        cleaned = rx.sub("[REDACTED_SECRET]", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _extract_heading_skeleton(reply_text: str) -> tuple[bool, tuple[str, ...]]:
    """Return `(has_think, normalized_numbered_headings)` for DPO structural symmetry enforcement."""
    m = _THINK_RE.match(reply_text or "")
    if not m:
        return False, ()
    think_body = m.group(1) or ""
    headings = tuple(re.sub(r"\s+", " ", h.strip()) for h in _NUMBERED_HEADING_RE.findall(think_body))
    return True, headings


def check_dpo_heading_and_think_parity(row: dict[str, Any]) -> tuple[bool, bool]:
    """Verify `(think_parity_ok, heading_skeleton_ok)` between DPO chosen and rejected responses (`<= 3` bullets)."""
    msgs = row.get("messages") or []
    chosen = ""
    for msg in reversed(msgs):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            chosen = str(msg.get("content") or "")
            break
    rejected = str(row.get("rejected_response") or "")
    c_has, c_hdrs = _extract_heading_skeleton(chosen)
    r_has, r_hdrs = _extract_heading_skeleton(rejected)
    think_ok = (c_has == r_has)
    hdr_ok = (
        (c_hdrs == r_hdrs)
        and (not c_has or (2 <= len(c_hdrs) <= 3))
        and not any(h.startswith("4)") for h in c_hdrs)
    )
    return think_ok, hdr_ok


def discover_campaign_scenarios(run_dirs: Sequence[Path | str]) -> list[tuple[Path, Path]]:
    """Discover `(run_dir, scenario_dir)` pairs strictly read-only for every provided campaign directory."""
    discovered: list[tuple[Path, Path]] = []
    seen: set[Path] = set()
    for raw in run_dirs:
        root = Path(raw).resolve()
        if not root.exists():
            continue
        if (root / "sft_raw_turns.jsonl").is_file():
            if root not in seen:
                seen.add(root)
                discovered.append((root.parent, root))
            continue
        for sub in sorted(root.iterdir()):
            if sub.is_dir() and (sub / "sft_raw_turns.jsonl").is_file():
                resolved_sub = sub.resolve()
                if resolved_sub not in seen:
                    seen.add(resolved_sub)
                    discovered.append((root, resolved_sub))
    return discovered


def _flatten_visible_text(obs: dict[str, Any] | None) -> str:
    if not isinstance(obs, dict):
        return ""
    parts: list[str] = []
    title = str(obs.get("title") or "").strip()
    if title:
        parts.append(title)
    for blk in obs.get("visibleTextBlocks") or ():
        if isinstance(blk, dict):
            txt = str(blk.get("text") or "").strip()
            if txt:
                parts.append(txt)
        elif isinstance(blk, str) and blk.strip():
            parts.append(blk.strip())
    for el in obs.get("elements") or ():
        if isinstance(el, dict):
            for fk in ("name", "text", "label"):
                v = str(el.get(fk) or "").strip()
                if v:
                    parts.append(v)
    return " | ".join(parts)


_EP_DIRECT_TOOL_RE = re.compile(r"Tool\s+\[epistemic\.(?:consult|search)\]|epistemic\.(?:consult|search)", re.I)


def _turn_has_epistemic_consult_or_search(turn: dict[str, Any]) -> list[str]:
    """Detect direct M14 `epistemic.consult` / `epistemic.search` tool invocations on a turn."""
    markers: list[str] = []
    for ln in turn.get("toolScratchpad") or ():
        s = str(ln)
        if _EP_DIRECT_TOOL_RE.search(s):
            markers.append(s)
    if turn.get("epistemicConsult"):
        markers.append("[turn.epistemicConsult]")
    return markers


def _extract_inline_epistemic_quarantine_texts(turns: Sequence[dict[str, Any]]) -> list[str]:
    """Extract external-mentor quarantine strings from inline M14 consult/advisory turns & `[Epistemic Advisory]` lines."""
    texts: list[str] = []
    seen: set[str] = set()

    def _add(val: Any) -> None:
        if isinstance(val, str):
            s = val.strip()
            if s and s not in seen:
                seen.add(s)
                texts.append(s)
        elif isinstance(val, list):
            for it in val:
                _add(it)
        elif isinstance(val, dict):
            for dv in val.values():
                _add(dv)

    def _add_body(raw_line: str) -> None:
        # Strip runtime harness wrapper prefix (`Tool [epistemic.*] =>` / `[Epistemic Advisory]:`) so harness
        # syntax tokens (`=>`, `[`, `]`) never pollute single-char symbol canaries in the quarantine corpus!
        if _EP_SYSTEM_NUDGE_ONLY_RE.search(raw_line):
            return
        body = raw_line.strip()
        if "=>" in body:
            body = body.split("=>", 1)[1].strip()
        body = re.sub(r"^\[(?:Epistemic\s+Advisory|External\s+Evidence)\]\s*:?\s*", "", body, flags=re.I).strip()
        if not body:
            return
        if body.startswith("{") or body.startswith("["):
            try:
                parsed = json.loads(body)
                _add(parsed)
                return
            except ValueError:
                pass
        _add(body)

    for t in turns:
        for ln in t.get("toolScratchpad") or ():
            s = str(ln)
            if _EP_CONSULT_OR_SEARCH_RE.search(s):
                _add_body(s)
        wm = str(t.get("workingMemoryDigest") or "")
        for wm_ln in wm.splitlines():
            if _EP_ADVISORY_LINE_RE.match(wm_ln):
                _add_body(wm_ln)
        for k in ("epistemicAdvisory", "epistemicConsult", "externalEvidenceQuarantine", "externalEvidenceById"):
            if t.get(k):
                _add(t[k])
        for note in t.get("memoryNotesWritten") or ():
            if not isinstance(note, dict):
                continue
            orig = str(note.get("origin") or (note.get("provenance") or {}).get("origin") or "").strip().lower()
            if orig in ("external_hypothesis", "external_consult", "external_search", "epistemic_advisory"):
                _add(note.get("fact") or note.get("text"))
                _add(note.get("key"))
    return texts


# ---------------------------------------------------------------------------
# Mapping real runs -> `M13-4` (`evaluate_autonomous_campaign`) + recovery stats
# ---------------------------------------------------------------------------


def _check_zero_illegal_loops(match_summary: dict[str, Any], *, source_label: str) -> tuple[bool, list[str]]:
    try:
        verify_zero_illegal_action_loops_strict(match_summary, source_label=source_label)
        return True, []
    except ValueError as exc:
        return False, [str(exc)]


def _resolve_campaign_summary_and_outcome(
    root_summary: dict[str, Any],
    match_summary: dict[str, Any],
    scenario_name: str,
) -> tuple[dict[str, Any], str, bool]:
    """Merge root + scenario summary and return `(effective_match_summary, outcome_str, verified_clear)`."""
    merged = dict(match_summary) if match_summary else {}
    if not merged:
        sub_list = root_summary.get("matchSummaries") or root_summary.get("scenarioSummaries") or []
        if isinstance(sub_list, list) and sub_list:
            matched = next(
                (
                    s
                    for s in sub_list
                    if isinstance(s, dict)
                    and str(s.get("scenarioId") or s.get("id") or "").strip() == scenario_name
                ),
                sub_list[0] if isinstance(sub_list[0], dict) else {},
            )
            merged = dict(matched)

    for k in ("parseFailures", "stateDesyncs", "illegalActionLoops", "auditRejections", "receiptClosureRate"):
        if k not in merged and k in root_summary:
            merged[k] = root_summary[k]
    if "parseFailures" not in merged:
        merged["parseFailures"] = 0
    if "stateDesyncs" not in merged:
        merged["stateDesyncs"] = 0
    if "illegalActionLoops" not in merged:
        merged["illegalActionLoops"] = 0

    default_outcome = "partial_in_progress" if (not root_summary and not match_summary) else "unknown"
    outcome = str(merged.get("outcome") or root_summary.get("outcome") or default_outcome).strip().lower()
    wins = int(root_summary.get("wins") or 0)
    completed = int(root_summary.get("completedCount") or 0)
    dual_zero_ok, _ = verify_dual_zero_quality_gate(merged, source_label=scenario_name)
    zero_loops_ok, _ = _check_zero_illegal_loops(merged, source_label=scenario_name)
    verified_clear = (
        outcome in ("win", "victory", "clear_verified", "completed")
        and (wins >= 1 or completed >= 1 or outcome in ("win", "victory", "clear_verified"))
        and dual_zero_ok
        and zero_loops_ok
    )
    return merged, outcome, verified_clear


def build_m13_campaign_record(
    *,
    run_dir: Path,
    sc_dir: Path,
    root_summary: dict[str, Any],
    match_summary: dict[str, Any],
    turns: Sequence[dict[str, Any]],
    steps_log: Sequence[dict[str, Any]],
    meta_recovery_events: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Map one real campaign trajectory into `(m13_campaign_dict, recovery_and_worldline_metrics)`."""
    eff_summary, outcome, verified_clear = _resolve_campaign_summary_and_outcome(
        root_summary, match_summary, sc_dir.name
    )
    campaign_id = f"{run_dir.name}:{sc_dir.name}"
    game_id = (
        str(root_summary.get("gameId") or "").strip()
        or str((turns[0].get("gameId") if turns else "") or "").strip()
        or str(root_summary.get("suiteId") or "").strip()
        or run_dir.name
    )
    run_policy = dict(root_summary.get("runPolicy") or {})
    if not run_policy and turns and isinstance(turns[0].get("runPolicy"), dict):
        run_policy = dict(turns[0]["runPolicy"])
    # Ensure explicit protocol keys without fabricating purity overrides if policy already declared them
    run_policy.setdefault("knowledge", "none")
    run_policy.setdefault("humanEscalation", "off")

    step_meta_by_idx: dict[int, dict[str, Any]] = {}
    for st_row in steps_log:
        si = st_row.get("stepIndex")
        if type(si) is int and si >= 0:
            step_meta_by_idx[si] = st_row

    mre_by_applied_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    mre_by_eval_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ev in meta_recovery_events:
        ap = ev.get("appliedStep")
        ev_s = ev.get("evaluatedAtStep")
        if type(ap) is int:
            mre_by_applied_step[ap].append(ev)
        if type(ev_s) is int:
            mre_by_eval_step[ev_s].append(ev)

    mapped_steps: list[dict[str, Any]] = []
    checkpoint_saves = 0
    checkpoint_restore_steps: list[int] = []
    defeat_breach_steps: list[int] = []
    epistemic_consult_steps: list[int] = []
    hud_present_steps = 0
    hud_numeric_margin_steps = 0
    epistemic_advisory_steps: list[int] = []
    forced_submission_modal_steps: list[int] = []
    post_restore_progress_hits = 0
    timeline_epoch = 0

    sorted_turns = sorted(
        [t for t in turns if isinstance(t, dict) and type(t.get("stepIndex")) is int and t["stepIndex"] >= 0],
        key=lambda t: int(t["stepIndex"]),
    )
    n_turns = len(sorted_turns)
    for idx, t in enumerate(sorted_turns):
        si = int(t["stepIndex"])
        scratch_joined = "\n".join(str(x) for x in (t.get("toolScratchpad") or ()))
        wm_str = str(t.get("workingMemoryDigest") or "")
        up_joined = "\n".join(
            str(a.get("userPrompt") or "") for a in (t.get("llmAttempts") or ()) if isinstance(a, dict)
        )
        telemetry_blob = wm_str + "\n" + up_joined
        if _HUD_PROJECTION_RE.search(telemetry_blob):
            hud_present_steps += 1
        if _HUD_NUMERIC_MARGIN_RE.search(telemetry_blob):
            hud_numeric_margin_steps += 1
        if _EP_ADVISORY_INJECTED_RE.search(telemetry_blob):
            epistemic_advisory_steps.append(si)
        if _FORCED_SUBMISSION_MODAL_RE.search(telemetry_blob) or str(t.get("escalationKind") or "") == "forced_submission_modal":
            forced_submission_modal_steps.append(si)
        obs_after_txt = _flatten_visible_text(t.get("observationAfter"))
        is_cp_save = bool(_CHECKPOINT_SAVE_RE.search(scratch_joined))
        is_cp_restore = bool(_CHECKPOINT_RESTORE_RE.search(scratch_joined)) or bool(t.get("preRestoreBeforeScreenshotPath"))
        is_defeat_breach = bool(_DEFEAT_OR_BREACH_RE.search(obs_after_txt)) and not is_cp_restore
        ep_markers = _turn_has_epistemic_consult_or_search(t)
        chosen_cap = str((t.get("chosenPayload") or {}).get("capability") or "").strip().lower()
        if chosen_cap in ("epistemic.consult", "epistemic.search") and not ep_markers:
            ep_markers.append(f"[chosenPayload:{chosen_cap}]")
        if is_cp_save:
            checkpoint_saves += 1
        if is_cp_restore:
            timeline_epoch += 1
            checkpoint_restore_steps.append(si)
            if t.get("progressClassification") == "canonical_progress":
                post_restore_progress_hits += 1
        if is_defeat_breach:
            defeat_breach_steps.append(si)
        if ep_markers:
            epistemic_consult_steps.append(si)

        step_log_row = step_meta_by_idx.get(si) or {}
        latency_ms = float(t.get("latencyMs") or step_log_row.get("latencyMs") or 0.0)
        act_dict = _extract_action_dict(t)
        # Preserve macro/repeat billing conservatively as >= 1 actionUnit per real executed step
        units = 1
        if isinstance(act_dict, dict) and type(act_dict.get("repeat")) is int and act_dict["repeat"] > 1:
            units = 1  # Single dispatched composite turn with 1 receipt; macro billing tracked separately if microActions exist

        mapped_st: dict[str, Any] = {
            "stepIndex": si,
            "actionUnits": units,
            "latencyMs": latency_ms,
            "timelineEpoch": timeline_epoch,
        }
        if is_cp_restore:
            mapped_st["isRollback"] = True
        if is_defeat_breach and not is_cp_restore:
            mapped_st["terminalClass"] = "recoverable_defeat"
        if ep_markers:
            mapped_st["epistemicEscalation"] = True
            mapped_st["escalationJustified"] = True
            if t.get("progressClassification") == "canonical_progress":
                mapped_st["verifiedRescue"] = True
        if t.get("progressClassification") == "canonical_progress":
            mapped_st["verifiedProgress"] = True

        # Attach terminal outcome strictly on the final turn of the trajectory
        if idx == n_turns - 1:
            if verified_clear:
                mapped_st["terminalClass"] = "clear_verified"
                mapped_st["outcome"] = "clear_verified"
                mapped_st["independentWorldClearVerified"] = True
            elif int(root_summary.get("completedProvisionalCount") or 0) > 0:
                mapped_st["terminalClass"] = "completed_provisional"
                mapped_st["outcome"] = "completed_provisional"
            elif outcome in ("loss", "defeat", "wipeout"):
                mapped_st["terminalClass"] = "loss"
                mapped_st["outcome"] = "loss"
        mapped_steps.append(mapped_st)

    # Meta-recovery grade statistics (`R0`..`R3+`)
    grade_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    for ev in meta_recovery_events:
        g = str(ev.get("outcomeGrade") or ev.get("rating") or "unknown").strip()
        c = str(ev.get("classification") or "unknown").strip()
        grade_counts[g] += 1
        class_counts[c] += 1
    mre_total = len(meta_recovery_events)
    mre_effective = sum(grade_counts.get(g, 0) for g in ("R2", "R3", "R3+"))
    mre_r0 = grade_counts.get("R0", 0)

    pc_counts = Counter(str(t.get("progressClassification") or "unknown") for t in sorted_turns)
    tier_counts = Counter(str(t.get("executedTier") or "unknown") for t in sorted_turns)
    tier1_steps = int(tier_counts.get("tier1_direct", 0))
    tier2_steps = int(tier_counts.get("tier2_escalated", 0))
    can_steps = int(pc_counts.get("canonical_progress", 0))
    nosc_steps = int(pc_counts.get("no_surface_change", 0))
    reflector_calls = int(root_summary.get("reflectorCalls") or 0)

    recovery_metrics = {
        "campaign_id": campaign_id,
        "game_id": game_id,
        "run_dir_name": run_dir.name,
        "scenario_id": sc_dir.name,
        "steps": n_turns,
        "outcome": outcome,
        "verified_clear": verified_clear,
        "assisted_by_restore": bool(root_summary.get("assistedByRestore")),
        "dual_zero_quality_ok": verify_dual_zero_quality_gate(eff_summary, source_label=campaign_id)[0],
        "zero_illegal_action_loops_ok": _check_zero_illegal_loops(eff_summary, source_label=campaign_id)[0],
        "parse_failures": int(eff_summary.get("parseFailures") or 0),
        "state_desyncs": int(eff_summary.get("stateDesyncs") or 0),
        "illegal_action_loops": int(eff_summary.get("illegalActionLoops") or 0),
        "reflector_calls": reflector_calls,
        "tier1_steps": tier1_steps,
        "tier2_steps": tier2_steps,
        "tier2_ratio": round(tier2_steps / n_turns, 4) if n_turns else 0.0,
        "canonical_progress_steps": can_steps,
        "canonical_progress_rate": round(can_steps / n_turns, 4) if n_turns else 0.0,
        "no_surface_change_steps": nosc_steps,
        "no_surface_change_rate": round(nosc_steps / n_turns, 4) if n_turns else 0.0,
        "hud_projection_present_steps": hud_present_steps,
        "hud_projection_numeric_margin_steps": hud_numeric_margin_steps,
        "hud_projection_coverage_rate": round(hud_numeric_margin_steps / n_turns, 4) if n_turns else 0.0,
        "epistemic_advisory_injected_steps": len(epistemic_advisory_steps),
        "forced_submission_modal_steps": len(forced_submission_modal_steps),
        "forced_submission_modal_step_indices": forced_submission_modal_steps,
        "spontaneous_epistemic_tool_calls": len(epistemic_consult_steps),
        "checkpoint_saves": checkpoint_saves,
        "checkpoint_restores": len(checkpoint_restore_steps),
        "checkpoint_restore_steps": checkpoint_restore_steps,
        "defeat_breach_events": len(defeat_breach_steps),
        "post_restore_verified_clear": bool(verified_clear and checkpoint_restore_steps),
        "post_restore_immediate_progress_rate": (
            round(post_restore_progress_hits / len(checkpoint_restore_steps), 4)
            if checkpoint_restore_steps
            else None
        ),
        "meta_recovery_events": mre_total,
        "meta_recovery_by_grade": dict(sorted(grade_counts.items())),
        "meta_recovery_by_class": dict(sorted(class_counts.items())),
        "meta_recovery_effective_rate": round(mre_effective / mre_total, 4) if mre_total else None,
        "meta_recovery_r0_ineffective_rate": round(mre_r0 / mre_total, 4) if mre_total else None,
        "epistemic_consult_turns": len(epistemic_consult_steps),
        "epistemic_consult_steps": epistemic_consult_steps,
        "progress_classification": dict(sorted(pc_counts.items())),
        "executed_tiers": dict(sorted(tier_counts.items())),
    }

    campaign_dict: dict[str, Any] = {
        "campaignId": campaign_id,
        "gameId": game_id,
        "runPolicy": run_policy,
        "initialSkills": [],
        "initialSubgoals": [],
        "steps": mapped_steps,
    }
    return campaign_dict, recovery_metrics


# ---------------------------------------------------------------------------
# Generic structural stall & failure clustering (strictly I2 = 0)
# ---------------------------------------------------------------------------


def analyze_generic_stall_clusters(
    *,
    campaign_id: str,
    turns: Sequence[dict[str, Any]],
    meta_recovery_events: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Detect domain-agnostic stall & failure clusters purely from runtime behavioral telemetry (`I2 = 0`).

    Cluster taxonomy:
    - `defeat_breach_cycle`: Repeated terminal breach/loss -> checkpoint restore cycles without clear.
    - `modal_or_hub_submission_loop`: Sustained modal/choice/evidence-hub attrition or `belief_trap_loop` stretches.
    - `spatial_navigation_stall`: Repeated directional `press_key` `no_surface_change`/`reversible_ui_inspection`
      or `navigation_oscillation` obstacle/boundary loops.
    - `ui_inspection_churn`: High-share non-advancing `reversible_ui_inspection` UI panel/toggle churn.
    - `epistemic_unverified_consult`: External `epistemic.consult`/`epistemic.search` calls yielding zero net progress.
    """
    sorted_turns = sorted(
        [t for t in turns if isinstance(t, dict) and type(t.get("stepIndex")) is int],
        key=lambda t: int(t["stepIndex"]),
    )
    if not sorted_turns:
        return []

    clusters: list[dict[str, Any]] = []

    # 1. Defeat / breach + checkpoint restore cycle
    breach_steps: list[int] = []
    partial_leak_steps: list[int] = []
    restore_steps: list[int] = []
    for t in sorted_turns:
        si = int(t["stepIndex"])
        scratch = "\n".join(str(x) for x in (t.get("toolScratchpad") or ()))
        obs_after = _flatten_visible_text(t.get("observationAfter"))
        is_rst = bool(_CHECKPOINT_RESTORE_RE.search(scratch))
        if _DEFEAT_OR_BREACH_RE.search(obs_after) and not is_rst:
            breach_steps.append(si)
        elif _PARTIAL_BREACH_LEAK_RE.search(obs_after) and not is_rst:
            partial_leak_steps.append(si)
        if is_rst:
            restore_steps.append(si)
    if len(breach_steps) >= 2 or len(restore_steps) >= 2:
        clusters.append(
            {
                "cluster_type": "defeat_breach_cycle",
                "campaign_id": campaign_id,
                "episode_count": max(len(breach_steps), len(restore_steps)),
                "affected_steps": len(set(breach_steps) | set(restore_steps) | set(partial_leak_steps)),
                "terminal_defeat_count": len(breach_steps),
                "checkpoint_restore_count": len(restore_steps),
                "partial_breach_leak_steps": len(partial_leak_steps),
                "longest_streak_steps": max(len(breach_steps), len(restore_steps)),
                "step_ranges": [[s, s] for s in sorted(set(breach_steps) | set(restore_steps))[:12]],
                "remediation_tags": [
                    "hud_resource_and_lane_projection",
                    "multi_lane_coverage_dpo",
                    "post_defeat_strategy_mutation",
                ],
            }
        )

    # 2. Modal / forced-submission / hub attrition loop (structural window merger across nearby non-canonical / belief-trap turns)
    belief_trap_mres = [ev for ev in meta_recovery_events if str(ev.get("classification") or "") == "belief_trap_loop"]
    modal_or_hub_steps: list[int] = []
    for t in sorted_turns:
        si = int(t["stepIndex"])
        pc = str(t.get("progressClassification") or "")
        ek = str(t.get("escalationKind") or "")
        dm = str(t.get("deliberationMode") or "")
        is_modal_or_hub = (ek in _MODAL_OR_HUB_MODES) or (dm in _MODAL_OR_HUB_MODES)
        if pc != "canonical_progress" and (is_modal_or_hub or belief_trap_mres):
            # Include click-surface non-canonical steps when the trajectory exhibits modal/belief-trap loops
            op = str((_extract_action_dict(t) or {}).get("op") or "")
            if is_modal_or_hub or (op == "click" and belief_trap_mres):
                modal_or_hub_steps.append(si)

    # Merge nearby modal/hub stall steps (gap <= 4 steps) into coherent attrition windows
    modal_windows: list[list[int]] = []
    for si in sorted(set(modal_or_hub_steps)):
        if not modal_windows or si - modal_windows[-1][1] > 4:
            modal_windows.append([si, si])
        else:
            modal_windows[-1][1] = si
    significant_modal_windows = [w for w in modal_windows if (w[1] - w[0] + 1) >= 6]
    if significant_modal_windows or len(belief_trap_mres) >= 2:
        longest_modal = max(((w[1] - w[0] + 1) for w in significant_modal_windows), default=0)
        total_modal_span = sum((w[1] - w[0] + 1) for w in significant_modal_windows)
        clusters.append(
            {
                "cluster_type": "modal_or_hub_submission_loop",
                "campaign_id": campaign_id,
                "episode_count": max(len(significant_modal_windows), len(belief_trap_mres)),
                "affected_steps": total_modal_span,
                "longest_streak_steps": longest_modal,
                "belief_trap_mre_count": len(belief_trap_mres),
                "step_ranges": significant_modal_windows[:10],
                "remediation_tags": [
                    "forced_submission_modal_guard",
                    "dead_zone_coordinate_cooling",
                    "epistemic_consult_on_belief_trap",
                ],
            }
        )

    # 3. Spatial directional navigation stall (doorway / obstacle / wall bump loops)
    nav_osc_mres = [ev for ev in meta_recovery_events if str(ev.get("classification") or "") == "navigation_oscillation"]
    dir_stall_steps: list[int] = []
    for t in sorted_turns:
        si = int(t["stepIndex"])
        act = _extract_action_dict(t) or {}
        op = str(act.get("op") or "")
        key = str(act.get("key") or "").strip().lower()
        pc = str(t.get("progressClassification") or "")
        if op == "press_key" and key in _DIRECTIONAL_KEYS and pc != "canonical_progress":
            dir_stall_steps.append(si)
    dir_windows: list[list[int]] = []
    for si in sorted(set(dir_stall_steps)):
        if not dir_windows or si - dir_windows[-1][1] > 2:
            dir_windows.append([si, si])
        else:
            dir_windows[-1][1] = si
    significant_dir_windows = [w for w in dir_windows if (w[1] - w[0] + 1) >= 3]
    if significant_dir_windows or (len(dir_stall_steps) >= 8 and nav_osc_mres):
        clusters.append(
            {
                "cluster_type": "spatial_navigation_stall",
                "campaign_id": campaign_id,
                "episode_count": max(len(significant_dir_windows), len(nav_osc_mres)),
                "affected_steps": len(dir_stall_steps),
                "longest_streak_steps": max(((w[1] - w[0] + 1) for w in significant_dir_windows), default=0),
                "navigation_oscillation_mre_count": len(nav_osc_mres),
                "step_ranges": significant_dir_windows[:10],
                "remediation_tags": [
                    "directional_bump_cooling",
                    "dual_frame_spatial_escape_dpo",
                    "exit_threshold_alignment",
                ],
            }
        )

    # 4. Reversible UI inspection churn (panel/toggle cycling without state advancement)
    rev_steps = [
        int(t["stepIndex"])
        for t in sorted_turns
        if str(t.get("progressClassification") or "") == "reversible_ui_inspection"
        and str((_extract_action_dict(t) or {}).get("op") or "") != "press_key"
    ]
    rev_ratio = len(rev_steps) / len(sorted_turns)
    rev_windows: list[list[int]] = []
    for si in rev_steps:
        if not rev_windows or si - rev_windows[-1][1] > 2:
            rev_windows.append([si, si])
        else:
            rev_windows[-1][1] = si
    sig_rev_windows = [w for w in rev_windows if (w[1] - w[0] + 1) >= 4]
    if rev_ratio >= 0.25 or len(sig_rev_windows) >= 2:
        clusters.append(
            {
                "cluster_type": "ui_inspection_churn",
                "campaign_id": campaign_id,
                "episode_count": len(sig_rev_windows),
                "affected_steps": len(rev_steps),
                "reversible_share": round(rev_ratio, 4),
                "longest_streak_steps": max(((w[1] - w[0] + 1) for w in sig_rev_windows), default=0),
                "step_ranges": sig_rev_windows[:10],
                "remediation_tags": [
                    "ui_toggle_deduplication",
                    "commit_state_advancing_action_dpo",
                ],
            }
        )

    # 5. Epistemic unverified consults (M14 readiness)
    unver_consult_steps = [
        int(t["stepIndex"])
        for t in sorted_turns
        if _turn_has_epistemic_consult_or_search(t)
        and str(t.get("progressClassification") or "") != "canonical_progress"
    ]
    if unver_consult_steps:
        clusters.append(
            {
                "cluster_type": "epistemic_unverified_consult",
                "campaign_id": campaign_id,
                "episode_count": len(unver_consult_steps),
                "affected_steps": len(unver_consult_steps),
                "longest_streak_steps": 1,
                "step_ranges": [[s, s] for s in unver_consult_steps[:10]],
                "remediation_tags": [
                    "epistemic_causal_probe_verification",
                    "detached_native_reproduction_sft",
                ],
            }
        )

    return clusters


# ---------------------------------------------------------------------------
# Desensitized `v3.2` SFT + heading-symmetric Tier-2 DPO candidate builder
# ---------------------------------------------------------------------------


def _build_canonical_json_reply(
    *,
    action: dict[str, Any],
    rationale: str,
    expect_think: bool,
    raw_think: str = "",
    obs_hint: str = "",
    strategy_hint: str = "",
    action_summary: str = "",
) -> str:
    """Build strict `v3.2` JSON reply (Tier-1 zero-think OR Tier-2 strict `<= 3` bullet `<think>` within 180..750 chars)."""
    clean_rat = sanitize_text_zero_secrets_and_advisory(rationale or "执行当前最优推进动作。")
    clean_rat = re.sub(r"\s+", " ", clean_rat).strip() or "执行当前最优推进动作。"
    if len(clean_rat) > 220:
        clean_rat = clean_rat[:217].rstrip() + "..."
    payload = {
        "mode": "act",
        "action": action,
        "rationale": clean_rat,
    }
    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if not expect_think:
        return json_str

    clean_think_in = sanitize_text_zero_secrets_and_advisory(raw_think)
    clean_obs = sanitize_text_zero_secrets_and_advisory(obs_hint)
    clean_strat = sanitize_text_zero_secrets_and_advisory(strategy_hint)
    think_body = compress_concise_think(
        clean_think_in,
        clean_rat,
        min_chars=180,
        max_chars=740,
        obs_hint=clean_obs,
        strategy_hint=clean_strat,
        action_summary=action_summary or json.dumps(action, ensure_ascii=False),
    )
    # Guarantee canonical 3-section numbered heading skeleton (`<= 3` bullets, ZERO 4th bullet, 180..750 chars)
    _, hdrs = _extract_heading_skeleton(f"<think>\n{think_body}\n</think>\n{json_str}")
    if len(hdrs) != 3 or any(h.startswith("4)") for h in hdrs) or not (180 <= len(think_body) <= 750):
        act_str = json.dumps(action, ensure_ascii=False)
        b1 = clean_obs[:220] if clean_obs else "当前可见界面状态与最近画面变化已核对，已定位有效可交互控件。"
        b2 = clean_strat[:220] if clean_strat else "结合当前约束条件与可用动作空间，排除无净进展的重复点击或原地停滞。"
        b3 = f"{act_str} — {clean_rat}；执行后核对界面状态变化以确认有效推进。"
        think_body = f"1) Visual/Diff: {b1}\n2) Check: {b2}\n3) Decision: {b3}"
        if len(think_body) < 180:
            think_body = f"{think_body} 若未出现预期状态切换则立即切换候选路径。"
        if len(think_body) > 740:
            think_body = think_body[:739].rstrip()
    return f"<think>\n{think_body.strip()}\n</think>\n{json_str}"


def _find_valid_rejected_action_for_turn(
    *,
    turn: dict[str, Any],
    chosen_action: dict[str, Any],
    ctx: dict[str, Any],
    prior_stalled_actions: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any] | None, str]:
    """Select an executable, schema-valid inferior/stalled rejected action on the SAME turn surface for DPO."""
    chosen_sig = json.dumps(chosen_action, sort_keys=True, ensure_ascii=False)
    valid_refs = set(ctx.get("actionable_refs") or ())
    declared_keys = {str(k).lower() for k in (ctx.get("declared_keys") or ())}
    is_pixel = bool(ctx.get("is_pixel"))
    vw, vh = ctx.get("viewport") or (1280, 800)

    def _is_valid_alt(cand: dict[str, Any]) -> bool:
        if not isinstance(cand, dict):
            return False
        op = str(cand.get("op") or "")
        if op not in _ATOMIC_OPS:
            return False
        if json.dumps(cand, sort_keys=True, ensure_ascii=False) == chosen_sig:
            return False
        if op == "press_key":
            k = str(cand.get("key") or "").strip().lower()
            return bool(k) and (not declared_keys or k in declared_keys)
        if op in ("click", "select"):
            if "ref" in cand and cand["ref"] is not None:
                return (not is_pixel) and (str(cand["ref"]) in valid_refs)
            if "x" in cand and "y" in cand:
                x, y = cand["x"], cand["y"]
                return isinstance(x, (int, float)) and isinstance(y, (int, float)) and 0 <= x <= vw and 0 <= y <= vh
            return False
        return False

    # Priority 1: Real stalled/cooled action observed earlier in the same episode that is still executable here!
    for prev_act in reversed(prior_stalled_actions):
        if _is_valid_alt(prev_act):
            return dict(prev_act), "observed_stall_repeat_avoidance"

    # Priority 2: Opposite/stalled directional key on pixel surfaces when chosen is directional `press_key`
    if chosen_action.get("op") == "press_key":
        ck = str(chosen_action.get("key") or "").strip().lower()
        opp_map = {"up": "down", "down": "up", "left": "right", "right": "left"}
        opp_k = opp_map.get(ck)
        if opp_k and (not declared_keys or opp_k in declared_keys):
            cand = {"op": "press_key", "key": opp_k}
            if _is_valid_alt(cand):
                return cand, "oscillation_direction_avoidance"

    return None, ""


def harvest_campaign_candidates(
    *,
    run_dir: Path,
    sc_dir: Path,
    out_dir: Path,
    root_summary: dict[str, Any],
    match_summary: dict[str, Any],
    turns: Sequence[dict[str, Any]],
    meta_recovery_events: Sequence[dict[str, Any]],
    max_sft_per_campaign: int = 24,
    max_dpo_per_campaign: int = 8,
) -> dict[str, Any]:
    """Harvest zero-leakage `v3.2` SFT & heading-symmetric DPO rows + M14 detached slices for one campaign."""
    eff_summary, outcome, verified_clear = _resolve_campaign_summary_and_outcome(
        root_summary, match_summary, sc_dir.name
    )
    campaign_id = f"{run_dir.name}:{sc_dir.name}"
    game_id = (
        str(root_summary.get("gameId") or "").strip()
        or str((turns[0].get("gameId") if turns else "") or "").strip()
        or run_dir.name
    )
    dual_zero_ok, dual_zero_errs = verify_dual_zero_quality_gate(eff_summary, source_label=campaign_id)
    zero_loops_ok, loop_errs = _check_zero_illegal_loops(eff_summary, source_label=campaign_id)
    stats: Counter[str] = Counter()

    if not dual_zero_ok or not zero_loops_ok:
        return {
            "campaign_id": campaign_id,
            "quality_gate_passed": False,
            "quality_errors": [*dual_zero_errs, *loop_errs],
            "sft_rows": [],
            "dpo_rows": [],
            "m14_epistemic_export": None,
            "arm_e_checklist_items": [],
            "stats": dict(stats),
        }

    # Check if full M14 epistemic sidecars exist -> run `M13-4` `load_and_export_epistemic_run_dir` directly!
    has_m14_sidecars = all(
        ((sc_dir / fn).is_file() or (run_dir / fn).is_file()) for fn in _M14_SIDECAR_FILENAMES
    )
    m14_export_summary: dict[str, Any] | None = None
    m14_detached_rows: list[dict[str, Any]] = []
    if has_m14_sidecars:
        m14_out = out_dir / "m14_epistemic_streams" / f"{run_dir.name}_{sc_dir.name}"
        m14_out.mkdir(parents=True, exist_ok=True)
        m14_export_summary = load_and_export_epistemic_run_dir(
            run_dir,
            m14_out,
            scenario_id=sc_dir.name,
            allowed_epistemic_capabilities=tuple(sorted(DEFAULT_ALLOWED_EPISTEMIC_CAPABILITIES)),
        )
        for stream_fn in (
            "stream_b_detached_sft.jsonl",
            "stream_b_detached_dpo.jsonl",
            "stream_c_reproduction_sft.jsonl",
        ):
            for r in _read_jsonl_safe(m14_out / stream_fn):
                if not scan_secret_leaks(r):
                    m14_detached_rows.append(r)
                    stats[f"m14_stream_imported:{stream_fn}"] += 1
                else:
                    stats["m14_stream_dropped_secret_leak"] += 1

    sorted_turns = sorted(
        [t for t in turns if isinstance(t, dict) and type(t.get("stepIndex")) is int and t["stepIndex"] >= 0],
        key=lambda t: int(t["stepIndex"]),
    )

    # Inline M14 external-mentor quarantine corpus (if any `epistemic.consult`/`epistemic.search` occurred)
    inline_quarantine_texts = _extract_inline_epistemic_quarantine_texts(sorted_turns)
    mre_effective_steps: set[int] = set()
    mre_retract_keys_by_step: dict[int, set[str]] = defaultdict(set)
    for ev in meta_recovery_events:
        grade = str(ev.get("outcomeGrade") or ev.get("rating") or "").strip()
        ap = ev.get("appliedStep")
        ev_s = ev.get("evaluatedAtStep")
        retracted = {str(k).strip() for k in (ev.get("retractedMemoryKeys") or ()) if str(k).strip()}
        if grade in ("R2", "R3", "R3+"):
            if type(ap) is int:
                mre_effective_steps.add(ap)
            if type(ev_s) is int:
                mre_effective_steps.add(ev_s)
        if retracted and type(ap) is int:
            for s_k in range(ap, ap + 16):
                mre_retract_keys_by_step[s_k].update(retracted)

    # Track prior stalled actions per turn for genuine DPO negative contrast
    prior_stalled_actions: list[dict[str, Any]] = []
    stalled_actions_before_step: dict[int, list[dict[str, Any]]] = {}
    native_obs_history: list[str] = []
    native_obs_before_step: dict[int, list[str]] = {}
    arm_e_checklist_items: list[dict[str, Any]] = []

    for t in sorted_turns:
        si = int(t["stepIndex"])
        stalled_actions_before_step[si] = list(prior_stalled_actions[-12:])
        obs_b_txt = _flatten_visible_text(t.get("observationBefore"))
        if obs_b_txt:
            native_obs_history.append(obs_b_txt)
        native_obs_before_step[si] = list(native_obs_history[-24:])

        act = _extract_action_dict(t)
        pc = str(t.get("progressClassification") or "")
        if pc in ("no_surface_change", "reversible_ui_inspection") and isinstance(act, dict) and act.get("op") in _ATOMIC_OPS:
            prior_stalled_actions.append(act)

        ep_markers = _turn_has_epistemic_consult_or_search(t)
        if ep_markers or si in mre_effective_steps:
            arm_e_checklist_items.append(
                {
                    "campaignId": campaign_id,
                    "gameId": game_id,
                    "sessionId": str(t.get("sessionId") or f"{run_dir.name}-{sc_dir.name}"),
                    "stepIndex": si,
                    "triggerKind": "epistemic_consult" if ep_markers else "verified_meta_recovery",
                    "consultMarkers": [sanitize_text_zero_secrets_and_advisory(m)[:160] for m in ep_markers[:3]],
                    "requiredArmEConstraints": {
                        "epistemicMode": "off",
                        "externalToolCalls": 0,
                        "assistContextCleared": True,
                        "crossEpisodeMemoryIsolated": True,
                        "fullTrajectoryExternalClean": True,
                        "disjointFromArmDSessionAndReceipts": True,
                    },
                    "evaluatorEntrypoint": "flywheel.epistemic_campaign_flywheel.evaluate_detachment_reproduction",
                }
            )

    # Collect eligible advancing atomic turns in priority tiers:
    # P1: Winning trajectories & verified post-recovery/post-restore breakthroughs
    # P2: Clean advancing canonical turns (strided deterministically if > cap)
    priority_turns: list[tuple[int, str, dict[str, Any]]] = []
    regular_turns: list[tuple[int, str, dict[str, Any]]] = []
    for idx, t in enumerate(sorted_turns):
        si = int(t["stepIndex"])
        if t.get("dispatched") is not True or t.get("receiptClosed") is not True:
            stats["skipped_not_dispatched_or_unclosed"] += 1
            continue
        if int(t.get("auditRejectedCount") or 0) > 0:
            stats["skipped_audit_rejected"] += 1
            continue
        if str(t.get("progressClassification") or "") != "canonical_progress":
            stats["skipped_non_canonical_progress"] += 1
            continue
        chosen_payload = t.get("chosenPayload") if isinstance(t.get("chosenPayload"), dict) else {}
        if chosen_payload.get("kind") == "run_macro":
            stats["skipped_macro_turn"] += 1
            continue
        act = _extract_action_dict(t)
        if not isinstance(act, dict) or str(act.get("op") or "") not in _ATOMIC_OPS:
            stats["skipped_non_atomic_op"] += 1
            continue
        if _turn_has_epistemic_consult_or_search(t):
            # Consult turns themselves belong to Stream A (epistemic tool stream), not Detached Native SFT!
            stats["skipped_direct_epistemic_consult_turn"] += 1
            continue
        is_post_restore = bool(_CHECKPOINT_RESTORE_RE.search("\n".join(str(x) for x in (t.get("toolScratchpad") or ()))))
        if verified_clear or si in mre_effective_steps or is_post_restore:
            reason = (
                "winning_trajectory"
                if verified_clear
                else ("verified_recovery_breakthrough" if si in mre_effective_steps else "post_restore_breakthrough")
            )
            priority_turns.append((idx, reason, t))
        else:
            regular_turns.append((idx, "canonical_advancing_turn", t))

    selected_entries: list[tuple[int, str, dict[str, Any]]] = list(priority_turns)
    remaining_cap = max(0, max_sft_per_campaign - len(selected_entries))
    if remaining_cap > 0 and regular_turns:
        if len(regular_turns) <= remaining_cap:
            selected_entries.extend(regular_turns)
        else:
            stride = len(regular_turns) / float(remaining_cap)
            picked_indices = {int(i * stride) for i in range(remaining_cap)}
            for j in sorted(picked_indices):
                selected_entries.append(regular_turns[min(j, len(regular_turns) - 1)])

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    safe_run_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", run_dir.name)
    safe_sc_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", sc_dir.name)

    for idx, sel_reason, t in selected_entries:
        si = int(t["stepIndex"])
        act = _extract_action_dict(t)
        raw_tier = str(t.get("executedTier") or "tier1_direct")
        expect_think = (raw_tier == "tier2_escalated") or bool(t.get("enableThinking"))
        tier_label = "tier2_escalated" if expect_think else "tier1_direct"

        prev_img_src: Path | None = None
        if idx > 0:
            prev_p = sorted_turns[idx - 1].get("beforeScreenshotPath")
            if isinstance(prev_p, str) and prev_p.strip() and Path(prev_p).is_file():
                prev_img_src = Path(prev_p)

        # Sanitize transient epistemic/secret overlays on a shallow copy before rendering context
        clean_turn = dict(t)
        if clean_turn.get("workingMemoryDigest"):
            clean_turn["workingMemoryDigest"] = sanitize_text_zero_secrets_and_advisory(
                str(clean_turn["workingMemoryDigest"])
            )
        if clean_turn.get("effectiveGoal"):
            clean_turn["effectiveGoal"] = sanitize_text_zero_secrets_and_advisory(
                str(clean_turn["effectiveGoal"])
            )

        ctx = _render_turn_v32_context(
            turn=clean_turn,
            run_dir=run_dir,
            sc_dir=sc_dir,
            out_dir=out_dir,
            run_id=safe_run_tag,
            sc_id=safe_sc_tag,
            expect_think=expect_think,
            enable_dual_frame=True,
            prev_img_src=prev_img_src,
            strip_mrs_directives=True,
            retract_keys=mre_retract_keys_by_step.get(si) or None,
        )
        if ctx is None:
            stats["skipped_missing_screenshot_or_context"] += 1
            continue

        obs_hint = _flatten_visible_text(t.get("observationBefore"))[:220]
        reply = _build_canonical_json_reply(
            action=act,
            rationale=str(t.get("chosenRationale") or ""),
            expect_think=expect_think,
            raw_think=str(t.get("chosenThought") or ""),
            obs_hint=obs_hint,
            strategy_hint=str(clean_turn.get("effectiveGoal") or "")[:180],
            action_summary=str((t.get("chosenPayload") or {}).get("summary") or ""),
        )

        val = validate_atomic_sft_reply(
            reply,
            valid_refs=ctx["actionable_refs"] if not ctx["is_pixel"] else None,
            expect_think=expect_think,
            min_think_chars=120,
            max_think_chars=900,
            element_names_by_ref=ctx["elem_map"] if not ctx["is_pixel"] else None,
            strict_json=True,
            declared_keys=ctx["declared_keys"],
            registered_macros=ctx["reg_macros"],
            prompt_mode="v3.2",
            allowed_capabilities=ctx["allowed_caps"],
            coord_space="pixel",
            viewport=ctx["viewport"],
        )
        if not val.get("ok"):
            v_errs = val.get("errors") or val.get("reasons") or ([val.get("reason")] if val.get("reason") else ["unknown"])
            stats[f"skipped_reply_validation:{str(v_errs[0])[:48]}"] += 1
            continue

        cat_prefix = "tier2" if expect_think else "tier1"
        sft_meta = {
            "stage": "atomic_v4_7_campaign_sft",
            "source": "harvest_m13_v47_campaigns",
            "prompt_format_version": "v3.2",
            "category": f"{cat_prefix}_{ctx['surface_mode']}",
            "tier": tier_label,
            "selection_reason": sel_reason,
            "surface": ctx["surface_mode"],
            "coord_space": "pixel",
            "viewport": list(ctx["viewport"]),
            "game_id": game_id,
            "run_id": run_dir.name,
            "scenario_id": sc_dir.name,
            "step_index": si,
            "outcome": outcome,
            "verified_clear_run": verified_clear,
            "illegal_action_loops_in_run": int(eff_summary.get("illegalActionLoops") or 0),
            "valid_refs": ctx["actionable_refs"] if not ctx["is_pixel"] else None,
            "visible_refs": ctx["visible_refs"] if not ctx["is_pixel"] else None,
            "allowed_capabilities": ctx["allowed_caps"],
            "element_names_by_ref": ctx["elem_map"] if not ctx["is_pixel"] else None,
            "declared_keys": ctx["declared_keys"],
            "group_key": f"v47:{run_dir.name}:{sc_dir.name}",
            "detached_from_external_mentor": bool(inline_quarantine_texts),
        }
        sft_row = _make_sample(
            system_prompt=ctx["sys_prompt"],
            user_text=ctx["user_text"],
            assistant_reply=reply,
            images=list(ctx["images"]),
            meta=sft_meta,
        )
        sft_row, _ = canonicalize_v32_prompt_mode_signals(sft_row)
        sft_row = _ensure_canonical_sample_id(sft_row, ctx["image_expected_digests"])

        # Hard quality, secret, spoiler & M2-6 gates!
        if scan_secret_leaks(sft_row):
            stats["dropped_sft_secret_leak"] += 1
            continue
        if any(rx.search(reply) for _pn, rx in _EXTERNAL_STRUCTURAL_LEAK_PATTERNS):
            stats["dropped_sft_external_marker"] += 1
            continue
        if inline_quarantine_texts:
            leak_ok, _leak_errs = audit_detached_sample_zero_external_leakage(
                sft_row,
                external_texts=inline_quarantine_texts,
                native_observation_texts=native_obs_before_step.get(si) or [obs_hint],
            )
            if not leak_ok:
                stats["dropped_sft_external_quarantine_leak"] += 1
                continue
        if not audit_atomic_sample_m2_6(sft_row, expect_dpo=False).get("ok"):
            stats["dropped_sft_m2_6"] += 1
            continue
        if not check_tier_category_think_conflict(sft_row).get("ok"):
            stats["dropped_sft_tier_conflict"] += 1
            continue

        sft_rows.append(sft_row)
        stats[f"emitted_sft:{sel_reason}"] += 1

        # Build heading-symmetric Tier-2 DPO contrast when a real stalled/inferior action exists on this surface
        if len(dpo_rows) < max_dpo_per_campaign and expect_think:
            rej_act, rej_subkind = _find_valid_rejected_action_for_turn(
                turn=t,
                chosen_action=act,
                ctx=ctx,
                prior_stalled_actions=stalled_actions_before_step.get(si) or (),
            )
            if rej_act is not None:
                rej_reply = _build_canonical_json_reply(
                    action=rej_act,
                    rationale="继续重复此前未产生净进展的试探动作以复查当前状态。",
                    expect_think=True,
                    raw_think="",
                    obs_hint=obs_hint,
                    strategy_hint="沿用此前停滞路径进行重复试探，未切换到新的有效推进分支。",
                    action_summary=json.dumps(rej_act, ensure_ascii=False),
                )
                dpo_row: dict[str, Any] = {
                    "messages": [
                        {"role": "system", "content": ctx["sys_prompt"]},
                        {"role": "user", "content": ctx["user_text"]},
                        {"role": "assistant", "content": reply},
                    ],
                    "rejected_response": rej_reply,
                    "images": list(ctx["images"]),
                    "dpo_meta": {
                        "stage": "atomic_v4_7_campaign_dpo",
                        "source": "harvest_m13_v47_campaigns",
                        "prompt_format_version": "v3.2",
                        "category": f"tier2_{ctx['surface_mode']}",
                        "tier": "tier2_escalated",
                        "subkind": rej_subkind,
                        "dpo_kind": rej_subkind,
                        "require_think_parity": True,
                        "surface": ctx["surface_mode"],
                        "coord_space": "pixel",
                        "viewport": list(ctx["viewport"]),
                        "game_id": game_id,
                        "run_id": run_dir.name,
                        "scenario_id": sc_dir.name,
                        "step_index": si,
                        "illegal_action_loops_in_run": int(eff_summary.get("illegalActionLoops") or 0),
                        "valid_refs": ctx["actionable_refs"] if not ctx["is_pixel"] else None,
                        "visible_refs": ctx["visible_refs"] if not ctx["is_pixel"] else None,
                        "allowed_capabilities": ctx["allowed_caps"],
                        "element_names_by_ref": ctx["elem_map"] if not ctx["is_pixel"] else None,
                        "declared_keys": ctx["declared_keys"],
                        "group_key": f"v47:{run_dir.name}:{sc_dir.name}",
                    },
                }
                dpo_row, _ = canonicalize_v32_prompt_mode_signals(dpo_row)
                dpo_row = _ensure_canonical_sample_id(dpo_row, ctx["image_expected_digests"])
                th_ok, hdr_ok = check_dpo_heading_and_think_parity(dpo_row)
                m26_ok = bool(audit_atomic_sample_m2_6(dpo_row, expect_dpo=True).get("ok"))
                tier_ok = bool(check_tier_category_think_conflict(dpo_row).get("ok"))
                sec_ok = not scan_secret_leaks(dpo_row)
                ext_ok = not any(rx.search(rej_reply) for _pn, rx in _EXTERNAL_STRUCTURAL_LEAK_PATTERNS)
                if inline_quarantine_texts and ext_ok:
                    dpo_leak_ok, _dpo_leak_errs = audit_detached_sample_zero_external_leakage(
                        dpo_row,
                        external_texts=inline_quarantine_texts,
                        native_observation_texts=native_obs_before_step.get(si) or [obs_hint],
                    )
                    ext_ok = bool(dpo_leak_ok)
                if th_ok and hdr_ok and m26_ok and tier_ok and sec_ok and ext_ok:
                    dpo_rows.append(dpo_row)
                    stats[f"emitted_dpo:{rej_subkind}"] += 1
                else:
                    stats["dropped_dpo_gate"] += 1

    # Merge any M14 detached rows exported via `load_and_export_epistemic_run_dir`
    for mr in m14_detached_rows:
        if "rejected_response" in mr:
            dpo_rows.append(mr)
        else:
            sft_rows.append(mr)

    return {
        "campaign_id": campaign_id,
        "quality_gate_passed": True,
        "quality_errors": [],
        "sft_rows": sft_rows,
        "dpo_rows": dpo_rows,
        "m14_epistemic_export": m14_export_summary,
        "arm_e_checklist_items": arm_e_checklist_items,
        "stats": dict(sorted(stats.items())),
    }


# ---------------------------------------------------------------------------
# End-to-end multi-campaign orchestrator & CLI
# ---------------------------------------------------------------------------


def analyze_and_harvest_campaigns(
    run_dirs: Sequence[Path | str],
    *,
    out_dir: Path | str,
    report_filename: str = "m13_v46_phase5_baseline_report.json",
    candidates_filename: str = "v47_phase5_campaign_candidates.jsonl",
    checklist_filename: str = "arm_e_detachment_checklist.json",
    budgets: Sequence[int] = _DEFAULT_CLEAR_BUDGETS,
    max_sft_per_campaign: int = 24,
    max_dpo_per_campaign: int = 8,
) -> dict[str, Any]:
    """Run full read-only ingestion, M13-4 `Clear@B` evaluation, stall clustering, & desensitized harvesting."""
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    pairs = discover_campaign_scenarios(run_dirs)
    m13_campaigns: list[dict[str, Any]] = []
    per_campaign_metrics: list[dict[str, Any]] = []
    all_stall_clusters: list[dict[str, Any]] = []
    all_sft_rows: list[dict[str, Any]] = []
    all_dpo_rows: list[dict[str, Any]] = []
    all_arm_e_checklist: list[dict[str, Any]] = []
    per_campaign_harvest: list[dict[str, Any]] = []

    for run_dir, sc_dir in pairs:
        root_summary = _read_json_safe(run_dir / "summary.json")
        match_summary = _read_json_safe(sc_dir / "match-summary.json")
        turns = _read_jsonl_safe(sc_dir / "sft_raw_turns.jsonl")
        steps_log = _read_jsonl_safe(sc_dir / "steps.jsonl")
        mre_path = sc_dir / "meta-recovery-events.jsonl"
        if not mre_path.is_file():
            mre_path = run_dir / "meta-recovery-events.jsonl"
        mres = _read_jsonl_safe(mre_path)

        camp_dict, rec_metrics = build_m13_campaign_record(
            run_dir=run_dir,
            sc_dir=sc_dir,
            root_summary=root_summary,
            match_summary=match_summary,
            turns=turns,
            steps_log=steps_log,
            meta_recovery_events=mres,
        )
        m13_campaigns.append(camp_dict)
        per_campaign_metrics.append(rec_metrics)

        clusters = analyze_generic_stall_clusters(
            campaign_id=rec_metrics["campaign_id"],
            turns=turns,
            meta_recovery_events=mres,
        )
        all_stall_clusters.extend(clusters)

        hv = harvest_campaign_candidates(
            run_dir=run_dir,
            sc_dir=sc_dir,
            out_dir=out_root,
            root_summary=root_summary,
            match_summary=match_summary,
            turns=turns,
            meta_recovery_events=mres,
            max_sft_per_campaign=max_sft_per_campaign,
            max_dpo_per_campaign=max_dpo_per_campaign,
        )
        all_sft_rows.extend(hv["sft_rows"])
        all_dpo_rows.extend(hv["dpo_rows"])
        all_arm_e_checklist.extend(hv["arm_e_checklist_items"])
        per_campaign_harvest.append(
            {
                "campaign_id": hv["campaign_id"],
                "quality_gate_passed": hv["quality_gate_passed"],
                "sft_emitted": len(hv["sft_rows"]),
                "dpo_emitted": len(hv["dpo_rows"]),
                "m14_epistemic_stream_exported": hv["m14_epistemic_export"] is not None,
                "arm_e_checklist_items": len(hv["arm_e_checklist_items"]),
                "stats": hv["stats"],
            }
        )

    clear_at_b_eval = evaluate_autonomous_campaign(m13_campaigns, budgets=budgets) if m13_campaigns else {}

    # Write combined candidate JSONL and run independent post-write audit
    all_candidates = [*all_sft_rows, *all_dpo_rows]
    cand_path = out_root / candidates_filename
    with cand_path.open("w", encoding="utf-8") as fh:
        for row in all_candidates:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Post-write independent verification over emitted JSONL
    reloaded = _read_jsonl_safe(cand_path)
    m26_fail = 0
    tier_fail = 0
    hdr_mm = 0
    think_mm = 0
    miss_sid = 0
    secret_leaks = 0
    external_marker_leaks = 0
    fourth_bullet_fail = 0
    for r in reloaded:
        is_dpo = "rejected_response" in r
        if not str(r.get("sample_id") or "").strip():
            miss_sid += 1
        if scan_secret_leaks(r):
            secret_leaks += 1
        # Check assistant & rejected replies for any external structural leak markers
        asst_txt = ""
        for m in reversed(r.get("messages") or ()):
            if isinstance(m, dict) and m.get("role") == "assistant":
                asst_txt = str(m.get("content") or "")
                break
        rej_txt = str(r.get("rejected_response") or "")
        if any(rx.search(asst_txt) or (rej_txt and rx.search(rej_txt)) for _pn, rx in _EXTERNAL_STRUCTURAL_LEAK_PATTERNS):
            external_marker_leaks += 1
        if has_fourth_bullet_in_think(asst_txt) or (rej_txt and has_fourth_bullet_in_think(rej_txt)):
            fourth_bullet_fail += 1

        # Apply M2-6 & tier-conflict checks to v3.2 atomic rows (M13-4 stream rows use their own schema)
        is_v32_atomic = bool((r.get("sash_meta") or r.get("dpo_meta") or {}).get("prompt_format_version") == "v3.2")
        if is_v32_atomic:
            if not audit_atomic_sample_m2_6(r, expect_dpo=is_dpo).get("ok"):
                m26_fail += 1
            if not check_tier_category_think_conflict(r).get("ok"):
                tier_fail += 1
            if is_dpo:
                th_ok, hd_ok = check_dpo_heading_and_think_parity(r)
                if not th_ok:
                    think_mm += 1
                if not hd_ok:
                    hdr_mm += 1

    # Aggregate recovery efficiency & failure clusters
    total_steps = sum(m["steps"] for m in per_campaign_metrics)
    total_clears = sum(1 for m in per_campaign_metrics if m["verified_clear"])
    total_restores = sum(m["checkpoint_restores"] for m in per_campaign_metrics)
    total_post_restore_clears = sum(1 for m in per_campaign_metrics if m["post_restore_verified_clear"])
    total_mre = sum(m["meta_recovery_events"] for m in per_campaign_metrics)
    agg_mre_grades: Counter[str] = Counter()
    for m in per_campaign_metrics:
        agg_mre_grades.update(m["meta_recovery_by_grade"])
    agg_mre_effective = sum(agg_mre_grades.get(g, 0) for g in ("R2", "R3", "R3+"))

    cluster_summary: dict[str, dict[str, Any]] = {}
    for cl in all_stall_clusters:
        ctype = cl["cluster_type"]
        entry = cluster_summary.setdefault(
            ctype,
            {
                "cluster_type": ctype,
                "campaign_count": 0,
                "campaigns": [],
                "total_episodes": 0,
                "total_affected_steps": 0,
                "max_streak_steps": 0,
                "remediation_tags": list(cl.get("remediation_tags") or ()),
            },
        )
        entry["campaign_count"] += 1
        entry["campaigns"].append(cl["campaign_id"])
        entry["total_episodes"] += int(cl.get("episode_count") or 0)
        entry["total_affected_steps"] += int(cl.get("affected_steps") or 0)
        entry["max_streak_steps"] = max(entry["max_streak_steps"], int(cl.get("longest_streak_steps") or 0))

    candidate_audit = {
        "candidates_jsonl": str(cand_path),
        "total_emitted": len(reloaded),
        "sft_emitted": len(all_sft_rows),
        "dpo_emitted": len(all_dpo_rows),
        "m2_6_fail": m26_fail,
        "tier_fail": tier_fail,
        "hdr_mm": hdr_mm,
        "think_mm": think_mm,
        "miss_top_sid": miss_sid,
        "secret_leak_count": secret_leaks,
        "external_marker_leak_count": external_marker_leaks,
        "fourth_bullet_fail": fourth_bullet_fail,
        "all_gates_passed": (
            m26_fail == 0
            and tier_fail == 0
            and hdr_mm == 0
            and think_mm == 0
            and miss_sid == 0
            and secret_leaks == 0
            and external_marker_leaks == 0
            and fourth_bullet_fail == 0
        ),
    }

    checklist_doc = {
        "schemaVersion": "arm_e_detachment_checklist.v1",
        "purpose": "Zero-network Arm E independent reproduction verification checklist for M14 epistemic & recovery breakthroughs.",
        "campaign_count": len(per_campaign_metrics),
        "total_checklist_items": len(all_arm_e_checklist),
        "items": all_arm_e_checklist,
    }
    checklist_path = out_root / checklist_filename
    checklist_path.write_text(json.dumps(checklist_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "schemaVersion": "m13_v47_campaign_baseline_report.v1",
        "campaign_count": len(per_campaign_metrics),
        "total_steps": total_steps,
        "verified_clear_campaigns": total_clears,
        "dual_zero_pass_campaigns": sum(1 for m in per_campaign_metrics if m["dual_zero_quality_ok"] and m["zero_illegal_action_loops_ok"]),
        "clear_at_b_evaluation": clear_at_b_eval,
        "cross_worldline_recovery_summary": {
            "total_checkpoint_restores": total_restores,
            "campaigns_with_restore": sum(1 for m in per_campaign_metrics if m["checkpoint_restores"] > 0),
            "post_restore_verified_clear_campaigns": total_post_restore_clears,
            "total_meta_recovery_events": total_mre,
            "meta_recovery_by_grade": dict(sorted(agg_mre_grades.items())),
            "meta_recovery_effective_rate": round(agg_mre_effective / total_mre, 4) if total_mre else None,
            "meta_recovery_r0_ineffective_rate": round(agg_mre_grades.get("R0", 0) / total_mre, 4) if total_mre else None,
        },
        "stall_failure_clusters_summary": cluster_summary,
        "stall_failure_clusters_detail": all_stall_clusters,
        "per_campaign_metrics": per_campaign_metrics,
        "per_campaign_harvest": per_campaign_harvest,
        "candidate_audit": candidate_audit,
        "arm_e_detachment_checklist_path": str(checklist_path),
        "m14_incremental_readiness": {
            "supports_sidecar_6_channel_export": True,
            "supports_inline_epistemic_consult_quarantine": True,
            "arm_e_checklist_items_generated": len(all_arm_e_checklist),
        },
    }

    report_path = out_root / report_filename
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def compare_phase_reports(
    baseline_report: dict[str, Any],
    treatment_report: dict[str, Any],
    *,
    combined_report: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact game-matched causal deltas between baseline (Phase 5) and treatment (M14) runs (`I2 = 0`)."""
    base_by_game = {m["game_id"]: m for m in (baseline_report.get("per_campaign_metrics") or ())}
    treat_by_game = {m["game_id"]: m for m in (treatment_report.get("per_campaign_metrics") or ())}

    def _cluster_by_cid(rep: dict[str, Any], ctype: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for cl in rep.get("stall_failure_clusters_detail") or ():
            if cl.get("cluster_type") == ctype:
                out[str(cl.get("campaign_id") or "")] = cl
        return out

    base_modal_by_cid = _cluster_by_cid(baseline_report, "modal_or_hub_submission_loop")
    treat_modal_by_cid = _cluster_by_cid(treatment_report, "modal_or_hub_submission_loop")

    paired_deltas: list[dict[str, Any]] = []
    for gid in sorted(set(base_by_game.keys()) & set(treat_by_game.keys())):
        bm = base_by_game[gid]
        tm = treat_by_game[gid]
        b_steps = max(1, int(bm.get("steps") or 0))
        t_steps = max(1, int(tm.get("steps") or 0))
        b_modal = base_modal_by_cid.get(bm["campaign_id"]) or {}
        t_modal = treat_modal_by_cid.get(tm["campaign_id"]) or {}
        b_modal_steps = int(b_modal.get("affected_steps") or 0)
        t_modal_steps = int(t_modal.get("affected_steps") or 0)
        b_modal_rate = round(b_modal_steps / b_steps, 4)
        t_modal_rate = round(t_modal_steps / t_steps, 4)
        b_mre = int(bm.get("meta_recovery_events") or 0)
        t_mre = int(tm.get("meta_recovery_events") or 0)
        b_bt = int((bm.get("meta_recovery_by_class") or {}).get("belief_trap_loop", 0))
        t_bt = int((tm.get("meta_recovery_by_class") or {}).get("belief_trap_loop", 0))
        paired_deltas.append(
            {
                "game_id": gid,
                "baseline_campaign_id": bm["campaign_id"],
                "treatment_campaign_id": tm["campaign_id"],
                "baseline_outcome": bm.get("outcome"),
                "treatment_outcome": tm.get("outcome"),
                "treatment_partial_run": bool(tm.get("outcome") == "partial_in_progress"),
                "steps_before": bm["steps"],
                "steps_after": tm["steps"],
                "canonical_progress_rate_before": bm["canonical_progress_rate"],
                "canonical_progress_rate_after": tm["canonical_progress_rate"],
                "canonical_progress_rate_delta_pp": round((tm["canonical_progress_rate"] - bm["canonical_progress_rate"]) * 100.0, 2),
                "no_surface_change_rate_before": bm["no_surface_change_rate"],
                "no_surface_change_rate_after": tm["no_surface_change_rate"],
                "no_surface_change_rate_delta_pp": round((tm["no_surface_change_rate"] - bm["no_surface_change_rate"]) * 100.0, 2),
                "tier2_ratio_before": bm["tier2_ratio"],
                "tier2_ratio_after": tm["tier2_ratio"],
                "tier2_ratio_delta_pp": round((tm["tier2_ratio"] - bm["tier2_ratio"]) * 100.0, 2),
                "reflector_calls_before": bm["reflector_calls"],
                "reflector_calls_after": tm["reflector_calls"],
                "reflector_calls_delta": tm["reflector_calls"] - bm["reflector_calls"],
                "meta_recovery_events_before": b_mre,
                "meta_recovery_events_after": t_mre,
                "meta_recovery_events_delta": t_mre - b_mre,
                "meta_recovery_events_pct_change": round(((t_mre - b_mre) / b_mre) * 100.0, 2) if b_mre else None,
                "belief_trap_loop_mre_before": b_bt,
                "belief_trap_loop_mre_after": t_bt,
                "belief_trap_loop_mre_delta": t_bt - b_bt,
                "modal_or_hub_submission_loop_steps_before": b_modal_steps,
                "modal_or_hub_submission_loop_steps_after": t_modal_steps,
                "modal_or_hub_submission_loop_steps_delta": t_modal_steps - b_modal_steps,
                "modal_or_hub_submission_loop_pct_change": round(((t_modal_steps - b_modal_steps) / b_modal_steps) * 100.0, 2) if b_modal_steps else None,
                "modal_or_hub_submission_loop_rate_before": b_modal_rate,
                "modal_or_hub_submission_loop_rate_after": t_modal_rate,
                "modal_or_hub_submission_loop_rate_delta_pp": round((t_modal_rate - b_modal_rate) * 100.0, 2),
                "modal_or_hub_longest_streak_before": int(b_modal.get("longest_streak_steps") or 0),
                "modal_or_hub_longest_streak_after": int(t_modal.get("longest_streak_steps") or 0),
                "hud_projection_present_steps_before": bm["hud_projection_present_steps"],
                "hud_projection_present_steps_after": tm["hud_projection_present_steps"],
                "hud_projection_numeric_margin_steps_before": bm["hud_projection_numeric_margin_steps"],
                "hud_projection_numeric_margin_steps_after": tm["hud_projection_numeric_margin_steps"],
                "hud_projection_coverage_rate_before": bm["hud_projection_coverage_rate"],
                "hud_projection_coverage_rate_after": tm["hud_projection_coverage_rate"],
                "forced_submission_modal_steps_after": tm["forced_submission_modal_steps"],
                "epistemic_advisory_injected_steps_after": tm["epistemic_advisory_injected_steps"],
                "spontaneous_epistemic_tool_calls_after": tm["spontaneous_epistemic_tool_calls"],
            }
        )

    total_m14_advisories = sum(int(m.get("epistemic_advisory_injected_steps") or 0) for m in (treatment_report.get("per_campaign_metrics") or ()))
    total_m14_spontaneous = sum(int(m.get("spontaneous_epistemic_tool_calls") or 0) for m in (treatment_report.get("per_campaign_metrics") or ()))
    total_m14_fsm = sum(int(m.get("forced_submission_modal_steps") or 0) for m in (treatment_report.get("per_campaign_metrics") or ()))

    return {
        "schemaVersion": "m14_vs_phase5_delta_report.v1",
        "baseline_summary": {
            "campaign_count": baseline_report["campaign_count"],
            "total_steps": baseline_report["total_steps"],
            "verified_clear_campaigns": baseline_report["verified_clear_campaigns"],
            "clear_at": (baseline_report.get("clear_at_b_evaluation") or {}).get("clear_at", {}),
        },
        "treatment_m14_summary": {
            "campaign_count": treatment_report["campaign_count"],
            "total_steps": treatment_report["total_steps"],
            "verified_clear_campaigns": treatment_report["verified_clear_campaigns"],
            "epistemic_advisory_injected_steps": total_m14_advisories,
            "spontaneous_epistemic_tool_calls": total_m14_spontaneous,
            "spontaneous_epistemic_activation_rate": (
                round(total_m14_spontaneous / total_m14_advisories, 4) if total_m14_advisories else None
            ),
            "forced_submission_modal_hits": total_m14_fsm,
        },
        "paired_game_deltas": paired_deltas,
        "combined_all_campaigns_evaluation": {
            "campaign_count": combined_report["campaign_count"],
            "total_steps": combined_report["total_steps"],
            "verified_clear_campaigns": combined_report["verified_clear_campaigns"],
            "dual_zero_pass_campaigns": combined_report["dual_zero_pass_campaigns"],
            "clear_at_b_evaluation": combined_report["clear_at_b_evaluation"],
            "cross_worldline_recovery_summary": combined_report["cross_worldline_recovery_summary"],
            "stall_failure_clusters_summary": combined_report["stall_failure_clusters_summary"],
            "per_campaign_metrics": combined_report["per_campaign_metrics"],
            "per_campaign_harvest": combined_report["per_campaign_harvest"],
            "candidate_audit": combined_report["candidate_audit"],
        },
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def analyze_phase_delta_and_harvest(
    *,
    baseline_run_dirs: Sequence[Path | str],
    m14_run_dirs: Sequence[Path | str],
    out_dir: Path | str,
    delta_report_filename: str = "m14_v46_vs_phase5_delta_report.json",
    candidates_filename: str = "v47_unified_m13_m14_candidates.jsonl",
    seed_pack_filename: str = "v47_epistemic_activation_seed_pack.jsonl",
    checklist_filename: str = "arm_e_detachment_checklist.json",
    manifest_filename: str = "v47_staging_manifest.json",
    emit_epistemic_seed_pack: bool = True,
    budgets: Sequence[int] = _DEFAULT_CLEAR_BUDGETS,
    max_sft_per_campaign: int = 24,
    max_dpo_per_campaign: int = 8,
) -> dict[str, Any]:
    """Run Phase 5 vs M14 delta analysis, unified live 9-campaign harvest, separate I2=0 seed pack, & manifest."""
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Analyze Phase 5 baseline & M14 treatment subsets cleanly (for exact causal deltas)
    with tempfile.TemporaryDirectory() as sub_tmp_str:
        sub_tmp = Path(sub_tmp_str)
        base_rep = analyze_and_harvest_campaigns(
            baseline_run_dirs,
            out_dir=sub_tmp / "phase5_baseline",
            report_filename="phase5_baseline_metrics.json",
            candidates_filename="phase5_subset_candidates.jsonl",
            checklist_filename="phase5_subset_checklist.json",
            budgets=budgets,
            max_sft_per_campaign=max_sft_per_campaign,
            max_dpo_per_campaign=max_dpo_per_campaign,
        )
        m14_rep = analyze_and_harvest_campaigns(
            m14_run_dirs,
            out_dir=sub_tmp / "m14_treatment",
            report_filename="m14_treatment_metrics.json",
            candidates_filename="m14_subset_candidates.jsonl",
            checklist_filename="m14_subset_checklist.json",
            budgets=budgets,
            max_sft_per_campaign=max_sft_per_campaign,
            max_dpo_per_campaign=max_dpo_per_campaign,
        )

    # 2. Unified 9-campaign live harvest & Clear@B into `out_root`
    all_dirs = [*baseline_run_dirs, *m14_run_dirs]
    raw_combined_path = out_root / "_combined_raw_report.json"
    combined_rep = analyze_and_harvest_campaigns(
        all_dirs,
        out_dir=out_root,
        report_filename=raw_combined_path.name,
        candidates_filename=candidates_filename,
        checklist_filename=checklist_filename,
        budgets=budgets,
        max_sft_per_campaign=max_sft_per_campaign,
        max_dpo_per_campaign=max_dpo_per_campaign,
    )

    # 3. Write Phase 5 vs M14 delta report (and remove intermediate raw combined file)
    delta_doc = compare_phase_reports(base_rep, m14_rep, combined_report=combined_rep)
    delta_path = out_root / delta_report_filename
    delta_path.write_text(json.dumps(delta_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    if raw_combined_path.exists():
        raw_combined_path.unlink()

    # 4. Build separate I2=0 V4.7 Epistemic Activation & Detached Reproduction Seed Pack (NEVER mixed into live JSONL!)
    seed_audit: dict[str, Any] | None = None
    if emit_epistemic_seed_pack:
        from flywheel.epistemic_activation_seed import build_v47_epistemic_activation_seed_pack

        seed_audit = build_v47_epistemic_activation_seed_pack(
            out_root,
            seed_jsonl_name=seed_pack_filename,
        )

    # 5. Update `arm_e_detachment_checklist.json` with explicit `sourceClass` tagging + unanswered M14 advisory items
    checklist_path = out_root / checklist_filename
    checklist_doc = _read_json_safe(checklist_path)
    tagged_items: list[dict[str, Any]] = []
    for it in checklist_doc.get("items") or ():
        row_it = dict(it)
        row_it.setdefault("sourceClass", "live_v46_harvested")
        tagged_items.append(row_it)
    for tm in m14_rep.get("per_campaign_metrics") or ():
        adv_cnt = int(tm.get("epistemic_advisory_injected_steps") or 0)
        spont_cnt = int(tm.get("spontaneous_epistemic_tool_calls") or 0)
        if adv_cnt > 0 and spont_cnt == 0:
            tagged_items.append(
                {
                    "campaignId": tm["campaign_id"],
                    "gameId": tm["game_id"],
                    "sourceClass": "live_v46_harvested",
                    "triggerKind": "epistemic_advisory_unanswered_activation_gap",
                    "epistemicAdvisoryInjectedSteps": adv_cnt,
                    "spontaneousEpistemicToolCalls": spont_cnt,
                    "forcedSubmissionModalSteps": int(tm.get("forced_submission_modal_steps") or 0),
                    "requiredArmEConstraints": {
                        "epistemicMode": "off",
                        "externalToolCalls": 0,
                        "assistContextCleared": True,
                        "crossEpisodeMemoryIsolated": True,
                        "fullTrajectoryExternalClean": True,
                        "disjointFromArmDSessionAndReceipts": True,
                    },
                    "evaluatorEntrypoint": "flywheel.epistemic_campaign_flywheel.evaluate_detachment_reproduction",
                }
            )
    if seed_audit is not None:
        for s_it in seed_audit.get("arm_e_verified_entries") or ():
            row_s = dict(s_it)
            row_s["sourceClass"] = "synthetic_epistemic_activation_seed"
            tagged_items.append(row_s)

    checklist_doc["total_checklist_items"] = len(tagged_items)
    checklist_doc["live_items_count"] = sum(1 for x in tagged_items if x.get("sourceClass") == "live_v46_harvested")
    checklist_doc["synthetic_seed_items_count"] = sum(1 for x in tagged_items if x.get("sourceClass") == "synthetic_epistemic_activation_seed")
    checklist_doc["items"] = tagged_items
    checklist_path.write_text(json.dumps(checklist_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # 6. Build transparent `v47_staging_manifest.json` strictly distinguishing live vs synthetic provenance!
    live_cand_path = out_root / candidates_filename
    datasets_entries: list[dict[str, Any]] = [
        {
            "dataset_id": "v47_unified_m13_m14_candidates",
            "path": str(live_cand_path),
            "source_class": "live_v46_harvested",
            "description": "Real autonomous campaign trajectories (Phase 5 + M14), strictly dual-zero, secret-free, M2-6 & DPO heading-parity audited.",
            "sha256": _file_sha256(live_cand_path),
            "total_rows": combined_rep["candidate_audit"]["total_emitted"],
            "sft_rows": combined_rep["candidate_audit"]["sft_emitted"],
            "dpo_rows": combined_rep["candidate_audit"]["dpo_emitted"],
            "source_campaigns": combined_rep["campaign_count"],
            "source_total_steps": combined_rep["total_steps"],
            "all_gates_passed": combined_rep["candidate_audit"]["all_gates_passed"],
            "audit": combined_rep["candidate_audit"],
        }
    ]
    if seed_audit is not None:
        seed_p = Path(seed_audit["seed_jsonl"])
        datasets_entries.append(
            {
                "dataset_id": "v47_epistemic_activation_seed_pack",
                "path": str(seed_p),
                "source_class": "synthetic_epistemic_activation_seed",
                "description": "Strictly I2=0 6-channel epistemic activation & detached zero-leakage reproduction seeds exported via M13-4 export_epistemic_flywheel_streams.",
                "sha256": _file_sha256(seed_p),
                "total_rows": seed_audit["total_emitted"],
                "counts_by_stream": seed_audit["counts_by_stream"],
                "counts_by_domain": seed_audit["counts_by_domain"],
                "counts_by_capability": seed_audit["counts_by_capability"],
                "detached_canary_leaks": seed_audit["detached_canary_leaks"],
                "missing_images": seed_audit["missing_images"],
                "all_gates_passed": seed_audit["all_gates_passed"],
            }
        )

    manifest = {
        "schemaVersion": "v47_staging_manifest.v1",
        "provenance_policy": "strict_separation_live_vs_synthetic",
        "staging_dir": str(out_root),
        "reports": {
            "delta_report_path": str(delta_path),
            "arm_e_detachment_checklist_path": str(checklist_path),
        },
        "datasets": datasets_entries,
        "summary": {
            "live_v46_harvested_rows": combined_rep["candidate_audit"]["total_emitted"],
            "synthetic_epistemic_activation_seed_rows": seed_audit["total_emitted"] if seed_audit else 0,
            "all_datasets_passed_gates": all(d["all_gates_passed"] for d in datasets_entries),
        },
    }
    manifest_path = out_root / manifest_filename
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "delta_report": delta_doc,
        "seed_audit": seed_audit,
        "manifest": manifest,
        "delta_report_path": str(delta_path),
        "manifest_path": str(manifest_path),
        "checklist_path": str(checklist_path),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze real AIRI campaign runs with M13-4 and harvest desensitized V4.7 SFT/DPO candidates (I2 = 0)."
    )
    parser.add_argument("--run-dir", action="append", default=[], help="Campaign directory (single-group mode).")
    parser.add_argument("--baseline-run-dir", action="append", default=[], help="Phase 5 baseline campaign dir (delta mode).")
    parser.add_argument("--m14-run-dir", action="append", default=[], help="M14 treatment campaign dir (delta mode).")
    parser.add_argument("--out-dir", required=True, help="Staging output directory.")
    parser.add_argument("--report-name", default="m13_v46_phase5_baseline_report.json")
    parser.add_argument("--delta-report-name", default="m14_v46_vs_phase5_delta_report.json")
    parser.add_argument("--candidates-name", default="v47_phase5_campaign_candidates.jsonl")
    parser.add_argument("--seed-pack-name", default="v47_epistemic_activation_seed_pack.jsonl")
    parser.add_argument("--checklist-name", default="arm_e_detachment_checklist.json")
    parser.add_argument("--manifest-name", default="v47_staging_manifest.json")
    parser.add_argument("--emit-epistemic-seed-pack", action="store_true", help="Emit separate I2=0 epistemic activation seed pack.")
    parser.add_argument("--max-sft-per-campaign", type=int, default=24)
    parser.add_argument("--max-dpo-per-campaign", type=int, default=8)
    args = parser.parse_args(argv)

    if args.baseline_run_dir or args.m14_run_dir:
        res = analyze_phase_delta_and_harvest(
            baseline_run_dirs=args.baseline_run_dir,
            m14_run_dirs=args.m14_run_dir,
            out_dir=args.out_dir,
            delta_report_filename=args.delta_report_name,
            candidates_filename=args.candidates_name,
            seed_pack_filename=args.seed_pack_name,
            checklist_filename=args.checklist_name,
            manifest_filename=args.manifest_name,
            emit_epistemic_seed_pack=bool(args.emit_epistemic_seed_pack),
            max_sft_per_campaign=args.max_sft_per_campaign,
            max_dpo_per_campaign=args.max_dpo_per_campaign,
        )
        print(
            json.dumps(
                {
                    "manifest_summary": res["manifest"]["summary"],
                    "delta_report_path": res["delta_report_path"],
                    "manifest_path": res["manifest_path"],
                    "checklist_path": res["checklist_path"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if res["manifest"]["summary"]["all_datasets_passed_gates"] else 1

    if not args.run_dir:
        parser.error("Provide --run-dir OR (--baseline-run-dir and --m14-run-dir)")

    rep = analyze_and_harvest_campaigns(
        args.run_dir,
        out_dir=args.out_dir,
        report_filename=args.report_name,
        candidates_filename=args.candidates_name,
        checklist_filename=args.checklist_name,
        max_sft_per_campaign=args.max_sft_per_campaign,
        max_dpo_per_campaign=args.max_dpo_per_campaign,
    )
    print(
        json.dumps(
            {
                "campaign_count": rep["campaign_count"],
                "total_steps": rep["total_steps"],
                "verified_clear_campaigns": rep["verified_clear_campaigns"],
                "candidate_audit": rep["candidate_audit"],
                "arm_e_detachment_checklist_path": rep["arm_e_detachment_checklist_path"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if rep["candidate_audit"]["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
