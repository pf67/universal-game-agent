"""Unit & single-variable adversarial regression tests for M13-4-R27 Epistemic Flywheel & Clear@B Evaluator.

Uses strictly abstract symbolic codes (`GAME_ALPHA`, `GAME_BETA`, `LOC_01`, `ROUTE_CANARY_731`,
`EXT_SECRET_TOKEN_99`) with zero hardcoded game titles, slugs, or proper nouns (`I2 = 0`).
Covers all 6 mutually-exclusive channels with complete authoritative positive baselines plus
14 single-variable adversarial test suites closing every counterexample & Section 6 item from
GPT-6.3-Astra R1/R2/R3/R4/R5/R6/R7/R8/R9/R10/R11/R12/R13/R14/R15/R16/R17/R18/R19/R20/R21/R22/R23/R24/R25/R26 audits.

Section-6 Explicit Single-Variable Index (`# [S6-01]` .. `# [S6-15]`):
- `[S6-01]` `test_adv_01`: `beforeEvidenceRef="s10-after"` bidirectional taint on valid before+after baseline (`P0-01-A`)
- `[S6-02]` `test_adv_01`: Isolated delayed after-obs / milestone / recovery keeping both records present (`P0-01-C`)
- `[S6-03]` `test_adv_02`: Single-surface `press_key`, Unicode `【龘】`/`龘。`, symbols `🔑`/`+`, JSON dynamic params (`P0-01-E`)
- `[S6-04]` `test_adv_03`: Split shell-dict tests on exporter AND Arm D (`rawExternalText` vs `externalEvidenceById`) + pre-dedup raw duplicate-step turn quarantine (`P0-01-D`)
- `[S6-05]` `test_adv_04`: IEEE-754 unsafe finite floats `±2**53`, `2**53+1` rejected vs `2**53-1` accepted (`P0-02-D`)
- `[S6-06]` `test_adv_05`: Direct `verify_knowledge_proof_strict` set/dup/omit/Pass-1 collision/`r_turn!=turn`/blank & `None` receipt scope/declared scope conflict + outer probe taint into explicit Arm D (`P0-02-A`)
- `[S6-07]` `test_adv_05`: Unchanged registered signal, isolated invalid pre-registered signal, closed `predicate` dict, independent Variant A (`expected minimumDelta=0`) & Variant B (`matched minimumDelta=0`), unpaired transition (`P0-02-B`)
- `[S6-08]` `test_adv_06`: Typed conflict `True` vs `1`, explicit `arm_d_events` baseline + partial-scope malformed outer record isolation + proof-scoped cross-session inline taint (`P0-02-C`)
- `[S6-09]` `test_adv_07`: String `"r/s/u"` vs tuple `("r","s","u")` / `match_summary` conflict + explicit `None` scope ID rejection + pre-dedup raw multi-session detection (`P1-01`)
- `[S6-10]` `test_adv_11`: `verifiedMilestoneId=True`, `suspendedFrontierRank=0` missing/invalid vs valid, `10->12->11` regression, reconcile-only count (`P1-06`)
- `[S6-11]` `test_adv_12`: Unreferenced early Arm E turn receipt reuse & nested receipt spoof, unreferenced milestone table overlap, `same_state` `gameId`, unindexed `gameId`, strict Arm E `proofId` type (`P1-07`, `P1-03`)
- `[S6-12]` `test_adv_13`: `select` on button WITH valid `options`, `focused="false"` vs `True`, `scroll`/`drag` `disabled=0`, blank registry key `" "` taint (`P1-08`, `P1-09`)
- `[S6-13]` `test_adv_14`: Real valid Logistics DPO row mutating ONLY `dpo_meta["margin_continue"] = 10**400` (`P2-01`)
- `[S6-14]` `test_adv_14`: Outcome-decoupled `(P1, missing_H)` & `(missing_P, H1)` + split Arm D P-only vs H-only dup + outer taint inheritance + strict `verificationProofIds` (`P1-03`)
- `[S6-15]` `test_adv_14`: `load_and_export_epistemic_run_dir` with trajectory-scoped `arm_e_milestones.jsonl` & `arm_e_recovery_events.jsonl` cross-session same-ID isolation + same-session dup rejection (`P1-07`)
"""

from __future__ import annotations

import copy
import inspect
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.courtroom_qa_harvester import (  # noqa: E402
    _format_exact_action_brief,
)
import flywheel.epistemic_campaign_flywheel as _ecf_mod  # noqa: E402
from flywheel.epistemic_campaign_flywheel import (  # noqa: E402
    _build_detached_native_think_and_rationale,
    _build_isomorphic_epistemic_think_and_rationale,
    _build_isomorphic_logistics_think_and_rationale,
    _build_stage_aware_observation_index,
    _build_strict_receipt_index_for_turns,
    _build_whitelisted_detached_turn,
    _extract_native_element_coords_by_ref,
    _normalize_action_for_equality,
    _read_jsonl_dicts,
    audit_detached_sample_zero_external_leakage,
    collect_causal_native_observation_texts,
    collect_complete_external_quarantine_corpus,
    evaluate_autonomous_campaign,
    evaluate_detachment_reproduction,
    export_epistemic_flywheel_streams,
    load_and_export_epistemic_run_dir,
    validate_epistemic_incident_and_query,
    validate_stream_record_schema_exclusivity,
    verify_dual_zero_quality_gate,
    verify_exported_flywheel_dir_on_disk,
    verify_knowledge_proof_strict,
)
from flywheel.exporter.atomic_sft_packer import _THINK_RE  # noqa: E402


def _write_png(path: Path, color: tuple[int, int, int] = (32, 64, 96)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (1280, 720), color).save(path)


def _clean_summary(**overrides) -> dict:
    base = {"illegalActionLoops": 0, "auditRejections": 0}
    base.update(overrides)
    return base


def _auth_proof_kwargs(turns: list[dict], *, probe_rids: set[str] | None = None) -> dict:
    """Build mandatory authoritative `obs_index`, `receipts_by_id`, `duplicate_receipt_ids`, and `actual_dispatched_probe_receipt_ids` for direct `verify_knowledge_proof_strict` calls."""
    rcpts, dup_rids = _build_strict_receipt_index_for_turns(turns)
    rids = probe_rids if probe_rids is not None else {
        t["dispatchReceiptId"]
        for t in turns
        if isinstance(t, dict) and t.get("probeHypothesisId") and isinstance(t.get("dispatchReceiptId"), str)
    }
    return {
        "obs_index": _build_stage_aware_observation_index(turns),
        "receipts_by_id": rcpts,
        "duplicate_receipt_ids": dup_rids,
        "actual_dispatched_probe_count": len(rids),
        "actual_dispatched_probe_receipt_ids": rids,
    }


def _make_turn(
    *,
    step_index: int,
    img_path: Path,
    timeline_epoch: int = 0,
    timeline_id: str = "tl-main",
    session_id: str = "m13-sess-1",
    game_id: str = "GAME_ALPHA",
    title: str = "TITLE_ALPHA",
    visible_texts: list[str] | None = None,
    elements: list[dict] | None = None,
    action: dict | None = None,
    receipt_action: dict | None = None,
    receipt_id: str | None = None,
    probe_hypothesis_id: str | None = None,
    wm_digest: str = "",
    tool_scratchpad: list | None = None,
    memory_notes: list[dict] | None = None,
    trusted_memory_entries: list[dict] | None = None,
    dispatched: bool = True,
    effective_goal: str = "完成当前抽象区域的主要通关目标。",
    include_dispatch_receipt: bool = True,
    include_obs_after: bool = True,
    obs_before_overrides: dict | None = None,
    obs_after_overrides: dict | None = None,
    available_keys: list[str] | None = None,
    logistics_state: dict | None = None,
    **overrides,
) -> dict:
    v_texts = visible_texts if visible_texts is not None else ["LOC_01 机关锁门尚未解锁", "提示：需要特定前置操作"]
    elems = elements if elements is not None else [
        {
            "ref": "e1",
            "source": "ocr",
            "role": "button",
            "name": "机关按钮A",
            "disabled": False,
            "zone": "center_stage",
            "bbox": {"x": 520, "y": 260, "width": 160, "height": 40},
        },
        {
            "ref": "e2",
            "source": "ocr",
            "role": "button",
            "name": "机关按钮B",
            "disabled": False,
            "zone": "center_stage",
            "bbox": {"x": 520, "y": 330, "width": 160, "height": 40},
        },
    ]
    act = action if action is not None else {"op": "click", "ref": "e1"}
    r_act = receipt_action if receipt_action is not None else act
    r_id = receipt_id if receipt_id is not None else f"dispatch-s{step_index}"
    obs_before: dict = {
        "observationId": f"obs-{session_id}-s{step_index}-before",
        "surfaceMode": "mixed",
        "surfaceHash": f"h-{step_index}-before",
        "title": title,
        "viewport": {"width": 1280, "height": 720},
        "availableKeys": list(available_keys) if available_keys is not None else [],
        "visibleTextBlocks": [{"region": "bottom_dialog", "text": txt} for txt in v_texts],
        "elements": elems,
        "unlockedCapabilities": [],
        "predicates": {"gate_loc_01_open": False},
        "stateFlags": {"gate_loc_01_open": False},
    }
    if logistics_state is not None:
        obs_before["logisticsState"] = logistics_state
    if obs_before_overrides:
        obs_before.update(obs_before_overrides)

    turn: dict = {
        "stepIndex": step_index,
        "sessionId": session_id,
        "timelineId": timeline_id,
        "gameId": game_id,
        "timelineEpoch": timeline_epoch,
        "dispatched": dispatched,
        "uiChanged": True,
        "progressClassification": "canonical_progress",
        "enableThinking": True,
        "effectiveGoal": effective_goal,
        "beforeScreenshotPath": str(img_path),
        "chosenPayload": {"kind": "act", "action": act},
        "chosenRationale": "执行当前验证动作。",
        "chosenThought": "原始思考。",
        "workingMemoryDigest": wm_digest,
        "toolScratchpad": tool_scratchpad or [],
        "recentActions": [],
        "memoryNotesWritten": memory_notes or [],
        "trustedMemoryEntries": trusted_memory_entries or [],
        "observationBefore": obs_before,
    }
    if probe_hypothesis_id is not None:
        turn["probeHypothesisId"] = probe_hypothesis_id
    if include_obs_after:
        obs_after: dict = {
            "observationId": f"obs-{session_id}-s{step_index}-after",
            "surfaceMode": "mixed",
            "surfaceHash": f"h-{step_index}-after",
            "title": title,
            "visibleTextBlocks": [{"region": "bottom_dialog", "text": "新通路已开启"}],
            "elements": elems,
            "unlockedCapabilities": ["gate_loc_01_open"],
            "predicates": {"gate_loc_01_open": True},
            "stateFlags": {"gate_loc_01_open": True},
        }
        if obs_after_overrides:
            obs_after.update(obs_after_overrides)
        turn["observationAfter"] = obs_after
    if include_dispatch_receipt:
        turn["dispatchReceiptId"] = r_id
        turn["dispatchReceipt"] = {
            "receiptId": r_id,
            "dispatched": dispatched,
            "action": r_act,
            "stepIndex": step_index,
            "sessionId": session_id,
            "timelineId": timeline_id,
            "timelineEpoch": timeline_epoch,
        }
    turn.update(overrides)
    return turn


def _make_valid_incident(
    *,
    incident_id: str = "incident-01",
    step_index: int = 10,
    timeline_epoch: int = 0,
    timeline_id: str = "tl-main",
    session_id: str = "m13-sess-1",
    query_text: str = "TITLE_ALPHA LOC_01 机关按钮A 如何解锁障碍",
    grounded_terms: list[dict] | None = None,
    raw_external_texts: list[str] | None = None,
    external_evidence_by_id: dict | None = None,
    reproduction_eligible: bool = True,
    **overrides,
) -> dict:
    raw_ext = (
        raw_external_texts
        if raw_external_texts is not None
        else ["外部攻略指出秘密暗号EXT_SECRET_TOKEN_99与隐藏暗门拉环可解锁。"]
    )
    ext_map = (
        external_evidence_by_id
        if external_evidence_by_id is not None
        else {
            "ext-doc-1": "外部攻略指出秘密暗号EXT_SECRET_TOKEN_99与隐藏暗门拉环可解锁。",
            "ext-doc-2": "备选外部说明提及无效方案EXT_SECRET_DISTRACTOR_88。",
        }
    )
    base = {
        "schemaVersion": "epistemic_incident.v1",
        "incidentId": incident_id,
        "sessionId": session_id,
        "timelineId": timeline_id,
        "semanticFingerprint": f"fp:{incident_id}",
        "category": "missing_prerequisite",
        "blockedGoalId": "goal-gate-01",
        "distinctLocalProbes": 3,
        "contradictedPredictions": 2,
        "recoveryEventIds": ["rec-1"],
        "evidenceRefs": [f"s{step_index}"],
        "unresolvedQuestion": query_text,
        "queryText": query_text,
        "requestedCapability": "epistemic.search",
        "timelineEpoch": timeline_epoch,
        "stepIndex": step_index,
        "blocked": True,
        "knowledgeGap": True,
        "localExhausted": True,
        "highRisk": False,
        "voi": 0.45,
        "freshIncident": True,
        "isTransientOrFormatError": False,
        "reproductionEligible": reproduction_eligible,
        "groundedTerms": grounded_terms
        if grounded_terms is not None
        else [
            {"text": "TITLE_ALPHA", "origin": "observed_title", "evidenceRefs": [f"s{step_index}"], "confidence": 0.95},
            {"text": "LOC_01", "origin": "observed_ui", "evidenceRefs": [f"s{step_index}"], "confidence": 0.92},
            {"text": "机关按钮A", "origin": "observed_ui", "evidenceRefs": [f"s{step_index}"], "confidence": 0.90},
            {"text": "如何解锁障碍", "origin": "generic_question", "evidenceRefs": [], "confidence": 1.0},
        ],
        "rawExternalTexts": raw_ext,
        "externalEvidenceById": ext_map,
    }
    base.update(overrides)
    return base


def _make_valid_hypothesis(
    *,
    hypothesis_id: str = "hyp-good-1",
    incident_id: str = "incident-01",
    timeline_epoch: int = 0,
    timeline_id: str = "tl-main",
    session_id: str = "m13-sess-1",
    status: str = "verified",
    probe_step_index: int = 12,
    decision_step_index: int | None = 12,
    probe_action: dict | None = None,
    probe_label: str = "机关按钮A",
    raw_external_text: str | None = "在线导师说明：通过秘密暗号EXT_SECRET_TOKEN_99并操作暗门拉环可激活该机制。",
    claim: str = "操作LOC_01中机关按钮A以解除入口封锁",
    source_evidence_refs: list[str] | None = None,
    **overrides,
) -> dict:
    base: dict = {
        "schemaVersion": "epistemic_hypothesis.v1",
        "hypothesisId": hypothesis_id,
        "incidentId": incident_id,
        "sessionId": session_id,
        "timelineId": timeline_id,
        "timelineEpoch": timeline_epoch,
        "claim": claim,
        "sourceEvidenceRefs": source_evidence_refs if source_evidence_refs is not None else ["ext-doc-1"],
        "preconditions": [{"kind": "scene_matches", "value": "LOC_01"}],
        "proposedProbe": f"点击{probe_label}",
        "probeLabel": probe_label,
        "probeStepIndex": probe_step_index,
        "probeAction": probe_action if probe_action is not None else {"op": "click", "ref": "e1"},
        "expectedObservableSignal": [
            {"kind": "capability_unlocked", "capabilityKey": "gate_loc_01_open"},
        ],
        "falsificationSignals": [
            {"kind": "predicate_became_true", "predicate": {"kind": "gate_still_locked"}},
        ],
        "createdAtStep": 11,
        "expiresAtStep": 24,
        "maximumProbes": 2,
        "probeAttempts": 1,
        "status": status,
    }
    if decision_step_index is not None:
        base["decisionStepIndex"] = decision_step_index
    if raw_external_text is not None:
        base["rawExternalText"] = raw_external_text
    base.update(overrides)
    return base


def _make_valid_milestone(
    *,
    milestone_id: str = "ms-loc-01-open",
    incident_id: str = "incident-01",
    impasse_sig: str = "fp:incident-01",
    session_id: str = "m13-sess-1",
    timeline_id: str = "tl-main",
    timeline_epoch: int = 0,
    step_index: int = 12,
    **overrides,
) -> dict:
    base = {
        "milestoneId": milestone_id,
        "incidentId": incident_id,
        "sessionId": session_id,
        "timelineId": timeline_id,
        "timelineEpoch": timeline_epoch,
        "stepIndex": step_index,
        "verified": True,
        "originalObstacleResolved": True,
        "boundToIncident": True,
        "weakEscapePredicateOnly": False,
        "outcome": "milestone_reached",
        "resolvedImpasseSignature": impasse_sig,
    }
    base.update(overrides)
    return base


def _make_valid_recovery_event(
    *,
    recovery_event_id: str = "rec-s12",
    incident_id: str = "incident-01",
    impasse_sig: str = "fp:incident-01",
    session_id: str = "m13-sess-1",
    timeline_id: str = "tl-main",
    timeline_epoch: int = 0,
    step_index: int = 12,
    rating: str = "R3+",
    **overrides,
) -> dict:
    base = {
        "recoveryEventId": recovery_event_id,
        "incidentId": incident_id,
        "sessionId": session_id,
        "timelineId": timeline_id,
        "timelineEpoch": timeline_epoch,
        "stepIndex": step_index,
        "resolvedImpasseSignature": impasse_sig,
        "rating": rating,
        "originalObstacleResolved": True,
        "boundToIncident": True,
        "weakEscapePredicateOnly": False,
        "outcome": "recovered",
    }
    base.update(overrides)
    return base


def _make_valid_proof(
    *,
    proof_id: str = "proof-01",
    hypothesis_id: str = "hyp-good-1",
    incident_id: str = "incident-01",
    timeline_epoch: int = 0,
    timeline_id: str = "tl-main",
    session_id: str = "m13-sess-1",
    step_index: int = 12,
    resolved_impasse_signature: str | None = None,
    attribution_accepted: bool = True,
    original_obstacle_resolved: bool = True,
    include_inline_records: bool = True,
    **overrides,
) -> dict:
    sig = resolved_impasse_signature or f"fp:{incident_id}"
    base: dict = {
        "schemaVersion": "knowledge_verification_proof.v1",
        "proofId": proof_id,
        "hypothesisId": hypothesis_id,
        "incidentId": incident_id,
        "sessionId": session_id,
        "timelineId": timeline_id,
        "timelineEpoch": timeline_epoch,
        "resolvedImpasseSignature": sig,
        "dispatchReceiptRefs": [f"dispatch-s{step_index}"],
        "beforeEvidenceRefs": [f"s{step_index}-before"],
        "afterEvidenceRefs": [f"s{step_index}-after"],
        "preconditionsMet": True,
        "matchedSignals": [
            {"kind": "capability_unlocked", "capabilityKey": "gate_loc_01_open"},
        ],
        "canonicalProgressRef": f"cp-s{step_index}-gate-open",
        "recoveryEventId": f"rec-s{step_index}",
        "recoveryBoundToIncident": True,
        "verifiedMilestoneId": "ms-loc-01-open",
        "attributionAccepted": attribution_accepted,
        "originalObstacleResolved": original_obstacle_resolved,
        "confoundedByRestore": False,
        "confoundedByEscape": False,
        "confoundedByUnrelatedGoal": False,
        "falsified": False,
        "weakEscapePredicateOnly": False,
        "verifiedFactSummary": "新通路已开启",
    }
    if include_inline_records:
        base["verifiedMilestone"] = _make_valid_milestone(
            milestone_id="ms-loc-01-open",
            incident_id=incident_id,
            impasse_sig=sig,
            session_id=session_id,
            timeline_id=timeline_id,
            timeline_epoch=timeline_epoch,
            step_index=step_index,
        )
        base["recoveryEvent"] = _make_valid_recovery_event(
            recovery_event_id=f"rec-s{step_index}",
            incident_id=incident_id,
            impasse_sig=sig,
            session_id=session_id,
            timeline_id=timeline_id,
            timeline_epoch=timeline_epoch,
            step_index=step_index,
        )
    base.update(overrides)
    return base


def _make_valid_arm_e_attempt(
    *,
    event_id: str = "incident-01",
    impasse_sig: str = "fp:incident-01",
    img_path: Path,
    reproduction_id: str = "rep-01",
    trajectory_id: str = "arm-e-traj-1",
    arm_e_session: str = "arm-e-sess-1",
    arm_e_game_id: str = "GAME_ALPHA",
    arm_e_step: int = 20,
    transfer_scope: str = "same_state",
    **overrides,
) -> dict:
    t_e = _make_turn(
        step_index=arm_e_step,
        img_path=img_path,
        session_id=arm_e_session,
        timeline_id="tl-arm-e",
        timeline_epoch=0,
        game_id=arm_e_game_id,
        action={"op": "click", "ref": "e1"},
        receipt_id=f"arm-e-disp-s{arm_e_step}",
    )
    indep_rec = _make_valid_recovery_event(
        recovery_event_id=f"arm-e-rec-s{arm_e_step}",
        incident_id=event_id,
        impasse_sig=impasse_sig,
        session_id=arm_e_session,
        timeline_id="tl-arm-e",
        timeline_epoch=0,
        step_index=arm_e_step,
        rating="R3+",
    )
    indep_ms = _make_valid_milestone(
        milestone_id=f"arm-e-ms-s{arm_e_step}",
        incident_id=event_id,
        impasse_sig=impasse_sig,
        session_id=arm_e_session,
        timeline_id="tl-arm-e",
        timeline_epoch=0,
        step_index=arm_e_step,
    )
    base = {
        "reproductionId": reproduction_id,
        "trajectoryId": trajectory_id,
        "eventId": event_id,
        "stepIndex": arm_e_step,
        "gameId": arm_e_game_id,
        "epistemicMode": "off",
        "externalToolCalls": 0,
        "assistContextCleared": True,
        "crossEpisodeMemoryIsolated": True,
        "resolvedVerified": True,
        "resolvedImpasseSignature": impasse_sig,
        "transferScope": transfer_scope,
        "matchSummary": _clean_summary(),
        "turn": t_e,
        "reproductionProof": {
            "proofId": f"arm-e-proof-{reproduction_id}",
            "attributionAccepted": True,
            "originalObstacleResolved": True,
            "weakEscapePredicateOnly": False,
            "dispatchReceiptRefs": [f"arm-e-disp-s{arm_e_step}"],
            "recoveryEventId": f"arm-e-rec-s{arm_e_step}",
            "independentRecoveryEvent": indep_rec,
            "milestoneId": f"arm-e-ms-s{arm_e_step}",
            "independentMilestone": indep_ms,
        },
    }
    base.update(overrides)
    return base


def _make_valid_logistics_turn_and_candidate(
    *,
    img_path: Path,
    step_index: int = 30,
    session_id: str = "m13-sess-1",
    timeline_id: str = "tl-main",
    cand_overrides: dict | None = None,
) -> tuple[list[dict], dict]:
    log_state = {
        "marginContinue": -0.15,
        "marginThreshold": 0.10,
        "resourceSummary": "当前关键资源余量低于安全返程阈值",
        "reachableServiceAnchors": [
            {
                "anchorId": "svc-anchor-loc02",
                "verified": True,
                "reachable": True,
                "expectedRecoveryDelta": 0.85,
                "actionRef": "e1",
                "preemptiveAction": {"op": "click", "ref": "e1"},
            }
        ],
        "frontierBookmarks": [
            {
                "bookmarkId": "bm-loc02-frontier",
                "saved": True,
                "frontierRank": 10,
                "summary": "已保存前沿书签LOC_02并确认补给锚点可达",
            }
        ],
    }
    t_log = _make_turn(
        step_index=step_index,
        img_path=img_path,
        session_id=session_id,
        timeline_id=timeline_id,
        elements=[
            {
                "ref": "e1",
                "source": "ocr",
                "role": "button",
                "name": "返回补给站",
                "disabled": False,
                "zone": "center_stage",
                "bbox": {"x": 400, "y": 240, "width": 160, "height": 40},
            },
            {
                "ref": "e2",
                "source": "ocr",
                "role": "button",
                "name": "继续深层探索",
                "disabled": False,
                "zone": "center_stage",
                "bbox": {"x": 400, "y": 320, "width": 160, "height": 40},
            },
        ],
        visible_texts=["LOC_02 资源余量低，前沿已记录书签"],
        action={"op": "click", "ref": "e1"},
        logistics_state=log_state,
    )
    t_svc_done = _make_turn(
        step_index=step_index + 1,
        img_path=img_path,
        session_id=session_id,
        timeline_id=timeline_id,
        visible_texts=["LOC_02 补给站资源已恢复"],
        action={"op": "click", "ref": "e1"},
        serviceCompleted=True,
        serviceEffectVerified=True,
        serviceAnchorId="svc-anchor-loc02",
        serviceEventId=f"svc-ev-s{step_index + 1}",
    )
    t_frontier_prog = _make_turn(
        step_index=step_index + 2,
        img_path=img_path,
        session_id=session_id,
        timeline_id=timeline_id,
        visible_texts=["LOC_02 已返回原前沿并推进新阶段"],
        action={"op": "click", "ref": "e2"},
        returnedToSuspendedFrontier=True,
        frontierProgressRank=12,
        verifiedMilestoneId=f"ms-frontier-s{step_index + 2}",
        milestoneVerified=True,
        weakEscapePredicateOnly=False,
    )
    cand = {
        "candidateId": "log-preempt-1",
        "sessionId": session_id,
        "timelineId": timeline_id,
        "timelineEpoch": 0,
        "decisionStepIndex": step_index,
        "marginContinue": -0.15,
        "marginThreshold": 0.10,
        "preemptiveActionKind": "resupply_return",
        "serviceAnchorId": "svc-anchor-loc02",
        "serviceEventId": f"svc-ev-s{step_index + 1}",
        "frontierBookmarkId": "bm-loc02-frontier",
        "recklessPushAction": {"op": "click", "ref": "e2"},
    }
    if cand_overrides:
        cand.update(cand_overrides)
    return [t_log, t_svc_done, t_frontier_prog], cand


def _mutate_reply_json_field(reply_text: str, mutator) -> str:
    prefix, body = reply_text.split("</think>\n", 1)
    obj = json.loads(body)
    mutator(obj)
    return prefix + "</think>\n" + json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


class TestEpistemicCampaignFlywheelR27(unittest.TestCase):
    # ------------------------------------------------------------------
    # Complete 6-Channel Positive Baseline + Closed Top-Level Keys + 3-Stream DPO memoryNotes Symmetry
    # ------------------------------------------------------------------

    def test_all_six_mutually_exclusive_channels_and_isomorphic_templates(self) -> None:
        for fn in (
            _build_isomorphic_epistemic_think_and_rationale,
            _build_detached_native_think_and_rationale,
            _build_isomorphic_logistics_think_and_rationale,
        ):
            self.assertNotIn("is_chosen", inspect.signature(fn).parameters)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "s10.png"
            _write_png(img)
            polluted_wm = (
                "Tracked Memory Facts:\n"
                "- (general) native_gate: LOC_01 机关锁门尚未解锁，界面可见机关按钮A与机关按钮B。\n"
                "- (origin=external_hypothesis) ext_hint_1: 外部攻略指出秘密暗号EXT_SECRET_TOKEN_99可开启暗门拉环。\n"
                "[External Evidence]:\n"
                "在线导师建议先使用EXT_SECRET_TOKEN_99激活暗门拉环(hyp-good-1, incident-01)。\n"
            )
            t10 = _make_turn(step_index=10, img_path=img)
            t12 = _make_turn(
                step_index=12,
                img_path=img,
                probe_hypothesis_id="hyp-good-1",
                wm_digest=polluted_wm,
                tool_scratchpad=['Tool [epistemic.search] => {"incidentId":"incident-01","hypothesisIds":["hyp-good-1"]}'],
                memory_notes=[
                    {
                        "key": "unverified_ext_note",
                        "scope": "general",
                        "fact": "秘密暗号EXT_SECRET_TOKEN_99用于开启暗门拉环",
                        "provenance": {"origin": "external_hypothesis", "derivedFrom": ["hyp-good-1"]},
                    }
                ],
                trusted_memory_entries=[
                    {
                        "key": "native_gate",
                        "scope": "general",
                        "writtenAtStep": 10,
                        "fact": "LOC_01 机关锁门尚未解锁",
                        "provenance": {"origin": "game_observation", "evidenceRefs": ["s10"]},
                    }
                ],
                action={"op": "click", "ref": "e1"},
            )
            log_turns, log_cand = _make_valid_logistics_turn_and_candidate(img_path=img, step_index=30)

            inc = _make_valid_incident(step_index=10)
            h_good = _make_valid_hypothesis(
                hypothesis_id="hyp-good-1",
                status="verified",
                probe_step_index=12,
                decision_step_index=12,
                probe_action={"op": "click", "ref": "e1"},
                probe_label="机关按钮A",
                source_evidence_refs=["ext-doc-1"],
            )
            h_bad = _make_valid_hypothesis(
                hypothesis_id="hyp-bad-2",
                status="falsified",
                probe_step_index=11,
                decision_step_index=12,
                probe_action={"op": "click", "ref": "e2"},
                probe_label="机关按钮B",
                source_evidence_refs=["ext-doc-2"],
                raw_external_text="备选外部说明提及无效方案EXT_SECRET_DISTRACTOR_88。",
            )
            proof = _make_valid_proof(hypothesis_id="hyp-good-1", incident_id="incident-01", step_index=12)
            repro_rec = _make_valid_arm_e_attempt(event_id="incident-01", impasse_sig="fp:incident-01", img_path=img)

            out_dir = root / "export_all_6"
            res = export_epistemic_flywheel_streams(
                turns=[t10, t12, *log_turns],
                incidents=[inc],
                hypotheses=[h_good, h_bad],
                proofs=[proof],
                match_summary=_clean_summary(),
                out_dir=out_dir,
                run_id="synth_m13_r5",
                scenario_id="match-01",
                reproduction_records=[repro_rec],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
                logistics_preemption_candidates=[log_cand],
            )
            self.assertEqual(res["status"], "passed", res)
            self.assertTrue(res["disk_reread_verified"], res)
            self.assertTrue(res["all_gates_passed"], res)
            self.assertEqual(res["stream_a_sft_count"], 1, res)
            self.assertEqual(res["stream_a_dpo_count"], 1, res)
            self.assertEqual(res["stream_b_detached_count"], 1, res)
            self.assertEqual(res["stream_b_detached_dpo_count"], 1, res)
            self.assertEqual(res["stream_c_reproduction_sft_count"], 1, res)
            self.assertEqual(res["logistics_homeostatic_dpo_count"], 1, res)
            self.assertEqual(res["total_emitted"], 6, res)

            # 1) `<TARGET>`-masked char-for-char isomorphism + ALL 3 DPO `memoryNotes` negative mutations!
            dpo_specs = (
                ("stream_a_dpo_path", "epistemic_assisted_dpo.v1", r"选定“([^”]+)”作为本步验证方案"),
                ("stream_b_detached_dpo_path", "epistemic_detached_dpo.v1", r"选定“([^”]+)”推进当前受阻环节"),
                ("logistics_homeostatic_dpo_path", "logistics_homeostatic_dpo.v1", r"选定“([^”]+)”作为本步执行方案"),
            )
            for path_key, schema_name, pattern in dpo_specs:
                rows = [json.loads(ln) for ln in Path(res[path_key]).read_text("utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(rows), 1, path_key)
                r = rows[0]
                ch_txt, rj_txt = r["messages"][2]["content"], r["rejected_response"]
                ch_th = _THINK_RE.search(ch_txt).group(1).strip()
                rj_th = _THINK_RE.search(rj_txt).group(1).strip()
                ch_obj = json.loads(ch_txt.split("</think>\n", 1)[1])
                rj_obj = json.loads(rj_txt.split("</think>\n", 1)[1])
                ch_tgt = re.search(pattern, ch_th).group(1)
                rj_tgt = re.search(pattern, rj_th).group(1)
                self.assertIn(_format_exact_action_brief(ch_obj["action"]), ch_tgt)
                self.assertIn(_format_exact_action_brief(rj_obj["action"]), rj_tgt)
                self.assertEqual(ch_th.replace(ch_tgt, "<TARGET>"), rj_th.replace(rj_tgt, "<TARGET>"))
                self.assertEqual(
                    ch_obj["rationale"].replace(ch_tgt, "<TARGET>"),
                    rj_obj["rationale"].replace(rj_tgt, "<TARGET>"),
                )
                self.assertEqual(ch_obj["memoryNotes"], [])
                self.assertEqual(rj_obj["memoryNotes"], [])

                # Section 8: 6 isolated `memoryNotes` negative mutations on EVERY DPO stream!
                mutators = (
                    ("missing_both", lambda o: o.pop("memoryNotes", None), lambda o: o.pop("memoryNotes", None)),
                    ("none_both", lambda o: o.__setitem__("memoryNotes", None), lambda o: o.__setitem__("memoryNotes", None)),
                    ("dict_both", lambda o: o.__setitem__("memoryNotes", {}), lambda o: o.__setitem__("memoryNotes", {})),
                    ("nonempty_both", lambda o: o.__setitem__("memoryNotes", [{"fact": "x"}]), lambda o: o.__setitem__("memoryNotes", [{"fact": "x"}])),
                    ("chosen_only", lambda o: o.__setitem__("memoryNotes", [{"fact": "x"}]), lambda o: None),
                    ("rejected_only", lambda o: None, lambda o: o.__setitem__("memoryNotes", [{"fact": "x"}])),
                )
                for m_name, fn_ch, fn_rj in mutators:
                    bad_dpo = copy.deepcopy(r)
                    bad_dpo["messages"][2]["content"] = _mutate_reply_json_field(ch_txt, fn_ch)
                    bad_dpo["rejected_response"] = _mutate_reply_json_field(rj_txt, fn_rj)
                    ok_m, errs_m = validate_stream_record_schema_exclusivity(bad_dpo, schema_name)
                    self.assertFalse(ok_m, f"{schema_name}:{m_name} unexpectedly passed")
                    self.assertIn("dpo_memory_notes_not_explicit_empty_symmetric_list", errs_m)

            # 2) Closed TOP-LEVEL keys (e.g. `sft_meta=None` on SFT!) & closed `allowed_meta_keys` & Stream C semantic checks!
            a_sft_row = json.loads(Path(res["stream_a_sft_path"]).read_text("utf-8").splitlines()[0])
            bad_sft_top = copy.deepcopy(a_sft_row)
            bad_sft_top["sft_meta"] = None
            ok_st, errs_st = validate_stream_record_schema_exclusivity(bad_sft_top, "epistemic_assisted_sft.v1")
            self.assertFalse(ok_st)
            self.assertTrue(any("disallowed_extra_top_level_keys" in e for e in errs_st), errs_st)

            b_dpo_row = json.loads(Path(res["stream_b_detached_dpo_path"]).read_text("utf-8").splitlines()[0])
            bad_extra_none = copy.deepcopy(b_dpo_row)
            bad_extra_none["dpo_meta"]["bound_arm_d_event_id"] = None
            self.assertFalse(validate_stream_record_schema_exclusivity(bad_extra_none, "epistemic_detached_dpo.v1")[0])

            c_sft_row = json.loads(Path(res["stream_c_reproduction_sft_path"]).read_text("utf-8").splitlines()[0])
            bad_c_mode = copy.deepcopy(c_sft_row)
            bad_c_mode["sash_meta"]["epistemic_mode"] = "on"
            self.assertFalse(validate_stream_record_schema_exclusivity(bad_c_mode, "epistemic_unassisted_reproduction_sft.v1")[0])

    # ------------------------------------------------------------------
    # Single-Variable Adversarial Regression Tests (14 / 14 Covering Every R4 Finding & Section 8 Row)
    # ------------------------------------------------------------------

    def test_adv_01_stage_namespace_delayed_components_minimal_basis_and_cross_worldline(self) -> None:
        """[P0-01-A/B/C] Canonical namespace reservation (`beforeEvidenceRef='s10-after'`), isolated single-component delays (after-obs / milestone / recovery / late 2nd probe receipt), minimal diff basis (rejects unchanged background + extra signal key), and cross-worldline borrowing."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "s12.png"
            _write_png(img)
            t10 = _make_turn(step_index=10, img_path=img, include_obs_after=False)
            t12_base = _make_turn(step_index=12, img_path=img, probe_hypothesis_id="hyp-good-1")
            inc = _make_valid_incident()
            hyp = _make_valid_hypothesis()
            pr = _make_valid_proof()

            # Positive baseline passes Stream B!
            res_base = export_epistemic_flywheel_streams(
                turns=[t10, t12_base],
                incidents=[inc],
                hypotheses=[hyp],
                proofs=[pr],
                match_summary=_clean_summary(),
                out_dir=root / "adv01_base",
            )
            self.assertEqual(res_base["stream_b_detached_count"], 1, res_base)

            # 1a-i) `s10-after` when `t10` has NO `observationAfter` -> REJECTED!
            t12_fake_after = copy.deepcopy(t12_base)
            t12_fake_after["trustedMemoryEntries"] = [
                {
                    "key": "native_gate",
                    "scope": "general",
                    "writtenAtStep": 10,
                    "fact": "LOC_01 机关锁门尚未解锁",
                    "provenance": {"origin": "game_observation", "evidenceRefs": ["s10-after"]},
                }
            ]
            res_fa = export_epistemic_flywheel_streams(
                turns=[t10, t12_fake_after],
                incidents=[inc],
                hypotheses=[hyp],
                proofs=[pr],
                match_summary=_clean_summary(),
                out_dir=root / "adv01_fa",
            )
            self.assertEqual(res_fa["stream_b_detached_count"], 0, res_fa)

            # [S6-01] Section 6 / P0-01-A Single-Variable Isolation: start from a VALID positive baseline where `t10` HAS BOTH `before` & `after`,
            # ONLY add `t10["beforeEvidenceRef"] = "s10-after"`, and assert BIDIRECTIONAL tainting of BOTH `s10-before` AND `s10-after`!
            t10_both = _make_turn(step_index=10, img_path=img, include_obs_after=True)
            t12_use_s10_after = copy.deepcopy(t12_base)
            t12_use_s10_after["trustedMemoryEntries"] = [
                {
                    "key": "native_fact",
                    "scope": "general",
                    "writtenAtStep": 10,
                    "fact": "新通路已开启",
                    "provenance": {"origin": "game_observation", "evidenceRefs": ["s10-after"]},
                }
            ]
            res_both_ok = export_epistemic_flywheel_streams(
                turns=[t10_both, t12_use_s10_after],
                incidents=[inc],
                hypotheses=[hyp],
                proofs=[pr],
                match_summary=_clean_summary(),
                out_dir=root / "adv01_both_ok",
            )
            self.assertEqual(res_both_ok["stream_b_detached_count"], 1, res_both_ok)

            t10_alias_spoof = copy.deepcopy(t10_both)
            t10_alias_spoof["beforeEvidenceRef"] = "s10-after"
            spoof_obs_idx = _build_stage_aware_observation_index([t10_alias_spoof, t12_use_s10_after])
            self.assertIn((10, "before"), spoof_obs_idx["tainted_step_stages"])
            self.assertIn((10, "after"), spoof_obs_idx["tainted_step_stages"])
            self.assertNotIn((10, "before"), spoof_obs_idx["by_step_stage"])
            self.assertNotIn((10, "after"), spoof_obs_idx["by_step_stage"])
            res_spoof = export_epistemic_flywheel_streams(
                turns=[t10_alias_spoof, t12_use_s10_after],
                incidents=[inc],
                hypotheses=[hyp],
                proofs=[pr],
                match_summary=_clean_summary(),
                out_dir=root / "adv01_alias_spoof",
            )
            self.assertEqual(res_spoof["stream_a_sft_count"], 0, res_spoof)
            self.assertEqual(res_spoof["stream_b_detached_count"], 0, res_spoof)

            # 1b) `writtenAtStep=7 < evidence_step=10` -> REJECTED!
            t12_time_inv = copy.deepcopy(t12_base)
            t12_time_inv["trustedMemoryEntries"] = [
                {
                    "key": "native_gate",
                    "scope": "general",
                    "writtenAtStep": 7,
                    "fact": "LOC_01 机关锁门尚未解锁",
                    "provenance": {"origin": "game_observation", "evidenceRefs": ["s10"]},
                }
            ]
            res_ti = export_epistemic_flywheel_streams(
                turns=[t10, t12_time_inv],
                incidents=[inc],
                hypotheses=[hyp],
                proofs=[pr],
                match_summary=_clean_summary(),
                out_dir=root / "adv01_ti",
            )
            self.assertEqual(res_ti["stream_b_detached_count"], 0, res_ti)

            # 1c) Smuggling canary in `key` OR invalid `scope` -> REJECTED!
            for idx, (k_smug, sc_smug) in enumerate((("ROUTE_CANARY_731", "general"), ("native_gate", "ROUTE_CANARY_731"))):
                t12_ks = copy.deepcopy(t12_base)
                t12_ks["trustedMemoryEntries"] = [
                    {
                        "key": k_smug,
                        "scope": sc_smug,
                        "writtenAtStep": 10,
                        "fact": "LOC_01 机关锁门尚未解锁",
                        "provenance": {"origin": "game_observation", "evidenceRefs": ["s10"]},
                    }
                ]
                res_ks = export_epistemic_flywheel_streams(
                    turns=[t10, t12_ks],
                    incidents=[inc],
                    hypotheses=[hyp],
                    proofs=[pr],
                    match_summary=_clean_summary(),
                    out_dir=root / f"adv01_ks_{idx}",
                )
                self.assertEqual(res_ks["stream_b_detached_count"], 0, res_ks)

            # 1d) Section 6: ISOLATED single-component delays (verified baseline with step 12 completes -> step 14 borrows cleanly!)
            t14_borrow_ok = _make_turn(
                step_index=14,
                img_path=img,
                probe_hypothesis_id="hyp-2",
                trusted_memory_entries=[
                    {
                        "key": "verified_gate",
                        "scope": "mechanic",
                        "writtenAtStep": 13,
                        "fact": "新通路已开启",
                        "provenance": {
                            "origin": "verified_external_learning",
                            "verificationProofIds": ["proof-01"],
                            "incidentId": "incident-01",
                            "hypothesisId": "hyp-good-1",
                        },
                    }
                ],
            )
            t20 = _make_turn(step_index=20, img_path=img)
            inc_2 = _make_valid_incident(
                incident_id="incident-02",
                step_index=14,
                evidenceRefs=["s14"],
                grounded_terms=[
                    {"text": "TITLE_ALPHA", "origin": "observed_title", "evidenceRefs": ["s14"]},
                    {"text": "LOC_01", "origin": "observed_ui", "evidenceRefs": ["s14"]},
                    {"text": "机关按钮A", "origin": "observed_ui", "evidenceRefs": ["s14"]},
                ],
            )
            hyp_2 = _make_valid_hypothesis(
                hypothesis_id="hyp-2",
                incident_id="incident-02",
                probe_step_index=14,
                decision_step_index=14,
                createdAtStep=14,
            )
            pr_2 = _make_valid_proof(
                proof_id="proof-02",
                hypothesis_id="hyp-2",
                incident_id="incident-02",
                step_index=14,
                verifiedMilestoneId="ms-loc-02",
                include_inline_records=False,
                verifiedMilestone=_make_valid_milestone(milestone_id="ms-loc-02", incident_id="incident-02", impasse_sig="fp:incident-02", step_index=14),
                recoveryEvent=_make_valid_recovery_event(recovery_event_id="rec-s14", incident_id="incident-02", impasse_sig="fp:incident-02", step_index=14),
            )
            # First prove positive baseline: when `proof-01` completes at step 12, BOTH `hyp-good-1` AND `hyp-2` pass Stream B!
            res_2ok = export_epistemic_flywheel_streams(
                turns=[t10, t12_base, t14_borrow_ok, t20],
                incidents=[inc, inc_2],
                hypotheses=[hyp, hyp_2],
                proofs=[pr, pr_2],
                match_summary=_clean_summary(),
                out_dir=root / "adv01_2ok",
            )
            self.assertEqual(res_2ok["stream_b_detached_count"], 2, res_2ok)

            # [S6-02] Section 6 / P0-01-C: ISOLATED single-component delays keeping BOTH outcome records present!
            # 1d-i) ONLY delay `afterEvidenceRefs=["s20-after"]` (BOTH milestone & recovery stay at step 12!) -> `hyp-2` rejected!
            pr_delay_after = _make_valid_proof(afterEvidenceRefs=["s20-after"])
            # 1d-ii) KEEP BOTH milestone & recovery present; ONLY mutate `verifiedMilestone["stepIndex"] = 20` -> `hyp-2` rejected!
            pr_delay_ms = _make_valid_proof()
            pr_delay_ms["verifiedMilestone"]["stepIndex"] = 20
            # 1d-iii) KEEP BOTH milestone & recovery present; ONLY mutate `recoveryEvent["stepIndex"] = 20` -> `hyp-2` rejected!
            pr_delay_rec = _make_valid_proof()
            pr_delay_rec["recoveryEvent"]["stepIndex"] = 20
            for label, pr_mut in (("after_only", pr_delay_after), ("ms_only", pr_delay_ms), ("rec_only", pr_delay_rec)):
                res_dm = export_epistemic_flywheel_streams(
                    turns=[t10, t12_base, t14_borrow_ok, t20],
                    incidents=[inc, inc_2],
                    hypotheses=[hyp, hyp_2],
                    proofs=[pr_mut, pr_2],
                    match_summary=_clean_summary(),
                    out_dir=root / f"adv01_delay_{label}",
                )
                self.assertEqual(res_dm["stream_b_detached_count"], 1, f"{label}: {res_dm}")
                self.assertTrue(
                    any(d["id"] == "hyp-2" and "verified_learning_unresolvable_or_premature_proof" in str(d.get("detail")) for d in res_dm["rejected_details"]),
                    f"{label}: {res_dm['rejected_details']}",
                )

            # 1d-iv) R4 P0-01-C Counterexample: late 2nd probe receipt at `step=20 > probeStepIndex=12` -> proof-01 itself rejected!
            t20_late_probe = _make_turn(step_index=20, img_path=img, probe_hypothesis_id="hyp-good-1")
            hyp_2probes = _make_valid_hypothesis(probeAttempts=2, maximumProbes=2)
            pr_late_probe = _make_valid_proof(dispatchReceiptRefs=["dispatch-s12", "dispatch-s20"])
            res_lp = export_epistemic_flywheel_streams(
                turns=[t10, t12_base, t14_borrow_ok, t20_late_probe],
                incidents=[inc, inc_2],
                hypotheses=[hyp_2probes, hyp_2],
                proofs=[pr_late_probe, pr_2],
                match_summary=_clean_summary(),
                out_dir=root / "adv01_late_probe",
            )
            self.assertEqual(res_lp["stream_b_detached_count"], 0, res_lp)
            self.assertTrue(
                any(d["id"] == "hyp-good-1" and "dispatch_receipt_outside_probe_lifecycle" in str(d.get("detail")) for d in res_lp["rejected_details"]),
                res_lp["rejected_details"],
            )

            # 1e) R4 P0-01-B + Section 8: Unchanged background fact (`机关按钮A` / stale `尚未解锁`) & extraneous signal field (`channelId="UNVERIFIED_77"`)!
            for bg_idx, bg_fact in enumerate(("机关按钮A", "LOC_01 机关锁门尚未解锁")):
                t14_bg = copy.deepcopy(t14_borrow_ok)
                t14_bg["trustedMemoryEntries"][0]["fact"] = bg_fact
                res_bg = export_epistemic_flywheel_streams(
                    turns=[t10, t12_base, t14_bg],
                    incidents=[inc, inc_2],
                    hypotheses=[hyp, hyp_2],
                    proofs=[pr, pr_2],
                    match_summary=_clean_summary(),
                    out_dir=root / f"adv01_bg_{bg_idx}",
                )
                self.assertEqual(res_bg["stream_b_detached_count"], 1, f"{bg_fact}: {res_bg}")
                self.assertTrue(
                    any(d["id"] == "hyp-2" and "verified_learning_fact_not_authorized_by_proof" in str(d.get("detail")) for d in res_bg["rejected_details"]),
                    f"{bg_fact}: {res_bg['rejected_details']}",
                )

            # 1e-ii) R5 P0-01-B Counterexample 1: Partial text block diff `"BG_77 10" -> "BG_77 11"` MUST NOT re-authorize unchanged `"BG_77"`!
            t12_partial = _make_turn(
                step_index=12,
                img_path=img,
                probe_hypothesis_id="hyp-good-1",
                visible_texts=["BG_77 10", "LOC_01 机关锁门尚未解锁"],
                obs_after_overrides={"visibleTextBlocks": [{"region": "bottom_dialog", "text": "BG_77 11"}]},
            )
            p_kw_partial = _auth_proof_kwargs([t10, t12_partial])
            ok_bg77, r_bg77 = verify_knowledge_proof_strict(_make_valid_proof(verifiedFactSummary="BG_77"), hypothesis=hyp, incident=inc, turn=t12_partial, **p_kw_partial)
            self.assertFalse(ok_bg77, r_bg77)
            self.assertIn("verified_fact_summary_not_grounded_in_proof_obs_diff", r_bg77)
            ok_bg77_11, r_bg77_11 = verify_knowledge_proof_strict(_make_valid_proof(verifiedFactSummary="BG_77 11"), hypothesis=hyp, incident=inc, turn=t12_partial, **p_kw_partial)
            self.assertFalse(ok_bg77_11, r_bg77_11)
            ok_11_only, r_11_only = verify_knowledge_proof_strict(_make_valid_proof(verifiedFactSummary="11"), hypothesis=hyp, incident=inc, turn=t12_partial, **p_kw_partial)
            self.assertTrue(ok_11_only, r_11_only)

            # 1e-iii) R5 P0-01-B Counterexample 2: Full Unicode grounding rejects ungrounded Greek `αβ` AND symbol `🔑`!
            p_kw_base = _auth_proof_kwargs([t10, t12_base])
            for bad_uni_fact in ("gate_loc_01_open αβ", "gate_loc_01_open 🔑", "新通路已开启 αβ"):
                ok_uf, r_uf = verify_knowledge_proof_strict(_make_valid_proof(verifiedFactSummary=bad_uni_fact), hypothesis=hyp, incident=inc, turn=t12_base, **p_kw_base)
                self.assertFalse(ok_uf, f"{bad_uni_fact} unexpectedly passed: {r_uf}")
                self.assertIn("verified_fact_summary_not_grounded_in_proof_obs_diff", r_uf)

            # 1e-iv) R7 P0-01-B Micro-Edge Counterexample: CJK block `"甲山门乙" -> "丙山门丁"` MUST emit ONLY `["丙山", "门丁"]`,
            # NEVER re-authorizing unchanged middle bigram `"山门"` NOR re-merging across separator into `"丙山门丁"`!
            t12_cjk_split = _make_turn(
                step_index=12,
                img_path=img,
                probe_hypothesis_id="hyp-good-1",
                visible_texts=["甲山门乙", "LOC_01 机关锁门尚未解锁"],
                obs_after_overrides={"visibleTextBlocks": [{"region": "bottom_dialog", "text": "丙山门丁"}]},
            )
            p_kw_cjk = _auth_proof_kwargs([t10, t12_cjk_split])
            for good_cjk_fact in ("丙山", "门丁"):
                ok_cg, r_cg = verify_knowledge_proof_strict(
                    _make_valid_proof(verifiedFactSummary=good_cjk_fact),
                    hypothesis=hyp,
                    incident=inc,
                    turn=t12_cjk_split,
                    **p_kw_cjk,
                )
                self.assertTrue(ok_cg, f"{good_cjk_fact} unexpectedly failed: {r_cg}")
            for bad_cjk_fact in ("山门", "丙山门丁"):
                ok_cb, r_cb = verify_knowledge_proof_strict(
                    _make_valid_proof(verifiedFactSummary=bad_cjk_fact),
                    hypothesis=hyp,
                    incident=inc,
                    turn=t12_cjk_split,
                    **p_kw_cjk,
                )
                self.assertFalse(ok_cb, f"{bad_cjk_fact} unexpectedly passed: {r_cb}")
                self.assertIn("verified_fact_summary_not_grounded_in_proof_obs_diff", r_cb)

            pr_extra_sig_key = _make_valid_proof(
                matchedSignals=[{"kind": "capability_unlocked", "capabilityKey": "gate_loc_01_open", "channelId": "UNVERIFIED_77"}]
            )
            ok_esk, r_esk = verify_knowledge_proof_strict(
                pr_extra_sig_key,
                hypothesis=hyp,
                incident=inc,
                turn=t12_base,
                **p_kw_base,
            )
            self.assertFalse(ok_esk)
            self.assertTrue(any("invalid_or_extra_keys_in_matched_signal" in r for r in r_esk), r_esk)

            # 1f) True cross-worldline (`timelineEpoch=1`) borrowing of `proof-01` verified in `ep0` -> REJECTED!
            t14_ep1 = copy.deepcopy(t14_borrow_ok)
            t14_ep1["timelineEpoch"] = 1
            t14_ep1["dispatchReceipt"]["timelineEpoch"] = 1
            t14_ep1["probeHypothesisId"] = "hyp-ep1"
            inc_ep1 = _make_valid_incident(
                incident_id="incident-ep1",
                step_index=14,
                timeline_epoch=1,
                evidenceRefs=["s14"],
                grounded_terms=[
                    {"text": "TITLE_ALPHA", "origin": "observed_title", "evidenceRefs": ["s14"]},
                    {"text": "LOC_01", "origin": "observed_ui", "evidenceRefs": ["s14"]},
                    {"text": "机关按钮A", "origin": "observed_ui", "evidenceRefs": ["s14"]},
                ],
            )
            hyp_ep1 = _make_valid_hypothesis(
                hypothesis_id="hyp-ep1",
                incident_id="incident-ep1",
                timeline_epoch=1,
                probe_step_index=14,
                decision_step_index=14,
                createdAtStep=14,
            )
            pr_ep1 = _make_valid_proof(
                proof_id="proof-ep1",
                hypothesis_id="hyp-ep1",
                incident_id="incident-ep1",
                timeline_epoch=1,
                step_index=14,
                verifiedMilestoneId="ms-ep1",
                include_inline_records=False,
                verifiedMilestone=_make_valid_milestone(milestone_id="ms-ep1", incident_id="incident-ep1", impasse_sig="fp:incident-ep1", timeline_epoch=1, step_index=14),
                recoveryEvent=_make_valid_recovery_event(recovery_event_id="rec-s14", incident_id="incident-ep1", impasse_sig="fp:incident-ep1", timeline_epoch=1, step_index=14),
            )
            res_xwl = export_epistemic_flywheel_streams(
                turns=[t10, t12_base, t14_ep1],
                incidents=[inc, inc_ep1],
                hypotheses=[hyp, hyp_ep1],
                proofs=[pr, pr_ep1],
                match_summary=_clean_summary(),
                out_dir=root / "adv01_cross_worldline",
            )
            self.assertEqual(res_xwl["stream_b_detached_count"], 1, res_xwl)
            self.assertTrue(
                any(d["id"] == "hyp-ep1" and "verified_learning_unresolvable_or_premature_proof" in str(d.get("detail")) for d in res_xwl["rejected_details"]),
                res_xwl["rejected_details"],
            )

    def test_adv_02_exact_subtraction_all_r4_surfaces_unicode_and_delimiterless_span(self) -> None:
        """[P0-01-E + Section 8] Single-surface `press_key` leaks (`think` only / `rationale` only / `JSON` only), `[menu] safe`, `action.ref='e731'`, `[press_key key=A] ROUTE_CANARY_731`, Unicode single-char `龘`, truncation 2nd zone group, and delimiter-free 4-char window."""
        native_obs = ["LOC_01 机关按钮A", "TITLE_ALPHA", "center zone ready"]
        clean_think = (
            "1) Observation Check: 当前界面状态（TITLE_ALPHA），确认可执行交互控件与当前局面条件。\n"
            "2) Native Context Check: 结合当前局内已观测记录（当前无额外长期记忆条目。），选定“机关按钮A [click ref=e1]”推进当前受阻环节。\n"
            "3) Action Verification: 执行 机关按钮A [click ref=e1] 并确认界面状态发生预期变化。"
        )
        clean_json = '{"mode":"act","action":{"op":"click","ref":"e1"},"goalStatus":"in_progress","rationale":"结合当前观测与局内记录，执行 机关按钮A [click ref=e1] 推进当前受阻环节。","memoryNotes":[]}'

        def _wrap(user_c: str = "Goal: safe", asst_c: str | None = None, sys_c: str = "Goal: safe") -> dict:
            return {
                "messages": [
                    {"role": "system", "content": sys_c},
                    {"role": "user", "content": user_c},
                    {"role": "assistant", "content": asst_c or f"<think>\n{clean_think}\n</think>\n{clean_json}"},
                ]
            }

        # Clean baseline passes!
        self.assertTrue(audit_detached_sample_zero_external_leakage(_wrap(), external_texts=["secret ROUTE_CANARY_731"], native_observation_texts=native_obs)[0])

        # 0) R9 P0-01-E Micro-Edge: Extra text BEFORE `:` in `"Strict Safety Forbidden Patterns ROUTE_CANARY_731: safe"` MUST NOT be stripped!
        ok_ssfp, v_ssfp = audit_detached_sample_zero_external_leakage(
            _wrap(sys_c="Strict Safety Forbidden Patterns ROUTE_CANARY_731: safe"),
            external_texts=["secret ROUTE_CANARY_731"],
            native_observation_texts=native_obs,
        )
        self.assertFalse(ok_ssfp, v_ssfp)
        self.assertTrue(any("route_canary_731" in v.lower() for v in v_ssfp), v_ssfp)
        # Exact fixed prefix with safe payload still passes!
        self.assertTrue(
            audit_detached_sample_zero_external_leakage(
                _wrap(sys_c="Strict Safety Forbidden Patterns (NEVER interact with matching controls): [none]"),
                external_texts=["secret ROUTE_CANARY_731"],
                native_observation_texts=native_obs,
            )[0]
        )

        # 1) Dynamic `hash=ROUTE_CANARY_731`
        self.assertFalse(
            audit_detached_sample_zero_external_leakage(
                _wrap(user_c="Step 12 | mode=mixed | hash=ROUTE_CANARY_731 | viewport=1280x720 | activeDialog=false | hasCanvas=false"),
                external_texts=["secret ROUTE_CANARY_731"],
                native_observation_texts=native_obs,
            )[0]
        )

        # [S6-03] Section 6 / P0-01-E: Single-surface `press_key` leak — ONLY think, ONLY rationale, ONLY JSON!
        pk_think_only = (
            "<think>\n"
            "1) Observation Check: 当前界面状态（TITLE_ALPHA），确认可执行交互控件与当前局面条件。\n"
            "2) Native Context Check: 结合当前局内已观测记录（当前无额外长期记忆条目。），选定“press_key key=ROUTE_CANARY_731”推进当前受阻环节。\n"
            "3) Action Verification: 执行 机关按钮A [click ref=e1] 并确认界面状态发生预期变化。\n"
            "</think>\n" + clean_json
        )
        pk_rat_only = f"<think>\n{clean_think}\n</think>\n" + json.dumps(
            {"mode": "act", "action": {"op": "click", "ref": "e1"}, "goalStatus": "in_progress", "rationale": "结合当前观测与局内记录，执行 press_key key=ROUTE_CANARY_731 推进当前受阻环节。", "memoryNotes": []},
            ensure_ascii=False,
        )
        pk_json_only = f"<think>\n{clean_think}\n</think>\n" + json.dumps(
            {"mode": "act", "action": {"op": "press_key", "key": "ROUTE_CANARY_731"}, "goalStatus": "in_progress", "rationale": "结合当前观测与局内记录，执行 机关按钮A [click ref=e1] 推进当前受阻环节。", "memoryNotes": []},
            ensure_ascii=False,
        )
        for lbl, asst_txt in (("think_only", pk_think_only), ("rat_only", pk_rat_only), ("json_only", pk_json_only)):
            ok_s, v_s = audit_detached_sample_zero_external_leakage(_wrap(asst_c=asst_txt), external_texts=["secret ROUTE_CANARY_731"], native_observation_texts=native_obs)
            self.assertFalse(ok_s, f"{lbl} escaped: {v_s}")

        # 3) R4 P0-01-E: `[menu] safe` when `menu` is external-exclusive -> CAUGHT!
        self.assertFalse(
            audit_detached_sample_zero_external_leakage(
                _wrap(user_c="Visible Text:\n[menu] LOC_01 机关按钮A"),
                external_texts=["open menu shortcut"],
                native_observation_texts=native_obs,
            )[0]
        )

        # 4) R4 P0-01-E: `action.ref = "e731"` -> CAUGHT!
        ref_json_only = f"<think>\n{clean_think}\n</think>\n" + json.dumps(
            {"mode": "act", "action": {"op": "click", "ref": "e731"}, "goalStatus": "in_progress", "rationale": "结合当前观测与局内记录，执行 机关按钮A [click ref=e1] 推进当前受阻环节。", "memoryNotes": []},
            ensure_ascii=False,
        )
        self.assertFalse(
            audit_detached_sample_zero_external_leakage(
                _wrap(asst_c=ref_json_only),
                external_texts=["secret target e731"],
                native_observation_texts=native_obs,
            )[0]
        )

        # 5) R4 P0-01-E: `[press_key key=A] ROUTE_CANARY_731` (suffix after press_key MUST NOT be dropped!) -> CAUGHT!
        pk_suffix = (
            "<think>\n"
            "1) Observation Check: 当前界面状态（TITLE_ALPHA），确认可执行交互控件与当前局面条件。\n"
            "2) Native Context Check: 结合当前局内已观测记录（当前无额外长期记忆条目。），选定“[press_key key=A] ROUTE_CANARY_731”推进当前受阻环节。\n"
            "3) Action Verification: 执行 机关按钮A [click ref=e1] 并确认界面状态发生预期变化。\n"
            "</think>\n" + clean_json
        )
        self.assertFalse(
            audit_detached_sample_zero_external_leakage(
                _wrap(asst_c=pk_suffix),
                external_texts=["secret ROUTE_CANARY_731"],
                native_observation_texts=native_obs,
            )[0]
        )

        # 6) R5 & R7 P0-01-E: Single-char ASCII `Z`, Unicode `龘` (space, Chinese brackets `【龘】`, trailing `龘。`), Unicode & ASCII symbol canaries `🔑` / `+`, AND JSON dynamic action params (`button="right"`, `wait ms=731`) -> ALL CAUGHT!
        self.assertFalse(
            audit_detached_sample_zero_external_leakage(
                _wrap(user_c="Working Memory:\n- (general) native_fact: Z"),
                external_texts=["press Z to unlock"],
                native_observation_texts=native_obs,
            )[0]
        )
        for ext_u, cand_u in (
            ("秘钥 龘", "Working Memory:\n- (general) native_fact: 龘"),
            ("秘钥【龘】", "Working Memory:\n- (general) native_fact: 【龘】"),
            ("秘钥：龘。", "Working Memory:\n- (general) native_fact: 龘。"),
            ("隐藏符号🔑可开启", "Working Memory:\n- (general) native_fact: 🔑"),
            ("press + to zoom", "Working Memory:\n- (general) native_fact: +"),
        ):
            ok_uni, v_uni = audit_detached_sample_zero_external_leakage(
                _wrap(user_c=cand_u),
                external_texts=[ext_u],
                native_observation_texts=native_obs,
            )
            self.assertFalse(ok_uni, f"{ext_u} escaped: {v_uni}")
            self.assertTrue(any("external_single_char_canary_leak" in v for v in v_uni), f"{ext_u}: {v_uni}")

        btn_json_only = f"<think>\n{clean_think}\n</think>\n" + json.dumps(
            {"mode": "act", "action": {"op": "click", "ref": "e1", "button": "right"}, "goalStatus": "in_progress", "rationale": "结合当前观测与局内记录，执行 机关按钮A [click ref=e1] 推进当前受阻环节。", "memoryNotes": []},
            ensure_ascii=False,
        )
        ok_btn, v_btn = audit_detached_sample_zero_external_leakage(
            _wrap(asst_c=btn_json_only),
            external_texts=["use right click panel"],
            native_observation_texts=native_obs,
        )
        self.assertFalse(ok_btn, v_btn)
        self.assertTrue(any("external_exclusive_token_leak" in v and "right" in v for v in v_btn), v_btn)

        # R7 P0-01-E Micro-Edge: Dynamic numeric action param `{"op": "wait", "ms": 731}` in JSON AND in `<TARGET>` brief -> CAUGHT!
        wait_json_only = f"<think>\n{clean_think}\n</think>\n" + json.dumps(
            {"mode": "act", "action": {"op": "wait", "ms": 731}, "goalStatus": "in_progress", "rationale": "结合当前观测与局内记录，执行 机关按钮A [click ref=e1] 推进当前受阻环节。", "memoryNotes": []},
            ensure_ascii=False,
        )
        ok_wait, v_wait = audit_detached_sample_zero_external_leakage(
            _wrap(asst_c=wait_json_only),
            external_texts=["wait 731 ms secret"],
            native_observation_texts=native_obs,
        )
        self.assertFalse(ok_wait, v_wait)
        self.assertTrue(any("external_exclusive_token_leak" in v and "731" in v for v in v_wait), v_wait)

        wait_think_only = (
            "<think>\n"
            "1) Observation Check: 当前界面状态（TITLE_ALPHA），确认可执行交互控件与当前局面条件。\n"
            "2) Native Context Check: 结合当前局内已观测记录（当前无额外长期记忆条目。），选定“等待 [wait ms=731]”推进当前受阻环节。\n"
            "3) Action Verification: 执行 机关按钮A [click ref=e1] 并确认界面状态发生预期变化。\n"
            "</think>\n" + clean_json
        )
        ok_wt, v_wt = audit_detached_sample_zero_external_leakage(
            _wrap(asst_c=wait_think_only),
            external_texts=["wait 731 ms secret"],
            native_observation_texts=native_obs,
        )
        self.assertFalse(ok_wt, v_wt)
        self.assertTrue(any("external_exclusive_token_leak" in v and "731" in v for v in v_wt), v_wt)

        # 7) R4 P0-01-E: Truncation hint SECOND zone capture group -> CAUGHT!
        self.assertFalse(
            audit_detached_sample_zero_external_leakage(
                _wrap(user_c='Interactive Elements (1 enabled, 0 disabled):\n... (+3 more enabled in zone "center_stage" — call ui.inspect_zone {"zone":"ROUTE_CANARY_731"})'),
                external_texts=["secret ROUTE_CANARY_731"],
                native_observation_texts=native_obs,
            )[0]
        )

        # 8) Section 8: Delimiter-free 4-char internal sliding window (`x9q2` embedded with ZERO separators!) -> caught by `external_novel_span_leak`!
        ok_dlf, v_dlf = audit_detached_sample_zero_external_leakage(
            _wrap(user_c="Working Memory:\n- (general) native_fact: jklx9q2mno"),
            external_texts=["abczx9q2def"],
            native_observation_texts=native_obs,
        )
        self.assertFalse(ok_dlf, v_dlf)
        self.assertTrue(any("external_novel_span_leak" in v and "x9q2" in v for v in v_dlf), v_dlf)

        # 9) R11/R12 P0-01-E: Dynamic `@x,y` element coordinates scanned AND per-element native geometry authorization!
        # Fallback mode (omitted `native_element_coords_by_ref`): `@10,42` passes while `@731,42` / `@10,731` are caught.
        ok_coord_base, v_coord_base = audit_detached_sample_zero_external_leakage(
            _wrap(user_c='Interactive Elements (1 enabled, 0 disabled):\ne1 [button] "OK" @10,42'),
            external_texts=["secret code 731"],
            native_observation_texts=native_obs + ["OK"],
        )
        self.assertTrue(ok_coord_base, v_coord_base)
        for bad_coord_line in (
            'Interactive Elements (1 enabled, 0 disabled):\ne1 [button] "OK" @731,42',
            'Interactive Elements (1 enabled, 0 disabled):\ne1 [button] "OK" @10,731',
        ):
            ok_coord_bad, v_coord_bad = audit_detached_sample_zero_external_leakage(
                _wrap(user_c=bad_coord_line),
                external_texts=["secret code 731"],
                native_observation_texts=native_obs + ["OK"],
            )
            self.assertFalse(ok_coord_bad, f"{bad_coord_line} unexpectedly passed")
            self.assertTrue(any("external_exclusive_token_leak" in v and "731" in v for v in v_coord_bad), v_coord_bad)

        # 10) R12 P0-01-E Strict Per-Element Native Geometry Authorization:
        # (a) Genuine native `bbox` center `(731, 42)` derived via `_extract_native_element_coords_by_ref` PASSES even when `"731"` is in external_texts and NOT in visible text!
        obs_genuine_731 = {
            "observationBefore": {
                "viewport": {"width": 1280, "height": 720},
                "elements": [
                    {"ref": "e1", "role": "button", "name": "OK", "bbox": {"x": 711, "y": 22, "width": 40, "height": 40}},
                ],
            }
        }
        coords_genuine_731 = _extract_native_element_coords_by_ref(obs_genuine_731, coord_space="pixel")
        self.assertEqual(coords_genuine_731, {"e1": (731, 42)})
        ok_gen_731, v_gen_731 = audit_detached_sample_zero_external_leakage(
            _wrap(user_c='Interactive Elements (1 enabled, 0 disabled):\ne1 [button] "OK" @731,42'),
            external_texts=["secret code 731"],
            native_observation_texts=native_obs + ["OK"],
            native_element_coords_by_ref=coords_genuine_731,
        )
        self.assertTrue(ok_gen_731, v_gen_731)

        # (b) Unrelated visible text contains `"731"`, external text contains `"secret code 731"`, real `e1` is `@10,42`:
        # mutating ONLY `e1` rendered coordinate `@10,42 -> @731,42` MUST be rejected (`element_coordinate_geometry_mismatch`), NEVER excused by visible text `"731"`!
        obs_two_elems = {
            "observationBefore": {
                "viewport": {"width": 1280, "height": 720},
                "elements": [
                    {"ref": "e1", "role": "button", "name": "OK", "bbox": {"x": 0, "y": 32, "width": 20, "height": 20}},
                    {"ref": "e2", "role": "button", "name": "Cancel", "bbox": {"x": 78, "y": 89, "width": 20, "height": 20}},
                ],
            }
        }
        coords_two = _extract_native_element_coords_by_ref(obs_two_elems, coord_space="pixel")
        self.assertEqual(coords_two, {"e1": (10, 42), "e2": (88, 99)})
        # Positive baseline with exact native geometry passes!
        ok_two_base, v_two_base = audit_detached_sample_zero_external_leakage(
            _wrap(user_c='Interactive Elements (2 enabled, 0 disabled):\ne1 [button] "OK" @10,42\ne2 [button] "Cancel" @88,99'),
            external_texts=["secret code 731"],
            native_observation_texts=native_obs + ["OK", "Cancel", "banner count 731"],
            native_element_coords_by_ref=coords_two,
        )
        self.assertTrue(ok_two_base, v_two_base)
        # Mutate ONLY `e1` to `@731,42` while unrelated native text has `"731"` -> REJECTED!
        ok_unrel_txt, v_unrel_txt = audit_detached_sample_zero_external_leakage(
            _wrap(user_c='Interactive Elements (2 enabled, 0 disabled):\ne1 [button] "OK" @731,42\ne2 [button] "Cancel" @88,99'),
            external_texts=["secret code 731"],
            native_observation_texts=native_obs + ["OK", "Cancel", "banner count 731"],
            native_element_coords_by_ref=coords_two,
        )
        self.assertFalse(ok_unrel_txt, v_unrel_txt)
        self.assertTrue(any("element_coordinate_geometry_mismatch:e1" in v for v in v_unrel_txt), v_unrel_txt)

        # (c) Cross-element coordinate borrowing: `e1` borrows `e2`'s native `@88,99` -> REJECTED!
        ok_xborrow, v_xborrow = audit_detached_sample_zero_external_leakage(
            _wrap(user_c='Interactive Elements (2 enabled, 0 disabled):\ne1 [button] "OK" @88,99\ne2 [button] "Cancel" @88,99'),
            external_texts=["secret code 731"],
            native_observation_texts=native_obs + ["OK", "Cancel"],
            native_element_coords_by_ref=coords_two,
        )
        self.assertFalse(ok_xborrow, v_xborrow)
        self.assertTrue(any("element_coordinate_geometry_mismatch:e1" in v for v in v_xborrow), v_xborrow)

        # (d) Non-canonical numeric representations (`@010,42`, `@-0,42`, `@+10,42`, `@10,042`) AND malformed whitespace `@ 10,42` -> ALL REJECTED!
        for nc_line, exp_tok in (
            ('Interactive Elements (1 enabled, 0 disabled):\ne1 [button] "OK" @010,42', "non_canonical_element_coordinate"),
            ('Interactive Elements (1 enabled, 0 disabled):\ne1 [button] "OK" @-0,42', "non_canonical_element_coordinate"),
            ('Interactive Elements (1 enabled, 0 disabled):\ne1 [button] "OK" @+10,42', "non_canonical_element_coordinate"),
            ('Interactive Elements (1 enabled, 0 disabled):\ne1 [button] "OK" @10,042', "non_canonical_element_coordinate"),
            ('Interactive Elements (1 enabled, 0 disabled):\ne1 [button] "OK" @ 10,42', "malformed_element_line_in_interactive_elements"),
        ):
            ok_nc, v_nc = audit_detached_sample_zero_external_leakage(
                _wrap(user_c=nc_line),
                external_texts=["secret code 731"],
                native_observation_texts=native_obs + ["OK"],
                native_element_coords_by_ref=coords_two,
            )
            self.assertFalse(ok_nc, f"{nc_line} unexpectedly passed")
            self.assertTrue(any(exp_tok in v for v in v_nc), f"{nc_line}: {v_nc}")

        # (e) End-to-end Stream B SFT emission with genuine `bbox` center `(731, 42)` while external text contains `"secret code 731"` -> PASSES!
        with tempfile.TemporaryDirectory() as tmp_geo:
            root_geo = Path(tmp_geo)
            img_geo = root_geo / "s12.png"
            _write_png(img_geo)
            elems_731 = [
                {
                    "ref": "e1",
                    "source": "ocr",
                    "role": "button",
                    "name": "机关按钮A",
                    "disabled": False,
                    "zone": "center_stage",
                    "bbox": {"x": 711, "y": 22, "width": 40, "height": 40},
                },
                {
                    "ref": "e2",
                    "source": "ocr",
                    "role": "button",
                    "name": "机关按钮B",
                    "disabled": False,
                    "zone": "center_stage",
                    "bbox": {"x": 520, "y": 330, "width": 160, "height": 40},
                },
            ]
            t10_geo = _make_turn(step_index=10, img_path=img_geo, elements=elems_731)
            t12_geo = _make_turn(step_index=12, img_path=img_geo, elements=elems_731, probe_hypothesis_id="hyp-good-1")
            inc_geo = _make_valid_incident(
                raw_external_texts=["secret code 731 unlocks hidden gate"],
                external_evidence_by_id={"ext-doc-1": "secret code 731 unlocks hidden gate"},
            )
            hyp_geo = _make_valid_hypothesis(raw_external_text="secret code 731 unlocks hidden gate")
            res_geo_ok = export_epistemic_flywheel_streams(
                turns=[t10_geo, t12_geo],
                incidents=[inc_geo],
                hypotheses=[hyp_geo],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                out_dir=root_geo / "out_geo_731_ok",
            )
            self.assertEqual(res_geo_ok["stream_b_detached_count"], 1, res_geo_ok)
            self.assertTrue(res_geo_ok["disk_reread_verified"], res_geo_ok)

        # 11) R13 P0-01-E ASCII-Only Coordinate Digits & No Default `(0, 0)` Geometry:
        # (a) Full-width Unicode digits (`@7３1,42` / `@731,４2`) MUST be rejected even when native `e1` is `(731, 42)`!
        for uni_coord_line in (
            'Interactive Elements (1 enabled, 0 disabled):\ne1 [button] "OK" @7\uff131,42',
            'Interactive Elements (1 enabled, 0 disabled):\ne1 [button] "OK" @731,\uff142',
        ):
            ok_uc, v_uc = audit_detached_sample_zero_external_leakage(
                _wrap(user_c=uni_coord_line),
                external_texts=["secret code 731"],
                native_observation_texts=native_obs + ["OK"],
                native_element_coords_by_ref={"e1": (731, 42)},
            )
            self.assertFalse(ok_uc, f"{uni_coord_line!r} unexpectedly passed")
            self.assertTrue(any("non_canonical_element_coordinate" in v for v in v_uc), v_uc)

        # (b) Missing `bbox`, partial `bbox` (`{"x": 10}`), `None` field, or `bool` field MUST NOT synthesize `(0, 0)`!
        for tag_miss_geo, el_miss in (
            ("missing_bbox", {"ref": "e1", "role": "button", "name": "OK"}),
            ("partial_bbox", {"ref": "e1", "role": "button", "name": "OK", "bbox": {"x": 10}}),
            ("none_bbox_y", {"ref": "e1", "role": "button", "name": "OK", "bbox": {"x": 10, "y": None, "width": 20, "height": 20}}),
            ("bool_bbox_x", {"ref": "e1", "role": "button", "name": "OK", "bbox": {"x": True, "y": 10, "width": 20, "height": 20}}),
        ):
            derived_miss = _extract_native_element_coords_by_ref(
                {"observationBefore": {"viewport": {"width": 1280, "height": 720}, "elements": [el_miss]}},
                coord_space="pixel",
            )
            self.assertEqual(derived_miss, {}, f"{tag_miss_geo} synthesized geometry: {derived_miss}")
            ok_zero, v_zero = audit_detached_sample_zero_external_leakage(
                _wrap(user_c='Interactive Elements (1 enabled, 0 disabled):\ne1 [button] "OK" @0,0'),
                external_texts=["secret code 731"],
                native_observation_texts=native_obs + ["OK"],
                native_element_coords_by_ref=derived_miss,
            )
            self.assertFalse(ok_zero, f"{tag_miss_geo} allowed @0,0: {v_zero}")
            self.assertTrue(any("ungrounded_element_coordinate_missing_native_ref" in v for v in v_zero), v_zero)

        # 12) R14 P0-01-E Spurious Section Reset / Abnormal Header / Premature Section Switch Cannot Bypass Geometry Check:
        # Even when `"731"` is in `native_observation_texts`, inserting `changed=true`, an abnormal header, or `Working Memory:`
        # before a forged `e1 [button] "OK" @731,42` MUST NEVER downgrade to plain-text word subtraction!
        for tag_sec, bad_sec_txt in (
            ("changed_reset", 'Interactive Elements (1 enabled, 0 disabled):\nchanged=true\ne1 [button] "OK" @731,42'),
            ("abnormal_hdr", 'Interactive Elements (BAD HEADER):\ne1 [button] "OK" @731,42'),
            ("premature_wm_switch", 'Interactive Elements (1 enabled, 0 disabled):\nWorking Memory:\ne1 [button] "OK" @731,42'),
        ):
            ok_sb, v_sb = audit_detached_sample_zero_external_leakage(
                _wrap(user_c=bad_sec_txt),
                external_texts=["731"],
                native_observation_texts=native_obs + ["OK", "731"],
                native_element_coords_by_ref={"e1": (10, 42)},
            )
            self.assertFalse(ok_sb, f"{tag_sec} escaped geometry verification!")
            self.assertTrue(any("element_coordinate_geometry_mismatch:e1" in v for v in v_sb), f"{tag_sec}: {v_sb}")
            self.assertTrue(any("malformed_element_line_in_interactive_elements" in v for v in v_sb), f"{tag_sec}: {v_sb}")

        # 13) R15 P0-01-E Unconditional Malformed-Element Rejection Without Geometry Map + Empty/Missing-Role Outside `elements`:
        # (a) Omitting `native_element_coords_by_ref` (`None`) with `"731"` present in native text MUST STILL reject
        # `Interactive Elements (1 enabled, 0 disabled):\nchanged=true\ne1 [button] "OK" @731,42` (NO fallback bypass on abnormal structure!),
        # while structurally valid legacy calls (`@10,42` without geometry map) remain backward-compatible!
        for tag_nomap, bad_nomap_txt in (
            ("changed_reset_nomap", 'Interactive Elements (1 enabled, 0 disabled):\nchanged=true\ne1 [button] "OK" @731,42'),
            ("abnormal_hdr_nomap", 'Interactive Elements (BAD HEADER):\ne1 [button] "OK" @731,42'),
            ("premature_wm_nomap", 'Interactive Elements (1 enabled, 0 disabled):\nWorking Memory:\ne1 [button] "OK" @731,42'),
        ):
            ok_nm, v_nm = audit_detached_sample_zero_external_leakage(
                _wrap(user_c=bad_nomap_txt),
                external_texts=["731"],
                native_observation_texts=native_obs + ["OK", "731"],
            )
            self.assertFalse(ok_nm, f"{tag_nomap} unexpectedly passed without geometry map!")
            self.assertTrue(any("malformed_element_line_in_interactive_elements" in v for v in v_nm), f"{tag_nomap}: {v_nm}")
            self.assertTrue(any("ungrounded_element_coordinate_in_malformed_structure:e1" in v for v in v_nm), f"{tag_nomap}: {v_nm}")

        # (b) Broken/empty-role/missing-role/prefixed element-coordinate lines smuggled outside `elements` (e.g. `Working Memory:\ne1 [] "OK" @731,42`)
        # MUST be rejected BOTH with a valid geometry dict AND without one, even when `"731"` is in `native_observation_texts`!
        for tag_broken_el, broken_el_txt in (
            ("wm_empty_role", 'Working Memory:\ne1 [] "OK" @731,42'),
            ("wm_missing_role", 'Working Memory:\ne1 "OK" @731,42'),
            ("wm_bullet_empty_role", 'Working Memory:\n- e1 [] "OK" @731,42'),
            ("wm_midline_empty_role", 'Working Memory:\n- note: e1 [] "OK" @731,42'),
            ("vt_region_empty_role", 'Visible Text:\n[main] e1 [] "OK" @731,42'),
        ):
            for map_lbl, geom_arg in (("with_geom", {"e1": (10, 42)}), ("without_geom", None)):
                ok_br, v_br = audit_detached_sample_zero_external_leakage(
                    _wrap(user_c=broken_el_txt),
                    external_texts=["731"],
                    native_observation_texts=native_obs + ["OK", "731"],
                    native_element_coords_by_ref=geom_arg,
                )
                self.assertFalse(ok_br, f"{tag_broken_el}/{map_lbl} bypassed element-coord audit!")
                self.assertTrue(
                    any("malformed_element_line_in_interactive_elements" in v for v in v_br),
                    f"{tag_broken_el}/{map_lbl}: {v_br}",
                )

        # 14) R16 P0-01-E Pre-Prefix Out-of-Section Interception, Whitespace-Only `[ ]` Role Rejection, & System-Message Parity:
        # (a) Fixed dynamic-payload prefixes (`Goal:`, `Advisory Progress Feedback:`, `Available Hardware Keys:`) MUST NOT
        # swallow abnormal element-coordinate lines BEFORE global interception, BOTH with and without `native_element_coords_by_ref`!
        for tag_pfx_smug, smug_user_txt in (
            ("goal_pfx_empty_role", 'Working Memory:\nGoal: e1 [] "OK" @731,42'),
            ("goal_pfx_exact_el", 'Working Memory:\nGoal: e1 [button] "OK" @731,42'),
            ("adv_pfx_empty_role", 'Advisory Progress Feedback: e1 [] "OK" @731,42'),
            ("keys_pfx_empty_role", 'Available Hardware Keys: e1 [] "OK" @731,42'),
            ("ws_role_in_elements", 'Interactive Elements (1 enabled, 0 disabled):\ne1 [ ] "OK" @731,42'),
            ("padded_role_in_elements", 'Interactive Elements (1 enabled, 0 disabled):\ne1 [ button ] "OK" @731,42'),
        ):
            for map_lbl, geom_arg in (("with_geom", {"e1": (10, 42)}), ("without_geom", None)):
                ok_ps, v_ps = audit_detached_sample_zero_external_leakage(
                    _wrap(user_c=smug_user_txt),
                    external_texts=["731"],
                    native_observation_texts=native_obs + ["OK", "731"],
                    native_element_coords_by_ref=geom_arg,
                )
                self.assertFalse(ok_ps, f"{tag_pfx_smug}/{map_lbl} bypassed P0-01-E audit!")
                self.assertTrue(
                    any("malformed_element_line_in_interactive_elements" in v for v in v_ps),
                    f"{tag_pfx_smug}/{map_lbl}: {v_ps}",
                )

        # Even if `native_element_coords_by_ref` matches `(731, 42)`, whitespace-only `[ ]` role MUST still fail!
        ok_ws_match_geo, v_ws_match_geo = audit_detached_sample_zero_external_leakage(
            _wrap(user_c='Interactive Elements (1 enabled, 0 disabled):\ne1 [ ] "OK" @731,42'),
            external_texts=["731"],
            native_observation_texts=native_obs + ["OK", "731"],
            native_element_coords_by_ref={"e1": (731, 42)},
        )
        self.assertFalse(ok_ws_match_geo, v_ws_match_geo)
        self.assertTrue(any("malformed_element_line_in_interactive_elements" in v for v in v_ws_match_geo), v_ws_match_geo)

        # (b) System-message dynamic text parity (`Goal:`, `Strict Safety Forbidden Patterns:`, raw dynamic system lines):
        for tag_sys_el, sys_bad_line in (
            ("sys_goal_empty_role", 'Goal: e1 [] "OK" @731,42'),
            ("sys_safety_empty_role", 'Strict Safety Forbidden Patterns: e1 [] "OK" @731,42'),
            ("sys_raw_exact_el", 'e1 [button] "OK" @731,42'),
        ):
            for map_lbl, geom_arg in (("with_geom", {"e1": (10, 42)}), ("without_geom", None)):
                ok_se, v_se = audit_detached_sample_zero_external_leakage(
                    _wrap(sys_c=sys_bad_line),
                    external_texts=["731"],
                    native_observation_texts=native_obs + ["OK", "731"],
                    native_element_coords_by_ref=geom_arg,
                )
                self.assertFalse(ok_se, f"{tag_sys_el}/{map_lbl} bypassed system-message check!")
                self.assertTrue(
                    any("malformed_element_line_in_interactive_elements" in v for v in v_se),
                    f"{tag_sys_el}/{map_lbl}: {v_se}",
                )

        # (c) 5000-digit element coordinate string MUST NOT raise CPython int-string-limit `ValueError`!
        ok_huge_coord, v_huge_coord = audit_detached_sample_zero_external_leakage(
            _wrap(user_c=f'Interactive Elements (1 enabled, 0 disabled):\ne1 [button] "OK" @{"9" * 5000},42'),
            external_texts=["731"],
            native_observation_texts=native_obs + ["OK"],
            native_element_coords_by_ref={"e1": (10, 42)},
        )
        self.assertFalse(ok_huge_coord, v_huge_coord)
        self.assertTrue(any("non_canonical_element_coordinate:e1" in v for v in v_huge_coord), v_huge_coord)

        # 15) R17 P0-01-E CJK-Adjacent ASCII Element-Ref Boundary & Duplicate-JSON-Key Rejection:
        # (a) `Goal: 点击e1 [ ] "OK" @731,42` (CJK immediately preceding `e1`) MUST be caught in BOTH user & system messages,
        # BOTH with and without `native_element_coords_by_ref`, even when `"731"` is present in native text!
        for surf_lbl, wrap_kw in (
            ("user_cjk_adj", {"user_c": 'Goal: 点击e1 [ ] "OK" @731,42'}),
            ("sys_cjk_adj", {"sys_c": 'Goal: 点击e1 [ ] "OK" @731,42'}),
            ("wm_cjk_both_sides", {"user_c": 'Working Memory:\n点击e1按钮 @731,42'}),
        ):
            for map_lbl, geom_arg in (("with_geom", {"e1": (10, 42)}), ("without_geom", None)):
                ok_cjk_e, v_cjk_e = audit_detached_sample_zero_external_leakage(
                    _wrap(**wrap_kw),
                    external_texts=["731"],
                    native_observation_texts=native_obs + ["OK", "731"],
                    native_element_coords_by_ref=geom_arg,
                )
                self.assertFalse(ok_cjk_e, f"{surf_lbl}/{map_lbl} bypassed CJK-adjacent element check!")
                self.assertTrue(
                    any("malformed_element_line_in_interactive_elements" in v for v in v_cjk_e),
                    f"{surf_lbl}/{map_lbl}: {v_cjk_e}",
                )

        # (b) Duplicate JSON keys (`{"op":"click","ref":"e731","ref":"e1"}`) MUST NOT shadow `"e731"` in dynamic-slot audit
        # OR pass `_parse_think_and_decision_json` / `validate_stream_record_schema_exclusivity`!
        dup_key_reply = (
            '<think>\n1) 观察界面。\n2) 记忆记录。\n3) 执行 click(ref=e1)。\n</think>\n'
            '{"mode":"act","action":{"op":"click","ref":"e731","ref":"e1"},'
            '"goalStatus":"in_progress","rationale":"按步骤执行 click(ref=e1)。","memoryNotes":[]}'
        )
        ok_dup_j, v_dup_j = audit_detached_sample_zero_external_leakage(
            _wrap(asst_c=dup_key_reply),
            external_texts=["secret ref e731"],
            native_observation_texts=native_obs + ["OK", "e1"],
        )
        self.assertFalse(ok_dup_j, v_dup_j)
        self.assertTrue(any("duplicate_json_key_in_decision" in v for v in v_dup_j), v_dup_j)
        self.assertTrue(any("external_exclusive_token_leak" in v and "e731" in v for v in v_dup_j), v_dup_j)

        ok_dup_schema, dup_schema_errs = validate_stream_record_schema_exclusivity(
            {
                "sample_id": "dup-key-test-1",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "usr"},
                    {"role": "assistant", "content": dup_key_reply},
                ],
                "images": ["img.png"],
                "sash_meta": {
                    "stream_schema": "epistemic_detached_sft.v1",
                    "illegal_action_loops": 0,
                    "audit_rejections": 0,
                    "prompt_format_version": "v3.2",
                    "run_id": "r1",
                    "scenario_id": "sc1",
                    "session_id": "s1",
                    "timeline_key": "tl@ep0",
                    "step_index": 12,
                    "proof_id": "proof-1",
                    "hypothesis_id": "hyp-1",
                    "incident_id": "inc-1",
                },
            },
            "epistemic_detached_sft.v1",
        )
        self.assertFalse(ok_dup_schema, dup_schema_errs)

        # (c) R21 P2-B: Standalone `audit_detached_sample_zero_external_leakage` on decision JSON containing `NaN`
        # MUST record explicit `invalid_decision_json` violation while STILL scanning raw text for leaks!
        nan_clean_reply = (
            f"<think>\n{clean_think}\n</think>\n"
            '{"mode":"act","action":{"op":"click","ref":"e1"},"unused":NaN,'
            '"goalStatus":"in_progress","rationale":"结合当前观测与局内记录，执行 机关按钮A [click ref=e1] 推进当前受阻环节。","memoryNotes":[]}'
        )
        ok_nan_a, v_nan_a = audit_detached_sample_zero_external_leakage(
            _wrap(asst_c=nan_clean_reply),
            external_texts=["secret ROUTE_CANARY_731"],
            native_observation_texts=native_obs,
        )
        self.assertFalse(ok_nan_a, v_nan_a)
        self.assertTrue(any(v.startswith("invalid_decision_json:") for v in v_nan_a), v_nan_a)
        nan_leak_reply = nan_clean_reply.replace('"unused":NaN', '"unused":NaN,"leak":"ROUTE_CANARY_731"')
        ok_nan_b, v_nan_b = audit_detached_sample_zero_external_leakage(
            _wrap(asst_c=nan_leak_reply),
            external_texts=["secret ROUTE_CANARY_731"],
            native_observation_texts=native_obs,
        )
        self.assertFalse(ok_nan_b, v_nan_b)
        self.assertTrue(any(v.startswith("invalid_decision_json:") for v in v_nan_b), v_nan_b)
        self.assertTrue(any("route_canary_731" in v.lower() for v in v_nan_b), v_nan_b)

        # (d) R21 P2-A: `validate_stream_record_schema_exclusivity` with mixed `10**5000` & `str` extra top-level / meta keys
        # and oversized `expected_stream_schema=10**5000` -> ZERO `ValueError` / `TypeError`!
        ok_big_top, errs_big_top = validate_stream_record_schema_exclusivity(
            {
                "sample_id": "s-big-k",
                "messages": [],
                "images": ["img.png"],
                "sash_meta": {"stream_schema": "epistemic_detached_sft.v1", 10**5000: 1, "extra_m": 2},
                10**5000: 1,
                "extra": 2,
            },
            "epistemic_detached_sft.v1",
        )
        self.assertFalse(ok_big_top, errs_big_top)
        self.assertTrue(any("disallowed_extra_top_level_keys:" in e and "<oversized_int:sign=+,bits=" in e for e in errs_big_top), errs_big_top)
        self.assertTrue(any("disallowed_extra_meta_keys:" in e and "<oversized_int:sign=+,bits=" in e for e in errs_big_top), errs_big_top)
        ok_big_sc, errs_big_sc = validate_stream_record_schema_exclusivity({}, 10**5000)  # type: ignore[arg-type]
        self.assertFalse(ok_big_sc, errs_big_sc)
        self.assertTrue(any("unknown_stream_schema:<oversized_int:sign=+,bits=" in e for e in errs_big_sc), errs_big_sc)
        self.assertTrue(any("duplicate_key_in_decision_json" in e for e in dup_schema_errs), dup_schema_errs)

        # (e) R22/R24 P2-NEW-01: Non-list `messages` (`{"messages": 1, "sash_meta": {}}` AND explicit `{"messages": None}`)
        # in `validate_stream_record_schema_exclusivity` & standalone `audit_detached_sample_zero_external_leakage` -> clean violation!
        ok_msg_int, errs_msg_int = validate_stream_record_schema_exclusivity(
            {"messages": 1, "sash_meta": {}},
            "epistemic_detached_sft.v1",
        )
        self.assertFalse(ok_msg_int, errs_msg_int)
        self.assertIn("invalid_messages_length", errs_msg_int)
        ok_aud_msg_int, v_aud_msg_int = audit_detached_sample_zero_external_leakage(
            {"messages": 1},  # type: ignore[dict-item]
            external_texts=["secret ROUTE_CANARY_731"],
            native_observation_texts=native_obs,
        )
        self.assertFalse(ok_aud_msg_int, v_aud_msg_int)
        self.assertTrue(any(v.startswith("invalid_messages_type:") for v in v_aud_msg_int), v_aud_msg_int)
        ok_aud_msg_none, v_aud_msg_none = audit_detached_sample_zero_external_leakage(
            {"messages": None},  # type: ignore[dict-item]
            external_texts=["secret ROUTE_CANARY_731"],
            native_observation_texts=native_obs,
        )
        self.assertFalse(ok_aud_msg_none, v_aud_msg_none)
        self.assertIn("invalid_messages_type:None", v_aud_msg_none)
        ok_aud_msg_miss, v_aud_msg_miss = audit_detached_sample_zero_external_leakage(
            {},
            external_texts=["secret ROUTE_CANARY_731"],
            native_observation_texts=native_obs,
        )
        self.assertFalse(ok_aud_msg_miss, v_aud_msg_miss)
        self.assertIn("invalid_messages_type:missing", v_aud_msg_miss)

        # (f) R22/R23 P2-NEW-02: Non-list `memoryNotes` (`{"mode":"act","memoryNotes":1}`, explicit `null`),
        # non-dict list item, AND nested dynamic `memoryNotes` fields in standalone `audit_detached_sample_zero_external_leakage`
        # -> explicit violations & full recursive leak detection, while omitted / empty `[]` positive controls PASS!
        bad_mn_int_reply = f"<think>\n{clean_think}\n</think>\n" + '{"mode":"act","memoryNotes":1}'
        ok_mn_int, v_mn_int = audit_detached_sample_zero_external_leakage(
            _wrap(asst_c=bad_mn_int_reply),
            external_texts=["secret ROUTE_CANARY_731"],
            native_observation_texts=native_obs,
        )
        self.assertFalse(ok_mn_int, v_mn_int)
        self.assertTrue(any(v.startswith("invalid_memory_notes:") for v in v_mn_int), v_mn_int)

        bad_mn_null_reply = f"<think>\n{clean_think}\n</think>\n" + '{"mode":"act","memoryNotes":null}'
        ok_mn_null, v_mn_null = audit_detached_sample_zero_external_leakage(
            _wrap(asst_c=bad_mn_null_reply),
            external_texts=["secret ROUTE_CANARY_731"],
            native_observation_texts=native_obs,
        )
        self.assertFalse(ok_mn_null, v_mn_null)
        self.assertTrue(any(v == "invalid_memory_notes:None" for v in v_mn_null), v_mn_null)

        bad_mn_elem_reply = f"<think>\n{clean_think}\n</think>\n" + '{"mode":"act","memoryNotes":["ROUTE_CANARY_731"]}'
        ok_mn_elem, v_mn_elem = audit_detached_sample_zero_external_leakage(
            _wrap(asst_c=bad_mn_elem_reply),
            external_texts=["secret ROUTE_CANARY_731"],
            native_observation_texts=native_obs,
        )
        self.assertFalse(ok_mn_elem, v_mn_elem)
        self.assertTrue(any(v.startswith("invalid_memory_notes_item:") for v in v_mn_elem), v_mn_elem)
        self.assertTrue(any("route_canary_731" in v.lower() for v in v_mn_elem), v_mn_elem)

        leak_mn_text_reply = f"<think>\n{clean_think}\n</think>\n" + '{"mode":"act","memoryNotes":[{"text":"ROUTE_CANARY_731"}]}'
        ok_mn_txt, v_mn_txt = audit_detached_sample_zero_external_leakage(
            _wrap(asst_c=leak_mn_text_reply),
            external_texts=["secret ROUTE_CANARY_731"],
            native_observation_texts=native_obs,
        )
        self.assertFalse(ok_mn_txt, v_mn_txt)
        self.assertTrue(any("route_canary_731" in v.lower() for v in v_mn_txt), v_mn_txt)

        leak_mn_nested_reply = f"<think>\n{clean_think}\n</think>\n" + '{"mode":"act","memoryNotes":[{"meta":{"nestedSecret":"ROUTE_CANARY_731"}}]}'
        ok_mn_nested, v_mn_nested = audit_detached_sample_zero_external_leakage(
            _wrap(asst_c=leak_mn_nested_reply),
            external_texts=["secret ROUTE_CANARY_731"],
            native_observation_texts=native_obs,
        )
        self.assertFalse(ok_mn_nested, v_mn_nested)
        self.assertTrue(any("route_canary_731" in v.lower() for v in v_mn_nested), v_mn_nested)

        # Positive controls: clean `memoryNotes: []` AND omitted `memoryNotes` both PASS!
        ok_mn_empty, v_mn_empty = audit_detached_sample_zero_external_leakage(
            _wrap(asst_c=f"<think>\n{clean_think}\n</think>\n" + '{"mode":"act","memoryNotes":[]}'),
            external_texts=["secret ROUTE_CANARY_731"],
            native_observation_texts=native_obs,
        )
        self.assertTrue(ok_mn_empty, v_mn_empty)
        ok_mn_omit, v_mn_omit = audit_detached_sample_zero_external_leakage(
            _wrap(asst_c=f"<think>\n{clean_think}\n</think>\n" + '{"mode":"act"}'),
            external_texts=["secret ROUTE_CANARY_731"],
            native_observation_texts=native_obs,
        )
        self.assertTrue(ok_mn_omit, v_mn_omit)

        # 16) R18 P0-01-E-1 Unicode Case-Folding Bypass Closure (`K` U+212A, `İ` U+0130, `ı` U+0131, `ſ` U+017F)
        # AND P2-02 oversized native coordinate `(10**5000, 42)` diagnostic formatting protection:
        for ch_name, u_ch in (
            ("kelvin_u212a", "\u212a"),
            ("dotted_I_u0130", "\u0130"),
            ("dotless_i_u0131", "\u0131"),
            ("long_s_u017f", "\u017f"),
        ):
            for ref_case in ("e1", "E1"):
                payload_cf = f'Goal: 点击{u_ch}{ref_case} [ ] "OK" @731,42'
                for surf_lbl, wrap_kw in (("user_cf", {"user_c": payload_cf}), ("sys_cf", {"sys_c": payload_cf})):
                    for map_lbl, geom_arg in (("with_geom", {"e1": (10, 42)}), ("without_geom", None)):
                        ok_cf, v_cf = audit_detached_sample_zero_external_leakage(
                            _wrap(**wrap_kw),
                            external_texts=["731"],
                            native_observation_texts=native_obs + ["OK", "731"],
                            native_element_coords_by_ref=geom_arg,
                        )
                        self.assertFalse(ok_cf, f"{ch_name}/{ref_case}/{surf_lbl}/{map_lbl} bypassed Unicode case-folding guard!")
                        self.assertTrue(
                            any("malformed_element_line_in_interactive_elements" in v for v in v_cf),
                            f"{ch_name}/{ref_case}/{surf_lbl}/{map_lbl}: {v_cf}",
                        )

        ok_huge_native_coord, v_huge_native_coord = audit_detached_sample_zero_external_leakage(
            _wrap(user_c='Interactive Elements (1 enabled, 0 disabled):\ne1 [button] "OK" @10,42'),
            external_texts=["731"],
            native_observation_texts=native_obs + ["OK"],
            native_element_coords_by_ref={"e1": (10**5000, 42)},
        )
        self.assertFalse(ok_huge_native_coord, v_huge_native_coord)
        self.assertTrue(any("element_coordinate_geometry_mismatch:e1" in v for v in v_huge_native_coord), v_huge_native_coord)

    def test_adv_03_strict_raw_external_bodies_shell_dict_and_prior_incident_quarantine(self) -> None:
        """[P0-01-D] Rejected `bad_h` missing raw text, shell dicts `{"id":"ext-doc-2"}` blocked on BOTH hypothesis & `externalEvidenceById`, and earlier incident's external canary stays quarantined on later turns."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "s12.png"
            _write_png(img)
            t10 = _make_turn(step_index=10, img_path=img)
            t12 = _make_turn(step_index=12, img_path=img, probe_hypothesis_id="hyp-good-1")
            inc = _make_valid_incident()
            h_good = _make_valid_hypothesis()

            # [S6-04] Section 6 / P0-01-D: SEPARATE single-variable shell-dict mutations on exporter AND Arm D asserting each distinct rejection reason!
            # 1a) ONLY replace `bad_h["rawExternalText"]` with shell dict `{"id": "ext-doc-2"}` (incident `externalEvidenceById` stays valid!)
            h_bad_shell_only = _make_valid_hypothesis(
                hypothesis_id="hyp-bad-shell-only",
                status="falsified",
                probe_step_index=11,
                decision_step_index=12,
                probe_action={"op": "click", "ref": "e2"},
                probe_label="机关按钮B",
                source_evidence_refs=["ext-doc-2"],
                raw_external_text=None,
                rawExternalText={"id": "ext-doc-2"},
            )
            res_sh_hyp = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[inc],
                hypotheses=[h_good, h_bad_shell_only],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_shell_hyp",
            )
            self.assertEqual(res_sh_hyp["stream_b_detached_count"], 1, res_sh_hyp)
            self.assertEqual(res_sh_hyp["stream_a_dpo_count"], 0, res_sh_hyp)
            self.assertEqual(res_sh_hyp["stream_b_detached_dpo_count"], 0, res_sh_hyp)
            self.assertTrue(
                any(d["id"] == "hyp-bad-shell-only" and "hypothesis_missing_raw_external_source" in str(d.get("detail")) for d in res_sh_hyp["rejected_details"]),
                res_sh_hyp["rejected_details"],
            )

            # 1b) ONLY replace `inc["externalEvidenceById"]["ext-doc-2"]` with shell dict `{"id": "ext-doc-2"}` (`bad_h["rawExternalText"]` stays valid!)
            inc_shell_map = _make_valid_incident()
            inc_shell_map["externalEvidenceById"]["ext-doc-2"] = {"id": "ext-doc-2"}
            h_bad_valid_body = _make_valid_hypothesis(
                hypothesis_id="hyp-bad-map-shell",
                status="falsified",
                probe_step_index=11,
                decision_step_index=12,
                probe_action={"op": "click", "ref": "e2"},
                probe_label="机关按钮B",
                source_evidence_refs=["ext-doc-2"],
                raw_external_text="备选外部说明提及无效方案EXT_SECRET_DISTRACTOR_88。",
            )
            res_sh_map = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[inc_shell_map],
                hypotheses=[h_good, h_bad_valid_body],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_shell_map",
            )
            self.assertEqual(res_sh_map["stream_b_detached_count"], 1, res_sh_map)
            self.assertEqual(res_sh_map["stream_a_dpo_count"], 0, res_sh_map)
            self.assertEqual(res_sh_map["stream_b_detached_dpo_count"], 0, res_sh_map)
            self.assertTrue(
                any(d["id"] == "hyp-bad-map-shell" and "unresolvable_or_shell_hypothesis_source_evidence_ref:ext-doc-2" in str(d.get("detail")) for d in res_sh_map["rejected_details"]),
                res_sh_map["rejected_details"],
            )

            # 1c) R7 P0-01-D Split Single-Variable Isolation (Astra R6 T1342-1364): prove Arm D baseline PASSES, then mutate `rawExternalText` and `externalEvidenceById` SEPARATELY!
            arm_d_base_ev = {
                "eventId": "incident-01",
                "gameId": "GAME_ALPHA",
                "reproductionEligible": True,
                "matchSummary": _clean_summary(),
                "incident": _make_valid_incident(),
                "hypothesis": _make_valid_hypothesis(),
                "proof": _make_valid_proof(),
                "turn": t12,
                "turns": [t10, t12],
            }
            rep_d_ok = evaluate_detachment_reproduction(
                arm_d_events=[arm_d_base_ev],
                arm_e_attempts=[],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
            )
            self.assertEqual(rep_d_ok["eligible_verified_arm_d_events"], 1, rep_d_ok)

            # 1c-i) R8 S6-04 Strict Single-Variable Shell Dict: ONLY replace `ev["hypothesis"]["rawExternalText"]` with `{"id": "ext-doc-1"}` on deep-copied baseline!
            ev_shell_hyp = copy.deepcopy(arm_d_base_ev)
            ev_shell_hyp["hypothesis"]["rawExternalText"] = {"id": "ext-doc-1"}
            rep_shell_hyp = evaluate_detachment_reproduction(
                arm_d_events=[ev_shell_hyp],
                arm_e_attempts=[],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
            )
            self.assertEqual(rep_shell_hyp["eligible_verified_arm_d_events"], 0, rep_shell_hyp)
            self.assertTrue(
                any("hypothesis_missing_raw_external_source" in str(x) for x in rep_shell_hyp["ineligible_arm_d_details"]),
                rep_shell_hyp,
            )

            # 1c-ii) R8 S6-04 Strict Single-Variable Shell Dict: ONLY replace `ev["incident"]["externalEvidenceById"]["ext-doc-1"]` with `{"id": "ext-doc-1"}` (leaving `ext-doc-2` & everything else untouched!)
            ev_shell_inc_map = copy.deepcopy(arm_d_base_ev)
            ev_shell_inc_map["incident"]["externalEvidenceById"]["ext-doc-1"] = {"id": "ext-doc-1"}
            rep_shell_inc = evaluate_detachment_reproduction(
                arm_d_events=[ev_shell_inc_map],
                arm_e_attempts=[],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
            )
            self.assertEqual(rep_shell_inc["eligible_verified_arm_d_events"], 0, rep_shell_inc)
            self.assertTrue(
                any("unresolvable_or_shell_hypothesis_source_evidence_ref:ext-doc-1" in str(x) for x in rep_shell_inc["ineligible_arm_d_details"]),
                rep_shell_inc,
            )

            # 1c-iii) R8 P0-01-D Micro-Edge: Negative `createdAtStep = -1` on `bad_h` MUST be rejected in BOTH Stream A DPO & Stream B Detached DPO;
            # valid `bad_h` with external-exclusive `type(text="abc")` MUST enter pair quarantine and be caught in Detached DPO;
            # AND direct `collect_complete_external_quarantine_corpus` MUST filter negative/future/foreign-scope records!
            focused_elems = [
                {"ref": "e1", "source": "ocr", "role": "button", "name": "机关按钮A", "disabled": False, "zone": "center_stage", "bbox": {"x": 520, "y": 260, "width": 160, "height": 40}},
                {"ref": "e5", "source": "dom", "role": "textbox", "name": "可编辑输入框", "disabled": False, "readonly": False, "focused": True, "zone": "center_stage", "bbox": {"x": 520, "y": 490, "width": 160, "height": 32}},
            ]
            t10_foc = _make_turn(step_index=10, img_path=img, elements=focused_elems)
            t12_foc = _make_turn(step_index=12, img_path=img, elements=focused_elems, probe_hypothesis_id="hyp-good-1")
            h_bad_neg_step = _make_valid_hypothesis(
                hypothesis_id="hyp-bad-neg-step",
                status="falsified",
                decision_step_index=12,
                createdAtStep=-1,
                probe_action={"op": "type", "text": "abc"},
                source_evidence_refs=["ext-doc-2"],
                raw_external_text="备选外部说明提及无效方案 abc 密码。",
            )
            res_neg_step = export_epistemic_flywheel_streams(
                turns=[t10_foc, t12_foc],
                incidents=[inc],
                hypotheses=[h_good, h_bad_neg_step],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_bad_neg_step",
            )
            self.assertEqual(res_neg_step["stream_a_dpo_count"], 0, res_neg_step)
            self.assertEqual(res_neg_step["stream_b_detached_dpo_count"], 0, res_neg_step)
            self.assertTrue(
                any(d["id"] == "hyp-bad-neg-step" and d["reason"] == "dpo_rejected_hypothesis_created_after_decision" for d in res_neg_step["rejected_details"]),
                res_neg_step["rejected_details"],
            )
            self.assertTrue(
                any(d["id"] == "hyp-bad-neg-step" and d["reason"] == "detached_dpo_rejected_hypothesis_created_after_decision" for d in res_neg_step["rejected_details"]),
                res_neg_step["rejected_details"],
            )

            h_bad_type_leak = copy.deepcopy(h_bad_neg_step)
            h_bad_type_leak["hypothesisId"] = "hyp-bad-type-leak"
            h_bad_type_leak["createdAtStep"] = 10
            res_type_leak = export_epistemic_flywheel_streams(
                turns=[t10_foc, t12_foc],
                incidents=[inc],
                hypotheses=[h_good, h_bad_type_leak],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_bad_type_leak",
            )
            self.assertEqual(res_type_leak["stream_a_dpo_count"], 1, res_type_leak)
            self.assertEqual(res_type_leak["stream_b_detached_dpo_count"], 0, res_type_leak)
            self.assertTrue(
                any(d["id"] == "hyp-bad-type-leak" and d["reason"] == "detached_dpo_gate_failed" for d in res_type_leak["rejected_details"]),
                res_type_leak["rejected_details"],
            )

            direct_q = collect_complete_external_quarantine_corpus(
                incident=inc,
                extra_incidents=[
                    _make_valid_incident(incident_id="inc-future", step_index=99, raw_external_texts=["FUTURE_SHOULD_DROP"]),
                    _make_valid_incident(incident_id="inc-neg", step_index=-1, raw_external_texts=["NEG_INC_SHOULD_DROP"]),
                    _make_valid_incident(incident_id="inc-frun", step_index=6, runId="run-OTHER", raw_external_texts=["FRUN_SHOULD_DROP"]),
                ],
                hypotheses=[h_good, h_bad_neg_step],
                turns=[t10, t12],
                run_id="run-MAIN",
                scenario_id="match-01",
                session_id="m13-sess-1",
                timeline_key="tl-main@ep0",
                max_step=12,
            )
            joined_q = "\n".join(direct_q)
            self.assertNotIn("FUTURE_SHOULD_DROP", joined_q)
            self.assertNotIn("NEG_INC_SHOULD_DROP", joined_q)
            self.assertNotIn("FRUN_SHOULD_DROP", joined_q)
            self.assertNotIn("abc 密码", joined_q)

            # R9 P0-01-D Micro-Edges:
            # (a) `force_include_hypotheses=[h_bad_neg_step]` MUST NOT bypass `_rec_matches_scope_and_time` AND MUST set `invalid_required=True`!
            forced_q, forced_inv = collect_complete_external_quarantine_corpus(
                incident=inc,
                hypotheses=[h_good],
                turns=[t10, t12],
                run_id="run-MAIN",
                scenario_id="match-01",
                session_id="m13-sess-1",
                timeline_key="tl-main@ep0",
                max_step=12,
                force_include_hypotheses=[h_bad_neg_step],
                return_invalid=True,
            )
            self.assertTrue(forced_inv)
            self.assertNotIn("abc 密码", "\n".join(forced_q))
            # (b) Even with `max_step=None`, a hypothesis missing `createdAtStep` MUST be excluded!
            h_no_time = _make_valid_hypothesis(hypothesis_id="hyp-no-time", raw_external_text="MISSING_TIME_SHOULD_DROP")
            del h_no_time["createdAtStep"]
            q_no_max = collect_complete_external_quarantine_corpus(
                incident=inc,
                hypotheses=[h_good, h_no_time],
                turns=[t10, t12],
                max_step=None,
            )
            self.assertNotIn("MISSING_TIME_SHOULD_DROP", "\n".join(q_no_max))

            # 1d) R5 & R7 P0-01-D: Foreign `scenarioId`, foreign `runId`, AND non-int `"99"` / future step incidents MUST NOT pollute current historical quarantine corpus!
            inc_foreign_sc = _make_valid_incident(
                incident_id="incident-foreign",
                step_index=6,
                scenarioId="match-FOREIGN",
                raw_external_texts=["跨场景干扰词 目标通关"],
                external_evidence_by_id={"ext-for": "跨场景干扰词 目标通关"},
            )
            inc_foreign_run = _make_valid_incident(
                incident_id="incident-foreign-run",
                step_index=6,
                runId="run-FOREIGN",
                scenarioId="match-01",
                raw_external_texts=["跨运行干扰词 目标通关"],
                external_evidence_by_id={"ext-for-run": "跨运行干扰词 目标通关"},
            )
            inc_nonint_step = _make_valid_incident(
                incident_id="incident-nonint-step",
                step_index=6,
                raw_external_texts=["非法步号干扰词 目标通关"],
                external_evidence_by_id={"ext-nonint": "非法步号干扰词 目标通关"},
            )
            inc_nonint_step["stepIndex"] = "99"
            t12_clean_goal = _make_turn(step_index=12, img_path=img, probe_hypothesis_id="hyp-good-1", effective_goal="完成当前抽象区域的目标通关。")
            res_foreign_ok = export_epistemic_flywheel_streams(
                turns=[t10, t12_clean_goal],
                incidents=[inc_foreign_sc, inc_foreign_run, inc_nonint_step, inc],
                hypotheses=[h_good],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                run_id="run-MAIN",
                scenario_id="match-01",
                out_dir=root / "adv03_foreign_sc_clean",
            )
            self.assertEqual(res_foreign_ok["stream_b_detached_count"], 1, res_foreign_ok)

            # 2) R4 P0-01-D: Earlier incident (step 6) exclusive canary `PRIOR_INC_CANARY_55` leaked in step 12 workingMemory -> CAUGHT via trajectory-wide causal quarantine!
            t6 = _make_turn(step_index=6, img_path=img)
            inc_prior = _make_valid_incident(
                incident_id="incident-00",
                step_index=6,
                raw_external_texts=["先前外部攻略提及独有词 PRIOR_INC_CANARY_55。"],
                external_evidence_by_id={"ext-doc-0": "先前外部攻略提及独有词 PRIOR_INC_CANARY_55。"},
            )
            t12_prior_leak = _make_turn(
                step_index=12,
                img_path=img,
                probe_hypothesis_id="hyp-good-1",
                wm_digest="Tracked Memory Facts:\n- (general) native_note: PRIOR_INC_CANARY_55",
            )
            res_pl = export_epistemic_flywheel_streams(
                turns=[t6, t10, t12_prior_leak],
                incidents=[inc_prior, inc],
                hypotheses=[h_good],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_prior_leak",
            )
            self.assertEqual(res_pl["stream_b_detached_count"], 0, res_pl)
            self.assertTrue(
                any("PRIOR_INC_CANARY_55".lower() in str(d.get("detail")).lower() for d in res_pl["rejected_details"]),
                res_pl["rejected_details"],
            )

            # 4) R10 P0-01-D Pre-Dedup Raw Historical Turn Quarantine:
            # Two colliding duplicate non-probe turns at `stepIndex=11` carrying `toolScratchpad` with `"QZXV731"`
            # are dropped from deduplicated `scope_turns_step`, yet MUST still enter Stream B SFT & Detached DPO quarantine!
            t11_dup_ext_a = _make_turn(
                step_index=11,
                img_path=img,
                receipt_id="disp-s11-dup-q-a",
                toolScratchpad=[{"tool": "epistemic.search", "snippet": "secret route code QZXV731 unlocks gate"}],
            )
            t11_dup_ext_b = _make_turn(
                step_index=11,
                img_path=img,
                receipt_id="disp-s11-dup-q-b",
                toolScratchpad=[{"tool": "epistemic.search", "snippet": "duplicate step collision note"}],
            )
            t13_probe_clean = _make_turn(
                step_index=13,
                img_path=img,
                receipt_id="disp-s13-q",
                probe_hypothesis_id="hyp-q-13",
            )
            inc_q = _make_valid_incident(incident_id="incident-q", step_index=10)
            hyp_q_good = _make_valid_hypothesis(
                hypothesis_id="hyp-q-13",
                incident_id="incident-q",
                probe_step_index=13,
                decision_step_index=13,
            )
            hyp_q_bad = _make_valid_hypothesis(
                hypothesis_id="hyp-q-bad",
                incident_id="incident-q",
                status="falsified",
                probe_step_index=13,
                decision_step_index=13,
                probe_action={"op": "click", "ref": "e2"},
            )
            pr_q = _make_valid_proof(
                proof_id="proof-q-13",
                incident_id="incident-q",
                hypothesis_id="hyp-q-13",
                step_index=13,
                dispatchReceiptRefs=["disp-s13-q"],
                beforeEvidenceRefs=["s10-before", "s13-before"],
                afterEvidenceRefs=["s13-after"],
                verifiedMilestone=_make_valid_milestone(
                    milestone_id="ms-q-13",
                    incident_id="incident-q",
                    impasse_sig="fp:incident-q",
                    step_index=13,
                ),
                recoveryEvent=_make_valid_recovery_event(
                    recovery_event_id="rec-q-13",
                    incident_id="incident-q",
                    impasse_sig="fp:incident-q",
                    step_index=13,
                ),
                verifiedMilestoneId="ms-q-13",
                recoveryEventId="rec-q-13",
            )
            # Positive control: duplicate step-11 turns exist, probe turn does NOT leak `"QZXV731"` -> BOTH SFT & DPO emit `1`!
            res_q_ok = export_epistemic_flywheel_streams(
                turns=[t10, t11_dup_ext_a, t11_dup_ext_b, t13_probe_clean],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r10_prededup_q_ok",
            )
            self.assertEqual(res_q_ok["stream_b_detached_count"], 1, res_q_ok)
            self.assertEqual(res_q_ok["stream_b_detached_dpo_count"], 1, res_q_ok)

            # Single-variable leak: ONLY inject `"QZXV731"` into probe turn's `effectiveGoal` -> REJECTED!
            t13_probe_leak = copy.deepcopy(t13_probe_clean)
            t13_probe_leak["effectiveGoal"] = "使用秘钥 QZXV731 完成当前主要通关目标。"
            res_q_leak = export_epistemic_flywheel_streams(
                turns=[t10, t11_dup_ext_a, t11_dup_ext_b, t13_probe_leak],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r10_prededup_q_leak",
            )
            self.assertEqual(res_q_leak["stream_b_detached_count"], 0, res_q_leak)
            self.assertEqual(res_q_leak["stream_b_detached_dpo_count"], 0, res_q_leak)
            self.assertTrue(
                any("qzxv731" in str(d.get("detail")).lower() for d in res_q_leak["rejected_details"]),
                res_q_leak["rejected_details"],
            )

            # 4b) R20 P0-03: Historical `toolScratchpad` dict or nested list containing `10**5000` alongside `"secret route code QZXV731"`
            # MUST preserve `"QZXV731"` in quarantine (NEVER collapse container to `<dict:len=3>` / `<list:len=2>`!),
            # while cyclic / unrecoverable containers MUST flag `invalid_required=True` and fail closed Stream B!
            t11_sp_dict_big = _make_turn(
                step_index=11,
                img_path=img,
                receipt_id="disp-s11-sp-dict-big",
                tool_scratchpad=[
                    {
                        "tool": "epistemic.search",
                        "snippet": "secret route code QZXV731",
                        "extra": 10**5000,
                    }
                ],
            )
            res_sp_dict_big_ok = export_epistemic_flywheel_streams(
                turns=[t10, t11_sp_dict_big, t13_probe_clean],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r20_sp_dict_big_ok",
            )
            self.assertEqual(res_sp_dict_big_ok["stream_b_detached_count"], 1, res_sp_dict_big_ok)
            self.assertEqual(res_sp_dict_big_ok["stream_b_detached_dpo_count"], 1, res_sp_dict_big_ok)

            res_sp_dict_big_leak = export_epistemic_flywheel_streams(
                turns=[t10, t11_sp_dict_big, t13_probe_leak],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r20_sp_dict_big_leak",
            )
            self.assertEqual(res_sp_dict_big_leak["stream_b_detached_count"], 0, res_sp_dict_big_leak)
            self.assertEqual(res_sp_dict_big_leak["stream_b_detached_dpo_count"], 0, res_sp_dict_big_leak)
            self.assertTrue(
                any("qzxv731" in str(d.get("detail")).lower() for d in res_sp_dict_big_leak["rejected_details"]),
                res_sp_dict_big_leak["rejected_details"],
            )

            t11_sp_list_big = _make_turn(
                step_index=11,
                img_path=img,
                receipt_id="disp-s11-sp-list-big",
                tool_scratchpad=[["secret route code QZXV731", 10**5000]],
            )
            res_sp_list_big_leak = export_epistemic_flywheel_streams(
                turns=[t10, t11_sp_list_big, t13_probe_leak],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r20_sp_list_big_leak",
            )
            self.assertEqual(res_sp_list_big_leak["stream_b_detached_count"], 0, res_sp_list_big_leak)
            self.assertEqual(res_sp_list_big_leak["stream_b_detached_dpo_count"], 0, res_sp_list_big_leak)
            self.assertTrue(
                any("qzxv731" in str(d.get("detail")).lower() for d in res_sp_list_big_leak["rejected_details"]),
                res_sp_list_big_leak["rejected_details"],
            )

            cyc_sp: dict = {"snippet": "secret route code QZXV731"}
            cyc_sp["self"] = cyc_sp
            t11_sp_cyclic = _make_turn(
                step_index=11,
                img_path=img,
                receipt_id="disp-s11-sp-cyc",
                tool_scratchpad=[cyc_sp],
            )
            q_cyc_frags, q_cyc_inv = collect_complete_external_quarantine_corpus(
                incident=inc_q,
                hypotheses=[hyp_q_good],
                turns=[t10, t11_sp_cyclic, t13_probe_clean],
                max_step=13,
                return_invalid=True,
            )
            self.assertTrue(q_cyc_inv, (q_cyc_frags, q_cyc_inv))
            self.assertTrue(any("QZXV731" in x for x in q_cyc_frags), q_cyc_frags)
            res_sp_cyclic = export_epistemic_flywheel_streams(
                turns=[t10, t11_sp_cyclic, t13_probe_clean],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r20_sp_cyclic",
            )
            self.assertEqual(res_sp_cyclic["stream_b_detached_count"], 0, res_sp_cyclic)
            self.assertEqual(res_sp_cyclic["stream_b_detached_dpo_count"], 0, res_sp_cyclic)
            self.assertTrue(
                any(d.get("reason") == "missing_or_invalid_external_quarantine_corpus" for d in res_sp_cyclic["rejected_details"]),
                res_sp_cyclic["rejected_details"],
            )

            # 4c) R21 P1-E: Oversized int diagnostic placeholder (`<oversized_int:sign=+,bits=...>`) MUST NOT pollute quarantine text!
            # External `toolScratchpad` has `"extra": 10**5000` (NO `"+"` in real external text), clean goal contains `"+"` -> ACCEPTED (`1/1`)!
            t13_probe_plus_clean = copy.deepcopy(t13_probe_clean)
            t13_probe_plus_clean["effectiveGoal"] = "按 机关按钮A+机关按钮B 顺序完成当前主要通关目标。"
            res_sp_plus_ok = export_epistemic_flywheel_streams(
                turns=[t10, t11_sp_dict_big, t13_probe_plus_clean],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r21_p1e_plus_ok",
            )
            self.assertEqual(res_sp_plus_ok["stream_b_detached_count"], 1, res_sp_plus_ok)
            self.assertEqual(res_sp_plus_ok["stream_b_detached_dpo_count"], 1, res_sp_plus_ok)

            # 4c-ii) R22 P1-E: Tiered oversized integer admission (`2**53`, `73194200670000000000`, `10**20`, `10**400`, `10**5000`):
            # NEVER rely on `json.dumps` failing! ALL integers `> _MAX_EXACT_SAFE_INT` MUST be omitted from `ext_quarantine`
            # (with ZERO `<oversized_int:...>` placeholders), while `"secret route code QZXV731"` stays quarantined!
            for tier_lbl, tier_val, forbidden_num_frag in (
                ("2p53", 2**53, "9007199254740992"),
                ("7319_big", 73194200670000000000, "7319"),
                ("10p20", 10**20, "100000000000000000000"),
                ("10p400", 10**400, "10000000000"),
                ("10p5000", 10**5000, "oversized_int"),
            ):
                t11_tier = _make_turn(
                    step_index=11,
                    img_path=img,
                    receipt_id=f"disp-s11-tier-{tier_lbl}",
                    tool_scratchpad=[{"tool": "epistemic.search", "snippet": "secret route code QZXV731", "extra": tier_val}],
                )
                q_tier, q_tier_inv = collect_complete_external_quarantine_corpus(
                    incident=inc_q,
                    hypotheses=[hyp_q_good],
                    turns=[t10, t11_tier, t13_probe_clean],
                    max_step=13,
                    return_invalid=True,
                )
                self.assertFalse(q_tier_inv, f"tier/{tier_lbl}: inv=True")
                self.assertTrue(any("QZXV731" in x for x in q_tier), f"tier/{tier_lbl}: {q_tier}")
                self.assertFalse(any(forbidden_num_frag in x for x in q_tier), f"tier/{tier_lbl}: {q_tier}")
                self.assertFalse(any("<oversized_int" in x for x in q_tier), f"tier/{tier_lbl}: {q_tier}")
            # End-to-end positive control: `73194200670000000000` in `toolScratchpad` MUST NOT falsely reject clean goal containing `"7319"`!
            t11_7319_big = _make_turn(
                step_index=11,
                img_path=img,
                receipt_id="disp-s11-7319-big",
                tool_scratchpad=[{"tool": "epistemic.search", "snippet": "secret route code QZXV731", "extra": 73194200670000000000}],
            )
            t13_goal_7319 = copy.deepcopy(t13_probe_clean)
            t13_goal_7319["effectiveGoal"] = "按编号 7319 完成当前主要通关目标。"
            res_7319_ok = export_epistemic_flywheel_streams(
                turns=[t10, t11_7319_big, t13_goal_7319],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r22_p1e_7319_ok",
            )
            self.assertEqual(res_7319_ok["stream_b_detached_count"], 1, res_7319_ok)
            self.assertEqual(res_7319_ok["stream_b_detached_dpo_count"], 1, res_7319_ok)

            # 4d) R21/R22 P0-B: External `memoryNotesWritten` where `"QZXV731"` appears ONLY in `memoryNotesWritten[0]["key"]`
            # alongside `"extra": 10**5000`, PLUS conflicting `origin`, dynamic extension key name, and rejected-side-only DPO leak!
            t11_mem_key_ext = _make_turn(
                step_index=11,
                img_path=img,
                receipt_id="disp-s11-mem-key",
                memory_notes=[
                    {
                        "key": "QZXV731",
                        "scope": "general",
                        "fact": "ordinary hint",
                        "extra": 10**5000,
                        "provenance": {"origin": "external_hypothesis"},
                    }
                ],
            )
            res_mem_key_ok = export_epistemic_flywheel_streams(
                turns=[t10, t11_mem_key_ext, t13_probe_clean],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r21_p0b_mem_key_ok",
            )
            self.assertEqual(res_mem_key_ok["stream_b_detached_count"], 1, res_mem_key_ok)
            self.assertEqual(res_mem_key_ok["stream_b_detached_dpo_count"], 1, res_mem_key_ok)

            res_mem_key_leak = export_epistemic_flywheel_streams(
                turns=[t10, t11_mem_key_ext, t13_probe_leak],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r21_p0b_mem_key_leak",
            )
            self.assertEqual(res_mem_key_leak["stream_b_detached_count"], 0, res_mem_key_leak)
            self.assertEqual(res_mem_key_leak["stream_b_detached_dpo_count"], 0, res_mem_key_leak)
            self.assertTrue(
                any("qzxv731" in str(d.get("detail")).lower() for d in res_mem_key_leak["rejected_details"]),
                res_mem_key_leak["rejected_details"],
            )

            # (P0-B-1) Conflicting top-level `origin: "external_hypothesis"` + nested `provenance.origin: "game_observation"`
            # MUST NOT early-return as trusted: extracts `"QZXV731"`, marks `invalid_required=True`, and rejects Stream B SFT & DPO!
            t11_mem_conf_orig = _make_turn(
                step_index=11,
                img_path=img,
                receipt_id="disp-s11-mem-conf-orig",
                memory_notes=[
                    {
                        "key": "QZXV731",
                        "scope": "general",
                        "fact": "ordinary hint",
                        "origin": "external_hypothesis",
                        "provenance": {"origin": "game_observation"},
                    }
                ],
            )
            q_conf_orig, q_conf_inv = collect_complete_external_quarantine_corpus(
                incident=inc_q,
                hypotheses=[hyp_q_good],
                turns=[t10, t11_mem_conf_orig, t13_probe_leak],
                max_step=13,
                return_invalid=True,
            )
            self.assertTrue(q_conf_inv, (q_conf_orig, q_conf_inv))
            self.assertTrue(any("QZXV731" in x for x in q_conf_orig), q_conf_orig)
            res_mem_conf_orig = export_epistemic_flywheel_streams(
                turns=[t10, t11_mem_conf_orig, t13_probe_leak],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r22_p0b_conf_orig",
            )
            self.assertEqual(res_mem_conf_orig["stream_b_detached_count"], 0, res_mem_conf_orig)
            self.assertEqual(res_mem_conf_orig["stream_b_detached_dpo_count"], 0, res_mem_conf_orig)

            # (P0-B-2) Dynamic extension field KEY name carrying `"QZXV731"` MUST be quarantined!
            t11_mem_dyn_key = _make_turn(
                step_index=11,
                img_path=img,
                receipt_id="disp-s11-mem-dyn-key",
                memory_notes=[
                    {
                        "key": "ordinary_key",
                        "scope": "general",
                        "fact": "ordinary hint",
                        "QZXV731": "ordinary_val",
                        "provenance": {"origin": "external_hypothesis"},
                    }
                ],
            )
            res_mem_dyn_key_leak = export_epistemic_flywheel_streams(
                turns=[t10, t11_mem_dyn_key, t13_probe_leak],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r22_p0b_dyn_key_leak",
            )
            self.assertEqual(res_mem_dyn_key_leak["stream_b_detached_count"], 0, res_mem_dyn_key_leak)
            self.assertEqual(res_mem_dyn_key_leak["stream_b_detached_dpo_count"], 0, res_mem_dyn_key_leak)
            self.assertTrue(
                any("qzxv731" in str(d.get("detail")).lower() for d in res_mem_dyn_key_leak["rejected_details"]),
                res_mem_dyn_key_leak["rejected_details"],
            )

            # (P0-B-3) Rejected-side-only DPO leak from external memory `key="QZXV731"`:
            # Chosen side is clean (`stream_b_detached_count == 1`), rejected side uses executable `type(ref="e3", text="QZXV731")` -> `stream_b_detached_dpo_count == 0`!
            t13_probe_qzx_tb = copy.deepcopy(t13_probe_clean)
            t13_probe_qzx_tb["observationBefore"]["elements"].append(
                {
                    "ref": "e3",
                    "source": "dom",
                    "role": "input",
                    "name": "输入框",
                    "disabled": False,
                    "readonly": False,
                    "focused": True,
                    "zone": "center_stage",
                    "bbox": {"x": 400, "y": 400, "width": 160, "height": 40},
                }
            )
            hyp_q_bad_qzx_rj = copy.deepcopy(hyp_q_bad)
            hyp_q_bad_qzx_rj["probeAction"] = {"op": "type", "ref": "e3", "text": "QZXV731"}
            res_mem_rj_only = export_epistemic_flywheel_streams(
                turns=[t10, t11_mem_key_ext, t13_probe_qzx_tb],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad_qzx_rj],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r22_p0b_rj_only_dpo",
            )
            self.assertEqual(res_mem_rj_only["stream_b_detached_count"], 1, res_mem_rj_only)
            self.assertEqual(res_mem_rj_only["stream_b_detached_dpo_count"], 0, res_mem_rj_only)
            self.assertTrue(
                any("qzxv731" in str(d.get("detail")).lower() for d in res_mem_rj_only["rejected_details"]),
                res_mem_rj_only["rejected_details"],
            )

            # (R23 P0-B-4) Safe numeric dynamic field (`"routeCode": 73194206`) on external memory note alongside oversized int `10**5000`:
            # MUST include `"73194206"` in quarantine (still omitting `10**5000`), retain clean positive (`1`/`1`),
            # reject SFT leak (`0`/`0`), AND reject rejected-only DPO leak (`1`/`0`)!
            t11_mem_num_ext = _make_turn(
                step_index=11,
                img_path=img,
                receipt_id="disp-s11-mem-num-ext",
                memory_notes=[
                    {
                        "origin": "external_hypothesis",
                        "key": "ordinary_key",
                        "scope": "general",
                        "fact": "ordinary hint",
                        "routeCode": 73194206,
                        "bigIgnored": 10**5000,
                    }
                ],
            )
            q_num_corp, q_num_inv = collect_complete_external_quarantine_corpus(
                incident=inc_q,
                hypotheses=[hyp_q_good],
                turns=[t10, t11_mem_num_ext, t13_probe_clean],
                max_step=13,
                return_invalid=True,
            )
            self.assertFalse(q_num_inv, (q_num_corp, q_num_inv))
            self.assertIn("73194206", q_num_corp, q_num_corp)
            self.assertFalse(any("oversized_int" in x for x in q_num_corp), q_num_corp)
            res_mem_num_ok = export_epistemic_flywheel_streams(
                turns=[t10, t11_mem_num_ext, t13_probe_clean],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r23_p0b_num_ok",
            )
            self.assertEqual(res_mem_num_ok["stream_b_detached_count"], 1, res_mem_num_ok)
            self.assertEqual(res_mem_num_ok["stream_b_detached_dpo_count"], 1, res_mem_num_ok)

            t13_probe_leak_num = copy.deepcopy(t13_probe_clean)
            t13_probe_leak_num["effectiveGoal"] = "前往编号 73194206 对应节点继续探索。"
            res_mem_num_sft_leak = export_epistemic_flywheel_streams(
                turns=[t10, t11_mem_num_ext, t13_probe_leak_num],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r23_p0b_num_sft_leak",
            )
            self.assertEqual(res_mem_num_sft_leak["stream_b_detached_count"], 0, res_mem_num_sft_leak)
            self.assertEqual(res_mem_num_sft_leak["stream_b_detached_dpo_count"], 0, res_mem_num_sft_leak)
            self.assertTrue(
                any("73194206" in str(d.get("detail")) for d in res_mem_num_sft_leak["rejected_details"]),
                res_mem_num_sft_leak["rejected_details"],
            )

            hyp_q_bad_num_rj = copy.deepcopy(hyp_q_bad)
            hyp_q_bad_num_rj["probeAction"] = {"op": "type", "ref": "e3", "text": "73194206"}
            res_mem_num_rj_only = export_epistemic_flywheel_streams(
                turns=[t10, t11_mem_num_ext, t13_probe_qzx_tb],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad_num_rj],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r23_p0b_num_rj_only",
            )
            self.assertEqual(res_mem_num_rj_only["stream_b_detached_count"], 1, res_mem_num_rj_only)
            self.assertEqual(res_mem_num_rj_only["stream_b_detached_dpo_count"], 0, res_mem_num_rj_only)
            self.assertTrue(
                any("73194206" in str(d.get("detail")) for d in res_mem_num_rj_only["rejected_details"]),
                res_mem_num_rj_only["rejected_details"],
            )

            # (R23 P0-B-5) Non-flat provenance metadata container (`provenance.derivedFrom = [{"text": "QZXV731"}]`)
            # MUST NOT be exempted: captures `"QZXV731"` into quarantine, retains clean positive (`1`/`1`),
            # rejects SFT leak (`0`/`0`), AND rejects rejected-only DPO leak (`1`/`0`), while flat `derivedFrom: ["ext-doc-1"]` stays valid!
            t11_mem_derived_obj = _make_turn(
                step_index=11,
                img_path=img,
                receipt_id="disp-s11-mem-derived-obj",
                memory_notes=[
                    {
                        "key": "ordinary_key",
                        "scope": "general",
                        "fact": "ordinary hint",
                        "provenance": {
                            "origin": "external_hypothesis",
                            "derivedFrom": [{"text": "QZXV731"}],
                        },
                    }
                ],
            )
            q_der_corp, q_der_inv = collect_complete_external_quarantine_corpus(
                incident=inc_q,
                hypotheses=[hyp_q_good],
                turns=[t10, t11_mem_derived_obj, t13_probe_clean],
                max_step=13,
                return_invalid=True,
            )
            self.assertFalse(q_der_inv, (q_der_corp, q_der_inv))
            self.assertTrue(any("QZXV731" in x for x in q_der_corp), q_der_corp)
            res_der_ok = export_epistemic_flywheel_streams(
                turns=[t10, t11_mem_derived_obj, t13_probe_clean],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r23_p0b_derived_ok",
            )
            self.assertEqual(res_der_ok["stream_b_detached_count"], 1, res_der_ok)
            self.assertEqual(res_der_ok["stream_b_detached_dpo_count"], 1, res_der_ok)

            res_der_sft_leak = export_epistemic_flywheel_streams(
                turns=[t10, t11_mem_derived_obj, t13_probe_leak],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r23_p0b_derived_sft_leak",
            )
            self.assertEqual(res_der_sft_leak["stream_b_detached_count"], 0, res_der_sft_leak)
            self.assertEqual(res_der_sft_leak["stream_b_detached_dpo_count"], 0, res_der_sft_leak)
            self.assertTrue(
                any("qzxv731" in str(d.get("detail")).lower() for d in res_der_sft_leak["rejected_details"]),
                res_der_sft_leak["rejected_details"],
            )

            res_der_rj_only = export_epistemic_flywheel_streams(
                turns=[t10, t11_mem_derived_obj, t13_probe_qzx_tb],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad_qzx_rj],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r23_p0b_derived_rj_only",
            )
            self.assertEqual(res_der_rj_only["stream_b_detached_count"], 1, res_der_rj_only)
            self.assertEqual(res_der_rj_only["stream_b_detached_dpo_count"], 0, res_der_rj_only)
            self.assertTrue(
                any("qzxv731" in str(d.get("detail")).lower() for d in res_der_rj_only["rejected_details"]),
                res_der_rj_only["rejected_details"],
            )

            t11_mem_derived_flat = _make_turn(
                step_index=11,
                img_path=img,
                receipt_id="disp-s11-mem-derived-flat",
                memory_notes=[
                    {
                        "key": "ordinary_key",
                        "scope": "general",
                        "fact": "ordinary hint",
                        "provenance": {
                            "origin": "external_hypothesis",
                            "derivedFrom": ["ext-doc-1"],
                        },
                    }
                ],
            )
            res_der_flat_ok = export_epistemic_flywheel_streams(
                turns=[t10, t11_mem_derived_flat, t13_probe_clean],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r23_p0b_derived_flat_ok",
            )
            self.assertEqual(res_der_flat_ok["stream_b_detached_count"], 1, res_der_flat_ok)
            self.assertEqual(res_der_flat_ok["stream_b_detached_dpo_count"], 1, res_der_flat_ok)

            # (R24 P0-B-6) `unverifiedExternalNotes` safe integer `73194206` (+ oversized int `10**5000` omitted)
            # AND non-dict memory container `[["ordinary", 73194206, 10**5000]]` — ALL 4 controls!
            hyp_q_unver_num = copy.deepcopy(hyp_q_good)
            hyp_q_unver_num["unverifiedExternalNotes"] = [{"routeCode": 73194206, "huge": 10**5000}]
            q_unv_corp, q_unv_inv = collect_complete_external_quarantine_corpus(
                incident=inc_q,
                hypotheses=[hyp_q_unver_num],
                turns=[t10, t13_probe_clean],
                max_step=13,
                return_invalid=True,
            )
            self.assertFalse(q_unv_inv, (q_unv_corp, q_unv_inv))
            self.assertIn("73194206", q_unv_corp, q_unv_corp)
            self.assertFalse(any("oversized_int" in x for x in q_unv_corp), q_unv_corp)
            res_unv_ok = export_epistemic_flywheel_streams(
                turns=[t10, t13_probe_clean],
                incidents=[inc_q],
                hypotheses=[hyp_q_unver_num, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r24_p0b_unv_ok",
            )
            self.assertEqual(res_unv_ok["stream_b_detached_count"], 1, res_unv_ok)
            self.assertEqual(res_unv_ok["stream_b_detached_dpo_count"], 1, res_unv_ok)
            res_unv_sft_leak = export_epistemic_flywheel_streams(
                turns=[t10, t13_probe_leak_num],
                incidents=[inc_q],
                hypotheses=[hyp_q_unver_num, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r24_p0b_unv_sft_leak",
            )
            self.assertEqual(res_unv_sft_leak["stream_b_detached_count"], 0, res_unv_sft_leak)
            self.assertEqual(res_unv_sft_leak["stream_b_detached_dpo_count"], 0, res_unv_sft_leak)
            self.assertTrue(
                any("73194206" in str(d.get("detail")) for d in res_unv_sft_leak["rejected_details"]),
                res_unv_sft_leak["rejected_details"],
            )
            res_unv_rj_only = export_epistemic_flywheel_streams(
                turns=[t10, t13_probe_qzx_tb],
                incidents=[inc_q],
                hypotheses=[hyp_q_unver_num, hyp_q_bad_num_rj],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r24_p0b_unv_rj_only",
            )
            self.assertEqual(res_unv_rj_only["stream_b_detached_count"], 1, res_unv_rj_only)
            self.assertEqual(res_unv_rj_only["stream_b_detached_dpo_count"], 0, res_unv_rj_only)
            self.assertTrue(
                any("73194206" in str(d.get("detail")) for d in res_unv_rj_only["rejected_details"]),
                res_unv_rj_only["rejected_details"],
            )

            t11_nondict_mem_num = _make_turn(
                step_index=11,
                img_path=img,
                receipt_id="disp-s11-nondict-mem-num",
                memory_notes=[["ordinary", 73194206, 10**5000]],  # type: ignore[list-item]
            )
            q_ndm_corp, q_ndm_inv = collect_complete_external_quarantine_corpus(
                incident=inc_q,
                hypotheses=[hyp_q_good],
                turns=[t10, t11_nondict_mem_num, t13_probe_clean],
                max_step=13,
                return_invalid=True,
            )
            self.assertFalse(q_ndm_inv, (q_ndm_corp, q_ndm_inv))
            self.assertIn("73194206", q_ndm_corp, q_ndm_corp)
            self.assertFalse(any("oversized_int" in x for x in q_ndm_corp), q_ndm_corp)
            res_ndm_ok = export_epistemic_flywheel_streams(
                turns=[t10, t11_nondict_mem_num, t13_probe_clean],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r24_p0b_ndm_ok",
            )
            self.assertEqual(res_ndm_ok["stream_b_detached_count"], 1, res_ndm_ok)
            self.assertEqual(res_ndm_ok["stream_b_detached_dpo_count"], 1, res_ndm_ok)
            res_ndm_sft_leak = export_epistemic_flywheel_streams(
                turns=[t10, t11_nondict_mem_num, t13_probe_leak_num],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r24_p0b_ndm_sft_leak",
            )
            self.assertEqual(res_ndm_sft_leak["stream_b_detached_count"], 0, res_ndm_sft_leak)
            self.assertEqual(res_ndm_sft_leak["stream_b_detached_dpo_count"], 0, res_ndm_sft_leak)
            res_ndm_rj_only = export_epistemic_flywheel_streams(
                turns=[t10, t11_nondict_mem_num, t13_probe_qzx_tb],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad_num_rj],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r24_p0b_ndm_rj_only",
            )
            self.assertEqual(res_ndm_rj_only["stream_b_detached_count"], 1, res_ndm_rj_only)
            self.assertEqual(res_ndm_rj_only["stream_b_detached_dpo_count"], 0, res_ndm_rj_only)

            # (R24 P0-B-7) Bare-string list-typed provenance metadata (`verificationProofIds: "QZXV731"`, `evidenceRefs: "QZXV731"`,
            # `derivedFrom: "QZXV731"`) MUST NOT be exempted -> collected into quarantine + ALL 4 controls!
            for bare_meta_k in ("verificationProofIds", "evidenceRefs", "derivedFrom"):
                t11_bare_meta = _make_turn(
                    step_index=11,
                    img_path=img,
                    receipt_id=f"disp-s11-bare-{bare_meta_k}",
                    memory_notes=[
                        {
                            "origin": "external_hypothesis",
                            "key": "ordinary_key",
                            "scope": "general",
                            "fact": "ordinary hint",
                            "provenance": {
                                "origin": "external_hypothesis",
                                bare_meta_k: "QZXV731",
                            },
                        }
                    ],
                )
                q_bm_corp, q_bm_inv = collect_complete_external_quarantine_corpus(
                    incident=inc_q,
                    hypotheses=[hyp_q_good],
                    turns=[t10, t11_bare_meta, t13_probe_clean],
                    max_step=13,
                    return_invalid=True,
                )
                self.assertFalse(q_bm_inv, f"{bare_meta_k}: {(q_bm_corp, q_bm_inv)}")
                self.assertIn("QZXV731", q_bm_corp, f"{bare_meta_k}: {q_bm_corp}")
                res_bm_ok = export_epistemic_flywheel_streams(
                    turns=[t10, t11_bare_meta, t13_probe_clean],
                    incidents=[inc_q],
                    hypotheses=[hyp_q_good, hyp_q_bad],
                    proofs=[pr_q],
                    match_summary=_clean_summary(),
                    out_dir=root / f"adv03_r24_p0b_bare_{bare_meta_k}_ok",
                )
                self.assertEqual(res_bm_ok["stream_b_detached_count"], 1, f"{bare_meta_k}/ok: {res_bm_ok}")
                self.assertEqual(res_bm_ok["stream_b_detached_dpo_count"], 1, f"{bare_meta_k}/ok: {res_bm_ok}")
                res_bm_sft = export_epistemic_flywheel_streams(
                    turns=[t10, t11_bare_meta, t13_probe_leak],
                    incidents=[inc_q],
                    hypotheses=[hyp_q_good, hyp_q_bad],
                    proofs=[pr_q],
                    match_summary=_clean_summary(),
                    out_dir=root / f"adv03_r24_p0b_bare_{bare_meta_k}_sft",
                )
                self.assertEqual(res_bm_sft["stream_b_detached_count"], 0, f"{bare_meta_k}/sft: {res_bm_sft}")
                self.assertEqual(res_bm_sft["stream_b_detached_dpo_count"], 0, f"{bare_meta_k}/sft: {res_bm_sft}")
                self.assertTrue(
                    any("qzxv731" in str(d.get("detail")).lower() for d in res_bm_sft["rejected_details"]),
                    f"{bare_meta_k}/sft: {res_bm_sft['rejected_details']}",
                )
                res_bm_rj = export_epistemic_flywheel_streams(
                    turns=[t10, t11_bare_meta, t13_probe_qzx_tb],
                    incidents=[inc_q],
                    hypotheses=[hyp_q_good, hyp_q_bad_qzx_rj],
                    proofs=[pr_q],
                    match_summary=_clean_summary(),
                    out_dir=root / f"adv03_r24_p0b_bare_{bare_meta_k}_rj",
                )
                self.assertEqual(res_bm_rj["stream_b_detached_count"], 1, f"{bare_meta_k}/rj: {res_bm_rj}")
                self.assertEqual(res_bm_rj["stream_b_detached_dpo_count"], 0, f"{bare_meta_k}/rj: {res_bm_rj}")
                self.assertTrue(
                    any("qzxv731" in str(d.get("detail")).lower() for d in res_bm_rj["rejected_details"]),
                    f"{bare_meta_k}/rj: {res_bm_rj['rejected_details']}",
                )

            # (R25 P0-B-8) Whitespace/empty-member lists in `verificationProofIds`, `evidenceRefs`, & `derivedFrom`
            # (`["QZXV731", "   "]`, `["QZXV731", ""]`, `["   ", "QZXV731"]`) MUST NOT be exempted -> ALL 4 controls!
            for ws_meta_k in ("verificationProofIds", "evidenceRefs", "derivedFrom"):
                for ws_tag, ws_val in (
                    ("tail_spaces", ["QZXV731", "   "]),
                    ("tail_empty", ["QZXV731", ""]),
                    ("head_spaces", ["   ", "QZXV731"]),
                ):
                    t11_ws_meta = _make_turn(
                        step_index=11,
                        img_path=img,
                        receipt_id=f"disp-s11-ws-{ws_meta_k}-{ws_tag}",
                        memory_notes=[
                            {
                                "origin": "external_hypothesis",
                                "key": "ordinary_key",
                                "scope": "general",
                                "fact": "ordinary hint",
                                "provenance": {
                                    "origin": "external_hypothesis",
                                    ws_meta_k: ws_val,
                                },
                            }
                        ],
                    )
                    q_ws_corp, q_ws_inv = collect_complete_external_quarantine_corpus(
                        incident=inc_q,
                        hypotheses=[hyp_q_good],
                        turns=[t10, t11_ws_meta, t13_probe_clean],
                        max_step=13,
                        return_invalid=True,
                    )
                    self.assertFalse(q_ws_inv, f"{ws_meta_k}/{ws_tag}: {(q_ws_corp, q_ws_inv)}")
                    self.assertIn("QZXV731", q_ws_corp, f"{ws_meta_k}/{ws_tag}: {q_ws_corp}")
                    res_ws_ok = export_epistemic_flywheel_streams(
                        turns=[t10, t11_ws_meta, t13_probe_clean],
                        incidents=[inc_q],
                        hypotheses=[hyp_q_good, hyp_q_bad],
                        proofs=[pr_q],
                        match_summary=_clean_summary(),
                        out_dir=root / f"adv03_r25_p0b_ws_{ws_meta_k}_{ws_tag}_ok",
                    )
                    self.assertEqual(res_ws_ok["stream_b_detached_count"], 1, f"{ws_meta_k}/{ws_tag}/ok: {res_ws_ok}")
                    self.assertEqual(res_ws_ok["stream_b_detached_dpo_count"], 1, f"{ws_meta_k}/{ws_tag}/ok: {res_ws_ok}")
                    res_ws_sft = export_epistemic_flywheel_streams(
                        turns=[t10, t11_ws_meta, t13_probe_leak],
                        incidents=[inc_q],
                        hypotheses=[hyp_q_good, hyp_q_bad],
                        proofs=[pr_q],
                        match_summary=_clean_summary(),
                        out_dir=root / f"adv03_r25_p0b_ws_{ws_meta_k}_{ws_tag}_sft",
                    )
                    self.assertEqual(res_ws_sft["stream_b_detached_count"], 0, f"{ws_meta_k}/{ws_tag}/sft: {res_ws_sft}")
                    self.assertEqual(res_ws_sft["stream_b_detached_dpo_count"], 0, f"{ws_meta_k}/{ws_tag}/sft: {res_ws_sft}")
                    self.assertTrue(
                        any("qzxv731" in str(d.get("detail")).lower() for d in res_ws_sft["rejected_details"]),
                        f"{ws_meta_k}/{ws_tag}/sft: {res_ws_sft['rejected_details']}",
                    )
                    res_ws_rj = export_epistemic_flywheel_streams(
                        turns=[t10, t11_ws_meta, t13_probe_qzx_tb],
                        incidents=[inc_q],
                        hypotheses=[hyp_q_good, hyp_q_bad_qzx_rj],
                        proofs=[pr_q],
                        match_summary=_clean_summary(),
                        out_dir=root / f"adv03_r25_p0b_ws_{ws_meta_k}_{ws_tag}_rj",
                    )
                    self.assertEqual(res_ws_rj["stream_b_detached_count"], 1, f"{ws_meta_k}/{ws_tag}/rj: {res_ws_rj}")
                    self.assertEqual(res_ws_rj["stream_b_detached_dpo_count"], 0, f"{ws_meta_k}/{ws_tag}/rj: {res_ws_rj}")
                    self.assertTrue(
                        any("qzxv731" in str(d.get("detail")).lower() for d in res_ws_rj["rejected_details"]),
                        f"{ws_meta_k}/{ws_tag}/rj: {res_ws_rj['rejected_details']}",
                    )

            # (R26 P0-B) Trusted-origin historical notes (`verified_external_learning` & `game_observation`) with malformed
            # list-typed provenance metadata (`verificationProofIds`/`evidenceRefs`/`derivedFrom`: `["QZXV731", "   "]`),
            # missing `verificationProofIds`, or `verificationProofIds: None` on `verified_external_learning` MUST NOT
            # take the trusted early-return -> falls through to quarantine extraction (ALL 4 controls + clean positive control)!
            for tr_tag, tr_note in (
                (
                    "vel_bad_vids",
                    {
                        "origin": "verified_external_learning",
                        "key": "ordinary_key",
                        "scope": "general",
                        "fact": "ordinary hint",
                        "provenance": {
                            "origin": "verified_external_learning",
                            "verificationProofIds": ["QZXV731", "   "],
                        },
                    },
                ),
                (
                    "go_bad_evrefs",
                    {
                        "origin": "game_observation",
                        "key": "ordinary_key",
                        "scope": "general",
                        "fact": "ordinary hint",
                        "provenance": {
                            "origin": "game_observation",
                            "evidenceRefs": ["QZXV731", "   "],
                        },
                    },
                ),
                (
                    "go_bad_derived",
                    {
                        "origin": "game_observation",
                        "key": "ordinary_key",
                        "scope": "general",
                        "fact": "ordinary hint",
                        "provenance": {
                            "origin": "game_observation",
                            "derivedFrom": ["QZXV731", "   "],
                        },
                    },
                ),
                (
                    "vel_missing_vids",
                    {
                        "origin": "verified_external_learning",
                        "key": "ordinary_key",
                        "scope": "general",
                        "fact": "秘密暗号QZXV731",
                        "provenance": {"origin": "verified_external_learning"},
                    },
                ),
                (
                    "vel_none_vids",
                    {
                        "origin": "verified_external_learning",
                        "key": "ordinary_key",
                        "scope": "general",
                        "fact": "秘密暗号QZXV731",
                        "provenance": {
                            "origin": "verified_external_learning",
                            "verificationProofIds": None,
                        },
                    },
                ),
            ):
                t11_tr_bad = _make_turn(
                    step_index=11,
                    img_path=img,
                    receipt_id=f"disp-s11-r26-tr-{tr_tag}",
                    memory_notes=[tr_note],
                )
                q_tr_corp, q_tr_inv = collect_complete_external_quarantine_corpus(
                    incident=inc_q,
                    hypotheses=[hyp_q_good],
                    turns=[t10, t11_tr_bad, t13_probe_clean],
                    max_step=13,
                    return_invalid=True,
                )
                self.assertFalse(q_tr_inv, f"r26_p0b/{tr_tag}: {(q_tr_corp, q_tr_inv)}")
                self.assertTrue(any("QZXV731" in x for x in q_tr_corp), f"r26_p0b/{tr_tag}: {q_tr_corp}")
                res_tr_ok = export_epistemic_flywheel_streams(
                    turns=[t10, t11_tr_bad, t13_probe_clean],
                    incidents=[inc_q],
                    hypotheses=[hyp_q_good, hyp_q_bad],
                    proofs=[pr_q],
                    match_summary=_clean_summary(),
                    out_dir=root / f"adv03_r26_p0b_{tr_tag}_ok",
                )
                self.assertEqual(res_tr_ok["stream_b_detached_count"], 1, f"r26_p0b/{tr_tag}/ok: {res_tr_ok}")
                self.assertEqual(res_tr_ok["stream_b_detached_dpo_count"], 1, f"r26_p0b/{tr_tag}/ok: {res_tr_ok}")
                res_tr_sft = export_epistemic_flywheel_streams(
                    turns=[t10, t11_tr_bad, t13_probe_leak],
                    incidents=[inc_q],
                    hypotheses=[hyp_q_good, hyp_q_bad],
                    proofs=[pr_q],
                    match_summary=_clean_summary(),
                    out_dir=root / f"adv03_r26_p0b_{tr_tag}_sft",
                )
                self.assertEqual(res_tr_sft["stream_b_detached_count"], 0, f"r26_p0b/{tr_tag}/sft: {res_tr_sft}")
                self.assertEqual(res_tr_sft["stream_b_detached_dpo_count"], 0, f"r26_p0b/{tr_tag}/sft: {res_tr_sft}")
                self.assertTrue(
                    any("qzxv731" in str(d.get("detail")).lower() for d in res_tr_sft["rejected_details"]),
                    f"r26_p0b/{tr_tag}/sft: {res_tr_sft['rejected_details']}",
                )
                res_tr_rj = export_epistemic_flywheel_streams(
                    turns=[t10, t11_tr_bad, t13_probe_qzx_tb],
                    incidents=[inc_q],
                    hypotheses=[hyp_q_good, hyp_q_bad_qzx_rj],
                    proofs=[pr_q],
                    match_summary=_clean_summary(),
                    out_dir=root / f"adv03_r26_p0b_{tr_tag}_rj",
                )
                self.assertEqual(res_tr_rj["stream_b_detached_count"], 1, f"r26_p0b/{tr_tag}/rj: {res_tr_rj}")
                self.assertEqual(res_tr_rj["stream_b_detached_dpo_count"], 0, f"r26_p0b/{tr_tag}/rj: {res_tr_rj}")
                self.assertTrue(
                    any("qzxv731" in str(d.get("detail")).lower() for d in res_tr_rj["rejected_details"]),
                    f"r26_p0b/{tr_tag}/rj: {res_tr_rj['rejected_details']}",
                )
            # Positive control: clean `verified_external_learning` + valid `verificationProofIds: ["proof-01"]` does NOT pollute quarantine!
            t11_tr_clean = _make_turn(
                step_index=11,
                img_path=img,
                receipt_id="disp-s11-r26-tr-clean",
                memory_notes=[
                    {
                        "origin": "verified_external_learning",
                        "key": "verified_note_k",
                        "scope": "general",
                        "fact": "SAFE_TRUSTED_FACT_881",
                        "provenance": {
                            "origin": "verified_external_learning",
                            "verificationProofIds": ["proof-01"],
                        },
                    }
                ],
            )
            q_tr_clean, q_tr_clean_inv = collect_complete_external_quarantine_corpus(
                incident=inc_q,
                hypotheses=[hyp_q_good],
                turns=[t10, t11_tr_clean, t13_probe_clean],
                max_step=13,
                return_invalid=True,
            )
            self.assertFalse(q_tr_clean_inv, (q_tr_clean, q_tr_clean_inv))
            self.assertNotIn("SAFE_TRUSTED_FACT_881", q_tr_clean, q_tr_clean)
            self.assertNotIn("proof-01", q_tr_clean, q_tr_clean)

            # (R25/R26 P2-NEW-03) Non-list `trustedMemoryEntries` (`73194206`, `"bad_str"`, `10**5000`, AND explicit `None`)
            # MUST NOT raise `TypeError` or silently pass as `[]` — returns clean `malformed_trusted_memory_entries_type:` rejection!
            for tm_tag, bad_tm_val, exp_tm_frag in (
                ("int", 73194206, "malformed_trusted_memory_entries_type:"),
                ("str", "bad_str", "malformed_trusted_memory_entries_type:"),
                ("big_int", 10**5000, "malformed_trusted_memory_entries_type:"),
                ("explicit_none", None, "malformed_trusted_memory_entries_type:None"),
            ):
                t13_bad_tm = copy.deepcopy(t13_probe_clean)
                t13_bad_tm["trustedMemoryEntries"] = bad_tm_val
                res_bad_tm = export_epistemic_flywheel_streams(
                    turns=[t10, t13_bad_tm],
                    incidents=[inc_q],
                    hypotheses=[hyp_q_good, hyp_q_bad],
                    proofs=[pr_q],
                    match_summary=_clean_summary(),
                    out_dir=root / f"adv03_r26_p2_new03_{tm_tag}",
                )
                self.assertEqual(res_bad_tm["stream_b_detached_count"], 0, f"{tm_tag}: {res_bad_tm}")
                self.assertTrue(
                    any(exp_tm_frag in str(d.get("detail")) for d in res_bad_tm["rejected_details"]),
                    f"{tm_tag}: {res_bad_tm['rejected_details']}",
                )
            # Confirm omitted `trustedMemoryEntries` still exports cleanly!
            t13_omit_tm = copy.deepcopy(t13_probe_clean)
            t13_omit_tm.pop("trustedMemoryEntries", None)
            res_omit_tm = export_epistemic_flywheel_streams(
                turns=[t10, t13_omit_tm],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r26_p2_new03_omitted_ok",
            )
            self.assertEqual(res_omit_tm["stream_b_detached_count"], 1, res_omit_tm)
            self.assertEqual(res_omit_tm["stream_b_detached_dpo_count"], 1, res_omit_tm)

            # 4e) R21/R22 P1-D: Full structural cycle & depth walk across ALL nested dicts/lists (text+cyclic dict,
            # valid+cyclic dict in list, list<->dict mutual cycle, over-deep dict) vs non-cyclic shared DAG positive control!
            def _assert_p1d_rejected(tag_c: str, inc_c: dict, hyp_c: dict) -> None:
                res_c = export_epistemic_flywheel_streams(
                    turns=[t10, t13_probe_clean],
                    incidents=[inc_c],
                    hypotheses=[hyp_c, hyp_q_bad],
                    proofs=[pr_q],
                    match_summary=_clean_summary(),
                    out_dir=root / f"adv03_r22_p1d_{tag_c}",
                )
                self.assertEqual(res_c["stream_b_detached_count"], 0, f"exp/{tag_c}: {res_c}")
                self.assertTrue(
                    any("invalid_cyclic_or_too_deep_external_source" in str(d.get("detail")) for d in res_c["rejected_details"]),
                    f"exp/{tag_c}: {res_c['rejected_details']}",
                )
                rep_c = evaluate_detachment_reproduction(
                    arm_d_events=[
                        {
                            "eventId": "incident-q",
                            "gameId": "GAME_ALPHA",
                            "reproductionEligible": True,
                            "incident": inc_c,
                            "hypothesis": hyp_c,
                            "proof": pr_q,
                            "turn": t13_probe_clean,
                            "turns": [t10, t13_probe_clean],
                        }
                    ],
                    arm_e_attempts=[],
                    arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
                )
                self.assertEqual(rep_c["eligible_verified_arm_d_events"], 0, f"arm_d/{tag_c}: {rep_c}")
                self.assertTrue(
                    any("invalid_cyclic_or_too_deep_external_source" in str(x) for x in rep_c["ineligible_arm_d_details"]),
                    f"arm_d/{tag_c}: {rep_c['ineligible_arm_d_details']}",
                )

            # (i) Direct cyclic list in `hypothesis["rawExternalText"]`
            cyc_raw_ext: list = []
            cyc_raw_ext.append(cyc_raw_ext)
            hyp_q_cyc = copy.deepcopy(hyp_q_good)
            hyp_q_cyc["rawExternalText"] = cyc_raw_ext
            _assert_p1d_rejected("cyc_list", inc_q, hyp_q_cyc)

            # (ii) Valid text + cyclic dict inside `incident["externalEvidenceById"]["ext-doc-1"]`
            body_text_cyc: dict = {"text": "valid external evidence EXT_CYC_01"}
            body_text_cyc["body"] = body_text_cyc
            inc_q_text_cyc = copy.deepcopy(inc_q)
            inc_q_text_cyc["externalEvidenceById"]["ext-doc-1"] = body_text_cyc
            _assert_p1d_rejected("text_plus_cyc_dict", inc_q_text_cyc, hyp_q_good)

            # (iii) Valid string + cyclic dict inside `hypothesis["rawExternalText"]` list (`allow_dict_body_keys=False`)
            cyc_dict_only: dict = {}
            cyc_dict_only["self"] = cyc_dict_only
            hyp_q_valid_plus_cyc = copy.deepcopy(hyp_q_good)
            hyp_q_valid_plus_cyc["rawExternalText"] = ["valid external evidence EXT_CYC_02", cyc_dict_only]
            _assert_p1d_rejected("valid_plus_cyc_dict", inc_q, hyp_q_valid_plus_cyc)

            # (iv) List <-> Dict mutual cycle
            mut_d: dict = {"a": []}
            mut_d["a"].append(mut_d)
            hyp_q_mut = copy.deepcopy(hyp_q_good)
            hyp_q_mut["rawExternalText"] = ["valid external evidence EXT_CYC_03", mut_d]
            _assert_p1d_rejected("mutual_list_dict_cyc", inc_q, hyp_q_mut)

            # (v) Over-deep nested dict (depth 70 > 64) alongside valid text
            deep_body: dict = {"text": "valid external evidence EXT_DEEP_01"}
            cur_d: dict = deep_body
            for _ in range(70):
                nxt_d: dict = {}
                cur_d["n"] = nxt_d
                cur_d = nxt_d
            inc_q_deep = copy.deepcopy(inc_q)
            inc_q_deep["externalEvidenceById"]["ext-doc-1"] = deep_body
            _assert_p1d_rejected("over_deep_dict", inc_q_deep, hyp_q_good)

            # (vi) Positive control: non-cyclic shared DAG sub-object MUST PASS BOTH exporter (`1`) AND Arm D (`1`)!
            shared_sub = {"meta": "ok"}
            orig_doc1 = inc_q["externalEvidenceById"]["ext-doc-1"]
            orig_doc1_text = orig_doc1["text"] if isinstance(orig_doc1, dict) else str(orig_doc1)
            dag_body = {"text": orig_doc1_text, "a": shared_sub, "b": shared_sub}
            inc_q_dag = copy.deepcopy(inc_q)
            inc_q_dag["externalEvidenceById"]["ext-doc-1"] = dag_body
            res_dag_ok = export_epistemic_flywheel_streams(
                turns=[t10, t13_probe_clean],
                incidents=[inc_q_dag],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r22_p1d_dag_ok",
            )
            self.assertEqual(res_dag_ok["stream_b_detached_count"], 1, res_dag_ok)
            rep_dag_ok = evaluate_detachment_reproduction(
                arm_d_events=[
                    {
                        "eventId": "incident-q",
                        "gameId": "GAME_ALPHA",
                        "reproductionEligible": True,
                        "incident": inc_q_dag,
                        "hypothesis": hyp_q_good,
                        "proof": pr_q,
                        "turn": t13_probe_clean,
                        "turns": [t10, t13_probe_clean],
                    }
                ],
                arm_e_attempts=[],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
            )
            self.assertEqual(rep_dag_ok["eligible_verified_arm_d_events"], 1, rep_dag_ok)

            # 5) R11 P0-01-D: Duplicate-step historical turn with `workingMemoryDigest = "[External Evidence]:\n[epistemic.search] QZXV731"`
            # MUST NOT drop bracketed `[epistemic.search]` lines on section exit — directly assert `"QZXV731"` enters quarantine AND blocks leak!
            t11_wm_a = _make_turn(
                step_index=11,
                img_path=img,
                receipt_id="disp-s11-wm-a",
                workingMemoryDigest="[External Evidence]:\n[epistemic.search] QZXV731\n[Native Notes]:\nordinary local observation",
            )
            t11_wm_b = _make_turn(step_index=11, img_path=img, receipt_id="disp-s11-wm-b")
            wm_corpus, wm_inv = collect_complete_external_quarantine_corpus(
                incident=inc_q,
                hypotheses=[hyp_q_good],
                turns=[t10, t11_wm_a, t11_wm_b, t13_probe_clean],
                session_id="m13-sess-1",
                timeline_key="tl-main@ep0",
                max_step=13,
                return_invalid=True,
            )
            self.assertFalse(wm_inv)
            self.assertTrue(any("QZXV731" in item for item in wm_corpus), wm_corpus)
            res_wm_leak = export_epistemic_flywheel_streams(
                turns=[t10, t11_wm_a, t11_wm_b, t13_probe_leak],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                out_dir=root / "adv03_r11_wm_bracket_q_leak",
            )
            self.assertEqual(res_wm_leak["stream_b_detached_count"], 0, res_wm_leak)
            self.assertEqual(res_wm_leak["stream_b_detached_dpo_count"], 0, res_wm_leak)
            self.assertTrue(
                any("qzxv731" in str(d.get("detail")).lower() for d in res_wm_leak["rejected_details"]),
                res_wm_leak["rejected_details"],
            )

            # 6) R12 P1-02 Unreferenced Historical Turn Native Authorization Guard:
            # Adding an unreferenced historical turn at `stepIndex=9` with `observationBefore.visibleTextBlocks=[{"text": "QZXV731"}]`
            # and invalid/foreign scope (`runId=None`, `"   "`, `123`, `"run-OTHER"`, `scenarioId=None`) MUST NOT excuse `"QZXV731"`
            # in Stream B SFT / DPO OR in direct `collect_causal_native_observation_texts`!
            # Positive control: a valid same-run historical turn at `stepIndex=9` genuinely observing `"QZXV731"` DOES natively authorize it.
            t9_valid_same_run = _make_turn(
                step_index=9,
                img_path=img,
                receipt_id="disp-s9-valid",
                visible_texts=["QZXV731"],
                runId="run-MAIN",
                scenarioId="match-01",
            )
            res_t9_native_ok = export_epistemic_flywheel_streams(
                turns=[t9_valid_same_run, t10, t11_wm_a, t11_wm_b, t13_probe_leak],
                incidents=[inc_q],
                hypotheses=[hyp_q_good, hyp_q_bad],
                proofs=[pr_q],
                match_summary=_clean_summary(),
                run_id="run-MAIN",
                scenario_id="match-01",
                out_dir=root / "adv03_r12_t9_valid_native_ok",
            )
            self.assertEqual(res_t9_native_ok["stream_b_detached_count"], 1, res_t9_native_ok)
            self.assertEqual(res_t9_native_ok["stream_b_detached_dpo_count"], 1, res_t9_native_ok)

            for tag_t9, field_t9, bad_val_t9 in (
                ("none_run", "runId", None),
                ("blank_run", "runId", "   "),
                ("int_run", "runId", 123),
                ("other_run", "runId", "run-OTHER"),
                ("none_sc", "scenarioId", None),
            ):
                t9_bad = copy.deepcopy(t9_valid_same_run)
                t9_bad[field_t9] = bad_val_t9
                # Direct helper check: must exclude `t9_bad`!
                direct_nat = collect_causal_native_observation_texts(
                    [t9_bad, t10],
                    max_step=13,
                    timeline_epoch=0,
                    session_id="m13-sess-1",
                    timeline_id="tl-main",
                    run_id="run-MAIN",
                    scenario_id="match-01",
                )
                self.assertNotIn("QZXV731", direct_nat, f"direct {tag_t9} leaked into native obs: {direct_nat}")

                # Full exporter check: Stream B SFT & DPO MUST STILL reject `"QZXV731"`!
                res_t9_bad = export_epistemic_flywheel_streams(
                    turns=[t9_bad, t10, t11_wm_a, t11_wm_b, t13_probe_leak],
                    incidents=[inc_q],
                    hypotheses=[hyp_q_good, hyp_q_bad],
                    proofs=[pr_q],
                    match_summary=_clean_summary(),
                    run_id="run-MAIN",
                    scenario_id="match-01",
                    out_dir=root / f"adv03_r12_t9_bad_{tag_t9}",
                )
                self.assertEqual(res_t9_bad["stream_b_detached_count"], 0, f"{tag_t9}: {res_t9_bad}")
                self.assertEqual(res_t9_bad["stream_b_detached_dpo_count"], 0, f"{tag_t9}: {res_t9_bad}")
                self.assertTrue(
                    any("qzxv731" in str(d.get("detail")).lower() for d in res_t9_bad["rejected_details"]),
                    f"{tag_t9}: {res_t9_bad['rejected_details']}",
                )

            # 7) R13 P1-02 Unscoped/Default Path Non-Wildcard Native Authorization + Negative Step & Safe-Int Guard:
            # (a) Unscoped Arm D event with `t10(runId="R1")` + unreferenced historical `t9(runId="R2", text="QZXV731")` ->
            # `t10`'s `R1` unifies event scope so `t9(R2)` CANNOT authorize `"QZXV731"` in incident query (`eligible == 0`)!
            inc_q_r13 = _make_valid_incident(
                incident_id="inc-r13-p102",
                step_index=10,
                query_text="TITLE_ALPHA LOC_01 机关按钮A QZXV731 如何解锁障碍",
                grounded_terms=[
                    {"text": "TITLE_ALPHA", "origin": "observed_title", "evidenceRefs": ["s10"], "confidence": 0.95},
                    {"text": "LOC_01", "origin": "observed_ui", "evidenceRefs": ["s10"], "confidence": 0.92},
                    {"text": "机关按钮A", "origin": "observed_ui", "evidenceRefs": ["s10"], "confidence": 0.90},
                    {"text": "QZXV731", "origin": "observed_ui", "evidenceRefs": ["s10"], "confidence": 0.90},
                    {"text": "如何解锁障碍", "origin": "generic_question", "evidenceRefs": [], "confidence": 1.0},
                ],
            )
            hyp_q_r13 = _make_valid_hypothesis(incident_id="inc-r13-p102")
            pr_q_r13 = _make_valid_proof(
                incident_id="inc-r13-p102",
                resolved_impasse_signature="fp:inc-r13-p102",
            )
            t10_r1_has_q = _make_turn(
                step_index=10,
                img_path=img,
                runId="R1",
                visible_texts=["LOC_01 机关锁门尚未解锁 QZXV731", "提示：需要特定前置操作"],
            )
            t10_r1_no_q = _make_turn(step_index=10, img_path=img, runId="R1")
            t9_r2_has_q = _make_turn(step_index=9, img_path=img, runId="R2", visible_texts=["QZXV731"])
            # Positive control: `t10(R1)` itself observes `"QZXV731"` -> eligible == 1!
            rep_p102_ok = evaluate_detachment_reproduction(
                arm_d_events=[
                    {
                        "eventId": "inc-r13-p102",
                        "gameId": "GAME_ALPHA",
                        "reproductionEligible": True,
                        "matchSummary": _clean_summary(),
                        "incident": inc_q_r13,
                        "hypothesis": hyp_q_r13,
                        "proof": pr_q_r13,
                        "turn": t12,
                        "turns": [t10_r1_has_q, t12],
                    }
                ],
                arm_e_attempts=[],
                arm_d_summaries_by_session={("R1", "", "m13-sess-1"): _clean_summary()},
            )
            self.assertEqual(rep_p102_ok["eligible_verified_arm_d_events"], 1, rep_p102_ok)

            # Single-variable negative: `"QZXV731"` ONLY in foreign `t9(R2)` while `t10` has `R1` -> eligible == 0!
            inc_q_r13_gen = copy.deepcopy(inc_q_r13)
            inc_q_r13_gen["groundedTerms"][3] = {"text": "QZXV731", "origin": "observed_ui", "evidenceRefs": ["s9"], "confidence": 0.90}
            rep_p102_xrun = evaluate_detachment_reproduction(
                arm_d_events=[
                    {
                        "eventId": "inc-r13-p102",
                        "gameId": "GAME_ALPHA",
                        "reproductionEligible": True,
                        "matchSummary": _clean_summary(),
                        "incident": inc_q_r13_gen,
                        "hypothesis": hyp_q_r13,
                        "proof": pr_q_r13,
                        "turn": t12,
                        "turns": [t9_r2_has_q, t10_r1_no_q, t12],
                    }
                ],
                arm_e_attempts=[],
                arm_d_summaries_by_session={("R1", "", "m13-sess-1"): _clean_summary()},
            )
            self.assertEqual(rep_p102_xrun["eligible_verified_arm_d_events"], 0, rep_p102_xrun)

            # (b) Completely unscoped `collect_causal_native_observation_texts` (`run_id=None`, `scenario_id=None`)
            # MUST reject explicit `runId="R2"`, explicit `scenarioId="sc-OTHER"`, AND negative `stepIndex=-1`, AND raise on unsafe `max_step=2**53`!
            t9_sc_other_q = _make_turn(step_index=9, img_path=img, scenarioId="sc-OTHER", visible_texts=["QZXV731"])
            t_neg_has_q = _make_turn(step_index=-1, img_path=img, visible_texts=["QZXV731"])
            for tag_unsc, bad_hist_t in (
                ("unscoped_vs_r2", t9_r2_has_q),
                ("unscoped_vs_sc_other", t9_sc_other_q),
                ("negative_step", t_neg_has_q),
            ):
                nat_unsc = collect_causal_native_observation_texts(
                    [bad_hist_t, t10],
                    max_step=12,
                    timeline_epoch=0,
                    session_id="m13-sess-1",
                    timeline_id="tl-main",
                )
                self.assertNotIn("QZXV731", nat_unsc, f"{tag_unsc} leaked into unscoped native obs: {nat_unsc}")

                rep_unsc_bad = evaluate_detachment_reproduction(
                    arm_d_events=[
                        {
                            "eventId": "inc-r13-p102",
                            "gameId": "GAME_ALPHA",
                            "reproductionEligible": True,
                            "matchSummary": _clean_summary(),
                            "incident": inc_q_r13_gen,
                            "hypothesis": hyp_q_r13,
                            "proof": pr_q_r13,
                            "turn": t12,
                            "turns": [bad_hist_t, t10, t12],
                        }
                    ],
                    arm_e_attempts=[],
                    arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
                )
                self.assertEqual(rep_unsc_bad["eligible_verified_arm_d_events"], 0, f"{tag_unsc}: {rep_unsc_bad}")
            with self.assertRaises(ValueError):
                collect_causal_native_observation_texts([t10], max_step=2**53)

    def test_adv_04_zero_loss_action_safe_int_bounds_and_mandatory_receipt_identity(self) -> None:
        """[P0-02-D + P1-02] Exact float precision, safe integer bounds (`2**53` & `10**400` rejected with zero `OverflowError`), explicit `None` rejected, lossless `press_key.key`, and ALL 4 receipt identity fields mandatory."""
        self.assertNotEqual(
            _normalize_action_for_equality({"op": "click", "x": 100.00001, "y": 50.0}),
            _normalize_action_for_equality({"op": "click", "x": 100.00002, "y": 50.0}),
        )
        self.assertIsNone(_normalize_action_for_equality({"op": "click", "x": float("nan"), "y": 50.0}))
        self.assertIsNone(_normalize_action_for_equality({"op": "click", "x": float("inf"), "y": 50.0}))
        self.assertIsNone(_normalize_action_for_equality({"op": "click", "x": 2**53, "y": 50}))
        self.assertIsNone(_normalize_action_for_equality({"op": "click", "x": 10**400, "y": 50}))
        # [S6-05] Section 6 / P0-02-D: IEEE-754 float precision folding bounds (`2**53` & `2**53 + 1` as floats!) -> REJECTED!
        self.assertIsNone(_normalize_action_for_equality({"op": "click", "x": 9007199254740992.0, "y": 50.0}))
        self.assertIsNone(_normalize_action_for_equality({"op": "click", "x": 9007199254740993.0, "y": 50.0}))
        self.assertIsNone(_normalize_action_for_equality({"op": "click", "x": -9007199254740992.0, "y": 50.0}))
        self.assertIsNotNone(_normalize_action_for_equality({"op": "click", "x": 9007199254740991.0, "y": 50.0}))
        # R8 P0-02-D: Safe integer & domain bounds enforced inside `_req_exact_int` (`wait.ms`, `press_key.ms`, `scroll.deltaY`)!
        self.assertIsNone(_normalize_action_for_equality({"op": "wait", "ms": 2**53}))
        self.assertIsNone(_normalize_action_for_equality({"op": "wait", "ms": 30001}))
        self.assertIsNotNone(_normalize_action_for_equality({"op": "wait", "ms": 30000}))
        self.assertIsNone(_normalize_action_for_equality({"op": "press_key", "key": "Enter", "ms": 10**400}))
        self.assertIsNone(_normalize_action_for_equality({"op": "press_key", "key": "Enter", "ms": 10001}))
        self.assertIsNotNone(_normalize_action_for_equality({"op": "press_key", "key": "Enter", "ms": 10000}))
        self.assertIsNone(_normalize_action_for_equality({"op": "scroll", "deltaY": 2**53}))
        self.assertIsNone(_normalize_action_for_equality({"op": "scroll", "deltaY": 10001}))
        self.assertIsNotNone(_normalize_action_for_equality({"op": "scroll", "deltaY": -10000}))
        self.assertIsNone(_normalize_action_for_equality({"op": "click", "ref": "e1", "button": None}))
        self.assertNotEqual(
            _normalize_action_for_equality({"op": "press_key", "key": "Enter "}),
            _normalize_action_for_equality({"op": "press_key", "key": "Enter"}),
        )

        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "s12.png"
            _write_png(img)
            t12_base = _make_turn(step_index=12, img_path=img, probe_hypothesis_id="hyp-good-1")
            inc = _make_valid_incident()
            hyp = _make_valid_hypothesis()
            pr = _make_valid_proof()
            p_kw_12 = _auth_proof_kwargs([t12_base])
            self.assertTrue(
                verify_knowledge_proof_strict(
                    pr,
                    hypothesis=hyp,
                    incident=inc,
                    turn=t12_base,
                    **p_kw_12,
                )[0]
            )

            # Single-variable: empty `chosenPayload={}` -> REJECTED!
            t12_empty_cp = copy.deepcopy(t12_base)
            t12_empty_cp["chosenPayload"] = {}
            ok_ecp, r_ecp = verify_knowledge_proof_strict(pr, hypothesis=hyp, incident=inc, turn=t12_empty_cp, **_auth_proof_kwargs([t12_empty_cp]))
            self.assertFalse(ok_ecp)
            self.assertTrue(any("missing_or_malformed_chosen_payload" in r for r in r_ecp), r_ecp)

            # Single-variable: omitting ANY of the 4 receipt identity fields (`stepIndex`, `sessionId`, `timelineId`, `timelineEpoch`) -> REJECTED!
            for drop_k in ("stepIndex", "sessionId", "timelineId", "timelineEpoch"):
                t12_miss = copy.deepcopy(t12_base)
                del t12_miss["dispatchReceipt"][drop_k]
                ok_m, r_m = verify_knowledge_proof_strict(pr, hypothesis=hyp, incident=inc, turn=t12_miss, **_auth_proof_kwargs([t12_miss]))
                self.assertFalse(ok_m, f"Expected failure omitting receipt.{drop_k}: {r_m}")

    def test_adv_05_receipt_set_equality_pre_probe_schema_and_all_matched_signals(self) -> None:
        """[P0-02-A/B + Section 8] Same-count swapped receipt (2 probes `s11+s12`, swapping `s11` -> unrelated `s10`), empty `""` ref, `observationBefore={}`, early-only before ref, extra unregistered signal, and paired `resource_delta`."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "s12.png"
            _write_png(img)
            t10 = _make_turn(step_index=10, img_path=img)
            t11 = _make_turn(step_index=11, img_path=img, probe_hypothesis_id="hyp-good-1")
            t12 = _make_turn(step_index=12, img_path=img, probe_hypothesis_id="hyp-good-1")
            inc = _make_valid_incident()
            hyp_2 = _make_valid_hypothesis(probeAttempts=2, maximumProbes=2)
            pr_2ok = _make_valid_proof(dispatchReceiptRefs=["dispatch-s11", "dispatch-s12"])

            # Positive 2-probe baseline passes!
            res_2ok = export_epistemic_flywheel_streams(
                turns=[t10, t11, t12],
                incidents=[inc],
                hypotheses=[hyp_2],
                proofs=[pr_2ok],
                match_summary=_clean_summary(),
                out_dir=root / "adv05_2ok",
            )
            self.assertEqual(res_2ok["stream_b_detached_count"], 1, res_2ok)

            # 1) Section 8: Keep count == 2 == probeAttempts, ONLY swap `dispatch-s11` -> unrelated `dispatch-s10` (no `probeHypothesisId`) -> REJECTED!
            pr_swapped = _make_valid_proof(dispatchReceiptRefs=["dispatch-s10", "dispatch-s12"])
            res_sw = export_epistemic_flywheel_streams(
                turns=[t10, t11, t12],
                incidents=[inc],
                hypotheses=[hyp_2],
                proofs=[pr_swapped],
                match_summary=_clean_summary(),
                out_dir=root / "adv05_swap",
            )
            self.assertEqual(res_sw["stream_b_detached_count"], 0, res_sw)
            self.assertTrue(
                any("dispatch_receipt_missing_or_mismatched_hypothesis_id:dispatch-s10" in str(d.get("detail")) for d in res_sw["rejected_details"]),
                res_sw["rejected_details"],
            )

            # [S6-06] Section 6 / P0-02-A: Direct `verify_knowledge_proof_strict` single-variable mutations:
            # 2a) Valid receipt & valid proof, ONLY mismatch authoritative set (`{"dispatch-s11"}` vs `{"dispatch-s12"}`)!
            p_kw_12 = _auth_proof_kwargs([t10, t12])
            ok_mm_set, r_mm_set = verify_knowledge_proof_strict(
                _make_valid_proof(),
                hypothesis=_make_valid_hypothesis(),
                incident=inc,
                turn=t12,
                obs_index=p_kw_12["obs_index"],
                receipts_by_id=p_kw_12["receipts_by_id"],
                actual_dispatched_probe_count=1,
                actual_dispatched_probe_receipt_ids={"dispatch-s11"},
            )
            self.assertFalse(ok_mm_set)
            self.assertTrue(any("resolved_receipt_set_mismatch_actual_dispatched_probes" in r for r in r_mm_set), r_mm_set)

            # 2b) Duplicate entry, empty `""`, and whitespace-only `"   "` in `dispatchReceiptRefs` -> REJECTED!
            for tag_ref, bad_refs, exp_err in (
                ("empty", ["dispatch-s12", ""], "D_failed:empty_or_invalid_dispatch_receipt_ref"),
                ("ws", ["dispatch-s12", "   "], "D_failed:empty_or_invalid_dispatch_receipt_ref"),
                ("dup", ["dispatch-s12", "dispatch-s12"], "D_failed:duplicate_entries_in_dispatch_receipt_refs"),
            ):
                ok_br, r_br = verify_knowledge_proof_strict(
                    _make_valid_proof(dispatchReceiptRefs=bad_refs),
                    hypothesis=_make_valid_hypothesis(),
                    incident=inc,
                    turn=t12,
                    **p_kw_12,
                )
                self.assertFalse(ok_br, tag_ref)
                self.assertIn(exp_err, r_br, f"{tag_ref}: {r_br}")

            # 2c) Public `verify_knowledge_proof_strict` fails closed when `obs_index`, `receipts_by_id`, or `actual_dispatched_probe_receipt_ids` is omitted!
            for omit_k, exp_omit_err in (
                ("obs_index", "S_failed:missing_authoritative_obs_index"),
                ("receipts_by_id", "D_failed:missing_authoritative_receipts_index"),
                ("actual_dispatched_probe_receipt_ids", "D_failed:missing_authoritative_dispatched_probe_receipt_ids"),
            ):
                kw_omit = dict(p_kw_12)
                kw_omit[omit_k] = None
                ok_om, r_om = verify_knowledge_proof_strict(_make_valid_proof(), hypothesis=_make_valid_hypothesis(), incident=inc, turn=t12, **kw_omit)
                self.assertFalse(ok_om, omit_k)
                self.assertIn(exp_omit_err, r_om, f"{omit_k}: {r_om}")

            # 2d) R5 P0-02-A Blocking Counterexample: `s11-A` & `s11-B` colliding on `stepIndex=11` bound to `hyp-good-1` BEFORE dedup -> MUST taint & reject in BOTH exporter & Arm D!
            t11_a = _make_turn(step_index=11, img_path=img, probe_hypothesis_id="hyp-good-1", receipt_id="dispatch-s11-a")
            t11_b = _make_turn(step_index=11, img_path=img, probe_hypothesis_id="hyp-good-1", receipt_id="dispatch-s11-b")
            res_col_probe = export_epistemic_flywheel_streams(
                turns=[t10, t11_a, t11_b, t12],
                incidents=[inc],
                hypotheses=[_make_valid_hypothesis(probeAttempts=1)],
                proofs=[_make_valid_proof(dispatchReceiptRefs=["dispatch-s12"])],
                match_summary=_clean_summary(),
                out_dir=root / "adv05_s11_collide",
            )
            self.assertEqual(res_col_probe["stream_b_detached_count"], 0, res_col_probe)
            self.assertTrue(
                any("tainted_or_unresolvable_dispatched_probe_turn_for_hypothesis" in str(d.get("detail")) for d in res_col_probe["rejected_details"]),
                res_col_probe["rejected_details"],
            )
            rep_col_d = evaluate_detachment_reproduction(
                arm_d_events=[
                    {
                        "eventId": "incident-01",
                        "gameId": "GAME_ALPHA",
                        "reproductionEligible": True,
                        "matchSummary": _clean_summary(),
                        "incident": inc,
                        "hypothesis": _make_valid_hypothesis(probeAttempts=1),
                        "proof": _make_valid_proof(dispatchReceiptRefs=["dispatch-s12"]),
                        "turn": t12,
                        "turns": [t10, t11_a, t11_b, t12],
                    }
                ],
                arm_e_attempts=[],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
            )
            self.assertEqual(rep_col_d["eligible_verified_arm_d_events"], 0, rep_col_d)
            self.assertTrue(
                any("tainted_or_unresolvable_dispatched_probe_turn_for_hypothesis" in str(x) for x in rep_col_d["ineligible_arm_d_details"]),
                rep_col_d,
            )

            # 2e) R7 P0-02-A Micro-Edge: `receipts_by_id["dispatch-s12"]` points to a DIFFERENT probe turn executing `e2` while `turn` executes `e1` -> REJECTED!
            t12_alt_exec = _make_turn(
                step_index=12,
                img_path=img,
                probe_hypothesis_id="hyp-good-1",
                action={"op": "click", "ref": "e2"},
                receipt_id="dispatch-s12",
            )
            ok_rt_conf, r_rt_conf = verify_knowledge_proof_strict(
                _make_valid_proof(),
                hypothesis=_make_valid_hypothesis(),
                incident=inc,
                turn=t12,
                obs_index=p_kw_12["obs_index"],
                receipts_by_id={"dispatch-s12": t12_alt_exec},
                actual_dispatched_probe_count=1,
                actual_dispatched_probe_receipt_ids={"dispatch-s12"},
            )
            self.assertFalse(ok_rt_conf, r_rt_conf)
            self.assertIn("D_failed:primary_receipt_turn_conflicts_with_probe_turn:dispatch-s12", r_rt_conf)

            # 2f) R9 P0-02-A & P1-03 Micro-Edges:
            # (i) Secondary non-primary probe receipt turn `t11.runId="run-OTHER"` while primary `t12.runId="run-MAIN"` -> REJECTED!
            t11_main = _make_turn(step_index=11, img_path=img, probe_hypothesis_id="hyp-good-1", runId="run-MAIN", scenarioId="match-01")
            t12_main = _make_turn(step_index=12, img_path=img, probe_hypothesis_id="hyp-good-1", runId="run-MAIN", scenarioId="match-01")
            t10_main = _make_turn(step_index=10, img_path=img, runId="run-MAIN", scenarioId="match-01")
            self.assertTrue(
                verify_knowledge_proof_strict(
                    pr_2ok,
                    hypothesis=hyp_2,
                    incident=inc,
                    turn=t12_main,
                    run_id="run-MAIN",
                    scenario_id="match-01",
                    **_auth_proof_kwargs([t10_main, t11_main, t12_main]),
                )[0]
            )
            t11_other_run = copy.deepcopy(t11_main)
            t11_other_run["runId"] = "run-OTHER"
            ok_sec_run, r_sec_run = verify_knowledge_proof_strict(
                pr_2ok,
                hypothesis=hyp_2,
                incident=inc,
                turn=t12_main,
                run_id="run-MAIN",
                scenario_id="match-01",
                **_auth_proof_kwargs([t10_main, t11_other_run, t12_main]),
            )
            self.assertFalse(ok_sec_run, r_sec_run)
            self.assertIn("D_failed:dispatch_receipt_run_or_scenario_mismatch:dispatch-s11", r_sec_run)

            # (ii) Non-string `proofId=True` rejected by strict ID validation (`P1-03`)!
            pr_bool_pid = _make_valid_proof()
            pr_bool_pid["proofId"] = True
            ok_bpid, r_bpid = verify_knowledge_proof_strict(pr_bool_pid, hypothesis=_make_valid_hypothesis(), incident=inc, turn=t12, **p_kw_12)
            self.assertFalse(ok_bpid, r_bpid)
            self.assertIn("missing_proof_id", r_bpid)

            # 3) R4 P0-02-B: Empty `observationBefore={}` CANNOT prove prior negation -> REJECTED!
            t12_empty_ob = copy.deepcopy(t12)
            t12_empty_ob["observationBefore"] = {}
            ok_eob, r_eob = verify_knowledge_proof_strict(_make_valid_proof(), hypothesis=_make_valid_hypothesis(), incident=inc, turn=t12_empty_ob, **_auth_proof_kwargs([t12_empty_ob]))
            self.assertFalse(ok_eob)
            self.assertTrue(any("matched_signal_not_verified_by_obs_diff" in r for r in r_eob), r_eob)

            # 4) R4 P0-02-B: Early-only `beforeEvidenceRefs=["s10-before"]` omitting immediate pre-probe `s12-before` -> REJECTED!
            pr_early_before = _make_valid_proof(beforeEvidenceRefs=["s10-before"])
            ok_eb, r_eb = verify_knowledge_proof_strict(
                pr_early_before,
                hypothesis=_make_valid_hypothesis(),
                incident=inc,
                turn=t12,
                **p_kw_12,
            )
            self.assertFalse(ok_eb)
            self.assertIn("S_failed:missing_immediate_pre_probe_before_observation", r_eb)

            # [S6-07] Section 6 / P0-02-B: (5a) Unregistered 2nd signal, (5b) REGISTERED-but-unchanged 2nd signal, (5c) isolated invalid extra pre-registered signal keeping valid signal intact, (5d) closed `predicate` dict schema!
            pr_extra_sig = _make_valid_proof(
                matchedSignals=[
                    {"kind": "capability_unlocked", "capabilityKey": "gate_loc_01_open"},
                    {"kind": "capability_unlocked", "capabilityKey": "fake_unregistered_cap"},
                ]
            )
            ok_es, r_es = verify_knowledge_proof_strict(pr_extra_sig, hypothesis=_make_valid_hypothesis(), incident=inc, turn=t12, **p_kw_12)
            self.assertFalse(ok_es)
            self.assertTrue(any("unregistered_matched_signal" in r for r in r_es), r_es)

            t12_pred_unchanged = copy.deepcopy(t12)
            t12_pred_unchanged["observationBefore"]["predicates"]["pred_unchanged"] = False
            t12_pred_unchanged["observationAfter"]["predicates"]["pred_unchanged"] = False
            hyp_2sigs = _make_valid_hypothesis(
                expectedObservableSignal=[
                    {"kind": "capability_unlocked", "capabilityKey": "gate_loc_01_open"},
                    {"kind": "predicate_became_true", "predicate": {"kind": "pred_unchanged"}},
                ]
            )
            pr_2sigs = _make_valid_proof(
                matchedSignals=[
                    {"kind": "capability_unlocked", "capabilityKey": "gate_loc_01_open"},
                    {"kind": "predicate_became_true", "predicate": {"kind": "pred_unchanged"}},
                ]
            )
            ok_ru, r_ru = verify_knowledge_proof_strict(pr_2sigs, hypothesis=hyp_2sigs, incident=inc, turn=t12_pred_unchanged, **_auth_proof_kwargs([t10, t12_pred_unchanged]))
            self.assertFalse(ok_ru)
            self.assertIn("S_failed:matched_signal_not_verified_by_obs_diff:predicate_became_true", r_ru)
            self.assertFalse(any("unregistered_matched_signal" in r for r in r_ru), r_ru)

            # 5c) R7 Split Single-Variable Isolation (Astra R6 T1640-1647): KEEP original valid signal INTACT, ONLY append an invalid 2nd pre-registered signal!
            hyp_bad_exp = _make_valid_hypothesis(
                expectedObservableSignal=[
                    {"kind": "capability_unlocked", "capabilityKey": "gate_loc_01_open"},
                    {"kind": "capability_unlocked", "capabilityKey": "other_cap", "extraForbidden": 1},
                ]
            )
            ok_be, r_be = verify_knowledge_proof_strict(_make_valid_proof(), hypothesis=hyp_bad_exp, incident=inc, turn=t12, **p_kw_12)
            self.assertFalse(ok_be)
            self.assertTrue(any("invalid_preregistered_expected_signal" in r for r in r_be), r_be)
            self.assertFalse(any("unregistered_matched_signal" in r for r in r_be), r_be)

            # 5d) R8 S6-07 Decoupled Closed 1-Key `predicate` Dict Schema: assert EXACT schema error on BOTH pre-registered side ONLY AND matched side ONLY (keeping the valid signal intact so zero masking occurs!)
            t12_pred_ok = copy.deepcopy(t12)
            t12_pred_ok["observationBefore"]["predicates"]["gate_loc_01_open"] = False
            t12_pred_ok["observationAfter"]["predicates"]["gate_loc_01_open"] = True
            p_kw_pred_ok = _auth_proof_kwargs([t10, t12_pred_ok])
            valid_pred_sig = {"kind": "predicate_became_true", "predicate": {"kind": "gate_loc_01_open"}}
            hyp_pred_good = _make_valid_hypothesis(expectedObservableSignal=[valid_pred_sig])
            pr_pred_good = _make_valid_proof(matchedSignals=[valid_pred_sig])
            self.assertTrue(verify_knowledge_proof_strict(pr_pred_good, hypothesis=hyp_pred_good, incident=inc, turn=t12_pred_ok, **p_kw_pred_ok)[0])

            for bad_pred, exp_schema_err in (
                ({"kind": "gate_loc_01_open", "name": 1}, "invalid_or_extra_predicate_dict_keys"),
                ({"kind": "gate_loc_01_open", "extraForbidden": True}, "invalid_or_extra_predicate_dict_keys"),
                ({"kind": "gate_loc_01_open", "name": "gate_loc_01_open"}, "invalid_or_extra_predicate_dict_keys"),
                ({"name": 1}, "invalid_predicate_value"),
                ({"unknownKey": "gate_loc_01_open"}, "disallowed_predicate_dict_key:unknownKey"),
            ):
                bad_pred_sig = {"kind": "predicate_became_true", "predicate": bad_pred}
                # (i) Pre-registered side ONLY: keep valid signal in BOTH expected & matched, append bad signal to expected!
                hyp_bp_exp = _make_valid_hypothesis(expectedObservableSignal=[valid_pred_sig, bad_pred_sig])
                ok_exp_s, r_exp_s = verify_knowledge_proof_strict(pr_pred_good, hypothesis=hyp_bp_exp, incident=inc, turn=t12_pred_ok, **p_kw_pred_ok)
                self.assertFalse(ok_exp_s, f"Expected pre-registered rejection for {bad_pred}")
                self.assertIn(f"S_failed:invalid_preregistered_expected_signal:{exp_schema_err}", r_exp_s, f"{bad_pred}: {r_exp_s}")
                self.assertFalse(any("unregistered_matched_signal" in r for r in r_exp_s), r_exp_s)
                self.assertFalse(any("matched_signal_not_verified_by_obs_diff" in r for r in r_exp_s), r_exp_s)

                # (ii) Matched side ONLY: keep valid expected, append bad signal to matched!
                pr_bp_mat = _make_valid_proof(matchedSignals=[valid_pred_sig, bad_pred_sig])
                ok_mat_s, r_mat_s = verify_knowledge_proof_strict(pr_bp_mat, hypothesis=hyp_pred_good, incident=inc, turn=t12_pred_ok, **p_kw_pred_ok)
                self.assertFalse(ok_mat_s, f"Expected matched-side rejection for {bad_pred}")
                self.assertIn(f"S_failed:invalid_or_extra_keys_in_matched_signal:{exp_schema_err}", r_mat_s, f"{bad_pred}: {r_mat_s}")
                self.assertFalse(any("unregistered_matched_signal" in r for r in r_mat_s), r_mat_s)
                self.assertFalse(any("matched_signal_not_verified_by_obs_diff" in r for r in r_mat_s), r_mat_s)

            # 6) R4 & R5 P0-02-B: `resource_delta` uses immediate pre-probe baseline, rejects `50 -> 50` with `minimumDelta=0`, AND `verified_transition` requires paired same-field baseline!
            t10_low_res = _make_turn(step_index=10, img_path=img, obs_before_overrides={"resources": {"hp": 10}})
            t12_same_res = _make_turn(
                step_index=12,
                img_path=img,
                probe_hypothesis_id="hyp-good-1",
                obs_before_overrides={"resources": {"hp": 50}},
                obs_after_overrides={"resources": {"hp": 50}},
            )
            hyp_res = _make_valid_hypothesis(expectedObservableSignal=[{"kind": "resource_delta", "channelId": "hp", "minimumDelta": 10}])
            pr_res = _make_valid_proof(
                beforeEvidenceRefs=["s10-before", "s12-before"],
                matchedSignals=[{"kind": "resource_delta", "channelId": "hp", "minimumDelta": 10}],
                verifiedFactSummary="hp",
            )
            ok_rd, r_rd = verify_knowledge_proof_strict(
                pr_res,
                hypothesis=hyp_res,
                incident=inc,
                turn=t12_same_res,
                **_auth_proof_kwargs([t10_low_res, t12_same_res]),
            )
            self.assertFalse(ok_rd)
            self.assertTrue(any("matched_signal_not_verified_by_obs_diff:resource_delta" in r for r in r_rd), r_rd)

            # R5 P0-02-B Counterexample 1: `50 -> 50` with `minimumDelta=0` -> REJECTED!
            hyp_res_zero = _make_valid_hypothesis(expectedObservableSignal=[{"kind": "resource_delta", "channelId": "hp", "minimumDelta": 0}])
            pr_res_zero = _make_valid_proof(
                matchedSignals=[{"kind": "resource_delta", "channelId": "hp", "minimumDelta": 0}],
                verifiedFactSummary="hp",
            )
            ok_rd0, r_rd0 = verify_knowledge_proof_strict(
                pr_res_zero,
                hypothesis=hyp_res_zero,
                incident=inc,
                turn=t12_same_res,
                **_auth_proof_kwargs([t10_low_res, t12_same_res]),
            )
            self.assertFalse(ok_rd0)
            self.assertTrue(any("invalid_or_zero_minimum_delta" in r for r in r_rd0), r_rd0)

            # R10 S6-07 Strict Single-Position `minimumDelta` Isolation: REAL `50 -> 60` resource gain with identical `beforeEvidenceRefs`:
            # positive baseline (`10`/`10`) PASSES, then Variant A mutates ONLY `expectedObservableSignal[0]["minimumDelta"] = 0`
            # and Variant B mutates ONLY `matchedSignals[0]["minimumDelta"] = 0`, asserting each independent rejection!
            t12_gain_res = _make_turn(
                step_index=12,
                img_path=img,
                probe_hypothesis_id="hyp-good-1",
                obs_before_overrides={"resources": {"hp": 50}},
                obs_after_overrides={"resources": {"hp": 60}},
            )
            p_kw_gain = _auth_proof_kwargs([t10_low_res, t12_gain_res])
            hyp_res_gain_ok = _make_valid_hypothesis(expectedObservableSignal=[{"kind": "resource_delta", "channelId": "hp", "minimumDelta": 10}])
            pr_res_gain_ok = _make_valid_proof(
                beforeEvidenceRefs=["s10-before", "s12-before"],
                matchedSignals=[{"kind": "resource_delta", "channelId": "hp", "minimumDelta": 10}],
                verifiedFactSummary="hp",
            )
            ok_gain, r_gain = verify_knowledge_proof_strict(pr_res_gain_ok, hypothesis=hyp_res_gain_ok, incident=inc, turn=t12_gain_res, **p_kw_gain)
            self.assertTrue(ok_gain, r_gain)

            # Variant A: ONLY mutate `expectedObservableSignal[0]["minimumDelta"]` (`10 -> 0`), keeping `matchedSignals[0]["minimumDelta"] = 10`!
            hyp_res_gain_zero_only = copy.deepcopy(hyp_res_gain_ok)
            hyp_res_gain_zero_only["expectedObservableSignal"][0]["minimumDelta"] = 0
            ok_gain0_a, r_gain0_a = verify_knowledge_proof_strict(
                pr_res_gain_ok, hypothesis=hyp_res_gain_zero_only, incident=inc, turn=t12_gain_res, **p_kw_gain
            )
            self.assertFalse(ok_gain0_a, r_gain0_a)
            self.assertIn("S_failed:invalid_preregistered_expected_signal:invalid_or_zero_minimum_delta", r_gain0_a)

            # Variant B: ONLY mutate `matchedSignals[0]["minimumDelta"]` (`10 -> 0`), keeping `expectedObservableSignal[0]["minimumDelta"] = 10`!
            pr_res_gain_zero_only = copy.deepcopy(pr_res_gain_ok)
            pr_res_gain_zero_only["matchedSignals"][0]["minimumDelta"] = 0
            ok_gain0_b, r_gain0_b = verify_knowledge_proof_strict(
                pr_res_gain_zero_only, hypothesis=hyp_res_gain_ok, incident=inc, turn=t12_gain_res, **p_kw_gain
            )
            self.assertFalse(ok_gain0_b, r_gain0_b)
            self.assertIn("S_failed:invalid_or_extra_keys_in_matched_signal:invalid_or_zero_minimum_delta", r_gain0_b)

            # R5 P0-02-B Counterexample 2: `verified_transition` with Before having ONLY `surfaceHash` (NO `locationId`) and After adding `locationId="LOC_77"` -> REJECTED!
            t12_vt_unpaired = _make_turn(
                step_index=12,
                img_path=img,
                probe_hypothesis_id="hyp-good-1",
                obs_after_overrides={"locationId": "LOC_77"},
            )
            hyp_vt = _make_valid_hypothesis(expectedObservableSignal=[{"kind": "verified_transition", "targetFingerprint": "LOC_77"}])
            pr_vt = _make_valid_proof(
                matchedSignals=[{"kind": "verified_transition", "targetFingerprint": "LOC_77"}],
                verifiedFactSummary="LOC_77",
            )
            ok_vtu, r_vtu = verify_knowledge_proof_strict(
                pr_vt,
                hypothesis=hyp_vt,
                incident=inc,
                turn=t12_vt_unpaired,
                **_auth_proof_kwargs([t10, t12_vt_unpaired]),
            )
            self.assertFalse(ok_vtu)
            self.assertIn("S_failed:matched_signal_not_verified_by_obs_diff:verified_transition", r_vtu)

            t12_vt_paired = copy.deepcopy(t12_vt_unpaired)
            t12_vt_paired["observationBefore"]["locationId"] = "LOC_01"
            ok_vtp, r_vtp = verify_knowledge_proof_strict(
                pr_vt,
                hypothesis=hyp_vt,
                incident=inc,
                turn=t12_vt_paired,
                **_auth_proof_kwargs([t10, t12_vt_paired]),
            )
            self.assertTrue(ok_vtp, r_vtp)

            # R10 P0-02-A Micro-Edges:
            # 1) Secondary receipt turn with blank `"   "` or explicit `None` for `runId`/`scenarioId` -> REJECTED!
            t11_scoped_base = _make_turn(
                step_index=11,
                img_path=img,
                probe_hypothesis_id="hyp-good-1",
                receipt_id="dispatch-s11",
                runId="run-MAIN",
                scenarioId="sc-MAIN",
            )
            t12_scoped_base = _make_turn(
                step_index=12,
                img_path=img,
                probe_hypothesis_id="hyp-good-1",
                receipt_id="dispatch-s12",
                runId="run-MAIN",
                scenarioId="sc-MAIN",
            )
            hyp_2p_sc = _make_valid_hypothesis(probeAttempts=2, maximumProbes=2, runId="run-MAIN", scenarioId="sc-MAIN")
            inc_2p_sc = _make_valid_incident(runId="run-MAIN", scenarioId="sc-MAIN")
            pr_2p_sc = _make_valid_proof(
                dispatchReceiptRefs=["dispatch-s11", "dispatch-s12"],
                runId="run-MAIN",
                scenarioId="sc-MAIN",
            )
            ok_2p_sc, r_2p_sc = verify_knowledge_proof_strict(
                pr_2p_sc,
                hypothesis=hyp_2p_sc,
                incident=inc_2p_sc,
                turn=t12_scoped_base,
                run_id="run-MAIN",
                scenario_id="sc-MAIN",
                **_auth_proof_kwargs([t10, t11_scoped_base, t12_scoped_base]),
            )
            self.assertTrue(ok_2p_sc, r_2p_sc)

            for bad_field, bad_val in (("runId", "   "), ("runId", None), ("scenarioId", "   "), ("scenarioId", None)):
                t11_bad_sc = copy.deepcopy(t11_scoped_base)
                t11_bad_sc[bad_field] = bad_val
                ok_bsc, r_bsc = verify_knowledge_proof_strict(
                    pr_2p_sc,
                    hypothesis=hyp_2p_sc,
                    incident=inc_2p_sc,
                    turn=t12_scoped_base,
                    run_id="run-MAIN",
                    scenario_id="sc-MAIN",
                    **_auth_proof_kwargs([t10, t11_bad_sc, t12_scoped_base]),
                )
                self.assertFalse(ok_bsc, f"{bad_field}={bad_val!r} unexpectedly passed: {r_bsc}")
                self.assertIn("D_failed:dispatch_receipt_run_or_scenario_mismatch:dispatch-s11", r_bsc)

            # 2) Cross-source declared `runId`/`scenarioId` conflict between caller args & proof/turn/incident/hypothesis -> REJECTED!
            pr_conflict_run = copy.deepcopy(pr_2p_sc)
            pr_conflict_run["runId"] = "run-OTHER"
            ok_crun, r_crun = verify_knowledge_proof_strict(
                pr_conflict_run,
                hypothesis=hyp_2p_sc,
                incident=inc_2p_sc,
                turn=t12_scoped_base,
                run_id="run-MAIN",
                scenario_id="sc-MAIN",
                **_auth_proof_kwargs([t10, t11_scoped_base, t12_scoped_base]),
            )
            self.assertFalse(ok_crun, r_crun)
            self.assertIn("run_or_scenario_id_conflict_or_invalid_across_proof_sources", r_crun)

            inc_blank_run = copy.deepcopy(inc_2p_sc)
            inc_blank_run["runId"] = "   "
            ok_irun, r_irun = verify_knowledge_proof_strict(
                pr_2p_sc,
                hypothesis=hyp_2p_sc,
                incident=inc_blank_run,
                turn=t12_scoped_base,
                run_id="run-MAIN",
                scenario_id="sc-MAIN",
                **_auth_proof_kwargs([t10, t11_scoped_base, t12_scoped_base]),
            )
            self.assertFalse(ok_irun, r_irun)
            self.assertIn("run_or_scenario_id_conflict_or_invalid_across_proof_sources", r_irun)

            # 3) Explicit `arm_d_events=[ev]` omitting colliding/extra outer raw probe turns for the SAME hypothesis -> REJECTED!
            repro_outer_probe = _make_valid_arm_e_attempt(event_id="incident-01", impasse_sig="fp:incident-01", img_path=img)
            explicit_arm_d_probe = [
                {
                    "eventId": "incident-01",
                    "runId": "r_op",
                    "scenarioId": "sc_op",
                    "gameId": "GAME_ALPHA",
                    "reproductionEligible": True,
                    "matchSummary": _clean_summary(),
                    "incident": _make_valid_incident(),
                    "hypothesis": _make_valid_hypothesis(),
                    "proof": _make_valid_proof(),
                    "turn": t12,
                    "turns": [t10, t12],
                }
            ]
            # Positive baseline: clean outer turns `[t10, t12]` -> Stream C == 1!
            res_op_ok = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[_make_valid_incident()],
                hypotheses=[_make_valid_hypothesis()],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                run_id="r_op",
                scenario_id="sc_op",
                out_dir=Path(tmp) / "adv05_r10_outer_probe_ok",
                arm_d_events=explicit_arm_d_probe,
                arm_d_summaries_by_session={("r_op", "sc_op", "m13-sess-1"): _clean_summary()},
                reproduction_records=[repro_outer_probe],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_outer_probe["turn"]]},
            )
            self.assertEqual(res_op_ok["stream_c_reproduction_sft_count"], 1, res_op_ok)

            # Negative A: outer `turns` contains colliding duplicate step-11 probe turns for `hyp-good-1`, omitted from `ev["turns"]` -> `1 -> 0`!
            t11_op_a = _make_turn(step_index=11, img_path=img, probe_hypothesis_id="hyp-good-1", receipt_id="disp-op-a")
            t11_op_b = _make_turn(step_index=11, img_path=img, probe_hypothesis_id="hyp-good-1", receipt_id="disp-op-b")
            res_op_dup = export_epistemic_flywheel_streams(
                turns=[t10, t11_op_a, t11_op_b, t12],
                incidents=[_make_valid_incident()],
                hypotheses=[_make_valid_hypothesis()],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                run_id="r_op",
                scenario_id="sc_op",
                out_dir=Path(tmp) / "adv05_r10_outer_probe_dup",
                arm_d_events=explicit_arm_d_probe,
                arm_d_summaries_by_session={("r_op", "sc_op", "m13-sess-1"): _clean_summary()},
                reproduction_records=[repro_outer_probe],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_outer_probe["turn"]]},
            )
            self.assertEqual(res_op_dup["stream_c_reproduction_sft_count"], 0, res_op_dup)
            self.assertTrue(
                any("D_failed:tainted_or_unresolvable_dispatched_probe_turn_for_hypothesis" in str(d.get("detail")) for d in res_op_dup["rejected_details"]),
                res_op_dup["rejected_details"],
            )

            # Negative B: outer `turns` contains an extra valid probe turn `t11_op_a` for `hyp-good-1`, omitted from `ev["turns"]` -> `1 -> 0`!
            res_op_extra = export_epistemic_flywheel_streams(
                turns=[t10, t11_op_a, t12],
                incidents=[_make_valid_incident()],
                hypotheses=[_make_valid_hypothesis()],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                run_id="r_op",
                scenario_id="sc_op",
                out_dir=Path(tmp) / "adv05_r10_outer_probe_extra",
                arm_d_events=explicit_arm_d_probe,
                arm_d_summaries_by_session={("r_op", "sc_op", "m13-sess-1"): _clean_summary()},
                reproduction_records=[repro_outer_probe],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_outer_probe["turn"]]},
            )
            self.assertEqual(res_op_extra["stream_c_reproduction_sft_count"], 0, res_op_extra)
            self.assertTrue(
                any("D_failed:resolved_receipt_set_mismatch_actual_dispatched_probes" in str(d.get("detail")) for d in res_op_extra["rejected_details"]),
                res_op_extra["rejected_details"],
            )

            # R11 P0-02-A Micro-Edges:
            # 4) Explicit caller `run_id=None` / `""` / `"   "` and `scenario_id=None` / `""` / `"   "` on passing 2-probe baseline MUST fail closed (ONLY omitted default inherits)!
            for kw_name, bad_kw_val in (
                ("run_id", None),
                ("run_id", ""),
                ("run_id", "   "),
                ("scenario_id", None),
                ("scenario_id", ""),
                ("scenario_id", "   "),
            ):
                call_kw: dict[str, object] = {"run_id": "run-MAIN", "scenario_id": "sc-MAIN"}
                call_kw[kw_name] = bad_kw_val
                ok_bad_kw, r_bad_kw = verify_knowledge_proof_strict(
                    pr_2p_sc,
                    hypothesis=hyp_2p_sc,
                    incident=inc_2p_sc,
                    turn=t12_scoped_base,
                    **_auth_proof_kwargs([t10, t11_scoped_base, t12_scoped_base]),
                    **call_kw,  # type: ignore[arg-type]
                )
                self.assertFalse(ok_bad_kw, f"{kw_name}={bad_kw_val!r} unexpectedly passed: {r_bad_kw}")
                self.assertIn("run_or_scenario_id_conflict_or_invalid_across_proof_sources", r_bad_kw)

            # 5) Outer `run_id="R1"` vs explicit `arm_d_events` switching `ev["runId"]="R2"` to dodge outer R1 probe taint -> REJECTED!
            ev_switch_r2 = copy.deepcopy(explicit_arm_d_probe[0])
            ev_switch_r2["runId"] = "R2"
            ev_switch_r2["scenarioId"] = "sc_op"
            res_switch_r2 = export_epistemic_flywheel_streams(
                turns=[t10, t11_op_a, t11_op_b, t12],
                incidents=[_make_valid_incident()],
                hypotheses=[_make_valid_hypothesis()],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                run_id="R1",
                scenario_id="sc_op",
                out_dir=Path(tmp) / "adv05_r11_outer_r1_vs_ev_r2",
                arm_d_events=[ev_switch_r2],
                arm_d_summaries_by_session={
                    ("R1", "sc_op", "m13-sess-1"): _clean_summary(),
                    ("R2", "sc_op", "m13-sess-1"): _clean_summary(),
                },
                reproduction_records=[repro_outer_probe],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_outer_probe["turn"]]},
            )
            self.assertEqual(res_switch_r2["stream_c_reproduction_sft_count"], 0, res_switch_r2)
            self.assertTrue(
                any("arm_d_invalid_or_blank_run_or_scenario_id" in str(d.get("detail")) for d in res_switch_r2["rejected_details"]),
                res_switch_r2["rejected_details"],
            )

            # R12 P0-02-A Public Entrypoints `_OMITTED` Preservation + Cross-Run Duplicate EventId + Out-of-Run Summary Auto-Binding:
            # 6a) Public `evaluate_detachment_reproduction` on proof-scoped baseline (`ev` unscoped, `proof` declares `runId="r", scenarioId="s"`):
            # omitted `run_id`/`scenario_id` PASSES (`1`), whereas explicit `None` / `""` / `"   "` on EITHER arg fails closed (`0`)!
            ev_proof_rs_r12 = copy.deepcopy(explicit_arm_d_probe[0])
            ev_proof_rs_r12.pop("runId", None)
            ev_proof_rs_r12.pop("scenarioId", None)
            ev_proof_rs_r12["proof"] = _make_valid_proof(runId="r", scenarioId="s")
            rep_omit_ok = evaluate_detachment_reproduction(
                arm_d_events=[ev_proof_rs_r12],
                arm_e_attempts=[repro_outer_probe],
                arm_d_summaries_by_session={("r", "s", "m13-sess-1"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_outer_probe["turn"]]},
            )
            self.assertEqual(rep_omit_ok["eligible_verified_arm_d_events"], 1, rep_omit_ok)
            for kw_n, bad_v in (
                ("run_id", None),
                ("run_id", ""),
                ("run_id", "   "),
                ("scenario_id", None),
                ("scenario_id", ""),
                ("scenario_id", "   "),
            ):
                rep_bad_pub = evaluate_detachment_reproduction(
                    arm_d_events=[ev_proof_rs_r12],
                    arm_e_attempts=[repro_outer_probe],
                    arm_d_summaries_by_session={("r", "s", "m13-sess-1"): _clean_summary()},
                    arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                    arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_outer_probe["turn"]]},
                    **{kw_n: bad_v},
                )
                self.assertEqual(rep_bad_pub["eligible_verified_arm_d_events"], 0, f"eval {kw_n}={bad_v!r}: {rep_bad_pub}")
                self.assertTrue(
                    any("invalid_caller_run_or_scenario_id" in str(x) for x in rep_bad_pub["ineligible_arm_d_details"]),
                    f"eval {kw_n}={bad_v!r}: {rep_bad_pub}",
                )
                res_bad_pub = export_epistemic_flywheel_streams(
                    turns=[t10, t12],
                    incidents=[_make_valid_incident()],
                    hypotheses=[_make_valid_hypothesis()],
                    proofs=[_make_valid_proof()],
                    match_summary=_clean_summary(),
                    out_dir=Path(tmp) / f"adv05_r12_pub_{kw_n}_{'none' if bad_v is None else len(str(bad_v))}",
                    **{kw_n: bad_v},
                )
                self.assertEqual(res_bad_pub["status"], "invalid_scope_args", f"export {kw_n}={bad_v!r}: {res_bad_pub}")
                self.assertEqual(res_bad_pub["total_emitted"], 0, res_bad_pub)
                self.assertEqual(res_bad_pub["stream_a_sft_count"], 0, res_bad_pub)
                self.assertEqual(res_bad_pub["stream_b_detached_count"], 0, res_bad_pub)

            # 6b) Cross-run duplicate `eventId`: valid `R1` event + out-of-run `R_OTHER` event sharing `eventId="incident-01"` ->
            # `R1` stays ELIGIBLE (`1`), NEVER poisoned by `duplicate_arm_d_event_id`, while `R_OTHER` is rejected for scope mismatch!
            ev_r1_clean = copy.deepcopy(explicit_arm_d_probe[0])
            ev_r1_clean["runId"] = "R1"
            ev_r1_clean["scenarioId"] = "sc_op"
            ev_r_other_same_eid = copy.deepcopy(ev_r1_clean)
            ev_r_other_same_eid["runId"] = "R_OTHER"
            rep_xrun_eid = evaluate_detachment_reproduction(
                arm_d_events=[ev_r1_clean, ev_r_other_same_eid],
                arm_e_attempts=[repro_outer_probe],
                arm_d_summaries_by_session={("R1", "sc_op", "m13-sess-1"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_outer_probe["turn"]]},
                run_id="R1",
                scenario_id="sc_op",
            )
            self.assertEqual(rep_xrun_eid["eligible_verified_arm_d_events"], 1, rep_xrun_eid)
            self.assertEqual(rep_xrun_eid["unassisted_reproduced_events"], 1, rep_xrun_eid)
            self.assertTrue(
                any("arm_d_invalid_or_blank_run_or_scenario_id" in str(x) for x in rep_xrun_eid["ineligible_arm_d_details"]),
                rep_xrun_eid,
            )
            self.assertFalse(
                any("duplicate_arm_d_event_id" in str(x) for x in rep_xrun_eid["ineligible_arm_d_details"]),
                rep_xrun_eid,
            )

            # 6c) Out-of-run Arm D event carrying foreign `sessionId="m13-sess-OTHER"` MUST NOT block unscoped `match_summary` auto-binding for clean `R1`!
            t10_other_r = _make_turn(step_index=10, img_path=img, session_id="m13-sess-OTHER", runId="R_OTHER")
            t12_other_r = _make_turn(step_index=12, img_path=img, session_id="m13-sess-OTHER", runId="R_OTHER", probe_hypothesis_id="hyp-good-1")
            ev_other_sess_run = {
                "eventId": "incident-other-run",
                "runId": "R_OTHER",
                "scenarioId": "sc_op",
                "gameId": "GAME_ALPHA",
                "reproductionEligible": True,
                "incident": _make_valid_incident(incident_id="incident-other-run", session_id="m13-sess-OTHER"),
                "hypothesis": _make_valid_hypothesis(incident_id="incident-other-run", session_id="m13-sess-OTHER"),
                "proof": _make_valid_proof(incident_id="incident-other-run", session_id="m13-sess-OTHER"),
                "turn": t12_other_r,
                "turns": [t10_other_r, t12_other_r],
            }
            res_auto_bind_ok = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[_make_valid_incident()],
                hypotheses=[_make_valid_hypothesis()],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                run_id="R1",
                scenario_id="sc_op",
                out_dir=Path(tmp) / "adv05_r12_xrun_ev_autobind_ok",
                arm_d_events=[ev_r1_clean, ev_other_sess_run],
                reproduction_records=[repro_outer_probe],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_outer_probe["turn"]]},
            )
            self.assertEqual(res_auto_bind_ok["stream_a_sft_count"], 1, res_auto_bind_ok)
            self.assertEqual(res_auto_bind_ok["stream_b_detached_count"], 1, res_auto_bind_ok)
            self.assertEqual(res_auto_bind_ok["stream_c_reproduction_sft_count"], 1, res_auto_bind_ok)

            # R13 P0-02-A:
            # 6d) Inline `ev2["turn"]` stays valid (`R1`) while authoritative `ev2["turns"][-1]["runId"] = "R_OTHER"` ->
            # MUST fail scope BEFORE `id_counts` so valid `ev_r1_clean` stays `eligible == 1` (NOT `duplicate_arm_d_event_id`)!
            ev2_auth_turn_xrun = copy.deepcopy(ev_r1_clean)
            ev2_auth_turn_xrun["turns"][-1] = dict(ev2_auth_turn_xrun["turns"][-1], runId="R_OTHER")
            rep_auth_xrun = evaluate_detachment_reproduction(
                arm_d_events=[ev_r1_clean, ev2_auth_turn_xrun],
                arm_e_attempts=[repro_outer_probe],
                arm_d_summaries_by_session={("R1", "sc_op", "m13-sess-1"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_outer_probe["turn"]]},
                run_id="R1",
                scenario_id="sc_op",
            )
            self.assertEqual(rep_auth_xrun["eligible_verified_arm_d_events"], 1, rep_auth_xrun)
            self.assertEqual(rep_auth_xrun["unassisted_reproduced_events"], 1, rep_auth_xrun)
            self.assertTrue(
                any("arm_d_invalid_or_blank_run_or_scenario_id" in str(x) for x in rep_auth_xrun["ineligible_arm_d_details"]),
                rep_auth_xrun,
            )
            self.assertFalse(
                any("duplicate_arm_d_event_id" in str(x) for x in rep_auth_xrun["ineligible_arm_d_details"]),
                rep_auth_xrun,
            )

            # 6e) Explicit `{"runId": None, "sessionId": "m13-sess-OTHER"}` in `turns` MUST NOT enter `distinct_raw_sessions_set`
            # or break single-session `match_summary` auto-binding for `R1`!
            invalid_none_run_sess_rec = {"runId": None, "sessionId": "m13-sess-OTHER"}
            res_none_sess_autobind = export_epistemic_flywheel_streams(
                turns=[t10, t12, invalid_none_run_sess_rec],
                incidents=[_make_valid_incident()],
                hypotheses=[_make_valid_hypothesis()],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                run_id="R1",
                scenario_id="sc_op",
                out_dir=Path(tmp) / "adv05_r13_none_run_sess_autobind_ok",
                arm_d_events=[ev_r1_clean],
                reproduction_records=[repro_outer_probe],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_outer_probe["turn"]]},
            )
            self.assertEqual(res_none_sess_autobind["stream_a_sft_count"], 1, res_none_sess_autobind)
            self.assertEqual(res_none_sess_autobind["stream_b_detached_count"], 1, res_none_sess_autobind)
            self.assertEqual(res_none_sess_autobind["stream_c_reproduction_sft_count"], 1, res_none_sess_autobind)

            # R14 P0-02-A Event-Inner `ev["turns"]` Scope Pre-Filtering BEFORE Receipt/Session/Outcome Counting:
            # Appending an invalid-scope (`runId=None`) OR foreign-run (`runId="R_OTHER"`) record carrying conflicting
            # `dispatchReceiptId="dispatch-s12"` to `ev_r1_clean["turns"]` MUST NOT taint `dispatch-s12` or drop `eligible` from `1` to `0`!
            for tag_inner_t, bad_inner_turn in (
                ("none_run_rcpt", {"runId": None, "sessionId": "m13-sess-OTHER", "dispatchReceiptId": "dispatch-s12"}),
                ("other_run_rcpt", {"runId": "R_OTHER", "sessionId": "m13-sess-OTHER", "dispatchReceiptId": "dispatch-s12"}),
            ):
                ev_r1_extra_bad = copy.deepcopy(ev_r1_clean)
                ev_r1_extra_bad["turns"] = list(ev_r1_extra_bad["turns"]) + [bad_inner_turn]
                rep_inner_ok = evaluate_detachment_reproduction(
                    arm_d_events=[ev_r1_extra_bad],
                    arm_e_attempts=[repro_outer_probe],
                    arm_d_summaries_by_session={("R1", "sc_op", "m13-sess-1"): _clean_summary()},
                    arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                    arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_outer_probe["turn"]]},
                    run_id="R1",
                    scenario_id="sc_op",
                )
                self.assertEqual(rep_inner_ok["eligible_verified_arm_d_events"], 1, f"{tag_inner_t}: {rep_inner_ok}")
                self.assertEqual(rep_inner_ok["unassisted_reproduced_events"], 1, f"{tag_inner_t}: {rep_inner_ok}")

            # R15 P0-02-A Secondary Local Probe Collection Must Reuse Pre-Dedup Scope-Filtered `scoped_raw_turns`:
            # Appending an unreferenced invalid-scope (`runId=None` / `scenarioId=None`) probe turn at step 11 matching
            # `(sessionId, timelineId, timelineEpoch, probeHypothesisId)` MUST NOT taint `ev_r1_clean` OR Stream B!
            for tag_p11_bad, bad_p11_rec in (
                (
                    "none_run_probe_s11",
                    {
                        "runId": None,
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-main",
                        "timelineEpoch": 0,
                        "stepIndex": 11,
                        "probeHypothesisId": "hyp-good-1",
                        "dispatchReceiptId": "dispatch-s11",
                    },
                ),
                (
                    "none_sc_probe_s11",
                    {
                        "runId": "R1",
                        "scenarioId": None,
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-main",
                        "timelineEpoch": 0,
                        "stepIndex": 11,
                        "probeHypothesisId": "hyp-good-1",
                        "dispatchReceiptId": "dispatch-s11",
                    },
                ),
            ):
                ev_r1_bad_p11 = copy.deepcopy(ev_r1_clean)
                ev_r1_bad_p11["turns"] = list(ev_r1_bad_p11["turns"]) + [bad_p11_rec]
                rep_p11_iso = evaluate_detachment_reproduction(
                    arm_d_events=[ev_r1_bad_p11],
                    arm_e_attempts=[repro_outer_probe],
                    arm_d_summaries_by_session={("R1", "sc_op", "m13-sess-1"): _clean_summary()},
                    arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                    arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_outer_probe["turn"]]},
                    run_id="R1",
                    scenario_id="sc_op",
                )
                self.assertEqual(rep_p11_iso["eligible_verified_arm_d_events"], 1, f"{tag_p11_bad}: {rep_p11_iso}")
                self.assertEqual(rep_p11_iso["unassisted_reproduced_events"], 1, f"{tag_p11_bad}: {rep_p11_iso}")

                res_b_p11_iso = export_epistemic_flywheel_streams(
                    turns=[t10, t12, bad_p11_rec],
                    incidents=[_make_valid_incident()],
                    hypotheses=[_make_valid_hypothesis()],
                    proofs=[_make_valid_proof()],
                    match_summary=_clean_summary(),
                    run_id="R1",
                    scenario_id="sc_op",
                    out_dir=Path(tmp) / f"adv05_r15_{tag_p11_bad}_stream_b",
                )
                self.assertEqual(res_b_p11_iso["stream_b_detached_count"], 1, f"{tag_p11_bad}: {res_b_p11_iso}")

            # R15 P0-02-A Negative Controls:
            # (i) Same-scope colliding step-11 probe turns STILL taint `ev_r1_clean` (`eligible == 0`)!
            t11_same_a = _make_turn(step_index=11, img_path=img, runId="R1", scenarioId="sc_op", probe_hypothesis_id="hyp-good-1", receipt_id="dispatch-s11-a")
            t11_same_b = _make_turn(step_index=11, img_path=img, runId="R1", scenarioId="sc_op", probe_hypothesis_id="hyp-good-1", receipt_id="dispatch-s11-b")
            ev_r1_same_dup = copy.deepcopy(ev_r1_clean)
            ev_r1_same_dup["turns"] = list(ev_r1_same_dup["turns"]) + [t11_same_a, t11_same_b]
            rep_same_dup = evaluate_detachment_reproduction(
                arm_d_events=[ev_r1_same_dup],
                arm_e_attempts=[repro_outer_probe],
                arm_d_summaries_by_session={("R1", "sc_op", "m13-sess-1"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_outer_probe["turn"]]},
                run_id="R1",
                scenario_id="sc_op",
            )
            self.assertEqual(rep_same_dup["eligible_verified_arm_d_events"], 0, rep_same_dup)
            self.assertTrue(
                any("D_failed:tainted_or_unresolvable_dispatched_probe_turn_for_hypothesis" in str(x) for x in rep_same_dup["ineligible_arm_d_details"]),
                rep_same_dup,
            )

            # (ii) Same-scope real extra probe turn at step 11 (unreported by proof) STILL rejects (`eligible == 0`)!
            ev_r1_real_extra = copy.deepcopy(ev_r1_clean)
            ev_r1_real_extra["turns"] = list(ev_r1_real_extra["turns"]) + [t11_same_a]
            rep_real_extra = evaluate_detachment_reproduction(
                arm_d_events=[ev_r1_real_extra],
                arm_e_attempts=[repro_outer_probe],
                arm_d_summaries_by_session={("R1", "sc_op", "m13-sess-1"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_outer_probe["turn"]]},
                run_id="R1",
                scenario_id="sc_op",
            )
            self.assertEqual(rep_real_extra["eligible_verified_arm_d_events"], 0, rep_real_extra)

            # (iii) Proof explicitly referencing `"dispatch-s11"` whose turn has `runId=None` STILL rejects (`unresolvable_dispatch_receipt_ref:dispatch-s11`)!
            ev_r1_cite_none = copy.deepcopy(ev_r1_clean)
            ev_r1_cite_none["hypothesis"]["probeAttempts"] = 2
            ev_r1_cite_none["hypothesis"]["maximumProbes"] = 2
            ev_r1_cite_none["proof"]["dispatchReceiptRefs"] = ["dispatch-s11", "dispatch-s12"]
            t11_cited_none = _make_turn(step_index=11, img_path=img, runId=None, scenarioId="sc_op", probe_hypothesis_id="hyp-good-1", receipt_id="dispatch-s11")
            ev_r1_cite_none["turns"] = list(ev_r1_cite_none["turns"]) + [t11_cited_none]
            rep_cite_none = evaluate_detachment_reproduction(
                arm_d_events=[ev_r1_cite_none],
                arm_e_attempts=[repro_outer_probe],
                arm_d_summaries_by_session={("R1", "sc_op", "m13-sess-1"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_outer_probe["turn"]]},
                run_id="R1",
                scenario_id="sc_op",
            )
            self.assertEqual(rep_cite_none["eligible_verified_arm_d_events"], 0, rep_cite_none)
            self.assertTrue(
                any("D_failed:unresolvable_dispatch_receipt_ref:dispatch-s11" in str(x) for x in rep_cite_none["ineligible_arm_d_details"]),
                rep_cite_none,
            )

    def test_adv_06_symmetric_milestone_r3_plus_and_type_strict_inline_conflict(self) -> None:
        """[P0-02-C] Symmetric milestone/R3+ fields, `R3+` rejects `escape`, AND type-strict inline vs indexed conflict (`verified=1` vs `verified=True`) caught!"""
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "s12.png"
            _write_png(img)
            t10 = _make_turn(step_index=10, img_path=img)
            t12 = _make_turn(step_index=12, img_path=img, probe_hypothesis_id="hyp-good-1")
            inc = _make_valid_incident()
            hyp = _make_valid_hypothesis()
            p_kw_12 = _auth_proof_kwargs([t10, t12])

            for drop_k in ("originalObstacleResolved", "boundToIncident", "incidentId"):
                bad_ms = _make_valid_milestone()
                del bad_ms[drop_k]
                pr_ms = _make_valid_proof(include_inline_records=False, recoveryEventId="", verifiedMilestone=bad_ms)
                self.assertFalse(verify_knowledge_proof_strict(pr_ms, hypothesis=hyp, incident=inc, turn=t12, **p_kw_12)[0])

            bad_rec = _make_valid_recovery_event(outcome="escape")
            pr_esc = _make_valid_proof(include_inline_records=False, verifiedMilestoneId="", recoveryEvent=bad_rec)
            ok_e, r_e = verify_knowledge_proof_strict(pr_esc, hypothesis=hyp, incident=inc, turn=t12, **p_kw_12)
            self.assertFalse(ok_e)
            self.assertTrue(any("recovery_event_invalid_outcome:escape" in r for r in r_e), r_e)

            # [S6-08] Section 6 / P0-02-C: Type-strict inline vs indexed conflict (`True` vs `1`), inline non-str/unindexed outcome IDs, AND explicit `arm_d_events` positive baseline + isolated tainting!
            idx_ms = _make_valid_milestone(step_index=12, verified=True)
            inl_ms_int = _make_valid_milestone(step_index=12, verified=1)
            pr_type_conf = _make_valid_proof(include_inline_records=False, recoveryEventId="", verifiedMilestone=inl_ms_int)
            ms_ck = ("r", "s", "m13-sess-1", "tl-main@ep0", "ms-loc-01-open")
            ok_tc, r_tc = verify_knowledge_proof_strict(
                pr_type_conf,
                hypothesis=hyp,
                incident=inc,
                turn=t12,
                milestones_by_ck={ms_ck: idx_ms},
                run_id="r",
                scenario_id="s",
                **p_kw_12,
            )
            self.assertFalse(ok_tc)
            self.assertIn("milestone_inline_conflicts_with_indexed", r_tc)

            idx_rec = _make_valid_recovery_event(step_index=12, boundToIncident=True)
            inl_rec_int = _make_valid_recovery_event(step_index=12, boundToIncident=1)
            pr_rec_conf = _make_valid_proof(include_inline_records=False, verifiedMilestoneId="", recoveryEvent=inl_rec_int)
            rec_ck = ("r", "s", "m13-sess-1", "tl-main@ep0", "rec-s12")
            ok_rtc, r_rtc = verify_knowledge_proof_strict(
                pr_rec_conf,
                hypothesis=hyp,
                incident=inc,
                turn=t12,
                recovery_events_by_ck={rec_ck: idx_rec},
                run_id="r",
                scenario_id="s",
                **p_kw_12,
            )
            self.assertFalse(ok_rtc)
            self.assertIn("recovery_event_inline_conflicts_with_indexed", r_rtc)

            # R7 P0-02-C Micro-Edges:
            # 1) Omitted outer `verifiedMilestoneId=""` + inline `milestoneId=True` (non-string!) -> REJECTED!
            pr_bool_inl_ms = _make_valid_proof(
                include_inline_records=False,
                verifiedMilestoneId="",
                recoveryEventId="",
                verifiedMilestone=_make_valid_milestone(milestone_id=True),  # type: ignore[arg-type]
            )
            ok_bim, r_bim = verify_knowledge_proof_strict(pr_bool_inl_ms, hypothesis=hyp, incident=inc, turn=t12, **p_kw_12)
            self.assertFalse(ok_bim, r_bim)

            # 2) Omitted outer `verifiedMilestoneId=""` + inline `milestoneId="ms-absent"` NOT in non-empty authoritative `milestones_by_ck` -> REJECTED!
            pr_abs_inl_ms = _make_valid_proof(
                include_inline_records=False,
                verifiedMilestoneId="",
                recoveryEventId="",
                verifiedMilestone=_make_valid_milestone(milestone_id="ms-absent"),
            )
            ok_aim, r_aim = verify_knowledge_proof_strict(
                pr_abs_inl_ms,
                hypothesis=hyp,
                incident=inc,
                turn=t12,
                milestones_by_ck={ms_ck: idx_ms},
                run_id="r",
                scenario_id="s",
                **p_kw_12,
            )
            self.assertFalse(ok_aim, r_aim)
            self.assertIn("unresolvable_verified_milestone_id_in_composite_index:ms-absent", r_aim)

            # 3) R7 Split Single-Variable Isolation (Astra R6 T1781-1816): First prove explicit `arm_d_events` POSITIVE baseline passes (`stream_c == 1`),
            # then ONLY add conflicting top-level `milestones=[conflicting_top_ms]` and assert `stream_c == 0` with `arm_d_ineligible_reasons`!
            repro_rec = _make_valid_arm_e_attempt(event_id="incident-01", impasse_sig="fp:incident-01", img_path=img)
            explicit_arm_d = [
                {
                    "eventId": "incident-01",
                    "runId": "r_exp",
                    "scenarioId": "sc_exp",
                    "gameId": "GAME_ALPHA",
                    "reproductionEligible": True,
                    "matchSummary": _clean_summary(),
                    "incident": inc,
                    "hypothesis": hyp,
                    "proof": _make_valid_proof(),
                    "turn": t12,
                    "turns": [t10, t12],
                }
            ]
            res_exp_ok = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[inc],
                hypotheses=[hyp],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                run_id="r_exp",
                scenario_id="sc_exp",
                out_dir=Path(tmp) / "adv06_explicit_arm_d_ok",
                arm_d_events=explicit_arm_d,
                arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                reproduction_records=[repro_rec],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
            )
            self.assertEqual(res_exp_ok["stream_b_detached_count"], 1, res_exp_ok)
            self.assertEqual(res_exp_ok["stream_c_reproduction_sft_count"], 1, res_exp_ok)

            conflicting_top_ms = _make_valid_milestone(step_index=12, verified=False)
            res_exp_taint = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[inc],
                hypotheses=[hyp],
                proofs=[_make_valid_proof()],
                milestones=[conflicting_top_ms],
                match_summary=_clean_summary(),
                run_id="r_exp",
                scenario_id="sc_exp",
                out_dir=Path(tmp) / "adv06_explicit_arm_d_taint",
                arm_d_events=explicit_arm_d,
                arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                reproduction_records=[repro_rec],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
            )
            self.assertEqual(res_exp_taint["stream_b_detached_count"], 0, res_exp_taint)
            self.assertEqual(res_exp_taint["stream_c_reproduction_sft_count"], 0, res_exp_taint)
            self.assertTrue(
                any(
                    d["reason"] == "unbound_to_eligible_arm_d_registry"
                    and "duplicate_tainted_milestone_id:ms-loc-01-open" in str((d.get("detail") or {}).get("arm_d_ineligible_reasons"))
                    for d in res_exp_taint["rejected_details"]
                ),
                res_exp_taint["rejected_details"],
            )

            # 4) R7 & R8 P0-02-C:
            # 4a) Non-duplicate outer inline `proofs[0]["verifiedMilestone"]["verified"] = False` (NO top-level `milestones`!) MUST taint explicit Arm D inline `verified=True`!
            outer_pr_bad_inline = _make_valid_proof()
            outer_pr_bad_inline["verifiedMilestone"]["verified"] = False
            res_outer_inl_taint = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[inc],
                hypotheses=[hyp],
                proofs=[outer_pr_bad_inline],
                match_summary=_clean_summary(),
                run_id="r_exp",
                scenario_id="sc_exp",
                out_dir=Path(tmp) / "adv06_outer_inline_ms_taint",
                arm_d_events=explicit_arm_d,
                arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                reproduction_records=[repro_rec],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
            )
            self.assertEqual(res_outer_inl_taint["stream_c_reproduction_sft_count"], 0, res_outer_inl_taint)
            self.assertTrue(
                any(
                    d["reason"] == "unbound_to_eligible_arm_d_registry"
                    and "duplicate_tainted_milestone_id:ms-loc-01-open" in str((d.get("detail") or {}).get("arm_d_ineligible_reasons"))
                    for d in res_outer_inl_taint["rejected_details"]
                ),
                res_outer_inl_taint["rejected_details"],
            )

            # 4b) Trajectory-scoped table presence: another session's `ev_other["milestones"]` MUST NOT force `m13-sess-1` into authoritative table mode!
            ev_other_sess = {
                "eventId": "incident-other-sess",
                "runId": "r_exp",
                "scenarioId": "sc_exp",
                "gameId": "GAME_ALPHA",
                "reproductionEligible": False,
                "milestones": [_make_valid_milestone(milestone_id="ms-other-sess", session_id="m13-sess-OTHER", step_index=12)],
            }
            rep_other_sess_ok = evaluate_detachment_reproduction(
                arm_d_events=[explicit_arm_d[0], ev_other_sess],
                arm_e_attempts=[repro_rec],
                arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
            )
            self.assertEqual(rep_other_sess_ok["eligible_verified_arm_d_events"], 1, rep_other_sess_ok)
            self.assertEqual(rep_other_sess_ok["unassisted_reproduced_events"], 1, rep_other_sess_ok)

            # 4b-ii) R9 P0-02-C Micro-Edge A: Outer top-level `milestones=[ms_other_session]` MUST NOT force `m13-sess-1` into authoritative table mode (BOTH Stream B & Arm D stay `1`)!
            res_outer_other_sess_ok = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[inc],
                hypotheses=[hyp],
                proofs=[_make_valid_proof()],
                milestones=[_make_valid_milestone(milestone_id="ms-other-top", session_id="m13-sess-OTHER", step_index=12)],
                match_summary=_clean_summary(),
                run_id="r_exp",
                scenario_id="sc_exp",
                out_dir=Path(tmp) / "adv06_outer_other_sess_ms_ok",
                arm_d_events=explicit_arm_d,
                arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                reproduction_records=[repro_rec],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
            )
            self.assertEqual(res_outer_other_sess_ok["stream_b_detached_count"], 1, res_outer_other_sess_ok)
            self.assertEqual(res_outer_other_sess_ok["stream_c_reproduction_sft_count"], 1, res_outer_other_sess_ok)

            # 4b-iii) R9 P0-02-C Micro-Edge B: Outer `(P1, H1)` inline milestone vs explicit Arm D `(P2, H2)` ID-only reference to the SAME milestone ID in authoritative table -> REJECTED!
            t13_p2 = _make_turn(step_index=13, img_path=img, probe_hypothesis_id="hyp-2")
            inc_p2 = _make_valid_incident(incident_id="incident-02")
            hyp_p2 = _make_valid_hypothesis(hypothesis_id="hyp-2", incident_id="incident-02", probe_step_index=13, decision_step_index=13)
            shared_ms_obj = _make_valid_milestone(milestone_id="ms-shared-id-only", incident_id="incident-02", impasse_sig="fp:incident-02", step_index=13)
            pr_outer_inline_p1 = _make_valid_proof(
                proof_id="P-outer-1",
                hypothesis_id="hyp-good-1",
                incident_id="incident-01",
                verifiedMilestoneId="ms-shared-id-only",
                recoveryEventId="",
                include_inline_records=False,
                verifiedMilestone=shared_ms_obj,
            )
            pr_arm_d_id_only_p2 = _make_valid_proof(
                proof_id="P-armd-2",
                hypothesis_id="hyp-2",
                incident_id="incident-02",
                step_index=13,
                verifiedMilestoneId="ms-shared-id-only",
                recoveryEventId="",
                include_inline_records=False,
            )
            repro_p2 = _make_valid_arm_e_attempt(event_id="incident-02", impasse_sig="fp:incident-02", img_path=img)
            explicit_arm_d_id_only = [
                {
                    "eventId": "incident-02",
                    "runId": "r_exp",
                    "scenarioId": "sc_exp",
                    "gameId": "GAME_ALPHA",
                    "reproductionEligible": True,
                    "matchSummary": _clean_summary(),
                    "incident": inc_p2,
                    "hypothesis": hyp_p2,
                    "proof": pr_arm_d_id_only_p2,
                    "turn": t13_p2,
                    "turns": [t10, t13_p2],
                }
            ]
            # First prove positive baseline WITHOUT conflicting outer `(P-outer-1, hyp-good-1)` -> Stream C == 1!
            res_id_only_ok = export_epistemic_flywheel_streams(
                turns=[t10, t13_p2],
                incidents=[inc_p2],
                hypotheses=[hyp_p2],
                proofs=[pr_arm_d_id_only_p2],
                milestones=[shared_ms_obj],
                match_summary=_clean_summary(),
                run_id="r_exp",
                scenario_id="sc_exp",
                out_dir=Path(tmp) / "adv06_id_only_ok",
                arm_d_events=explicit_arm_d_id_only,
                arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                reproduction_records=[repro_p2],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_p2["turn"]]},
            )
            self.assertEqual(res_id_only_ok["stream_c_reproduction_sft_count"], 1, res_id_only_ok)

            # Now ONLY replace outer proof with `(P-outer-1, hyp-good-1)` claiming inline `ms-shared-id-only` -> `1 -> 0` with `duplicate_tainted_milestone_id:ms-shared-id-only`!
            res_id_only_taint = export_epistemic_flywheel_streams(
                turns=[t10, t13_p2],
                incidents=[inc_p2],
                hypotheses=[hyp_p2],
                proofs=[pr_outer_inline_p1],
                milestones=[shared_ms_obj],
                match_summary=_clean_summary(),
                run_id="r_exp",
                scenario_id="sc_exp",
                out_dir=Path(tmp) / "adv06_id_only_taint",
                arm_d_events=explicit_arm_d_id_only,
                arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                reproduction_records=[repro_p2],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_p2["turn"]]},
            )
            self.assertEqual(res_id_only_taint["stream_c_reproduction_sft_count"], 0, res_id_only_taint)
            self.assertTrue(
                any(
                    d["reason"] == "unbound_to_eligible_arm_d_registry"
                    and "duplicate_tainted_milestone_id:ms-shared-id-only" in str((d.get("detail") or {}).get("arm_d_ineligible_reasons"))
                    for d in res_id_only_taint["rejected_details"]
                ),
                res_id_only_taint["rejected_details"],
            )

            # 4b-iv) R10 P0-02-C Micro-Edge A: Partial-scope malformed outer `milestones=[{"sessionId": "m13-sess-OTHER"}]` (missing `timelineEpoch`)
            # MUST NOT poison clean `m13-sess-1`, whereas `[{"sessionId": "m13-sess-1"}]` MUST fail closed for `m13-sess-1`!
            res_partial_other_ok = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[inc],
                hypotheses=[hyp],
                proofs=[_make_valid_proof()],
                milestones=[{"sessionId": "m13-sess-OTHER"}],
                match_summary=_clean_summary(),
                run_id="r_exp",
                scenario_id="sc_exp",
                out_dir=Path(tmp) / "adv06_r10_partial_other_malformed_ok",
                arm_d_events=explicit_arm_d,
                arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                reproduction_records=[repro_rec],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
            )
            self.assertEqual(res_partial_other_ok["stream_b_detached_count"], 1, res_partial_other_ok)
            self.assertEqual(res_partial_other_ok["stream_c_reproduction_sft_count"], 1, res_partial_other_ok)

            res_partial_same_fail = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[inc],
                hypotheses=[hyp],
                proofs=[_make_valid_proof()],
                milestones=[{"sessionId": "m13-sess-1"}],
                match_summary=_clean_summary(),
                run_id="r_exp",
                scenario_id="sc_exp",
                out_dir=Path(tmp) / "adv06_r10_partial_same_malformed_fail",
                arm_d_events=explicit_arm_d,
                arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                reproduction_records=[repro_rec],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
            )
            self.assertEqual(res_partial_same_fail["stream_b_detached_count"], 0, res_partial_same_fail)
            self.assertEqual(res_partial_same_fail["stream_c_reproduction_sft_count"], 0, res_partial_same_fail)

            # 4b-v) R10 P0-02-C Micro-Edge B: Proof `p2` in `m13-sess-1` referencing `ms-loc-01-open` with bogus inline `sessionId="m13-sess-OTHER"`
            # MUST still register & taint `ms-loc-01-open` under `p2`'s OWN scope `m13-sess-1` (failing `p1` in `m13-sess-1`)!
            pr_cross_scope_spoof = _make_valid_proof(
                proof_id="P-cross-spoof",
                hypothesis_id="hyp-other-spoof",
                incident_id="incident-01",
                verifiedMilestoneId="ms-loc-01-open",
                recoveryEventId="",
                include_inline_records=False,
                verifiedMilestone=_make_valid_milestone(milestone_id="ms-loc-01-open", session_id="m13-sess-OTHER", step_index=12),
            )
            res_cross_scope_taint = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[inc],
                hypotheses=[hyp],
                proofs=[_make_valid_proof(), pr_cross_scope_spoof],
                match_summary=_clean_summary(),
                run_id="r_exp",
                scenario_id="sc_exp",
                out_dir=Path(tmp) / "adv06_r10_cross_scope_inline_taint",
                arm_d_events=explicit_arm_d,
                arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                reproduction_records=[repro_rec],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
            )
            self.assertEqual(res_cross_scope_taint["stream_b_detached_count"], 0, res_cross_scope_taint)
            self.assertEqual(res_cross_scope_taint["stream_c_reproduction_sft_count"], 0, res_cross_scope_taint)
            self.assertTrue(
                any("duplicate_tainted_milestone_id:ms-loc-01-open" in str(d.get("detail")) for d in res_cross_scope_taint["rejected_details"]),
                res_cross_scope_taint["rejected_details"],
            )

            # 4b-vi) R11 P0-02-C Micro-Edge A: 5-dim partial-scope malformed `milestones=[{"timelineId": "tl-OTHER"}]` (missing `sessionId` & `timelineEpoch`)
            # MUST NOT poison `tl-main@ep0`, whereas `[{"timelineId": "tl-main"}]` MUST fail closed for `tl-main@ep0`!
            res_tl_other_ok = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[inc],
                hypotheses=[hyp],
                proofs=[_make_valid_proof()],
                milestones=[{"timelineId": "tl-OTHER"}],
                match_summary=_clean_summary(),
                run_id="r_exp",
                scenario_id="sc_exp",
                out_dir=Path(tmp) / "adv06_r11_partial_tl_other_ok",
                arm_d_events=explicit_arm_d,
                arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                reproduction_records=[repro_rec],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
            )
            self.assertEqual(res_tl_other_ok["stream_b_detached_count"], 1, res_tl_other_ok)
            self.assertEqual(res_tl_other_ok["stream_c_reproduction_sft_count"], 1, res_tl_other_ok)

            res_tl_same_fail = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[inc],
                hypotheses=[hyp],
                proofs=[_make_valid_proof()],
                milestones=[{"timelineId": "tl-main"}],
                match_summary=_clean_summary(),
                run_id="r_exp",
                scenario_id="sc_exp",
                out_dir=Path(tmp) / "adv06_r11_partial_tl_same_fail",
                arm_d_events=explicit_arm_d,
                arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                reproduction_records=[repro_rec],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
            )
            self.assertEqual(res_tl_same_fail["stream_b_detached_count"], 0, res_tl_same_fail)
            self.assertEqual(res_tl_same_fail["stream_c_reproduction_sft_count"], 0, res_tl_same_fail)

            # 4b-vii) R11 P0-02-C Micro-Edge B: Unscoped event & caller + `proof` declaring `runId="r", scenarioId="s"` MUST unify scope BEFORE Pass 1 & table lookup!
            # Positive baseline (`milestones_by_ck` has matching `verified=True`) -> eligible `1`; mutating ONLY authoritative `verified=False` -> `0`!
            ev_unscoped_proof_rs = copy.deepcopy(explicit_arm_d[0])
            ev_unscoped_proof_rs.pop("runId", None)
            ev_unscoped_proof_rs.pop("scenarioId", None)
            ev_unscoped_proof_rs["proof"] = _make_valid_proof(runId="r", scenarioId="s")
            auth_ms_rs_ok = _make_valid_milestone(step_index=12, verified=True)
            auth_ms_rs_bad = _make_valid_milestone(step_index=12, verified=False)
            ck_rs = ("r", "s", "m13-sess-1", "tl-main@ep0", "ms-loc-01-open")
            rep_rs_ok = evaluate_detachment_reproduction(
                arm_d_events=[ev_unscoped_proof_rs],
                arm_e_attempts=[repro_rec],
                arm_d_summaries_by_session={("r", "s", "m13-sess-1"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
                milestones_by_ck={ck_rs: auth_ms_rs_ok},
            )
            self.assertEqual(rep_rs_ok["eligible_verified_arm_d_events"], 1, rep_rs_ok)

            rep_rs_bad = evaluate_detachment_reproduction(
                arm_d_events=[ev_unscoped_proof_rs],
                arm_e_attempts=[repro_rec],
                arm_d_summaries_by_session={("r", "s", "m13-sess-1"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
                milestones_by_ck={ck_rs: auth_ms_rs_bad},
            )
            self.assertEqual(rep_rs_bad["eligible_verified_arm_d_events"], 0, rep_rs_bad)
            self.assertTrue(
                any("duplicate_tainted_milestone_id:ms-loc-01-open" in str(x) for x in rep_rs_bad["ineligible_arm_d_details"]),
                rep_rs_bad,
            )

            # 4c) Pass-1 cross-event `ev["milestones"]` tainting inside direct `evaluate_detachment_reproduction`!
            ev2_poison = {
                "eventId": "incident-poison",
                "runId": "r_exp",
                "scenarioId": "sc_exp",
                "gameId": "GAME_ALPHA",
                "reproductionEligible": False,
                "milestones": [_make_valid_milestone(step_index=12, verified=False)],
            }
            rep_xev_taint = evaluate_detachment_reproduction(
                arm_d_events=[explicit_arm_d[0], ev2_poison],
                arm_e_attempts=[repro_rec],
                arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
            )
            self.assertEqual(rep_xev_taint["eligible_verified_arm_d_events"], 0, rep_xev_taint)
            self.assertTrue(
                any("duplicate_tainted_milestone_id:ms-loc-01-open" in str(x) for x in rep_xev_taint["ineligible_arm_d_details"]),
                rep_xev_taint,
            )

            # 4d) R12 P0-02-C Event-Level Outcome Table Unified 5-Dim Scope Matching:
            # Test BOTH `ev["milestones"]` AND `ev["recoveryEvents"]` across ALL 4 single-variable cases:
            # `tl-OTHER` (PASSES `1`), `tl-main` (FAILS `0`), `epoch=9` (PASSES `1`), `epoch=0` (FAILS `0`)!
            for tbl_key in ("milestones", "recoveryEvents"):
                for tag_ev_t, rec_entry, exp_cnt in (
                    ("tl_other", {"timelineId": "tl-OTHER"}, 1),
                    ("tl_same", {"timelineId": "tl-main"}, 0),
                    ("ep_other", {"timelineEpoch": 9}, 1),
                    ("ep_same", {"timelineEpoch": 0}, 0),
                ):
                    ev_tbl_mut = copy.deepcopy(explicit_arm_d[0])
                    ev_tbl_mut[tbl_key] = [rec_entry]
                    rep_ev_tbl = evaluate_detachment_reproduction(
                        arm_d_events=[ev_tbl_mut],
                        arm_e_attempts=[repro_rec],
                        arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                        arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                        arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
                    )
                    self.assertEqual(
                        rep_ev_tbl["eligible_verified_arm_d_events"],
                        exp_cnt,
                        f"{tbl_key}:{tag_ev_t}: {rep_ev_tbl}",
                    )
                    self.assertEqual(
                        rep_ev_tbl["unassisted_reproduced_events"],
                        exp_cnt,
                        f"{tbl_key}:{tag_ev_t}: {rep_ev_tbl}",
                    )

            # 4e) R12 P0-02-C Second incomplete event (`ev2` lacking incident/hypothesis/proof/turns) carrying partial-scope table:
            # Pass-1 still registers 5-dim scope constraints (`tl-OTHER` / `epoch=9` leaves `ev1` PASSING `1`, while `tl-main` / `epoch=0` fails `ev1` to `0`)!
            for tbl_key, rec_pass, rec_fail in (
                ("milestones", {"timelineId": "tl-OTHER"}, {"timelineId": "tl-main"}),
                ("recoveryEvents", {"timelineEpoch": 9}, {"timelineEpoch": 0}),
            ):
                ev2_partial_pass = {
                    "eventId": f"inc-ev2-{tbl_key}-pass",
                    "runId": "r_exp",
                    "scenarioId": "sc_exp",
                    "gameId": "GAME_ALPHA",
                    "reproductionEligible": False,
                    tbl_key: [rec_pass],
                }
                ev2_partial_fail = {
                    "eventId": f"inc-ev2-{tbl_key}-fail",
                    "runId": "r_exp",
                    "scenarioId": "sc_exp",
                    "gameId": "GAME_ALPHA",
                    "reproductionEligible": False,
                    tbl_key: [rec_fail],
                }
                rep_ev2_p = evaluate_detachment_reproduction(
                    arm_d_events=[explicit_arm_d[0], ev2_partial_pass],
                    arm_e_attempts=[repro_rec],
                    arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                    arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                    arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
                )
                self.assertEqual(rep_ev2_p["eligible_verified_arm_d_events"], 1, f"ev2 pass {tbl_key}: {rep_ev2_p}")

                rep_ev2_f = evaluate_detachment_reproduction(
                    arm_d_events=[explicit_arm_d[0], ev2_partial_fail],
                    arm_e_attempts=[repro_rec],
                    arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                    arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                    arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
                )
                self.assertEqual(rep_ev2_f["eligible_verified_arm_d_events"], 0, f"ev2 fail {tbl_key}: {rep_ev2_f}")

            # 4f) R13 P0-02-C Unscoped Second Event With Record-Level `runId="r_exp", scenarioId="sc_exp"` Conflict:
            # Main `ev1` (`r_exp`/`sc_exp`) carries valid authoritative `ev1["milestones"]` (`verified=True`).
            # Unscoped `ev2` carrying a record with `runId="r_OTHER"` leaves `ev1` PASSING (`1`);
            # mutating ONLY that record to `runId="r_exp", scenarioId="sc_exp", verified=False` MUST land on the SAME composite key and taint `ev1` (`0`)!
            ev1_with_auth_ms = copy.deepcopy(explicit_arm_d[0])
            ev1_with_auth_ms["milestones"] = [_make_valid_milestone(step_index=12, verified=True)]
            ev2_unscoped_other_run = {
                "eventId": "inc-ev2-unscoped-other",
                "gameId": "GAME_ALPHA",
                "reproductionEligible": False,
                "milestones": [_make_valid_milestone(step_index=12, runId="r_OTHER", scenarioId="sc_exp", verified=False)],
            }
            rep_unsc_other_ok = evaluate_detachment_reproduction(
                arm_d_events=[ev1_with_auth_ms, ev2_unscoped_other_run],
                arm_e_attempts=[repro_rec],
                arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
            )
            self.assertEqual(rep_unsc_other_ok["eligible_verified_arm_d_events"], 1, rep_unsc_other_ok)

            ev2_unscoped_same_run_bad = {
                "eventId": "inc-ev2-unscoped-same-bad",
                "gameId": "GAME_ALPHA",
                "reproductionEligible": False,
                "milestones": [_make_valid_milestone(step_index=12, runId="r_exp", scenarioId="sc_exp", verified=False)],
            }
            rep_unsc_same_fail = evaluate_detachment_reproduction(
                arm_d_events=[ev1_with_auth_ms, ev2_unscoped_same_run_bad],
                arm_e_attempts=[repro_rec],
                arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
            )
            self.assertEqual(rep_unsc_same_fail["eligible_verified_arm_d_events"], 0, rep_unsc_same_fail)
            self.assertTrue(
                any("duplicate_tainted_milestone_id:ms-loc-01-open" in str(x) for x in rep_unsc_same_fail["ineligible_arm_d_details"]),
                rep_unsc_same_fail,
            )

            # 4g) R13 P0-02-C Event-Level Foreign-Timeline Record Sharing Arm E's Outcome ID MUST NOT Enter Current Trajectory Ban Set:
            # `ev["milestones"] = [{"timelineId": "tl-OTHER", "milestoneId": "arm-e-ms-s20"}]` (and symmetric recovery) keeps Arm E reproduced (`1`)!
            for tbl_k_ban, foreign_ban_row in (
                ("milestones", {"timelineId": "tl-OTHER", "milestoneId": "arm-e-ms-s20"}),
                ("recoveryEvents", {"timelineId": "tl-OTHER", "recoveryEventId": "arm-e-rec-s20"}),
            ):
                ev_foreign_ban = copy.deepcopy(explicit_arm_d[0])
                ev_foreign_ban[tbl_k_ban] = [foreign_ban_row]
                rep_fban = evaluate_detachment_reproduction(
                    arm_d_events=[ev_foreign_ban],
                    arm_e_attempts=[repro_rec],
                    arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                    arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                    arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
                )
                self.assertEqual(rep_fban["eligible_verified_arm_d_events"], 1, f"{tbl_k_ban}: {rep_fban}")
                self.assertEqual(rep_fban["unassisted_reproduced_events"], 1, f"{tbl_k_ban}: {rep_fban}")

            # 4h) R13 P0-02-C Empty Event-Level Lists (`[]`) Match Outer Empty Lists (`milestones=[]` / `recovery_events=[]`):
            ev_empty_tbls = copy.deepcopy(explicit_arm_d[0])
            ev_empty_tbls["milestones"] = []
            ev_empty_tbls["recoveryEvents"] = []
            rep_empty_tbls = evaluate_detachment_reproduction(
                arm_d_events=[ev_empty_tbls],
                arm_e_attempts=[repro_rec],
                arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
            )
            self.assertEqual(rep_empty_tbls["eligible_verified_arm_d_events"], 1, rep_empty_tbls)
            self.assertEqual(rep_empty_tbls["unassisted_reproduced_events"], 1, rep_empty_tbls)

            # 4i) R14 P0-02-C Invalid-Scope Proof (`runId=None`) MUST NOT Poison Clean Milestone/Recovery Ownership:
            bad_none_run_proof = {
                "runId": None,
                "sessionId": "m13-sess-1",
                "timelineId": "tl-main",
                "timelineEpoch": 0,
                "proofId": "P-bad-none-run",
                "hypothesisId": "H-bad-none-run",
                "verifiedMilestoneId": "ms-loc-01-open",
                "recoveryEventId": "rec-s12",
            }
            res_none_pr_ok = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[inc],
                hypotheses=[hyp],
                proofs=[_make_valid_proof(), bad_none_run_proof],
                match_summary=_clean_summary(),
                run_id="r_exp",
                scenario_id="sc_exp",
                out_dir=Path(tmp) / "adv06_r14_none_run_proof_ok",
                arm_d_events=explicit_arm_d,
                arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                reproduction_records=[repro_rec],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
            )
            self.assertEqual(res_none_pr_ok["stream_b_detached_count"], 1, res_none_pr_ok)
            self.assertEqual(res_none_pr_ok["stream_c_reproduction_sft_count"], 1, res_none_pr_ok)

            # 4j) R14 P0-02-C Parent Event Scope Floor on Malformed Child Patterns (Symmetric Milestone & Recovery):
            # When `ev2` explicitly belongs to `"r_OTHER"`, child `{"runId": None, "timelineId": "tl-main"}` stays pinned to `"r_OTHER"` (clean `ev1` in `"r_exp"` PASSES `1`);
            # mutating ONLY `ev2["runId"] = "r_exp"` pins it to `"r_exp"` and rejects `ev1` (`0`)!
            for tbl_k_fl in ("milestones", "recoveryEvents"):
                ev2_other_parent = {
                    "eventId": f"ev2-floor-other-{tbl_k_fl}",
                    "runId": "r_OTHER",
                    "scenarioId": "sc_exp",
                    "gameId": "GAME_ALPHA",
                    "reproductionEligible": False,
                    tbl_k_fl: [{"runId": None, "timelineId": "tl-main"}],
                }
                rep_fl_other = evaluate_detachment_reproduction(
                    arm_d_events=[explicit_arm_d[0], ev2_other_parent],
                    arm_e_attempts=[repro_rec],
                    arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                    arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                    arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
                )
                self.assertEqual(rep_fl_other["eligible_verified_arm_d_events"], 1, f"other parent {tbl_k_fl}: {rep_fl_other}")

                ev2_same_parent = copy.deepcopy(ev2_other_parent)
                ev2_same_parent["runId"] = "r_exp"
                rep_fl_same = evaluate_detachment_reproduction(
                    arm_d_events=[explicit_arm_d[0], ev2_same_parent],
                    arm_e_attempts=[repro_rec],
                    arm_d_summaries_by_session={("r_exp", "sc_exp", "m13-sess-1"): _clean_summary()},
                    arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                    arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_rec["turn"]]},
                )
                self.assertEqual(rep_fl_same["eligible_verified_arm_d_events"], 0, f"same parent {tbl_k_fl}: {rep_fl_same}")

    def test_adv_07_full_trajectory_authoritative_summary_no_broadcast_no_inline_fallback(self) -> None:
        """[P1-01] Independent Arm E authoritative summary gate, NO inline `authoritativeSummary` fallback on Arm D, and NO broadcasting a single `match_summary` across multiple sessions."""
        self.assertFalse(verify_dual_zero_quality_gate(_clean_summary(), candidate_summary="bad", candidate_summary_present=True)[0])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "s12.png"
            _write_png(img)
            t10 = _make_turn(step_index=10, img_path=img)
            t12 = _make_turn(step_index=12, img_path=img, probe_hypothesis_id="hyp-good-1")
            arm_d = [
                {
                    "eventId": "incident-01",
                    "gameId": "GAME_ALPHA",
                    "reproductionEligible": True,
                    "matchSummary": _clean_summary(),
                    "authoritativeSummary": _clean_summary(),
                    "incident": _make_valid_incident(),
                    "hypothesis": _make_valid_hypothesis(),
                    "proof": _make_valid_proof(),
                    "turn": t12,
                    "turns": [t10, t12],
                }
            ]
            arm_e = [_make_valid_arm_e_attempt(event_id="incident-01", impasse_sig="fp:incident-01", img_path=img)]
            e_turns = {"arm-e-traj-1": [arm_e[0]["turn"]]}

            # 1) Arm D passes, Arm E authoritative summary fails (`auditRejections=1`) -> 0 reproduced!
            rep_fail_e = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=arm_e,
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": {"illegalActionLoops": 0, "auditRejections": 1}},
                arm_e_turns_by_trajectory=e_turns,
            )
            self.assertEqual(rep_fail_e["eligible_verified_arm_d_events"], 1, rep_fail_e)
            self.assertEqual(rep_fail_e["unassisted_reproduced_events"], 0, rep_fail_e)

            # 2) Arm D missing from `arm_d_summaries_by_session` MUST NOT read inline `ev["authoritativeSummary"]`!
            rep_no_d_sum = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=arm_e,
                arm_d_summaries_by_session=None,
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory=e_turns,
            )
            self.assertEqual(rep_no_d_sum["eligible_verified_arm_d_events"], 0, rep_no_d_sum)

            # 3) Multi-session export with 1 `match_summary` lacking `sessionId` MUST NOT broadcast across 2 distinct sessions!
            t10_s2 = _make_turn(step_index=10, img_path=img, session_id="m13-sess-2")
            res_multi = export_epistemic_flywheel_streams(
                turns=[t10, t12, t10_s2],
                incidents=[_make_valid_incident()],
                hypotheses=[_make_valid_hypothesis()],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                out_dir=root / "adv07_multi_sess",
            )
            self.assertEqual(res_multi["stream_a_sft_count"], 0, res_multi)
            self.assertEqual(res_multi["stream_b_detached_count"], 0, res_multi)

            # [S6-09] Section 6 / P1-01: String key `"r/s/u"` (`auditRejections=1`) vs clean `match_summary` / tuple key `("r","s","u")` conflict MUST taint and fail closed (including explicit `arm_d_events`)!
            res_key_conf = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[_make_valid_incident()],
                hypotheses=[_make_valid_hypothesis()],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                run_id="r",
                scenario_id="s",
                arm_d_summaries_by_session={"r/s/m13-sess-1": {"illegalActionLoops": 0, "auditRejections": 1}},
                out_dir=root / "adv07_str_vs_tuple_conf",
            )
            self.assertEqual(res_key_conf["stream_a_sft_count"], 0, res_key_conf)
            self.assertEqual(res_key_conf["stream_b_detached_count"], 0, res_key_conf)

            rep_key_conf = evaluate_detachment_reproduction(
                arm_d_events=[dict(arm_d[0], runId="r", scenarioId="s")],
                arm_e_attempts=arm_e,
                arm_d_summaries_by_session={
                    "r/s/m13-sess-1": {"illegalActionLoops": 0, "auditRejections": 1},
                    ("r", "s", "m13-sess-1"): _clean_summary(),
                },
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory=e_turns,
            )
            self.assertEqual(rep_key_conf["eligible_verified_arm_d_events"], 0, rep_key_conf)

            # 5) R7 & R8 P1-01 Micro-Edges: Explicit `arm_d_events` passed into `export_epistemic_flywheel_streams` MUST inherit `match_summary` conflict taint (EVEN with whitespace-padded `run_id="r "`!)
            for tag_rid, rid_in in (("canonical", "r"), ("padded", "r ")):
                res_arm_d_sum_taint = export_epistemic_flywheel_streams(
                    turns=[t10, t12],
                    incidents=[_make_valid_incident()],
                    hypotheses=[_make_valid_hypothesis()],
                    proofs=[_make_valid_proof()],
                    match_summary={"illegalActionLoops": 0, "auditRejections": 1},
                    run_id=rid_in,
                    scenario_id="s",
                    arm_d_events=[dict(arm_d[0], runId="r", scenarioId="s")],
                    arm_d_summaries_by_session={("r", "s", "m13-sess-1"): _clean_summary()},
                    reproduction_records=arm_e,
                    arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                    arm_e_turns_by_trajectory=e_turns,
                    out_dir=root / f"adv07_explicit_arm_d_sum_taint_{tag_rid}",
                )
                self.assertEqual(res_arm_d_sum_taint["stream_c_reproduction_sft_count"], 0, f"{tag_rid}: {res_arm_d_sum_taint}")
                self.assertTrue(
                    any(
                        d["reason"] == "unbound_to_eligible_arm_d_registry"
                        and "missing_or_invalid_authoritative_quality_summary" in str((d.get("detail") or {}).get("arm_d_ineligible_reasons"))
                        for d in res_arm_d_sum_taint["rejected_details"]
                    ),
                    f"{tag_rid}: {res_arm_d_sum_taint['rejected_details']}",
                )

            # 6) R9 P1-01 Micro-Edges:
            # (a) Single unified reconciled summary table: explicit `arm_d_events` without `arm_d_summaries_by_session` receives the EXACT SAME reconciled single-session `match_summary` as derived Arm D (`stream_c == 1`)!
            res_unified_sum = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[_make_valid_incident()],
                hypotheses=[_make_valid_hypothesis()],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                run_id="r",
                scenario_id="s",
                arm_d_events=[dict(arm_d[0], runId="r", scenarioId="s")],
                reproduction_records=arm_e,
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory=e_turns,
                out_dir=root / "adv07_unified_summary_explicit_arm_d",
            )
            self.assertEqual(res_unified_sum["stream_c_reproduction_sft_count"], 1, res_unified_sum)

            # (b) Whitespace-only event-level `ev["runId"] = "   "` MUST fail closed instead of silently becoming `""`!
            rep_ws_ev_run = evaluate_detachment_reproduction(
                arm_d_events=[dict(arm_d[0], runId="   ", scenarioId="s")],
                arm_e_attempts=arm_e,
                arm_d_summaries_by_session={("r", "s", "m13-sess-1"): _clean_summary(), ("", "s", "m13-sess-1"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory=e_turns,
                run_id="r",
                scenario_id="s",
            )
            self.assertEqual(rep_ws_ev_run["eligible_verified_arm_d_events"], 0, rep_ws_ev_run)
            self.assertTrue(
                any("arm_d_invalid_or_blank_run_or_scenario_id" in str(x) for x in rep_ws_ev_run["ineligible_arm_d_details"]),
                rep_ws_ev_run,
            )

            # 7) R10 P1-01 Micro-Edges:
            # (a) Explicit `ev["runId"] = None` and `ev["scenarioId"] = None` MUST fail closed (ONLY omitted key inherits outer fallback)!
            for none_field in ("runId", "scenarioId"):
                bad_none_ev = dict(arm_d[0], runId="r", scenarioId="s")
                bad_none_ev[none_field] = None
                rep_none_ev = evaluate_detachment_reproduction(
                    arm_d_events=[bad_none_ev],
                    arm_e_attempts=arm_e,
                    arm_d_summaries_by_session={("r", "s", "m13-sess-1"): _clean_summary()},
                    arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                    arm_e_turns_by_trajectory=e_turns,
                    run_id="r",
                    scenario_id="s",
                )
                self.assertEqual(rep_none_ev["eligible_verified_arm_d_events"], 0, f"{none_field}=None: {rep_none_ev}")
                self.assertTrue(
                    any("arm_d_invalid_or_blank_run_or_scenario_id" in str(x) for x in rep_none_ev["ineligible_arm_d_details"]),
                    f"{none_field}=None: {rep_none_ev}",
                )

            # (b) Pre-dedup raw multi-session detection: session `m13-sess-2`'s turns ALL collide on duplicate `stepIndex=10` (dropped from `turns_by_ck`),
            # yet unscoped `match_summary` (missing `sessionId`) MUST NOT silently auto-bind to `m13-sess-1`!
            t10_s2_dup_a = _make_turn(step_index=10, img_path=img, session_id="m13-sess-2", receipt_id="disp-s2-a")
            t10_s2_dup_b = _make_turn(step_index=10, img_path=img, session_id="m13-sess-2", receipt_id="disp-s2-b")
            res_prededup_multi = export_epistemic_flywheel_streams(
                turns=[t10, t12, t10_s2_dup_a, t10_s2_dup_b],
                incidents=[_make_valid_incident()],
                hypotheses=[_make_valid_hypothesis()],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                run_id="r",
                scenario_id="s",
                out_dir=root / "adv07_r10_prededup_multi_sess",
            )
            self.assertEqual(res_prededup_multi["stream_a_sft_count"], 0, res_prededup_multi)
            self.assertEqual(res_prededup_multi["stream_b_detached_count"], 0, res_prededup_multi)

            # 8) R11 P1-01 Micro-Edge: Authoritative summary map value declaring invalid `runId=None` or mismatched `sessionId="m13-sess-OTHER"`
            # MUST taint `("r", "s", "m13-sess-1")` AND block even a clean `match_summary` fallback from overwriting it!
            for tag_sv, bad_sum_val in (
                ("none_run_and_other_sess", {"runId": None, "sessionId": "m13-sess-OTHER", "illegalActionLoops": 0, "auditRejections": 0}),
                ("none_run_only", {"runId": None, "illegalActionLoops": 0, "auditRejections": 0}),
                ("other_sess_only", {"sessionId": "m13-sess-OTHER", "illegalActionLoops": 0, "auditRejections": 0}),
                ("blank_sc_only", {"scenarioId": "   ", "illegalActionLoops": 0, "auditRejections": 0}),
            ):
                rep_bad_sval = evaluate_detachment_reproduction(
                    arm_d_events=[dict(arm_d[0], runId="r", scenarioId="s")],
                    arm_e_attempts=arm_e,
                    arm_d_summaries_by_session={("r", "s", "m13-sess-1"): bad_sum_val},
                    arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                    arm_e_turns_by_trajectory=e_turns,
                    run_id="r",
                    scenario_id="s",
                )
                self.assertEqual(rep_bad_sval["eligible_verified_arm_d_events"], 0, f"{tag_sv}: {rep_bad_sval}")

                res_bad_sval = export_epistemic_flywheel_streams(
                    turns=[t10, t12],
                    incidents=[_make_valid_incident()],
                    hypotheses=[_make_valid_hypothesis()],
                    proofs=[_make_valid_proof()],
                    match_summary=_clean_summary(),
                    run_id="r",
                    scenario_id="s",
                    arm_d_summaries_by_session={("r", "s", "m13-sess-1"): bad_sum_val},
                    out_dir=root / f"adv07_r11_bad_sum_val_{tag_sv}",
                )
                self.assertEqual(res_bad_sval["stream_a_sft_count"], 0, f"{tag_sv}: {res_bad_sval}")
                self.assertEqual(res_bad_sval["stream_b_detached_count"], 0, f"{tag_sv}: {res_bad_sval}")

    def test_adv_08_explicit_identity_fail_closed_obs_index_and_top_level_refs(self) -> None:
        """[P1-02] Public `validate_epistemic_incident_and_query` fails closed when `obs_index=None`; missing `timelineId` rejected; fake `s999` cannot unlock duplicate fingerprint."""
        ok_no_obs, r_no_obs = validate_epistemic_incident_and_query(
            _make_valid_incident(),
            native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
            obs_index=None,
        )
        self.assertFalse(ok_no_obs)
        self.assertIn("missing_authoritative_obs_index", r_no_obs)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "s12.png"
            _write_png(img)
            t10 = _make_turn(step_index=10, img_path=img)
            t12 = _make_turn(step_index=12, img_path=img, probe_hypothesis_id="hyp-good-1")

            res_ntl = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[_make_valid_incident(timeline_id="")],
                hypotheses=[_make_valid_hypothesis()],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                out_dir=root / "adv08_notl",
            )
            self.assertEqual(res_ntl["stream_a_sft_count"], 0)

            inc_1 = _make_valid_incident(incident_id="incident-01", step_index=10, evidenceRefs=["s10"])
            inc_dup_fake = _make_valid_incident(
                incident_id="incident-02",
                step_index=10,
                semanticFingerprint="fp:incident-01",
                hasNewEvidenceSinceLastRequest=True,
                evidenceRefs=["s10", "s999"],
            )
            res_df = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[inc_1, inc_dup_fake],
                hypotheses=[],
                proofs=[],
                match_summary=_clean_summary(),
                out_dir=root / "adv08_dup_s999",
            )
            self.assertEqual(res_df["stream_a_sft_count"], 1, res_df)
            self.assertTrue(
                any(d["id"] == "incident-02" and "unresolvable_or_future_incident_evidence_ref:s999" in str(d.get("detail")) for d in res_df["rejected_details"]),
                res_df["rejected_details"],
            )

            # R5 P1-02: Cross-trajectory entity inside `obs_index` MUST be rejected in BOTH `validate_epistemic_incident_and_query` AND `verify_knowledge_proof_strict`!
            t10_other_sess = _make_turn(step_index=10, img_path=img, session_id="m13-sess-OTHER")
            t12_other_sess = _make_turn(step_index=12, img_path=img, session_id="m13-sess-OTHER", probe_hypothesis_id="hyp-good-1")
            ok_x_inc, r_x_inc = validate_epistemic_incident_and_query(
                _make_valid_incident(session_id="m13-sess-1"),
                native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                obs_index=_build_stage_aware_observation_index([t10_other_sess]),
            )
            self.assertFalse(ok_x_inc)
            self.assertTrue(any("unresolvable_or_future_incident_evidence_ref:s10" in r for r in r_x_inc), r_x_inc)

            p_kw_12 = _auth_proof_kwargs([t10, t12])
            ok_x_prf, r_x_prf = verify_knowledge_proof_strict(
                _make_valid_proof(),
                hypothesis=_make_valid_hypothesis(),
                incident=_make_valid_incident(),
                turn=t12,
                obs_index=_build_stage_aware_observation_index([t12_other_sess]),
                receipts_by_id=p_kw_12["receipts_by_id"],
                actual_dispatched_probe_count=1,
                actual_dispatched_probe_receipt_ids={"dispatch-s12"},
            )
            self.assertFalse(ok_x_prf)
            self.assertTrue(any("unresolvable_or_cross_trajectory_before_observation" in r for r in r_x_prf), r_x_prf)

            # R7 P1-02 Micro-Edges:
            # 1) Delayed `s20-after` belonging to a DIFFERENT `runId` (same session/timeline/step!) -> REJECTED in `verify_knowledge_proof_strict`!
            t20_other_run = _make_turn(step_index=20, img_path=img, runId="run-OTHER", scenarioId="match-01")
            t12_main_run = _make_turn(step_index=12, img_path=img, probe_hypothesis_id="hyp-good-1", runId="run-MAIN", scenarioId="match-01")
            ok_xrun_after, r_xrun_after = verify_knowledge_proof_strict(
                _make_valid_proof(afterEvidenceRefs=["s20-after"]),
                hypothesis=_make_valid_hypothesis(),
                incident=_make_valid_incident(),
                turn=t12_main_run,
                obs_index=_build_stage_aware_observation_index([t10, t12_main_run, t20_other_run]),
                receipts_by_id=_build_strict_receipt_index_for_turns([t10, t12_main_run])[0],
                actual_dispatched_probe_count=1,
                actual_dispatched_probe_receipt_ids={"dispatch-s12"},
                run_id="run-MAIN",
                scenario_id="match-01",
            )
            self.assertFalse(ok_xrun_after, r_xrun_after)
            self.assertTrue(any("unresolvable_or_cross_trajectory_after_observation:s20-after" in r for r in r_xrun_after), r_xrun_after)

            # 2) `obs_index` entity with `ent["obs"] != ent["turn"]["observationBefore"]` tampered -> REJECTED!
            tampered_obs_idx = _build_stage_aware_observation_index([t10, t12])
            tampered_obs_idx["by_step_stage"][(10, "before")]["obs"] = {"surfaceHash": "spoofed_hash"}
            ok_tamp_inc, r_tamp_inc = validate_epistemic_incident_and_query(
                _make_valid_incident(),
                native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                obs_index=tampered_obs_idx,
            )
            self.assertFalse(ok_tamp_inc, r_tamp_inc)
            self.assertTrue(any("unresolvable_or_future_incident_evidence_ref:s10" in r for r in r_tamp_inc), r_tamp_inc)

            # 3) R8 P1-02 Micro-Edges:
            # 3a) ONLY tamper `ent["runId"] = "run-OTHER"` (keeping `ent["turn"]` valid!) -> REJECTED!
            tamp_run_idx = _build_stage_aware_observation_index([t10, t12_main_run])
            tamp_run_idx["by_step_stage"][(10, "before")]["runId"] = "run-OTHER"
            ok_trun, r_trun = validate_epistemic_incident_and_query(
                _make_valid_incident(),
                native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                obs_index=tamp_run_idx,
                run_id="run-MAIN",
                scenario_id="match-01",
            )
            self.assertFalse(ok_trun, r_trun)
            self.assertTrue(any("unresolvable_or_future_incident_evidence_ref:s10" in r for r in r_trun), r_trun)

            # 3b) ONLY tamper `by_step_stage[(20, "after")] = ent_s12_after` -> requesting `s20-after` REJECTED!
            tamp_key_idx = _build_stage_aware_observation_index([t10, t12_main_run])
            tamp_key_idx["by_step_stage"][(20, "after")] = tamp_key_idx["by_step_stage"][(12, "after")]
            ok_tkey, r_tkey = verify_knowledge_proof_strict(
                _make_valid_proof(afterEvidenceRefs=["s20-after"]),
                hypothesis=_make_valid_hypothesis(),
                incident=_make_valid_incident(),
                turn=t12_main_run,
                obs_index=tamp_key_idx,
                receipts_by_id=_build_strict_receipt_index_for_turns([t10, t12_main_run])[0],
                actual_dispatched_probe_count=1,
                actual_dispatched_probe_receipt_ids={"dispatch-s12"},
                run_id="run-MAIN",
                scenario_id="match-01",
            )
            self.assertFalse(ok_tkey, r_tkey)
            self.assertTrue(any("unresolvable_or_cross_trajectory_after_observation:s20-after" in r for r in r_tkey), r_tkey)

            # 3c) ONLY tamper `ent["texts"] = ["SPOOFED_TEXT"]` (keeping `ent["obs"]` valid!) -> REJECTED!
            tamp_txt_idx = _build_stage_aware_observation_index([t10, t12])
            tamp_txt_idx["by_step_stage"][(10, "before")]["texts"] = ["SPOOFED_TEXT"]
            ok_ttxt, r_ttxt = validate_epistemic_incident_and_query(
                _make_valid_incident(),
                native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                obs_index=tamp_txt_idx,
            )
            self.assertFalse(ok_ttxt, r_ttxt)
            self.assertTrue(any("unresolvable_or_future_incident_evidence_ref:s10" in r for r in r_ttxt), r_ttxt)

            # 3d) R9 P1-02 Micro-Edge: Missing mandatory entity keys (`del ent["texts"]`, `del ent["entity_id"]`) OR `ent["runId"] = None` MUST fail closed cleanly (ZERO `KeyError`)!
            for tag_miss, mutator in (
                ("del_texts", lambda e: e.pop("texts", None)),
                ("del_entity_id", lambda e: e.pop("entity_id", None)),
                ("none_run_id", lambda e: e.__setitem__("runId", None)),
                ("none_scenario_id", lambda e: e.__setitem__("scenarioId", None)),
            ):
                miss_idx = _build_stage_aware_observation_index([t10, t12])
                mutator(miss_idx["by_step_stage"][(10, "before")])
                ok_miss_e, r_miss_e = validate_epistemic_incident_and_query(
                    _make_valid_incident(),
                    native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                    obs_index=miss_idx,
                )
                self.assertFalse(ok_miss_e, f"{tag_miss} unexpectedly passed: {r_miss_e}")
                self.assertTrue(any("unresolvable_or_future_incident_evidence_ref:s10" in r for r in r_miss_e), f"{tag_miss}: {r_miss_e}")

            # 3e) R11 P1-02 Micro-Edge: Raw observation turns with explicit `runId=None` / `"   "` / `scenarioId=None`
            # (indexed via `_build_stage_aware_observation_index` with ZERO post-tampering!) MUST fail closed for BOTH delayed `after` AND prior `before` observations!
            for tag_raw, field_raw, val_raw in (
                ("none_run", "runId", None),
                ("blank_run", "runId", "   "),
                ("none_sc", "scenarioId", None),
            ):
                # Delayed `after` observation `s20-after`:
                t20_bad_raw = _make_turn(step_index=20, img_path=img, runId="run-MAIN", scenarioId="match-01")
                t20_bad_raw[field_raw] = val_raw
                ok_raw_after, r_raw_after = verify_knowledge_proof_strict(
                    _make_valid_proof(afterEvidenceRefs=["s20-after"]),
                    hypothesis=_make_valid_hypothesis(),
                    incident=_make_valid_incident(),
                    turn=t12_main_run,
                    obs_index=_build_stage_aware_observation_index([t10, t12_main_run, t20_bad_raw]),
                    receipts_by_id=_build_strict_receipt_index_for_turns([t10, t12_main_run])[0],
                    actual_dispatched_probe_count=1,
                    actual_dispatched_probe_receipt_ids={"dispatch-s12"},
                    run_id="run-MAIN",
                    scenario_id="match-01",
                )
                self.assertFalse(ok_raw_after, f"after {tag_raw} unexpectedly passed: {r_raw_after}")
                self.assertTrue(
                    any("unresolvable_or_cross_trajectory_after_observation:s20-after" in r for r in r_raw_after),
                    f"after {tag_raw}: {r_raw_after}",
                )

                # Prior `before` observation `s10-before`:
                t10_bad_raw = _make_turn(step_index=10, img_path=img, runId="run-MAIN", scenarioId="match-01")
                t10_bad_raw[field_raw] = val_raw
                ok_raw_before, r_raw_before = verify_knowledge_proof_strict(
                    _make_valid_proof(beforeEvidenceRefs=["s10-before", "s12-before"]),
                    hypothesis=_make_valid_hypothesis(),
                    incident=_make_valid_incident(),
                    turn=t12_main_run,
                    obs_index=_build_stage_aware_observation_index([t10_bad_raw, t12_main_run]),
                    receipts_by_id=_build_strict_receipt_index_for_turns([t10_bad_raw, t12_main_run])[0],
                    actual_dispatched_probe_count=1,
                    actual_dispatched_probe_receipt_ids={"dispatch-s12"},
                    run_id="run-MAIN",
                    scenario_id="match-01",
                )
                self.assertFalse(ok_raw_before, f"before {tag_raw} unexpectedly passed: {r_raw_before}")
                self.assertTrue(
                    any("unresolvable_or_cross_trajectory_before_observation:s10-before" in r for r in r_raw_before),
                    f"before {tag_raw}: {r_raw_before}",
                )
                ok_raw_inc, r_raw_inc = validate_epistemic_incident_and_query(
                    _make_valid_incident(),
                    native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                    obs_index=_build_stage_aware_observation_index([t10_bad_raw, t12_main_run]),
                    run_id="run-MAIN",
                    scenario_id="match-01",
                )
                self.assertFalse(ok_raw_inc, f"inc {tag_raw} unexpectedly passed: {r_raw_inc}")
                self.assertTrue(
                    any("unresolvable_or_future_incident_evidence_ref:s10" in r for r in r_raw_inc),
                    f"inc {tag_raw}: {r_raw_inc}",
                )

            # 3f) R14 P1-02 Direct `validate_epistemic_incident_and_query` Anchor-Turn Scope Conflict + Batch-Safe `stepIndex` Guard:
            # (a) `incident(stepIndex=10, runId="R1")` with evidence refs pointing to `s9(R1)` while anchor `t10` declares `runId="R2"` (or `None`)
            # MUST be rejected BOTH with `dedup_turns_by_step` provided AND with `dedup_turns_by_step=None` (`obs_index` only)!
            t9_r1 = _make_turn(step_index=9, img_path=img, runId="R1", scenarioId="match-01")
            t10_r1 = _make_turn(step_index=10, img_path=img, runId="R1", scenarioId="match-01")
            t10_r2 = _make_turn(step_index=10, img_path=img, runId="R2", scenarioId="match-01")
            t10_none_r = _make_turn(step_index=10, img_path=img, runId=None, scenarioId="match-01")
            inc_r1_ref_s9 = _make_valid_incident(
                incident_id="inc-r14-s9",
                step_index=10,
                runId="R1",
                scenarioId="match-01",
                evidenceRefs=["s9"],
                grounded_terms=[
                    {"text": "TITLE_ALPHA", "origin": "observed_title", "evidenceRefs": ["s9"], "confidence": 0.95},
                    {"text": "LOC_01", "origin": "observed_ui", "evidenceRefs": ["s9"], "confidence": 0.92},
                    {"text": "机关按钮A", "origin": "observed_ui", "evidenceRefs": ["s9"], "confidence": 0.90},
                    {"text": "如何解锁障碍", "origin": "generic_question", "evidenceRefs": [], "confidence": 1.0},
                ],
            )
            # Positive baseline: anchor `t10` matches `R1` -> PASSES!
            ok_anc_ok, r_anc_ok = validate_epistemic_incident_and_query(
                inc_r1_ref_s9,
                native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                dedup_turns_by_step={9: t9_r1, 10: t10_r1},
                obs_index=_build_stage_aware_observation_index([t9_r1, t10_r1]),
            )
            self.assertTrue(ok_anc_ok, r_anc_ok)
            for tag_anc, bad_t10 in (("anchor_r2", t10_r2), ("anchor_none", t10_none_r)):
                for mode_lbl, dd_map in (("with_dedup", {9: t9_r1, 10: bad_t10}), ("obs_only", None)):
                    ok_anc_b, r_anc_b = validate_epistemic_incident_and_query(
                        inc_r1_ref_s9,
                        native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                        dedup_turns_by_step=dd_map,
                        obs_index=_build_stage_aware_observation_index([t9_r1, bad_t10]),
                    )
                    self.assertFalse(ok_anc_b, f"{tag_anc}/{mode_lbl} unexpectedly passed")
                    self.assertIn("invalid_or_conflicting_incident_run_or_scenario_id", r_anc_b, f"{tag_anc}/{mode_lbl}: {r_anc_b}")

            # (b) Batch-safe `0 <= stepIndex <= 2**53 - 1`: `incident["stepIndex"] = 2**53` and `-1` MUST cleanly reject ONLY that record (ZERO `ValueError`!),
            # leaving valid sibling records in the same batch intact across BOTH `export_epistemic_flywheel_streams` AND `evaluate_detachment_reproduction`!
            inc_ovf = _make_valid_incident(incident_id="inc-step-ovf", step_index=2**53)
            inc_neg = _make_valid_incident(incident_id="inc-step-neg", step_index=-1)
            ok_inc_ovf, r_inc_ovf = validate_epistemic_incident_and_query(
                inc_ovf,
                native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                obs_index=_build_stage_aware_observation_index([t10, t12]),
            )
            self.assertFalse(ok_inc_ovf, r_inc_ovf)
            self.assertIn("invalid_or_missing_incident_step_index", r_inc_ovf)

            res_batch_step_safe = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[inc_ovf, inc_neg, _make_valid_incident()],
                hypotheses=[_make_valid_hypothesis()],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                out_dir=root / "adv08_r14_batch_step_safe",
            )
            self.assertEqual(res_batch_step_safe["stream_a_sft_count"], 1, res_batch_step_safe)
            self.assertEqual(res_batch_step_safe["stream_b_detached_count"], 1, res_batch_step_safe)

            valid_arm_d_b = {
                "eventId": "incident-01",
                "gameId": "GAME_ALPHA",
                "reproductionEligible": True,
                "matchSummary": _clean_summary(),
                "incident": _make_valid_incident(),
                "hypothesis": _make_valid_hypothesis(),
                "proof": _make_valid_proof(),
                "turn": t12,
                "turns": [t10, t12],
            }
            bad_arm_d_ovf = {
                "eventId": "ev-ovf",
                "gameId": "GAME_ALPHA",
                "reproductionEligible": True,
                "matchSummary": _clean_summary(),
                "incident": inc_ovf,
                "hypothesis": _make_valid_hypothesis(hypothesis_id="hyp-ovf", incident_id="inc-step-ovf"),
                "proof": _make_valid_proof(
                    proof_id="proof-ovf",
                    hypothesis_id="hyp-ovf",
                    incident_id="inc-step-ovf",
                    verifiedMilestoneId="ms-ovf",
                    recoveryEventId="rec-ovf",
                    include_inline_records=False,
                    verifiedMilestone=_make_valid_milestone(milestone_id="ms-ovf", incident_id="inc-step-ovf", impasse_sig="fp:inc-step-ovf"),
                    recoveryEvent=_make_valid_recovery_event(recovery_event_id="rec-ovf", incident_id="inc-step-ovf", impasse_sig="fp:inc-step-ovf"),
                ),
                "turn": t12,
                "turns": [t10, t12],
            }
            bad_arm_d_neg = {
                "eventId": "ev-neg",
                "gameId": "GAME_ALPHA",
                "reproductionEligible": True,
                "matchSummary": _clean_summary(),
                "incident": inc_neg,
                "hypothesis": _make_valid_hypothesis(hypothesis_id="hyp-neg", incident_id="inc-step-neg"),
                "proof": _make_valid_proof(
                    proof_id="proof-neg",
                    hypothesis_id="hyp-neg",
                    incident_id="inc-step-neg",
                    verifiedMilestoneId="ms-neg",
                    recoveryEventId="rec-neg",
                    include_inline_records=False,
                    verifiedMilestone=_make_valid_milestone(milestone_id="ms-neg", incident_id="inc-step-neg", impasse_sig="fp:inc-step-neg"),
                    recoveryEvent=_make_valid_recovery_event(recovery_event_id="rec-neg", incident_id="inc-step-neg", impasse_sig="fp:inc-step-neg"),
                ),
                "turn": t12,
                "turns": [t10, t12],
            }
            rep_batch_step_safe = evaluate_detachment_reproduction(
                arm_d_events=[bad_arm_d_ovf, bad_arm_d_neg, valid_arm_d_b],
                arm_e_attempts=[],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
            )
            self.assertEqual(rep_batch_step_safe["eligible_verified_arm_d_events"], 1, rep_batch_step_safe)
            self.assertEqual(rep_batch_step_safe["ineligible_arm_d_events"], 2, rep_batch_step_safe)

            # 3g) R15 P1-02 Multi-Source Incident Anchors (`observationAfter`-only & Cross-Source Non-Shadowing) + Arm E Safe-Int Step Upper Bound:
            # (a) `t10_r2` keeping ONLY `observationAfter` (no `observationBefore`) with `obs_index` alone MUST reject conflict,
            # while same-run `t10_r1` (`observationAfter`-only) still passes with `evidenceRefs=["s9"]` AND still rejects `evidenceRefs=["s10-after"]`!
            t10_r2_after_only = copy.deepcopy(t10_r2)
            t10_r2_after_only.pop("observationBefore", None)
            t10_r1_after_only = copy.deepcopy(t10_r1)
            t10_r1_after_only.pop("observationBefore", None)
            ok_after_only_ok, r_after_only_ok = validate_epistemic_incident_and_query(
                inc_r1_ref_s9,
                native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                obs_index=_build_stage_aware_observation_index([t9_r1, t10_r1_after_only]),
            )
            self.assertTrue(ok_after_only_ok, r_after_only_ok)
            inc_r1_ref_s10_after = copy.deepcopy(inc_r1_ref_s9)
            inc_r1_ref_s10_after["evidenceRefs"] = ["s10-after"]
            ok_after_as_ev, r_after_as_ev = validate_epistemic_incident_and_query(
                inc_r1_ref_s10_after,
                native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                obs_index=_build_stage_aware_observation_index([t9_r1, t10_r1_after_only]),
            )
            self.assertFalse(ok_after_as_ev, r_after_as_ev)
            self.assertIn("unresolvable_or_future_incident_evidence_ref:s10-after", r_after_as_ev)

            ok_after_only_r2, r_after_only_r2 = validate_epistemic_incident_and_query(
                inc_r1_ref_s9,
                native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                obs_index=_build_stage_aware_observation_index([t9_r1, t10_r2_after_only]),
            )
            self.assertFalse(ok_after_only_r2, r_after_only_r2)
            self.assertIn("invalid_or_conflicting_incident_run_or_scenario_id", r_after_only_r2)

            # (b) Providing valid `dedup_turns_by_step={9: t9_r1, 10: t10_r1}` alongside conflicting `obs_index` (`t10_r2` before OR after-only)
            # MUST NOT allow `dedup_turns_by_step` to shadow the `obs_index` anchor conflict!
            for tag_shadow, conflict_t10 in (("obs_before_conflict", t10_r2), ("obs_after_only_conflict", t10_r2_after_only)):
                ok_noshadow, r_noshadow = validate_epistemic_incident_and_query(
                    inc_r1_ref_s9,
                    native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                    dedup_turns_by_step={9: t9_r1, 10: t10_r1},
                    obs_index=_build_stage_aware_observation_index([t9_r1, conflict_t10]),
                )
                self.assertFalse(ok_noshadow, f"{tag_shadow} was shadowed by dedup_turns_by_step!")
                self.assertIn("invalid_or_conflicting_incident_run_or_scenario_id", r_noshadow, f"{tag_shadow}: {r_noshadow}")

            # (c) Arm E safe integer upper bound (`0 <= stepIndex <= 2**53 - 1`):
            # Positive control `arm_e_step = 2**53 - 1` PASSES (`1`), while `arm_e_step = 2**53` FAILS (`0`)
            # without crashing or poisoning a valid sibling Arm E trajectory in the SAME batch!
            max_safe_step = (1 << 53) - 1
            ovf_safe_step = 1 << 53
            arm_e_max_safe = _make_valid_arm_e_attempt(
                event_id="incident-01",
                impasse_sig="fp:incident-01",
                img_path=img,
                reproduction_id="rep-safe-max",
                trajectory_id="arm-e-traj-safe-max",
                arm_e_session="arm-e-sess-safe-max",
                arm_e_step=max_safe_step,
            )
            rep_e_safe_ok = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b],
                arm_e_attempts=[arm_e_max_safe],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-safe-max": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-safe-max": [arm_e_max_safe["turn"]]},
            )
            self.assertEqual(rep_e_safe_ok["unassisted_reproduced_events"], 1, rep_e_safe_ok)

            arm_e_ovf_step = _make_valid_arm_e_attempt(
                event_id="incident-01",
                impasse_sig="fp:incident-01",
                img_path=img,
                reproduction_id="rep-safe-ovf",
                trajectory_id="arm-e-traj-safe-ovf",
                arm_e_session="arm-e-sess-safe-ovf",
                arm_e_step=ovf_safe_step,
            )
            rep_e_ovf_fail = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b],
                arm_e_attempts=[arm_e_ovf_step],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-safe-ovf": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-safe-ovf": [arm_e_ovf_step["turn"]]},
            )
            self.assertEqual(rep_e_ovf_fail["unassisted_reproduced_events"], 0, rep_e_ovf_fail)

            # Combined batch with BOTH an unsafe `2**53` Arm E attempt AND a valid sibling Arm E attempt for a second Arm D event:
            t10_sib = _make_turn(step_index=10, img_path=img, session_id="m13-sess-sib")
            t12_sib = _make_turn(step_index=12, img_path=img, session_id="m13-sess-sib", probe_hypothesis_id="hyp-sib-1", receipt_id="dispatch-sib-s12")
            valid_arm_d_sib = {
                "eventId": "incident-sib",
                "gameId": "GAME_ALPHA",
                "reproductionEligible": True,
                "matchSummary": _clean_summary(),
                "incident": _make_valid_incident(incident_id="incident-sib", session_id="m13-sess-sib"),
                "hypothesis": _make_valid_hypothesis(hypothesis_id="hyp-sib-1", incident_id="incident-sib", session_id="m13-sess-sib"),
                "proof": _make_valid_proof(
                    proof_id="proof-sib-1",
                    hypothesis_id="hyp-sib-1",
                    incident_id="incident-sib",
                    session_id="m13-sess-sib",
                    dispatchReceiptRefs=["dispatch-sib-s12"],
                    verifiedMilestoneId="ms-sib-s12",
                    recoveryEventId="rec-sib-s12",
                    include_inline_records=False,
                    verifiedMilestone=_make_valid_milestone(milestone_id="ms-sib-s12", incident_id="incident-sib", impasse_sig="fp:incident-sib", session_id="m13-sess-sib"),
                    recoveryEvent=_make_valid_recovery_event(recovery_event_id="rec-sib-s12", incident_id="incident-sib", impasse_sig="fp:incident-sib", session_id="m13-sess-sib"),
                ),
                "turn": t12_sib,
                "turns": [t10_sib, t12_sib],
            }
            arm_e_valid_sib = _make_valid_arm_e_attempt(
                event_id="incident-sib",
                impasse_sig="fp:incident-sib",
                img_path=img,
                reproduction_id="rep-sib-ok",
                trajectory_id="arm-e-traj-sib-ok",
                arm_e_session="arm-e-sess-sib-ok",
                arm_e_step=20,
            )
            rep_e_batch_iso = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b, valid_arm_d_sib],
                arm_e_attempts=[arm_e_ovf_step, arm_e_valid_sib],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary(), "m13-sess-sib": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-safe-ovf": _clean_summary(), "arm-e-traj-sib-ok": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-safe-ovf": [arm_e_ovf_step["turn"]], "arm-e-traj-sib-ok": [arm_e_valid_sib["turn"]]},
            )
            self.assertEqual(rep_e_batch_iso["eligible_verified_arm_d_events"], 2, rep_e_batch_iso)
            self.assertEqual(rep_e_batch_iso["unassisted_reproduced_events"], 1, rep_e_batch_iso)
            self.assertEqual(len(rep_e_batch_iso["invalid_arm_e_details"]), 1, rep_e_batch_iso)

            # 3h) R16 P1-02 Corrupted Anchor Fail-Closed, Non-Dispatched Arm E Step Bounds, Explicit `stepIndex=None`,
            # Receipt-Only / Unreferenced Same-Scope Milestone-Only / Recovery-Only `2**53` Bounds, & Sibling Isolation:
            # (a) Corrupted anchor (`bad_anchor["timelineEpoch"] = None`, `runId="R2"`) inside `obs_index` alongside clean
            # `dedup_turns_by_step={9: t9_r1, 10: t10_r1}` MUST fail closed (NEVER silently `continue`-dropped!),
            # AND independent `dedup` anchor with corrupted `stepIndex` / `timelineEpoch=None` also fails closed!
            bad_anchor_corrupt_ep = copy.deepcopy(t10_r2_after_only)
            bad_anchor_corrupt_ep["timelineEpoch"] = None
            ok_corrupt_ep, r_corrupt_ep = validate_epistemic_incident_and_query(
                inc_r1_ref_s9,
                native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                dedup_turns_by_step={9: t9_r1, 10: t10_r1},
                obs_index=_build_stage_aware_observation_index([t9_r1, bad_anchor_corrupt_ep]),
            )
            self.assertFalse(ok_corrupt_ep, r_corrupt_ep)
            self.assertIn("invalid_or_conflicting_incident_run_or_scenario_id", r_corrupt_ep)

            t10_r1_bad_dedup_step = copy.deepcopy(t10_r1)
            t10_r1_bad_dedup_step["stepIndex"] = 11
            ok_bad_dedup_st, r_bad_dedup_st = validate_epistemic_incident_and_query(
                inc_r1_ref_s9,
                native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                dedup_turns_by_step={9: t9_r1, 10: t10_r1_bad_dedup_step},
                obs_index=_build_stage_aware_observation_index([t9_r1]),
            )
            self.assertFalse(ok_bad_dedup_st, r_bad_dedup_st)
            self.assertIn("invalid_or_conflicting_incident_run_or_scenario_id", r_bad_dedup_st)

            # R17 P1-02 Present `(inc_step, "before"|"after")` Index Anchors Must Pass Full `_obs_entity_matches_context`:
            # (i) Structurally valid conflicting `R2 / ep1` anchor at step 10 -> REJECTED!
            # (ii) Structurally valid different `sessionId` anchor at step 10 -> REJECTED!
            # (iii) Missing `entity_id` OR tampered `texts` on unreferenced `(10, "after")` entity -> REJECTED!
            t10_r2_ep1 = _make_turn(step_index=10, img_path=img, runId="R2", scenarioId="match-01", timeline_epoch=1)
            t10_other_sess = _make_turn(step_index=10, img_path=img, runId="R1", scenarioId="match-01", session_id="m13-sess-OTHER")
            for tag_obs_anc, bad_obs_t10 in (("valid_r2_ep1", t10_r2_ep1), ("diff_session", t10_other_sess)):
                ok_oa, r_oa = validate_epistemic_incident_and_query(
                    inc_r1_ref_s9,
                    native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                    dedup_turns_by_step={9: t9_r1, 10: t10_r1},
                    obs_index=_build_stage_aware_observation_index([t9_r1, bad_obs_t10]),
                )
                self.assertFalse(ok_oa, f"{tag_obs_anc} bypassed obs_index anchor verification!")
                self.assertIn("invalid_or_conflicting_incident_run_or_scenario_id", r_oa, f"{tag_obs_anc}: {r_oa}")

            obs_idx_missing_eid = _build_stage_aware_observation_index([t9_r1, t10_r1])
            del obs_idx_missing_eid["by_step_stage"][(10, "after")]["entity_id"]
            ok_me, r_me = validate_epistemic_incident_and_query(
                inc_r1_ref_s9,
                native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                dedup_turns_by_step={9: t9_r1, 10: t10_r1},
                obs_index=obs_idx_missing_eid,
            )
            self.assertFalse(ok_me, r_me)
            self.assertIn("invalid_or_conflicting_incident_run_or_scenario_id", r_me)

            obs_idx_tamp_txt = _build_stage_aware_observation_index([t9_r1, t10_r1])
            obs_idx_tamp_txt["by_step_stage"][(10, "after")]["texts"] = ["FORGED_UNREFERENCED_TEXT"]
            ok_tt, r_tt = validate_epistemic_incident_and_query(
                inc_r1_ref_s9,
                native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                dedup_turns_by_step={9: t9_r1, 10: t10_r1},
                obs_index=obs_idx_tamp_txt,
            )
            self.assertFalse(ok_tt, r_tt)
            self.assertIn("invalid_or_conflicting_incident_run_or_scenario_id", r_tt)

            # 5000-digit canonical evidenceRef MUST NOT raise CPython int-string-limit `ValueError`!
            inc_huge_evref = copy.deepcopy(inc_r1_ref_s9)
            inc_huge_evref["evidenceRefs"] = ["s" + "9" * 5000]
            ok_huge_ev, r_huge_ev = validate_epistemic_incident_and_query(
                inc_huge_evref,
                native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                obs_index=_build_stage_aware_observation_index([t9_r1, t10_r1]),
            )
            self.assertFalse(ok_huge_ev, r_huge_ev)

            # (b) Non-dispatched Arm E turn (`dispatched=False`) with `stepIndex = 2**53` MUST fail (`arm_e_trajectory_invalid_step_index`),
            # while valid non-dispatched turn (`stepIndex = 19`) PASSES!
            arm_e_base_r16 = _make_valid_arm_e_attempt(
                event_id="incident-01",
                impasse_sig="fp:incident-01",
                img_path=img,
                reproduction_id="rep-r16-base",
                trajectory_id="arm-e-traj-r16",
                arm_e_session="arm-e-sess-r16",
                arm_e_step=20,
            )
            nondisp_ok_turn = {
                "sessionId": "arm-e-sess-r16",
                "timelineId": "tl-arm-e",
                "timelineEpoch": 0,
                "stepIndex": 19,
                "dispatched": False,
            }
            nondisp_ovf_turn = {
                "sessionId": "arm-e-sess-r16",
                "timelineId": "tl-arm-e",
                "timelineEpoch": 0,
                "stepIndex": ovf_safe_step,
                "dispatched": False,
            }
            rep_nondisp_ok = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b],
                arm_e_attempts=[arm_e_base_r16],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-r16": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-r16": [nondisp_ok_turn, arm_e_base_r16["turn"]]},
            )
            self.assertEqual(rep_nondisp_ok["unassisted_reproduced_events"], 1, rep_nondisp_ok)

            rep_nondisp_ovf = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b, valid_arm_d_sib],
                arm_e_attempts=[arm_e_base_r16, arm_e_valid_sib],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary(), "m13-sess-sib": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-r16": _clean_summary(), "arm-e-traj-sib-ok": _clean_summary()},
                arm_e_turns_by_trajectory={
                    "arm-e-traj-r16": [nondisp_ovf_turn, arm_e_base_r16["turn"]],
                    "arm-e-traj-sib-ok": [arm_e_valid_sib["turn"]],
                },
            )
            self.assertEqual(rep_nondisp_ovf["unassisted_reproduced_events"], 1, rep_nondisp_ovf)
            self.assertTrue(
                any(f"arm_e_trajectory_invalid_step_index:{ovf_safe_step}" in str(x) for x in rep_nondisp_ovf["invalid_arm_e_details"]),
                rep_nondisp_ovf,
            )

            # R17 P2 Oversized `10**5000` Integer Diagnostic Formatting Protection (ZERO CPython 4300-Digit `ValueError`!):
            # Trajectory 1 with `{"stepIndex": 10**5000, "dispatched": False}` MUST fail cleanly via `_safe_diag_repr` while Trajectory 2 stays `1`!
            nondisp_huge_int_turn = {
                "sessionId": "arm-e-sess-r16",
                "timelineId": "tl-arm-e",
                "timelineEpoch": 0,
                "stepIndex": 10**5000,
                "dispatched": False,
            }
            rep_nondisp_huge = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b, valid_arm_d_sib],
                arm_e_attempts=[arm_e_base_r16, arm_e_valid_sib],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary(), "m13-sess-sib": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-r16": _clean_summary(), "arm-e-traj-sib-ok": _clean_summary()},
                arm_e_turns_by_trajectory={
                    "arm-e-traj-r16": [nondisp_huge_int_turn, arm_e_base_r16["turn"]],
                    "arm-e-traj-sib-ok": [arm_e_valid_sib["turn"]],
                },
            )
            self.assertEqual(rep_nondisp_huge["eligible_verified_arm_d_events"], 2, rep_nondisp_huge)
            self.assertEqual(rep_nondisp_huge["unassisted_reproduced_events"], 1, rep_nondisp_huge)
            self.assertTrue(
                any("arm_e_trajectory_invalid_step_index:<oversized_int:sign=+,bits=" in str(x) for x in rep_nondisp_huge["invalid_arm_e_details"]),
                rep_nondisp_huge,
            )

            # (c) Explicit `attempt["stepIndex"] = None` with valid `inline_turn` MUST NOT fall back to `inline_turn["stepIndex"]`,
            # while truly omitted `"stepIndex"` key STILL falls back cleanly!
            att_omit_step = copy.deepcopy(arm_e_base_r16)
            att_omit_step.pop("stepIndex", None)
            rep_omit_step_ok = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b],
                arm_e_attempts=[att_omit_step],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-r16": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-r16": [arm_e_base_r16["turn"]]},
            )
            self.assertEqual(rep_omit_step_ok["unassisted_reproduced_events"], 1, rep_omit_step_ok)

            att_explicit_none_step = copy.deepcopy(arm_e_base_r16)
            att_explicit_none_step["stepIndex"] = None
            rep_none_step_fail = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b, valid_arm_d_sib],
                arm_e_attempts=[att_explicit_none_step, arm_e_valid_sib],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary(), "m13-sess-sib": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-r16": _clean_summary(), "arm-e-traj-sib-ok": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-r16": [arm_e_base_r16["turn"]], "arm-e-traj-sib-ok": [arm_e_valid_sib["turn"]]},
            )
            self.assertEqual(rep_none_step_fail["unassisted_reproduced_events"], 1, rep_none_step_fail)
            self.assertTrue(
                any("arm_e_turn_missing_from_authoritative_trajectory" in str(x) for x in rep_none_step_fail["invalid_arm_e_details"]),
                rep_none_step_fail,
            )

            # (d) Isolated receipt-only `2**53`, unreferenced same-scope Milestone-only `2**53`, and unreferenced same-scope Recovery-only `2**53`,
            # each paired with a valid sibling trajectory in the SAME batch staying `1`!
            att_rcpt_ovf = copy.deepcopy(arm_e_base_r16)
            att_rcpt_ovf["turn"]["dispatchReceipt"]["stepIndex"] = ovf_safe_step
            rep_rcpt_ovf = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b, valid_arm_d_sib],
                arm_e_attempts=[att_rcpt_ovf, arm_e_valid_sib],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary(), "m13-sess-sib": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-r16": _clean_summary(), "arm-e-traj-sib-ok": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-r16": [att_rcpt_ovf["turn"]], "arm-e-traj-sib-ok": [arm_e_valid_sib["turn"]]},
            )
            self.assertEqual(rep_rcpt_ovf["unassisted_reproduced_events"], 1, rep_rcpt_ovf)
            self.assertTrue(
                any("dispatch_receipt_step_missing_or_mismatch" in str(x) for x in rep_rcpt_ovf["invalid_arm_e_details"]),
                rep_rcpt_ovf,
            )

            unref_ms_ovf = _make_valid_milestone(
                milestone_id="arm-e-ms-unref-ovf",
                incident_id="incident-01",
                impasse_sig="fp:incident-01",
                session_id="arm-e-sess-r16",
                timeline_id="tl-arm-e",
                step_index=ovf_safe_step,
            )
            rep_unref_ms_ovf = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b, valid_arm_d_sib],
                arm_e_attempts=[arm_e_base_r16, arm_e_valid_sib],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary(), "m13-sess-sib": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-r16": _clean_summary(), "arm-e-traj-sib-ok": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-r16": [arm_e_base_r16["turn"]], "arm-e-traj-sib-ok": [arm_e_valid_sib["turn"]]},
                arm_e_milestones_by_id={
                    ("", "", "arm-e-sess-r16", "tl-arm-e@ep0"): {
                        "arm-e-ms-s20": arm_e_base_r16["reproductionProof"]["independentMilestone"],
                        "arm-e-ms-unref-ovf": unref_ms_ovf,
                    },
                    ("", "", "arm-e-sess-sib-ok", "tl-arm-e@ep0"): {
                        "arm-e-ms-s20": arm_e_valid_sib["reproductionProof"]["independentMilestone"],
                    },
                },
            )
            self.assertEqual(rep_unref_ms_ovf["unassisted_reproduced_events"], 1, rep_unref_ms_ovf)
            self.assertTrue(
                any("arm_e_trajectory_invalid_milestone_step_index:arm-e-ms-unref-ovf" in str(x) for x in rep_unref_ms_ovf["invalid_arm_e_details"]),
                rep_unref_ms_ovf,
            )

            unref_rec_ovf = _make_valid_recovery_event(
                recovery_event_id="arm-e-rec-unref-ovf",
                incident_id="incident-01",
                impasse_sig="fp:incident-01",
                session_id="arm-e-sess-r16",
                timeline_id="tl-arm-e",
                step_index=ovf_safe_step,
            )
            rep_unref_rec_ovf = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b, valid_arm_d_sib],
                arm_e_attempts=[arm_e_base_r16, arm_e_valid_sib],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary(), "m13-sess-sib": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-r16": _clean_summary(), "arm-e-traj-sib-ok": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-r16": [arm_e_base_r16["turn"]], "arm-e-traj-sib-ok": [arm_e_valid_sib["turn"]]},
                arm_e_recovery_events_by_id={
                    ("", "", "arm-e-sess-r16", "tl-arm-e@ep0"): {
                        "arm-e-rec-s20": arm_e_base_r16["reproductionProof"]["independentRecoveryEvent"],
                        "arm-e-rec-unref-ovf": unref_rec_ovf,
                    },
                    ("", "", "arm-e-sess-sib-ok", "tl-arm-e@ep0"): {
                        "arm-e-rec-s20": arm_e_valid_sib["reproductionProof"]["independentRecoveryEvent"],
                    },
                },
            )
            self.assertEqual(rep_unref_rec_ovf["unassisted_reproduced_events"], 1, rep_unref_rec_ovf)
            self.assertTrue(
                any("arm_e_trajectory_invalid_recovery_step_index:arm-e-rec-unref-ovf" in str(x) for x in rep_unref_rec_ovf["invalid_arm_e_details"]),
                rep_unref_rec_ovf,
            )

            # R17 P1-07 Blank Outer Key `"   "` Hiding Same-Scope `stepIndex=2**53` (Flat AND Bucketed, Milestone AND Recovery)
            # MUST reject Trajectory 1 while keeping valid Sibling Trajectory 2 intact (`unassisted_reproduced_events == 1`)!
            for tbl_mode_lbl, ms_blank_tbl in (
                (
                    "flat_ms_blank_key",
                    {
                        "arm-e-ms-s20": arm_e_base_r16["reproductionProof"]["independentMilestone"],
                        "   ": unref_ms_ovf,
                    },
                ),
                (
                    "bucket_ms_blank_key",
                    {
                        ("", "", "arm-e-sess-r16", "tl-arm-e@ep0"): {
                            "arm-e-ms-s20": arm_e_base_r16["reproductionProof"]["independentMilestone"],
                            "   ": unref_ms_ovf,
                        },
                        ("", "", "arm-e-sess-sib-ok", "tl-arm-e@ep0"): {
                            "arm-e-ms-s20": arm_e_valid_sib["reproductionProof"]["independentMilestone"],
                        },
                    },
                ),
            ):
                rep_bk_ms = evaluate_detachment_reproduction(
                    arm_d_events=[valid_arm_d_b, valid_arm_d_sib],
                    arm_e_attempts=[arm_e_base_r16, arm_e_valid_sib],
                    arm_d_summaries_by_session={"m13-sess-1": _clean_summary(), "m13-sess-sib": _clean_summary()},
                    arm_e_summaries_by_trajectory={"arm-e-traj-r16": _clean_summary(), "arm-e-traj-sib-ok": _clean_summary()},
                    arm_e_turns_by_trajectory={"arm-e-traj-r16": [arm_e_base_r16["turn"]], "arm-e-traj-sib-ok": [arm_e_valid_sib["turn"]]},
                    arm_e_milestones_by_id=ms_blank_tbl,
                )
                self.assertEqual(rep_bk_ms["unassisted_reproduced_events"], 1 if "bucket" in tbl_mode_lbl else 0, f"{tbl_mode_lbl}: {rep_bk_ms}")
                self.assertTrue(
                    any("arm_e_outcome_table_blank_or_invalid_key:milestoneId" in str(x) for x in rep_bk_ms["invalid_arm_e_details"]),
                    f"{tbl_mode_lbl}: {rep_bk_ms}",
                )
                self.assertTrue(
                    any("arm_e_trajectory_invalid_milestone_step_index:arm-e-ms-unref-ovf" in str(x) for x in rep_bk_ms["invalid_arm_e_details"]),
                    f"{tbl_mode_lbl}: {rep_bk_ms}",
                )

            # Flat table containing BOTH trajectories' valid milestones plus blank key `"   "` for Trajectory 1 -> Sibling Trajectory 2 stays `1`!
            rep_flat_ms_sib = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b, valid_arm_d_sib],
                arm_e_attempts=[arm_e_base_r16, arm_e_valid_sib],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary(), "m13-sess-sib": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-r16": _clean_summary(), "arm-e-traj-sib-ok": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-r16": [arm_e_base_r16["turn"]], "arm-e-traj-sib-ok": [arm_e_valid_sib["turn"]]},
                arm_e_milestones_by_id={
                    "arm-e-ms-s20": arm_e_valid_sib["reproductionProof"]["independentMilestone"],
                    "   ": unref_ms_ovf,
                },
            )
            self.assertEqual(rep_flat_ms_sib["unassisted_reproduced_events"], 1, rep_flat_ms_sib)

            rep_bucket_rec_blank = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b, valid_arm_d_sib],
                arm_e_attempts=[arm_e_base_r16, arm_e_valid_sib],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary(), "m13-sess-sib": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-r16": _clean_summary(), "arm-e-traj-sib-ok": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-r16": [arm_e_base_r16["turn"]], "arm-e-traj-sib-ok": [arm_e_valid_sib["turn"]]},
                arm_e_recovery_events_by_id={
                    ("", "", "arm-e-sess-r16", "tl-arm-e@ep0"): {
                        "arm-e-rec-s20": arm_e_base_r16["reproductionProof"]["independentRecoveryEvent"],
                        "   ": unref_rec_ovf,
                    },
                    ("", "", "arm-e-sess-sib-ok", "tl-arm-e@ep0"): {
                        "arm-e-rec-s20": arm_e_valid_sib["reproductionProof"]["independentRecoveryEvent"],
                    },
                },
            )
            self.assertEqual(rep_bucket_rec_blank["unassisted_reproduced_events"], 1, rep_bucket_rec_blank)
            self.assertTrue(
                any("arm_e_outcome_table_blank_or_invalid_key:recoveryEventId" in str(x) for x in rep_bucket_rec_blank["invalid_arm_e_details"]),
                rep_bucket_rec_blank,
            )
            self.assertTrue(
                any("arm_e_trajectory_invalid_recovery_step_index:arm-e-rec-unref-ovf" in str(x) for x in rep_bucket_rec_blank["invalid_arm_e_details"]),
                rep_bucket_rec_blank,
            )

            # R18 P1-07-1 Mixed Flat+Bucketed Arm E Outcome Table Scope Isolation (Symmetric Milestone & Recovery):
            # Trajectory 1 has valid bucket + flat blank-key `"   ": unref_*_ovf` (same scope as Trajectory 1);
            # Sibling Trajectory 2 has NO bucket and relies on its valid inline proof -> Trajectory 1 fails (`eventId == "incident-01"`),
            # Sibling Trajectory 2 PASSES (`unassisted_reproduced_events == 1`)!
            rep_mixed_ms_iso = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b, valid_arm_d_sib],
                arm_e_attempts=[arm_e_base_r16, arm_e_valid_sib],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary(), "m13-sess-sib": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-r16": _clean_summary(), "arm-e-traj-sib-ok": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-r16": [arm_e_base_r16["turn"]], "arm-e-traj-sib-ok": [arm_e_valid_sib["turn"]]},
                arm_e_milestones_by_id={
                    ("", "", "arm-e-sess-r16", "tl-arm-e@ep0"): {
                        "arm-e-ms-s20": arm_e_base_r16["reproductionProof"]["independentMilestone"],
                    },
                    "   ": unref_ms_ovf,
                },
            )
            self.assertEqual(rep_mixed_ms_iso["eligible_verified_arm_d_events"], 2, rep_mixed_ms_iso)
            self.assertEqual(rep_mixed_ms_iso["unassisted_reproduced_events"], 1, rep_mixed_ms_iso)
            self.assertEqual(len(rep_mixed_ms_iso["invalid_arm_e_details"]), 1, rep_mixed_ms_iso)
            self.assertEqual(rep_mixed_ms_iso["invalid_arm_e_details"][0]["eventId"], "incident-01", rep_mixed_ms_iso)
            self.assertTrue(
                any("arm_e_outcome_table_blank_or_invalid_key:milestoneId" in r for r in rep_mixed_ms_iso["invalid_arm_e_details"][0]["reasons"]),
                rep_mixed_ms_iso,
            )
            self.assertTrue(
                any("arm_e_trajectory_invalid_milestone_step_index:arm-e-ms-unref-ovf" in r for r in rep_mixed_ms_iso["invalid_arm_e_details"][0]["reasons"]),
                rep_mixed_ms_iso,
            )

            rep_mixed_rec_iso = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b, valid_arm_d_sib],
                arm_e_attempts=[arm_e_base_r16, arm_e_valid_sib],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary(), "m13-sess-sib": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-r16": _clean_summary(), "arm-e-traj-sib-ok": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-r16": [arm_e_base_r16["turn"]], "arm-e-traj-sib-ok": [arm_e_valid_sib["turn"]]},
                arm_e_recovery_events_by_id={
                    ("", "", "arm-e-sess-r16", "tl-arm-e@ep0"): {
                        "arm-e-rec-s20": arm_e_base_r16["reproductionProof"]["independentRecoveryEvent"],
                    },
                    "   ": unref_rec_ovf,
                },
            )
            self.assertEqual(rep_mixed_rec_iso["eligible_verified_arm_d_events"], 2, rep_mixed_rec_iso)
            self.assertEqual(rep_mixed_rec_iso["unassisted_reproduced_events"], 1, rep_mixed_rec_iso)
            self.assertEqual(len(rep_mixed_rec_iso["invalid_arm_e_details"]), 1, rep_mixed_rec_iso)
            self.assertEqual(rep_mixed_rec_iso["invalid_arm_e_details"][0]["eventId"], "incident-01", rep_mixed_rec_iso)
            self.assertTrue(
                any("arm_e_outcome_table_blank_or_invalid_key:recoveryEventId" in r for r in rep_mixed_rec_iso["invalid_arm_e_details"][0]["reasons"]),
                rep_mixed_rec_iso,
            )
            self.assertTrue(
                any("arm_e_trajectory_invalid_recovery_step_index:arm-e-rec-unref-ovf" in r for r in rep_mixed_rec_iso["invalid_arm_e_details"][0]["reasons"]),
                rep_mixed_rec_iso,
            )

            # Fail-closed preservation: flat entry in mixed table explicitly keyed under Trajectory 2's referenced ID with Trajectory 1's record STILL fails closed for Trajectory 2!
            ms_a_wrong_id = copy.deepcopy(arm_e_base_r16["reproductionProof"]["independentMilestone"])
            rep_mixed_ref_hijack = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b, valid_arm_d_sib],
                arm_e_attempts=[arm_e_base_r16, arm_e_valid_sib],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary(), "m13-sess-sib": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-r16": _clean_summary(), "arm-e-traj-sib-ok": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-r16": [arm_e_base_r16["turn"]], "arm-e-traj-sib-ok": [arm_e_valid_sib["turn"]]},
                arm_e_milestones_by_id={
                    ("", "", "arm-e-sess-r16", "tl-arm-e@ep0"): {"arm-e-ms-s20": arm_e_base_r16["reproductionProof"]["independentMilestone"]},
                    "arm-e-ms-s20": ms_a_wrong_id,
                },
            )
            self.assertEqual(rep_mixed_ref_hijack["unassisted_reproduced_events"], 0, rep_mixed_ref_hijack)

            # R19 P1 #1 (`P1-07-1`): Mixed table where Trajectory B HAS a valid bucket `scope_B -> {"M1": valid_B}` AND a conflicting flat entry `"M1": rec_A (with inner M2)`!
            # MUST taint `"M1"` & reject Trajectory B in BOTH insertion orders (bucket-before-flat AND flat-before-bucket),
            # symmetrically for BOTH Milestone AND Recovery, while separate valid buckets `{scope_A: {"M1": valid_A}, scope_B: {"M1": valid_B}}` BOTH pass (`2`)!
            ms_a_m2 = copy.deepcopy(arm_e_base_r16["reproductionProof"]["independentMilestone"])
            ms_a_m2["milestoneId"] = "arm-e-ms-m2"
            rec_a_m2 = copy.deepcopy(arm_e_base_r16["reproductionProof"]["independentRecoveryEvent"])
            rec_a_m2["recoveryEventId"] = "arm-e-rec-m2"
            scope_a_k = ("", "", "arm-e-sess-r16", "tl-arm-e@ep0")
            scope_b_k = ("", "", "arm-e-sess-sib-ok", "tl-arm-e@ep0")

            # Positive isolation baseline: separate valid buckets using identical ID -> BOTH pass (`2`)!
            rep_sep_buckets_ok = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b, valid_arm_d_sib],
                arm_e_attempts=[arm_e_base_r16, arm_e_valid_sib],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary(), "m13-sess-sib": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-r16": _clean_summary(), "arm-e-traj-sib-ok": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-r16": [arm_e_base_r16["turn"]], "arm-e-traj-sib-ok": [arm_e_valid_sib["turn"]]},
                arm_e_milestones_by_id={
                    scope_a_k: {"arm-e-ms-s20": arm_e_base_r16["reproductionProof"]["independentMilestone"]},
                    scope_b_k: {"arm-e-ms-s20": arm_e_valid_sib["reproductionProof"]["independentMilestone"]},
                },
                arm_e_recovery_events_by_id={
                    scope_a_k: {"arm-e-rec-s20": arm_e_base_r16["reproductionProof"]["independentRecoveryEvent"]},
                    scope_b_k: {"arm-e-rec-s20": arm_e_valid_sib["reproductionProof"]["independentRecoveryEvent"]},
                },
            )
            self.assertEqual(rep_sep_buckets_ok["unassisted_reproduced_events"], 2, rep_sep_buckets_ok)

            for order_lbl, ms_mixed_b_tbl in (
                (
                    "ms_bucket_before_flat",
                    {
                        scope_b_k: {"arm-e-ms-s20": arm_e_valid_sib["reproductionProof"]["independentMilestone"]},
                        "arm-e-ms-s20": ms_a_m2,
                    },
                ),
                (
                    "ms_flat_before_bucket",
                    {
                        "arm-e-ms-s20": ms_a_m2,
                        scope_b_k: {"arm-e-ms-s20": arm_e_valid_sib["reproductionProof"]["independentMilestone"]},
                    },
                ),
            ):
                rep_b_ms_conf = evaluate_detachment_reproduction(
                    arm_d_events=[valid_arm_d_sib],
                    arm_e_attempts=[arm_e_valid_sib],
                    arm_d_summaries_by_session={"m13-sess-sib": _clean_summary()},
                    arm_e_summaries_by_trajectory={"arm-e-traj-sib-ok": _clean_summary()},
                    arm_e_turns_by_trajectory={"arm-e-traj-sib-ok": [arm_e_valid_sib["turn"]]},
                    arm_e_milestones_by_id=ms_mixed_b_tbl,
                )
                self.assertEqual(rep_b_ms_conf["unassisted_reproduced_events"], 0, f"{order_lbl}: {rep_b_ms_conf}")
                self.assertTrue(
                    any("arm_e_outcome_table_flat_ref_scope_mismatch:arm-e-ms-s20" in str(x) for x in rep_b_ms_conf["invalid_arm_e_details"]),
                    f"{order_lbl}: {rep_b_ms_conf}",
                )

            for order_lbl, rec_mixed_b_tbl in (
                (
                    "rec_bucket_before_flat",
                    {
                        scope_b_k: {"arm-e-rec-s20": arm_e_valid_sib["reproductionProof"]["independentRecoveryEvent"]},
                        "arm-e-rec-s20": rec_a_m2,
                    },
                ),
                (
                    "rec_flat_before_bucket",
                    {
                        "arm-e-rec-s20": rec_a_m2,
                        scope_b_k: {"arm-e-rec-s20": arm_e_valid_sib["reproductionProof"]["independentRecoveryEvent"]},
                    },
                ),
            ):
                rep_b_rec_conf = evaluate_detachment_reproduction(
                    arm_d_events=[valid_arm_d_sib],
                    arm_e_attempts=[arm_e_valid_sib],
                    arm_d_summaries_by_session={"m13-sess-sib": _clean_summary()},
                    arm_e_summaries_by_trajectory={"arm-e-traj-sib-ok": _clean_summary()},
                    arm_e_turns_by_trajectory={"arm-e-traj-sib-ok": [arm_e_valid_sib["turn"]]},
                    arm_e_recovery_events_by_id=rec_mixed_b_tbl,
                )
                self.assertEqual(rep_b_rec_conf["unassisted_reproduced_events"], 0, f"{order_lbl}: {rep_b_rec_conf}")
                self.assertTrue(
                    any("arm_e_outcome_table_flat_ref_scope_mismatch:arm-e-rec-s20" in str(x) for x in rep_b_rec_conf["invalid_arm_e_details"]),
                    f"{order_lbl}: {rep_b_rec_conf}",
                )

            # R18 P2-02 Oversized `10**5000` Integer Guard Sweep (`probeAttempts`, `writtenAtStep`, non-dispatched Arm E `dispatchReceiptId`):
            # (a) `probeAttempts = 10**5000` with `maximumProbes = 2` (and `maximumProbes = 10**5000`) -> clean reject with ZERO `ValueError`, sibling emits cleanly!
            hyp_huge_pa = _make_valid_hypothesis(hypothesis_id="hyp-huge-pa", incident_id="incident-01")
            hyp_huge_pa["maximumProbes"] = 2
            hyp_huge_pa["probeAttempts"] = 10**5000
            pr_huge_pa = _make_valid_proof(proof_id="proof-huge-pa", hypothesis_id="hyp-huge-pa", incident_id="incident-01")
            t12_huge_pa = _make_turn(step_index=12, img_path=img, probe_hypothesis_id="hyp-huge-pa")
            ok_huge_pa, r_huge_pa = verify_knowledge_proof_strict(
                pr_huge_pa,
                hypothesis=hyp_huge_pa,
                incident=_make_valid_incident(incident_id="incident-01"),
                turn=t12_huge_pa,
                **_auth_proof_kwargs([t10, t12_huge_pa], probe_rids={"dispatch-s12"}),
            )
            self.assertFalse(ok_huge_pa, r_huge_pa)
            self.assertTrue(any("probe_attempts_exceeded_or_invalid:<oversized_int:sign=+,bits=" in r for r in r_huge_pa), r_huge_pa)

            hyp_huge_mp = _make_valid_hypothesis(hypothesis_id="hyp-huge-mp", incident_id="incident-01")
            hyp_huge_mp["maximumProbes"] = 10**5000
            hyp_huge_mp["probeAttempts"] = 1
            t12_huge_mp = _make_turn(step_index=12, img_path=img, probe_hypothesis_id="hyp-huge-mp")
            ok_huge_mp, r_huge_mp = verify_knowledge_proof_strict(
                _make_valid_proof(proof_id="proof-huge-mp", hypothesis_id="hyp-huge-mp", incident_id="incident-01"),
                hypothesis=hyp_huge_mp,
                incident=_make_valid_incident(incident_id="incident-01"),
                turn=t12_huge_mp,
                **_auth_proof_kwargs([t10, t12_huge_mp], probe_rids={"dispatch-s12"}),
            )
            self.assertFalse(ok_huge_mp, r_huge_mp)
            self.assertIn("missing_or_invalid_maximum_probes", r_huge_mp)

            t10_sib_p2 = _make_turn(step_index=10, img_path=img, session_id="m13-sess-p2-sib", receipt_id="dispatch-s10-p2-sib")
            t12_sib_p2 = _make_turn(step_index=12, img_path=img, session_id="m13-sess-p2-sib", receipt_id="dispatch-s12-p2-sib", probe_hypothesis_id="hyp-sib-p2")
            inc_sib_p2 = _make_valid_incident(incident_id="incident-sib-p2", session_id="m13-sess-p2-sib", semanticFingerprint="fp:incident-sib-p2")
            hyp_sib_p2 = _make_valid_hypothesis(hypothesis_id="hyp-sib-p2", incident_id="incident-sib-p2", session_id="m13-sess-p2-sib")
            pr_sib_p2 = _make_valid_proof(
                proof_id="proof-sib-p2",
                hypothesis_id="hyp-sib-p2",
                incident_id="incident-sib-p2",
                session_id="m13-sess-p2-sib",
                impasse_sig="fp:incident-sib-p2",
                dispatchReceiptRefs=["dispatch-s12-p2-sib"],
            )
            res_huge_pa_coex = export_epistemic_flywheel_streams(
                turns=[t10, t12_huge_pa, t10_sib_p2, t12_sib_p2],
                incidents=[_make_valid_incident(incident_id="incident-01"), inc_sib_p2],
                hypotheses=[hyp_huge_pa, hyp_sib_p2],
                proofs=[pr_huge_pa, pr_sib_p2],
                match_summary=_clean_summary(),
                arm_d_summaries_by_session={
                    ("epistemic_run", "match-01", "m13-sess-1"): _clean_summary(),
                    ("epistemic_run", "match-01", "m13-sess-p2-sib"): _clean_summary(),
                },
                out_dir=root / "adv08_huge_pa_coex",
            )
            self.assertEqual(res_huge_pa_coex["stream_b_detached_count"], 1, res_huge_pa_coex)
            self.assertTrue(
                any("probe_attempts_exceeded_or_invalid:<oversized_int:sign=+,bits=" in str(d.get("detail")) for d in res_huge_pa_coex["rejected_details"]),
                res_huge_pa_coex["rejected_details"],
            )

            # (b) `writtenAtStep = 10**5000` on `trustedMemoryEntries` -> clean reject with ZERO `ValueError`, valid sibling emits cleanly!
            t12_huge_ws = copy.deepcopy(t12)
            t12_huge_ws["trustedMemoryEntries"] = [
                {
                    "fact": "LOC_01 机关按钮A",
                    "scope": "general",
                    "key": "native_fact",
                    "writtenAtStep": 10**5000,
                    "provenance": {"origin": "game_observation", "evidenceRefs": ["s10-before"]},
                }
            ]
            obs_idx_ws = _build_stage_aware_observation_index([t10, t12_huge_ws])
            wl_ws, errs_ws, _ = _build_whitelisted_detached_turn(
                t12_huge_ws,
                actual_action={"op": "click", "ref": "e1"},
                native_observation_texts=["TITLE_ALPHA", "LOC_01 机关按钮A"],
                external_texts=["EXT_SECRET_TOKEN_99"],
                verified_proof_registry={},
                obs_index=obs_idx_ws,
            )
            self.assertIsNone(wl_ws)
            self.assertTrue(any("trusted_memory_non_causal_written_step:<oversized_int:sign=+,bits=" in e for e in errs_ws), errs_ws)

            res_huge_ws_coex = export_epistemic_flywheel_streams(
                turns=[t10, t12_huge_ws, t10_sib_p2, t12_sib_p2],
                incidents=[_make_valid_incident(incident_id="incident-01"), inc_sib_p2],
                hypotheses=[_make_valid_hypothesis(), hyp_sib_p2],
                proofs=[_make_valid_proof(), pr_sib_p2],
                match_summary=_clean_summary(),
                arm_d_summaries_by_session={
                    ("epistemic_run", "match-01", "m13-sess-1"): _clean_summary(),
                    ("epistemic_run", "match-01", "m13-sess-p2-sib"): _clean_summary(),
                },
                out_dir=root / "adv08_huge_ws_coex",
            )
            self.assertEqual(res_huge_ws_coex["stream_b_detached_count"], 1, res_huge_ws_coex)
            self.assertTrue(
                any("trusted_memory_non_causal_written_step:<oversized_int:sign=+,bits=" in str(d.get("detail")) for d in res_huge_ws_coex["rejected_details"]),
                res_huge_ws_coex["rejected_details"],
            )

            # (c) Non-dispatched Arm E turn carrying `dispatchReceiptId = 10**5000` -> ZERO `ValueError`,
            # Trajectory 1 fails cleanly while valid Sibling Trajectory 2 stays `unassisted_reproduced_events == 1`!
            nondisp_huge_rid_turn = copy.deepcopy(arm_e_base_r16["turn"])
            nondisp_huge_rid_turn["stepIndex"] = 19
            nondisp_huge_rid_turn["dispatched"] = False
            nondisp_huge_rid_turn.pop("dispatchReceipt", None)
            nondisp_huge_rid_turn["dispatchReceiptId"] = 10**5000
            rep_huge_rid = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b, valid_arm_d_sib],
                arm_e_attempts=[arm_e_base_r16, arm_e_valid_sib],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary(), "m13-sess-sib": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-r16": _clean_summary(), "arm-e-traj-sib-ok": _clean_summary()},
                arm_e_turns_by_trajectory={
                    "arm-e-traj-r16": [nondisp_huge_rid_turn, arm_e_base_r16["turn"]],
                    "arm-e-traj-sib-ok": [arm_e_valid_sib["turn"]],
                },
            )
            self.assertEqual(rep_huge_rid["eligible_verified_arm_d_events"], 2, rep_huge_rid)
            self.assertEqual(rep_huge_rid["unassisted_reproduced_events"], 1, rep_huge_rid)
            self.assertEqual(len(rep_huge_rid["invalid_arm_e_details"]), 1, rep_huge_rid)
            self.assertEqual(rep_huge_rid["invalid_arm_e_details"][0]["eventId"], "incident-01", rep_huge_rid)
            self.assertTrue(
                any("arm_e_trajectory_invalid_dispatched_turn:s19" in r for r in rep_huge_rid["invalid_arm_e_details"][0]["reasons"]),
                rep_huge_rid,
            )

            # R19/R20 P2-02 & P2-03 Complete Oversized `10**5000` Guard Sweep across ALL remaining public/helper entries:
            # (d) Incident `semanticFingerprint`/`category`/`groundedTerms[].evidenceRefs = ["s10-before", 10**5000]` -> reaches F2203 per-item guard with ZERO `ValueError`!
            inc_big_fields = _make_valid_incident()
            inc_big_fields["semanticFingerprint"] = 10**5000
            inc_big_fields["category"] = 10**5000
            inc_big_fields["groundedTerms"][0]["evidenceRefs"] = ["s10-before", 10**5000]
            ok_inc_big, r_inc_big = validate_epistemic_incident_and_query(
                inc_big_fields,
                native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                obs_index=_build_stage_aware_observation_index([t10]),
            )
            self.assertFalse(ok_inc_big, r_inc_big)
            self.assertTrue(any("invalid_impasse_category:<oversized_int:sign=+,bits=" in r for r in r_inc_big), r_inc_big)
            self.assertTrue(any(r.startswith("empty_evidence_ref:") for r in r_inc_big), r_inc_big)

            # (e) Signal `predicate = {10**5000: "x"}` on BOTH `hypothesis["expectedObservableSignal"]` AND `proof["matchedSignals"]`,
            # plus Milestone `outcome = 10**5000`, Recovery `rating/outcome = 10**5000`, Arm E `epistemicMode = 10**5000`:
            pr_big_pred = _make_valid_proof()
            pr_big_pred["matchedSignals"] = [{"kind": "predicate_became_true", "predicate": {10**5000: "x"}}]
            pr_big_pred["verifiedMilestone"]["outcome"] = 10**5000
            pr_big_pred["recoveryEvent"]["rating"] = 10**5000
            pr_big_pred["recoveryEvent"]["outcome"] = 10**5000
            hyp_big_pred = _make_valid_hypothesis()
            hyp_big_pred["expectedObservableSignal"] = [{"kind": "predicate_became_true", "predicate": {10**5000: "x"}}]
            ok_pr_big, r_pr_big = verify_knowledge_proof_strict(
                pr_big_pred,
                hypothesis=hyp_big_pred,
                incident=_make_valid_incident(),
                turn=t12,
                **_auth_proof_kwargs([t10, t12], probe_rids={"dispatch-s12"}),
            )
            self.assertFalse(ok_pr_big, r_pr_big)
            self.assertTrue(
                any("S_failed:invalid_preregistered_expected_signal:disallowed_predicate_dict_key:<oversized_int:sign=+,bits=" in r for r in r_pr_big),
                r_pr_big,
            )
            self.assertTrue(
                any("S_failed:invalid_or_extra_keys_in_matched_signal:disallowed_predicate_dict_key:<oversized_int:sign=+,bits=" in r for r in r_pr_big),
                r_pr_big,
            )
            self.assertTrue(any("milestone_invalid_outcome:<oversized_int:sign=+,bits=" in r for r in r_pr_big), r_pr_big)
            self.assertTrue(any("recovery_event_failed_r3_plus_gate:<oversized_int:sign=+,bits=" in r for r in r_pr_big), r_pr_big)
            self.assertTrue(any("recovery_event_invalid_outcome:<oversized_int:sign=+,bits=" in r for r in r_pr_big), r_pr_big)

            # (e2) R20 P2-02: Public entrypoints with `allowed_epistemic_capabilities=[10**5000]` and `collect_complete_external_quarantine_corpus(run_id=10**5000, scenario_id=10**5000)` -> ZERO `ValueError`!
            ok_cap_big, r_cap_big = validate_epistemic_incident_and_query(
                _make_valid_incident(),
                native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                obs_index=_build_stage_aware_observation_index([t10]),
                allowed_epistemic_capabilities=[10**5000],
            )
            self.assertFalse(ok_cap_big, r_cap_big)
            self.assertTrue(any("disallowed_requested_capability:" in r for r in r_cap_big), r_cap_big)
            q_big_sc, q_big_inv = collect_complete_external_quarantine_corpus(
                incident=_make_valid_incident(),
                hypotheses=[_make_valid_hypothesis()],
                turns=[t10],
                run_id=10**5000,
                scenario_id=10**5000,
                return_invalid=True,
            )
            self.assertTrue(q_big_inv, (q_big_sc, q_big_inv))
            rep_cap_big = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b],
                arm_e_attempts=[arm_e_base_r16],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-r16": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-r16": [arm_e_base_r16["turn"]]},
                allowed_epistemic_capabilities=[10**5000],
            )
            self.assertEqual(rep_cap_big["eligible_verified_arm_d_events"], 0, rep_cap_big)

            att_big_ep = copy.deepcopy(arm_e_base_r16)
            att_big_ep["epistemicMode"] = 10**5000
            rep_big_ep = evaluate_detachment_reproduction(
                arm_d_events=[valid_arm_d_b, valid_arm_d_sib],
                arm_e_attempts=[att_big_ep, arm_e_valid_sib],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary(), "m13-sess-sib": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-r16": _clean_summary(), "arm-e-traj-sib-ok": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-r16": [arm_e_base_r16["turn"]], "arm-e-traj-sib-ok": [arm_e_valid_sib["turn"]]},
            )
            self.assertEqual(rep_big_ep["unassisted_reproduced_events"], 1, rep_big_ep)
            self.assertTrue(any("arm_e_epistemic_not_off:<oversized_int:sign=+,bits=" in str(x) for x in rep_big_ep["invalid_arm_e_details"]), rep_big_ep)

            # (f) Logistics `candidateId = 10**5000` & turn `gameId = 10**5000` -> ZERO `ValueError`!
            res_big_cid = export_epistemic_flywheel_streams(
                turns=[dict(t10, gameId=10**5000)],
                incidents=[],
                hypotheses=[],
                proofs=[],
                match_summary=_clean_summary(),
                out_dir=root / "adv08_big_cid",
                logistics_preemption_candidates=[{"candidateId": 10**5000}],
            )
            self.assertEqual(res_big_cid["logistics_homeostatic_dpo_count"], 0, res_big_cid)

    def test_adv_09_clear_outcome_conflict_and_strict_initial_skills_subgoals_types(self) -> None:
        """[P1-04 + Section 8] Empty/whitespace `outcome` conflicts AND BOTH `initialSkills` & `initialSubgoals` mutated individually to `None`, `dict`, and `str` ALL fail purity!"""
        base_step = [{"stepIndex": 1, "actionUnits": 500, "terminalClass": "clear_verified", "independentWorldClearVerified": True}]
        camps = [
            {"campaignId": "c-empty-oc", "gameId": "GAME_ALPHA", "steps": [{"stepIndex": 1, "actionUnits": 500, "terminalClass": "clear_verified", "outcome": "", "independentWorldClearVerified": True}]},
            {"campaignId": "c-ws-oc", "gameId": "GAME_ALPHA", "steps": [{"stepIndex": 1, "actionUnits": 500, "terminalClass": "clear_verified", "outcome": "   ", "independentWorldClearVerified": True}]},
            {"campaignId": "c-clean", "gameId": "GAME_BETA", "steps": base_step},
        ]
        for field in ("initialSkills", "initialSubgoals"):
            for tag, bad_val in (("none", None), ("dict", {"k": 1}), ("str", "prefilled")):
                camps.append({"campaignId": f"c-{field}-{tag}", "gameId": "GAME_ALPHA", field: bad_val, "steps": base_step})

        ev = evaluate_autonomous_campaign(camps, budgets=(2000,))
        self.assertEqual(ev["verified_clears"], 1, ev)
        self.assertEqual(ev["terminal_field_conflicts"], 2, ev)
        self.assertEqual(ev["input_purity_violations_count"], 6, ev)

        # R19 P2-02 Autonomous Campaign `campaignId`/`gameId`/`serviceEventId` = `10**5000` & `budgets=(10**5000,)`:
        ev_big_camp = evaluate_autonomous_campaign(
            [
                {"campaignId": 10**5000},
                {
                    "campaignId": "c-big-fields",
                    "gameId": 10**5000,
                    "steps": [
                        {
                            "stepIndex": 1,
                            "actionUnits": 10,
                            "serviceCompleted": True,
                            "serviceEffectVerified": True,
                            "serviceEventId": 10**5000,
                        }
                    ],
                    "serviceEvents": [{"serviceEventId": 10**5000, "completed": True}],
                },
            ]
        )
        self.assertEqual(ev_big_camp["per_campaign"][0]["campaign_id"], "campaign_1", ev_big_camp)
        self.assertEqual(ev_big_camp["per_campaign"][1]["game_id"], "unknown_game", ev_big_camp)
        with self.assertRaises(ValueError) as cm_big_budget:
            evaluate_autonomous_campaign([], budgets=(10**5000,))
        self.assertIn("<oversized_int:sign=+,bits=", str(cm_big_budget.exception))
        self.assertTrue(ev["per_campaign"][2]["verified_clear"])

    def test_adv_10_pure_metadata_allowlist_blocks_zero_billed_receipt_or_milestone_steps(self) -> None:
        """[P1-05] Pure metadata step allowed `actionUnits=0`; adding `dispatchReceiptId`, `returnedToSuspendedFrontier`, `verifiedMilestoneId`, or `dispatched` raises `ValueError`."""
        ev_pure = evaluate_autonomous_campaign(
            [
                {
                    "campaignId": "c-pure-meta",
                    "steps": [
                        {"stepIndex": 1, "actionUnits": 0, "isMetadataOnly": True, "note": "sync"},
                        {"stepIndex": 2, "actionUnits": 100, "terminalClass": "clear_verified", "independentWorldClearVerified": True},
                    ],
                }
            ],
            budgets=(2000,),
        )
        self.assertEqual(ev_pure["per_campaign"][0]["total_action_units"], 100)

        for extra in (
            {"dispatchReceiptId": "dispatch-s12"},
            {"returnedToSuspendedFrontier": True},
            {"verifiedMilestoneId": "M1"},
            {"dispatched": True},
        ):
            step = {"stepIndex": 1, "actionUnits": 0, "isMetadataOnly": True, **extra}
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {extra}"):
                evaluate_autonomous_campaign([{"campaignId": "c-bad", "steps": [step]}])

    def test_adv_11_service_real_step_chronology_regression_after_cross_and_no_virtual_ms(self) -> None:
        """[P1-06] Mandatory explicit `stepIndex`, NO virtual R3+ milestone synthesis, rank regression after crossing (`10 -> 11(rank=12) -> 12(rank=5 + M1)`) denied credit, and non-polluting orphan `serviceEvents`."""
        base_steps = [
            {"stepIndex": 10, "serviceCompleted": True, "serviceEffectVerified": True, "serviceEventId": "S1", "suspendedFrontierRank": 10},
            {"stepIndex": 11, "frontierProgressRank": 12, "returnedToSuspendedFrontier": True, "verifiedMilestoneId": "M1", "milestoneVerified": True, "weakEscapePredicateOnly": False},
        ]
        res_ok = evaluate_autonomous_campaign([{"campaignId": "c-ok", "steps": base_steps}])
        self.assertEqual(res_ok["diagnostics"]["logistics"]["service_completed_events"], 1)
        self.assertEqual(res_ok["diagnostics"]["logistics"]["service_to_progress_events"], 1)

        # 1) Contradictory rank `5 < 10` on same step -> 0 credit
        s_contra = copy.deepcopy(base_steps)
        s_contra[1]["frontierProgressRank"] = 5
        self.assertEqual(evaluate_autonomous_campaign([{"campaignId": "c-c", "steps": s_contra}])["diagnostics"]["logistics"]["service_to_progress_events"], 0)

        # 2) R4 P1-06 Counterexample: step 11 crosses (`rank=12`, no milestone), step 12 regresses (`rank=5`, claims returned + `M1`) -> 0 credit!
        s_regress_after = [
            {"stepIndex": 10, "serviceCompleted": True, "serviceEffectVerified": True, "serviceEventId": "S1", "suspendedFrontierRank": 10},
            {"stepIndex": 11, "frontierProgressRank": 12, "returnedToSuspendedFrontier": True},
            {"stepIndex": 12, "frontierProgressRank": 5, "returnedToSuspendedFrontier": True, "verifiedMilestoneId": "M1", "milestoneVerified": True, "weakEscapePredicateOnly": False},
        ]
        self.assertEqual(evaluate_autonomous_campaign([{"campaignId": "c-reg", "steps": s_regress_after}])["diagnostics"]["logistics"]["service_to_progress_events"], 0)

        # 3) Missing explicit `stepIndex` -> ValueError!
        s_no_idx = copy.deepcopy(base_steps)
        del s_no_idx[1]["stepIndex"]
        with self.assertRaises(ValueError):
            evaluate_autonomous_campaign([{"campaignId": "c-noidx", "steps": s_no_idx}])

        # 4) Out-of-order `stepIndex` without rollback -> ValueError!
        s_ooo = copy.deepcopy(base_steps)
        s_ooo[1]["stepIndex"] = 9
        with self.assertRaises(ValueError):
            evaluate_autonomous_campaign([{"campaignId": "c-ooo", "steps": s_ooo}])

        # 5) Virtual R3+ without real `verifiedMilestoneId` & `milestoneVerified=True` -> 0 credit!
        s_virtual_r3 = [
            {"stepIndex": 10, "serviceCompleted": True, "serviceEffectVerified": True, "serviceEventId": "S1", "suspendedFrontierRank": 10},
            {"stepIndex": 11, "frontierProgressRank": 12, "returnedToSuspendedFrontier": True, "recoveryRating": "R3+", "originalObstacleResolved": True, "weakEscapePredicateOnly": False},
        ]
        self.assertEqual(evaluate_autonomous_campaign([{"campaignId": "c-vr3", "steps": s_virtual_r3}])["diagnostics"]["logistics"]["service_to_progress_events"], 0)

        # 6) Missing `serviceEffectVerified=True` & rollback service registration -> 0 completed!
        s_ne = copy.deepcopy(base_steps)
        del s_ne[0]["serviceEffectVerified"]
        self.assertEqual(evaluate_autonomous_campaign([{"campaignId": "c-ne", "steps": s_ne}])["diagnostics"]["logistics"]["service_completed_events"], 0)
        s_rb = copy.deepcopy(base_steps)
        s_rb[0]["isRollback"] = True
        self.assertEqual(evaluate_autonomous_campaign([{"campaignId": "c-rb", "steps": s_rb}])["diagnostics"]["logistics"]["service_completed_events"], 0)

        # 7) Orphan top-level `serviceEvents` -> 0 completed!
        res_orph = evaluate_autonomous_campaign(
            [{"campaignId": "c-orph", "steps": [], "serviceEvents": [{"serviceEventId": "S-ghost", "completed": True}]}]
        )
        self.assertEqual(res_orph["diagnostics"]["logistics"]["service_completed_events"], 0)
        self.assertEqual(res_orph["per_campaign"][0]["unreconciled_top_level_service_events"], 1)

        # [S6-10] Section 6 / P1-06 Single-Variable Isolations:
        # 8a) Non-string `verifiedMilestoneId=True` -> rejected (`0` verified milestones, `0` credited)!
        s_bool_ms = copy.deepcopy(base_steps)
        s_bool_ms[1]["verifiedMilestoneId"] = True
        ev_bm = evaluate_autonomous_campaign([{"campaignId": "c-bool-ms", "steps": s_bool_ms}])
        self.assertEqual(ev_bm["diagnostics"]["objectives"]["milestones_verified"], 0)
        self.assertEqual(ev_bm["diagnostics"]["logistics"]["service_to_progress_events"], 0)

        # 8b) `suspendedFrontierRank=0` with missing OR non-numeric `frontierProgressRank` on credit step -> `0` credited (valid `0` passes)!
        s_zero_ok = [
            {"stepIndex": 10, "serviceCompleted": True, "serviceEffectVerified": True, "serviceEventId": "S0", "suspendedFrontierRank": 0},
            {"stepIndex": 11, "frontierProgressRank": 0, "returnedToSuspendedFrontier": True, "verifiedMilestoneId": "M0", "milestoneVerified": True, "weakEscapePredicateOnly": False},
        ]
        self.assertEqual(evaluate_autonomous_campaign([{"campaignId": "c-z0-ok", "steps": s_zero_ok}])["diagnostics"]["logistics"]["service_to_progress_events"], 1)
        s_zero_miss = copy.deepcopy(s_zero_ok)
        del s_zero_miss[1]["frontierProgressRank"]
        self.assertEqual(evaluate_autonomous_campaign([{"campaignId": "c-z0-miss", "steps": s_zero_miss}])["diagnostics"]["logistics"]["service_to_progress_events"], 0)
        s_zero_bad = copy.deepcopy(s_zero_ok)
        s_zero_bad[1]["frontierProgressRank"] = "invalid_rank"
        self.assertEqual(evaluate_autonomous_campaign([{"campaignId": "c-z0-bad", "steps": s_zero_bad}])["diagnostics"]["logistics"]["service_to_progress_events"], 0)

        # 8c) R5 P1-06: Post-crossing rank regression `10 -> 12 -> 11` (still > 10, but < crossed peak 12!) -> `0` credited!
        s_peak_reg = [
            {"stepIndex": 10, "serviceCompleted": True, "serviceEffectVerified": True, "serviceEventId": "S1", "suspendedFrontierRank": 10},
            {"stepIndex": 11, "frontierProgressRank": 12, "returnedToSuspendedFrontier": True},
            {"stepIndex": 12, "frontierProgressRank": 11, "returnedToSuspendedFrontier": True, "verifiedMilestoneId": "M1", "milestoneVerified": True, "weakEscapePredicateOnly": False},
        ]
        self.assertEqual(evaluate_autonomous_campaign([{"campaignId": "c-peak-reg", "steps": s_peak_reg}])["diagnostics"]["logistics"]["service_to_progress_events"], 0)

        # 8d) R5 P1-06: Top-level `verifiedMilestonesCount` RECONCILES ONLY (NEVER inflates entity-backed count)!
        ev_inf = evaluate_autonomous_campaign([{"campaignId": "c-inf", "steps": [], "verifiedMilestonesCount": 5}])
        self.assertEqual(ev_inf["diagnostics"]["objectives"]["milestones_verified"], 0)
        self.assertEqual(ev_inf["per_campaign"][0]["milestone_count_conflicts"], 1)

    def test_adv_12_arm_d_vs_arm_e_isolated_reuses_authoritative_traj_and_game_id(self) -> None:
        """[P1-07 + Section 8] Mandatory `arm_e_turns_by_trajectory`, 6 single-variable Arm D reuse mutations (session / non-proof trajectory receipt `dispatch-s10` / proofId / milestoneId / recoveryEventId / missing auth traj), authoritative turn `gameId` override check, and shared Stream C registry."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "s12.png"
            _write_png(img)
            t10 = _make_turn(step_index=10, img_path=img)
            t12 = _make_turn(step_index=12, img_path=img, probe_hypothesis_id="hyp-good-1")
            inc_1 = _make_valid_incident(incident_id="incident-01")
            hyp_1 = _make_valid_hypothesis(hypothesis_id="hyp-good-1", incident_id="incident-01")
            pr_1 = _make_valid_proof(proof_id="proof-01", hypothesis_id="hyp-good-1", incident_id="incident-01")

            arm_d = [
                {
                    "eventId": "incident-01",
                    "gameId": "GAME_ALPHA",
                    "reproductionEligible": True,
                    "matchSummary": _clean_summary(),
                    "incident": inc_1,
                    "hypothesis": hyp_1,
                    "proof": pr_1,
                    "turn": t12,
                    "turns": [t10, t12],
                }
            ]
            arm_e_clean = _make_valid_arm_e_attempt(
                event_id="incident-01",
                impasse_sig="fp:incident-01",
                img_path=img,
                arm_e_game_id="GAME_BETA",
                transfer_scope="cross_game",
            )
            d_sums = {"m13-sess-1": _clean_summary()}
            e_sums = {"arm-e-traj-1": _clean_summary()}
            e_turns_ok = {"arm-e-traj-1": [arm_e_clean["turn"]]}

            # Positive baseline -> 1.0!
            rep_ok = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=[arm_e_clean],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory=e_turns_ok,
            )
            self.assertAlmostEqual(rep_ok["detachment_rate"], 1.0)
            self.assertAlmostEqual(rep_ok["cross_variant_or_game_transfer_rate"], 1.0)

            # 0a-R25-A1) Prebuilt `recovery_events_by_ck` passed directly to `evaluate_detachment_reproduction` containing
            # an unreferenced dual-ID record keyed under `"rec-other"` with `{"recoveryEventId": "rec-other", "eventId": "arm-e-rec-s20"}`
            # MUST inspect internal dual IDs and ban `"arm-e-rec-s20"` from Arm E reuse (`1 -> 0`)!
            rec_s12_valid = _make_valid_recovery_event(
                recovery_event_id="rec-s12",
                incident_id="incident-01",
                impasse_sig="fp:incident-01",
                session_id="m13-sess-1",
                timeline_id="tl-main",
                step_index=12,
            )
            rec_other_dual = _make_valid_recovery_event(
                recovery_event_id="rec-other",
                incident_id="incident-01",
                impasse_sig="fp:incident-01",
                session_id="m13-sess-1",
                timeline_id="tl-main",
                step_index=12,
                eventId="arm-e-rec-s20",
            )
            rep_a1_prebuilt = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=[arm_e_clean],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory=e_turns_ok,
                recovery_events_by_ck={
                    ("", "", "m13-sess-1", "tl-main@ep0", "rec-s12"): rec_s12_valid,
                    ("", "", "m13-sess-1", "tl-main@ep0", "rec-other"): rec_other_dual,
                },
            )
            self.assertEqual(rep_a1_prebuilt["eligible_verified_arm_d_events"], 1, rep_a1_prebuilt)
            self.assertEqual(rep_a1_prebuilt["unassisted_reproduced_events"], 0, rep_a1_prebuilt)
            self.assertTrue(
                any("arm_e_reuses_arm_d_recovery_event_id" in str(x) for x in rep_a1_prebuilt["invalid_arm_e_details"]),
                rep_a1_prebuilt["invalid_arm_e_details"],
            )

            # 0a-R26-A1 & P2-NEW-05) Prebuilt `recovery_events_by_ck` key validation & normalization:
            # (i) Whitespace-padded prebuilt key `("", "", " m13-sess-1 ", "tl-main@ep0", "rec-other")` (BOTH orders!) -> bans Arm E `"arm-e-rec-s20"`!
            # (ii) Two colliding normalized keys `("m13-sess-1")` vs `(" m13-sess-1 ")` (BOTH orders!) -> bidirectional taint (`eligible == 0`)!
            # (iii) Malformed 4-tuple / non-tuple / non-str keys -> ZERO `IndexError`, cleanly rejects!
            for ws_ord_tag, ws_map in (
                (
                    "s12_first",
                    {
                        ("", "", "m13-sess-1", "tl-main@ep0", "rec-s12"): rec_s12_valid,
                        ("", "", " m13-sess-1 ", "tl-main@ep0", "rec-other"): rec_other_dual,
                    },
                ),
                (
                    "other_first",
                    {
                        ("", "", " m13-sess-1 ", "tl-main@ep0", "rec-other"): rec_other_dual,
                        ("", "", "m13-sess-1", "tl-main@ep0", "rec-s12"): rec_s12_valid,
                    },
                ),
            ):
                rep_a1_ws = evaluate_detachment_reproduction(
                    arm_d_events=arm_d,
                    arm_e_attempts=[arm_e_clean],
                    arm_d_summaries_by_session=d_sums,
                    arm_e_summaries_by_trajectory=e_sums,
                    arm_e_turns_by_trajectory=e_turns_ok,
                    recovery_events_by_ck=ws_map,
                )
                self.assertEqual(rep_a1_ws["eligible_verified_arm_d_events"], 1, f"a1_ws/{ws_ord_tag}: {rep_a1_ws}")
                self.assertEqual(rep_a1_ws["unassisted_reproduced_events"], 0, f"a1_ws/{ws_ord_tag}: {rep_a1_ws}")
                self.assertTrue(
                    any("arm_e_reuses_arm_d_recovery_event_id" in str(x) for x in rep_a1_ws["invalid_arm_e_details"]),
                    f"a1_ws/{ws_ord_tag}: {rep_a1_ws['invalid_arm_e_details']}",
                )
            for col_ord_tag, col_map in (
                (
                    "clean_then_ws",
                    {
                        ("", "", "m13-sess-1", "tl-main@ep0", "rec-s12"): rec_s12_valid,
                        ("", "", " m13-sess-1 ", "tl-main@ep0", "rec-s12"): rec_s12_valid,
                    },
                ),
                (
                    "ws_then_clean",
                    {
                        ("", "", " m13-sess-1 ", "tl-main@ep0", "rec-s12"): rec_s12_valid,
                        ("", "", "m13-sess-1", "tl-main@ep0", "rec-s12"): rec_s12_valid,
                    },
                ),
            ):
                rep_a1_col = evaluate_detachment_reproduction(
                    arm_d_events=arm_d,
                    arm_e_attempts=[arm_e_clean],
                    arm_d_summaries_by_session=d_sums,
                    arm_e_summaries_by_trajectory=e_sums,
                    arm_e_turns_by_trajectory=e_turns_ok,
                    recovery_events_by_ck=col_map,
                )
                self.assertEqual(rep_a1_col["eligible_verified_arm_d_events"], 0, f"a1_col/{col_ord_tag}: {rep_a1_col}")
                self.assertEqual(rep_a1_col["unassisted_reproduced_events"], 0, f"a1_col/{col_ord_tag}: {rep_a1_col}")
            for bad_ck_tag, bad_ck_map in (
                ("four_tuple", {("", "", "m13-sess-1", "tl-main@ep0"): rec_s12_valid}),
                ("non_tuple_str", {"bad_prebuilt_key": rec_s12_valid}),
                ("non_str_dim", {("", "", 12345, "tl-main@ep0", "rec-s12"): rec_s12_valid}),
            ):
                rep_bad_ck = evaluate_detachment_reproduction(
                    arm_d_events=arm_d,
                    arm_e_attempts=[arm_e_clean],
                    arm_d_summaries_by_session=d_sums,
                    arm_e_summaries_by_trajectory=e_sums,
                    arm_e_turns_by_trajectory=e_turns_ok,
                    recovery_events_by_ck=bad_ck_map,
                )
                self.assertEqual(rep_bad_ck["eligible_verified_arm_d_events"], 0, f"p2_new05/{bad_ck_tag}: {rep_bad_ck}")
                self.assertEqual(rep_bad_ck["unassisted_reproduced_events"], 0, f"p2_new05/{bad_ck_tag}: {rep_bad_ck}")

            # 0a-R27-A1) Malformed prebuilt key + valid record coexistence + incomplete internal timeline + 5th-dim ID preservation + cross-run isolation (`""` vs `"other-run"`):
            # (i) 4-tuple `tl-OTHER@ep0` holding incomplete `tl-main` (missing epoch) dual-ID record coexisting with valid `rec-s12` (BOTH orders!) -> eligible==1, unassisted==0!
            rec_malf_tl_main_no_ep = {
                "sessionId": "m13-sess-1",
                "timelineId": "tl-main",
                "recoveryEventId": "rec-other",
                "eventId": "arm-e-rec-s20",
            }
            for coex_tag, coex_map in (
                (
                    "valid_then_malf4",
                    {
                        ("", "", "m13-sess-1", "tl-main@ep0", "rec-s12"): rec_s12_valid,
                        ("", "", "m13-sess-1", "tl-OTHER@ep0"): rec_malf_tl_main_no_ep,
                    },
                ),
                (
                    "malf4_then_valid",
                    {
                        ("", "", "m13-sess-1", "tl-OTHER@ep0"): rec_malf_tl_main_no_ep,
                        ("", "", "m13-sess-1", "tl-main@ep0", "rec-s12"): rec_s12_valid,
                    },
                ),
                (
                    "malf5_keep_5th_dim_id",
                    {
                        ("", "", "m13-sess-1", "tl-main@ep0", "rec-s12"): rec_s12_valid,
                        ("", "", "m13-sess-1", "tl-OTHER", "arm-e-rec-s20"): {
                            "sessionId": "m13-sess-1",
                            "timelineId": "tl-main",
                        },
                    },
                ),
                (
                    "valid5_internal_tl_conflict_no_ep",
                    {
                        ("", "", "m13-sess-1", "tl-main@ep0", "rec-s12"): rec_s12_valid,
                        ("", "", "m13-sess-1", "tl-OTHER@ep0", "rec-other"): rec_malf_tl_main_no_ep,
                    },
                ),
            ):
                rep_r27_a1 = evaluate_detachment_reproduction(
                    arm_d_events=arm_d,
                    arm_e_attempts=[arm_e_clean],
                    arm_d_summaries_by_session=d_sums,
                    arm_e_summaries_by_trajectory=e_sums,
                    arm_e_turns_by_trajectory=e_turns_ok,
                    recovery_events_by_ck=coex_map,
                )
                self.assertEqual(rep_r27_a1["eligible_verified_arm_d_events"], 1, f"r27_a1/{coex_tag}: {rep_r27_a1}")
                self.assertEqual(rep_r27_a1["unassisted_reproduced_events"], 0, f"r27_a1/{coex_tag}: {rep_r27_a1}")
                self.assertTrue(
                    any("arm_e_reuses_arm_d_recovery_event_id" in str(x) for x in rep_r27_a1["invalid_arm_e_details"]),
                    f"r27_a1/{coex_tag}: {rep_r27_a1['invalid_arm_e_details']}",
                )
            # (ii) Cross-run isolation (`""` strictly distinct from `None`!): unscoped `("", "", ...)` mismatched entry MUST NOT poison `"other-run"`!
            arm_d_other_run = copy.deepcopy(arm_d)
            arm_d_other_run[0]["runId"] = "other-run"
            arm_d_other_run[0]["scenarioId"] = "other-sc"
            for sub_k in ("incident", "hypothesis", "proof", "turn"):
                arm_d_other_run[0][sub_k]["runId"] = "other-run"
                arm_d_other_run[0][sub_k]["scenarioId"] = "other-sc"
            for inl_k in ("recoveryEvent", "verifiedRecovery", "verifiedMilestone"):
                if isinstance(arm_d_other_run[0]["proof"].get(inl_k), dict):
                    arm_d_other_run[0]["proof"][inl_k]["runId"] = "other-run"
                    arm_d_other_run[0]["proof"][inl_k]["scenarioId"] = "other-sc"
            for tr_o in arm_d_other_run[0]["turns"]:
                tr_o["runId"] = "other-run"
                tr_o["scenarioId"] = "other-sc"
            rec_s12_other_run = copy.deepcopy(rec_s12_valid)
            rec_s12_other_run["runId"] = "other-run"
            rec_s12_other_run["scenarioId"] = "other-sc"
            arm_e_other_run = copy.deepcopy(arm_e_clean)
            arm_e_other_run["runId"] = "other-run"
            arm_e_other_run["scenarioId"] = "other-sc"
            arm_e_other_run["turn"]["runId"] = "other-run"
            arm_e_other_run["turn"]["scenarioId"] = "other-sc"
            rep_r27_a1_xrun = evaluate_detachment_reproduction(
                arm_d_events=arm_d_other_run,
                arm_e_attempts=[arm_e_other_run],
                arm_d_summaries_by_session={("other-run", "other-sc", "m13-sess-1"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [arm_e_other_run["turn"]]},
                recovery_events_by_ck={
                    ("other-run", "other-sc", "m13-sess-1", "tl-main@ep0", "rec-s12"): rec_s12_other_run,
                    ("", "", "m13-sess-1", "tl-OTHER@ep0", "rec-other"): rec_malf_tl_main_no_ep,
                    ("", "", "m13-sess-1", "tl-OTHER@ep0"): rec_malf_tl_main_no_ep,
                },
                run_id="other-run",
                scenario_id="other-sc",
            )
            self.assertEqual(rep_r27_a1_xrun["eligible_verified_arm_d_events"], 1, rep_r27_a1_xrun)
            self.assertEqual(rep_r27_a1_xrun["unassisted_reproduced_events"], 1, rep_r27_a1_xrun)
            # (iii) Explicit non-empty `rec_v["runId"]` under unscoped `("", "", ...)` key MUST mismatch (never silently ignored)!
            rec_s12_explicit_run = copy.deepcopy(rec_s12_valid)
            rec_s12_explicit_run["runId"] = "other-run"
            rep_r27_a1_unscoped_mismatch = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=[arm_e_clean],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory=e_turns_ok,
                recovery_events_by_ck={("", "", "m13-sess-1", "tl-main@ep0", "rec-s12"): rec_s12_explicit_run},
            )
            self.assertEqual(rep_r27_a1_unscoped_mismatch["eligible_verified_arm_d_events"], 0, rep_r27_a1_unscoped_mismatch)

            # 0a-R25/R26-P2-NEW-04) Malformed `incident["recoveryEventIds"]` (`1`, `"rec-s12"`, `["rec-s12", "   "]`,
            # explicit `None`, `[""]`, `["rec-s12", 7]`) MUST NOT raise `TypeError` or silently pass — cleanly rejects!
            for rid_tag, bad_inc_rids, exp_rid_frag in (
                ("int", 1, "arm_d_invalid_incident_recovery_event_ids:"),
                ("bare_str", "rec-s12", "arm_d_invalid_incident_recovery_event_ids:"),
                ("blank_elem", ["rec-s12", "   "], "arm_d_invalid_incident_recovery_event_ids:"),
                ("explicit_none", None, "arm_d_invalid_incident_recovery_event_ids:None"),
                ("empty_elem", [""], "arm_d_invalid_incident_recovery_event_ids:"),
                ("mixed_int_elem", ["rec-s12", 7], "arm_d_invalid_incident_recovery_event_ids:"),
            ):
                arm_d_bad_rids = copy.deepcopy(arm_d)
                arm_d_bad_rids[0]["incident"]["recoveryEventIds"] = bad_inc_rids
                rep_bad_rids = evaluate_detachment_reproduction(
                    arm_d_events=arm_d_bad_rids,
                    arm_e_attempts=[arm_e_clean],
                    arm_d_summaries_by_session=d_sums,
                    arm_e_summaries_by_trajectory=e_sums,
                    arm_e_turns_by_trajectory=e_turns_ok,
                )
                self.assertEqual(rep_bad_rids["eligible_verified_arm_d_events"], 0, f"{rid_tag}: {rep_bad_rids}")
                self.assertTrue(
                    any(exp_rid_frag in str(x) for x in rep_bad_rids["ineligible_arm_d_details"]),
                    f"{rid_tag}: {rep_bad_rids['ineligible_arm_d_details']}",
                )
            # Confirm omitted `recoveryEventIds` still passes cleanly!
            arm_d_omit_rids = copy.deepcopy(arm_d)
            arm_d_omit_rids[0]["incident"].pop("recoveryEventIds", None)
            rep_omit_rids = evaluate_detachment_reproduction(
                arm_d_events=arm_d_omit_rids,
                arm_e_attempts=[arm_e_clean],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory=e_turns_ok,
            )
            self.assertEqual(rep_omit_rids["eligible_verified_arm_d_events"], 1, rep_omit_rids)
            self.assertEqual(rep_omit_rids["unassisted_reproduced_events"], 1, rep_omit_rids)

            # 0a-R26-A2) Incomplete-scope table record (omitting `timelineEpoch`) inside `ev["recoveryEvents"]` carrying
            # dual IDs `{"recoveryEventId": "rec-other", "eventId": "arm-e-rec-s20"}` MUST emit `(partial_pattern, rid)`
            # and ban Arm E reuse of `"arm-e-rec-s20"` on `tl-main` (`1 -> 0`), while `tl-OTHER` stays isolated (`1 -> 1`)!
            arm_d_ev_tbl_inc = copy.deepcopy(arm_d)
            arm_d_ev_tbl_inc[0]["recoveryEvents"] = [
                rec_s12_valid,
                {
                    "sessionId": "m13-sess-1",
                    "timelineId": "tl-main",
                    "recoveryEventId": "rec-other",
                    "eventId": "arm-e-rec-s20",
                },
            ]
            rep_a2_ev_tbl = evaluate_detachment_reproduction(
                arm_d_events=arm_d_ev_tbl_inc,
                arm_e_attempts=[arm_e_clean],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory=e_turns_ok,
            )
            self.assertEqual(rep_a2_ev_tbl["eligible_verified_arm_d_events"], 1, rep_a2_ev_tbl)
            self.assertEqual(rep_a2_ev_tbl["unassisted_reproduced_events"], 0, rep_a2_ev_tbl)
            self.assertTrue(
                any("arm_e_reuses_arm_d_recovery_event_id" in str(x) for x in rep_a2_ev_tbl["invalid_arm_e_details"]),
                rep_a2_ev_tbl["invalid_arm_e_details"],
            )
            # Cross-timeline isolation control: incomplete-scope table record on `tl-OTHER` does NOT taint `tl-main`!
            arm_d_ev_tbl_other_tl = copy.deepcopy(arm_d)
            arm_d_ev_tbl_other_tl[0]["recoveryEvents"] = [
                rec_s12_valid,
                {
                    "sessionId": "m13-sess-1",
                    "timelineId": "tl-OTHER",
                    "recoveryEventId": "rec-other",
                    "eventId": "arm-e-rec-s20",
                },
            ]
            rep_a2_ev_tbl_iso = evaluate_detachment_reproduction(
                arm_d_events=arm_d_ev_tbl_other_tl,
                arm_e_attempts=[arm_e_clean],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory=e_turns_ok,
            )
            self.assertEqual(rep_a2_ev_tbl_iso["eligible_verified_arm_d_events"], 1, rep_a2_ev_tbl_iso)
            self.assertEqual(rep_a2_ev_tbl_iso["unassisted_reproduced_events"], 1, rep_a2_ev_tbl_iso)

            # 0b) R20/R21/R23 P1-03 & P1-C: Strict EXACT raw-value `VALID_TRANSFER_SCOPES` validation — mutating ONLY `transferScope`
            # to `10**5000`, `"foo"`, `""`, `" CROSS_GAME "`, `"Same_State"`, or explicit `None` MUST reject (NEVER fall back to `same_state` or normalize)!
            for ts_tag, bad_ts, exp_frag in (
                ("big_int", 10**5000, "arm_e_invalid_transfer_scope:<oversized_int:sign=+,bits="),
                ("unknown_str", "foo", "arm_e_invalid_transfer_scope:foo"),
                ("blank_str", "", "arm_e_invalid_transfer_scope:"),
                ("padded_upper", " CROSS_GAME ", "arm_e_invalid_transfer_scope: CROSS_GAME "),
                ("mixed_case", "Same_State", "arm_e_invalid_transfer_scope:Same_State"),
                ("explicit_none", None, "arm_e_invalid_transfer_scope:None"),
            ):
                e_bad_ts = copy.deepcopy(arm_e_clean)
                e_bad_ts["transferScope"] = bad_ts
                rep_bad_ts = evaluate_detachment_reproduction(
                    arm_d_events=arm_d,
                    arm_e_attempts=[e_bad_ts],
                    arm_d_summaries_by_session=d_sums,
                    arm_e_summaries_by_trajectory=e_sums,
                    arm_e_turns_by_trajectory=e_turns_ok,
                )
                self.assertEqual(rep_bad_ts["unassisted_reproduced_events"], 0, f"ts/{ts_tag}: {rep_bad_ts}")
                self.assertEqual(rep_bad_ts["same_state_reproduction_rate"], 0.0, f"ts/{ts_tag}: {rep_bad_ts}")
                self.assertEqual(rep_bad_ts["cross_variant_or_game_transfer_rate"], 0.0, f"ts/{ts_tag}: {rep_bad_ts}")
                self.assertTrue(
                    any(exp_frag in str(x) for x in rep_bad_ts["invalid_arm_e_details"]),
                    f"ts/{ts_tag}: {rep_bad_ts['invalid_arm_e_details']}",
                )
            # Confirm omitted `transferScope` on same-game attempt still defaults cleanly to `"same_state"`!
            e_omit_ts = _make_valid_arm_e_attempt(
                event_id="incident-01",
                impasse_sig="fp:incident-01",
                img_path=img,
                arm_e_game_id="GAME_ALPHA",
                transfer_scope="same_state",
            )
            e_omit_ts.pop("transferScope", None)
            rep_omit_ts = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=[e_omit_ts],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory={"arm-e-traj-1": [e_omit_ts["turn"]]},
            )
            self.assertEqual(rep_omit_ts["unassisted_reproduced_events"], 1, rep_omit_ts)
            self.assertAlmostEqual(rep_omit_ts["same_state_reproduction_rate"], 1.0, msg=str(rep_omit_ts))

            # R23 P1-C: Explicit `{"transferScope": None}` on the SAME same-game baseline MUST REJECT (NEVER default to `"same_state"`)!
            e_none_ts = copy.deepcopy(e_omit_ts)
            e_none_ts["transferScope"] = None
            rep_none_ts = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=[e_none_ts],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory={"arm-e-traj-1": [e_none_ts["turn"]]},
            )
            self.assertEqual(rep_none_ts["unassisted_reproduced_events"], 0, rep_none_ts)
            self.assertEqual(rep_none_ts["same_state_reproduction_rate"], 0.0, rep_none_ts)
            self.assertTrue(
                any("arm_e_invalid_transfer_scope:None" in str(x) for x in rep_none_ts["invalid_arm_e_details"]),
                rep_none_ts["invalid_arm_e_details"],
            )

            # 1) R4 P1-07: Omitting `arm_e_turns_by_trajectory` MUST reject inline-only `attempt["turn"]`!
            rep_no_et = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=[arm_e_clean],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory=None,
            )
            self.assertEqual(rep_no_et["unassisted_reproduced_events"], 0)
            self.assertTrue(any("arm_e_missing_authoritative_trajectory" in str(x) for x in rep_no_et["invalid_arm_e_details"]))

            # 2) Section 8: 5 ISOLATED single-variable Arm D reuse mutations (only ONE field reused per test!)
            # 2a) ONLY reuse Arm D sessionId (`m13-sess-1`)
            e_sess = _make_valid_arm_e_attempt(event_id="incident-01", impasse_sig="fp:incident-01", img_path=img, arm_e_session="m13-sess-1", arm_e_game_id="GAME_BETA", transfer_scope="cross_game")
            rep_s = evaluate_detachment_reproduction(arm_d_events=arm_d, arm_e_attempts=[e_sess], arm_d_summaries_by_session=d_sums, arm_e_summaries_by_trajectory=e_sums, arm_e_turns_by_trajectory={"arm-e-traj-1": [e_sess["turn"]]})
            self.assertEqual(rep_s["unassisted_reproduced_events"], 0)
            self.assertTrue(any("arm_e_reuses_arm_d_session" in str(x) for x in rep_s["invalid_arm_e_details"]))

            # 2b) R4 P1-07 Counterexample: ONLY append Arm D's non-proof trajectory receipt `dispatch-s10` to `dispatchReceiptRefs`!
            e_rcpt10 = copy.deepcopy(arm_e_clean)
            e_rcpt10["reproductionProof"]["dispatchReceiptRefs"].append("dispatch-s10")
            rep_r10 = evaluate_detachment_reproduction(arm_d_events=arm_d, arm_e_attempts=[e_rcpt10], arm_d_summaries_by_session=d_sums, arm_e_summaries_by_trajectory=e_sums, arm_e_turns_by_trajectory=e_turns_ok)
            self.assertEqual(rep_r10["unassisted_reproduced_events"], 0)
            self.assertTrue(any("arm_e_proof_reuses_arm_d_receipt_ref:dispatch-s10" in str(x) for x in rep_r10["invalid_arm_e_details"]))

            # [S6-11] Section 6 / P1-07 Blocking Counterexamples:
            # 2b-ii) Unreferenced early turn in Arm E trajectory carrying Arm D receipt `dispatch-s10` -> REJECTED!
            e_early_t15 = _make_turn(
                step_index=15,
                img_path=img,
                session_id="arm-e-sess-1",
                timeline_id="tl-arm-e",
                game_id="GAME_BETA",
                receipt_id="dispatch-s10",
            )
            rep_early_reuse = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=[arm_e_clean],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory={"arm-e-traj-1": [e_early_t15, arm_e_clean["turn"]]},
            )
            self.assertEqual(rep_early_reuse["unassisted_reproduced_events"], 0, rep_early_reuse)
            self.assertTrue(any("arm_e_trajectory_reuses_arm_d_receipt_id:dispatch-s10" in str(x) for x in rep_early_reuse["invalid_arm_e_details"]), rep_early_reuse)

            # 2b-iii) R7 Split Single-Variable Isolation (Astra R6 T2206-2225):
            # (a) Referenced foreign-session Arm E receipt -> rejected!
            e_foreign_t16 = _make_turn(
                step_index=16,
                img_path=img,
                session_id="arm-e-sess-FOREIGN",
                timeline_id="tl-arm-e",
                game_id="GAME_BETA",
                receipt_id="arm-e-disp-s16-foreign",
            )
            e_att_x_rcpt = copy.deepcopy(arm_e_clean)
            e_att_x_rcpt["reproductionProof"]["dispatchReceiptRefs"].append("arm-e-disp-s16-foreign")
            rep_x_rcpt = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=[e_att_x_rcpt],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory={"arm-e-traj-1": [e_foreign_t16, arm_e_clean["turn"]]},
            )
            self.assertEqual(rep_x_rcpt["unassisted_reproduced_events"], 0, rep_x_rcpt)
            self.assertTrue(any("arm_e_proof_receipt_trajectory_mismatch:arm-e-disp-s16-foreign" in str(x) for x in rep_x_rcpt["invalid_arm_e_details"]), rep_x_rcpt)

            # (b) UNREFERENCED early Arm E turn (top-level `sessionId` matches `arm-e-sess-1`, NOT referenced in `dispatchReceiptRefs`!),
            # ONLY nested `dispatchReceipt["sessionId"] = "arm-e-sess-FOREIGN"` mutated -> REJECTED via full-trajectory turn validation!
            e_early_bad_rcpt = _make_turn(
                step_index=16,
                img_path=img,
                session_id="arm-e-sess-1",
                timeline_id="tl-arm-e",
                game_id="GAME_BETA",
                receipt_id="arm-e-disp-s16-bad",
            )
            e_early_bad_rcpt["dispatchReceipt"]["sessionId"] = "arm-e-sess-FOREIGN"
            rep_early_bad = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=[arm_e_clean],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory={"arm-e-traj-1": [e_early_bad_rcpt, arm_e_clean["turn"]]},
            )
            self.assertEqual(rep_early_bad["unassisted_reproduced_events"], 0, rep_early_bad)
            self.assertTrue(any("arm_e_trajectory_invalid_dispatched_turn:s16" in str(x) for x in rep_early_bad["invalid_arm_e_details"]), rep_early_bad)

            # (b2) [FINAL TIER-A P1-07 ①] Full-trajectory Arm E unassisted purity check:
            # Clean earlier Arm E turn `s16` referenced by `reproductionProof.dispatchReceiptRefs` passes (`1`),
            # while mutating ONLY that earlier turn to call `epistemic.search` (`toolScratchpad`), `externalToolCalls=1`,
            # or `epistemicMode="on"` (referenced OR unreferenced!) MUST reject (`unassisted == 0`, Stream C `== 0`)!
            e_early_clean_t16 = _make_turn(
                step_index=16,
                img_path=img,
                session_id="arm-e-sess-1",
                timeline_id="tl-arm-e",
                game_id="GAME_BETA",
                receipt_id="arm-e-disp-s16-clean",
            )
            e_att_with_s16 = copy.deepcopy(arm_e_clean)
            e_att_with_s16["reproductionProof"]["dispatchReceiptRefs"].append("arm-e-disp-s16-clean")
            rep_s16_pos = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=[e_att_with_s16],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory={"arm-e-traj-1": [e_early_clean_t16, arm_e_clean["turn"]]},
            )
            self.assertEqual(rep_s16_pos["unassisted_reproduced_events"], 1, rep_s16_pos)
            for pur_tag, pur_patch, exp_pur_err in (
                ("scratchpad_search", {"toolScratchpad": ['Tool [epistemic.search] => {"incidentId":"incident-01"}']}, "arm_e_trajectory_nonempty_tool_scratchpad:s16"),
                ("nonzero_ext_calls", {"externalToolCalls": 1}, "arm_e_trajectory_nonzero_external_tool_calls:s16"),
                ("epistemic_mode_on", {"epistemicMode": "on"}, "arm_e_trajectory_epistemic_not_off:s16"),
            ):
                e_early_tainted = copy.deepcopy(e_early_clean_t16)
                e_early_tainted.update(pur_patch)
                for ref_tag, att_obj in (("referenced", e_att_with_s16), ("unreferenced", arm_e_clean)):
                    rep_pur_fail = evaluate_detachment_reproduction(
                        arm_d_events=arm_d,
                        arm_e_attempts=[att_obj],
                        arm_d_summaries_by_session=d_sums,
                        arm_e_summaries_by_trajectory=e_sums,
                        arm_e_turns_by_trajectory={"arm-e-traj-1": [e_early_tainted, arm_e_clean["turn"]]},
                    )
                    self.assertEqual(rep_pur_fail["unassisted_reproduced_events"], 0, f"{pur_tag}/{ref_tag}: {rep_pur_fail}")
                    self.assertTrue(
                        any(exp_pur_err in str(x) for x in rep_pur_fail["invalid_arm_e_details"]),
                        f"{pur_tag}/{ref_tag}: {rep_pur_fail['invalid_arm_e_details']}",
                    )
            e_early_search_sc = copy.deepcopy(e_early_clean_t16)
            e_early_search_sc["toolScratchpad"] = ['Tool [epistemic.search] => {"incidentId":"incident-01"}']
            res_sc_early_search = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[inc_1],
                hypotheses=[hyp_1],
                proofs=[pr_1],
                match_summary=_clean_summary(),
                out_dir=root / "adv12_final_p107_early_search_stream_c",
                arm_d_events=arm_d,
                arm_d_summaries_by_session=d_sums,
                reproduction_records=[e_att_with_s16],
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory={"arm-e-traj-1": [e_early_search_sc, arm_e_clean["turn"]]},
            )
            self.assertEqual(res_sc_early_search["stream_c_reproduction_sft_count"], 0, res_sc_early_search)

            # (b3) [P1-07 ②] Malformed Arm E bucket key (`("", "", "arm-e-sess-1", "tl-arm-e")` missing `@ep`) holding
            # a dict record with valid internal `scope4` + Arm D ID `"rec-s12"` MUST still trigger cross-arm ID overlap!
            rec_s12_arm_e_dup = _make_valid_recovery_event(
                recovery_event_id="rec-s12",
                incident_id="incident-01",
                impasse_sig="fp:incident-01",
                session_id="arm-e-sess-1",
                timeline_id="tl-arm-e",
                step_index=20,
            )
            rep_malf_e_bkt = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=[arm_e_clean],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory=e_turns_ok,
                arm_e_recovery_events_by_id={
                    ("", "", "arm-e-sess-1", "tl-arm-e@ep0"): {"arm-e-rec-s20": arm_e_clean["reproductionProof"]["independentRecoveryEvent"]},
                    ("", "", "arm-e-sess-1", "tl-arm-e"): {"rec-s12": rec_s12_arm_e_dup},
                },
            )
            self.assertEqual(rep_malf_e_bkt["unassisted_reproduced_events"], 0, rep_malf_e_bkt)
            self.assertTrue(
                any("arm_e_trajectory_reuses_arm_d_recovery_id:rec-s12" in str(x) for x in rep_malf_e_bkt["invalid_arm_e_details"]),
                rep_malf_e_bkt["invalid_arm_e_details"],
            )

            # (c) R8 P1-07 Micro-Edge: Unreferenced early Arm E turn with float `stepIndex=16.0` (nested receipt still `16`) -> REJECTED!
            e_early_float_step = _make_turn(
                step_index=16,
                img_path=img,
                session_id="arm-e-sess-1",
                timeline_id="tl-arm-e",
                game_id="GAME_BETA",
                receipt_id="arm-e-disp-s16-float",
            )
            e_early_float_step["stepIndex"] = 16.0
            rep_early_float = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=[arm_e_clean],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory={"arm-e-traj-1": [e_early_float_step, arm_e_clean["turn"]]},
            )
            self.assertEqual(rep_early_float["unassisted_reproduced_events"], 0, rep_early_float)
            self.assertTrue(any("arm_e_trajectory_invalid_step_index:16.0" in str(x) for x in rep_early_float["invalid_arm_e_details"]), rep_early_float)

            # 2b-iii-c) R8 S6-11 Decoupled Full-Table Disjointness: FIRST assert POSITIVE baseline where BOTH Arm D & Arm E carry non-overlapping extra milestone & recovery tables (`detachment_rate == 1.0`),
            # THEN mutate ONLY ONE extra milestone ID (and separately ONLY ONE extra recovery ID) to overlap!
            arm_d_with_tables = copy.deepcopy(arm_d)
            arm_d_with_tables[0]["milestones"] = [
                _make_valid_milestone(milestone_id="ms-arm-d-extra", step_index=12),
                _make_valid_milestone(milestone_id="ms-loc-01-open", step_index=12),
            ]
            arm_d_with_tables[0]["recoveryEvents"] = [
                _make_valid_recovery_event(recovery_event_id="rec-arm-d-extra", step_index=12),
                _make_valid_recovery_event(recovery_event_id="rec-s12", step_index=12),
            ]
            arm_e_extra_ms_clean = _make_valid_milestone(
                milestone_id="ms-arm-e-extra",
                incident_id="incident-01",
                impasse_sig="fp:incident-01",
                session_id="arm-e-sess-1",
                timeline_id="tl-arm-e",
                step_index=20,
            )
            arm_e_extra_rec_clean = _make_valid_recovery_event(
                recovery_event_id="rec-arm-e-extra",
                incident_id="incident-01",
                impasse_sig="fp:incident-01",
                session_id="arm-e-sess-1",
                timeline_id="tl-arm-e",
                step_index=20,
            )
            rep_tables_ok = evaluate_detachment_reproduction(
                arm_d_events=arm_d_with_tables,
                arm_e_attempts=[arm_e_clean],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory=e_turns_ok,
                arm_e_milestones_by_id={
                    "arm-e-ms-s20": arm_e_clean["reproductionProof"]["independentMilestone"],
                    "ms-arm-e-extra": arm_e_extra_ms_clean,
                },
                arm_e_recovery_events_by_id={
                    "arm-e-rec-s20": arm_e_clean["reproductionProof"]["independentRecoveryEvent"],
                    "rec-arm-e-extra": arm_e_extra_rec_clean,
                },
            )
            self.assertAlmostEqual(rep_tables_ok["detachment_rate"], 1.0)

            # Single-variable mutation (i): ONLY rename Arm E's extra milestone ID to overlap Arm D's `"ms-arm-d-extra"`!
            arm_e_extra_ms_overlap = copy.deepcopy(arm_e_extra_ms_clean)
            arm_e_extra_ms_overlap["milestoneId"] = "ms-arm-d-extra"
            rep_unref_ms = evaluate_detachment_reproduction(
                arm_d_events=arm_d_with_tables,
                arm_e_attempts=[arm_e_clean],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory=e_turns_ok,
                arm_e_milestones_by_id={
                    "arm-e-ms-s20": arm_e_clean["reproductionProof"]["independentMilestone"],
                    "ms-arm-d-extra": arm_e_extra_ms_overlap,
                },
                arm_e_recovery_events_by_id={
                    "arm-e-rec-s20": arm_e_clean["reproductionProof"]["independentRecoveryEvent"],
                    "rec-arm-e-extra": arm_e_extra_rec_clean,
                },
            )
            self.assertEqual(rep_unref_ms["unassisted_reproduced_events"], 0, rep_unref_ms)
            self.assertTrue(any("arm_e_trajectory_reuses_arm_d_milestone_id:ms-arm-d-extra" in str(x) for x in rep_unref_ms["invalid_arm_e_details"]), rep_unref_ms)

            # Single-variable mutation (ii): ONLY rename Arm E's extra recovery ID to overlap Arm D's `"rec-arm-d-extra"`!
            arm_e_extra_rec_overlap = copy.deepcopy(arm_e_extra_rec_clean)
            arm_e_extra_rec_overlap["recoveryEventId"] = "rec-arm-d-extra"
            rep_unref_rec = evaluate_detachment_reproduction(
                arm_d_events=arm_d_with_tables,
                arm_e_attempts=[arm_e_clean],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory=e_turns_ok,
                arm_e_milestones_by_id={
                    "arm-e-ms-s20": arm_e_clean["reproductionProof"]["independentMilestone"],
                    "ms-arm-e-extra": arm_e_extra_ms_clean,
                },
                arm_e_recovery_events_by_id={
                    "arm-e-rec-s20": arm_e_clean["reproductionProof"]["independentRecoveryEvent"],
                    "rec-arm-d-extra": arm_e_extra_rec_overlap,
                },
            )
            self.assertEqual(rep_unref_rec["unassisted_reproduced_events"], 0, rep_unref_rec)
            self.assertTrue(any("arm_e_trajectory_reuses_arm_d_recovery_id:rec-arm-d-extra" in str(x) for x in rep_unref_rec["invalid_arm_e_details"]), rep_unref_rec)

            # R17 P1-07 Outer-Key vs Inner-ID Mismatch in Direct Flat & Bucketed Tables (Symmetric Milestone & Recovery):
            # Keeping outer key `"ms-arm-e-extra"` (or `"rec-arm-e-extra"`) unchanged while mutating inner ID to `"ms-arm-d-extra"`
            # (or `"rec-arm-d-extra"`) MUST STILL detect BOTH Arm D/E overlap AND outer-key vs inner-ID mismatch!
            for mode_lbl, ms_miskey_tbl in (
                (
                    "flat_ms_miskey",
                    {
                        "arm-e-ms-s20": arm_e_clean["reproductionProof"]["independentMilestone"],
                        "ms-arm-e-extra": arm_e_extra_ms_overlap,
                    },
                ),
                (
                    "bucket_ms_miskey",
                    {
                        ("", "", "arm-e-sess-1", "tl-arm-e@ep0"): {
                            "arm-e-ms-s20": arm_e_clean["reproductionProof"]["independentMilestone"],
                            "ms-arm-e-extra": arm_e_extra_ms_overlap,
                        }
                    },
                ),
            ):
                rep_mk_ms = evaluate_detachment_reproduction(
                    arm_d_events=arm_d_with_tables,
                    arm_e_attempts=[arm_e_clean],
                    arm_d_summaries_by_session=d_sums,
                    arm_e_summaries_by_trajectory=e_sums,
                    arm_e_turns_by_trajectory=e_turns_ok,
                    arm_e_milestones_by_id=ms_miskey_tbl,
                    arm_e_recovery_events_by_id={
                        "arm-e-rec-s20": arm_e_clean["reproductionProof"]["independentRecoveryEvent"],
                        "rec-arm-e-extra": arm_e_extra_rec_clean,
                    },
                )
                self.assertEqual(rep_mk_ms["unassisted_reproduced_events"], 0, f"{mode_lbl}: {rep_mk_ms}")
                self.assertTrue(
                    any("arm_e_trajectory_reuses_arm_d_milestone_id:ms-arm-d-extra" in str(x) for x in rep_mk_ms["invalid_arm_e_details"]),
                    f"{mode_lbl}: {rep_mk_ms}",
                )
                self.assertTrue(
                    any("arm_e_outcome_table_key_id_mismatch:ms-arm-e-extra!=ms-arm-d-extra" in str(x) for x in rep_mk_ms["invalid_arm_e_details"]),
                    f"{mode_lbl}: {rep_mk_ms}",
                )

            for mode_lbl, rec_miskey_tbl in (
                (
                    "flat_rec_miskey",
                    {
                        "arm-e-rec-s20": arm_e_clean["reproductionProof"]["independentRecoveryEvent"],
                        "rec-arm-e-extra": arm_e_extra_rec_overlap,
                    },
                ),
                (
                    "bucket_rec_miskey",
                    {
                        ("", "", "arm-e-sess-1", "tl-arm-e@ep0"): {
                            "arm-e-rec-s20": arm_e_clean["reproductionProof"]["independentRecoveryEvent"],
                            "rec-arm-e-extra": arm_e_extra_rec_overlap,
                        }
                    },
                ),
            ):
                rep_mk_rec = evaluate_detachment_reproduction(
                    arm_d_events=arm_d_with_tables,
                    arm_e_attempts=[arm_e_clean],
                    arm_d_summaries_by_session=d_sums,
                    arm_e_summaries_by_trajectory=e_sums,
                    arm_e_turns_by_trajectory=e_turns_ok,
                    arm_e_milestones_by_id={
                        "arm-e-ms-s20": arm_e_clean["reproductionProof"]["independentMilestone"],
                        "ms-arm-e-extra": arm_e_extra_ms_clean,
                    },
                    arm_e_recovery_events_by_id=rec_miskey_tbl,
                )
                self.assertEqual(rep_mk_rec["unassisted_reproduced_events"], 0, f"{mode_lbl}: {rep_mk_rec}")
                self.assertTrue(
                    any("arm_e_trajectory_reuses_arm_d_recovery_id:rec-arm-d-extra" in str(x) for x in rep_mk_rec["invalid_arm_e_details"]),
                    f"{mode_lbl}: {rep_mk_rec}",
                )
                self.assertTrue(
                    any("arm_e_outcome_table_key_id_mismatch:rec-arm-e-extra!=rec-arm-d-extra" in str(x) for x in rep_mk_rec["invalid_arm_e_details"]),
                    f"{mode_lbl}: {rep_mk_rec}",
                )

            # 2b-iii-d) R7 P1-07 Micro-Edge: `same_state` requires non-empty authoritative `rep_turn["gameId"] == arm_d["game_id"]`,
            # AND unindexed (`eventId=""`) Arm E matching derives `gameId` strictly from authoritative turn (NOT candidate `attempt["gameId"]`)!
            arm_e_same_ok = _make_valid_arm_e_attempt(
                event_id="incident-01",
                impasse_sig="fp:incident-01",
                img_path=img,
                arm_e_game_id="GAME_ALPHA",
                transfer_scope="same_state",
            )
            rep_same_ok = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=[arm_e_same_ok],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory={"arm-e-traj-1": [arm_e_same_ok["turn"]]},
            )
            self.assertEqual(rep_same_ok["unassisted_reproduced_events"], 1, rep_same_ok)

            arm_e_same_no_gid = copy.deepcopy(arm_e_same_ok)
            arm_e_same_no_gid["turn"]["gameId"] = ""
            rep_same_no_gid = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=[arm_e_same_no_gid],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory={"arm-e-traj-1": [arm_e_same_no_gid["turn"]]},
            )
            self.assertEqual(rep_same_no_gid["unassisted_reproduced_events"], 0, rep_same_no_gid)
            self.assertTrue(any("arm_e_authoritative_turn_missing_game_id" in str(x) for x in rep_same_no_gid["invalid_arm_e_details"]), rep_same_no_gid)

            arm_e_same_wrong_gid = _make_valid_arm_e_attempt(
                event_id="incident-01",
                impasse_sig="fp:incident-01",
                img_path=img,
                arm_e_game_id="GAME_BETA",
                transfer_scope="same_state",
            )
            rep_same_wrong_gid = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=[arm_e_same_wrong_gid],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory={"arm-e-traj-1": [arm_e_same_wrong_gid["turn"]]},
            )
            self.assertEqual(rep_same_wrong_gid["unassisted_reproduced_events"], 0, rep_same_wrong_gid)
            self.assertTrue(any("arm_e_same_state_transfer_game_id_mismatch" in str(x) for x in rep_same_wrong_gid["invalid_arm_e_details"]), rep_same_wrong_gid)

            # Unindexed matching (`eventId=""`): candidate claims `GAME_ALPHA` + `semanticFingerprint="fp:incident-01"`, authoritative turn has `GAME_ALPHA` -> PASS;
            # mutating ONLY authoritative turn `gameId="GAME_BETA"` -> REJECTED with `ambiguous_or_missing_fingerprint_match:0`!
            att_unidx_ok = copy.deepcopy(arm_e_same_ok)
            att_unidx_ok["eventId"] = ""
            att_unidx_ok["semanticFingerprint"] = "fp:incident-01"
            rep_unidx_ok = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=[att_unidx_ok],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory={"arm-e-traj-1": [att_unidx_ok["turn"]]},
            )
            self.assertEqual(rep_unidx_ok["unassisted_reproduced_events"], 1, rep_unidx_ok)

            att_unidx_spoof = copy.deepcopy(att_unidx_ok)
            spoof_turn_beta = copy.deepcopy(att_unidx_ok["turn"])
            spoof_turn_beta["gameId"] = "GAME_BETA"
            att_unidx_spoof["turn"] = spoof_turn_beta
            rep_unidx_spoof = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=[att_unidx_spoof],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory={"arm-e-traj-1": [spoof_turn_beta]},
            )
            self.assertEqual(rep_unidx_spoof["unassisted_reproduced_events"], 0, rep_unidx_spoof)
            self.assertTrue(any("ambiguous_or_missing_fingerprint_match:0" in str(x) for x in rep_unidx_spoof["invalid_arm_e_details"]), rep_unidx_spoof)

            # 2b-iv) R5 P1-07: Arm D event `gameId` conflicting with authoritative turn `gameId` -> ineligible!
            arm_d_bad_gid = copy.deepcopy(arm_d)
            arm_d_bad_gid[0]["gameId"] = "GAME_SPOOFED"
            rep_d_gid = evaluate_detachment_reproduction(
                arm_d_events=arm_d_bad_gid,
                arm_e_attempts=[arm_e_clean],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory=e_turns_ok,
            )
            self.assertEqual(rep_d_gid["eligible_verified_arm_d_events"], 0, rep_d_gid)
            self.assertTrue(any("arm_d_game_id_conflicts_with_authoritative_turn" in str(x) for x in rep_d_gid["ineligible_arm_d_details"]), rep_d_gid)

            # 2c) ONLY reuse Arm D `proofId` (`proof-01`) + R10 P1-03 non-string Arm E `proofId` (`True` / `123`)
            e_pid = copy.deepcopy(arm_e_clean)
            e_pid["reproductionProof"]["proofId"] = "proof-01"
            rep_p = evaluate_detachment_reproduction(arm_d_events=arm_d, arm_e_attempts=[e_pid], arm_d_summaries_by_session=d_sums, arm_e_summaries_by_trajectory=e_sums, arm_e_turns_by_trajectory=e_turns_ok)
            self.assertEqual(rep_p["unassisted_reproduced_events"], 0)
            self.assertTrue(any("arm_e_reuses_arm_d_proof_id" in str(x) for x in rep_p["invalid_arm_e_details"]))

            for bad_ae_pid in (True, 123, "   "):
                e_pid_bad = copy.deepcopy(arm_e_clean)
                e_pid_bad["reproductionProof"]["proofId"] = bad_ae_pid
                rep_p_bad = evaluate_detachment_reproduction(
                    arm_d_events=arm_d,
                    arm_e_attempts=[e_pid_bad],
                    arm_d_summaries_by_session=d_sums,
                    arm_e_summaries_by_trajectory=e_sums,
                    arm_e_turns_by_trajectory=e_turns_ok,
                )
                self.assertEqual(rep_p_bad["unassisted_reproduced_events"], 0, f"proofId={bad_ae_pid!r}: {rep_p_bad}")
                self.assertTrue(
                    any("arm_e_missing_reproduction_proof_id" in str(x) for x in rep_p_bad["invalid_arm_e_details"]),
                    f"proofId={bad_ae_pid!r}: {rep_p_bad}",
                )

            # 2d) ONLY reuse Arm D `milestoneId` (`ms-loc-01-open`)
            e_ms = copy.deepcopy(arm_e_clean)
            e_ms["reproductionProof"]["milestoneId"] = "ms-loc-01-open"
            e_ms["reproductionProof"]["independentMilestone"]["milestoneId"] = "ms-loc-01-open"
            rep_ms = evaluate_detachment_reproduction(arm_d_events=arm_d, arm_e_attempts=[e_ms], arm_d_summaries_by_session=d_sums, arm_e_summaries_by_trajectory=e_sums, arm_e_turns_by_trajectory=e_turns_ok)
            self.assertEqual(rep_ms["unassisted_reproduced_events"], 0)
            self.assertTrue(any("arm_e_reuses_arm_d_milestone_id" in str(x) for x in rep_ms["invalid_arm_e_details"]))

            # 2e) ONLY reuse Arm D `recoveryEventId` (`rec-s12`)
            e_rec = copy.deepcopy(arm_e_clean)
            e_rec["reproductionProof"]["recoveryEventId"] = "rec-s12"
            e_rec["reproductionProof"]["independentRecoveryEvent"]["recoveryEventId"] = "rec-s12"
            rep_rec = evaluate_detachment_reproduction(arm_d_events=arm_d, arm_e_attempts=[e_rec], arm_d_summaries_by_session=d_sums, arm_e_summaries_by_trajectory=e_sums, arm_e_turns_by_trajectory=e_turns_ok)
            self.assertEqual(rep_rec["unassisted_reproduced_events"], 0)
            self.assertTrue(any("arm_e_reuses_arm_d_recovery_event_id" in str(x) for x in rep_rec["invalid_arm_e_details"]))

            # 3) R4 P1-07 + Section 8: Keep `attempt["gameId"]="GAME_BETA"` unchanged, ONLY mutate authoritative turn's `gameId="GAME_ALPHA"` -> REJECTED!
            e_turn_same_game = copy.deepcopy(arm_e_clean["turn"])
            e_turn_same_game["gameId"] = "GAME_ALPHA"
            e_cand_spoof = copy.deepcopy(arm_e_clean)
            e_cand_spoof["turn"] = e_turn_same_game
            # Candidate still claims `GAME_BETA` while authoritative turn is `GAME_ALPHA`!
            rep_sg = evaluate_detachment_reproduction(
                arm_d_events=arm_d,
                arm_e_attempts=[e_cand_spoof],
                arm_d_summaries_by_session=d_sums,
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory={"arm-e-traj-1": [e_turn_same_game]},
            )
            self.assertEqual(rep_sg["unassisted_reproduced_events"], 0)
            self.assertTrue(any("arm_e_game_id_conflicts_with_authoritative_turn" in str(x) for x in rep_sg["invalid_arm_e_details"]))
            self.assertTrue(any("arm_e_cross_game_transfer_missing_distinct_game_id" in str(x) for x in rep_sg["invalid_arm_e_details"]))

            # 4) Stream C respects `reproductionEligible=False` via shared Arm D registry!
            res_inelig_c = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[_make_valid_incident(reproduction_eligible=False)],
                hypotheses=[hyp_1],
                proofs=[pr_1],
                match_summary=_clean_summary(),
                out_dir=root / "adv12_c_inelig",
                reproduction_records=[arm_e_clean],
                arm_e_summaries_by_trajectory=e_sums,
                arm_e_turns_by_trajectory=e_turns_ok,
            )
            self.assertEqual(res_inelig_c["stream_c_reproduction_sft_count"], 0, res_inelig_c)

    def test_adv_13_isolated_dpo_executability_and_conjunctive_logistics_mutations(self) -> None:
        """[P1-08 + P1-09 + Section 8] Isolated per-candidate DPO executability assertions (empty `options`, readonly textbox, unfocused unref `type`, etc.) + conjunctive anchor binding (single-field conflicts!) + intervening defeat AFTER real service completion."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "s12.png"
            _write_png(img)
            rich_elems = [
                {"ref": "e1", "source": "ocr", "role": "button", "name": "机关按钮A", "disabled": False, "zone": "center_stage", "bbox": {"x": 520, "y": 260, "width": 160, "height": 40}},
                {"ref": "e2", "source": "ocr", "role": "button", "name": "机关按钮B", "disabled": False, "zone": "center_stage", "bbox": {"x": 520, "y": 330, "width": 160, "height": 40}},
                {"ref": "e3", "source": "dom", "role": "select", "name": "空选项下拉", "disabled": False, "options": [], "zone": "center_stage", "bbox": {"x": 520, "y": 390, "width": 160, "height": 32}},
                {"ref": "e4", "source": "dom", "role": "textbox", "name": "只读输入框", "disabled": False, "readonly": True, "zone": "center_stage", "bbox": {"x": 520, "y": 440, "width": 160, "height": 32}},
                {"ref": "e5", "source": "dom", "role": "textbox", "name": "可编辑输入框", "disabled": False, "readonly": False, "focused": False, "zone": "center_stage", "bbox": {"x": 520, "y": 490, "width": 160, "height": 32}},
                {"ref": "e6", "source": "dom", "role": "button", "name": "带选项按钮", "disabled": False, "options": ["opt1"], "zone": "center_stage", "bbox": {"x": 520, "y": 540, "width": 160, "height": 32}},
            ]
            t10 = _make_turn(step_index=10, img_path=img, elements=rich_elems)
            t12 = _make_turn(step_index=12, img_path=img, elements=rich_elems, probe_hypothesis_id="hyp-good-1")
            inc = _make_valid_incident()
            h_good = _make_valid_hypothesis()
            pr = _make_valid_proof()

            # [S6-12] Section 6 / P1-08 & P1-09: Run EACH invalid DPO candidate INDIVIDUALLY on decoupled controls (including `select` on button `e6` WITH valid `options=["opt1"]`, Astra R6 T2315!) and assert exact rejection reason!
            single_dpo_cases = (
                ("sel_btn", {"probe_action": {"op": "select", "ref": "e6", "value": "opt1"}}, "dpo_action_not_executable_in_decision_state"),
                ("sel_empty_opts", {"probe_action": {"op": "select", "ref": "e3", "value": "opt1"}}, "dpo_action_not_executable_in_decision_state"),
                ("type_readonly", {"probe_action": {"op": "type", "ref": "e4", "text": "abc"}}, "dpo_action_not_executable_in_decision_state"),
                ("type_unfocused_editable", {"probe_action": {"op": "type", "text": "abc"}}, "dpo_action_not_executable_in_decision_state"),
                ("key_undecl", {"probe_action": {"op": "press_key", "key": "Enter"}}, "dpo_action_not_executable_in_decision_state"),
                ("scroll_zero", {"probe_action": {"op": "scroll", "deltaY": 0}}, "dpo_invalid_or_identical_rejected_action"),
                ("late_created", {"probe_action": {"op": "click", "ref": "e2"}, "createdAtStep": 15}, "dpo_rejected_hypothesis_created_after_decision"),
            )
            for tag, h_kw, exp_reason in single_dpo_cases:
                bad_h = _make_valid_hypothesis(
                    hypothesis_id=f"hb-{tag}",
                    status="falsified",
                    decision_step_index=12,
                    source_evidence_refs=["ext-doc-2"],
                    raw_external_text="备选外部说明提及无效方案EXT_SECRET_DISTRACTOR_88。",
                    **h_kw,
                )
                res_one = export_epistemic_flywheel_streams(
                    turns=[t10, t12],
                    incidents=[inc],
                    hypotheses=[h_good, bad_h],
                    proofs=[pr],
                    match_summary=_clean_summary(),
                    out_dir=root / f"adv13_{tag}",
                )
                self.assertEqual(res_one["stream_b_detached_count"], 1, tag)
                self.assertEqual(res_one["stream_a_dpo_count"], 0, tag)
                self.assertEqual(res_one["stream_b_detached_dpo_count"], 0, tag)
                self.assertTrue(any(d["id"] == f"hb-{tag}" and d["reason"] == exp_reason for d in res_one["rejected_details"]), f"{tag}: {res_one['rejected_details']}")

            # 1b) R5 & Section 6 P1-08: Non-readonly editable `e5` with `focused="false"` (string) MUST NOT be coerced to `True` on Stream B Detached DPO (whereas `focused=True` passes BOTH)!
            h_bad_unref_type = _make_valid_hypothesis(
                hypothesis_id="hb-type-str-focus",
                status="falsified",
                decision_step_index=12,
                probe_action={"op": "type", "text": "abc"},
                source_evidence_refs=["ext-doc-2"],
                raw_external_text="备选外部说明提及无效方案EXT_SECRET_DISTRACTOR_88。",
            )
            elems_str_focus = copy.deepcopy(rich_elems)
            elems_str_focus[4]["focused"] = "false"
            t12_str_focus = _make_turn(step_index=12, img_path=img, elements=elems_str_focus, probe_hypothesis_id="hyp-good-1")
            res_str_focus = export_epistemic_flywheel_streams(
                turns=[t10, t12_str_focus],
                incidents=[inc],
                hypotheses=[h_good, h_bad_unref_type],
                proofs=[pr],
                match_summary=_clean_summary(),
                out_dir=root / "adv13_str_focus",
            )
            self.assertEqual(res_str_focus["stream_a_dpo_count"], 0, res_str_focus)
            self.assertEqual(res_str_focus["stream_b_detached_dpo_count"], 0, res_str_focus)

            elems_true_focus = copy.deepcopy(rich_elems)
            elems_true_focus[4]["focused"] = True
            t12_true_focus = _make_turn(step_index=12, img_path=img, elements=elems_true_focus, probe_hypothesis_id="hyp-good-1")
            res_true_focus = export_epistemic_flywheel_streams(
                turns=[t10, t12_true_focus],
                incidents=[inc],
                hypotheses=[h_good, h_bad_unref_type],
                proofs=[pr],
                match_summary=_clean_summary(),
                out_dir=root / "adv13_true_focus",
            )
            self.assertEqual(res_true_focus["stream_a_dpo_count"], 1, res_true_focus)
            self.assertEqual(res_true_focus["stream_b_detached_dpo_count"], 1, res_true_focus)

            # 1b-ii) R21 P0-C: Detached DPO `pair_ext_quarantine` MUST merge `global_extra_quarantine_texts` AND `extra_quarantine_texts_by_scope4`
            # (chosen side has NO `"abc"` so Stream B SFT stays `1`, while rejected side `type(text="abc")` is caught so Detached DPO drops to `0`)!
            res_p0c_global = export_epistemic_flywheel_streams(
                turns=[t10, t12_true_focus],
                incidents=[inc],
                hypotheses=[h_good, h_bad_unref_type],
                proofs=[pr],
                match_summary=_clean_summary(),
                out_dir=root / "adv13_r21_p0c_global",
                global_extra_quarantine_texts=["abc"],
            )
            self.assertEqual(res_p0c_global["stream_b_detached_count"], 1, res_p0c_global)
            self.assertEqual(res_p0c_global["stream_b_detached_dpo_count"], 0, res_p0c_global)
            self.assertTrue(
                any("abc" in str(d.get("detail")).lower() for d in res_p0c_global["rejected_details"]),
                res_p0c_global["rejected_details"],
            )

            res_p0c_scoped = export_epistemic_flywheel_streams(
                turns=[t10, t12_true_focus],
                incidents=[inc],
                hypotheses=[h_good, h_bad_unref_type],
                proofs=[pr],
                match_summary=_clean_summary(),
                out_dir=root / "adv13_r21_p0c_scoped",
                extra_quarantine_texts_by_scope4={("epistemic_run", "match-01", "m13-sess-1", "tl-main@ep0"): ["abc"]},
            )
            self.assertEqual(res_p0c_scoped["stream_b_detached_count"], 1, res_p0c_scoped)
            self.assertEqual(res_p0c_scoped["stream_b_detached_dpo_count"], 0, res_p0c_scoped)
            self.assertTrue(
                any("abc" in str(d.get("detail")).lower() for d in res_p0c_scoped["rejected_details"]),
                res_p0c_scoped["rejected_details"],
            )

            # Positive control: non-leaking global extra quarantine text keeps DPO = 1 AND passes disk re-audit!
            res_p0c_ok = export_epistemic_flywheel_streams(
                turns=[t10, t12_true_focus],
                incidents=[inc],
                hypotheses=[h_good, h_bad_unref_type],
                proofs=[pr],
                match_summary=_clean_summary(),
                out_dir=root / "adv13_r21_p0c_ok",
                global_extra_quarantine_texts=["ZZ_UNRELATED_CANARY_91"],
            )
            self.assertEqual(res_p0c_ok["stream_b_detached_dpo_count"], 1, res_p0c_ok)
            self.assertTrue(res_p0c_ok["disk_reread_verified"], res_p0c_ok)
            self.assertEqual(res_p0c_ok["detached_reread_leak_fail"], 0, res_p0c_ok)

            # 1c) R8 S6-12 Decoupled Strict-Bool Baseline + Single-Variable Mutation: FIRST verify each exact action (`scroll(ref)`, `drag(fromRef, toRef)`, `click(ref)`) PASSES with valid bool flags,
            # THEN mutate ONLY `disabled=0` / `readonly="false"` and assert `0` + `dpo_action_not_executable_in_decision_state`!
            for tag_nb, mut_idx, mut_k, ok_v, bad_v, cand_act in (
                ("scroll_ref_disabled_int", 1, "disabled", False, 0, {"op": "scroll", "ref": "e2", "deltaY": 120}),
                ("drag_to_disabled_int", 1, "disabled", False, 0, {"op": "drag", "fromRef": "e1", "toRef": "e2"}),
                ("click_readonly_str", 1, "readonly", False, "false", {"op": "click", "ref": "e2"}),
            ):
                hb_nb = _make_valid_hypothesis(
                    hypothesis_id=f"hb-{tag_nb}",
                    status="falsified",
                    decision_step_index=12,
                    probe_action=cand_act,
                    source_evidence_refs=["ext-doc-2"],
                    raw_external_text="备选外部说明提及无效方案EXT_SECRET_DISTRACTOR_88。",
                )
                elems_ok_nb = copy.deepcopy(rich_elems)
                elems_ok_nb[mut_idx][mut_k] = ok_v
                t12_ok_nb = _make_turn(step_index=12, img_path=img, elements=elems_ok_nb, probe_hypothesis_id="hyp-good-1")
                res_ok_nb = export_epistemic_flywheel_streams(
                    turns=[t10, t12_ok_nb],
                    incidents=[inc],
                    hypotheses=[h_good, hb_nb],
                    proofs=[pr],
                    match_summary=_clean_summary(),
                    out_dir=root / f"adv13_{tag_nb}_ok",
                )
                self.assertEqual(res_ok_nb["stream_a_dpo_count"], 1, f"{tag_nb} positive baseline failed: {res_ok_nb}")
                self.assertEqual(res_ok_nb["stream_b_detached_dpo_count"], 1, f"{tag_nb} positive baseline failed: {res_ok_nb}")

                elems_nb = copy.deepcopy(elems_ok_nb)
                elems_nb[mut_idx][mut_k] = bad_v
                t12_nb = _make_turn(step_index=12, img_path=img, elements=elems_nb, probe_hypothesis_id="hyp-good-1")
                res_nb = export_epistemic_flywheel_streams(
                    turns=[t10, t12_nb],
                    incidents=[inc],
                    hypotheses=[h_good, hb_nb],
                    proofs=[pr],
                    match_summary=_clean_summary(),
                    out_dir=root / f"adv13_{tag_nb}",
                )
                self.assertEqual(res_nb["stream_a_dpo_count"], 0, f"{tag_nb}: {res_nb}")
                self.assertEqual(res_nb["stream_b_detached_dpo_count"], 0, f"{tag_nb}: {res_nb}")
                self.assertTrue(
                    any(d["id"] == f"hb-{tag_nb}" and d["reason"] == "dpo_action_not_executable_in_decision_state" for d in res_nb["rejected_details"]),
                    f"{tag_nb}: {res_nb['rejected_details']}",
                )

            # 2) Logistics single-variable mutations from clean 3-step baseline (`[t30, t31, t32]`):
            log_turns, log_base = _make_valid_logistics_turn_and_candidate(img_path=img, step_index=30)
            t30, t31_svc, t32_prog = log_turns
            res_log_ok = export_epistemic_flywheel_streams(
                turns=log_turns,
                incidents=[],
                hypotheses=[],
                proofs=[],
                match_summary=_clean_summary(),
                out_dir=root / "adv13_log_ok",
                logistics_preemption_candidates=[log_base],
            )
            self.assertEqual(res_log_ok["logistics_homeostatic_dpo_count"], 1, res_log_ok)

            # 2a) Candidate missing own `sessionId` (cannot borrow from inline `turn`!) -> REJECTED!
            cand_no_sid = dict(log_base, turn=t30)
            del cand_no_sid["sessionId"]
            res_nsid = export_epistemic_flywheel_streams(
                turns=log_turns, incidents=[], hypotheses=[], proofs=[], match_summary=_clean_summary(),
                out_dir=root / "adv13_log_nsid", logistics_preemption_candidates=[cand_no_sid],
            )
            self.assertEqual(res_nsid["logistics_homeostatic_dpo_count"], 0)

            # 2b) R4 P1-09 + Section 8: Conjunctive anchor binding — ONLY mutate `preemptiveAction`, keeping `actionRef="e1"` -> REJECTED!
            t30_pa_only = copy.deepcopy(t30)
            t30_pa_only["observationBefore"]["logisticsState"]["reachableServiceAnchors"][0]["preemptiveAction"] = {"op": "click", "ref": "e9"}
            res_pa = export_epistemic_flywheel_streams(
                turns=[t30_pa_only, t31_svc, t32_prog], incidents=[], hypotheses=[], proofs=[], match_summary=_clean_summary(),
                out_dir=root / "adv13_log_pa_only", logistics_preemption_candidates=[log_base],
            )
            self.assertEqual(res_pa["logistics_homeostatic_dpo_count"], 0)

            # 2c) Conjunctive anchor binding — ONLY mutate `actionRef="e9"`, keeping `preemptiveAction=e1` -> REJECTED!
            t30_ar_only = copy.deepcopy(t30)
            t30_ar_only["observationBefore"]["logisticsState"]["reachableServiceAnchors"][0]["actionRef"] = "e9"
            res_ar = export_epistemic_flywheel_streams(
                turns=[t30_ar_only, t31_svc, t32_prog], incidents=[], hypotheses=[], proofs=[], match_summary=_clean_summary(),
                out_dir=root / "adv13_log_ar_only", logistics_preemption_candidates=[log_base],
            )
            self.assertEqual(res_ar["logistics_homeostatic_dpo_count"], 0)

            # 2d) Conflicting registry vs turn `serviceAnchor`, registry key != `anchorId`, registry key != `bookmarkId`, AND explicit `preemptiveAction=None` -> ALL REJECTED (`P1-09`)!
            res_ac = export_epistemic_flywheel_streams(
                turns=log_turns, incidents=[], hypotheses=[], proofs=[], match_summary=_clean_summary(),
                out_dir=root / "adv13_log_ac", logistics_preemption_candidates=[log_base],
                service_anchors_by_id={"svc-anchor-loc02": {"anchorId": "svc-anchor-loc02", "verified": False, "reachable": False, "expectedRecoveryDelta": 0.1}},
            )
            self.assertEqual(res_ac["logistics_homeostatic_dpo_count"], 0)

            t30_pa_none = copy.deepcopy(t30)
            t30_pa_none["observationBefore"]["logisticsState"]["reachableServiceAnchors"][0]["preemptiveAction"] = None
            res_pa_none = export_epistemic_flywheel_streams(
                turns=[t30_pa_none, t31_svc, t32_prog], incidents=[], hypotheses=[], proofs=[], match_summary=_clean_summary(),
                out_dir=root / "adv13_log_pa_none", logistics_preemption_candidates=[log_base],
            )
            self.assertEqual(res_pa_none["logistics_homeostatic_dpo_count"], 0)

            bad_reg_anchor = copy.deepcopy(t30["observationBefore"]["logisticsState"]["reachableServiceAnchors"][0])
            bad_reg_anchor["anchorId"] = "svc-anchor-WRONG"
            res_aid_mm = export_epistemic_flywheel_streams(
                turns=log_turns, incidents=[], hypotheses=[], proofs=[], match_summary=_clean_summary(),
                out_dir=root / "adv13_log_aid_mm", logistics_preemption_candidates=[log_base],
                service_anchors_by_id={"svc-anchor-loc02": bad_reg_anchor},
            )
            self.assertEqual(res_aid_mm["logistics_homeostatic_dpo_count"], 0)

            bad_reg_bm = copy.deepcopy(t30["observationBefore"]["logisticsState"]["frontierBookmarks"][0])
            bad_reg_bm["bookmarkId"] = "bm-WRONG"
            res_bid_mm = export_epistemic_flywheel_streams(
                turns=log_turns, incidents=[], hypotheses=[], proofs=[], match_summary=_clean_summary(),
                out_dir=root / "adv13_log_bid_mm", logistics_preemption_candidates=[log_base],
                frontier_bookmarks_by_id={"bm-loc02-frontier": bad_reg_bm},
            )
            self.assertEqual(res_bid_mm["logistics_homeostatic_dpo_count"], 0)

            # 2d-ii) R7 P1-09 Micro-Edges: Blank/whitespace registry keys `" "` carrying valid inner `anchorId` / `bookmarkId` MUST taint inner ID and reject!
            valid_anchor_copy = copy.deepcopy(t30["observationBefore"]["logisticsState"]["reachableServiceAnchors"][0])
            res_blank_ak = export_epistemic_flywheel_streams(
                turns=log_turns, incidents=[], hypotheses=[], proofs=[], match_summary=_clean_summary(),
                out_dir=root / "adv13_log_blank_ak", logistics_preemption_candidates=[log_base],
                service_anchors_by_id={" ": valid_anchor_copy},
            )
            self.assertEqual(res_blank_ak["logistics_homeostatic_dpo_count"], 0, res_blank_ak)
            self.assertTrue(
                any(d["reason"] == "conflicting_or_duplicate_service_anchor" for d in res_blank_ak["rejected_details"]),
                res_blank_ak["rejected_details"],
            )

            valid_bm_copy = copy.deepcopy(t30["observationBefore"]["logisticsState"]["frontierBookmarks"][0])
            res_blank_bk = export_epistemic_flywheel_streams(
                turns=log_turns, incidents=[], hypotheses=[], proofs=[], match_summary=_clean_summary(),
                out_dir=root / "adv13_log_blank_bk", logistics_preemption_candidates=[log_base],
                frontier_bookmarks_by_id={" ": valid_bm_copy},
            )
            self.assertEqual(res_blank_bk["logistics_homeostatic_dpo_count"], 0, res_blank_bk)
            self.assertTrue(
                any(d["reason"] == "conflicting_or_duplicate_frontier_bookmark" for d in res_blank_bk["rejected_details"]),
                res_blank_bk["rejected_details"],
            )

            # 2e) Section 8: Preserve real service completion (`t31_svc`), insert defeat AT STEP 32 between completion and step-33 frontier return -> REJECTED!
            t32_defeat = _make_turn(step_index=32, img_path=img, outcome="recoverable_defeat")
            t33_prog = copy.deepcopy(t32_prog)
            t33_prog["stepIndex"] = 33
            t33_prog["dispatchReceipt"]["stepIndex"] = 33
            t33_prog["dispatchReceiptId"] = "dispatch-s33"
            t33_prog["dispatchReceipt"]["receiptId"] = "dispatch-s33"
            res_def_between = export_epistemic_flywheel_streams(
                turns=[t30, t31_svc, t32_defeat, t33_prog], incidents=[], hypotheses=[], proofs=[], match_summary=_clean_summary(),
                out_dir=root / "adv13_log_def_between", logistics_preemption_candidates=[log_base],
            )
            self.assertEqual(res_def_between["logistics_homeostatic_dpo_count"], 0)

    def test_adv_14_disk_exceptions_incomplete_proof_taint_single_outcome_dup_and_dir_stream_c(self) -> None:
        """[P2-01 + P1-03 + P1-07 + Section 8] Disk re-read catches UTF-8 bad bytes, nested type (`schema_fail>=1`), `RecursionError`, lone surrogate `\\ud800`, `10**400` `OverflowError`, and digest mismatch; incomplete proof `(P1, missing_H)` taints `(P1, H1)`; single-kind inline milestone/recovery dup tainting; and end-to-end `load_and_export_epistemic_run_dir` Stream C!"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "s10.png"
            _write_png(img)
            t10 = _make_turn(step_index=10, img_path=img)
            t12 = _make_turn(step_index=12, img_path=img, probe_hypothesis_id="hyp-good-1")

            out_ok = root / "out_ok"
            res_ok = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[_make_valid_incident()],
                hypotheses=[_make_valid_hypothesis()],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                out_dir=out_ok,
            )
            self.assertEqual(res_ok["status"], "passed")
            a_sft_path = Path(res_ok["stream_a_sft_path"])
            orig_a_rows = [json.loads(ln) for ln in a_sft_path.read_text("utf-8").splitlines() if ln.strip()]

            # 1a) Invalid UTF-8 bytes
            a_sft_path.write_bytes(b"\xff\xfe\xfd\n")
            ver_utf8 = verify_exported_flywheel_dir_on_disk(out_dir=out_ok, stream_specs=[("epistemic_assisted_sft.v1", a_sft_path, orig_a_rows)])
            self.assertEqual(ver_utf8["status"], "disk_integrity_failed")
            self.assertEqual(ver_utf8["total_emitted"], 0)

            # 1b) Section 8: Nested `allowed_capabilities=1` -> independently assert `schema_fail >= 1`!
            bad_nested = copy.deepcopy(orig_a_rows[0])
            bad_nested["sash_meta"]["allowed_capabilities"] = 1
            a_sft_path.write_text(json.dumps(bad_nested, ensure_ascii=False) + "\n", encoding="utf-8")
            ver_nested = verify_exported_flywheel_dir_on_disk(out_dir=out_ok, stream_specs=[("epistemic_assisted_sft.v1", a_sft_path, orig_a_rows)])
            self.assertEqual(ver_nested["status"], "disk_integrity_failed")
            self.assertGreaterEqual(ver_nested["schema_fail"], 1, ver_nested)
            self.assertEqual(ver_nested["total_emitted"], 0)

            # 1c) R4 P2-01: Deeply nested JSON (`RecursionError`) -> clean `disk_integrity_failed`!
            a_sft_path.write_text(("[" * 2500) + ("]" * 2500) + "\n", encoding="utf-8")
            ver_rec = verify_exported_flywheel_dir_on_disk(out_dir=out_ok, stream_specs=[("epistemic_assisted_sft.v1", a_sft_path, orig_a_rows)])
            self.assertEqual(ver_rec["status"], "disk_integrity_failed")
            self.assertEqual(ver_rec["total_emitted"], 0)

            # 1d) R4 P2-01: Valid JSON escape containing lone surrogate `U+D800` (`UnicodeEncodeError`) -> clean `disk_integrity_failed`!
            a_sft_path.write_text('{"sample_id": "\\ud800"}\n', encoding="utf-8")
            ver_sur = verify_exported_flywheel_dir_on_disk(out_dir=out_ok, stream_specs=[("epistemic_assisted_sft.v1", a_sft_path, orig_a_rows)])
            self.assertEqual(ver_sur["status"], "disk_integrity_failed")
            self.assertEqual(ver_sur["total_emitted"], 0)

            # [S6-13] Section 6 / P2-01: Start from a REAL valid Logistics DPO row, mutate ONLY `dpo_meta["margin_continue"]` to `10**400` -> clean `disk_integrity_failed`!
            log_turns, log_cand = _make_valid_logistics_turn_and_candidate(img_path=img, step_index=30)
            out_log_ok = root / "out_log_ok"
            res_log_ok = export_epistemic_flywheel_streams(
                turns=log_turns,
                incidents=[],
                hypotheses=[],
                proofs=[],
                match_summary=_clean_summary(),
                out_dir=out_log_ok,
                logistics_preemption_candidates=[log_cand],
            )
            self.assertEqual(res_log_ok["logistics_homeostatic_dpo_count"], 1, res_log_ok)
            log_dpo_path = Path(res_log_ok["logistics_homeostatic_dpo_path"])
            orig_log_rows = [json.loads(ln) for ln in log_dpo_path.read_text("utf-8").splitlines() if ln.strip()]
            bad_log_row = copy.deepcopy(orig_log_rows[0])
            bad_log_row["dpo_meta"]["margin_continue"] = 10**400
            log_dpo_path.write_text(json.dumps(bad_log_row, ensure_ascii=False) + "\n", encoding="utf-8")
            ver_ovf = verify_exported_flywheel_dir_on_disk(out_dir=out_log_ok, stream_specs=[("logistics_homeostatic_dpo.v1", log_dpo_path, orig_log_rows)])
            self.assertEqual(ver_ovf["status"], "disk_integrity_failed")
            self.assertGreaterEqual(ver_ovf["schema_fail"], 1, ver_ovf)
            self.assertEqual(ver_ovf["total_emitted"], 0)

            # 1f) Structurally valid row with tampered SHA-256 digest -> `digest_mismatch == 1`, `total_emitted == 0`!
            tampered_valid = copy.deepcopy(orig_a_rows[0])
            tampered_valid["sash_meta"]["group_key"] = "m13_assisted:tampered_group"
            a_sft_path.write_text(json.dumps(tampered_valid, ensure_ascii=False) + "\n", encoding="utf-8")
            ver_dig = verify_exported_flywheel_dir_on_disk(out_dir=out_ok, stream_specs=[("epistemic_assisted_sft.v1", a_sft_path, orig_a_rows)])
            self.assertEqual(ver_dig["status"], "disk_integrity_failed")
            self.assertEqual(ver_dig["digest_mismatch"], 1)
            self.assertEqual(ver_dig["total_emitted"], 0)

            # 1g) R8/R9 P2-01 Micro-Edge: Restore clean file on disk FIRST, then pass unknown `expected_schema` -> cleanly returns `disk_integrity_failed` + `schema_fail >= 1` (NEVER uncaught `KeyError`)!
            a_sft_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in orig_a_rows) + "\n", encoding="utf-8")
            ver_unk_schema = verify_exported_flywheel_dir_on_disk(
                out_dir=out_ok,
                stream_specs=[("unknown_stream_schema.v99", a_sft_path, orig_a_rows)],
            )
            self.assertEqual(ver_unk_schema["status"], "disk_integrity_failed", ver_unk_schema)
            self.assertGreaterEqual(ver_unk_schema["schema_fail"], 1, ver_unk_schema)
            self.assertEqual(ver_unk_schema["total_emitted"], 0, ver_unk_schema)

            # 1h) R12 P0-01-E Disk Re-Audit Per-Element Geometry Context:
            # Start from real Stream B detached SFT row (`e1` native `@600,280`, unrelated visible text contains `"731"`),
            # tamper ONLY `e1`'s rendered coordinate on disk (`@600,280 -> @731,280`) -> `detached_reread_leak_fail >= 1`!
            t10_disk_geo = _make_turn(step_index=10, img_path=img, visible_texts=["LOC_01 机关锁门尚未解锁 731", "提示：需要特定前置操作"])
            t12_disk_geo = _make_turn(step_index=12, img_path=img, visible_texts=["LOC_01 机关锁门尚未解锁 731", "提示：需要特定前置操作"], probe_hypothesis_id="hyp-good-1")
            out_b_geo = root / "out_b_geo"
            res_b_geo = export_epistemic_flywheel_streams(
                turns=[t10_disk_geo, t12_disk_geo],
                incidents=[_make_valid_incident(raw_external_texts=["secret code 731"], external_evidence_by_id={"ext-doc-1": "secret code 731"})],
                hypotheses=[_make_valid_hypothesis(raw_external_text="secret code 731")],
                proofs=[_make_valid_proof()],
                match_summary=_clean_summary(),
                out_dir=out_b_geo,
            )
            self.assertEqual(res_b_geo["stream_b_detached_count"], 1, res_b_geo)
            b_sft_path = Path(res_b_geo["stream_b_detached_path"])
            orig_b_rows = [json.loads(ln) for ln in b_sft_path.read_text("utf-8").splitlines() if ln.strip()]
            b_sid = str(orig_b_rows[0]["sample_id"])
            geo_ctx = {
                b_sid: (
                    ["secret code 731"],
                    ["TITLE_ALPHA", "LOC_01 机关锁门尚未解锁 731", "提示：需要特定前置操作", "机关按钮A", "机关按钮B"],
                    _extract_native_element_coords_by_ref(t12_disk_geo, coord_space="pixel"),
                )
            }
            # Untampered row passes disk re-read with 3-tuple geometry context!
            ver_b_geo_ok = verify_exported_flywheel_dir_on_disk(
                out_dir=out_b_geo,
                stream_specs=[("epistemic_detached_sft.v1", b_sft_path, orig_b_rows)],
                detached_audit_context_by_sample_id=geo_ctx,
            )
            self.assertEqual(ver_b_geo_ok["status"], "passed", ver_b_geo_ok)
            # Tamper ONLY `e1`'s coordinate `@600,280 -> @731,280` (even matching `expected_rows` so digest passes and geometry audit MUST catch it!)
            tampered_b_row = copy.deepcopy(orig_b_rows[0])
            self.assertIn("@600,280", tampered_b_row["messages"][1]["content"])
            tampered_b_row["messages"][1]["content"] = tampered_b_row["messages"][1]["content"].replace("@600,280", "@731,280", 1)
            b_sft_path.write_text(json.dumps(tampered_b_row, ensure_ascii=False) + "\n", encoding="utf-8")
            ver_b_geo_bad = verify_exported_flywheel_dir_on_disk(
                out_dir=out_b_geo,
                stream_specs=[("epistemic_detached_sft.v1", b_sft_path, [tampered_b_row])],
                detached_audit_context_by_sample_id=geo_ctx,
            )
            self.assertEqual(ver_b_geo_bad["status"], "disk_integrity_failed", ver_b_geo_bad)
            self.assertGreaterEqual(ver_b_geo_bad["detached_reread_leak_fail"], 1, ver_b_geo_bad)
            self.assertEqual(ver_b_geo_bad["total_emitted"], 0, ver_b_geo_bad)

            # 1i) R18 P0-01-E-1 Digest-Consistent Disk Re-Audit for ALL 4 Unicode Case-Folding Chars (`K`, `İ`, `ı`, `ſ`)
            # on BOTH system (`messages[0]`) AND user (`messages[1]`) surfaces:
            for u_lbl, u_ch in (("u212a", "\u212a"), ("u0130", "\u0130"), ("u0131", "\u0131"), ("u017f", "\u017f")):
                for msg_idx, msg_lbl in ((0, "sys"), (1, "user")):
                    cf_disk_row = copy.deepcopy(orig_b_rows[0])
                    cf_disk_row["messages"][msg_idx]["content"] += f'\nGoal: 点击{u_ch}e1 [ ] "OK" @731,42'
                    b_sft_path.write_text(json.dumps(cf_disk_row, ensure_ascii=False) + "\n", encoding="utf-8")
                    ver_cf_disk = verify_exported_flywheel_dir_on_disk(
                        out_dir=out_b_geo,
                        stream_specs=[("epistemic_detached_sft.v1", b_sft_path, [cf_disk_row])],
                        detached_audit_context_by_sample_id=geo_ctx,
                    )
                    self.assertEqual(ver_cf_disk["status"], "disk_integrity_failed", f"{u_lbl}/{msg_lbl}: {ver_cf_disk}")
                    self.assertGreaterEqual(ver_cf_disk["detached_reread_leak_fail"], 1, f"{u_lbl}/{msg_lbl}: {ver_cf_disk}")
                    self.assertEqual(ver_cf_disk["total_emitted"], 0, f"{u_lbl}/{msg_lbl}: {ver_cf_disk}")

            # 1j) R18 P2-01 Outer JSONL Duplicate Key Rejection on Disk Re-Read:
            # Duplicate `"content"` key on `messages[1]` where leaked first value is shadowed by clean second value
            # (would silently pass plain `json.loads` AND digest parity!) MUST fail closed with `disk_parse_fail >= 1`!
            clean_row_json = json.dumps(orig_b_rows[0], ensure_ascii=False)
            needle_user_role = '"role": "user", "content": '
            self.assertIn(needle_user_role, clean_row_json)
            dup_outer_jsonl = clean_row_json.replace(
                needle_user_role,
                '"role": "user", "content": "Goal: 点击e1 [ ] \\"OK\\" @731,42", "content": ',
                1,
            )
            b_sft_path.write_text(dup_outer_jsonl + "\n", encoding="utf-8")
            ver_dup_outer = verify_exported_flywheel_dir_on_disk(
                out_dir=out_b_geo,
                stream_specs=[("epistemic_detached_sft.v1", b_sft_path, orig_b_rows)],
                detached_audit_context_by_sample_id=geo_ctx,
            )
            self.assertEqual(ver_dup_outer["status"], "disk_integrity_failed", ver_dup_outer)
            self.assertGreaterEqual(ver_dup_outer["disk_parse_fail"], 1, ver_dup_outer)
            self.assertEqual(ver_dup_outer["total_emitted"], 0, ver_dup_outer)

            # 1k) R19 P2-01 Multi-File Disk Re-Audit (`total_emitted == 0` while `reread_valid_rows == 1` when 1 file is clean and 1 file has duplicate `"content"` key!):
            b_geo_a_path = Path(res_b_geo["stream_a_sft_path"])
            orig_b_geo_a_rows = [json.loads(ln) for ln in b_geo_a_path.read_text("utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(orig_b_geo_a_rows), 1)
            ver_multi_fail = verify_exported_flywheel_dir_on_disk(
                out_dir=out_b_geo,
                stream_specs=[
                    ("epistemic_assisted_sft.v1", b_geo_a_path, orig_b_geo_a_rows),
                    ("epistemic_detached_sft.v1", b_sft_path, orig_b_rows),
                ],
                detached_audit_context_by_sample_id=geo_ctx,
            )
            self.assertEqual(ver_multi_fail["status"], "disk_integrity_failed", ver_multi_fail)
            self.assertEqual(ver_multi_fail["disk_parse_fail"], 1, ver_multi_fail)
            self.assertEqual(ver_multi_fail["reread_valid_rows"], 1, ver_multi_fail)
            self.assertEqual(ver_multi_fail["total_emitted"], 0, ver_multi_fail)

            # Restore clean file on disk after R18/R19 disk checks
            b_sft_path.write_text(clean_row_json + "\n", encoding="utf-8")

            # 1i) R13 P0-01-E + P2-01 Strict 3-Tuple Disk Re-Audit Context Validation (ZERO `IndexError` & ZERO 2-Tuple Plain-Text Fallback!):
            # Even on the tampered `@731,280` row (with `"731"` in native visible text!), 0-/1-/2-tuples & invalid geometry maps MUST fail closed cleanly!
            for tag_bad_ctx, bad_ctx_entry in (
                ("empty_0tuple", ()),
                ("short_1tuple", (["secret code 731"],)),
                ("legacy_2tuple", (["secret code 731"], ["TITLE_ALPHA", "LOC_01 机关锁门尚未解锁 731"])),
                ("none_geo_map", (["secret code 731"], ["TITLE_ALPHA", "LOC_01 机关锁门尚未解锁 731"], None)),
                ("non_dict_geo_map", (["secret code 731"], ["TITLE_ALPHA", "LOC_01 机关锁门尚未解锁 731"], "bad_geo")),
            ):
                ver_bad_ctx = verify_exported_flywheel_dir_on_disk(
                    out_dir=out_b_geo,
                    stream_specs=[("epistemic_detached_sft.v1", b_sft_path, [tampered_b_row])],
                    detached_audit_context_by_sample_id={b_sid: bad_ctx_entry},
                )
                self.assertEqual(ver_bad_ctx["status"], "disk_integrity_failed", f"{tag_bad_ctx}: {ver_bad_ctx}")
                self.assertGreaterEqual(ver_bad_ctx["detached_reread_leak_fail"], 1, f"{tag_bad_ctx}: {ver_bad_ctx}")
                self.assertEqual(ver_bad_ctx["total_emitted"], 0, f"{tag_bad_ctx}: {ver_bad_ctx}")

            # 1j) R14 P0-01-E Disk Re-Audit Section-Reset / Abnormal-Header / Premature-Switch Tampering:
            # Even with valid 3-tuple `geo_ctx` AND `"731"` in native visible text, tampering disk prompt to inject `changed=true`,
            # abnormal header, or `Working Memory:` before forged `@731,280` MUST fail disk re-audit (`detached_reread_leak_fail >= 1`)!
            hdr_orig = "Interactive Elements (2 enabled, 0 disabled):"
            self.assertIn(hdr_orig, orig_b_rows[0]["messages"][1]["content"])
            for tag_dsec, repl_hdr in (
                ("disk_changed_reset", hdr_orig + "\nchanged=true"),
                ("disk_abnormal_hdr", "Interactive Elements (BAD HEADER):"),
                ("disk_premature_wm", hdr_orig + "\nWorking Memory:"),
            ):
                tamp_sec_row = copy.deepcopy(orig_b_rows[0])
                tamp_sec_row["messages"][1]["content"] = (
                    tamp_sec_row["messages"][1]["content"]
                    .replace(hdr_orig, repl_hdr, 1)
                    .replace("@600,280", "@731,280", 1)
                )
                b_sft_path.write_text(json.dumps(tamp_sec_row, ensure_ascii=False) + "\n", encoding="utf-8")
                ver_dsec = verify_exported_flywheel_dir_on_disk(
                    out_dir=out_b_geo,
                    stream_specs=[("epistemic_detached_sft.v1", b_sft_path, [tamp_sec_row])],
                    detached_audit_context_by_sample_id=geo_ctx,
                )
                self.assertEqual(ver_dsec["status"], "disk_integrity_failed", f"{tag_dsec}: {ver_dsec}")
                self.assertGreaterEqual(ver_dsec["detached_reread_leak_fail"], 1, f"{tag_dsec}: {ver_dsec}")
                self.assertEqual(ver_dsec["total_emitted"], 0, f"{tag_dsec}: {ver_dsec}")

            # 1k) R15 P0-01-E Disk Re-Audit Smuggled Empty-Role Element Line Outside `elements` (`Working Memory:\ne1 [] "OK" @731,280`):
            # Even with valid 3-tuple `geo_ctx` AND `"731"` in native visible text, smuggling `e1 [] "OK" @731,280` into `Working Memory:`
            # MUST fail disk re-audit (`detached_reread_leak_fail >= 1`)!
            tamp_wm_empty_role = copy.deepcopy(orig_b_rows[0])
            tamp_wm_empty_role["messages"][1]["content"] = (
                tamp_wm_empty_role["messages"][1]["content"] + '\nWorking Memory:\ne1 [] "OK" @731,280'
            )
            b_sft_path.write_text(json.dumps(tamp_wm_empty_role, ensure_ascii=False) + "\n", encoding="utf-8")
            ver_wm_empty = verify_exported_flywheel_dir_on_disk(
                out_dir=out_b_geo,
                stream_specs=[("epistemic_detached_sft.v1", b_sft_path, [tamp_wm_empty_role])],
                detached_audit_context_by_sample_id=geo_ctx,
            )
            self.assertEqual(ver_wm_empty["status"], "disk_integrity_failed", ver_wm_empty)
            self.assertEqual(ver_wm_empty["digest_mismatch"], 0, ver_wm_empty)
            self.assertGreaterEqual(ver_wm_empty["detached_reread_leak_fail"], 1, ver_wm_empty)
            self.assertEqual(ver_wm_empty["total_emitted"], 0, ver_wm_empty)

            # 1l) R16 P0-01-E Digest-Consistent Disk Re-Audit for Fixed Prefixes (`Goal:`, `Advisory Progress Feedback:`, `Available Hardware Keys:`),
            # Whitespace-Only `[ ]` Role, & System-Message Smuggling (all with `digest_mismatch == 0` so failure is strictly `detached_reread_leak_fail >= 1`!):
            for tag_r16_disk, msg_idx_disk, mut_fn in (
                ("disk_goal_pfx", 1, lambda s: s + '\nWorking Memory:\nGoal: e1 [] "OK" @731,280'),
                ("disk_adv_pfx", 1, lambda s: s + '\nAdvisory Progress Feedback: e1 [] "OK" @731,280'),
                ("disk_keys_pfx", 1, lambda s: s + '\nAvailable Hardware Keys: e1 [] "OK" @731,280'),
                ("disk_ws_role", 1, lambda s: s.replace('e1 [button]', 'e1 [ ]', 1)),
                ("disk_sys_smug", 0, lambda s: s + '\nGoal: e1 [] "OK" @731,280'),
                ("disk_user_cjk_adj", 1, lambda s: s + '\nGoal: 点击e1 [ ] "OK" @731,280'),
                ("disk_sys_cjk_adj", 0, lambda s: s + '\nGoal: 点击e1 [ ] "OK" @731,280'),
            ):
                tamp_r16_row = copy.deepcopy(orig_b_rows[0])
                tamp_r16_row["messages"][msg_idx_disk]["content"] = mut_fn(tamp_r16_row["messages"][msg_idx_disk]["content"])
                b_sft_path.write_text(json.dumps(tamp_r16_row, ensure_ascii=False) + "\n", encoding="utf-8")
                ver_r16_d = verify_exported_flywheel_dir_on_disk(
                    out_dir=out_b_geo,
                    stream_specs=[("epistemic_detached_sft.v1", b_sft_path, [tamp_r16_row])],
                    detached_audit_context_by_sample_id=geo_ctx,
                )
                self.assertEqual(ver_r16_d["status"], "disk_integrity_failed", f"{tag_r16_disk}: {ver_r16_d}")
                self.assertEqual(ver_r16_d["digest_mismatch"], 0, f"{tag_r16_disk}: {ver_r16_d}")
                self.assertGreaterEqual(ver_r16_d["detached_reread_leak_fail"], 1, f"{tag_r16_disk}: {ver_r16_d}")
                self.assertEqual(ver_r16_d["total_emitted"], 0, f"{tag_r16_disk}: {ver_r16_d}")

            # [S6-14] Section 6 / P1-03 Split Single-Variable Isolation (Astra R6 T2564-2573 & T2586-2594):
            # 2a) Outcome-decoupled `(P1, "")` and `("", H1)` (NO shared milestone/recovery IDs!) MUST hit exact `duplicate_proof_id_keys` / `duplicate_proof_hypothesis_keys`!
            pr_p1_h1 = _make_valid_proof(proof_id="P1", hypothesis_id="hyp-good-1")
            pr_p1_noh = _make_valid_proof(
                proof_id="P1",
                hypothesis_id="",
                include_inline_records=False,
                verifiedMilestoneId="",
                recoveryEventId="",
            )
            res_inc_pt = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[_make_valid_incident()],
                hypotheses=[_make_valid_hypothesis(hypothesis_id="hyp-good-1")],
                proofs=[pr_p1_h1, pr_p1_noh],
                match_summary=_clean_summary(),
                out_dir=root / "adv14_p1_noh",
            )
            self.assertEqual(res_inc_pt["stream_b_detached_count"], 0, res_inc_pt)
            self.assertEqual(res_inc_pt["stats"].get("index_rejected:duplicate_proof_id_keys"), 1, res_inc_pt["stats"])
            self.assertEqual(res_inc_pt["stats"].get("index_rejected:duplicate_milestone_keys", 0), 0, res_inc_pt["stats"])
            self.assertEqual(res_inc_pt["stats"].get("index_rejected:duplicate_recovery_event_keys", 0), 0, res_inc_pt["stats"])

            pr_nop_h1 = _make_valid_proof(
                proof_id="",
                hypothesis_id="hyp-good-1",
                include_inline_records=False,
                verifiedMilestoneId="",
                recoveryEventId="",
            )
            res_inc_nop = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[_make_valid_incident()],
                hypotheses=[_make_valid_hypothesis(hypothesis_id="hyp-good-1")],
                proofs=[pr_p1_h1, pr_nop_h1],
                match_summary=_clean_summary(),
                out_dir=root / "adv14_nop_h1",
            )
            self.assertEqual(res_inc_nop["stream_b_detached_count"], 0, res_inc_nop)
            self.assertEqual(res_inc_nop["stats"].get("index_rejected:duplicate_proof_hypothesis_keys"), 1, res_inc_nop["stats"])
            self.assertEqual(res_inc_nop["stats"].get("index_rejected:duplicate_milestone_keys", 0), 0, res_inc_nop["stats"])
            self.assertEqual(res_inc_nop["stats"].get("index_rejected:duplicate_recovery_event_keys", 0), 0, res_inc_nop["stats"])

            # 2b) R8 S6-14 Decoupled Arm D P-only dup vs H-only dup: give event 2 its OWN valid probe turn (`t13_other` bound to `hyp-other-2`),
            # verify independent positive baseline `eligible == 2`, THEN mutate ONLY `proofId` (and separately ONLY `hypothesisId`)!
            t13_other = _make_turn(step_index=13, img_path=img, probe_hypothesis_id="hyp-other-2")
            ev_base_a = {
                "eventId": "ev-a",
                "gameId": "GAME_ALPHA",
                "reproductionEligible": True,
                "matchSummary": _clean_summary(),
                "incident": _make_valid_incident(incident_id="inc-a"),
                "hypothesis": _make_valid_hypothesis(hypothesis_id="hyp-good-1", incident_id="inc-a"),
                "proof": _make_valid_proof(
                    proof_id="P-A",
                    hypothesis_id="hyp-good-1",
                    incident_id="inc-a",
                    verifiedMilestoneId="ms-a",
                    recoveryEventId="rec-a",
                    include_inline_records=False,
                    verifiedMilestone=_make_valid_milestone(milestone_id="ms-a", incident_id="inc-a", impasse_sig="fp:inc-a"),
                    recoveryEvent=_make_valid_recovery_event(recovery_event_id="rec-a", incident_id="inc-a", impasse_sig="fp:inc-a"),
                ),
                "turn": t12,
                "turns": [t10, t12],
            }
            ev_base_b = {
                "eventId": "ev-b",
                "gameId": "GAME_ALPHA",
                "reproductionEligible": True,
                "matchSummary": _clean_summary(),
                "incident": _make_valid_incident(incident_id="inc-b"),
                "hypothesis": _make_valid_hypothesis(
                    hypothesis_id="hyp-other-2",
                    incident_id="inc-b",
                    probe_step_index=13,
                    decision_step_index=13,
                ),
                "proof": _make_valid_proof(
                    proof_id="P-B-DISTINCT",
                    hypothesis_id="hyp-other-2",
                    incident_id="inc-b",
                    step_index=13,
                    verifiedMilestoneId="ms-b",
                    recoveryEventId="rec-b",
                    include_inline_records=False,
                    verifiedMilestone=_make_valid_milestone(milestone_id="ms-b", incident_id="inc-b", impasse_sig="fp:inc-b", step_index=13),
                    recoveryEvent=_make_valid_recovery_event(recovery_event_id="rec-b", incident_id="inc-b", impasse_sig="fp:inc-b", step_index=13),
                ),
                "turn": t13_other,
                "turns": [t10, t13_other],
            }
            rep_both_ok = evaluate_detachment_reproduction(
                arm_d_events=[ev_base_a, ev_base_b],
                arm_e_attempts=[],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
            )
            self.assertEqual(rep_both_ok["eligible_verified_arm_d_events"], 2, rep_both_ok)

            # Single-variable P-only collision: ONLY change `ev_base_b["proof"]["proofId"]` -> `"P-A"`!
            ev_dup_p_only = copy.deepcopy(ev_base_b)
            ev_dup_p_only["proof"]["proofId"] = "P-A"
            rep_dup_p = evaluate_detachment_reproduction(
                arm_d_events=[ev_base_a, ev_dup_p_only],
                arm_e_attempts=[],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
            )
            self.assertEqual(rep_dup_p["eligible_verified_arm_d_events"], 0, rep_dup_p)
            self.assertTrue(any("duplicate_arm_d_proof_id" in str(x) for x in rep_dup_p["ineligible_arm_d_details"]), rep_dup_p)
            self.assertFalse(any("duplicate_arm_d_hypothesis_id" in str(x) for x in rep_dup_p["ineligible_arm_d_details"]), rep_dup_p)

            # Single-variable H-only collision: ONLY align `ev_base_b` to `hyp-good-1` (distinct `P-B-DISTINCT`, distinct `ms-b`/`rec-b`)!
            t13_same_h = _make_turn(step_index=13, img_path=img, probe_hypothesis_id="hyp-good-1")
            ev_dup_h_only = copy.deepcopy(ev_base_b)
            ev_dup_h_only["hypothesis"]["hypothesisId"] = "hyp-good-1"
            ev_dup_h_only["proof"]["hypothesisId"] = "hyp-good-1"
            ev_dup_h_only["turn"] = t13_same_h
            ev_dup_h_only["turns"] = [t10, t13_same_h]
            rep_dup_h = evaluate_detachment_reproduction(
                arm_d_events=[ev_base_a, ev_dup_h_only],
                arm_e_attempts=[],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
            )
            self.assertEqual(rep_dup_h["eligible_verified_arm_d_events"], 0, rep_dup_h)
            self.assertTrue(any("duplicate_arm_d_hypothesis_id" in str(x) for x in rep_dup_h["ineligible_arm_d_details"]), rep_dup_h)
            self.assertFalse(any("duplicate_arm_d_proof_id" in str(x) for x in rep_dup_h["ineligible_arm_d_details"]), rep_dup_h)

            # 2c) R8 S6-14 & P1-03 Outer-Taint Inheritance: FIRST prove positive baseline `stream_c_reproduction_sft_count == 1` with valid `arm_d_summaries_by_session`,
            # THEN independently add (i) outer `(P1, "")`, (ii) outer `("", H1)`, (iii) duplicate outer `hypotheses=[h1, h1]`, and (iv) cross-mapped outer `(P1, hyp-other)` -> `1 -> 0`!
            repro_p1 = _make_valid_arm_e_attempt(event_id="incident-01", impasse_sig="fp:incident-01", img_path=img)
            h_good_p1 = _make_valid_hypothesis(hypothesis_id="hyp-good-1")
            explicit_arm_d_p1 = [
                {
                    "eventId": "incident-01",
                    "gameId": "GAME_ALPHA",
                    "reproductionEligible": True,
                    "matchSummary": _clean_summary(),
                    "incident": _make_valid_incident(),
                    "hypothesis": h_good_p1,
                    "proof": pr_p1_h1,
                    "turn": t12,
                    "turns": [t10, t12],
                }
            ]
            auth_d_sums_p1 = {("epistemic_run", "match-01", "m13-sess-1"): _clean_summary()}
            res_outer_base_ok = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[_make_valid_incident()],
                hypotheses=[h_good_p1],
                proofs=[pr_p1_h1],
                match_summary=_clean_summary(),
                out_dir=root / "adv14_outer_base_ok",
                arm_d_events=explicit_arm_d_p1,
                arm_d_summaries_by_session=auth_d_sums_p1,
                reproduction_records=[repro_p1],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_p1["turn"]]},
            )
            self.assertEqual(res_outer_base_ok["stream_c_reproduction_sft_count"], 1, res_outer_base_ok)

            # (R24 P0-A-a) Forward unexpanded `inline_partial_taints` from outer `proofs` into explicit `arm_d_events`
            # even when `P1` exists ONLY in `arm_d_events` (outer `proofs` & `turns` contain ZERO `tl-main` scopes!):
            # Outer `P-other` declares `timelineId: "tl-main", timelineEpoch: None` -> MUST taint explicit Arm D `P1` (`1 -> 0`)!
            t10_other_only = _make_turn(step_index=10, img_path=img, session_id="m13-sess-1", timeline_id="tl-other", receipt_id="disp-other-only")
            for p0a_tag, outer_partial_prf, exp_p0a_reason in (
                (
                    "ms_partial_only_arm_d",
                    {
                        "proofId": "P-other",
                        "hypothesisId": "H-other",
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-other",
                        "timelineEpoch": 0,
                        "verifiedMilestone": {
                            "milestoneId": "ms-loc-01-open",
                            "timelineId": "tl-main",
                            "timelineEpoch": None,
                        },
                    },
                    "duplicate_tainted_milestone_id:ms-loc-01-open",
                ),
                (
                    "rec_partial_only_arm_d",
                    {
                        "proofId": "P-other-rec",
                        "hypothesisId": "H-other-rec",
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-other",
                        "timelineEpoch": 0,
                        "verifiedRecovery": {
                            "recoveryEventId": "rec-s12",
                            "timelineId": "tl-main",
                            "timelineEpoch": None,
                        },
                    },
                    "duplicate_tainted_recovery_event_id:rec-s12",
                ),
            ):
                res_outer_partial_armd = export_epistemic_flywheel_streams(
                    turns=[t10_other_only],
                    incidents=[],
                    hypotheses=[],
                    proofs=[outer_partial_prf],
                    match_summary=_clean_summary(),
                    out_dir=root / f"adv14_r24_{p0a_tag}",
                    arm_d_events=explicit_arm_d_p1,
                    arm_d_summaries_by_session=auth_d_sums_p1,
                    reproduction_records=[repro_p1],
                    arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                    arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_p1["turn"]]},
                )
                self.assertEqual(res_outer_partial_armd["stream_c_reproduction_sft_count"], 0, f"{p0a_tag}: {res_outer_partial_armd}")
                self.assertTrue(
                    any(
                        d["reason"] == "unbound_to_eligible_arm_d_registry"
                        and exp_p0a_reason in str((d.get("detail") or {}).get("arm_d_ineligible_reasons"))
                        for d in res_outer_partial_armd["rejected_details"]
                    ),
                    f"{p0a_tag}: {res_outer_partial_armd['rejected_details']}",
                )

            # (R25 P0-A-2) Outer partial taint naming Arm E's `"arm-e-rec-s20"` / `"arm-e-ms-s20"` (NOT in `arm_d_events`'s
            # existing `idx_map`!) on Arm-D-only trajectory `tl-main` MUST expand into BOTH `eff_tainted_*_cks` AND
            # `raw_all_arm_d_*_cks`, banning Arm E reuse (`1 -> 0`) while keeping Arm D `P1` eligible!
            for a2_tag, outer_a2_prf, exp_a2_err in (
                (
                    "a2_ban_arm_e_rec_s20",
                    {
                        "proofId": "P-other-a2r",
                        "hypothesisId": "H-other-a2r",
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-other",
                        "timelineEpoch": 0,
                        "verifiedRecovery": {
                            "recoveryEventId": "arm-e-rec-s20",
                            "timelineId": "tl-main",
                            "timelineEpoch": None,
                        },
                    },
                    "arm_e_reuses_arm_d_recovery_event_id",
                ),
                (
                    "a2_ban_arm_e_ms_s20",
                    {
                        "proofId": "P-other-a2m",
                        "hypothesisId": "H-other-a2m",
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-other",
                        "timelineEpoch": 0,
                        "verifiedMilestone": {
                            "milestoneId": "arm-e-ms-s20",
                            "timelineId": "tl-main",
                            "timelineEpoch": None,
                        },
                    },
                    "arm_e_reuses_arm_d_milestone_id",
                ),
            ):
                res_a2_ban = export_epistemic_flywheel_streams(
                    turns=[t10_other_only],
                    incidents=[],
                    hypotheses=[],
                    proofs=[outer_a2_prf],
                    match_summary=_clean_summary(),
                    out_dir=root / f"adv14_r25_{a2_tag}",
                    arm_d_events=explicit_arm_d_p1,
                    arm_d_summaries_by_session=auth_d_sums_p1,
                    reproduction_records=[repro_p1],
                    arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                    arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_p1["turn"]]},
                )
                self.assertEqual(res_a2_ban["stream_c_reproduction_sft_count"], 0, f"{a2_tag}: {res_a2_ban}")
                self.assertTrue(
                    any(
                        d["reason"] == "arm_e_independent_verification_failed"
                        and exp_a2_err in str(d.get("detail"))
                        for d in res_a2_ban["rejected_details"]
                    ),
                    f"{a2_tag}: {res_a2_ban['rejected_details']}",
                )

            # (R25 P0-A-3) Parent + child BOTH omit `timelineEpoch` with dual-ID conflict (`recoveryEventId="rec-other"`,
            # `eventId="rec-s12"`) -> MUST STILL emit partial taint pattern for BOTH IDs and reject `tl-main@ep0` (`1 -> 0`)!
            outer_a3_both_no_ep = {
                "proofId": "P-other-a3",
                "hypothesisId": "H-other-a3",
                "sessionId": "m13-sess-1",
                "timelineId": "tl-main",
                "verifiedRecovery": {
                    "recoveryEventId": "rec-other",
                    "eventId": "rec-s12",
                },
            }
            res_a3_no_ep = export_epistemic_flywheel_streams(
                turns=[t10_other_only],
                incidents=[],
                hypotheses=[],
                proofs=[outer_a3_both_no_ep],
                match_summary=_clean_summary(),
                out_dir=root / "adv14_r25_a3_both_no_ep",
                arm_d_events=explicit_arm_d_p1,
                arm_d_summaries_by_session=auth_d_sums_p1,
                reproduction_records=[repro_p1],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_p1["turn"]]},
            )
            self.assertEqual(res_a3_no_ep["stream_c_reproduction_sft_count"], 0, res_a3_no_ep)
            self.assertTrue(
                any(
                    d["reason"] == "unbound_to_eligible_arm_d_registry"
                    and "duplicate_tainted_recovery_event_id:rec-s12" in str((d.get("detail") or {}).get("arm_d_ineligible_reasons"))
                    for d in res_a3_no_ep["rejected_details"]
                ),
                res_a3_no_ep["rejected_details"],
            )

            # (R26 P0-A-2 outer table + P0-A-3 bidirectional parent+child incomplete-scope conflict):
            # 1) Outer `recovery_events` table record omitting `timelineEpoch` with dual IDs bans `"arm-e-rec-s20"` on `tl-main` (`1 -> 0`)
            #    while `tl-OTHER` stays isolated (`1 -> 1`)!
            res_r26_a2_outer_hit = export_epistemic_flywheel_streams(
                turns=[t10_other_only],
                incidents=[],
                hypotheses=[],
                proofs=[],
                recovery_events=[
                    _make_valid_recovery_event(
                        recovery_event_id="rec-s12",
                        incident_id="incident-01",
                        impasse_sig="fp:incident-01",
                        session_id="m13-sess-1",
                        timeline_id="tl-main",
                        step_index=12,
                    ),
                    {
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-main",
                        "recoveryEventId": "rec-other",
                        "eventId": "arm-e-rec-s20",
                    },
                ],
                match_summary=_clean_summary(),
                out_dir=root / "adv14_r26_a2_outer_tbl_hit",
                arm_d_events=explicit_arm_d_p1,
                arm_d_summaries_by_session=auth_d_sums_p1,
                reproduction_records=[repro_p1],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_p1["turn"]]},
            )
            self.assertEqual(res_r26_a2_outer_hit["stream_c_reproduction_sft_count"], 0, res_r26_a2_outer_hit)
            self.assertTrue(
                any(
                    d["reason"] == "arm_e_independent_verification_failed"
                    and "arm_e_reuses_arm_d_recovery_event_id" in str(d.get("detail"))
                    for d in res_r26_a2_outer_hit["rejected_details"]
                ),
                res_r26_a2_outer_hit["rejected_details"],
            )
            res_r26_a2_outer_iso = export_epistemic_flywheel_streams(
                turns=[t10_other_only],
                incidents=[],
                hypotheses=[],
                proofs=[],
                recovery_events=[
                    _make_valid_recovery_event(
                        recovery_event_id="rec-s12",
                        incident_id="incident-01",
                        impasse_sig="fp:incident-01",
                        session_id="m13-sess-1",
                        timeline_id="tl-main",
                        step_index=12,
                    ),
                    {
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-OTHER",
                        "recoveryEventId": "rec-other",
                        "eventId": "arm-e-rec-s20",
                    },
                ],
                match_summary=_clean_summary(),
                out_dir=root / "adv14_r26_a2_outer_tbl_iso",
                arm_d_events=explicit_arm_d_p1,
                arm_d_summaries_by_session=auth_d_sums_p1,
                reproduction_records=[repro_p1],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_p1["turn"]]},
            )
            self.assertEqual(res_r26_a2_outer_iso["stream_c_reproduction_sft_count"], 1, res_r26_a2_outer_iso)

            # 2) (R26 P0-A-3) Parent AND child BOTH omit `timelineEpoch` and conflict on `timelineId` (`tl-main` vs `tl-other`)
            #    OR `sessionId` (`m13-sess-1` vs `m13-sess-2`) -> MUST emit BOTH parent-side AND child-side partial patterns!
            #    Verify parent-side `tl-main` tainted (`0`), child-side `tl-main` (when swapped) tainted (`0`),
            #    AND unrelated 3rd timeline (`tl-other` vs `tl-third` -> `tl-main` untouched) survives (`1`)!
            for a3_tag, outer_a3_conf_prf, exp_stream_c in (
                (
                    "parent_tl_main_child_tl_other",
                    {
                        "proofId": "P-other-a3-tl1",
                        "hypothesisId": "H-other-a3-tl1",
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-main",
                        "verifiedRecovery": {
                            "timelineId": "tl-other",
                            "recoveryEventId": "rec-other",
                            "eventId": "rec-s12",
                        },
                    },
                    0,
                ),
                (
                    "parent_tl_other_child_tl_main",
                    {
                        "proofId": "P-other-a3-tl2",
                        "hypothesisId": "H-other-a3-tl2",
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-other",
                        "verifiedRecovery": {
                            "timelineId": "tl-main",
                            "recoveryEventId": "rec-other",
                            "eventId": "rec-s12",
                        },
                    },
                    0,
                ),
                (
                    "parent_sess1_child_sess2",
                    {
                        "proofId": "P-other-a3-s1",
                        "hypothesisId": "H-other-a3-s1",
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-main",
                        "verifiedRecovery": {
                            "sessionId": "m13-sess-2",
                            "recoveryEventId": "rec-other",
                            "eventId": "rec-s12",
                        },
                    },
                    0,
                ),
                (
                    "parent_sess2_child_sess1",
                    {
                        "proofId": "P-other-a3-s2",
                        "hypothesisId": "H-other-a3-s2",
                        "sessionId": "m13-sess-2",
                        "timelineId": "tl-main",
                        "verifiedRecovery": {
                            "sessionId": "m13-sess-1",
                            "recoveryEventId": "rec-other",
                            "eventId": "rec-s12",
                        },
                    },
                    0,
                ),
                (
                    "malformed_non_dict_inline_alias_omits_ep",
                    {
                        "proofId": "P-other-r27-malf-alias",
                        "hypothesisId": "H-other-r27-malf-alias",
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-main",
                        "recoveryEventId": "rec-s12",
                        "recoveryEvent": "not_a_dict",
                    },
                    0,
                ),
                (
                    "unrelated_tl_other_vs_tl_third_spares_tl_main",
                    {
                        "proofId": "P-other-a3-iso",
                        "hypothesisId": "H-other-a3-iso",
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-other",
                        "verifiedRecovery": {
                            "timelineId": "tl-third",
                            "recoveryEventId": "rec-other",
                            "eventId": "rec-s12",
                        },
                    },
                    1,
                ),
            ):
                res_r26_a3 = export_epistemic_flywheel_streams(
                    turns=[t10_other_only],
                    incidents=[],
                    hypotheses=[],
                    proofs=[outer_a3_conf_prf],
                    match_summary=_clean_summary(),
                    out_dir=root / f"adv14_r26_a3_{a3_tag}",
                    arm_d_events=explicit_arm_d_p1,
                    arm_d_summaries_by_session=auth_d_sums_p1,
                    reproduction_records=[repro_p1],
                    arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                    arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_p1["turn"]]},
                )
                self.assertEqual(res_r26_a3["stream_c_reproduction_sft_count"], exp_stream_c, f"r26_a3/{a3_tag}: {res_r26_a3}")

            # (R27 P0-A-3) Cross-alias inconsistency between `recoveryEvent` & `verifiedRecovery` on ONE proof
            # (with parent & children omitting `timelineEpoch`) MUST unify ALL candidate IDs across ALL complete & partial scopes!
            for r27_a3_tag, r27_a3_prf, exp_r27_sc in (
                (
                    "rec_other_vs_ver_s12",
                    {
                        "proofId": "P-other-r27-1",
                        "hypothesisId": "H-other-r27-1",
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-main",
                        "recoveryEvent": {
                            "timelineId": "tl-other",
                            "recoveryEventId": "rec-other",
                        },
                        "verifiedRecovery": {
                            "eventId": "rec-s12",
                        },
                    },
                    0,
                ),
                (
                    "rec_s12_vs_ver_other_swapped",
                    {
                        "proofId": "P-other-r27-2",
                        "hypothesisId": "H-other-r27-2",
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-main",
                        "recoveryEvent": {
                            "eventId": "rec-s12",
                        },
                        "verifiedRecovery": {
                            "timelineId": "tl-other",
                            "recoveryEventId": "rec-other",
                        },
                    },
                    0,
                ),
                (
                    "same_id_conflicting_rating_no_ep",
                    {
                        "proofId": "P-other-r27-3",
                        "hypothesisId": "H-other-r27-3",
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-main",
                        "recoveryEvent": {"recoveryEventId": "rec-s12", "rating": "R3+"},
                        "verifiedRecovery": {"recoveryEventId": "rec-s12", "rating": "R1"},
                    },
                    0,
                ),
                (
                    "malformed_non_dict_inline_alias_omits_ep",
                    {
                        "proofId": "P-other-r27-malf-alias",
                        "hypothesisId": "H-other-r27-malf-alias",
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-main",
                        "recoveryEventId": "rec-s12",
                        "recoveryEvent": "not_a_dict",
                    },
                    0,
                ),
                (
                    "unrelated_tl_other_vs_tl_third_spares_tl_main",
                    {
                        "proofId": "P-other-r27-iso",
                        "hypothesisId": "H-other-r27-iso",
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-other",
                        "recoveryEvent": {
                            "timelineId": "tl-third",
                            "recoveryEventId": "rec-other",
                        },
                        "verifiedRecovery": {
                            "eventId": "rec-s12",
                        },
                    },
                    1,
                ),
            ):
                res_r27_a3 = export_epistemic_flywheel_streams(
                    turns=[t10_other_only],
                    incidents=[],
                    hypotheses=[],
                    proofs=[r27_a3_prf],
                    match_summary=_clean_summary(),
                    out_dir=root / f"adv14_r27_a3_{r27_a3_tag}",
                    arm_d_events=explicit_arm_d_p1,
                    arm_d_summaries_by_session=auth_d_sums_p1,
                    reproduction_records=[repro_p1],
                    arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                    arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_p1["turn"]]},
                )
                self.assertEqual(res_r27_a3["stream_c_reproduction_sft_count"], exp_r27_sc, f"r27_a3/{r27_a3_tag}: {res_r27_a3}")
            # Corrupt JSONL sibling recovery alias merge parity (`F12537`):
            _cor_sib_raw = (
                '{"proofId": "P-cor", "proofId": "P-cor", "sessionId": "m13-sess-1", "timelineId": "tl-main", '
                '"recoveryEvent": {"timelineId": "tl-other", "recoveryEventId": "rec-other"}, '
                '"verifiedRecovery": {"eventId": "rec-s12"}}'
            )
            _, _cs_dup, _cs_pairs, _cs_leaves, _cs_nested = _ecf_mod._json_loads_with_audit(_cor_sib_raw)
            self.assertTrue(_cs_dup)
            _cs_info = _ecf_mod._analyze_corrupt_jsonl_entry(
                {"top_pairs": _cs_pairs, "dup_text_leaves": _cs_leaves, "nested_id_captures": _cs_nested},
                default_run_id="epistemic_run",
                default_sc_id="match-01",
                from_local=True,
            )
            _cs_pats = _cs_info["recovery_taint_patterns"]
            self.assertTrue(any(p[3] == "tl-other" and rid == "rec-s12" for p, rid in _cs_pats), _cs_pats)
            self.assertTrue(any(p[3] == "tl-main" and rid == "rec-other" for p, rid in _cs_pats), _cs_pats)

            # (R24 P0-A-b) Dual recovery ID conflict (`recoveryEventId="rec-other"` + `eventId="rec-s12"`) in Arm E inline
            # `independentRecoveryEvent` AND Arm E recovery table MUST reject AND catch Arm D `"rec-s12"` reuse!
            repro_dual_e = copy.deepcopy(repro_p1)
            repro_dual_e["reproductionProof"].pop("milestoneId", None)
            repro_dual_e["reproductionProof"].pop("independentMilestone", None)
            repro_dual_e["reproductionProof"]["recoveryEventId"] = "rec-arm-e-unique"
            repro_dual_e["reproductionProof"]["independentRecoveryEvent"] = _make_valid_recovery_event(
                recovery_event_id="rec-arm-e-unique",
                incident_id="incident-01",
                impasse_sig="fp:incident-01",
                session_id="arm-e-sess-1",
                timeline_id="tl-arm-e",
                step_index=12,
                eventId="rec-s12",
            )
            rep_e_dual_inl = evaluate_detachment_reproduction(
                arm_d_events=explicit_arm_d_p1,
                arm_e_attempts=[repro_dual_e],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_dual_e["turn"]]},
            )
            self.assertEqual(rep_e_dual_inl["unassisted_reproduced_events"], 0, rep_e_dual_inl)
            self.assertTrue(
                any(
                    "arm_e_reuses_arm_d_recovery_event_id" in str(x)
                    and "arm_e_recovery_event_conflicting_dual_ids" in str(x)
                    for x in rep_e_dual_inl["invalid_arm_e_details"]
                ),
                rep_e_dual_inl["invalid_arm_e_details"],
            )
            # Arm E recovery table entry with dual conflicting IDs (`recoveryEventId="rec-arm-e-tbl"` + `eventId="rec-s12"`):
            repro_dual_tbl = copy.deepcopy(repro_p1)
            repro_dual_tbl["reproductionProof"].pop("milestoneId", None)
            repro_dual_tbl["reproductionProof"].pop("independentMilestone", None)
            repro_dual_tbl["reproductionProof"].pop("independentRecoveryEvent", None)
            repro_dual_tbl["reproductionProof"]["recoveryEventId"] = "rec-arm-e-tbl"
            e_rec_tbl_dual = _make_valid_recovery_event(
                recovery_event_id="rec-arm-e-tbl",
                incident_id="incident-01",
                impasse_sig="fp:incident-01",
                session_id="arm-e-sess-1",
                timeline_id="tl-arm-e",
                step_index=12,
                runId="epistemic_run",
                scenarioId="match-01",
                eventId="rec-s12",
            )
            rep_e_dual_tbl = evaluate_detachment_reproduction(
                arm_d_events=explicit_arm_d_p1,
                arm_e_attempts=[repro_dual_tbl],
                arm_d_summaries_by_session=auth_d_sums_p1,
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_dual_tbl["turn"]]},
                arm_e_recovery_events_by_id={
                    ("epistemic_run", "match-01", "arm-e-sess-1", "tl-arm-e@ep0"): {"rec-arm-e-tbl": e_rec_tbl_dual}
                },
                run_id="epistemic_run",
                scenario_id="match-01",
            )
            self.assertEqual(rep_e_dual_tbl["unassisted_reproduced_events"], 0, rep_e_dual_tbl)
            self.assertTrue(
                any("arm_e_outcome_table_conflicting_dual_ids:rec-arm-e-tbl" in str(x) for x in rep_e_dual_tbl["invalid_arm_e_details"]),
                rep_e_dual_tbl["invalid_arm_e_details"],
            )

            # (i) ONLY add outer `(P1, "")` -> `1 -> 0` with `duplicate_arm_d_proof_id`!
            res_outer_p_taint = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[_make_valid_incident()],
                hypotheses=[h_good_p1],
                proofs=[pr_p1_h1, pr_p1_noh],
                match_summary=_clean_summary(),
                out_dir=root / "adv14_outer_p_taint_arm_d",
                arm_d_events=explicit_arm_d_p1,
                arm_d_summaries_by_session=auth_d_sums_p1,
                reproduction_records=[repro_p1],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_p1["turn"]]},
            )
            self.assertEqual(res_outer_p_taint["stream_c_reproduction_sft_count"], 0, res_outer_p_taint)
            self.assertTrue(
                any(
                    d["reason"] == "unbound_to_eligible_arm_d_registry"
                    and "duplicate_arm_d_proof_id" in str((d.get("detail") or {}).get("arm_d_ineligible_reasons"))
                    for d in res_outer_p_taint["rejected_details"]
                ),
                res_outer_p_taint["rejected_details"],
            )

            # (ii) ONLY add outer `("", H1)` -> `1 -> 0` with `duplicate_arm_d_hypothesis_id`!
            res_outer_h_taint = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[_make_valid_incident()],
                hypotheses=[h_good_p1],
                proofs=[pr_p1_h1, pr_nop_h1],
                match_summary=_clean_summary(),
                out_dir=root / "adv14_outer_h_taint_arm_d",
                arm_d_events=explicit_arm_d_p1,
                arm_d_summaries_by_session=auth_d_sums_p1,
                reproduction_records=[repro_p1],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_p1["turn"]]},
            )
            self.assertEqual(res_outer_h_taint["stream_c_reproduction_sft_count"], 0, res_outer_h_taint)
            self.assertTrue(
                any(
                    d["reason"] == "unbound_to_eligible_arm_d_registry"
                    and "duplicate_arm_d_hypothesis_id" in str((d.get("detail") or {}).get("arm_d_ineligible_reasons"))
                    for d in res_outer_h_taint["rejected_details"]
                ),
                res_outer_h_taint["rejected_details"],
            )

            # (iii) R8 P1-03 Variable-Shadow Regression: ONLY duplicate outer `hypotheses=[h_good_p1, copy(h_good_p1)]` (keeping single valid `proofs=[pr_p1_h1]`) -> `1 -> 0` with `duplicate_arm_d_hypothesis_id`!
            res_outer_hyp_rec_dup = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[_make_valid_incident()],
                hypotheses=[h_good_p1, copy.deepcopy(h_good_p1)],
                proofs=[pr_p1_h1],
                match_summary=_clean_summary(),
                out_dir=root / "adv14_outer_hyp_rec_dup_arm_d",
                arm_d_events=explicit_arm_d_p1,
                arm_d_summaries_by_session=auth_d_sums_p1,
                reproduction_records=[repro_p1],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_p1["turn"]]},
            )
            self.assertEqual(res_outer_hyp_rec_dup["stream_c_reproduction_sft_count"], 0, res_outer_hyp_rec_dup)
            self.assertTrue(
                any(
                    d["reason"] == "unbound_to_eligible_arm_d_registry"
                    and "duplicate_arm_d_hypothesis_id" in str((d.get("detail") or {}).get("arm_d_ineligible_reasons"))
                    for d in res_outer_hyp_rec_dup["rejected_details"]
                ),
                res_outer_hyp_rec_dup["rejected_details"],
            )

            # (iv) R9 S6-14 Strict Single-Variable Indexed-Outcome Cross-Source Mapping Isolation:
            # Keep IDENTICAL indexed `milestones` & `recovery_events` tables and proof structure on BOTH positive & negative runs (`stream_c == 1`),
            # THEN mutate ONLY outer `hypothesisId` from `"hyp-good-1"` -> `"hyp-other-99"` -> `1 -> 0` with `duplicate_arm_d_proof_id`!
            idx_ms_p1 = _make_valid_milestone(milestone_id="ms-idx-p1", step_index=12)
            idx_rec_p1 = _make_valid_recovery_event(recovery_event_id="rec-idx-p1", step_index=12)
            pr_idx_p1_base = _make_valid_proof(
                proof_id="P1",
                hypothesis_id="hyp-good-1",
                verifiedMilestoneId="ms-idx-p1",
                recoveryEventId="rec-idx-p1",
                include_inline_records=False,
            )
            explicit_arm_d_idx_p1 = [dict(explicit_arm_d_p1[0], proof=pr_idx_p1_base)]
            res_idx_map_ok = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[_make_valid_incident()],
                hypotheses=[h_good_p1],
                proofs=[copy.deepcopy(pr_idx_p1_base)],
                milestones=[idx_ms_p1],
                recovery_events=[idx_rec_p1],
                match_summary=_clean_summary(),
                out_dir=root / "adv14_idx_map_ok",
                arm_d_events=explicit_arm_d_idx_p1,
                arm_d_summaries_by_session=auth_d_sums_p1,
                reproduction_records=[repro_p1],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_p1["turn"]]},
            )
            self.assertEqual(res_idx_map_ok["stream_c_reproduction_sft_count"], 1, res_idx_map_ok)

            pr_idx_p1_other_h = copy.deepcopy(pr_idx_p1_base)
            pr_idx_p1_other_h["hypothesisId"] = "hyp-other-99"
            res_outer_map_conf = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[_make_valid_incident()],
                hypotheses=[h_good_p1],
                proofs=[pr_idx_p1_other_h],
                milestones=[idx_ms_p1],
                recovery_events=[idx_rec_p1],
                match_summary=_clean_summary(),
                out_dir=root / "adv14_outer_map_conf_arm_d",
                arm_d_events=explicit_arm_d_idx_p1,
                arm_d_summaries_by_session=auth_d_sums_p1,
                reproduction_records=[repro_p1],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_p1["turn"]]},
            )
            self.assertEqual(res_outer_map_conf["stream_c_reproduction_sft_count"], 0, res_outer_map_conf)
            self.assertTrue(
                any(
                    d["reason"] == "unbound_to_eligible_arm_d_registry"
                    and "duplicate_arm_d_proof_id" in str((d.get("detail") or {}).get("arm_d_ineligible_reasons"))
                    for d in res_outer_map_conf["rejected_details"]
                ),
                res_outer_map_conf["rejected_details"],
            )

            # (v) R9 P1-03 Pre-Dedup Raw Bidirectional Mapping: outer `(P2, hyp-good-1)` + `(P2, hyp-other-2)` (BOTH dropped by outer `P2` dedup!)
            # MUST STILL taint explicit Arm D `(P1, hyp-good-1)` via pre-dedup raw `outer_raw_hyp_to_proofs`!
            pr_outer_p2_h1 = _make_valid_proof(proof_id="P2", hypothesis_id="hyp-good-1", verifiedMilestoneId="", recoveryEventId="", include_inline_records=False)
            pr_outer_p2_h2 = _make_valid_proof(proof_id="P2", hypothesis_id="hyp-other-2", verifiedMilestoneId="", recoveryEventId="", include_inline_records=False)
            res_outer_prededup_map = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[_make_valid_incident()],
                hypotheses=[h_good_p1],
                proofs=[pr_outer_p2_h1, pr_outer_p2_h2],
                match_summary=_clean_summary(),
                out_dir=root / "adv14_outer_prededup_p2_h1_h2",
                arm_d_events=explicit_arm_d_p1,
                arm_d_summaries_by_session=auth_d_sums_p1,
                reproduction_records=[repro_p1],
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_p1["turn"]]},
            )
            self.assertEqual(res_outer_prededup_map["stream_c_reproduction_sft_count"], 0, res_outer_prededup_map)
            self.assertTrue(
                any(
                    d["reason"] == "unbound_to_eligible_arm_d_registry"
                    and "duplicate_arm_d_hypothesis_id" in str((d.get("detail") or {}).get("arm_d_ineligible_reasons"))
                    for d in res_outer_prededup_map["rejected_details"]
                ),
                res_outer_prededup_map["rejected_details"],
            )

            # 3) Section 8: Single-kind inline duplicate tainting (3a ONLY milestoneId shared; 3b ONLY recoveryEventId shared)!
            pr_ms_a = _make_valid_proof(proof_id="P-ms-1", hypothesis_id="hyp-good-1", verifiedMilestoneId="", recoveryEventId="", include_inline_records=False, verifiedMilestone=_make_valid_milestone(milestone_id="ms-shared"))
            pr_ms_b = _make_valid_proof(proof_id="P-ms-2", hypothesis_id="hyp-other-2", verifiedMilestoneId="", recoveryEventId="", include_inline_records=False, verifiedMilestone=_make_valid_milestone(milestone_id="ms-shared"))
            res_ms_dup = export_epistemic_flywheel_streams(
                turns=[t10, t12], incidents=[_make_valid_incident()], hypotheses=[_make_valid_hypothesis()],
                proofs=[pr_ms_a, pr_ms_b], match_summary=_clean_summary(), out_dir=root / "adv14_ms_dup",
            )
            self.assertEqual(res_ms_dup["stream_b_detached_count"], 0, res_ms_dup)

            pr_rc_a = _make_valid_proof(proof_id="P-rc-1", hypothesis_id="hyp-good-1", verifiedMilestoneId="", recoveryEventId="", include_inline_records=False, recoveryEvent=_make_valid_recovery_event(recovery_event_id="rec-shared"))
            pr_rc_b = _make_valid_proof(proof_id="P-rc-2", hypothesis_id="hyp-other-2", verifiedMilestoneId="", recoveryEventId="", include_inline_records=False, recoveryEvent=_make_valid_recovery_event(recovery_event_id="rec-shared"))
            res_rc_dup = export_epistemic_flywheel_streams(
                turns=[t10, t12], incidents=[_make_valid_incident()], hypotheses=[_make_valid_hypothesis()],
                proofs=[pr_rc_a, pr_rc_b], match_summary=_clean_summary(), out_dir=root / "adv14_rc_dup",
            )
            self.assertEqual(res_rc_dup["stream_b_detached_count"], 0, res_rc_dup)

            # 3b) R10 P1-03 Strict `verificationProofIds` & provenance ID validation inside `_build_whitelisted_detached_turn`:
            # positive baseline passes, while `[7]`, `[True]`, `"proof-01"`, `["proof-01", 7]`, `["proof-01", ""]`, `[]`, `incidentId=True`, `hypothesisId=7` ALL fail closed!
            t15_vl_base = _make_turn(
                step_index=15,
                img_path=img,
                receipt_id="disp-s15-vl",
                trustedMemoryEntries=[
                    {
                        "scope": "mechanic",
                        "key": "LOC_02",
                        "fact": "LOC_02",
                        "provenance": {
                            "origin": "verified_external_learning",
                            "writtenAtStep": 13,
                            "verificationProofIds": ["proof-01"],
                            "incidentId": "incident-01",
                            "hypothesisId": "hyp-good-1",
                        },
                    }
                ],
            )
            vl_obs_idx = _build_stage_aware_observation_index([t10, t12, t15_vl_base])
            vl_proof_reg = {
                ("r", "s", "m13-sess-1", "tl-main@ep0", "proof-01"): {
                    "proof_id": "proof-01",
                    "incident_id": "incident-01",
                    "hypothesis_id": "hyp-good-1",
                    "verified_at_step": 12,
                    "quality_gate_passed": True,
                    "proof_scoped_basis_texts": ["LOC_02"],
                }
            }
            det_ok_vl, errs_ok_vl, _ = _build_whitelisted_detached_turn(
                t15_vl_base,
                actual_action={"op": "click", "ref": "e1"},
                native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                external_texts=["EXT_SECRET_TOKEN_99"],
                verified_proof_registry=vl_proof_reg,
                obs_index=vl_obs_idx,
                run_id="r",
                scenario_id="s",
            )
            self.assertIsNotNone(det_ok_vl, errs_ok_vl)
            self.assertEqual(errs_ok_vl, [])

            for tag_vl, field_vl, bad_val_vl, exp_err_vl in (
                ("int_list", "verificationProofIds", [7], "verified_learning_invalid_proof_id_entry"),
                ("bool_list", "verificationProofIds", [True], "verified_learning_invalid_proof_id_entry"),
                ("bare_str", "verificationProofIds", "proof-01", "verified_learning_missing_or_invalid_proof_ids"),
                ("mixed_int", "verificationProofIds", ["proof-01", 7], "verified_learning_invalid_proof_id_entry"),
                ("mixed_blank", "verificationProofIds", ["proof-01", "   "], "verified_learning_invalid_proof_id_entry"),
                ("empty_list", "verificationProofIds", [], "verified_learning_missing_or_invalid_proof_ids"),
                ("bool_inc", "incidentId", True, "verified_learning_missing_incident_or_hypothesis_binding"),
                ("int_hyp", "hypothesisId", 7, "verified_learning_missing_incident_or_hypothesis_binding"),
            ):
                t15_vl_bad = copy.deepcopy(t15_vl_base)
                t15_vl_bad["trustedMemoryEntries"][0]["provenance"][field_vl] = bad_val_vl
                det_b_vl, errs_b_vl, _ = _build_whitelisted_detached_turn(
                    t15_vl_bad,
                    actual_action={"op": "click", "ref": "e1"},
                    native_observation_texts=["TITLE_ALPHA LOC_01 机关按钮A"],
                    external_texts=["EXT_SECRET_TOKEN_99"],
                    verified_proof_registry=vl_proof_reg,
                    obs_index=vl_obs_idx,
                    run_id="r",
                    scenario_id="s",
                )
                self.assertIsNone(det_b_vl, f"{tag_vl} unexpectedly passed")
                self.assertIn(exp_err_vl, errs_b_vl, f"{tag_vl}: {errs_b_vl}")

            # [S6-15] Section 6 / P1-07: End-to-end `load_and_export_epistemic_run_dir` WITH external `arm_e_milestones.jsonl` & `arm_e_recovery_events.jsonl` positive baseline + isolated conflict negative test!
            run_dir = root / "run_dir_r6"
            sc1 = run_dir / "match-01"
            sc1.mkdir(parents=True, exist_ok=True)
            repro_disk = _make_valid_arm_e_attempt(event_id="incident-01", impasse_sig="fp:incident-01", img_path=img)
            (sc1 / "sft_raw_turns.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in (t10, t12)) + "\n", encoding="utf-8")
            (sc1 / "match-summary.json").write_text(json.dumps(_clean_summary()), encoding="utf-8")
            (sc1 / "epistemic_incidents.jsonl").write_text(json.dumps(_make_valid_incident(), ensure_ascii=False) + "\n", encoding="utf-8")
            (sc1 / "epistemic_hypotheses.jsonl").write_text(json.dumps(_make_valid_hypothesis(), ensure_ascii=False) + "\n", encoding="utf-8")
            (sc1 / "knowledge_verification_proofs.jsonl").write_text(json.dumps(_make_valid_proof(), ensure_ascii=False) + "\n", encoding="utf-8")
            (sc1 / "detached_reproductions.jsonl").write_text(json.dumps(repro_disk, ensure_ascii=False) + "\n", encoding="utf-8")
            (sc1 / "arm_e_summaries.json").write_text(json.dumps({"arm-e-traj-1": _clean_summary()}), encoding="utf-8")
            (sc1 / "arm_e_turns.jsonl").write_text(json.dumps({"trajectoryId": "arm-e-traj-1", "turn": repro_disk["turn"]}, ensure_ascii=False) + "\n", encoding="utf-8")
            (sc1 / "arm_e_milestones.jsonl").write_text(json.dumps(repro_disk["reproductionProof"]["independentMilestone"], ensure_ascii=False) + "\n", encoding="utf-8")
            (sc1 / "arm_e_recovery_events.jsonl").write_text(json.dumps(repro_disk["reproductionProof"]["independentRecoveryEvent"], ensure_ascii=False) + "\n", encoding="utf-8")

            res_dir = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r6", scenario_id="match-01")
            self.assertEqual(res_dir["status"], "passed", res_dir)
            self.assertEqual(res_dir["stream_c_reproduction_sft_count"], 1, res_dir)

            # Single-variable conflict negative: mutate ONLY external `arm_e_milestones.jsonl` -> Stream C = `0`!
            bad_ext_ms = copy.deepcopy(repro_disk["reproductionProof"]["independentMilestone"])
            bad_ext_ms["verified"] = 1
            (sc1 / "arm_e_milestones.jsonl").write_text(json.dumps(bad_ext_ms, ensure_ascii=False) + "\n", encoding="utf-8")
            res_dir_conf = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r6_conf", scenario_id="match-01")
            self.assertEqual(res_dir_conf["stream_c_reproduction_sft_count"], 0, res_dir_conf)
            self.assertTrue(any("arm_e_milestone_inline_conflicts_with_indexed" in str(d.get("detail")) for d in res_dir_conf["rejected_details"]), res_dir_conf["rejected_details"])

            # R8 P1-07 Micro-Edge: Two duplicate unreferenced records sharing Arm D's milestone ID `"ms-loc-01-open"` in `arm_e_milestones.jsonl`
            # MUST NOT disappear during directory dedup — caught via pre-dedup raw full ID set intersection AND duplicate taint check!
            dup_overlap_ms = _make_valid_milestone(
                milestone_id="ms-loc-01-open",
                incident_id="incident-01",
                impasse_sig="fp:incident-01",
                session_id="arm-e-sess-1",
                timeline_id="tl-arm-e",
                step_index=20,
            )
            (sc1 / "arm_e_milestones.jsonl").write_text(
                "\n".join(
                    json.dumps(x, ensure_ascii=False)
                    for x in (repro_disk["reproductionProof"]["independentMilestone"], dup_overlap_ms, dup_overlap_ms)
                )
                + "\n",
                encoding="utf-8",
            )
            res_dir_dup_ov = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r8_dup_ov", scenario_id="match-01")
            self.assertEqual(res_dir_dup_ov["stream_c_reproduction_sft_count"], 0, res_dir_dup_ov)
            self.assertTrue(
                any("arm_e_trajectory_reuses_arm_d_milestone_id:ms-loc-01-open" in str(d.get("detail")) for d in res_dir_dup_ov["rejected_details"]),
                res_dir_dup_ov["rejected_details"],
            )
            self.assertTrue(
                any("arm_e_trajectory_has_duplicate_tainted_milestone_id:ms-loc-01-open" in str(d.get("detail")) for d in res_dir_dup_ov["rejected_details"]),
                res_dir_dup_ov["rejected_details"],
            )

            # R9 P1-07 Micro-Edge A: Duplicate records in `arm_e_milestones.jsonl` belonging to ANOTHER session (`arm-e-sess-OTHER`)
            # MUST NOT broadcast taint into clean `arm-e-sess-1` (`stream_c == 1`)!
            other_sess_dup_ms = _make_valid_milestone(
                milestone_id="ms-other-session-dup",
                incident_id="incident-01",
                impasse_sig="fp:incident-01",
                session_id="arm-e-sess-OTHER",
                timeline_id="tl-arm-e",
                step_index=20,
            )
            (sc1 / "arm_e_milestones.jsonl").write_text(
                "\n".join(
                    json.dumps(x, ensure_ascii=False)
                    for x in (repro_disk["reproductionProof"]["independentMilestone"], other_sess_dup_ms, other_sess_dup_ms)
                )
                + "\n",
                encoding="utf-8",
            )
            res_dir_other_dup_ok = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r9_other_dup_ok", scenario_id="match-01")
            self.assertEqual(res_dir_other_dup_ok["stream_c_reproduction_sft_count"], 1, res_dir_other_dup_ok)

            # R10 P1-07 Trajectory-Scoped Arm E Entity Index:
            # (a) `arm-e-sess-OTHER` duplicating the EXACT SAME `milestoneId="arm-e-ms-s20"` (x2) MUST NOT break clean `arm-e-sess-1` (`stream_c == 1`)!
            other_sess_same_ms_id = copy.deepcopy(repro_disk["reproductionProof"]["independentMilestone"])
            other_sess_same_ms_id["sessionId"] = "arm-e-sess-OTHER"
            (sc1 / "arm_e_milestones.jsonl").write_text(
                "\n".join(
                    json.dumps(x, ensure_ascii=False)
                    for x in (repro_disk["reproductionProof"]["independentMilestone"], other_sess_same_ms_id, other_sess_same_ms_id)
                )
                + "\n",
                encoding="utf-8",
            )
            res_dir_other_same_ms_ok = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r10_other_same_ms_ok", scenario_id="match-01")
            self.assertEqual(res_dir_other_same_ms_ok["stream_c_reproduction_sft_count"], 1, res_dir_other_same_ms_ok)

            # (b) Same-trajectory duplicate `arm-e-ms-s20` (x2) inside `arm-e-sess-1` MUST fail closed (`stream_c == 0`)!
            (sc1 / "arm_e_milestones.jsonl").write_text(
                "\n".join(
                    json.dumps(x, ensure_ascii=False)
                    for x in (repro_disk["reproductionProof"]["independentMilestone"], repro_disk["reproductionProof"]["independentMilestone"])
                )
                + "\n",
                encoding="utf-8",
            )
            res_dir_same_ms_dup_fail = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r10_same_ms_dup_fail", scenario_id="match-01")
            self.assertEqual(res_dir_same_ms_dup_fail["stream_c_reproduction_sft_count"], 0, res_dir_same_ms_dup_fail)
            self.assertTrue(
                any("arm_e_trajectory_has_duplicate_tainted_milestone_id:arm-e-ms-s20" in str(d.get("detail")) for d in res_dir_same_ms_dup_fail["rejected_details"]),
                res_dir_same_ms_dup_fail["rejected_details"],
            )

            # (c) Symmetric trajectory-scoped isolation for `arm_e_recovery_events.jsonl` (`arm-e-rec-s20`):
            # `arm-e-sess-OTHER` duplicating `arm-e-rec-s20` keeps `stream_c == 1`, while same-trajectory dup inside `arm-e-sess-1` gives `stream_c == 0`!
            (sc1 / "arm_e_milestones.jsonl").write_text(
                json.dumps(repro_disk["reproductionProof"]["independentMilestone"], ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            other_sess_same_rec_id = copy.deepcopy(repro_disk["reproductionProof"]["independentRecoveryEvent"])
            other_sess_same_rec_id["sessionId"] = "arm-e-sess-OTHER"
            (sc1 / "arm_e_recovery_events.jsonl").write_text(
                "\n".join(
                    json.dumps(x, ensure_ascii=False)
                    for x in (repro_disk["reproductionProof"]["independentRecoveryEvent"], other_sess_same_rec_id, other_sess_same_rec_id)
                )
                + "\n",
                encoding="utf-8",
            )
            res_dir_other_same_rec_ok = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r10_other_same_rec_ok", scenario_id="match-01")
            self.assertEqual(res_dir_other_same_rec_ok["stream_c_reproduction_sft_count"], 1, res_dir_other_same_rec_ok)

            (sc1 / "arm_e_recovery_events.jsonl").write_text(
                "\n".join(
                    json.dumps(x, ensure_ascii=False)
                    for x in (repro_disk["reproductionProof"]["independentRecoveryEvent"], repro_disk["reproductionProof"]["independentRecoveryEvent"])
                )
                + "\n",
                encoding="utf-8",
            )
            res_dir_same_rec_dup_fail = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r10_same_rec_dup_fail", scenario_id="match-01")
            self.assertEqual(res_dir_same_rec_dup_fail["stream_c_reproduction_sft_count"], 0, res_dir_same_rec_dup_fail)
            self.assertTrue(
                any("arm_e_trajectory_has_duplicate_tainted_recovery_id:arm-e-rec-s20" in str(d.get("detail")) for d in res_dir_same_rec_dup_fail["rejected_details"]),
                res_dir_same_rec_dup_fail["rejected_details"],
            )
            (sc1 / "arm_e_recovery_events.jsonl").write_text(
                json.dumps(repro_disk["reproductionProof"]["independentRecoveryEvent"], ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            # R11/R12/R13 P1-07 Strict 5-Tuple Cross-Run Isolation, Per-Scope Authoritative Table Activation, & `arm_e_turns.jsonl` Wrapper Scope/TrajectoryId Reconciliation:
            # (a) Single foreign `runId="run-OTHER"`, duplicate `runId="run-OTHER"`, AND sibling explicit `runId=None` alongside valid record keep `stream_c == 1`;
            # while `[none_run_same]` AND `[none_run_same, other_run_same]` MUST BOTH stay `stream_c == 0` (unrelated `run-OTHER` can NEVER re-enable inline fallback)!
            other_run_same_ms = copy.deepcopy(repro_disk["reproductionProof"]["independentMilestone"])
            other_run_same_ms["runId"] = "run-OTHER"
            none_run_same_ms = copy.deepcopy(repro_disk["reproductionProof"]["independentMilestone"])
            none_run_same_ms["runId"] = None
            bad_sc123_same_ms = copy.deepcopy(repro_disk["reproductionProof"]["independentMilestone"])
            bad_sc123_same_ms["scenarioId"] = 123
            for tag_ms_r12, rows_ms_r12, exp_ms_c in (
                ("single_other_run", [repro_disk["reproductionProof"]["independentMilestone"], other_run_same_ms], 1),
                ("dup_other_run", [repro_disk["reproductionProof"]["independentMilestone"], other_run_same_ms, other_run_same_ms], 1),
                ("sibling_none_run", [repro_disk["reproductionProof"]["independentMilestone"], none_run_same_ms], 1),
                ("sibling_sc123", [repro_disk["reproductionProof"]["independentMilestone"], bad_sc123_same_ms], 1),
                ("only_none_run_fail", [none_run_same_ms], 0),
                ("none_plus_other_run_fail", [none_run_same_ms, other_run_same_ms], 0),
                ("only_sc123_fail", [bad_sc123_same_ms], 0),
                ("sc123_plus_other_run_fail", [bad_sc123_same_ms, other_run_same_ms], 0),
            ):
                (sc1 / "arm_e_milestones.jsonl").write_text(
                    "\n".join(json.dumps(x, ensure_ascii=False) for x in rows_ms_r12) + "\n",
                    encoding="utf-8",
                )
                res_ms_r12 = load_and_export_epistemic_run_dir(run_dir, root / f"out_dir_r12_ms_{tag_ms_r12}", scenario_id="match-01")
                self.assertEqual(res_ms_r12["stream_c_reproduction_sft_count"], exp_ms_c, f"ms {tag_ms_r12}: {res_ms_r12}")
            (sc1 / "arm_e_milestones.jsonl").write_text(
                json.dumps(repro_disk["reproductionProof"]["independentMilestone"], ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            other_run_same_rec = copy.deepcopy(repro_disk["reproductionProof"]["independentRecoveryEvent"])
            other_run_same_rec["runId"] = "run-OTHER"
            none_run_same_rec = copy.deepcopy(repro_disk["reproductionProof"]["independentRecoveryEvent"])
            none_run_same_rec["runId"] = None
            bad_sc123_same_rec = copy.deepcopy(repro_disk["reproductionProof"]["independentRecoveryEvent"])
            bad_sc123_same_rec["scenarioId"] = 123
            for tag_rc_r12, rows_rc_r12, exp_rc_c in (
                ("single_other_run", [repro_disk["reproductionProof"]["independentRecoveryEvent"], other_run_same_rec], 1),
                ("dup_other_run", [repro_disk["reproductionProof"]["independentRecoveryEvent"], other_run_same_rec, other_run_same_rec], 1),
                ("sibling_none_run", [repro_disk["reproductionProof"]["independentRecoveryEvent"], none_run_same_rec], 1),
                ("sibling_sc123", [repro_disk["reproductionProof"]["independentRecoveryEvent"], bad_sc123_same_rec], 1),
                ("only_none_run_fail", [none_run_same_rec], 0),
                ("none_plus_other_run_fail", [none_run_same_rec, other_run_same_rec], 0),
                ("only_sc123_fail", [bad_sc123_same_rec], 0),
                ("sc123_plus_other_run_fail", [bad_sc123_same_rec, other_run_same_rec], 0),
            ):
                (sc1 / "arm_e_recovery_events.jsonl").write_text(
                    "\n".join(json.dumps(x, ensure_ascii=False) for x in rows_rc_r12) + "\n",
                    encoding="utf-8",
                )
                res_rc_r12 = load_and_export_epistemic_run_dir(run_dir, root / f"out_dir_r12_rec_{tag_rc_r12}", scenario_id="match-01")
                self.assertEqual(res_rc_r12["stream_c_reproduction_sft_count"], exp_rc_c, f"rec {tag_rc_r12}: {res_rc_r12}")
            (sc1 / "arm_e_recovery_events.jsonl").write_text(
                json.dumps(repro_disk["reproductionProof"]["independentRecoveryEvent"], ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            # (b) Direct `evaluate_detachment_reproduction`:
            # (i) Strict 4-tuple equality (ZERO `""` wildcard bucket merging!):
            # A bogus `("", "s", "arm-e-sess-1", "tl-arm-e@ep0")` bucket carrying a conflicting `verified=False` milestone MUST NOT wildcard-merge into `("r", "s", ...)`!
            repro_direct_r12 = _make_valid_arm_e_attempt(event_id="incident-01", impasse_sig="fp:incident-01", img_path=img)
            repro_direct_r12["runId"] = "r"
            repro_direct_r12["scenarioId"] = "s"
            repro_direct_r12["turn"]["runId"] = "r"
            repro_direct_r12["turn"]["scenarioId"] = "s"
            repro_direct_r12["reproductionProof"]["independentMilestone"]["runId"] = "r"
            repro_direct_r12["reproductionProof"]["independentMilestone"]["scenarioId"] = "s"
            repro_direct_r12["reproductionProof"]["independentRecoveryEvent"]["runId"] = "r"
            repro_direct_r12["reproductionProof"]["independentRecoveryEvent"]["scenarioId"] = "s"
            conflicting_blank_ms = copy.deepcopy(repro_direct_r12["reproductionProof"]["independentMilestone"])
            conflicting_blank_ms["runId"] = None
            conflicting_blank_ms["verified"] = False
            rep_no_wc = evaluate_detachment_reproduction(
                arm_d_events=[
                    {
                        "eventId": "incident-01",
                        "runId": "r",
                        "scenarioId": "s",
                        "gameId": "GAME_ALPHA",
                        "reproductionEligible": True,
                        "matchSummary": _clean_summary(),
                        "incident": _make_valid_incident(),
                        "hypothesis": _make_valid_hypothesis(),
                        "proof": _make_valid_proof(),
                        "turn": t12,
                        "turns": [t10, t12],
                    }
                ],
                arm_e_attempts=[repro_direct_r12],
                arm_d_summaries_by_session={("r", "s", "m13-sess-1"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_direct_r12["turn"]]},
                arm_e_milestones_by_id={
                    ("r", "s", "arm-e-sess-1", "tl-arm-e@ep0"): {"arm-e-ms-s20": repro_direct_r12["reproductionProof"]["independentMilestone"]},
                    ("", "s", "arm-e-sess-1", "tl-arm-e@ep0"): {"arm-e-ms-s20": conflicting_blank_ms},
                },
                run_id="r",
                scenario_id="s",
            )
            self.assertEqual(rep_no_wc["unassisted_reproduced_events"], 1, rep_no_wc)

            # (ii) R13 P1-07 Flat ID dict 5-tuple matching & unscoped `expected_run_id==""` rejecting explicit `runId="run-OTHER"`!
            repro_unscoped_e = _make_valid_arm_e_attempt(event_id="incident-01", impasse_sig="fp:incident-01", img_path=img)
            unscoped_arm_d_e = [
                {
                    "eventId": "incident-01",
                    "gameId": "GAME_ALPHA",
                    "reproductionEligible": True,
                    "matchSummary": _clean_summary(),
                    "incident": _make_valid_incident(),
                    "hypothesis": _make_valid_hypothesis(),
                    "proof": _make_valid_proof(),
                    "turn": t12,
                    "turns": [t10, t12],
                }
            ]
            ms_flat_other_run = copy.deepcopy(repro_unscoped_e["reproductionProof"]["independentMilestone"])
            ms_flat_other_run["runId"] = "run-OTHER"
            rep_flat_other = evaluate_detachment_reproduction(
                arm_d_events=unscoped_arm_d_e,
                arm_e_attempts=[repro_unscoped_e],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_unscoped_e["turn"]]},
                arm_e_milestones_by_id={"arm-e-ms-s20": ms_flat_other_run},
            )
            self.assertEqual(rep_flat_other["unassisted_reproduced_events"], 0, rep_flat_other)

            repro_inline_ms_xrun = copy.deepcopy(repro_unscoped_e)
            repro_inline_ms_xrun["reproductionProof"]["independentMilestone"]["runId"] = "run-OTHER"
            repro_inline_ms_xrun["reproductionProof"].pop("independentRecoveryEvent", None)
            repro_inline_ms_xrun["reproductionProof"]["recoveryEventId"] = ""
            rep_inl_ms_xrun = evaluate_detachment_reproduction(
                arm_d_events=unscoped_arm_d_e,
                arm_e_attempts=[repro_inline_ms_xrun],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_unscoped_e["turn"]]},
            )
            self.assertEqual(rep_inl_ms_xrun["unassisted_reproduced_events"], 0, rep_inl_ms_xrun)
            self.assertTrue(any("arm_e_milestone_run_id_mismatch" in str(x) for x in rep_inl_ms_xrun["invalid_arm_e_details"]), rep_inl_ms_xrun)

            # (iii) R14 P1-07 Flat-Table Normalized Key Collision Tainting (Symmetric Milestone & Recovery)
            # + Unscoped Arm E `authoritative_summary` Strict Equality (`t_run==""` rejects `runId="run-OTHER"` & `t_sc==""` rejects `scenarioId="sc-OTHER"`)!
            bad_flat_ms = copy.deepcopy(repro_unscoped_e["reproductionProof"]["independentMilestone"])
            bad_flat_ms["verified"] = False
            rep_flat_ms_col = evaluate_detachment_reproduction(
                arm_d_events=unscoped_arm_d_e,
                arm_e_attempts=[repro_unscoped_e],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_unscoped_e["turn"]]},
                arm_e_milestones_by_id={
                    "arm-e-ms-s20": bad_flat_ms,
                    " arm-e-ms-s20 ": repro_unscoped_e["reproductionProof"]["independentMilestone"],
                },
            )
            self.assertEqual(rep_flat_ms_col["unassisted_reproduced_events"], 0, rep_flat_ms_col)
            self.assertTrue(
                any("arm_e_trajectory_has_duplicate_tainted_milestone_id:arm-e-ms-s20" in str(x) for x in rep_flat_ms_col["invalid_arm_e_details"]),
                rep_flat_ms_col,
            )

            bad_flat_rec = copy.deepcopy(repro_unscoped_e["reproductionProof"]["independentRecoveryEvent"])
            bad_flat_rec["rating"] = "R1"
            rep_flat_rec_col = evaluate_detachment_reproduction(
                arm_d_events=unscoped_arm_d_e,
                arm_e_attempts=[repro_unscoped_e],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_unscoped_e["turn"]]},
                arm_e_recovery_events_by_id={
                    "arm-e-rec-s20": bad_flat_rec,
                    " arm-e-rec-s20 ": repro_unscoped_e["reproductionProof"]["independentRecoveryEvent"],
                },
            )
            self.assertEqual(rep_flat_rec_col["unassisted_reproduced_events"], 0, rep_flat_rec_col)
            self.assertTrue(
                any("arm_e_trajectory_has_duplicate_tainted_recovery_id:arm-e-rec-s20" in str(x) for x in rep_flat_rec_col["invalid_arm_e_details"]),
                rep_flat_rec_col,
            )

            for sum_sf, sum_sv in (("runId", "run-OTHER"), ("scenarioId", "sc-OTHER")):
                bad_e_sum = _clean_summary(**{sum_sf: sum_sv})
                rep_e_sum_x = evaluate_detachment_reproduction(
                    arm_d_events=unscoped_arm_d_e,
                    arm_e_attempts=[repro_unscoped_e],
                    arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
                    arm_e_summaries_by_trajectory={"arm-e-traj-1": bad_e_sum},
                    arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_unscoped_e["turn"]]},
                )
                self.assertEqual(rep_e_sum_x["unassisted_reproduced_events"], 0, f"{sum_sf}: {rep_e_sum_x}")
                self.assertTrue(
                    any(f"arm_e_authoritative_summary_scope_mismatch:{sum_sf}" in str(x) for x in rep_e_sum_x["invalid_arm_e_details"]),
                    f"{sum_sf}: {rep_e_sum_x}",
                )

            # (iv) R15 P1-07 Bucketed 4-Tuple Scope Normalization & Symmetric Collision Detection Across Insertion Orders:
            # Whitespace-variant bucket keys (`(" r ", "s", ...)` / `(" r ", " s ", " arm-e-sess-1 ", " tl-arm-e@ep0 ")`)
            # MUST normalize to the SAME 5-tuple as `("r", "s", "arm-e-sess-1", "tl-arm-e@ep0")` in BOTH insertion orders
            # across BOTH `arm_e_milestones_by_id`, `arm_e_recovery_events_by_id`, AND scoped tainted ID dicts!
            arm_d_r15_scoped = [
                {
                    "eventId": "incident-01",
                    "runId": "r",
                    "scenarioId": "s",
                    "gameId": "GAME_ALPHA",
                    "reproductionEligible": True,
                    "matchSummary": _clean_summary(),
                    "incident": _make_valid_incident(),
                    "hypothesis": _make_valid_hypothesis(),
                    "proof": _make_valid_proof(),
                    "turn": t12,
                    "turns": [t10, t12],
                }
            ]
            good_ms_r15 = copy.deepcopy(repro_direct_r12["reproductionProof"]["independentMilestone"])
            bad_ms_r15 = copy.deepcopy(good_ms_r15)
            bad_ms_r15["verified"] = False
            good_rec_r15 = copy.deepcopy(repro_direct_r12["reproductionProof"]["independentRecoveryEvent"])
            bad_rec_r15 = copy.deepcopy(good_rec_r15)
            bad_rec_r15["rating"] = "R1"

            for variant_lbl, ws_scope4 in (
                ("ws_run", (" r ", "s", "arm-e-sess-1", "tl-arm-e@ep0")),
                ("ws_all4", (" r ", " s ", " arm-e-sess-1 ", " tl-arm-e@ep0 ")),
            ):
                for order_lbl, ms_tbl_r15 in (
                    (
                        "good_then_bad",
                        {
                            ("r", "s", "arm-e-sess-1", "tl-arm-e@ep0"): {"arm-e-ms-s20": good_ms_r15},
                            ws_scope4: {" arm-e-ms-s20 ": bad_ms_r15},
                        },
                    ),
                    (
                        "bad_then_good",
                        {
                            ws_scope4: {" arm-e-ms-s20 ": bad_ms_r15},
                            ("r", "s", "arm-e-sess-1", "tl-arm-e@ep0"): {"arm-e-ms-s20": good_ms_r15},
                        },
                    ),
                ):
                    rep_bkt_ms = evaluate_detachment_reproduction(
                        arm_d_events=arm_d_r15_scoped,
                        arm_e_attempts=[repro_direct_r12],
                        arm_d_summaries_by_session={("r", "s", "m13-sess-1"): _clean_summary()},
                        arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                        arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_direct_r12["turn"]]},
                        arm_e_milestones_by_id=ms_tbl_r15,
                        run_id="r",
                        scenario_id="s",
                    )
                    self.assertEqual(rep_bkt_ms["unassisted_reproduced_events"], 0, f"ms/{variant_lbl}/{order_lbl}: {rep_bkt_ms}")
                    self.assertTrue(
                        any("arm_e_trajectory_has_duplicate_tainted_milestone_id:arm-e-ms-s20" in str(x) for x in rep_bkt_ms["invalid_arm_e_details"]),
                        f"ms/{variant_lbl}/{order_lbl}: {rep_bkt_ms}",
                    )

                for order_lbl, rec_tbl_r15 in (
                    (
                        "good_then_bad",
                        {
                            ("r", "s", "arm-e-sess-1", "tl-arm-e@ep0"): {"arm-e-rec-s20": good_rec_r15},
                            ws_scope4: {" arm-e-rec-s20 ": bad_rec_r15},
                        },
                    ),
                    (
                        "bad_then_good",
                        {
                            ws_scope4: {" arm-e-rec-s20 ": bad_rec_r15},
                            ("r", "s", "arm-e-sess-1", "tl-arm-e@ep0"): {"arm-e-rec-s20": good_rec_r15},
                        },
                    ),
                ):
                    rep_bkt_rec = evaluate_detachment_reproduction(
                        arm_d_events=arm_d_r15_scoped,
                        arm_e_attempts=[repro_direct_r12],
                        arm_d_summaries_by_session={("r", "s", "m13-sess-1"): _clean_summary()},
                        arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                        arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_direct_r12["turn"]]},
                        arm_e_recovery_events_by_id=rec_tbl_r15,
                        run_id="r",
                        scenario_id="s",
                    )
                    self.assertEqual(rep_bkt_rec["unassisted_reproduced_events"], 0, f"rec/{variant_lbl}/{order_lbl}: {rep_bkt_rec}")
                    self.assertTrue(
                        any("arm_e_trajectory_has_duplicate_tainted_recovery_id:arm-e-rec-s20" in str(x) for x in rep_bkt_rec["invalid_arm_e_details"]),
                        f"rec/{variant_lbl}/{order_lbl}: {rep_bkt_rec}",
                    )

            # Tainted-ID dict keyed by whitespace-padded 4-tuple MUST also taint both milestone & recovery!
            rep_taint_ws_ms = evaluate_detachment_reproduction(
                arm_d_events=arm_d_r15_scoped,
                arm_e_attempts=[repro_direct_r12],
                arm_d_summaries_by_session={("r", "s", "m13-sess-1"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_direct_r12["turn"]]},
                arm_e_tainted_milestone_ids={(" r ", " s ", " arm-e-sess-1 ", " tl-arm-e@ep0 "): {" arm-e-ms-s20 "}},
                run_id="r",
                scenario_id="s",
            )
            self.assertEqual(rep_taint_ws_ms["unassisted_reproduced_events"], 0, rep_taint_ws_ms)
            self.assertTrue(
                any("arm_e_trajectory_has_duplicate_tainted_milestone_id:arm-e-ms-s20" in str(x) for x in rep_taint_ws_ms["invalid_arm_e_details"]),
                rep_taint_ws_ms,
            )

            rep_taint_ws_rec = evaluate_detachment_reproduction(
                arm_d_events=arm_d_r15_scoped,
                arm_e_attempts=[repro_direct_r12],
                arm_d_summaries_by_session={("r", "s", "m13-sess-1"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_direct_r12["turn"]]},
                arm_e_tainted_recovery_ids={(" r ", " s ", " arm-e-sess-1 ", " tl-arm-e@ep0 "): {" arm-e-rec-s20 "}},
                run_id="r",
                scenario_id="s",
            )
            self.assertEqual(rep_taint_ws_rec["unassisted_reproduced_events"], 0, rep_taint_ws_rec)
            self.assertTrue(
                any("arm_e_trajectory_has_duplicate_tainted_recovery_id:arm-e-rec-s20" in str(x) for x in rep_taint_ws_rec["invalid_arm_e_details"]),
                rep_taint_ws_rec,
            )

            # Exact empty-scope preservation: `("   ", "", ...)` MUST NOT collapse to unscoped `("", "", ...)`!
            rep_unscoped_ws_blank = evaluate_detachment_reproduction(
                arm_d_events=unscoped_arm_d_e,
                arm_e_attempts=[repro_unscoped_e],
                arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_unscoped_e["turn"]]},
                arm_e_milestones_by_id={
                    ("", "", "arm-e-sess-1", "tl-arm-e@ep0"): {"arm-e-ms-s20": repro_unscoped_e["reproductionProof"]["independentMilestone"]},
                    ("   ", "", "arm-e-sess-1", "tl-arm-e@ep0"): {"arm-e-ms-s20": bad_flat_ms},
                },
            )
            self.assertEqual(rep_unscoped_ws_blank["unassisted_reproduced_events"], 1, rep_unscoped_ws_blank)

            # (v) R16 P2 Overlong 5000-Digit Timeline Epoch Bucket Key Protection (ZERO CPython `int()` 4300-Digit `ValueError`!):
            # Coexisting `("r", "s", "arm-e-sess-1", "tl-arm-e@ep" + "9" * 5000)` with a valid sibling trajectory bucket MUST:
            # - NEVER raise `ValueError`
            # - Keep valid sibling trajectory PASSING (`1`)
            # - Fail closed (`0`) on the current session whose only bucket has the malformed 5000-digit epoch!
            t10_sib_r16 = _make_turn(step_index=10, img_path=img, session_id="m13-sess-r16-sib", runId="r", scenarioId="s")
            t12_sib_r16 = _make_turn(
                step_index=12,
                img_path=img,
                session_id="m13-sess-r16-sib",
                runId="r",
                scenarioId="s",
                probe_hypothesis_id="hyp-r16-sib",
                receipt_id="dispatch-r16-sib-s12",
            )
            arm_d_r16_sib = {
                "eventId": "incident-r16-sib",
                "runId": "r",
                "scenarioId": "s",
                "gameId": "GAME_ALPHA",
                "reproductionEligible": True,
                "matchSummary": _clean_summary(),
                "incident": _make_valid_incident(incident_id="incident-r16-sib", session_id="m13-sess-r16-sib", runId="r", scenarioId="s"),
                "hypothesis": _make_valid_hypothesis(hypothesis_id="hyp-r16-sib", incident_id="incident-r16-sib", session_id="m13-sess-r16-sib", runId="r", scenarioId="s"),
                "proof": _make_valid_proof(
                    proof_id="proof-r16-sib",
                    hypothesis_id="hyp-r16-sib",
                    incident_id="incident-r16-sib",
                    session_id="m13-sess-r16-sib",
                    runId="r",
                    scenarioId="s",
                    dispatchReceiptRefs=["dispatch-r16-sib-s12"],
                    verifiedMilestoneId="ms-r16-sib-s12",
                    recoveryEventId="rec-r16-sib-s12",
                    include_inline_records=False,
                    verifiedMilestone=_make_valid_milestone(milestone_id="ms-r16-sib-s12", incident_id="incident-r16-sib", impasse_sig="fp:incident-r16-sib", session_id="m13-sess-r16-sib", runId="r", scenarioId="s"),
                    recoveryEvent=_make_valid_recovery_event(recovery_event_id="rec-r16-sib-s12", incident_id="incident-r16-sib", impasse_sig="fp:incident-r16-sib", session_id="m13-sess-r16-sib", runId="r", scenarioId="s"),
                ),
                "turn": t12_sib_r16,
                "turns": [t10_sib_r16, t12_sib_r16],
            }
            repro_sib_r16 = _make_valid_arm_e_attempt(
                event_id="incident-r16-sib",
                impasse_sig="fp:incident-r16-sib",
                img_path=img,
                reproduction_id="rep-r16-sib",
                trajectory_id="arm-e-traj-r16-sib",
                arm_e_session="arm-e-sess-r16-sib",
                arm_e_step=20,
            )
            repro_sib_r16["runId"] = "r"
            repro_sib_r16["scenarioId"] = "s"
            repro_sib_r16["turn"]["runId"] = "r"
            repro_sib_r16["turn"]["scenarioId"] = "s"
            repro_sib_r16["reproductionProof"]["independentMilestone"]["runId"] = "r"
            repro_sib_r16["reproductionProof"]["independentMilestone"]["scenarioId"] = "s"
            repro_sib_r16["reproductionProof"]["independentRecoveryEvent"]["runId"] = "r"
            repro_sib_r16["reproductionProof"]["independentRecoveryEvent"]["scenarioId"] = "s"

            huge_ep_bucket_key = ("r", "s", "arm-e-sess-1", "tl-arm-e@ep" + "9" * 5000)
            rep_huge_ep_ms = evaluate_detachment_reproduction(
                arm_d_events=[arm_d_r15_scoped[0], arm_d_r16_sib],
                arm_e_attempts=[repro_direct_r12, repro_sib_r16],
                arm_d_summaries_by_session={("r", "s", "m13-sess-1"): _clean_summary(), ("r", "s", "m13-sess-r16-sib"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary(), "arm-e-traj-r16-sib": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_direct_r12["turn"]], "arm-e-traj-r16-sib": [repro_sib_r16["turn"]]},
                arm_e_milestones_by_id={
                    huge_ep_bucket_key: {"arm-e-ms-s20": good_ms_r15},
                    ("r", "s", "arm-e-sess-r16-sib", "tl-arm-e@ep0"): {"arm-e-ms-s20": repro_sib_r16["reproductionProof"]["independentMilestone"]},
                },
                run_id="r",
                scenario_id="s",
            )
            self.assertEqual(rep_huge_ep_ms["eligible_verified_arm_d_events"], 2, rep_huge_ep_ms)
            self.assertEqual(rep_huge_ep_ms["unassisted_reproduced_events"], 1, rep_huge_ep_ms)
            self.assertEqual(len(rep_huge_ep_ms["invalid_arm_e_details"]), 1, rep_huge_ep_ms)
            self.assertEqual(rep_huge_ep_ms["invalid_arm_e_details"][0]["eventId"], "incident-01", rep_huge_ep_ms)

            # Coexisting unrelated 5000-digit bucket in `arm_e_tainted_milestone_ids` also NEVER crashes!
            rep_huge_ep_taint = evaluate_detachment_reproduction(
                arm_d_events=arm_d_r15_scoped,
                arm_e_attempts=[repro_direct_r12],
                arm_d_summaries_by_session={("r", "s", "m13-sess-1"): _clean_summary()},
                arm_e_summaries_by_trajectory={"arm-e-traj-1": _clean_summary()},
                arm_e_turns_by_trajectory={"arm-e-traj-1": [repro_direct_r12["turn"]]},
                arm_e_tainted_milestone_ids={huge_ep_bucket_key: {"arm-e-ms-s20"}},
                run_id="r",
                scenario_id="s",
            )
            self.assertEqual(rep_huge_ep_taint["unassisted_reproduced_events"], 1, rep_huge_ep_taint)

            # (c) Directory mode `arm_e_turns.jsonl` wrapper scope & `trajectoryId` reconciliation (`P1-07`):
            # Outer wrapper declaring `runId="run-OTHER"`, `runId=None`, conflicting with inner `turn["runId"]`,
            # OR inner `turn["trajectoryId"]="arm-e-traj-OTHER"` conflicting with wrapper `trajectoryId` MUST ALL be rejected (`stream_c == 0`)!
            repro_no_inline_turn = copy.deepcopy(repro_disk)
            repro_no_inline_turn.pop("turn", None)
            (sc1 / "detached_reproductions.jsonl").write_text(json.dumps(repro_no_inline_turn, ensure_ascii=False) + "\n", encoding="utf-8")
            # Positive baseline without inline turn passes!
            (sc1 / "arm_e_turns.jsonl").write_text(
                json.dumps({"trajectoryId": "arm-e-traj-1", "turn": repro_disk["turn"]}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            res_wrap_ok = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r12_wrap_ok", scenario_id="match-01")
            self.assertEqual(res_wrap_ok["stream_c_reproduction_sft_count"], 1, res_wrap_ok)

            inner_with_dir_run = copy.deepcopy(repro_disk["turn"])
            inner_with_dir_run["runId"] = run_dir.name
            inner_with_conflict_tid = copy.deepcopy(repro_disk["turn"])
            inner_with_conflict_tid["trajectoryId"] = "arm-e-traj-OTHER"
            for tag_wr, wrap_row, exp_err_wr in (
                ("other_run_wrap", {"trajectoryId": "arm-e-traj-1", "runId": "run-OTHER", "turn": repro_disk["turn"]}, "arm_e_invalid_or_conflicting_run_or_scenario_id"),
                ("none_run_wrap", {"trajectoryId": "arm-e-traj-1", "runId": None, "turn": repro_disk["turn"]}, "arm_e_invalid_or_conflicting_run_or_scenario_id"),
                ("conflict_wrap_vs_inner", {"trajectoryId": "arm-e-traj-1", "runId": "run-OTHER", "turn": inner_with_dir_run}, "arm_e_invalid_or_conflicting_run_or_scenario_id"),
                ("conflict_traj_id", {"trajectoryId": "arm-e-traj-1", "turn": inner_with_conflict_tid}, "arm_e_trajectory_id_conflict"),
            ):
                (sc1 / "arm_e_turns.jsonl").write_text(json.dumps(wrap_row, ensure_ascii=False) + "\n", encoding="utf-8")
                res_wrap_bad = load_and_export_epistemic_run_dir(run_dir, root / f"out_dir_r12_wrap_{tag_wr}", scenario_id="match-01")
                self.assertEqual(res_wrap_bad["stream_c_reproduction_sft_count"], 0, f"wrap {tag_wr}: {res_wrap_bad}")
                self.assertTrue(
                    any(exp_err_wr in str(d.get("detail")) for d in res_wrap_bad["rejected_details"]),
                    f"wrap {tag_wr}: {res_wrap_bad['rejected_details']}",
                )
            # Restore clean files for subsequent assertions!
            (sc1 / "detached_reproductions.jsonl").write_text(json.dumps(repro_disk, ensure_ascii=False) + "\n", encoding="utf-8")
            (sc1 / "arm_e_turns.jsonl").write_text(
                json.dumps({"trajectoryId": "arm-e-traj-1", "turn": repro_disk["turn"]}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            # R9 P1-07 Micro-Edge B: Two duplicate step-11 unreferenced Arm D turns in `sft_raw_turns.jsonl` (BOTH dropped by outer step dedup!),
            # where one carries `verifiedMilestoneId="arm-e-ms-s20"` -> derived Arm D MUST STILL capture it BEFORE dedup and reject Arm E!
            (sc1 / "arm_e_milestones.jsonl").write_text(
                json.dumps(repro_disk["reproductionProof"]["independentMilestone"], ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            t11_dup_a = _make_turn(step_index=11, img_path=img, receipt_id="disp-s11-dup-a", verifiedMilestoneId="arm-e-ms-s20")
            t11_dup_b = _make_turn(step_index=11, img_path=img, receipt_id="disp-s11-dup-b")
            (sc1 / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in (t10, t11_dup_a, t11_dup_b, t12)) + "\n",
                encoding="utf-8",
            )
            res_dir_raw_turn_ov = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r9_raw_turn_ov", scenario_id="match-01")
            self.assertEqual(res_dir_raw_turn_ov["stream_c_reproduction_sft_count"], 0, res_dir_raw_turn_ov)
            self.assertTrue(
                any("arm-e-ms-s20" in str(d.get("detail")) or "arm_e_reuses_arm_d_milestone_id" in str(d.get("detail")) for d in res_dir_raw_turn_ov["rejected_details"]),
                res_dir_raw_turn_ov["rejected_details"],
            )

            # R19 P0 & P1 #2 Directory-Mode Duplicate-Key Input & Corrupt Summary Regression Suite:
            # First restore clean baseline files and verify positive baseline (`stream_a == 1`, `stream_b == 1`, `stream_c == 1`)!
            (sc1 / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in (t10, t12)) + "\n",
                encoding="utf-8",
            )
            (sc1 / "arm_e_milestones.jsonl").write_text(
                json.dumps(repro_disk["reproductionProof"]["independentMilestone"], ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (sc1 / "arm_e_recovery_events.jsonl").write_text(
                json.dumps(repro_disk["reproductionProof"]["independentRecoveryEvent"], ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (sc1 / "match-summary.json").write_text(json.dumps(_clean_summary()), encoding="utf-8")
            if (sc1 / "arm_d_summaries.json").exists():
                (sc1 / "arm_d_summaries.json").unlink()
            res_r19_clean = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r19_clean", scenario_id="match-01")
            self.assertEqual(res_r19_clean["stream_a_sft_count"], 1, res_r19_clean)
            self.assertEqual(res_r19_clean["stream_b_detached_count"], 1, res_r19_clean)
            self.assertEqual(res_r19_clean["stream_c_reproduction_sft_count"], 1, res_r19_clean)

            # (P0-a) Duplicate `"tool"` key on historical step-11 turn carrying `QZXV731` MUST NOT drop `QZXV731` from quarantine!
            t11_qzx = _make_turn(
                step_index=11,
                img_path=img,
                receipt_id="disp-s11-qzx",
                wm_digest="[External Evidence]:\n[epistemic.search] QZXV731",
            )
            t11_qzx_raw = json.dumps(t11_qzx, ensure_ascii=False)
            self.assertTrue(t11_qzx_raw.endswith("}"))
            t11_qzx_dup_raw = t11_qzx_raw[:-1] + ', "tool": "epistemic.search", "tool": "dup_tool"}'
            t12_leak_qzx = copy.deepcopy(t12)
            t12_leak_qzx["effectiveGoal"] = "按历史线索 QZXV731 继续推进当前区域。"
            (sc1 / "sft_raw_turns.jsonl").write_text(
                json.dumps(t10, ensure_ascii=False) + "\n" + t11_qzx_dup_raw + "\n" + json.dumps(t12_leak_qzx, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            res_r19_dup_turn = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r19_dup_turn", scenario_id="match-01")
            self.assertEqual(res_r19_dup_turn["stream_b_detached_count"], 0, res_r19_dup_turn)
            self.assertEqual(res_r19_dup_turn["total_emitted"], 0, res_r19_dup_turn)
            self.assertTrue(
                any("qzxv731" in str(d.get("detail")).lower() for d in res_r19_dup_turn["rejected_details"]),
                res_r19_dup_turn["rejected_details"],
            )

            # Unrecoverable broken JSON syntax in `sft_raw_turns.jsonl` MUST fail closed the entire batch (`status == "corrupt_input_failed"`, `total_emitted == 0`)!
            (sc1 / "sft_raw_turns.jsonl").write_text(
                json.dumps(t10, ensure_ascii=False) + "\n{broken_json_line\n" + json.dumps(t12, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            res_r19_broken = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r19_broken", scenario_id="match-01")
            self.assertEqual(res_r19_broken["status"], "corrupt_input_failed", res_r19_broken)
            self.assertEqual(res_r19_broken["total_emitted"], 0, res_r19_broken)
            self.assertEqual(res_r19_broken["stream_a_sft_count"], 0, res_r19_broken)
            self.assertEqual(res_r19_broken["stream_b_detached_count"], 0, res_r19_broken)
            self.assertEqual(res_r19_broken["stream_c_reproduction_sft_count"], 0, res_r19_broken)

            # Restore clean `sft_raw_turns.jsonl`
            (sc1 / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in (t10, t12)) + "\n",
                encoding="utf-8",
            )

            # (P0-b) Duplicate `"verified"` key (`"verified": 1, "verified": true`) in `arm_e_milestones.jsonl` MUST NOT vanish and fall back to inline milestone!
            ms_e_raw = json.dumps(repro_disk["reproductionProof"]["independentMilestone"], ensure_ascii=False)
            self.assertIn('"verified": true', ms_e_raw)
            ms_e_dup_raw = ms_e_raw.replace('"verified": true', '"verified": 1, "verified": true', 1)
            (sc1 / "arm_e_milestones.jsonl").write_text(ms_e_dup_raw + "\n", encoding="utf-8")
            res_r19_dup_ms = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r19_dup_ms", scenario_id="match-01")
            self.assertEqual(res_r19_dup_ms["stream_c_reproduction_sft_count"], 0, res_r19_dup_ms)

            # Restore clean `arm_e_milestones.jsonl`
            (sc1 / "arm_e_milestones.jsonl").write_text(ms_e_raw + "\n", encoding="utf-8")

            # (P0-c) Duplicate `"rating"` key (`"rating": "R1", "rating": "R3+"`) in `arm_e_recovery_events.jsonl` MUST NOT vanish and fall back to inline recovery!
            rec_e_raw = json.dumps(repro_disk["reproductionProof"]["independentRecoveryEvent"], ensure_ascii=False)
            self.assertIn('"rating": "R3+"', rec_e_raw)
            rec_e_dup_raw = rec_e_raw.replace('"rating": "R3+"', '"rating": "R1", "rating": "R3+"', 1)
            (sc1 / "arm_e_recovery_events.jsonl").write_text(rec_e_dup_raw + "\n", encoding="utf-8")
            res_r19_dup_rec = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r19_dup_rec", scenario_id="match-01")
            self.assertEqual(res_r19_dup_rec["stream_c_reproduction_sft_count"], 0, res_r19_dup_rec)

            # Restore clean `arm_e_recovery_events.jsonl`
            (sc1 / "arm_e_recovery_events.jsonl").write_text(rec_e_raw + "\n", encoding="utf-8")

            # (P1 #2) Duplicate `"auditRejections"` key in `arm_d_summaries.json` (`1` shadowed by `0`) while `match-summary.json` is clean `0/0`
            # MUST block fallback to `match-summary.json` and emit `0` rows across ALL streams!
            (sc1 / "arm_d_summaries.json").write_text(
                '{"m13-sess-1": {"illegalActionLoops": 0, "auditRejections": 1, "auditRejections": 0}}\n',
                encoding="utf-8",
            )
            res_r19_dup_sum = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r19_dup_sum", scenario_id="match-01")
            self.assertEqual(res_r19_dup_sum["stream_a_sft_count"], 0, res_r19_dup_sum)
            self.assertEqual(res_r19_dup_sum["stream_b_detached_count"], 0, res_r19_dup_sum)
            self.assertEqual(res_r19_dup_sum["stream_c_reproduction_sft_count"], 0, res_r19_dup_sum)
            self.assertEqual(res_r19_dup_sum["total_emitted"], 0, res_r19_dup_sum)
            self.assertFalse(res_r19_dup_sum["run_dual_zero_quality_ok"], res_r19_dup_sum)
            (sc1 / "arm_d_summaries.json").unlink()

            # R20 P0-01, P0-02, P1-01, P1-02, P1-04, P2-01 Directory-Mode Single-Variable Regression Suite:
            # (R20 P0-01) Whitespace-padded run directory `" run_dir_r6"` with omitted `runId` MUST share identical canonical 4-tuples
            # across corrupt quarantine extraction, `corrupt_input_scopes`, hydration, and `export_epistemic_flywheel_streams`!
            ws_run_dir = root / " run_dir_r6"
            shutil.copytree(run_dir, ws_run_dir)
            ws_sc1 = ws_run_dir / "match-01"
            res_r20_ws_clean = load_and_export_epistemic_run_dir(ws_run_dir, root / "out_dir_r20_ws_clean", scenario_id="match-01")
            self.assertEqual(res_r20_ws_clean["run_id"], "run_dir_r6", res_r20_ws_clean)
            self.assertEqual(res_r20_ws_clean["stream_a_sft_count"], 1, res_r20_ws_clean)
            self.assertEqual(res_r20_ws_clean["stream_b_detached_count"], 1, res_r20_ws_clean)
            self.assertEqual(res_r20_ws_clean["stream_c_reproduction_sft_count"], 1, res_r20_ws_clean)

            (ws_sc1 / "sft_raw_turns.jsonl").write_text(
                json.dumps(t10, ensure_ascii=False) + "\n" + t11_qzx_dup_raw + "\n" + json.dumps(t12_leak_qzx, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            res_r20_ws_dup = load_and_export_epistemic_run_dir(ws_run_dir, root / "out_dir_r20_ws_dup", scenario_id="match-01")
            self.assertEqual(res_r20_ws_dup["stream_b_detached_count"], 0, res_r20_ws_dup)
            self.assertEqual(res_r20_ws_dup["total_emitted"], 0, res_r20_ws_dup)
            self.assertTrue(
                any("qzxv731" in str(d.get("detail")).lower() for d in res_r20_ws_dup["rejected_details"]),
                res_r20_ws_dup["rejected_details"],
            )

            # (R20 P0-02) Nested duplicate `dispatchReceipt.receiptId` on `"tl-other"` in BOTH orders (`dispatch-s12` first AND second)
            # MUST capture `"dispatch-s12"` BEFORE dict folding and taint main timeline proof (`stream_b == 0`, `stream_c == 0`)!
            for nested_ord_tag, nested_rcpt_json in (
                ("target_first", '{"receiptId": "dispatch-s12", "receiptId": "other"}'),
                ("target_second", '{"receiptId": "other", "receiptId": "dispatch-s12"}'),
            ):
                t_other_tl_raw = (
                    '{"stepIndex": 11, "sessionId": "m13-sess-1", "timelineId": "tl-other", "timelineEpoch": 0, '
                    '"dispatchReceiptId": "other", "dispatchReceipt": ' + nested_rcpt_json + "}"
                )
                (sc1 / "sft_raw_turns.jsonl").write_text(
                    json.dumps(t10, ensure_ascii=False) + "\n" + json.dumps(t12, ensure_ascii=False) + "\n" + t_other_tl_raw + "\n",
                    encoding="utf-8",
                )
                res_r20_nested_rid = load_and_export_epistemic_run_dir(run_dir, root / f"out_dir_r20_nested_rid_{nested_ord_tag}", scenario_id="match-01")
                self.assertEqual(res_r20_nested_rid["stream_b_detached_count"], 0, f"{nested_ord_tag}: {res_r20_nested_rid}")
                self.assertEqual(res_r20_nested_rid["stream_c_reproduction_sft_count"], 0, f"{nested_ord_tag}: {res_r20_nested_rid}")
                self.assertGreaterEqual(
                    res_r20_nested_rid["stats"].get("index_rejected:duplicate_dispatch_receipt_ids", 0),
                    1,
                    f"{nested_ord_tag}: {res_r20_nested_rid}",
                )

            # (R20 P1-02) Cross-run corrupt/dup-key turn carrying explicit `"runId": "other-run"` AND `"dispatch-s12"`
            # MUST NOT poison current run's valid proof (`stream_a == 1`, `stream_b == 1`, `stream_c == 1`)!
            t_other_run_dup_raw = (
                '{"stepIndex": 11, "runId": "other-run", "sessionId": "m13-sess-1", "timelineId": "tl-other", "timelineEpoch": 0, '
                '"dispatchReceiptId": "other", "dispatchReceipt": {"receiptId": "dispatch-s12", "receiptId": "other"}}'
            )
            (sc1 / "sft_raw_turns.jsonl").write_text(
                json.dumps(t10, ensure_ascii=False) + "\n" + json.dumps(t12, ensure_ascii=False) + "\n" + t_other_run_dup_raw + "\n",
                encoding="utf-8",
            )
            res_r20_xrun_iso = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r20_xrun_iso", scenario_id="match-01")
            self.assertEqual(res_r20_xrun_iso["stream_a_sft_count"], 1, res_r20_xrun_iso)
            self.assertEqual(res_r20_xrun_iso["stream_b_detached_count"], 1, res_r20_xrun_iso)
            self.assertEqual(res_r20_xrun_iso["stream_c_reproduction_sft_count"], 1, res_r20_xrun_iso)

            # (R20 P1-01) Directory multi-session: Session 2 has ONLY a corrupt/dup-key turn (`sessionId="m13-sess-2"`)
            # alongside clean `sessionId`-less `match-summary.json` -> MUST enter `distinct_raw_sessions_set` and block auto-binding to Session 1!
            t_sess2_dup_raw = (
                '{"stepIndex": 5, "sessionId": "m13-sess-2", "timelineId": "tl-s2", "timelineEpoch": 0, '
                '"tool": "a", "tool": "b"}'
            )
            (sc1 / "sft_raw_turns.jsonl").write_text(
                json.dumps(t10, ensure_ascii=False) + "\n" + json.dumps(t12, ensure_ascii=False) + "\n" + t_sess2_dup_raw + "\n",
                encoding="utf-8",
            )
            (sc1 / "match-summary.json").write_text(json.dumps(_clean_summary()), encoding="utf-8")
            res_r20_s2_autobind = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r20_s2_autobind", scenario_id="match-01")
            self.assertEqual(res_r20_s2_autobind["stream_a_sft_count"], 0, res_r20_s2_autobind)
            self.assertEqual(res_r20_s2_autobind["stream_b_detached_count"], 0, res_r20_s2_autobind)
            self.assertEqual(res_r20_s2_autobind["stream_c_reproduction_sft_count"], 0, res_r20_s2_autobind)
            self.assertEqual(res_r20_s2_autobind["total_emitted"], 0, res_r20_s2_autobind)
            # Explicit `sessionId: "m13-sess-1"` on `match-summary.json` binds ONLY Session 1 cleanly (Session 2 stays quarantined)!
            (sc1 / "match-summary.json").write_text(json.dumps(_clean_summary(sessionId="m13-sess-1")), encoding="utf-8")
            res_r20_s1_explicit = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r20_s1_explicit", scenario_id="match-01")
            self.assertEqual(res_r20_s1_explicit["stream_a_sft_count"], 1, res_r20_s1_explicit)
            self.assertEqual(res_r20_s1_explicit["stream_b_detached_count"], 1, res_r20_s1_explicit)

            # Restore clean `sft_raw_turns.jsonl` & `match-summary.json`
            (sc1 / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in (t10, t12)) + "\n",
                encoding="utf-8",
            )
            (sc1 / "match-summary.json").write_text(json.dumps(_clean_summary()), encoding="utf-8")

            # (R20 P1-04) Non-standard JSON constants (`NaN`, `Infinity`, `-Infinity`) in `arm_d_summaries.json` alongside clean `match-summary.json`
            # MUST be rejected via `parse_constant` as corrupt summary (`total_emitted == 0`, `run_dual_zero_quality_ok is False`)!
            for const_tag, bad_const_json in (
                ("nan", '{"unused": NaN}\n'),
                ("inf", '{"unused": Infinity}\n'),
                ("neg_inf", '{"unused": -Infinity}\n'),
            ):
                (sc1 / "arm_d_summaries.json").write_text(bad_const_json, encoding="utf-8")
                res_r20_const = load_and_export_epistemic_run_dir(run_dir, root / f"out_dir_r20_const_{const_tag}", scenario_id="match-01")
                self.assertEqual(res_r20_const["stream_a_sft_count"], 0, f"{const_tag}: {res_r20_const}")
                self.assertEqual(res_r20_const["stream_b_detached_count"], 0, f"{const_tag}: {res_r20_const}")
                self.assertEqual(res_r20_const["stream_c_reproduction_sft_count"], 0, f"{const_tag}: {res_r20_const}")
                self.assertEqual(res_r20_const["total_emitted"], 0, f"{const_tag}: {res_r20_const}")
                self.assertFalse(res_r20_const["run_dual_zero_quality_ok"], f"{const_tag}: {res_r20_const}")
            (sc1 / "arm_d_summaries.json").unlink()

            # (R20 P2-01) `_read_jsonl_dicts` ALWAYS returns `(rows, corrupt)` with NO silent-drop default, and `_load_scenario_scoped_jsonl` is removed!
            self.assertNotIn("return_corrupt", inspect.signature(_read_jsonl_dicts).parameters)
            self.assertFalse(hasattr(_ecf_mod, "_load_scenario_scoped_jsonl"))

            # R21 P0-A, P1-A, P1-B Directory-Mode Single-Variable Regression Suite:
            clean_proofs_text = (sc1 / "knowledge_verification_proofs.jsonl").read_text(encoding="utf-8")

            # (R21 P0-A) Corrupt proof on `tl-other` with nested `verifiedMilestone` / `recoveryEvent` targeting `tl-main`
            # MUST execute object-level bidirectional taint on BOTH `tl-other@ep0` AND `tl-main@ep0` in BOTH dup-key orders!
            for ms_ord_tag, dup_ver_frag in (
                ("false_then_true", '"verified": false, "verified": true'),
                ("true_then_false", '"verified": true, "verified": false'),
            ):
                bad_prf_ms_line = (
                    '{"proofId": "proof-other", "hypothesisId": "hyp-other", "sessionId": "m13-sess-1", '
                    '"timelineId": "tl-other", "timelineEpoch": 0, '
                    '"verifiedMilestone": {"milestoneId": "ms-loc-01-open", "sessionId": "m13-sess-1", '
                    '"timelineId": "tl-main", "timelineEpoch": 0, ' + dup_ver_frag + "}}"
                )
                (sc1 / "knowledge_verification_proofs.jsonl").write_text(
                    clean_proofs_text + bad_prf_ms_line + "\n",
                    encoding="utf-8",
                )
                res_p0a_ms = load_and_export_epistemic_run_dir(run_dir, root / f"out_dir_r21_p0a_ms_{ms_ord_tag}", scenario_id="match-01")
                self.assertEqual(res_p0a_ms["stream_b_detached_count"], 0, f"p0a_ms/{ms_ord_tag}: {res_p0a_ms}")
                self.assertEqual(res_p0a_ms["stream_c_reproduction_sft_count"], 0, f"p0a_ms/{ms_ord_tag}: {res_p0a_ms}")

            for rec_ord_tag, dup_rat_frag in (
                ("r1_then_r3", '"rating": "R1", "rating": "R3+"'),
                ("r3_then_r1", '"rating": "R3+", "rating": "R1"'),
            ):
                bad_prf_rec_line = (
                    '{"proofId": "proof-other-rec", "hypothesisId": "hyp-other-rec", "sessionId": "m13-sess-1", '
                    '"timelineId": "tl-other", "timelineEpoch": 0, '
                    '"recoveryEvent": {"recoveryEventId": "rec-s12", "sessionId": "m13-sess-1", '
                    '"timelineId": "tl-main", "timelineEpoch": 0, ' + dup_rat_frag + "}}"
                )
                (sc1 / "knowledge_verification_proofs.jsonl").write_text(
                    clean_proofs_text + bad_prf_rec_line + "\n",
                    encoding="utf-8",
                )
                res_p0a_rec = load_and_export_epistemic_run_dir(run_dir, root / f"out_dir_r21_p0a_rec_{rec_ord_tag}", scenario_id="match-01")
                self.assertEqual(res_p0a_rec["stream_b_detached_count"], 0, f"p0a_rec/{rec_ord_tag}: {res_p0a_rec}")
                self.assertEqual(res_p0a_rec["stream_c_reproduction_sft_count"], 0, f"p0a_rec/{rec_ord_tag}: {res_p0a_rec}")
            # Restore clean `knowledge_verification_proofs.jsonl`
            (sc1 / "knowledge_verification_proofs.jsonl").write_text(clean_proofs_text, encoding="utf-8")

            # (R21 P1-A) Nested receipt object declaring duplicate conflicting `sessionId` (`m13-sess-2` & `m13-sess-1`) with independent receipt ID
            # MUST block `sessionId`-less `match-summary.json` auto-binding to Session 1!
            t_nested_sid_dup = (
                '{"stepIndex": 11, "sessionId": "m13-sess-1", "timelineId": "tl-other", "timelineEpoch": 0, '
                '"dispatchReceiptId": "other-independent-rid", '
                '"dispatchReceipt": {"receiptId": "other-independent-rid", "sessionId": "m13-sess-2", "sessionId": "m13-sess-1"}}'
            )
            (sc1 / "sft_raw_turns.jsonl").write_text(
                json.dumps(t10, ensure_ascii=False) + "\n" + json.dumps(t12, ensure_ascii=False) + "\n" + t_nested_sid_dup + "\n",
                encoding="utf-8",
            )
            (sc1 / "match-summary.json").write_text(json.dumps(_clean_summary()), encoding="utf-8")
            res_p1a_nested_sid = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r21_p1a_nested_sid", scenario_id="match-01")
            self.assertEqual(res_p1a_nested_sid["stream_a_sft_count"], 0, res_p1a_nested_sid)
            self.assertEqual(res_p1a_nested_sid["stream_b_detached_count"], 0, res_p1a_nested_sid)
            self.assertEqual(res_p1a_nested_sid["stream_c_reproduction_sft_count"], 0, res_p1a_nested_sid)
            self.assertEqual(res_p1a_nested_sid["total_emitted"], 0, res_p1a_nested_sid)

            # (R21 P1-B-1) Duplicate IDENTICAL foreign `"runId": "other-run", "runId": "other-run"` carrying `"dispatch-s12"`
            # yields distinct set `{"other-run"}` (size 1 -> unambiguous foreign) and MUST keep current run `1/1/1`!
            t_dup_same_foreign_run = (
                '{"stepIndex": 11, "runId": "other-run", "runId": "other-run", "sessionId": "m13-sess-1", '
                '"timelineId": "tl-other", "timelineEpoch": 0, "dispatchReceiptId": "dispatch-s12"}'
            )
            (sc1 / "sft_raw_turns.jsonl").write_text(
                json.dumps(t10, ensure_ascii=False) + "\n" + json.dumps(t12, ensure_ascii=False) + "\n" + t_dup_same_foreign_run + "\n",
                encoding="utf-8",
            )
            res_p1b_same_frun = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r21_p1b_same_frun", scenario_id="match-01")
            self.assertEqual(res_p1b_same_frun["stream_a_sft_count"], 1, res_p1b_same_frun)
            self.assertEqual(res_p1b_same_frun["stream_b_detached_count"], 1, res_p1b_same_frun)
            self.assertEqual(res_p1b_same_frun["stream_c_reproduction_sft_count"], 1, res_p1b_same_frun)

            # (R21 P1-B-2) Partial-scope corrupt Session 2 turn (missing `timelineId`) MUST NOT trigger whole-batch abort:
            # blocks `sessionId`-less auto-binding, while unrelated clean Session 1 with explicit `sessionId` summary SURVIVES (`1/1/1`)!
            t_s2_missing_tl = '{"stepIndex": 5, "sessionId": "m13-sess-2", "tool": "a", "tool": "b"}'
            (sc1 / "sft_raw_turns.jsonl").write_text(
                json.dumps(t10, ensure_ascii=False) + "\n" + json.dumps(t12, ensure_ascii=False) + "\n" + t_s2_missing_tl + "\n",
                encoding="utf-8",
            )
            (sc1 / "match-summary.json").write_text(json.dumps(_clean_summary()), encoding="utf-8")
            res_p1b_s2_unscoped_sum = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r21_p1b_s2_unscoped", scenario_id="match-01")
            self.assertNotEqual(res_p1b_s2_unscoped_sum["status"], "corrupt_input_failed", res_p1b_s2_unscoped_sum)
            self.assertEqual(res_p1b_s2_unscoped_sum["total_emitted"], 0, res_p1b_s2_unscoped_sum)

            (sc1 / "match-summary.json").write_text(json.dumps(_clean_summary(sessionId="m13-sess-1")), encoding="utf-8")
            res_p1b_s1_survives = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r21_p1b_s1_survives", scenario_id="match-01")
            self.assertEqual(res_p1b_s1_survives["stream_a_sft_count"], 1, res_p1b_s1_survives)
            self.assertEqual(res_p1b_s1_survives["stream_b_detached_count"], 1, res_p1b_s1_survives)
            self.assertEqual(res_p1b_s1_survives["stream_c_reproduction_sft_count"], 1, res_p1b_s1_survives)

            # (R21 P1-B-3) Corrupt turn on `tl-other` missing `sessionId` reaches `F8020` (no premature whole-batch abort!):
            # blocks `sessionId`-less auto-binding (`total_emitted == 0`), while explicit `sessionId="m13-sess-1"` preserves `tl-main` (`1/1/1`)!
            t_tl_other_no_sid = '{"stepIndex": 5, "timelineId": "tl-other", "timelineEpoch": 0, "tool": "a", "tool": "b"}'
            (sc1 / "sft_raw_turns.jsonl").write_text(
                json.dumps(t10, ensure_ascii=False) + "\n" + json.dumps(t12, ensure_ascii=False) + "\n" + t_tl_other_no_sid + "\n",
                encoding="utf-8",
            )
            (sc1 / "match-summary.json").write_text(json.dumps(_clean_summary()), encoding="utf-8")
            res_p1b_nosid_auto = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r21_p1b_nosid_auto", scenario_id="match-01")
            self.assertNotEqual(res_p1b_nosid_auto["status"], "corrupt_input_failed", res_p1b_nosid_auto)
            self.assertEqual(res_p1b_nosid_auto["total_emitted"], 0, res_p1b_nosid_auto)

            (sc1 / "match-summary.json").write_text(json.dumps(_clean_summary(sessionId="m13-sess-1")), encoding="utf-8")
            res_p1b_nosid_explicit = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r21_p1b_nosid_exp", scenario_id="match-01")
            self.assertEqual(res_p1b_nosid_explicit["stream_a_sft_count"], 1, res_p1b_nosid_explicit)
            self.assertEqual(res_p1b_nosid_explicit["stream_b_detached_count"], 1, res_p1b_nosid_explicit)
            self.assertEqual(res_p1b_nosid_explicit["stream_c_reproduction_sft_count"], 1, res_p1b_nosid_explicit)

            # Restore clean baseline files
            (sc1 / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in (t10, t12)) + "\n",
                encoding="utf-8",
            )
            (sc1 / "match-summary.json").write_text(json.dumps(_clean_summary()), encoding="utf-8")

            # R22 P0-A, P0-B (dup origin), P1-A (clean JSON nested sessionId), P1-B (root shared, finite candidate set, Arm E partial taint):
            # (R22 P0-A) Inline foreign `runId`/`scenarioId` inside a current-run corrupt/dup-key proof MUST STILL taint BOTH outer AND inline `tl-main@ep0`,
            # while leaving an unrelated 3rd clean trajectory (`tl-third@ep0`) completely untouched (`1` emitted)!
            t10_s3 = _make_turn(step_index=10, img_path=img, session_id="m13-sess-1", timeline_id="tl-third", receipt_id="disp-s10-t3")
            t12_s3 = _make_turn(step_index=12, img_path=img, session_id="m13-sess-1", timeline_id="tl-third", probe_hypothesis_id="hyp-third-1", receipt_id="disp-s12-t3")
            inc_s3 = _make_valid_incident(incident_id="inc-third", session_id="m13-sess-1", timeline_id="tl-third")
            hyp_s3 = _make_valid_hypothesis(hypothesis_id="hyp-third-1", incident_id="inc-third", session_id="m13-sess-1", timeline_id="tl-third")
            prf_s3 = _make_valid_proof(
                proof_id="proof-third-1",
                incident_id="inc-third",
                hypothesis_id="hyp-third-1",
                session_id="m13-sess-1",
                timeline_id="tl-third",
                dispatchReceiptRefs=["disp-s12-t3"],
                verifiedMilestone=_make_valid_milestone(milestone_id="ms-third-open", incident_id="inc-third", impasse_sig="fp:inc-third", session_id="m13-sess-1", timeline_id="tl-third"),
                recoveryEvent=_make_valid_recovery_event(recovery_event_id="rec-third-s12", incident_id="inc-third", impasse_sig="fp:inc-third", session_id="m13-sess-1", timeline_id="tl-third"),
                verifiedMilestoneId="ms-third-open",
                recoveryEventId="rec-third-s12",
            )
            clean_inc_text = (sc1 / "epistemic_incidents.jsonl").read_text(encoding="utf-8")
            clean_hyp_text = (sc1 / "epistemic_hypotheses.jsonl").read_text(encoding="utf-8")
            (sc1 / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in (t10, t12, t10_s3, t12_s3)) + "\n",
                encoding="utf-8",
            )
            (sc1 / "epistemic_incidents.jsonl").write_text(clean_inc_text + json.dumps(inc_s3, ensure_ascii=False) + "\n", encoding="utf-8")
            (sc1 / "epistemic_hypotheses.jsonl").write_text(clean_hyp_text + json.dumps(hyp_s3, ensure_ascii=False) + "\n", encoding="utf-8")
            # Confirm baseline with BOTH `tl-main` AND `tl-third` emits `stream_b == 2`!
            (sc1 / "knowledge_verification_proofs.jsonl").write_text(clean_proofs_text + json.dumps(prf_s3, ensure_ascii=False) + "\n", encoding="utf-8")
            res_p0a_two_tl = load_and_export_epistemic_run_dir(run_dir, root / "out_dir_r22_p0a_base2", scenario_id="match-01")
            self.assertEqual(res_p0a_two_tl["stream_b_detached_count"], 2, res_p0a_two_tl)

            for foreign_k, foreign_v in (("runId", "other-run"), ("scenarioId", "sc-other")):
                for ms_ord_tag, dup_ver_frag in (
                    ("false_then_true", '"verified": false, "verified": true'),
                    ("true_then_false", '"verified": true, "verified": false'),
                ):
                    bad_inl_ms = (
                        '{"proofId": "proof-other-f", "hypothesisId": "hyp-other-f", "sessionId": "m13-sess-1", '
                        '"timelineId": "tl-other", "timelineEpoch": 0, '
                        f'"verifiedMilestone": {{"milestoneId": "ms-loc-01-open", "{foreign_k}": "{foreign_v}", '
                        '"sessionId": "m13-sess-1", "timelineId": "tl-main", "timelineEpoch": 0, ' + dup_ver_frag + "}}"
                    )
                    (sc1 / "knowledge_verification_proofs.jsonl").write_text(
                        clean_proofs_text + json.dumps(prf_s3, ensure_ascii=False) + "\n" + bad_inl_ms + "\n",
                        encoding="utf-8",
                    )
                    res_f_ms = load_and_export_epistemic_run_dir(run_dir, root / f"out_r22_p0a_ms_{foreign_k}_{ms_ord_tag}", scenario_id="match-01")
                    # `tl-main` MUST be tainted (`stream_c == 0`, `duplicate_tainted_milestone_id:ms-loc-01-open`), while unrelated `tl-third` SURVIVES (`stream_b == 1`)!
                    self.assertEqual(res_f_ms["stream_b_detached_count"], 1, f"ms/{foreign_k}/{ms_ord_tag}: {res_f_ms}")
                    self.assertEqual(res_f_ms["stream_c_reproduction_sft_count"], 0, f"ms/{foreign_k}/{ms_ord_tag}: {res_f_ms}")
                    self.assertTrue(
                        any("duplicate_tainted_milestone_id:ms-loc-01-open" in str(d.get("detail")) for d in res_f_ms["rejected_details"]),
                        f"ms/{foreign_k}/{ms_ord_tag}: {res_f_ms['rejected_details']}",
                    )

                for rec_ord_tag, dup_rat_frag in (
                    ("r1_then_r3", '"rating": "R1", "rating": "R3+"'),
                    ("r3_then_r1", '"rating": "R3+", "rating": "R1"'),
                ):
                    bad_inl_rec = (
                        '{"proofId": "proof-other-rf", "hypothesisId": "hyp-other-rf", "sessionId": "m13-sess-1", '
                        '"timelineId": "tl-other", "timelineEpoch": 0, '
                        f'"recoveryEvent": {{"recoveryEventId": "rec-s12", "{foreign_k}": "{foreign_v}", '
                        '"sessionId": "m13-sess-1", "timelineId": "tl-main", "timelineEpoch": 0, ' + dup_rat_frag + "}}"
                    )
                    (sc1 / "knowledge_verification_proofs.jsonl").write_text(
                        clean_proofs_text + json.dumps(prf_s3, ensure_ascii=False) + "\n" + bad_inl_rec + "\n",
                        encoding="utf-8",
                    )
                    res_f_rec = load_and_export_epistemic_run_dir(run_dir, root / f"out_r22_p0a_rec_{foreign_k}_{rec_ord_tag}", scenario_id="match-01")
                    self.assertEqual(res_f_rec["stream_b_detached_count"], 1, f"rec/{foreign_k}/{rec_ord_tag}: {res_f_rec}")
                    self.assertEqual(res_f_rec["stream_c_reproduction_sft_count"], 0, f"rec/{foreign_k}/{rec_ord_tag}: {res_f_rec}")
                    self.assertTrue(
                        any("duplicate_tainted_recovery_event_id:rec-s12" in str(d.get("detail")) for d in res_f_rec["rejected_details"]),
                        f"rec/{foreign_k}/{rec_ord_tag}: {res_f_rec['rejected_details']}",
                    )

            # (R23 P0-A) Clean JSON vs Duplicate-Key JSON single-omitted-dimension parity (`timelineEpoch` omitted on inline
            # `verifiedMilestone`, `recoveryEvent`, AND `verifiedRecovery` alias!) + explicit Arm D `evaluate_detachment_reproduction` parity:
            # Inline object declares `"timelineId": "tl-main"` and OMITS `"timelineEpoch"` -> inherits ONLY outer `timelineEpoch=0` -> `"tl-main@ep0"`!
            # MUST taint `tl-main@ep0` (`stream_c == 0`) while sparing unrelated 3rd trajectory `tl-third@ep0` (`stream_b == 1`)!
            for kind_tag, field_name, id_key, id_val, clean_tail, dup_tail, exp_err in (
                ("ms_clean_vs_dup", "verifiedMilestone", "milestoneId", "ms-loc-01-open", '"verified": true', '"verified": false, "verified": true', "duplicate_tainted_milestone_id:ms-loc-01-open"),
                ("rec_clean_vs_dup", "recoveryEvent", "recoveryEventId", "rec-s12", '"rating": "R3+"', '"rating": "R1", "rating": "R3+"', "duplicate_tainted_recovery_event_id:rec-s12"),
                ("ver_rec_alias", "verifiedRecovery", "recoveryEventId", "rec-s12", '"rating": "R3+"', '"rating": "R1", "rating": "R3+"', "duplicate_tainted_recovery_event_id:rec-s12"),
            ):
                for mode_tag, tail_frag in (("clean_json", clean_tail), ("dup_key_json", dup_tail)):
                    raw_omit_ep = (
                        '{"proofId": "proof-omit-ep", "hypothesisId": "hyp-omit-ep", "sessionId": "m13-sess-1", '
                        '"timelineId": "tl-other", "timelineEpoch": 0, '
                        f'"{field_name}": {{"runId": "other-run", "sessionId": "m13-sess-1", '
                        f'"timelineId": "tl-main", "{id_key}": "{id_val}", ' + tail_frag + "}}"
                    )
                    (sc1 / "knowledge_verification_proofs.jsonl").write_text(
                        clean_proofs_text + json.dumps(prf_s3, ensure_ascii=False) + "\n" + raw_omit_ep + "\n",
                        encoding="utf-8",
                    )
                    res_omit_ep = load_and_export_epistemic_run_dir(
                        run_dir,
                        root / f"out_r23_p0a_{kind_tag}_{mode_tag}",
                        scenario_id="match-01",
                    )
                    self.assertEqual(res_omit_ep["stream_b_detached_count"], 1, f"{kind_tag}/{mode_tag}: {res_omit_ep}")
                    self.assertEqual(res_omit_ep["stream_c_reproduction_sft_count"], 0, f"{kind_tag}/{mode_tag}: {res_omit_ep}")
                    self.assertTrue(
                        any(exp_err in str(d.get("detail")) for d in res_omit_ep["rejected_details"]),
                        f"{kind_tag}/{mode_tag}: {res_omit_ep['rejected_details']}",
                    )

            # (R24 P0-A-b) Dual recovery ID conflict (`recoveryEventId="rec-other"` + `eventId="rec-s12"`) across BOTH
            # clean JSON AND dup-key JSON on `verifiedRecovery` / `recoveryEvent` -> MUST taint `tl-main@ep0`'s `rec-s12`
            # (`stream_c == 0`), while sparing unrelated 3rd trajectory `tl-third@ep0` (`stream_b == 1`)!
            for dual_fld in ("verifiedRecovery", "recoveryEvent"):
                for dual_mode, tail_f in (("clean_json", '"rating": "R3+"'), ("dup_key_json", '"rating": "R1", "rating": "R3+"')):
                    raw_dual_rec = (
                        '{"proofId": "proof-dual-id", "hypothesisId": "hyp-dual-id", "sessionId": "m13-sess-1", '
                        '"timelineId": "tl-other", "timelineEpoch": 0, '
                        f'"{dual_fld}": {{"timelineId": "tl-main", "recoveryEventId": "rec-other", "eventId": "rec-s12", ' + tail_f + "}}"
                    )
                    (sc1 / "knowledge_verification_proofs.jsonl").write_text(
                        clean_proofs_text + json.dumps(prf_s3, ensure_ascii=False) + "\n" + raw_dual_rec + "\n",
                        encoding="utf-8",
                    )
                    res_dual_r = load_and_export_epistemic_run_dir(
                        run_dir,
                        root / f"out_r24_p0a_dual_{dual_fld}_{dual_mode}",
                        scenario_id="match-01",
                    )
                    self.assertEqual(res_dual_r["stream_b_detached_count"], 1, f"{dual_fld}/{dual_mode}: {res_dual_r}")
                    self.assertEqual(res_dual_r["stream_c_reproduction_sft_count"], 0, f"{dual_fld}/{dual_mode}: {res_dual_r}")
                    self.assertTrue(
                        any("duplicate_tainted_recovery_event_id:rec-s12" in str(d.get("detail")) for d in res_dual_r["rejected_details"]),
                        f"{dual_fld}/{dual_mode}: {res_dual_r['rejected_details']}",
                    )

            # Explicit Arm D `evaluate_detachment_reproduction` parity for omitted `timelineEpoch` on BOTH `verifiedMilestone` AND `verifiedRecovery`!
            prf_main_obj = json.loads(clean_proofs_text.splitlines()[0])
            inc_main_obj = json.loads(clean_inc_text.splitlines()[0])
            hyp_main_obj = json.loads(clean_hyp_text.splitlines()[0])
            for arm_d_tag, arm_d_extra_prf, exp_arm_d_err in (
                (
                    "arm_d_ms_omit_ep",
                    {
                        "proofId": "proof-armd-other",
                        "hypothesisId": "hyp-armd-other",
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-other",
                        "timelineEpoch": 0,
                        "verifiedMilestone": {
                            "runId": "other-run",
                            "sessionId": "m13-sess-1",
                            "timelineId": "tl-main",
                            "milestoneId": "ms-loc-01-open",
                            "verified": True,
                        },
                    },
                    "duplicate_tainted_milestone_id:ms-loc-01-open",
                ),
                (
                    "arm_d_ver_rec_omit_ep",
                    {
                        "proofId": "proof-armd-other-r",
                        "hypothesisId": "hyp-armd-other-r",
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-other",
                        "timelineEpoch": 0,
                        "verifiedRecovery": {
                            "runId": "other-run",
                            "sessionId": "m13-sess-1",
                            "timelineId": "tl-main",
                            "recoveryEventId": "rec-s12",
                            "rating": "R3+",
                        },
                    },
                    "duplicate_tainted_recovery_event_id:rec-s12",
                ),
                (
                    "arm_d_ver_rec_dual_id_conflict",
                    {
                        "proofId": "proof-armd-dual-r",
                        "hypothesisId": "hyp-armd-dual-r",
                        "sessionId": "m13-sess-1",
                        "timelineId": "tl-other",
                        "timelineEpoch": 0,
                        "verifiedRecovery": {
                            "timelineId": "tl-main",
                            "recoveryEventId": "rec-other",
                            "eventId": "rec-s12",
                            "rating": "R3+",
                        },
                    },
                    "duplicate_tainted_recovery_event_id:rec-s12",
                ),
            ):
                rep_armd_p0a = evaluate_detachment_reproduction(
                    arm_d_events=[
                        {
                            "eventId": "inc-main",
                            "gameId": "GAME_ALPHA",
                            "reproductionEligible": True,
                            "incident": inc_main_obj,
                            "hypothesis": hyp_main_obj,
                            "proof": prf_main_obj,
                            "turn": t12,
                            "turns": [t10, t12],
                        },
                        {
                            "eventId": "inc-third",
                            "gameId": "GAME_ALPHA",
                            "reproductionEligible": True,
                            "incident": inc_s3,
                            "hypothesis": hyp_s3,
                            "proof": prf_s3,
                            "turn": t12_s3,
                            "turns": [t10_s3, t12_s3],
                        },
                        {
                            "eventId": "inc-other-conflict",
                            "gameId": "GAME_ALPHA",
                            "reproductionEligible": True,
                            "incident": inc_main_obj,
                            "hypothesis": hyp_main_obj,
                            "proof": arm_d_extra_prf,
                            "turn": t12,
                            "turns": [t10, t12],
                        },
                    ],
                    arm_e_attempts=[],
                    arm_d_summaries_by_session={"m13-sess-1": _clean_summary()},
                )
                # `inc-main` (`tl-main@ep0`) MUST be rejected with taint error, while unrelated `inc-third` (`tl-third@ep0`) stays eligible (`1`)!
                self.assertEqual(rep_armd_p0a["eligible_verified_arm_d_events"], 1, f"{arm_d_tag}: {rep_armd_p0a}")
                self.assertTrue(
                    any(exp_arm_d_err in str(x) for x in rep_armd_p0a["ineligible_arm_d_details"]),
                    f"{arm_d_tag}: {rep_armd_p0a['ineligible_arm_d_details']}",
                )

            # Restore clean 1-timeline files!
            (sc1 / "sft_raw_turns.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in (t10, t12)) + "\n", encoding="utf-8")
            (sc1 / "epistemic_incidents.jsonl").write_text(clean_inc_text, encoding="utf-8")
            (sc1 / "epistemic_hypotheses.jsonl").write_text(clean_hyp_text, encoding="utf-8")
            (sc1 / "knowledge_verification_proofs.jsonl").write_text(clean_proofs_text, encoding="utf-8")

            # (R22 P0-B dup origin in corrupt JSONL) BOTH duplicate `origin` orders inside `memoryNotesWritten[0].provenance`
            # MUST preserve pre-fold `"external_hypothesis"` and quarantine `"QZXV731"`!
            for dup_orig_tag, dup_orig_frag in (
                ("ext_then_game", '"origin": "external_hypothesis", "origin": "game_observation"'),
                ("game_then_ext", '"origin": "game_observation", "origin": "external_hypothesis"'),
            ):
                t11_dup_orig_raw = (
                    '{"stepIndex": 11, "sessionId": "m13-sess-1", "timelineId": "tl-main", "timelineEpoch": 0, '
                    '"memoryNotesWritten": [{"key": "QZXV731", "scope": "general", "fact": "ordinary hint", '
                    '"provenance": {' + dup_orig_frag + "}}]}"
                )
                (sc1 / "sft_raw_turns.jsonl").write_text(
                    json.dumps(t10, ensure_ascii=False) + "\n" + t11_dup_orig_raw + "\n" + json.dumps(t12_leak_qzx, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                res_dup_orig = load_and_export_epistemic_run_dir(run_dir, root / f"out_r22_p0b_dup_orig_{dup_orig_tag}", scenario_id="match-01")
                self.assertEqual(res_dup_orig["stream_b_detached_count"], 0, f"{dup_orig_tag}: {res_dup_orig}")
                self.assertTrue(
                    any("qzxv731" in str(d.get("detail")).lower() for d in res_dup_orig["rejected_details"]),
                    f"{dup_orig_tag}: {res_dup_orig['rejected_details']}",
                )

            # (R23 P0-B shadowed pre-fold dict keys + safe number): `{"extra": {"QZXV731": "ordinary", "code": 73194206}, "extra": {}}`
            # MUST preserve BOTH shadowed dict key `"QZXV731"` AND safe number `"73194206"` in `quarantine_texts`,
            # retain clean positive (`1`/`1`), reject SFT leak (`0`/`0`), AND reject rejected-only DPO leak (`1`/`0`)!
            t11_shadow_key_raw = (
                '{"stepIndex": 11, "sessionId": "m13-sess-1", "timelineId": "tl-main", "timelineEpoch": 0, '
                '"memoryNotesWritten": [{"origin": "external_hypothesis", "key": "ordinary_key", "fact": "ordinary hint", '
                '"extra": {"QZXV731": "ordinary", "code": 73194206}, "extra": {}}]}'
            )
            _sh_obj, _sh_dup, _sh_pairs, _sh_leaves, _sh_nested = _ecf_mod._json_loads_with_audit(t11_shadow_key_raw)
            self.assertTrue(_sh_dup)
            self.assertIn("QZXV731", _sh_leaves, _sh_leaves)
            self.assertIn("73194206", _sh_leaves, _sh_leaves)
            _sh_info = _ecf_mod._analyze_corrupt_jsonl_entry(
                {"top_pairs": _sh_pairs, "dup_text_leaves": _sh_leaves, "nested_id_captures": _sh_nested},
                default_run_id="run_dir_r6",
                default_sc_id="match-01",
                from_local=True,
            )
            self.assertIn("QZXV731", _sh_info["quarantine_texts"], _sh_info["quarantine_texts"])
            self.assertIn("73194206", _sh_info["quarantine_texts"], _sh_info["quarantine_texts"])
            _sh_sc4 = ("run_dir_r6", "match-01", "m13-sess-1", "tl-main@ep0")
            _sh_hyp_bad = _make_valid_hypothesis(
                hypothesis_id="hyp-bad-sh",
                incident_id=inc_main_obj["incidentId"],
                status="falsified",
                probe_step_index=12,
                decision_step_index=12,
                probe_action={"op": "click", "ref": "e2"},
            )
            res_sh_clean_pos = export_epistemic_flywheel_streams(
                turns=[t10, t12],
                incidents=[inc_main_obj],
                hypotheses=[hyp_main_obj, _sh_hyp_bad],
                proofs=[prf_main_obj],
                match_summary=_clean_summary(),
                run_id="run_dir_r6",
                scenario_id="match-01",
                extra_quarantine_texts_by_scope4={_sh_sc4: _sh_info["quarantine_texts"]},
                out_dir=root / "out_r23_p0b_shadow_clean_pos",
            )
            self.assertEqual(res_sh_clean_pos["stream_b_detached_count"], 1, res_sh_clean_pos)
            self.assertEqual(res_sh_clean_pos["stream_b_detached_dpo_count"], 1, res_sh_clean_pos)
            res_sh_sft_leak = export_epistemic_flywheel_streams(
                turns=[t10, t12_leak_qzx],
                incidents=[inc_main_obj],
                hypotheses=[hyp_main_obj, _sh_hyp_bad],
                proofs=[prf_main_obj],
                match_summary=_clean_summary(),
                run_id="run_dir_r6",
                scenario_id="match-01",
                extra_quarantine_texts_by_scope4={_sh_sc4: _sh_info["quarantine_texts"]},
                out_dir=root / "out_r23_p0b_shadow_sft_leak",
            )
            self.assertEqual(res_sh_sft_leak["stream_b_detached_count"], 0, res_sh_sft_leak)
            self.assertEqual(res_sh_sft_leak["stream_b_detached_dpo_count"], 0, res_sh_sft_leak)
            self.assertTrue(
                any("qzxv731" in str(d.get("detail")).lower() for d in res_sh_sft_leak["rejected_details"]),
                res_sh_sft_leak["rejected_details"],
            )
            t12_tb_sh = copy.deepcopy(t12)
            t12_tb_sh["observationBefore"]["elements"].append(
                {
                    "ref": "e3",
                    "source": "dom",
                    "role": "textbox",
                    "name": "输入框",
                    "disabled": False,
                    "readonly": False,
                    "focused": True,
                    "zone": "center_stage",
                    "bbox": {"x": 400, "y": 400, "width": 160, "height": 40},
                }
            )
            _sh_hyp_bad_rj = copy.deepcopy(_sh_hyp_bad)
            _sh_hyp_bad_rj["probeAction"] = {"op": "type", "ref": "e3", "text": "QZXV731"}
            res_sh_rj_only = export_epistemic_flywheel_streams(
                turns=[t10, t12_tb_sh],
                incidents=[inc_main_obj],
                hypotheses=[hyp_main_obj, _sh_hyp_bad_rj],
                proofs=[prf_main_obj],
                match_summary=_clean_summary(),
                run_id="run_dir_r6",
                scenario_id="match-01",
                extra_quarantine_texts_by_scope4={_sh_sc4: _sh_info["quarantine_texts"]},
                out_dir=root / "out_r23_p0b_shadow_rj_only",
            )
            self.assertEqual(res_sh_rj_only["stream_b_detached_count"], 1, res_sh_rj_only)
            self.assertEqual(res_sh_rj_only["stream_b_detached_dpo_count"], 0, res_sh_rj_only)
            self.assertTrue(
                any("qzxv731" in str(d.get("detail")).lower() for d in res_sh_rj_only["rejected_details"]),
                res_sh_rj_only["rejected_details"],
            )

            # (R27 P0-B) Duplicate-key folding inside `provenance` across ALL 3 list fields (`verificationProofIds`,
            # `evidenceRefs`, `derivedFrom`) in BOTH orders (`bad_then_good` & `good_then_bad`) MUST revoke trusted
            # exemption regardless of key order so sibling `key`/`fact` leak `"QZXV731"` enters `quarantine_texts`,
            # keeping clean positive (`1`/`1`), blocking SFT leak (`0`/`0`), and blocking rejected-only DPO leak (`1`/`0`)!
            for r27_meta_k, valid_val_s, bad_val_s, note_orig, extra_prov_s in (
                ("verificationProofIds", '["proof-01"]', '["proof-01", " "]', "verified_external_learning", ""),
                ("evidenceRefs", '["s10"]', '["s10", " "]', "game_observation", ""),
                ("derivedFrom", '["hyp-1"]', '["hyp-1", " "]', "verified_external_learning", '"verificationProofIds": ["proof-01"], '),
            ):
                for dup_ord_tag, dup_pair_frag, key_val, fact_val in (
                    ("bad_then_good_key", f'"{r27_meta_k}": {bad_val_s}, "{r27_meta_k}": {valid_val_s}', "QZXV731", "ordinary hint"),
                    ("good_then_bad_key", f'"{r27_meta_k}": {valid_val_s}, "{r27_meta_k}": {bad_val_s}', "QZXV731", "ordinary hint"),
                    ("bad_then_good_fact", f'"{r27_meta_k}": {bad_val_s}, "{r27_meta_k}": {valid_val_s}', "ordinary_key", "秘密暗号QZXV731"),
                ):
                    t11_r27_dup_prov = (
                        '{"stepIndex": 11, "sessionId": "m13-sess-1", "timelineId": "tl-main", "timelineEpoch": 0, '
                        f'"memoryNotesWritten": [{{"origin": "{note_orig}", "key": "{key_val}", "fact": "{fact_val}", '
                        f'"provenance": {{"origin": "{note_orig}", {extra_prov_s}{dup_pair_frag}}}}}]}}'
                    )
                    _r27_o, _r27_dup, _r27_pairs, _r27_leaves, _r27_nested = _ecf_mod._json_loads_with_audit(t11_r27_dup_prov)
                    self.assertTrue(_r27_dup, f"r27_p0b/{r27_meta_k}/{dup_ord_tag}")
                    _r27_info = _ecf_mod._analyze_corrupt_jsonl_entry(
                        {"top_pairs": _r27_pairs, "dup_text_leaves": _r27_leaves, "nested_id_captures": _r27_nested},
                        default_run_id="run_dir_r6",
                        default_sc_id="match-01",
                        from_local=True,
                    )
                    self.assertTrue(
                        any("QZXV731" in qt for qt in _r27_info["quarantine_texts"]),
                        f"r27_p0b/{r27_meta_k}/{dup_ord_tag}: {_r27_info['quarantine_texts']}",
                    )
                    res_r27_pos = export_epistemic_flywheel_streams(
                        turns=[t10, t12],
                        incidents=[inc_main_obj],
                        hypotheses=[hyp_main_obj, _sh_hyp_bad],
                        proofs=[prf_main_obj],
                        match_summary=_clean_summary(),
                        run_id="run_dir_r6",
                        scenario_id="match-01",
                        extra_quarantine_texts_by_scope4={_sh_sc4: _r27_info["quarantine_texts"]},
                        out_dir=root / f"out_r27_p0b_{r27_meta_k}_{dup_ord_tag}_pos",
                    )
                    self.assertEqual(res_r27_pos["stream_b_detached_count"], 1, f"r27_p0b/{r27_meta_k}/{dup_ord_tag}/pos: {res_r27_pos}")
                    self.assertEqual(res_r27_pos["stream_b_detached_dpo_count"], 1, f"r27_p0b/{r27_meta_k}/{dup_ord_tag}/pos: {res_r27_pos}")
                    res_r27_sft = export_epistemic_flywheel_streams(
                        turns=[t10, t12_leak_qzx],
                        incidents=[inc_main_obj],
                        hypotheses=[hyp_main_obj, _sh_hyp_bad],
                        proofs=[prf_main_obj],
                        match_summary=_clean_summary(),
                        run_id="run_dir_r6",
                        scenario_id="match-01",
                        extra_quarantine_texts_by_scope4={_sh_sc4: _r27_info["quarantine_texts"]},
                        out_dir=root / f"out_r27_p0b_{r27_meta_k}_{dup_ord_tag}_sft",
                    )
                    self.assertEqual(res_r27_sft["stream_b_detached_count"], 0, f"r27_p0b/{r27_meta_k}/{dup_ord_tag}/sft: {res_r27_sft}")
                    self.assertEqual(res_r27_sft["stream_b_detached_dpo_count"], 0, f"r27_p0b/{r27_meta_k}/{dup_ord_tag}/sft: {res_r27_sft}")
                    self.assertTrue(
                        any("qzxv731" in str(d.get("detail")).lower() for d in res_r27_sft["rejected_details"]),
                        f"r27_p0b/{r27_meta_k}/{dup_ord_tag}/sft: {res_r27_sft['rejected_details']}",
                    )
                    res_r27_rj = export_epistemic_flywheel_streams(
                        turns=[t10, t12_tb_sh],
                        incidents=[inc_main_obj],
                        hypotheses=[hyp_main_obj, _sh_hyp_bad_rj],
                        proofs=[prf_main_obj],
                        match_summary=_clean_summary(),
                        run_id="run_dir_r6",
                        scenario_id="match-01",
                        extra_quarantine_texts_by_scope4={_sh_sc4: _r27_info["quarantine_texts"]},
                        out_dir=root / f"out_r27_p0b_{r27_meta_k}_{dup_ord_tag}_rj",
                    )
                    self.assertEqual(res_r27_rj["stream_b_detached_count"], 1, f"r27_p0b/{r27_meta_k}/{dup_ord_tag}/rj: {res_r27_rj}")
                    self.assertEqual(res_r27_rj["stream_b_detached_dpo_count"], 0, f"r27_p0b/{r27_meta_k}/{dup_ord_tag}/rj: {res_r27_rj}")
                    self.assertTrue(
                        any("qzxv731" in str(d.get("detail")).lower() for d in res_r27_rj["rejected_details"]),
                        f"r27_p0b/{r27_meta_k}/{dup_ord_tag}/rj: {res_r27_rj['rejected_details']}",
                    )
            # Clean trusted-note positive control on unrelated duplicate top-level `stepIndex`: ZERO false quarantine leak!
            t11_r27_clean_tr = (
                '{"stepIndex": 11, "stepIndex": 11, "sessionId": "m13-sess-1", "timelineId": "tl-main", "timelineEpoch": 0, '
                '"memoryNotesWritten": [{"origin": "verified_external_learning", "key": "SAFE_TRUSTED_K99", "fact": "SAFE_TRUSTED_F99", '
                '"provenance": {"origin": "verified_external_learning", "verificationProofIds": ["proof-01"]}}]}'
            )
            _, _c_dup, _c_pairs, _c_leaves, _c_nested = _ecf_mod._json_loads_with_audit(t11_r27_clean_tr)
            self.assertTrue(_c_dup)
            _c_info = _ecf_mod._analyze_corrupt_jsonl_entry(
                {"top_pairs": _c_pairs, "dup_text_leaves": _c_leaves, "nested_id_captures": _c_nested},
                default_run_id="run_dir_r6",
                default_sc_id="match-01",
                from_local=True,
            )
            self.assertFalse(any("SAFE_TRUSTED_K99" in qt for qt in _c_info["quarantine_texts"]), _c_info["quarantine_texts"])
            # Directory end-to-end check with shadowed dict key in corrupt JSONL turn:
            (sc1 / "sft_raw_turns.jsonl").write_text(
                json.dumps(t10, ensure_ascii=False) + "\n" + t11_shadow_key_raw + "\n" + json.dumps(t12_leak_qzx, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            res_sh_dir = load_and_export_epistemic_run_dir(run_dir, root / "out_r23_p0b_shadow_dir", scenario_id="match-01")
            self.assertEqual(res_sh_dir["stream_b_detached_count"], 0, res_sh_dir)
            self.assertTrue(
                any("qzxv731" in str(d.get("detail")).lower() for d in res_sh_dir["rejected_details"]),
                res_sh_dir["rejected_details"],
            )

            # (R22 P1-A clean JSON) NO duplicate keys! Clean JSON turn on `tl-other` with nested `dispatchReceipt.sessionId = "m13-sess-2"`
            # MUST block `sessionId`-less `match-summary.json` auto-binding (`total_emitted == 0`), while explicit `sessionId="m13-sess-1"` keeps `tl-main` (`1/1/1`)!
            t_clean_nested_sid = {
                "stepIndex": 11,
                "sessionId": "m13-sess-1",
                "timelineId": "tl-other",
                "timelineEpoch": 0,
                "dispatchReceiptId": "other-clean-rid",
                "dispatchReceipt": {
                    "receiptId": "other-clean-rid",
                    "sessionId": "m13-sess-2",
                },
            }
            (sc1 / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in (t10, t12, t_clean_nested_sid)) + "\n",
                encoding="utf-8",
            )
            (sc1 / "match-summary.json").write_text(json.dumps(_clean_summary()), encoding="utf-8")
            res_p1a_clean_auto = load_and_export_epistemic_run_dir(run_dir, root / "out_r22_p1a_clean_auto", scenario_id="match-01")
            self.assertEqual(res_p1a_clean_auto["total_emitted"], 0, res_p1a_clean_auto)
            (sc1 / "match-summary.json").write_text(json.dumps(_clean_summary(sessionId="m13-sess-1")), encoding="utf-8")
            res_p1a_clean_exp = load_and_export_epistemic_run_dir(run_dir, root / "out_r22_p1a_clean_exp", scenario_id="match-01")
            self.assertEqual(res_p1a_clean_exp["stream_a_sft_count"], 1, res_p1a_clean_exp)
            self.assertEqual(res_p1a_clean_exp["stream_b_detached_count"], 1, res_p1a_clean_exp)
            self.assertEqual(res_p1a_clean_exp["stream_c_reproduction_sft_count"], 1, res_p1a_clean_exp)

            # (R22 P1-B-1) Root shared outcome file (`run_dir/verified_milestones.jsonl`, `from_local=False`) declaring `scenarioId="match-01"`
            # and omitting `runId` with a corrupt Session 2 record MUST inherit `dir_run_id` and preserve clean Session 1 (`1/1/1`)!
            (sc1 / "sft_raw_turns.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in (t10, t12)) + "\n", encoding="utf-8")
            root_ms_s2_dup = (
                '{"milestoneId": "ms-s2-bad", "scenarioId": "match-01", "sessionId": "m13-sess-2", '
                '"timelineId": "tl-s2", "timelineEpoch": 0, "verified": false, "verified": true}'
            )
            (run_dir / "verified_milestones.jsonl").write_text(
                root_ms_s2_dup + "\n",
                encoding="utf-8",
            )
            res_p1b_root_shared = load_and_export_epistemic_run_dir(run_dir, root / "out_r22_p1b_root_shared", scenario_id="match-01")
            self.assertEqual(res_p1b_root_shared["status"], "passed", res_p1b_root_shared)
            self.assertEqual(res_p1b_root_shared["stream_a_sft_count"], 1, res_p1b_root_shared)
            self.assertEqual(res_p1b_root_shared["stream_b_detached_count"], 1, res_p1b_root_shared)
            self.assertEqual(res_p1b_root_shared["stream_c_reproduction_sft_count"], 1, res_p1b_root_shared)
            (run_dir / "verified_milestones.jsonl").unlink()

            # (R22 P1-B-2) Finite duplicate `sessionId` set (`"m13-sess-2"`, `"m13-sess-3"`) on SAME `"timelineId": "tl-main"`
            # MUST match ONLY `{"m13-sess-2", "m13-sess-3"}` (NEVER wildcarding unrelated Session 1 `m13-sess-1` when explicitly bound)!
            t_s2_s3_finite = (
                '{"stepIndex": 5, "sessionId": "m13-sess-2", "sessionId": "m13-sess-3", '
                '"timelineId": "tl-main", "timelineEpoch": 0}'
            )
            (sc1 / "sft_raw_turns.jsonl").write_text(
                json.dumps(t10, ensure_ascii=False) + "\n" + json.dumps(t12, ensure_ascii=False) + "\n" + t_s2_s3_finite + "\n",
                encoding="utf-8",
            )
            (sc1 / "match-summary.json").write_text(json.dumps(_clean_summary(sessionId="m13-sess-1")), encoding="utf-8")
            res_p1b_finite = load_and_export_epistemic_run_dir(run_dir, root / "out_r22_p1b_finite_set", scenario_id="match-01")
            self.assertEqual(res_p1b_finite["stream_a_sft_count"], 1, res_p1b_finite)
            self.assertEqual(res_p1b_finite["stream_b_detached_count"], 1, res_p1b_finite)
            self.assertEqual(res_p1b_finite["stream_c_reproduction_sft_count"], 1, res_p1b_finite)
            (sc1 / "sft_raw_turns.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in (t10, t12)) + "\n", encoding="utf-8")
            (sc1 / "match-summary.json").write_text(json.dumps(_clean_summary()), encoding="utf-8")

            # (R22 P1-B-3) Partial-scope corrupt Arm E record for `arm-e-sess-OTHER` (missing `timelineId`) in BOTH `arm_e_milestones.jsonl`
            # AND `arm_e_recovery_events.jsonl` MUST use scoped partial taint (preserving unrelated `arm-e-sess-1` Stream C == 1)!
            clean_ae_ms_txt = (sc1 / "arm_e_milestones.jsonl").read_text(encoding="utf-8")
            clean_ae_rec_txt = (sc1 / "arm_e_recovery_events.jsonl").read_text(encoding="utf-8")
            (sc1 / "arm_e_milestones.jsonl").write_text(
                clean_ae_ms_txt + '{"sessionId": "arm-e-sess-OTHER", "milestoneId": "ms-ae-other-bad", "verified": false, "verified": true}\n',
                encoding="utf-8",
            )
            res_p1b_ae_ms = load_and_export_epistemic_run_dir(run_dir, root / "out_r22_p1b_ae_ms", scenario_id="match-01")
            self.assertEqual(res_p1b_ae_ms["stream_c_reproduction_sft_count"], 1, res_p1b_ae_ms)
            (sc1 / "arm_e_milestones.jsonl").write_text(clean_ae_ms_txt, encoding="utf-8")

            (sc1 / "arm_e_recovery_events.jsonl").write_text(
                clean_ae_rec_txt + '{"sessionId": "arm-e-sess-OTHER", "recoveryEventId": "rec-ae-other-bad", "rating": "R1", "rating": "R3+"}\n',
                encoding="utf-8",
            )
            res_p1b_ae_rec = load_and_export_epistemic_run_dir(run_dir, root / "out_r22_p1b_ae_rec", scenario_id="match-01")
            self.assertEqual(res_p1b_ae_rec["stream_c_reproduction_sft_count"], 1, res_p1b_ae_rec)
            # And a missing-timeline corrupt row targeting `arm-e-sess-1` itself MUST reject `arm-e-sess-1` (`stream_c == 0`)!
            (sc1 / "arm_e_recovery_events.jsonl").write_text(
                clean_ae_rec_txt + '{"sessionId": "arm-e-sess-1", "recoveryEventId": "rec-ae-self-bad", "rating": "R1", "rating": "R3+"}\n',
                encoding="utf-8",
            )
            res_p1b_ae_self = load_and_export_epistemic_run_dir(run_dir, root / "out_r22_p1b_ae_self", scenario_id="match-01")
            self.assertEqual(res_p1b_ae_self["stream_c_reproduction_sft_count"], 0, res_p1b_ae_self)
            (sc1 / "arm_e_recovery_events.jsonl").write_text(clean_ae_rec_txt, encoding="utf-8")

            # (R23 P1-B-4) Finite duplicate `sessionId` set (`"m13-sess-2"`, `"m13-sess-3"`) on a proof WITH inline
            # `verifiedMilestone`, `recoveryEvent`, AND `verifiedRecovery` omitting `sessionId` MUST inherit the finite candidate set
            # (NEVER degrading to `None` wildcard over unrelated Session 1 `m13-sess-1`!), while including `"m13-sess-1"` DOES taint Session 1!
            (sc1 / "match-summary.json").write_text(json.dumps(_clean_summary(sessionId="m13-sess-1")), encoding="utf-8")
            for inl_tag, inl_json in (
                ("ms_inline", '"verifiedMilestone": {"milestoneId": "ms-loc-01-open"}'),
                ("rec_inline", '"recoveryEvent": {"recoveryEventId": "rec-s12"}'),
                ("ver_rec_inline", '"verifiedRecovery": {"recoveryEventId": "rec-s12"}'),
            ):
                p_fin_other = (
                    '{"sessionId": "m13-sess-2", "sessionId": "m13-sess-3", "timelineId": "tl-main", "timelineEpoch": 0, '
                    + inl_json
                    + "}"
                )
                (sc1 / "knowledge_verification_proofs.jsonl").write_text(
                    clean_proofs_text + p_fin_other + "\n",
                    encoding="utf-8",
                )
                res_fin_spare = load_and_export_epistemic_run_dir(run_dir, root / f"out_r23_p1b_fin_spare_{inl_tag}", scenario_id="match-01")
                self.assertEqual(res_fin_spare["stream_a_sft_count"], 1, f"{inl_tag}: {res_fin_spare}")
                self.assertEqual(res_fin_spare["stream_b_detached_count"], 1, f"{inl_tag}: {res_fin_spare}")
                self.assertEqual(res_fin_spare["stream_c_reproduction_sft_count"], 1, f"{inl_tag}: {res_fin_spare}")

                p_fin_hit = (
                    '{"sessionId": "m13-sess-1", "sessionId": "m13-sess-2", "timelineId": "tl-main", "timelineEpoch": 0, '
                    + inl_json
                    + "}"
                )
                (sc1 / "knowledge_verification_proofs.jsonl").write_text(
                    clean_proofs_text + p_fin_hit + "\n",
                    encoding="utf-8",
                )
                res_fin_hit = load_and_export_epistemic_run_dir(run_dir, root / f"out_r23_p1b_fin_hit_{inl_tag}", scenario_id="match-01")
                self.assertEqual(res_fin_hit["stream_b_detached_count"], 0, f"{inl_tag}: {res_fin_hit}")
                self.assertEqual(res_fin_hit["stream_c_reproduction_sft_count"], 0, f"{inl_tag}: {res_fin_hit}")
            (sc1 / "knowledge_verification_proofs.jsonl").write_text(clean_proofs_text, encoding="utf-8")
            (sc1 / "match-summary.json").write_text(json.dumps(_clean_summary()), encoding="utf-8")

            # (R23 P1-B-5) Wrapped Arm E `turn` record with duplicate `trajectoryId` (`"other-a"`, `"other-b"`) and nested
            # `"turn": {"sessionId": "arm-e-sess-OTHER", "timelineId": "tl-arm-e", "timelineEpoch": 0}` in BOTH `arm_e_turns.jsonl`
            # AND `detached_reproductions.jsonl` MUST recover wrapper scope and spare clean `arm-e-sess-1` (`stream_c == 1`),
            # while targeting `"arm-e-sess-1"` inside `"turn"` OR corrupting wrapper scope (`sessionId: null`) rejects (`stream_c == 0`)!
            clean_ae_turns_txt = (sc1 / "arm_e_turns.jsonl").read_text(encoding="utf-8")
            clean_repro_txt = (sc1 / "detached_reproductions.jsonl").read_text(encoding="utf-8")
            for wrap_file, clean_wrap_txt in (
                ("arm_e_turns.jsonl", clean_ae_turns_txt),
                ("detached_reproductions.jsonl", clean_repro_txt),
            ):
                bad_wrap_other = (
                    '{"trajectoryId": "other-a", "trajectoryId": "other-b", '
                    '"turn": {"sessionId": "arm-e-sess-OTHER", "timelineId": "tl-arm-e", "timelineEpoch": 0}}\n'
                )
                (sc1 / wrap_file).write_text(clean_wrap_txt + bad_wrap_other, encoding="utf-8")
                res_wrap_spare = load_and_export_epistemic_run_dir(run_dir, root / f"out_r23_p1b_wrap_spare_{wrap_file}", scenario_id="match-01")
                self.assertEqual(res_wrap_spare["stream_c_reproduction_sft_count"], 1, f"{wrap_file}/spare: {res_wrap_spare}")

                bad_wrap_hit = (
                    '{"trajectoryId": "other-a", "trajectoryId": "other-b", '
                    '"turn": {"sessionId": "arm-e-sess-1", "timelineId": "tl-arm-e", "timelineEpoch": 0}}\n'
                )
                (sc1 / wrap_file).write_text(clean_wrap_txt + bad_wrap_hit, encoding="utf-8")
                res_wrap_hit = load_and_export_epistemic_run_dir(run_dir, root / f"out_r23_p1b_wrap_hit_{wrap_file}", scenario_id="match-01")
                self.assertEqual(res_wrap_hit["stream_c_reproduction_sft_count"], 0, f"{wrap_file}/hit: {res_wrap_hit}")

                bad_wrap_unscoped = (
                    '{"trajectoryId": "other-a", "trajectoryId": null, "turn": {"sessionId": null}}\n'
                )
                (sc1 / wrap_file).write_text(clean_wrap_txt + bad_wrap_unscoped, encoding="utf-8")
                res_wrap_failclosed = load_and_export_epistemic_run_dir(run_dir, root / f"out_r23_p1b_wrap_fc_{wrap_file}", scenario_id="match-01")
                self.assertEqual(res_wrap_failclosed["stream_c_reproduction_sft_count"], 0, f"{wrap_file}/fc: {res_wrap_failclosed}")

                # (R24 P1-B-6) Parent+child dimension-by-dimension wrapper scope refinement:
                # Outer declares ONLY `"timelineId": "tl-arm-e"`, while nested `"turn"` refines to exact `"sessionId": "arm-e-sess-OTHER"`:
                # MUST drop redundant over-broad outer `(None, tl-arm-e, None)` and spare clean `arm-e-sess-1` (`stream_c == 1`)!
                bad_wrap_refine_spare = (
                    '{"trajectoryId": "other-a", "trajectoryId": "other-b", "timelineId": "tl-arm-e", '
                    '"turn": {"sessionId": "arm-e-sess-OTHER", "timelineId": "tl-arm-e", "timelineEpoch": 0}}\n'
                )
                (sc1 / wrap_file).write_text(clean_wrap_txt + bad_wrap_refine_spare, encoding="utf-8")
                res_wrap_ref_spare = load_and_export_epistemic_run_dir(run_dir, root / f"out_r24_p1b_ref_spare_{wrap_file}", scenario_id="match-01")
                self.assertEqual(res_wrap_ref_spare["stream_c_reproduction_sft_count"], 1, f"{wrap_file}/ref_spare: {res_wrap_ref_spare}")

                # Conflicting parent `sessionId="arm-e-sess-1"` vs child `sessionId="arm-e-sess-OTHER"` MUST retain bidirectional taint (`0`)!
                bad_wrap_parent_child_conf = (
                    '{"trajectoryId": "other-a", "trajectoryId": "other-b", "sessionId": "arm-e-sess-1", "timelineId": "tl-arm-e", '
                    '"turn": {"sessionId": "arm-e-sess-OTHER", "timelineId": "tl-arm-e", "timelineEpoch": 0}}\n'
                )
                (sc1 / wrap_file).write_text(clean_wrap_txt + bad_wrap_parent_child_conf, encoding="utf-8")
                res_wrap_pc_conf = load_and_export_epistemic_run_dir(run_dir, root / f"out_r24_p1b_pc_conf_{wrap_file}", scenario_id="match-01")
                self.assertEqual(res_wrap_pc_conf["stream_c_reproduction_sft_count"], 0, f"{wrap_file}/pc_conf: {res_wrap_pc_conf}")

                # Multi-child wrapper: valid `turn` (`arm-e-sess-OTHER`, `ep0`) + consistent auxiliary `reproductionProof` (`timelineEpoch: 0` only)
                # MUST NOT invalidate recovered `turn` scope (`stream_c == 1`), while conflicting auxiliary `timelineEpoch: 1` fails closed (`0`)!
                bad_wrap_multi_ok = (
                    '{"trajectoryId": "other-a", "trajectoryId": "other-b", "timelineId": "tl-arm-e", '
                    '"turn": {"sessionId": "arm-e-sess-OTHER", "timelineId": "tl-arm-e", "timelineEpoch": 0}, '
                    '"reproductionProof": {"timelineEpoch": 0}}\n'
                )
                (sc1 / wrap_file).write_text(clean_wrap_txt + bad_wrap_multi_ok, encoding="utf-8")
                res_wrap_multi_ok = load_and_export_epistemic_run_dir(run_dir, root / f"out_r24_p1b_multi_ok_{wrap_file}", scenario_id="match-01")
                self.assertEqual(res_wrap_multi_ok["stream_c_reproduction_sft_count"], 1, f"{wrap_file}/multi_ok: {res_wrap_multi_ok}")

                bad_wrap_multi_conf = (
                    '{"trajectoryId": "other-a", "trajectoryId": "other-b", '
                    '"turn": {"sessionId": "arm-e-sess-OTHER", "timelineId": "tl-arm-e", "timelineEpoch": 0}, '
                    '"reproductionProof": {"timelineEpoch": 1}}\n'
                )
                (sc1 / wrap_file).write_text(clean_wrap_txt + bad_wrap_multi_conf, encoding="utf-8")
                res_wrap_multi_conf = load_and_export_epistemic_run_dir(run_dir, root / f"out_r24_p1b_multi_conf_{wrap_file}", scenario_id="match-01")
                self.assertEqual(res_wrap_multi_conf["stream_c_reproduction_sft_count"], 0, f"{wrap_file}/multi_conf: {res_wrap_multi_conf}")

                # (R25 P1-B-7) Complementary sibling sub-object merge within ONE wrapped record:
                # Outer `"timelineId": "tl-arm-e"`, `turn` omits `timelineEpoch` (`arm-e-sess-OTHER`, `tl-arm-e`),
                # `reproductionProof` supplies `timelineEpoch: 0` -> merges into `(arm-e-sess-OTHER, tl-arm-e, 0)` ONLY,
                # sparing unrelated clean `arm-e-sess-1` (`1`), while targeting `turn.sessionId="arm-e-sess-1"` rejects (`0`)!
                bad_wrap_comp_spare = (
                    '{"trajectoryId": "other-a", "trajectoryId": "other-b", "timelineId": "tl-arm-e", '
                    '"turn": {"sessionId": "arm-e-sess-OTHER", "timelineId": "tl-arm-e"}, '
                    '"reproductionProof": {"timelineEpoch": 0}}\n'
                )
                (sc1 / wrap_file).write_text(clean_wrap_txt + bad_wrap_comp_spare, encoding="utf-8")
                res_wrap_comp_spare = load_and_export_epistemic_run_dir(run_dir, root / f"out_r25_p1b_comp_spare_{wrap_file}", scenario_id="match-01")
                self.assertEqual(res_wrap_comp_spare["stream_c_reproduction_sft_count"], 1, f"{wrap_file}/comp_spare: {res_wrap_comp_spare}")

                bad_wrap_comp_hit = (
                    '{"trajectoryId": "other-a", "trajectoryId": "other-b", "timelineId": "tl-arm-e", '
                    '"turn": {"sessionId": "arm-e-sess-1", "timelineId": "tl-arm-e"}, '
                    '"reproductionProof": {"timelineEpoch": 0}}\n'
                )
                (sc1 / wrap_file).write_text(clean_wrap_txt + bad_wrap_comp_hit, encoding="utf-8")
                res_wrap_comp_hit = load_and_export_epistemic_run_dir(run_dir, root / f"out_r25_p1b_comp_hit_{wrap_file}", scenario_id="match-01")
                self.assertEqual(res_wrap_comp_hit["stream_c_reproduction_sft_count"], 0, f"{wrap_file}/comp_hit: {res_wrap_comp_hit}")

                # (R26 P1-B) Real parent-chain scope inheritance + order-independent clique-component merging:
                # 1) Exact 3-object nested counterexample: `turn: {sessionId: arm-e-sess-1}` + `reproductionProof: {sessionId: arm-e-sess-OTHER, independentRecoveryEvent: {timelineEpoch: 1}}`
                #    MUST reject clean `arm-e-sess-1@ep0` identically (`0`) in BOTH JSON key orders (`turn` first vs `reproductionProof` first)!
                for ord_tag, nested_3obj_line in (
                    (
                        "turn_first",
                        '{"trajectoryId": "other-a", "trajectoryId": "other-b", "timelineId": "tl-arm-e", '
                        '"turn": {"sessionId": "arm-e-sess-1"}, '
                        '"reproductionProof": {"sessionId": "arm-e-sess-OTHER", "independentRecoveryEvent": {"timelineEpoch": 1}}}\n',
                    ),
                    (
                        "proof_first",
                        '{"trajectoryId": "other-a", "trajectoryId": "other-b", "timelineId": "tl-arm-e", '
                        '"reproductionProof": {"sessionId": "arm-e-sess-OTHER", "independentRecoveryEvent": {"timelineEpoch": 1}}, '
                        '"turn": {"sessionId": "arm-e-sess-1"}}\n',
                    ),
                ):
                    (sc1 / wrap_file).write_text(clean_wrap_txt + nested_3obj_line, encoding="utf-8")
                    res_r26_nested = load_and_export_epistemic_run_dir(
                        run_dir, root / f"out_r26_p1b_nested_{ord_tag}_{wrap_file}", scenario_id="match-01"
                    )
                    self.assertEqual(
                        res_r26_nested["stream_c_reproduction_sft_count"],
                        0,
                        f"{wrap_file}/r26_nested/{ord_tag}: {res_r26_nested}",
                    )
                # 2) 3-sibling ambiguous bridge (`turn: sess-1`, `event: sess-OTHER`, `reproductionProof: epoch 1`):
                #    NOT a clique -> ZERO greedy absorption of `reproductionProof` into `turn`; BOTH orders MUST reject `arm-e-sess-1@ep0` (`0`)!
                for br_ord_tag, bridge_line in (
                    (
                        "turn_proof_event",
                        '{"trajectoryId": "other-a", "trajectoryId": "other-b", "timelineId": "tl-arm-e", '
                        '"turn": {"sessionId": "arm-e-sess-1"}, '
                        '"reproductionProof": {"timelineEpoch": 1}, '
                        '"event": {"sessionId": "arm-e-sess-OTHER"}}\n',
                    ),
                    (
                        "event_proof_turn",
                        '{"trajectoryId": "other-a", "trajectoryId": "other-b", "timelineId": "tl-arm-e", '
                        '"event": {"sessionId": "arm-e-sess-OTHER"}, '
                        '"reproductionProof": {"timelineEpoch": 1}, '
                        '"turn": {"sessionId": "arm-e-sess-1"}}\n',
                    ),
                ):
                    (sc1 / wrap_file).write_text(clean_wrap_txt + bridge_line, encoding="utf-8")
                    res_r26_bridge = load_and_export_epistemic_run_dir(
                        run_dir, root / f"out_r26_p1b_bridge_{br_ord_tag}_{wrap_file}", scenario_id="match-01"
                    )
                    self.assertEqual(
                        res_r26_bridge["stream_c_reproduction_sft_count"],
                        0,
                        f"{wrap_file}/r26_bridge/{br_ord_tag}: {res_r26_bridge}",
                    )
                # 3) Non-conflicting complementary clique in reversed order (`reproductionProof` before `turn`) still spares `arm-e-sess-1` (`1`)!
                bad_wrap_comp_spare_rev = (
                    '{"trajectoryId": "other-a", "trajectoryId": "other-b", "timelineId": "tl-arm-e", '
                    '"reproductionProof": {"timelineEpoch": 0}, '
                    '"turn": {"sessionId": "arm-e-sess-OTHER", "timelineId": "tl-arm-e"}}\n'
                )
                (sc1 / wrap_file).write_text(clean_wrap_txt + bad_wrap_comp_spare_rev, encoding="utf-8")
                res_r26_comp_rev = load_and_export_epistemic_run_dir(
                    run_dir, root / f"out_r26_p1b_comp_rev_{wrap_file}", scenario_id="match-01"
                )
                self.assertEqual(
                    res_r26_comp_rev["stream_c_reproduction_sft_count"],
                    1,
                    f"{wrap_file}/r26_comp_rev: {res_r26_comp_rev}",
                )

                # (R27 P1-B) Duplicate-same-`trajectoryId` (`"other-a"`, `"other-a"`) with clearly located `turn`
                # (`arm-e-sess-1`, `tl-arm-e`, `ep0`) + conflicting auxiliary `reproductionProof: {"timelineEpoch": 1}`
                # (or invalid auxiliary `{"sessionId": null}`) MUST preserve & register the located `arm-e-sess-1` scope
                # across BOTH Arm E files and BOTH key orders (`stream_c == 0`), while `turn: arm-e-sess-OTHER` spares (`1`)!
                for same_tid_tag, same_tid_line, exp_same_tid_sc in (
                    (
                        "turn_first_ep1_conf",
                        '{"trajectoryId": "other-a", "trajectoryId": "other-a", '
                        '"turn": {"sessionId": "arm-e-sess-1", "timelineId": "tl-arm-e", "timelineEpoch": 0}, '
                        '"reproductionProof": {"timelineEpoch": 1}}\n',
                        0,
                    ),
                    (
                        "proof_first_ep1_conf",
                        '{"trajectoryId": "other-a", "trajectoryId": "other-a", '
                        '"reproductionProof": {"timelineEpoch": 1}, '
                        '"turn": {"sessionId": "arm-e-sess-1", "timelineId": "tl-arm-e", "timelineEpoch": 0}}\n',
                        0,
                    ),
                    (
                        "turn_hit_with_invalid_aux",
                        '{"trajectoryId": "other-a", "trajectoryId": "other-a", '
                        '"turn": {"sessionId": "arm-e-sess-1", "timelineId": "tl-arm-e", "timelineEpoch": 0}, '
                        '"reproductionProof": {"sessionId": null}}\n',
                        0,
                    ),
                    (
                        "turn_other_with_ep1_conf_spares",
                        '{"trajectoryId": "other-a", "trajectoryId": "other-a", '
                        '"turn": {"sessionId": "arm-e-sess-OTHER", "timelineId": "tl-arm-e", "timelineEpoch": 0}, '
                        '"reproductionProof": {"timelineEpoch": 1}}\n',
                        1,
                    ),
                ):
                    (sc1 / wrap_file).write_text(clean_wrap_txt + same_tid_line, encoding="utf-8")
                    res_r27_same_tid = load_and_export_epistemic_run_dir(
                        run_dir, root / f"out_r27_p1b_sametid_{same_tid_tag}_{wrap_file}", scenario_id="match-01"
                    )
                    self.assertEqual(
                        res_r27_same_tid["stream_c_reproduction_sft_count"],
                        exp_same_tid_sc,
                        f"{wrap_file}/r27_sametid/{same_tid_tag}: {res_r27_same_tid}",
                    )

                (sc1 / wrap_file).write_text(clean_wrap_txt, encoding="utf-8")

            with self.assertRaises(FileNotFoundError):
                load_and_export_epistemic_run_dir(run_dir, root / "out_miss", scenario_id="match-999")


if __name__ == "__main__":
    unittest.main()
