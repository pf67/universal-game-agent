"""Milestone 8.2 Offline Flywheel Closure Regression Tests (Astra 6.3 Max Audit).

Explicitly verifies all 8 flywheel/packer fixes:
- R2-13: Decoupled event-window grading vs causal Pivot turn selection (`s312 dismissed -> s316 breakout`)
- R2-14: Strict `(sessionId, timelineEpoch)` partitioning & exact event correlation (zero `("", step)` cross-session leak)
- R2-15: Hard `R1` runtime ceiling, `mode="shadow"` exclusion, `score_advanced` baseline guard, dispatch/policy gate
- R2-16: Cross-language `mrs.v1` canonical action signature parity (`@focus:`, 32px `click:xy(x,y)`, `macro:`, semantic DOM, `dialogue_advance`)
- R2-17: `[Meta-Recovery Directive (...)]` stripping in SFT/Guard while preserving `[Meta-Branch ...]` & `Learned Rules`
- R2-18: Verifiable Same-Context On-Policy DPO hard gate (`audit_rejected` + `mrs_decision_edge_cooling_redirect`, recorded attempt context)
- R2-19: Force-overwrite `memoryNotes` from runtime-approved `memoryNotesWritten` across Stream B, Stream A chosen, and Stream C
- R2-23: TS Pass 3 tail-footer reservation (`R1-16` hardened) & recorded `actionableRefs`/`renderedRefs` parity
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest
from unittest import mock
import zlib
from pathlib import Path
from typing import Any

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.exporter.atomic_sft_packer import (  # noqa: E402
    _compose_working_memory_section,
    _extract_raw_turn_samples,
    _link_or_copy,
    _render_raw_elements_block_detailed,
    audit_atomic_sample_m2_6,
    select_zone_budgeted_elements_py,
)
from flywheel.exporter.meta_recovery_pipeline import (  # noqa: E402
    _extract_turn_session_epoch,
    _recover_verifiable_same_context_for_dpo,
    compute_runtime_prompt_sha256,
    extract_meta_recovery_samples,
    extract_turn_action_signature,
    grade_meta_recovery_incident,
    normalize_text_for_ngrams,
    select_verified_recovery_pivot,
    sha256_text,
    strip_meta_recovery_directives,
)


def _write_png(path: Path, width: int = 32, height: int = 24, rgb: tuple[int, int, int] = (48, 96, 144)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def _write_episode(
    run_dir: Path,
    sc_id: str,
    turns: list[dict[str, Any]],
    *,
    events: list[dict[str, Any]] | None = None,
    run_level_events: list[dict[str, Any]] | None = None,
    ep_summary: dict[str, Any] | None = None,
) -> Path:
    sc_dir = run_dir / sc_id
    sc_dir.mkdir(parents=True, exist_ok=True)
    (sc_dir / "sft_raw_turns.jsonl").write_text(
        "\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n",
        encoding="utf-8",
    )
    if events:
        (sc_dir / "meta-recovery-events.jsonl").write_text(
            "\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n",
            encoding="utf-8",
        )
    if run_level_events:
        (run_dir / "meta-recovery-events.jsonl").write_text(
            "\n".join(json.dumps(e, ensure_ascii=False) for e in run_level_events) + "\n",
            encoding="utf-8",
        )
    if ep_summary is not None:
        (sc_dir / "summary.json").write_text(json.dumps(ep_summary, ensure_ascii=False), encoding="utf-8")
    return sc_dir


def _mk_turn(
    *,
    session_id: str,
    step_index: int,
    img_path: Path,
    key: str,
    visible_text: str,
    surface_hash: str,
    timeline_epoch: int = 0,
    wm_digest: str = "(empty)",
    rationale: str = "Execute action.",
    memory_notes_raw: list[dict[str, Any]] | None = None,
    memory_notes_written: list[dict[str, Any]] | None = None,
    enable_thinking: bool = False,
    eval_before: dict[str, Any] | None = None,
    eval_after: dict[str, Any] | None = None,
    meta_reflection: dict[str, Any] | None = None,
    llm_attempts: list[dict[str, Any]] | None = None,
    dispatched: bool = True,
    receipt_closed: bool = True,
    blocked_by_policy: bool = False,
    unexpected_effects: list[str] | None = None,
    focus_label: str | None = None,
    interaction_role: str | None = None,
    ui_changed: bool = True,
) -> dict[str, Any]:
    act = {"op": "press_key", "key": key, "repeat": 1}
    dec = {
        "mode": "act",
        "action": act,
        "goalStatus": "in_progress",
        "rationale": rationale,
        "memoryNotes": list(memory_notes_raw or []),
    }
    raw_out = json.dumps(dec, ensure_ascii=False)
    obs_b: dict[str, Any] = {
        "surfaceMode": "pixel",
        "surfaceHash": surface_hash,
        "viewport": {"width": 240, "height": 160},
        "hasActiveDialog": False,
        "hasCanvas": True,
        "elements": [],
        "availableKeys": ["up", "down", "left", "right", "a", "b", "start", "select"],
        "visibleTextBlocks": [{"region": "screen", "text": visible_text}] if visible_text else [],
        "diffFromPrevious": {"changed": ui_changed, "pixelDiffRatio": 0.05 if ui_changed else 0.0},
    }
    if focus_label is not None:
        obs_b["layerV2"] = {"focus": {"label": focus_label}}
    if interaction_role is not None:
        obs_b["interactionRole"] = interaction_role

    attempts = llm_attempts if llm_attempts is not None else [
        {
            "attemptIndex": 1,
            "phase": "accepted_act",
            "enableThinking": enable_thinking,
            "systemPrompt": "You are AIRI.\nGoal: Advance game state.\nAllowed press_key keys: [up, down, left, right, a, b, start, select]",
            "userPrompt": (
                f"Step {step_index} | mode=pixel | hash={surface_hash}\n\n"
                f"Working Memory:\n{wm_digest}\n\n"
                "Available Hardware Keys: [up, down, left, right, a, b, start, select]"
            ),
            "rawOutput": raw_out,
            "parsedMode": "act",
            "parsedDecision": dec,
            "attachedImageCount": 1,
            "zoomImagesAttached": 0,
            "scratchpadLineCount": 0,
        }
    ]
    row: dict[str, Any] = {
        "schemaVersion": "atomic_raw_turn.v1",
        "sessionId": session_id,
        "timelineEpoch": timeline_epoch,
        "gameId": "m82_test_game",
        "stepIndex": step_index,
        "enableThinking": enable_thinking,
        "beforeScreenshotPath": str(img_path),
        "observationBefore": obs_b,
        "observationAfter": {
            "surfaceMode": "pixel",
            "surfaceHash": f"{surface_hash}-after",
            "viewport": {"width": 240, "height": 160},
            "hasActiveDialog": False,
            "hasCanvas": True,
            "elements": [],
            "visibleTextBlocks": [],
        },
        "workingMemoryDigest": wm_digest,
        "recentActions": [],
        "toolScratchpad": [],
        "registeredMacros": [],
        "llmAttempts": attempts,
        "chosenPayload": {"kind": "act", "action": act},
        "chosenRationale": rationale,
        "chosenThought": "",
        "chosenGoalStatus": "in_progress",
        "memoryNotesWritten": list(memory_notes_written) if memory_notes_written is not None else list(memory_notes_raw or []),
        "evalBefore": eval_before if eval_before is not None else {"isTerminal": False},
        "evalAfter": eval_after if eval_after is not None else {"isTerminal": False},
        "uiChanged": ui_changed,
        "dispatched": dispatched,
        "receiptClosed": receipt_closed,
        "blockedByPolicy": blocked_by_policy,
        "unexpectedEffects": list(unexpected_effects or []),
    }
    if meta_reflection is not None:
        mr_copy = dict(meta_reflection)
        mr_copy.setdefault("timelineEpoch", timeline_epoch)
        row["metaReflection"] = mr_copy
    return row


class TestM82FlywheelAstraFixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # R2-23: TS Pass 3 tail-footer reservation & recorded refs parity
    # ------------------------------------------------------------------
    def test_r2_23_pass3_tail_footer_reservation_and_recorded_refs(self) -> None:
        elements: list[dict[str, Any]] = []
        # 86 candidate cards in a modal dialog followed by bottom Cancel (e87) and Confirm (e88)
        for i in range(1, 87):
            col = (i - 1) % 6
            row = (i - 1) // 6
            elements.append(
                {
                    "ref": f"e{i}",
                    "role": "button",
                    "name": f"候选卡 {i}",
                    "disabled": False,
                    "inDialog": True,
                    "bbox": {"x": 80 + col * 180, "y": 80 + row * 32, "width": 160, "height": 28},
                }
            )
        elements.append(
            {
                "ref": "e87",
                "role": "button",
                "name": "取消",
                "disabled": False,
                "inDialog": True,
                "bbox": {"x": 420, "y": 650, "width": 140, "height": 40},
            }
        )
        elements.append(
            {
                "ref": "e88",
                "role": "button",
                "name": "确认选择",
                "disabled": False,
                "inDialog": True,
                "bbox": {"x": 620, "y": 650, "width": 160, "height": 40},
            }
        )

        # 1. Direct selector parity: Pass 3 reserves bottom confirm/cancel buttons while keeping head cards
        selected_els, trunc_zones = select_zone_budgeted_elements_py(
            elements,
            viewport_w=1280,
            viewport_h=720,
            max_enabled=30,
        )
        kept_refs = [e["ref"] for e in selected_els]
        self.assertEqual(len(kept_refs), 30)
        self.assertIn("e1", kept_refs)
        self.assertIn("e87", kept_refs)
        self.assertIn("e88", kept_refs)
        self.assertNotIn("e45", kept_refs)
        self.assertIn("dialog", {z["zone"] for z in trunc_zones})

        # 2. End-to-end raw-turn packer accepts valid click on bottom tail confirm `e88` and passes M2-6!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "modal.png"
            _write_png(img, width=64, height=36)
            dec = {
                "mode": "act",
                "action": {"op": "click", "ref": "e88"},
                "goalStatus": "in_progress",
                "rationale": "点击底部确认选择按钮提交卡组。",
                "memoryNotes": [],
            }
            turn = {
                "schemaVersion": "atomic_raw_turn.v1",
                "sessionId": "modal-r2-23",
                "gameId": "card_rpg",
                "stepIndex": 1,
                "beforeScreenshotPath": str(img),
                "observationBefore": {
                    "surfaceMode": "dom",
                    "surfaceHash": "h-modal-88",
                    "viewport": {"width": 1280, "height": 720},
                    "hasActiveDialog": True,
                    "hasCanvas": False,
                    "elements": elements,
                },
                "workingMemoryDigest": "(empty)",
                "recentActions": [],
                "toolScratchpad": [],
                "registeredMacros": [],
                "llmAttempts": [{"attemptIndex": 1, "phase": "accepted_act", "enableThinking": False, "rawOutput": json.dumps(dec, ensure_ascii=False)}],
                "chosenPayload": {"kind": "act", "action": {"op": "click", "ref": "e88"}},
                "chosenRationale": dec["rationale"],
                "chosenThought": "",
                "chosenGoalStatus": "in_progress",
                "evalBefore": {"isTerminal": False},
                "evalAfter": {"isTerminal": True, "terminalOutcome": "win"},
            }
            run_dir = root / "r223_run"
            _write_episode(run_dir, "ep_modal", [turn], ep_summary={"outcome": "win"})
            stats: dict[str, int] = {"skipped_missing_image": 0, "skipped_validation_fail": 0}
            sft, _ = _extract_raw_turn_samples([run_dir], root / "out", stats=stats, prompt_mode="v3.2", max_enabled_elements=30)
            self.assertEqual(len(sft), 1, stats)
            self.assertIn("e88", sft[0]["sash_meta"]["valid_refs"])
            self.assertTrue(audit_atomic_sample_m2_6(sft[0])["ok"])

        # 3. Recorded runtime `actionableRefs` honor path
        obs_recorded = {
            "surfaceMode": "dom",
            "viewport": {"width": 1280, "height": 720},
            "hasActiveDialog": True,
            "elements": elements,
            "actionableRefs": ["e1", "e42", "e88"],
        }
        det = _render_raw_elements_block_detailed(obs_recorded, coord_space="pixel", prompt_mode="v3.2", max_enabled=30)
        self.assertEqual(det["actionable_refs"], ["e1", "e42", "e88"])

    # ------------------------------------------------------------------
    # R2-13: Decoupled event-window vs Pivot selection (LHV-3 s312->s316)
    # ------------------------------------------------------------------
    def test_r2_13_decoupled_pivot_selection_s312_dismissed_to_s316_breakout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "lg.png"
            _write_png(img)
            sid = "lg-s312-pivot"
            turns: list[dict[str, Any]] = []

            # Pre-loop s308..s311 on party screen selecting fainted Bulbasaur
            for s in range(308, 312):
                txt = "妙蛙种子 HP 波波 16/16 濒死 选择一只宝可梦 取消" if s % 2 == 0 else "妙蛙种子 HP 放出 概况 取消 对宝可梦要做什么呢？"
                turns.append(_mk_turn(session_id=sid, step_index=s, img_path=img, key="a", visible_text=txt, surface_hash=f"h{s}"))

            # s312: appliedStep, semanticOutcomeTag="dismissed" (closing fainted popup) -> MUST NOT become recovery SFT; MUST flow to Stream C!
            turns.append(
                _mk_turn(
                    session_id=sid,
                    step_index=312,
                    img_path=img,
                    key="a",
                    visible_text="妙蛙种子没有办法继续战斗了！",
                    surface_hash="h312",
                    wm_digest="Learned Rules:\n- 濒死不可出战\n[Meta-Recovery Directive (6/6 steps left)]: Press down to focus Rattata.",
                    meta_reflection={
                        "mode": "active",
                        "semanticOutcomeTag": "dismissed",
                        "consumedVerdict": {"requestId": f"{sid}:mrs:s305:e0", "classification": "belief_trap_loop", "retractedMemoryKeys": ["strategy_faint"]},
                        "activeOverlay": {"overlayId": "rov-s312-e0", "planId": "plan-shift-focus-direction", "stage": "probing", "remainingSteps": 6},
                    },
                )
            )
            # s313..s314: rejected relapses; s315: dismissed popup -> ALL skipped as pivot; s315 also flows to Stream C!
            turns.append(
                _mk_turn(
                    session_id=sid,
                    step_index=313,
                    img_path=img,
                    key="a",
                    visible_text="妙蛙种子 HP 波波 16/16 濒死 选择一只宝可梦 取消",
                    surface_hash="h313",
                    meta_reflection={"mode": "active", "semanticOutcomeTag": "rejected", "activeOverlay": {"overlayId": "rov-s312-e0"}},
                )
            )
            turns.append(
                _mk_turn(
                    session_id=sid,
                    step_index=314,
                    img_path=img,
                    key="a",
                    visible_text="妙蛙种子 HP 放出 概况 取消 对宝可梦要做什么呢？",
                    surface_hash="h314",
                    meta_reflection={"mode": "active", "semanticOutcomeTag": "rejected", "activeOverlay": {"overlayId": "rov-s312-e0"}},
                )
            )
            turns.append(
                _mk_turn(
                    session_id=sid,
                    step_index=315,
                    img_path=img,
                    key="a",
                    visible_text="妙蛙种子没有办法继续战斗了！",
                    surface_hash="h315",
                    meta_reflection={"mode": "active", "semanticOutcomeTag": "dismissed"},
                )
            )
            # s316: TRUE CAUSAL PIVOT (`press_key down` moving cursor to healthy Rattata!)
            turns.append(
                _mk_turn(
                    session_id=sid,
                    step_index=316,
                    img_path=img,
                    key="down",
                    visible_text="妙蛙种子 HP 波波 16/16 濒死 选择一只宝可梦 取消",
                    surface_hash="h316",
                    rationale="向下移动焦点选择健康的小拉达。",
                    meta_reflection={"mode": "active", "semanticOutcomeTag": "accepted"},
                )
            )
            # s317..s318: commit Rattata -> s319..s321: combat breakout!
            turns.append(_mk_turn(session_id=sid, step_index=317, img_path=img, key="a", visible_text="妙蛙种子 HP 波波 16/16 濒死 选择一只宝可梦 取消", surface_hash="h317"))
            turns.append(_mk_turn(session_id=sid, step_index=318, img_path=img, key="a", visible_text="妙蛙种子 HP 放出 概况 取消 对宝可梦要做什么呢？", surface_hash="h318"))
            turns.append(_mk_turn(session_id=sid, step_index=319, img_path=img, key="a", visible_text="拜托你了！小拉达！", surface_hash="h319"))
            turns.append(_mk_turn(session_id=sid, step_index=320, img_path=img, key="a", visible_text="小拉达 Lv4 16/16 撞击 摇尾巴 26/35 PP 属性：一般", surface_hash="h320"))
            turns.append(_mk_turn(session_id=sid, step_index=321, img_path=img, key="a", visible_text="野生的小拉达使用了摇尾巴！防御下降！", surface_hash="h321"))

            events = [
                {
                    "schemaVersion": "meta_recovery_event.v1",
                    "eventId": f"mrev-{sid}:mrs:s305:e0",
                    "sessionId": sid,
                    "timelineEpoch": 0,
                    "triggerStep": 305,
                    "appliedStep": 312,
                    "evaluatedAtStep": 320,
                    "classification": "belief_trap_loop",
                    "cooledActionSignature": "press_key:a",
                    "retractedMemoryKeys": ["strategy_faint"],
                    "outcomeGrade": "R2",
                }
            ]
            run_dir = root / "r213_run"
            _write_episode(run_dir, "ep_s312", turns, events=events)

            bundle = extract_meta_recovery_samples([run_dir], root / "out", offline_fallback=False, max_repetition_guard_ratio=None)
            st = bundle["stats"]
            # Exactly 1 deduplicated incident; pivot shifted from s312 -> s316!
            self.assertEqual(st["incidents_total"], 1, st)
            self.assertEqual(st["pivots_shifted_from_applied_step"], 1, st)
            self.assertEqual(st["emitted_detoxed_recovery_sft"], 1, st)

            sft = bundle["detoxed_recovery_sft"][0]
            self.assertEqual(sft["sash_meta"]["applied_step"], 312)
            self.assertEqual(sft["sash_meta"]["pivot_step"], 316)
            self.assertEqual(sft["sash_meta"]["step_index"], 316)
            self.assertEqual(sft["sash_meta"]["recovery_grade"], "R3")
            asst = json.loads(sft["messages"][2]["content"])
            self.assertEqual(asst["action"]["key"], "down")

            # Skipped dismissed steps s312 & s315 MUST flow cleanly into Stream C (`necessary_popup_dismissal`)!
            guard_steps = {s["sash_meta"]["step_index"] for s in bundle["repetition_guard_sft"]}
            self.assertIn(312, guard_steps)
            self.assertIn(315, guard_steps)
            self.assertNotIn(316, guard_steps)

            # All-dismissed/no_effect window with no valid pivot -> diagnostic-only (0 SFT!)
            no_pivot_idx, no_pivot_res = select_verified_recovery_pivot(
                turns[:6],  # ends at s313 (s312 dismissed, s313 rejected)
                applied_index=4,
                window_end_index=5,
                meta_event=events[0],
            )
            self.assertIsNone(no_pivot_idx)
            self.assertFalse(no_pivot_res["allow_sft"])

            # Event 3 pattern (`s77 [no_effect, stale mis-redirect of a -> up] -> s78 [press_key a -> move menu & attack]`):
            # Event-level `cooledActionSignature="press_key:right"` MUST take precedence over `s77`'s stale mis-redirect!
            ev3_turns = [
                _mk_turn(session_id="lg-s77", step_index=75, img_path=img, key="right", visible_text="独角虫 妙蛙种子 战斗 背包 宝可梦 逃跑", surface_hash="e75"),
                _mk_turn(session_id="lg-s77", step_index=76, img_path=img, key="left", visible_text="独角虫 妙蛙种子 战斗 背包 宝可梦 逃跑", surface_hash="e76"),
                _mk_turn(
                    session_id="lg-s77",
                    step_index=77,
                    img_path=img,
                    key="up",
                    visible_text="独角虫 妙蛙种子 战斗 背包 宝可梦 逃跑",
                    surface_hash="e77",
                    ui_changed=False,
                    meta_reflection={
                        "mode": "active",
                        "semanticOutcomeTag": "no_effect",
                        "arbitration": {"intervention": "redirect", "originalActionSummary": "press_key a", "redirectedActionSummary": "press_key up"},
                        "originalProposal": {"kind": "act", "action": {"op": "press_key", "key": "a"}},
                    },
                ),
                _mk_turn(session_id="lg-s77", step_index=78, img_path=img, key="a", visible_text="独角虫 妙蛙种子 战斗 背包 宝可梦 逃跑", surface_hash="e78", meta_reflection={"mode": "active", "semanticOutcomeTag": "accepted"}),
                _mk_turn(session_id="lg-s77", step_index=79, img_path=img, key="right", visible_text="叫声 撞击 18/35 PP 寄生种子 属性：一般", surface_hash="e79", meta_reflection={"mode": "active", "semanticOutcomeTag": "advanced"}),
                _mk_turn(session_id="lg-s77", step_index=80, img_path=img, key="a", visible_text="妙蛙种子使用了 叫声！对手攻击下降！", surface_hash="e80"),
            ]
            ev3_meta = {
                "schemaVersion": "meta_recovery_event.v1",
                "eventId": "mrev-lg-s77:mrs:s72:e0",
                "sessionId": "lg-s77",
                "timelineEpoch": 0,
                "appliedStep": 77,
                "evaluatedAtStep": 79,
                "cooledActionSignature": "press_key:right",
                "outcomeGrade": "R3",
            }
            ev3_pivot_idx, ev3_grade = select_verified_recovery_pivot(ev3_turns, applied_index=2, window_end_index=4, meta_event=ev3_meta)
            self.assertEqual(ev3_pivot_idx, 3, ev3_grade)  # s78 (`press_key a`), NOT s77 (`no_effect`) or s79 (`press_key right`)!
            self.assertEqual(ev3_grade["grade"], "R3", ev3_grade)

    # ------------------------------------------------------------------
    # R2-17: Strip `[Meta-Recovery Directive]` while preserving `[Meta-Branch]`
    # ------------------------------------------------------------------
    def test_r2_17_strip_meta_recovery_directives_preserves_meta_branch_and_rules(self) -> None:
        raw_wm = (
            "Learned Rules:\n"
            "- Trainer battles disallow Run.\n"
            "[Meta-Branch]: Explored east corridor (locked).\n"
            "[Meta-Recovery Directive (6/6 steps left, stage=probing, plan=shift-focus)]:\n"
            "  Do not press A on Run; press UP immediately to switch branch.\n"
            "Tracked Memory Facts:\n"
            "- strategy_poison_99: Always spam A to escape.\n"
            "- bag_status: Items pocket is empty.\n"
            "[Entities]: bulbasaur[party]"
        )
        cleaned = strip_meta_recovery_directives(raw_wm, retract_keys={"strategy_poison_99"})
        self.assertNotIn("[Meta-Recovery Directive", cleaned)
        self.assertNotIn("Do not press A on Run", cleaned)
        self.assertNotIn("strategy_poison_99", cleaned)
        self.assertIn("Learned Rules:", cleaned)
        self.assertIn("[Meta-Branch]: Explored east corridor (locked).", cleaned)
        self.assertIn("bag_status: Items pocket is empty.", cleaned)
        self.assertIn("[Entities]: bulbasaur[party]", cleaned)

        # Packer `_compose_working_memory_section` prioritizes `[meta-branch` NOT `[meta-recovery directive`!
        long_wm = (
            "Padding narrative log. " * 25
            + "\n[Meta-Recovery Directive (4/6 steps left)]: Follow direct order.\n"
            + "[Meta-Branch]: Tried left path.\n"
        )
        composed = _compose_working_memory_section({"workingMemoryDigest": long_wm}, max_chars=180)
        self.assertIn("[Meta-Branch]: Tried left path.", composed)
        self.assertNotIn("[Meta-Recovery Directive", composed)

        # End-to-end check on both Stream B (`detoxed_recovery_sft`) and Stream C (`repetition_guard_sft`)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "d.png"
            _write_png(img)
            sid = "s-r217"
            turns = [
                _mk_turn(
                    session_id=sid,
                    step_index=1,
                    img_path=img,
                    key="a",
                    visible_text="与训练家的对战时不能逃跑！",
                    surface_hash="h1",
                    wm_digest=raw_wm,
                    meta_reflection={"mode": "active", "semanticOutcomeTag": "dismissed"},
                ),
                _mk_turn(
                    session_id=sid,
                    step_index=2,
                    img_path=img,
                    key="up",
                    visible_text="战斗 背包 宝可梦 逃跑",
                    surface_hash="h2",
                    wm_digest=raw_wm,
                    meta_reflection={
                        "mode": "active",
                        "semanticOutcomeTag": "accepted",
                        "consumedVerdict": {"requestId": f"{sid}:mrs:s1:e0", "classification": "belief_trap_loop", "retractedMemoryKeys": ["strategy_poison_99"]},
                    },
                ),
                _mk_turn(
                    session_id=sid,
                    step_index=3,
                    img_path=img,
                    key="a",
                    visible_text="妙蛙种子使出藤鞭击败对手！胜利！",
                    surface_hash="h3",
                    eval_before={"objectiveScore": 0, "isTerminal": False},
                    eval_after={"objectiveScore": 1, "isTerminal": True, "terminalOutcome": "win"},
                ),
            ]
            run_dir = root / "r217_run"
            _write_episode(run_dir, "ep1", turns)
            bundle = extract_meta_recovery_samples([run_dir], root / "out", offline_fallback=False, max_repetition_guard_ratio=None)
            self.assertEqual(len(bundle["detoxed_recovery_sft"]), 1)
            self.assertEqual(len(bundle["repetition_guard_sft"]), 1)
            for sample in bundle["sft_samples"]:
                usr = sample["messages"][1]["content"]
                self.assertNotIn("[Meta-Recovery Directive", usr)
                self.assertNotIn("Do not press A on Run", usr)
                self.assertIn("[Meta-Branch]: Explored east corridor (locked).", usr)
                self.assertIn("Learned Rules:", usr)
                self.assertTrue(audit_atomic_sample_m2_6(sample)["ok"])

    # ------------------------------------------------------------------
    # R2-19: Force-overwrite `memoryNotes` from `memoryNotesWritten`
    # ------------------------------------------------------------------
    def test_r2_19_force_overwrite_approved_memory_notes_on_all_positive_streams(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "m.png"
            _write_png(img)
            sid = "s-r219"
            rekeyed_poison = [{"key": "rekeyed_flee_alias_999", "scope": "battle", "fact": "POISON_REKEYED_FACT"}]
            approved_clean = [{"key": "verified_clean_note", "scope": "battle", "fact": "Move cursor to Fight."}]

            # Turn 1 (Stream C guard): LLM proposed rekeyed poison, runtime quarantined it (`memoryNotesWritten=[]`)!
            t1 = _mk_turn(
                session_id=sid,
                step_index=1,
                img_path=img,
                key="a",
                visible_text="与训练家的对战时不能逃跑！",
                surface_hash="h1",
                memory_notes_raw=rekeyed_poison,
                memory_notes_written=[],
                meta_reflection={"mode": "active", "semanticOutcomeTag": "dismissed"},
            )
            # Turn 2 (Stream B strategist recovery): LLM proposed rekeyed poison, runtime only approved `verified_clean_note`!
            t2 = _mk_turn(
                session_id=sid,
                step_index=2,
                img_path=img,
                key="up",
                visible_text="战斗 背包 宝可梦 逃跑",
                surface_hash="h2",
                memory_notes_raw=[*rekeyed_poison, {"key": "retracted_old", "scope": "battle", "fact": "Old bad fact."}],
                memory_notes_written=[*approved_clean, {"key": "retracted_old", "scope": "battle", "fact": "Old bad fact."}],
                meta_reflection={
                    "mode": "active",
                    "semanticOutcomeTag": "accepted",
                    "consumedVerdict": {"requestId": f"{sid}:mrs:s1:e0", "classification": "belief_trap_loop", "retractedMemoryKeys": ["retracted_old"]},
                },
            )
            t3 = _mk_turn(
                session_id=sid,
                step_index=3,
                img_path=img,
                key="a",
                visible_text="击败对手赢得战斗！",
                surface_hash="h3",
                eval_before={"objectiveScore": 0, "isTerminal": False},
                eval_after={"objectiveScore": 1, "isTerminal": True, "terminalOutcome": "win"},
            )
            run_dir = root / "r219_run"
            _write_episode(run_dir, "ep1", [t1, t2, t3])
            bundle = extract_meta_recovery_samples([run_dir], root / "out", offline_fallback=False, max_repetition_guard_ratio=None)

            self.assertEqual(len(bundle["detoxed_recovery_sft"]), 1)
            self.assertEqual(len(bundle["repetition_guard_sft"]), 1)

            # Stream B: ONLY `verified_clean_note` survives; BOTH `rekeyed_flee_alias_999` and `retracted_old` purged!
            sft_dec = json.loads(bundle["detoxed_recovery_sft"][0]["messages"][2]["content"])
            self.assertEqual(len(sft_dec["memoryNotes"]), 1)
            self.assertEqual(sft_dec["memoryNotes"][0]["key"], "verified_clean_note")
            self.assertNotIn("POISON_REKEYED_FACT", bundle["detoxed_recovery_sft"][0]["messages"][2]["content"])

            # Stream C: `memoryNotesWritten=[]` strictly overwrote LLM's rekeyed poison note!
            guard_dec = json.loads(bundle["repetition_guard_sft"][0]["messages"][2]["content"])
            self.assertEqual(guard_dec["memoryNotes"], [])
            self.assertNotIn("POISON_REKEYED_FACT", bundle["repetition_guard_sft"][0]["messages"][2]["content"])

    # ------------------------------------------------------------------
    # R2-15: Hard R1 ceiling, shadow exclusion, score baseline, dispatch gate
    # ------------------------------------------------------------------
    def test_r2_15_hard_r1_ceiling_shadow_exclusion_score_baseline_and_dispatch_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "r15.png"
            _write_png(img)
            sid = "s-r215"

            # Subcase A: Explicit runtime outcomeGrade="R1" MUST NOT upgrade to R3 even with distinct post-exit text!
            turns_r1 = [
                _mk_turn(session_id=sid, step_index=1, img_path=img, key="a", visible_text="战斗 背包 宝可梦 逃跑", surface_hash="h1"),
                _mk_turn(session_id=sid, step_index=2, img_path=img, key="up", visible_text="战斗 背包 宝可梦 逃跑", surface_hash="h2"),
                _mk_turn(session_id=sid, step_index=3, img_path=img, key="a", visible_text="全新剧情界面 第一幕开始 线索记录", surface_hash="h3"),
                _mk_turn(session_id=sid, step_index=4, img_path=img, key="a", visible_text="第二阶段任务目标 收集三把钥匙 开启大门", surface_hash="h4"),
            ]
            g_r1 = grade_meta_recovery_incident(turns_r1, incident_index=1, meta_event={"sessionId": sid, "timelineEpoch": 0, "outcomeGrade": "R1"})
            self.assertEqual(g_r1["grade"], "R1", g_r1)
            self.assertEqual(g_r1["reason"], "explicit_r1_runtime_ceiling")
            self.assertFalse(g_r1["allow_sft"])

            # Subcase B: evalBefore={} -> evalAfter={"objectiveScore": 0} MUST NOT trigger `score_advanced`!
            turns_no_base = [
                _mk_turn(session_id=sid, step_index=1, img_path=img, key="a", visible_text="战斗 背包 宝可梦 逃跑", surface_hash="nb1", eval_before={}, eval_after={}),
                _mk_turn(
                    session_id=sid,
                    step_index=2,
                    img_path=img,
                    key="up",
                    visible_text="战斗 背包 宝可梦 逃跑",
                    surface_hash="nb2",
                    eval_before={},  # No baseline score!
                    eval_after={"objectiveScore": 0, "isTerminal": False},
                ),
                _mk_turn(
                    session_id=sid,
                    step_index=3,
                    img_path=img,
                    key="b",
                    visible_text="背包 伤药 解毒药 精灵球",
                    surface_hash="nb3",
                    eval_before={},
                    eval_after={"objectiveScore": 0, "isTerminal": False},
                    ui_changed=False,
                ),
            ]
            g_nb = grade_meta_recovery_incident(turns_no_base, incident_index=1)
            self.assertNotIn("score_advanced", g_nb["progress_signals"])
            self.assertEqual(g_nb["grade"], "R1", g_nb)

            # Subcase C: Un-dispatched / unclosed-receipt / policy-blocked turn MUST be blocked even before terminal win!
            win_follow = _mk_turn(
                session_id=sid,
                step_index=3,
                img_path=img,
                key="a",
                visible_text="自动过场胜利！",
                surface_hash="w3",
                eval_before={"objectiveScore": 0, "isTerminal": False},
                eval_after={"objectiveScore": 10, "isTerminal": True, "terminalOutcome": "win"},
            )
            for bad_kwargs in (
                {"dispatched": False},
                {"receipt_closed": False},
                {"blocked_by_policy": True},
                {"unexpected_effects": ["policy-blocked: forbidden_button"]},
            ):
                t_bad = _mk_turn(session_id=sid, step_index=2, img_path=img, key="up", visible_text="战斗 背包 宝可梦 逃跑", surface_hash="b2", **bad_kwargs)
                g_bad = grade_meta_recovery_incident([turns_r1[0], t_bad, win_follow], incident_index=1)
                self.assertEqual(g_bad["grade"], "R0", (bad_kwargs, g_bad))
                self.assertFalse(g_bad["allow_sft"])

            # Subcase D: `metaReflection.mode == "shadow"` MUST NEVER enter runtime incidents or emit SFT!
            t_shadow = _mk_turn(
                session_id=sid,
                step_index=2,
                img_path=img,
                key="up",
                visible_text="战斗 背包 宝可梦 逃跑",
                surface_hash="sh2",
                meta_reflection={
                    "mode": "shadow",
                    "consumedVerdict": {"requestId": f"{sid}:mrs:s1:e0", "classification": "belief_trap_loop"},
                },
            )
            run_dir = root / "shadow_run"
            _write_episode(run_dir, "ep_shadow", [turns_r1[0], t_shadow, win_follow])
            bundle = extract_meta_recovery_samples([run_dir], root / "out_shadow", offline_fallback=False)
            self.assertEqual(bundle["stats"]["skipped_shadow_mode"], 1)
            self.assertEqual(bundle["stats"]["incidents_total"], 0)
            self.assertEqual(bundle["stats"]["emitted_detoxed_recovery_sft"], 0)

    # ------------------------------------------------------------------
    # R2-14: Strict `(sessionId, timelineEpoch)` isolation & exact event correlation
    # ------------------------------------------------------------------
    def test_r2_14_strict_session_epoch_isolation_and_exact_event_correlation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img0 = root / "e0.png"
            img1 = root / "e1.png"
            _write_png(img0, rgb=(20, 40, 60))
            _write_png(img1, rgb=(180, 90, 40))

            # Subcase A: Session A has R0 event at step 24 in run-level events; Session B at step 24 MUST NOT inherit it!
            run_dir = root / "cross_sess_run"
            sess_b_turns = [
                _mk_turn(session_id="session-B", step_index=23, img_path=img0, key="a", visible_text="战斗 背包 宝可梦 逃跑", surface_hash="b23"),
                _mk_turn(
                    session_id="session-B",
                    step_index=24,
                    img_path=img0,
                    key="up",
                    visible_text="战斗 背包 宝可梦 逃跑",
                    surface_hash="b24",
                    meta_reflection={
                        "mode": "active",
                        "consumedVerdict": {"requestId": "session-B:mrs:s23:e0", "classification": "belief_trap_loop"},
                    },
                ),
                _mk_turn(
                    session_id="session-B",
                    step_index=25,
                    img_path=img1,
                    key="a",
                    visible_text="战胜对手获得徽章！",
                    surface_hash="b25",
                    eval_before={"objectiveScore": 0, "isTerminal": False},
                    eval_after={"objectiveScore": 1, "isTerminal": True, "terminalOutcome": "win"},
                ),
            ]
            _write_episode(
                run_dir,
                "ep_sess_b",
                sess_b_turns,
                run_level_events=[
                    {
                        "schemaVersion": "meta_recovery_event.v1",
                        "eventId": "mrev-session-A:mrs:s23:e0",
                        "sessionId": "session-A",
                        "timelineEpoch": 0,
                        "appliedStep": 24,
                        "outcomeGrade": "R0",
                        "outcome": "relapsed",
                    }
                ],
            )
            bundle_b = extract_meta_recovery_samples([run_dir], root / "out_b", offline_fallback=False)
            self.assertEqual(bundle_b["stats"]["grade_R3"], 1, bundle_b["stats"])
            self.assertEqual(bundle_b["stats"]["grade_R0"], 0, bundle_b["stats"])
            self.assertEqual(bundle_b["stats"]["emitted_detoxed_recovery_sft"], 1)

            # Subcase B: Same JSONL with `timelineEpoch=0` (stalled loop) followed by `timelineEpoch=1` (post-restore win)!
            # Epoch 0 incident MUST NOT see Epoch 1's terminal win, AND Epoch 1 dual-frame MUST NOT attach Epoch 0's image!
            run_ep = root / "multi_epoch_run"
            multi_epoch_turns = [
                _mk_turn(session_id="sess-restore", timeline_epoch=0, step_index=1, img_path=img0, key="a", visible_text="战斗 背包 宝可梦 逃跑", surface_hash="e0-1"),
                _mk_turn(
                    session_id="sess-restore",
                    timeline_epoch=0,
                    step_index=2,
                    img_path=img0,
                    key="a",
                    visible_text="战斗 背包 宝可梦 逃跑",
                    surface_hash="e0-2",
                    meta_reflection={
                        "mode": "active",
                        "consumedVerdict": {"requestId": "sess-restore:mrs:s1:e0", "classification": "belief_trap_loop"},
                    },
                ),
                # Restored to timelineEpoch=1!
                _mk_turn(
                    session_id="sess-restore",
                    timeline_epoch=1,
                    step_index=3,
                    img_path=img1,
                    key="up",
                    visible_text="新世界线 分支决策菜单 选项甲 选项乙",
                    surface_hash="e1-3",
                    enable_thinking=True,
                    meta_reflection={
                        "mode": "active",
                        "activeEventIdAtDecision": "mrev-sess-restore:mrs:s2:e1",
                        "consumedVerdict": {"requestId": "sess-restore:mrs:s2:e1", "classification": "belief_trap_loop"},
                    },
                ),
                _mk_turn(
                    session_id="sess-restore",
                    timeline_epoch=1,
                    step_index=4,
                    img_path=img1,
                    key="a",
                    visible_text="新世界线成功通关！",
                    surface_hash="e1-4",
                    eval_before={"objectiveScore": 0, "isTerminal": False},
                    eval_after={"objectiveScore": 5, "isTerminal": True, "terminalOutcome": "win"},
                ),
            ]
            _write_episode(
                run_ep,
                "ep_restore",
                multi_epoch_turns,
                events=[
                    {
                        "schemaVersion": "meta_recovery_event.v1",
                        "eventId": "mrev-sess-restore:mrs:s2:e1",
                        "sessionId": "sess-restore",
                        "timelineEpoch": 1,
                        "appliedStep": 3,
                        "evaluatedAtStep": 4,
                        "outcomeGrade": "R3",
                    }
                ],
            )
            bundle_ep = extract_meta_recovery_samples([run_ep], root / "out_ep", enable_dual_frame=True, offline_fallback=False)
            self.assertEqual(bundle_ep["stats"]["grade_R0"], 1, bundle_ep["incidents"])
            self.assertEqual(bundle_ep["stats"]["grade_R3"], 1, bundle_ep["incidents"])
            self.assertEqual(len(bundle_ep["detoxed_recovery_sft"]), 1)
            sft_e1 = bundle_ep["detoxed_recovery_sft"][0]
            self.assertEqual(sft_e1["sash_meta"]["timeline_epoch"], 1)
            self.assertEqual(sft_e1["sash_meta"]["incident_id"], "mrev-sess-restore:mrs:s2:e1")
            # Dual-frame MUST NOT leak Epoch 0's `e0.png` into Epoch 1's first turn!
            self.assertEqual(len(sft_e1["images"]), 1)
            self.assertTrue(sft_e1["images"][0].endswith("e1.png"))

    # ------------------------------------------------------------------
    # R2-16: Cross-language TS/Python canonical action signature parity
    # ------------------------------------------------------------------
    def test_r2_16_cross_language_canonical_action_signature_parity(self) -> None:
        self.assertEqual(normalize_text_for_ngrams("  『确认·提交』! "), "确认提交")

        # 1. Native `metaReflection.canonicalActionSignature` wins immediately
        t_native = {"chosenPayload": {"kind": "act", "action": {"op": "press_key", "key": "a"}}, "metaReflection": {"canonicalActionSignature": "press_key:a@focus:战斗"}}
        self.assertEqual(extract_turn_action_signature(t_native), "press_key:a@focus:战斗")

        # 2. Decision hub confirm key with focus -> `@focus:<norm>`
        hub_obs = {
            "interactionRole": "decision_hub",
            "layerV2": {"focus": {"label": "「战斗」"}},
            "visibleTextBlocks": [{"text": "战斗 背包 宝可梦 逃跑"}],
        }
        self.assertEqual(
            extract_turn_action_signature({"chosenPayload": {"kind": "act", "action": {"op": "press_key", "key": "A"}}, "observationBefore": hub_obs}),
            "press_key:a@focus:战斗",
        )

        # 3. 32px click bucketing (`click:xy(x,y)`), `macro:<id>`, semantic DOM click, scroll, select, dialogue_advance
        self.assertEqual(extract_turn_action_signature({"op": "click", "x": 648, "y": 600}), "click:xy(640,608)")
        self.assertEqual(extract_turn_action_signature({"chosenPayload": {"kind": "run_macro", "macroId": "Battle_Opener"}}), "macro:battleopener")
        self.assertEqual(
            extract_turn_action_signature(
                {
                    "chosenPayload": {"kind": "act", "action": {"op": "click", "ref": "e12"}},
                    "observationBefore": {"elements": [{"ref": "e12", "name": "确认提交！", "disabled": False}]},
                }
            ),
            "click:确认提交",
        )
        self.assertEqual(
            extract_turn_action_signature({"chosenPayload": {"kind": "act", "action": {"op": "scroll", "deltaY": 320}, "targetKey": "Card List"}}),
            "scroll:cardlist:down",
        )
        self.assertEqual(
            extract_turn_action_signature({"chosenPayload": {"kind": "act", "action": {"op": "select", "ref": "e5", "value": "Hard Mode"}, "targetKey": "Difficulty"}}),
            "select:difficulty=hardmode",
        )
        self.assertEqual(
            extract_turn_action_signature(
                {
                    "chosenPayload": {"kind": "act", "action": {"op": "click", "ref": "e1"}, "targetKey": "证人你刚才说十一点看到了钥匙"},
                    "observationBefore": {"interactionRole": "dialogue_advance"},
                }
            ),
            "click:dialogue_advance",
        )

        # 4. Focus-aware relapse grading:
        #    cooled = `press_key:a@focus:逃跑` -> followup `press_key:a@focus:逃跑` = R0 relapse;
        #    followup `press_key:a@focus:战斗` (different focus!) = NOT a relapse -> R3!
        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "f.png"
            _write_png(img)
            sid = "s-focus"
            base = [
                _mk_turn(session_id=sid, step_index=1, img_path=img, key="a", visible_text="战斗 背包 宝可梦 逃跑", surface_hash="h1", focus_label="逃跑", interaction_role="decision_hub"),
                _mk_turn(session_id=sid, step_index=2, img_path=img, key="up", visible_text="战斗 背包 宝可梦 逃跑", surface_hash="h2", focus_label="逃跑", interaction_role="decision_hub"),
            ]
            ev = {"sessionId": sid, "timelineEpoch": 0, "cooledActionSignature": "press_key:a@focus:逃跑"}
            relapse_follow = [
                _mk_turn(session_id=sid, step_index=3, img_path=img, key="a", visible_text="战斗 背包 宝可梦 逃跑", surface_hash="h3", focus_label="逃跑", interaction_role="decision_hub"),
                _mk_turn(session_id=sid, step_index=4, img_path=img, key="a", visible_text="全新画面结束", surface_hash="h4", eval_before={"objectiveScore": 0}, eval_after={"objectiveScore": 1, "isTerminal": True, "terminalOutcome": "win"}),
            ]
            g_rel = grade_meta_recovery_incident([*base, *relapse_follow], incident_index=1, meta_event=ev)
            self.assertEqual(g_rel["grade"], "R0", g_rel)
            self.assertTrue(g_rel["relapsed"])

            alt_focus_follow = [
                _mk_turn(session_id=sid, step_index=3, img_path=img, key="a", visible_text="战斗 背包 宝可梦 逃跑", surface_hash="h3", focus_label="战斗", interaction_role="decision_hub"),
                _mk_turn(session_id=sid, step_index=4, img_path=img, key="a", visible_text="妙蛙种子使出藤鞭！胜利！", surface_hash="h4", eval_before={"objectiveScore": 0}, eval_after={"objectiveScore": 1, "isTerminal": True, "terminalOutcome": "win"}),
            ]
            g_ok = grade_meta_recovery_incident([*base, *alt_focus_follow], incident_index=1, meta_event=ev)
            self.assertEqual(g_ok["grade"], "R3", g_ok)
            self.assertFalse(g_ok["relapsed"])

    # ------------------------------------------------------------------
    # R2-18: Verifiable Same-Context On-Policy DPO hard gate
    # ------------------------------------------------------------------
    def test_r2_18_verifiable_same_context_dpo_hard_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "dpo.png"
            _write_png(img)
            y_neg = json.dumps(
                {"mode": "act", "action": {"op": "press_key", "key": "a", "repeat": 1}, "goalStatus": "in_progress", "rationale": "Spam A.", "memoryNotes": []},
                ensure_ascii=False,
            )

            def _run_case(case_name: str, attempts: list[dict[str, Any]]) -> dict[str, Any]:
                sid = f"sess-{case_name}"
                turns = [
                    _mk_turn(session_id=sid, step_index=1, img_path=img, key="a", visible_text="战斗 背包 宝可梦 逃跑", surface_hash="h1"),
                    _mk_turn(
                        session_id=sid,
                        step_index=2,
                        img_path=img,
                        key="up",
                        visible_text="战斗 背包 宝可梦 逃跑",
                        surface_hash="h2",
                        wm_digest="strategy_bad: keep pressing A.\n[Meta-Recovery Directive (5/6 steps left)]: Press UP.",
                        llm_attempts=attempts,
                        meta_reflection={
                            "mode": "active",
                            "semanticOutcomeTag": "redirected",
                            "arbitration": {"intervention": "redirect", "originalActionSummary": "press_key a", "redirectedActionSummary": "press_key up"},
                            "consumedVerdict": {"requestId": f"{sid}:mrs:s1:e0", "classification": "belief_trap_loop", "retractedMemoryKeys": ["strategy_bad"]},
                        },
                    ),
                    _mk_turn(
                        session_id=sid,
                        step_index=3,
                        img_path=img,
                        key="a",
                        visible_text="击败对手赢得胜利！",
                        surface_hash="h3",
                        eval_before={"objectiveScore": 0, "isTerminal": False},
                        eval_after={"objectiveScore": 1, "isTerminal": True, "terminalOutcome": "win"},
                    ),
                ]
                run_dir = root / f"run_{case_name}"
                _write_episode(run_dir, "ep1", turns)
                return extract_meta_recovery_samples([run_dir], root / f"out_{case_name}", offline_fallback=False)

            valid_sys = "You are AIRI.\nGoal: Win battle.\nAllowed press_key keys: [up, down, left, right, a, b, start, select]"
            valid_usr = "Step 2 | mode=pixel | hash=h2\n\nWorking Memory:\nstrategy_bad: keep pressing A.\n\nAvailable Hardware Keys: [up, down, left, right, a, b, start, select]"
            img_b64 = base64.b64encode(img.read_bytes()).decode("ascii")
            valid_sha = compute_runtime_prompt_sha256(
                enable_thinking=False,
                system_prompt=valid_sys,
                user_prompt=valid_usr,
                images_base64=[img_b64],
            )
            valid_attempt = {
                "attemptIndex": 1,
                "phase": "audit_rejected",
                "rejectionReasons": ["mrs_decision_edge_cooling_redirect"],
                "enableThinking": False,
                "systemPrompt": valid_sys,
                "userPrompt": valid_usr,
                "rawOutput": y_neg,
                "attachedImageCount": 1,
                "zoomImagesAttached": 0,
                "scratchpadLineCount": 0,
                "promptSha256": valid_sha,
            }

            # All 8 unverified variants MUST block Stream A DPO (`skipped_unverified_same_context == 1`) while STILL emitting Stream B SFT!
            bad_cases: list[tuple[str, list[dict[str, Any]]]] = [
                ("missing_tag", [{**valid_attempt, "phase": "accepted_act", "rejectionReasons": []}]),
                ("attempt_idx_2", [{**valid_attempt, "attemptIndex": 2}]),
                ("missing_attempt_idx", [{k: v for k, v in valid_attempt.items() if k != "attemptIndex"}]),
                ("zoom_attached", [{**valid_attempt, "zoomImagesAttached": 1}]),
                ("scratchpad_count", [{**valid_attempt, "scratchpadLineCount": 1}]),
                ("scratchpad_text", [{**valid_attempt, "userPrompt": valid_attempt["userPrompt"] + "\n\nTool Scratchpad (this turn):\n- zoom ok"}]),
                ("img_count_mismatch", [{**valid_attempt, "attachedImageCount": 2}]),
                ("missing_sha256", [{k: v for k, v in valid_attempt.items() if k != "promptSha256"}]),
            ]
            for name, atts in bad_cases:
                res = _run_case(name, atts)
                self.assertEqual(res["stats"]["emitted_detoxed_recovery_sft"], 1, (name, res["stats"]))
                self.assertEqual(res["stats"]["emitted_same_context_dpo"], 0, (name, res["stats"]))
                self.assertEqual(res["stats"]["skipped_unverified_same_context"], 1, (name, res["stats"]))

            # Clean verifiable first-attempt redirect emits BOTH Stream B (detoxed, no strategy_bad/directive) AND Stream A (recorded attempt x_poisoned)!
            ok_res = _run_case("verified_ok", [valid_attempt])
            self.assertEqual(ok_res["stats"]["emitted_detoxed_recovery_sft"], 1, ok_res["stats"])
            self.assertEqual(ok_res["stats"]["emitted_same_context_dpo"], 1, ok_res["stats"])
            sft_u = ok_res["detoxed_recovery_sft"][0]["messages"][1]["content"]
            dpo_u = ok_res["same_context_dpo"][0]["messages"][1]["content"]
            # Stream B stripped directive AND retracted `strategy_bad`; Stream A preserved exact recorded attempt input!
            self.assertNotIn("[Meta-Recovery Directive", sft_u)
            self.assertNotIn("strategy_bad", sft_u)
            self.assertIn("strategy_bad: keep pressing A.", dpo_u)
            self.assertNotEqual(sft_u, dpo_u)
            self.assertTrue(audit_atomic_sample_m2_6(ok_res["detoxed_recovery_sft"][0])["ok"])
            self.assertTrue(audit_atomic_sample_m2_6(ok_res["same_context_dpo"][0])["ok"])

    # ------------------------------------------------------------------
    # V2-10: Exact TS `stages.ts:586-605` promptSha256 parity (dual-frame + verbatim user)
    # ------------------------------------------------------------------
    def test_v2_10_exact_ts_prompt_sha256_json_stringify_parity_and_strict_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_prev = root / "f1.png"
            img_cur = root / "f2.png"
            img_fake_same_name = root / "other" / "f2.png"
            _write_png(img_prev, rgb=(10, 20, 30))
            _write_png(img_cur, rgb=(200, 120, 40))
            _write_png(img_fake_same_name, rgb=(99, 99, 99))

            # Reproduce exact TS `stages.ts:593-599` JSON.stringify({enableThinking, system, user, imageSha256s})
            # Deliberately include a trailing newline in `user` to prove Python does NOT `.strip()` before hashing!
            sys_raw = "You are AIRI.\nGoal: Escape battle trap.\nAllowed press_key keys: [up, down, left, right, a, b, start, select]"
            usr_raw = "Step 2 | mode=pixel | hash=h2\n\nWorking Memory:\nstrategy_x: press a\n\nAvailable Hardware Keys: [up, down, left, right, a, b, start, select]\n"
            prev_b64 = base64.b64encode(img_prev.read_bytes()).decode("ascii")
            cur_b64 = base64.b64encode(img_cur.read_bytes()).decode("ascii")
            ts_json_str = (
                '{"enableThinking":true,'
                f'"system":{json.dumps(sys_raw, ensure_ascii=False)},'
                f'"user":{json.dumps(usr_raw, ensure_ascii=False)},'
                f'"imageSha256s":["{sha256_text(prev_b64)}","{sha256_text(cur_b64)}"]'
                "}"
            )
            ts_prompt_sha = hashlib.sha256(ts_json_str.encode("utf-8")).hexdigest()
            self.assertEqual(
                compute_runtime_prompt_sha256(
                    enable_thinking=True,
                    system_prompt=sys_raw,
                    user_prompt=usr_raw,
                    images_base64=[prev_b64, cur_b64],
                ),
                ts_prompt_sha,
            )

            y_neg = '<think>Spam A.</think>\n{"mode":"act","action":{"op":"press_key","key":"a","repeat":1},"goalStatus":"in_progress","rationale":"Spam A.","memoryNotes":[]}'

            def _run_dual(sha_override: str, attached_imgs: list[str] | None = None) -> dict[str, Any]:
                sid = f"v210-{sha_override[:6]}-{len(attached_imgs or [])}"
                att: dict[str, Any] = {
                    "attemptIndex": 1,
                    "phase": "audit_rejected",
                    "rejectionReasons": ["mrs_decision_edge_cooling_redirect"],
                    "enableThinking": True,
                    "systemPrompt": sys_raw,
                    "userPrompt": usr_raw,
                    "rawOutput": y_neg,
                    "attachedImageCount": 2,
                    "zoomImagesAttached": 0,
                    "scratchpadLineCount": 0,
                    "promptSha256": sha_override,
                }
                if attached_imgs is not None:
                    att["attachedImages"] = attached_imgs
                turns = [
                    _mk_turn(session_id=sid, step_index=1, img_path=img_prev, key="a", visible_text="战斗 背包 宝可梦 逃跑", surface_hash="h1"),
                    _mk_turn(
                        session_id=sid,
                        step_index=2,
                        img_path=img_cur,
                        key="up",
                        visible_text="战斗 背包 宝可梦 逃跑",
                        surface_hash="h2",
                        enable_thinking=True,
                        llm_attempts=[att],
                        meta_reflection={
                            "mode": "active",
                            "semanticOutcomeTag": "redirected",
                            "arbitration": {"intervention": "redirect", "originalActionSummary": "press_key a", "redirectedActionSummary": "press_key up"},
                            "consumedVerdict": {"requestId": f"{sid}:mrs:s1:e0", "classification": "belief_trap_loop"},
                        },
                    ),
                    _mk_turn(
                        session_id=sid,
                        step_index=3,
                        img_path=img_cur,
                        key="a",
                        visible_text="击败对手获胜！",
                        surface_hash="h3",
                        eval_before={"objectiveScore": 0, "isTerminal": False},
                        eval_after={"objectiveScore": 1, "isTerminal": True, "terminalOutcome": "win"},
                    ),
                ]
                rdir = root / f"run_{sid}"
                _write_episode(rdir, "ep1", turns)
                return extract_meta_recovery_samples([rdir], root / f"out_{sid}", enable_dual_frame=True, offline_fallback=False)

            # 1. Exact TS promptSha256 with dual-frame ordered PNGs -> PASSES and emits verifiable On-Policy DPO!
            ok = _run_dual(ts_prompt_sha)
            self.assertEqual(ok["stats"]["emitted_same_context_dpo"], 1, ok["stats"])
            self.assertEqual(len(ok["same_context_dpo"][0]["images"]), 2)
            self.assertTrue(audit_atomic_sample_m2_6(ok["same_context_dpo"][0])["ok"])

            # 2. Tampered SHA (e.g. old NUL-concat format or wrong image bytes) -> REJECTED!
            old_format_sha = sha256_text(f"{sys_raw}\x00{usr_raw}")
            bad_sha = _run_dual(old_format_sha)
            self.assertEqual(bad_sha["stats"]["emitted_same_context_dpo"], 0)
            self.assertEqual(bad_sha["stats"]["skipped_unverified_same_context"], 1)

            # 3. Same-basename `f2.png` with DIFFERENT bytes -> REJECTED (NO basename-only match)!
            bad_bytes = _run_dual(ts_prompt_sha, attached_imgs=[str(img_prev), str(img_fake_same_name)])
            self.assertEqual(bad_bytes["stats"]["emitted_same_context_dpo"], 0)
            self.assertEqual(bad_bytes["stats"]["skipped_cross_context_dpo"], 1)

    # ------------------------------------------------------------------
    # V2-11: Block cross-event score borrowing & unify failed_sig priority
    # ------------------------------------------------------------------
    def test_v2_11_block_cross_event_score_borrowing_and_unify_failed_sig_priority(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "v11.png"
            _write_png(img)
            sid = "sess-v211"

            # Counterexample A: Step 10 (Event A, 0->0, no progress) followed IMMEDIATELY by Step 11 (Event B, 0->1, win!)
            turns = [
                _mk_turn(session_id=sid, step_index=9, img_path=img, key="a", visible_text="战斗 背包 宝可梦 逃跑", surface_hash="h9", eval_before={"objectiveScore": 0}, eval_after={"objectiveScore": 0}),
                _mk_turn(
                    session_id=sid,
                    step_index=10,
                    img_path=img,
                    key="up",
                    visible_text="战斗 背包 宝可梦 逃跑",
                    surface_hash="h10",
                    eval_before={"objectiveScore": 0},
                    eval_after={"objectiveScore": 0},
                    ui_changed=False,
                    meta_reflection={
                        "mode": "active",
                        "semanticOutcomeTag": "accepted",
                        "activeEventIdAtDecision": "mrev-ev-A",
                        "consumedVerdict": {"requestId": "ev-A", "classification": "belief_trap_loop"},
                    },
                ),
                _mk_turn(
                    session_id=sid,
                    step_index=11,
                    img_path=img,
                    key="left",
                    visible_text="战斗 背包 宝可梦 逃跑",
                    surface_hash="h11",
                    eval_before={"objectiveScore": 0},
                    eval_after={"objectiveScore": 1, "isTerminal": True, "terminalOutcome": "win"},
                    meta_reflection={
                        "mode": "active",
                        "semanticOutcomeTag": "advanced",
                        "activeEventIdAtDecision": "mrev-ev-B",
                        "consumedVerdict": {"requestId": "ev-B", "classification": "belief_trap_loop"},
                    },
                ),
            ]
            events = [
                {"schemaVersion": "meta_recovery_event.v1", "eventId": "mrev-ev-A", "sessionId": sid, "timelineEpoch": 0, "appliedStep": 10, "evaluatedAtStep": 10, "cooledActionSignature": "press_key:a", "outcomeGrade": "R2"},
                {"schemaVersion": "meta_recovery_event.v1", "eventId": "mrev-ev-B", "sessionId": sid, "timelineEpoch": 0, "appliedStep": 11, "evaluatedAtStep": 11, "cooledActionSignature": "press_key:a", "outcomeGrade": "R3"},
            ]
            rdir = root / "r_v211"
            _write_episode(rdir, "ep1", turns, events=events)
            res = extract_meta_recovery_samples([rdir], root / "out_v211", offline_fallback=False)
            # Event A (s10) MUST NOT borrow Event B's (s11) score jump! Only Event B (s11) earns R3 SFT!
            self.assertEqual(res["stats"]["emitted_detoxed_recovery_sft"], 1, res["incidents"])
            self.assertEqual(res["detoxed_recovery_sft"][0]["sash_meta"]["step_index"], 11)
            self.assertEqual(res["detoxed_recovery_sft"][0]["sash_meta"]["incident_id"], "mrev-ev-B")

            # Counterexample B: `cooledActionSignature="press_key:a@focus:战斗"` takes priority over unfocused `orig_prop` (`press_key:a`)
            t_pre = _mk_turn(session_id=sid, step_index=1, img_path=img, key="a", visible_text="战斗 背包 宝可梦 逃跑", surface_hash="f1", focus_label="战斗", interaction_role="decision_hub")
            t_piv = _mk_turn(
                session_id=sid,
                step_index=2,
                img_path=img,
                key="right",
                visible_text="战斗 背包 宝可梦 逃跑",
                surface_hash="f2",
                meta_reflection={"mode": "active", "originalProposal": {"kind": "act", "action": {"op": "press_key", "key": "a"}}},
            )
            t_alt = _mk_turn(session_id=sid, step_index=3, img_path=img, key="a", visible_text="战斗 背包 宝可梦 逃跑", surface_hash="f3", focus_label="逃跑", interaction_role="decision_hub")
            t_win = _mk_turn(session_id=sid, step_index=4, img_path=img, key="a", visible_text="成功撤离！", surface_hash="f4", eval_before={"objectiveScore": 0}, eval_after={"objectiveScore": 1, "isTerminal": True, "terminalOutcome": "win"})
            ev_focus = {"sessionId": sid, "timelineEpoch": 0, "cooledActionSignature": "press_key:a@focus:战斗"}
            g_focus = grade_meta_recovery_incident([t_pre, t_piv, t_alt, t_win], incident_index=1, meta_event=ev_focus)
            self.assertEqual(g_focus["grade"], "R3", g_focus)
            self.assertFalse(g_focus["relapsed"])

    # ------------------------------------------------------------------
    # V2-12: Strict `(sessionId, timelineEpoch)` attribution & content-addressed screenshots
    # ------------------------------------------------------------------
    def test_v2_12_strict_event_attribution_and_content_addressed_screenshots(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_a = root / "sess_a" / "step-001.png"
            img_b = root / "sess_b" / "step-001.png"
            _write_png(img_a, rgb=(255, 0, 0))
            _write_png(img_b, rgb=(0, 0, 255))
            bytes_a = img_a.read_bytes()
            bytes_b = img_b.read_bytes()
            self.assertNotEqual(bytes_a, bytes_b)

            # Same scenario JSONL containing two sessions with IDENTICAL basename `step-001.png`
            # + unattributed events missing `sessionId` or `timelineEpoch`!
            turns = [
                _mk_turn(session_id="sess-A", step_index=1, img_path=img_a, key="up", visible_text="战斗 背包 宝可梦 逃跑", surface_hash="ha1", meta_reflection={"mode": "active", "consumedVerdict": {"requestId": "req-A", "classification": "belief_trap_loop"}}),
                _mk_turn(session_id="sess-A", step_index=2, img_path=img_a, key="a", visible_text="A 胜利", surface_hash="ha2", eval_before={"objectiveScore": 0}, eval_after={"objectiveScore": 1, "isTerminal": True, "terminalOutcome": "win"}),
                _mk_turn(session_id="sess-B", step_index=1, img_path=img_b, key="left", visible_text="战斗 背包 宝可梦 逃跑", surface_hash="hb1", meta_reflection={"mode": "active", "consumedVerdict": {"requestId": "req-B", "classification": "belief_trap_loop"}}),
                _mk_turn(session_id="sess-B", step_index=2, img_path=img_b, key="a", visible_text="B 胜利", surface_hash="hb2", eval_before={"objectiveScore": 0}, eval_after={"objectiveScore": 1, "isTerminal": True, "terminalOutcome": "win"}),
            ]
            unattributed_evs = [
                # Missing `sessionId` (would wrongly poison both sess-A and sess-B as R0 if wildcard-matched!)
                {"eventId": "mrev-no-sid", "timelineEpoch": 0, "appliedStep": 1, "outcomeGrade": "R0", "outcome": "relapsed"},
                # Missing `timelineEpoch` (would wrongly poison sess-B as R0!)
                {"eventId": "mrev-req-B", "sessionId": "sess-B", "appliedStep": 1, "outcomeGrade": "R0", "outcome": "relapsed"},
            ]
            rdir = root / "r_v212"
            _write_episode(rdir, "ep_shared", turns, events=unattributed_evs)
            out_dir = root / "out_v212"
            res = extract_meta_recovery_samples([rdir], out_dir, offline_fallback=False)

            # Both unattributed events counted as diagnostic only; BOTH sess-A & sess-B emit clean R3 SFT!
            self.assertEqual(res["stats"]["unattributed_meta_events"], 2, res["stats"])
            self.assertEqual(res["stats"]["emitted_detoxed_recovery_sft"], 2, res["stats"])

            # Content-addressed screenshots: distinct files preserving exact red vs blue PNG bytes!
            img_rel_a = res["detoxed_recovery_sft"][0]["images"][0]
            img_rel_b = res["detoxed_recovery_sft"][1]["images"][0]
            self.assertNotEqual(img_rel_a, img_rel_b)
            self.assertEqual((out_dir / img_rel_a).read_bytes(), bytes_a)
            self.assertEqual((out_dir / img_rel_b).read_bytes(), bytes_b)

    # ------------------------------------------------------------------
    # V2-13: Unified admission gate (shadow Stream C, missing dispatch, policy markers)
    # ------------------------------------------------------------------
    def test_v2_13_unified_admission_gate_shadow_stream_c_missing_dispatch_and_policy_markers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "v13.png"
            _write_png(img)
            sid = "sess-v213"

            # 1. `mode="shadow"` + `semanticOutcomeTag="dismissed"` MUST NOT enter Stream C!
            t_shadow_dismiss = _mk_turn(
                session_id=sid,
                step_index=1,
                img_path=img,
                key="a",
                visible_text="与训练家的对战时不能逃跑！",
                surface_hash="sd1",
                meta_reflection={"mode": "shadow", "semanticOutcomeTag": "dismissed"},
            )
            # 2. New policy markers (`forbidden_control_blocked`, `coordinate_hit_unverified`, `live-consequence-blocked`, `in_place_identity_mutated`)
            #    MUST block Stream C & Stream B even when dispatched=True and receiptClosed=True!
            blocked_turns = [
                _mk_turn(
                    session_id=sid,
                    step_index=2 + i,
                    img_path=img,
                    key="a",
                    visible_text="与训练家的对战时不能逃跑！",
                    surface_hash=f"bp{i}",
                    unexpected_effects=[marker],
                    meta_reflection={"mode": "active", "semanticOutcomeTag": "dismissed"},
                )
                for i, marker in enumerate(
                    (
                        "forbidden_control_blocked",
                        "coordinate_hit_unverified",
                        "live-consequence-blocked",
                        "in_place_identity_mutated",
                    )
                )
            ]
            # 3. Missing `dispatched` or `receiptClosed` fields MUST be blocked from Stream C & Stream B!
            t_missing_disp = _mk_turn(
                session_id=sid,
                step_index=10,
                img_path=img,
                key="a",
                visible_text="与训练家的对战时不能逃跑！",
                surface_hash="md10",
                meta_reflection={"mode": "active", "semanticOutcomeTag": "dismissed"},
            )
            t_missing_disp.pop("dispatched", None)
            t_missing_rc = _mk_turn(
                session_id=sid,
                step_index=11,
                img_path=img,
                key="a",
                visible_text="与训练家的对战时不能逃跑！",
                surface_hash="mr11",
                meta_reflection={"mode": "active", "semanticOutcomeTag": "dismissed"},
            )
            t_missing_rc.pop("receiptClosed", None)

            rdir = root / "r_v213"
            _write_episode(rdir, "ep_guard_block", [t_shadow_dismiss, *blocked_turns, t_missing_disp, t_missing_rc])
            res = extract_meta_recovery_samples([rdir], root / "out_v213", offline_fallback=False, max_repetition_guard_ratio=None)
            self.assertEqual(res["stats"]["emitted_repetition_guard_sft"], 0, res["stats"])
            self.assertGreaterEqual(res["stats"]["skipped_shadow_mode"], 1)

            # Also verify `grade_meta_recovery_incident` directly blocks `forbidden_control_blocked` and missing `dispatched`!
            win_t = _mk_turn(session_id=sid, step_index=12, img_path=img, key="a", visible_text="胜利！", surface_hash="w12", eval_before={"objectiveScore": 0}, eval_after={"objectiveScore": 1, "isTerminal": True, "terminalOutcome": "win"})
            self.assertEqual(grade_meta_recovery_incident([blocked_turns[0], win_t], incident_index=0)["grade"], "R0")
            self.assertEqual(grade_meta_recovery_incident([t_missing_disp, win_t], incident_index=0)["grade"], "R0")
            self.assertEqual(grade_meta_recovery_incident([t_missing_rc, win_t], incident_index=0)["grade"], "R0")

    # ------------------------------------------------------------------
    # V2-14 + R2-23 small budget + V1-07 all-badge cards Pass 3 parity
    # ------------------------------------------------------------------
    def test_v2_14_and_r2_23_v1_07_memory_overwrite_and_small_budget_badge_footer(self) -> None:
        # 1. R2-23 small budget (`len(zone_picked) == 2`): Pass 3 MUST still reserve 1 tail footer button!
        small_modal = [
            {"ref": f"e{i}", "role": "button", "name": f"Card Option Long Label {i}", "disabled": False, "inDialog": True, "bbox": {"x": 100, "y": 80 + i * 40, "width": 200, "height": 32}}
            for i in range(1, 7)
        ] + [
            {"ref": "e7", "role": "button", "name": "确认选择", "disabled": False, "inDialog": True, "bbox": {"x": 500, "y": 640, "width": 140, "height": 40}},
        ]
        sel_small, _ = select_zone_budgeted_elements_py(small_modal, viewport_w=1280, viewport_h=720, max_enabled=2, min_per_zone=1)
        self.assertEqual(len(sel_small), 2)
        self.assertIn("e7", [e["ref"] for e in sel_small])

        # 2. V1-07 parity: 6 candidate cards ALL carrying `containerBadgeDelta` (`priority=1390`) MUST NOT veto bottom `确认选择` (`priority=1090`)!
        badge_modal = [
            {
                "ref": f"e{i}",
                "role": "button",
                "name": f"强化候选卡牌 {i} 号技能详情",
                "disabled": False,
                "inDialog": True,
                "containerBadgeDelta": ["+1"],
                "bbox": {"x": 80 + ((i - 1) % 3) * 260, "y": 80 + ((i - 1) // 3) * 120, "width": 220, "height": 90},
            }
            for i in range(1, 7)
        ] + [
            {"ref": "e7", "role": "button", "name": "确认选择", "disabled": False, "inDialog": True, "bbox": {"x": 540, "y": 640, "width": 160, "height": 40}},
        ]
        sel_badge, _ = select_zone_budgeted_elements_py(badge_modal, viewport_w=1280, viewport_h=720, max_enabled=4, min_per_zone=2)
        self.assertEqual(len(sel_badge), 4)
        self.assertIn("e7", [e["ref"] for e in sel_badge])

        # 3. V2-14: Generic packer (`_extract_raw_turn_samples`) AND recovery pipeline MUST NEVER keep unapproved LLM `memoryNotes`
        #    (neither when `memoryNotesWritten=[]` NOR when `memoryNotesWritten` is omitted)!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "v14.png"
            _write_png(img)
            poison_note = [{"key": "unapproved_hallucination", "scope": "general", "fact": "UNAPPROVED_POISON_FACT"}]
            t_packer = _mk_turn(
                session_id="sess-v214-pack",
                step_index=1,
                img_path=img,
                key="up",
                visible_text="战斗 背包 宝可梦 逃跑",
                surface_hash="p1",
                memory_notes_raw=poison_note,
                memory_notes_written=[],  # Runtime rejected LLM's memory proposal!
                eval_before={"objectiveScore": 0, "isTerminal": False},
                eval_after={"objectiveScore": 1, "isTerminal": True, "terminalOutcome": "win"},
            )
            rdir = root / "r_v214"
            _write_episode(rdir, "ep_pack", [t_packer], ep_summary={"outcome": "win"})
            stats: dict[str, int] = {"skipped_missing_image": 0, "skipped_validation_fail": 0}
            sft_pack, _ = _extract_raw_turn_samples([rdir], root / "out_pack", stats=stats, prompt_mode="v3.2")
            self.assertEqual(len(sft_pack), 1, stats)
            pack_dec = json.loads(sft_pack[0]["messages"][2]["content"])
            self.assertEqual(pack_dec["memoryNotes"], [])
            self.assertNotIn("UNAPPROVED_POISON_FACT", sft_pack[0]["messages"][2]["content"])

            # Recovery pipeline when `memoryNotesWritten` is OMITTED -> MUST also clear to `[]`, NEVER fallback to LLM `rec["memoryNotes"]`!
            t_omitted = _mk_turn(
                session_id="sess-v214-mrs",
                step_index=1,
                img_path=img,
                key="up",
                visible_text="战斗 背包 宝可梦 逃跑",
                surface_hash="m1",
                memory_notes_raw=poison_note,
                meta_reflection={"mode": "active", "consumedVerdict": {"requestId": "req-v214", "classification": "belief_trap_loop"}},
            )
            t_omitted.pop("memoryNotesWritten", None)
            t_win = _mk_turn(session_id="sess-v214-mrs", step_index=2, img_path=img, key="a", visible_text="获胜！", surface_hash="m2", eval_before={"objectiveScore": 0}, eval_after={"objectiveScore": 1, "isTerminal": True, "terminalOutcome": "win"})
            rdir2 = root / "r_v214_mrs"
            _write_episode(rdir2, "ep_mrs", [t_omitted, t_win])
            mrs_res = extract_meta_recovery_samples([rdir2], root / "out_mrs", offline_fallback=False)
            self.assertEqual(len(mrs_res["detoxed_recovery_sft"]), 1)
            mrs_dec = json.loads(mrs_res["detoxed_recovery_sft"][0]["messages"][2]["content"])
            self.assertEqual(mrs_dec["memoryNotes"], [])
            self.assertNotIn("UNAPPROVED_POISON_FACT", mrs_res["detoxed_recovery_sft"][0]["messages"][2]["content"])

    # ------------------------------------------------------------------
    # M8.2.2 Shard F2: Final 4 micro-boundaries (dst image integrity + no hardlink,
    # adjacent offline window fence, strict turn int timelineEpoch, event-level shadow)
    # ------------------------------------------------------------------
    def test_m8_2_2_f2_four_micro_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "clean.png"
            _write_png(img, rgb=(12, 180, 90))
            clean_bytes = img.read_bytes()
            clean_sha = hashlib.sha256(clean_bytes).hexdigest()
            clean_b64 = base64.b64encode(clean_bytes).decode("ascii")

            # 1. V2-10 / V2-12: Pre-corrupted destination image MUST be detected & overwritten cleanly,
            #    exported copy MUST be independent of source (no hardlink pollution), and post-export tampering MUST fail DPO!
            sys_raw = "You are AIRI.\nGoal: Win.\nAllowed press_key keys: [up, down, left, right, a, b, start, select]"
            usr_raw = "Step 2 | mode=pixel | hash=h2\n\nWorking Memory:\nstrategy_x: press a\n\nAvailable Hardware Keys: [up, down, left, right, a, b, start, select]"
            ts_sha = compute_runtime_prompt_sha256(
                enable_thinking=False,
                system_prompt=sys_raw,
                user_prompt=usr_raw,
                images_base64=[clean_b64],
            )
            y_neg = '{"mode":"act","action":{"op":"press_key","key":"a","repeat":1},"goalStatus":"in_progress","rationale":"spam a","memoryNotes":[]}'
            att = {
                "attemptIndex": 1,
                "phase": "audit_rejected",
                "rejectionReasons": ["mrs_decision_edge_cooling_redirect"],
                "enableThinking": False,
                "systemPrompt": sys_raw,
                "userPrompt": usr_raw,
                "rawOutput": y_neg,
                "attachedImageCount": 1,
                "zoomImagesAttached": 0,
                "scratchpadLineCount": 0,
                "promptSha256": ts_sha,
            }
            rdir_img = root / "r_corrupt_dst"
            out_img = root / "out_corrupt_dst"
            # Pre-plant CORRUPTED garbage at the exact expected destination path!
            corrupt_dst = out_img / f"images/atomic/mrs_{rdir_img.name}/ep1/{clean_sha[:24]}_{img.name}"
            corrupt_dst.parent.mkdir(parents=True, exist_ok=True)
            corrupt_dst.write_bytes(b"CORRUPTED_GARBAGE_BYTES_NOT_PNG")
            turns_img = [
                _mk_turn(session_id="sess-dst", step_index=1, img_path=img, key="a", visible_text="战斗 背包 宝可梦 逃跑", surface_hash="h1"),
                _mk_turn(
                    session_id="sess-dst",
                    step_index=2,
                    img_path=img,
                    key="up",
                    visible_text="战斗 背包 宝可梦 逃跑",
                    surface_hash="h2",
                    llm_attempts=[att],
                    meta_reflection={
                        "mode": "active",
                        "semanticOutcomeTag": "redirected",
                        "arbitration": {"intervention": "redirect", "originalActionSummary": "press_key a", "redirectedActionSummary": "press_key up"},
                        "consumedVerdict": {"requestId": "sess-dst:mrs:s1:e0", "classification": "belief_trap_loop"},
                    },
                ),
                _mk_turn(session_id="sess-dst", step_index=3, img_path=img, key="a", visible_text="获胜！", surface_hash="h3", eval_before={"objectiveScore": 0}, eval_after={"objectiveScore": 1, "isTerminal": True, "terminalOutcome": "win"}),
            ]
            _write_episode(rdir_img, "ep1", turns_img)
            res_img = extract_meta_recovery_samples([rdir_img], out_img, offline_fallback=False)
            self.assertEqual(res_img["stats"]["emitted_same_context_dpo"], 1, res_img["stats"])
            self.assertEqual(corrupt_dst.read_bytes(), clean_bytes)
            # Mutate source image AFTER export -> exported training copy MUST remain intact (no hardlink!)
            img.write_bytes(b"MUTATED_SOURCE_AFTER_EXPORT")
            self.assertEqual(corrupt_dst.read_bytes(), clean_bytes)
            # Restore source, tamper destination -> direct DPO context check MUST reject `exported_image_digest_mismatch`!
            img.write_bytes(clean_bytes)
            corrupt_dst.write_bytes(b"TAMPERED_DST_POST_EXPORT")
            dpo_res, dpo_err = _recover_verifiable_same_context_for_dpo(
                turn=turns_img[1],
                mr=turns_img[1]["metaReflection"],
                meta_event=None,
                ctx={
                    "images": [f"images/atomic/mrs_{rdir_img.name}/ep1/{clean_sha[:24]}_{img.name}"],
                    "image_src_paths": [img],
                    "image_dst_paths": [corrupt_dst],
                    "image_expected_digests": [clean_sha],
                },
                step_idx=2,
                expect_think=False,
            )
            self.assertIsNone(dpo_res)
            self.assertEqual(dpo_err, "exported_image_digest_mismatch")

            # 1b. M8.2.3 symlink edge case: existing `dst` symlink pointing to `src` MUST be unlinked
            #     and replaced with an independent regular-file copy (never returning early via `resolve()` equality)!
            sym_dst = root / "sym_out" / "target.png"
            sym_dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.symlink(img, sym_dst)
                real_symlink_created = True
            except OSError:
                real_symlink_created = False
            if real_symlink_created:
                self.assertTrue(sym_dst.is_symlink())
                self.assertEqual(sym_dst.resolve(), img.resolve())
                _link_or_copy(img, sym_dst)
                self.assertFalse(sym_dst.is_symlink())
                self.assertEqual(sym_dst.read_bytes(), clean_bytes)
                img.write_bytes(b"MUTATED_AFTER_SYMLINK_REPLACE")
                self.assertEqual(sym_dst.read_bytes(), clean_bytes)
                img.write_bytes(clean_bytes)
            else:
                # Fallback on Windows hosts without Developer Mode / SeCreateSymbolicLinkPrivilege:
                # simulate `dst` existing as a symlink resolving to `src` and verify `unlink()` + independent copy!
                sym_dst.write_bytes(clean_bytes)
                unlinked: list[Path] = []
                real_is_symlink = Path.is_symlink
                real_unlink = Path.unlink

                def _fake_is_symlink(p: Path) -> bool:
                    if p == sym_dst and sym_dst not in unlinked:
                        return True
                    return real_is_symlink(p)

                def _fake_unlink(p: Path, missing_ok: bool = False) -> None:
                    if p == sym_dst:
                        unlinked.append(p)
                    return real_unlink(p, missing_ok=missing_ok)

                with mock.patch.object(Path, "is_symlink", _fake_is_symlink), mock.patch.object(Path, "unlink", _fake_unlink):
                    _link_or_copy(img, sym_dst)
                self.assertEqual(unlinked, [sym_dst])
                self.assertTrue(sym_dst.is_file())
                self.assertFalse(sym_dst.is_symlink())
                self.assertEqual(sym_dst.read_bytes(), clean_bytes)

            # 2. V2-11: Adjacent OFFLINE recovery windows — earlier offline window MUST NOT borrow later offline window's win!
            sid_off = "sess-off-fence"
            off_turns: list[dict[str, Any]] = []
            # 10 repeated dead-loop turns (steps 1..10) pressing `a` on identical screen
            for s in range(1, 11):
                off_turns.append(
                    _mk_turn(
                        session_id=sid_off,
                        step_index=s,
                        img_path=img,
                        key="a",
                        visible_text="独角虫 妙蛙种子 战斗 背包 宝可梦 逃跑 要做什么呢？",
                        surface_hash="loop-h",
                        eval_before={"objectiveScore": 0},
                        eval_after={"objectiveScore": 0},
                        ui_changed=False,
                    )
                )
            # Step 11: First offline recovery candidate (`up`, 0->0, stays on same screen, zero progress!)
            off_turns.append(
                _mk_turn(
                    session_id=sid_off,
                    step_index=11,
                    img_path=img,
                    key="up",
                    visible_text="独角虫 妙蛙种子 战斗 背包 宝可梦 逃跑 要做什么呢？",
                    surface_hash="off-11",
                    eval_before={"objectiveScore": 0},
                    eval_after={"objectiveScore": 0},
                    ui_changed=False,
                )
            )
            # Step 12: Immediately adjacent SECOND offline recovery candidate (`left`, 0->1, verified win!)
            off_turns.append(
                _mk_turn(
                    session_id=sid_off,
                    step_index=12,
                    img_path=img,
                    key="left",
                    visible_text="独角虫 妙蛙种子 战斗 背包 宝可梦 逃跑 要做什么呢？",
                    surface_hash="off-12",
                    eval_before={"objectiveScore": 0},
                    eval_after={"objectiveScore": 1, "isTerminal": True, "terminalOutcome": "win"},
                )
            )
            rdir_off = root / "r_off_fence"
            _write_episode(rdir_off, "ep_off", off_turns)
            res_off = extract_meta_recovery_samples([rdir_off], root / "out_off_fence", offline_fallback=True)
            emitted_steps = [s["sash_meta"]["step_index"] for s in res_off["detoxed_recovery_sft"]]
            self.assertNotIn(11, emitted_steps, res_off["incidents"])
            self.assertIn(12, emitted_steps, res_off["incidents"])

            # 3. V2-12: Turn with `timelineEpoch=False` or `"0"` MUST NOT silently coerce to `0` and match valid epoch 0 event!
            for bad_ep in (False, True, "0", 0.0):
                t_bad_ep = _mk_turn(session_id="sess-ep", step_index=1, img_path=img, key="up", visible_text="战斗 背包 宝可梦 逃跑", surface_hash="ep1")
                t_bad_ep["timelineEpoch"] = bad_ep
                self.assertEqual(_extract_turn_session_epoch(t_bad_ep), ("sess-ep", None))
            t_bool_ep = _mk_turn(
                session_id="sess-bool-ep",
                step_index=1,
                img_path=img,
                key="up",
                visible_text="战斗 背包 宝可梦 逃跑",
                surface_hash="be1",
                meta_reflection={"mode": "active", "consumedVerdict": {"requestId": "req-be", "classification": "belief_trap_loop"}},
            )
            t_bool_ep["timelineEpoch"] = False
            t_bool_ep["metaReflection"]["timelineEpoch"] = False
            t_bool_win = _mk_turn(session_id="sess-bool-ep", step_index=2, img_path=img, key="a", visible_text="获胜！", surface_hash="be2", eval_before={"objectiveScore": 0}, eval_after={"objectiveScore": 1, "isTerminal": True, "terminalOutcome": "win"})
            t_bool_win["timelineEpoch"] = False
            # Event has valid `timelineEpoch: 0` with `outcomeGrade: "R0"` — MUST NOT match turn whose epoch is `False`!
            ev_ep0 = [{"schemaVersion": "meta_recovery_event.v1", "eventId": "mrev-req-be", "sessionId": "sess-bool-ep", "timelineEpoch": 0, "appliedStep": 1, "outcomeGrade": "R0", "outcome": "relapsed"}]
            rdir_ep = root / "r_bool_ep"
            _write_episode(rdir_ep, "ep_bool", [t_bool_ep, t_bool_win], events=ev_ep0)
            res_ep = extract_meta_recovery_samples([rdir_ep], root / "out_bool_ep", offline_fallback=False)
            # Because `ev_ep0` did NOT match `timelineEpoch=False`, incident was NOT downgraded to R0 by epoch-0 event!
            self.assertEqual(res_ep["stats"]["grade_R0"], 0, res_ep["incidents"])
            self.assertIsNone(res_ep["incidents"][0]["timeline_epoch"])

            # 4. V2-13: Event-level `mode="shadow"` MUST block Stream C `dismissed` & offline candidates even when turn omits `metaReflection.mode`!
            sid_sh = "sess-ev-shadow"
            t_sh_dismiss = _mk_turn(
                session_id=sid_sh,
                step_index=1,
                img_path=img,
                key="a",
                visible_text="与训练家的对战时不能逃跑！",
                surface_hash="sh1",
                meta_reflection={"semanticOutcomeTag": "dismissed"},  # Deliberately omits `mode`!
            )
            t_sh_read = _mk_turn(
                session_id=sid_sh,
                step_index=2,
                img_path=img,
                key="a",
                visible_text="庭审新证词：十一点十五分钟楼锁闭记录已归档。",
                surface_hash="sh2",
                meta_reflection={"verdictApplied": {"verdict": "genuine_slow_progress"}},  # Deliberately omits `mode`!
            )
            ev_shadow = [
                {
                    "schemaVersion": "meta_recovery_event.v1",
                    "eventId": "mrev-ev-shadow-1",
                    "sessionId": sid_sh,
                    "timelineEpoch": 0,
                    "appliedStep": 1,
                    "evaluatedAtStep": 2,
                    "mode": "shadow",
                    "outcomeGrade": "R2",
                }
            ]
            rdir_sh = root / "r_ev_shadow"
            _write_episode(rdir_sh, "ep_ev_shadow", [t_sh_dismiss, t_sh_read], events=ev_shadow)
            res_sh = extract_meta_recovery_samples([rdir_sh], root / "out_ev_shadow", offline_fallback=True, max_repetition_guard_ratio=None)
            self.assertEqual(res_sh["stats"]["emitted_detoxed_recovery_sft"], 0, res_sh["stats"])
            self.assertEqual(res_sh["stats"]["emitted_repetition_guard_sft"], 0, res_sh["stats"])
            self.assertGreaterEqual(res_sh["stats"]["skipped_shadow_mode"], 1)


if __name__ == "__main__":
    unittest.main()
