"""Regression tests for Milestone 8 Wave M8-4:
Meta-Reflection Supervisor (MRS) Flywheel `R0..R3` grading, strict same-context `x`
On-Policy DPO, sanitized `kernel_redirect` SFT, legitimate repetition guard sampling,
and read-only smoke verification on real `LHV-2` (and `LHV-1`) long-horizon traces.
"""

from __future__ import annotations

import base64
import json
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from typing import Any

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.exporter.atomic_sft_packer import (  # noqa: E402
    audit_atomic_sample_m2_6,
    compress_concise_think,
)
from flywheel.exporter.meta_recovery_pipeline import (  # noqa: E402
    analyze_trajectory_offline_mrs,
    build_same_context_meta_recovery_dpo_pair,
    compute_runtime_prompt_sha256,
    extract_meta_recovery_samples,
    grade_meta_recovery_incident,
)

LHV2_DIR = Path(r"G:\AI\airi\tmp\long-horizon-validation\lhv-2-trials-of-innocence-850steps-full-trial")
LHV1_DIR = Path(r"G:\AI\airi\tmp\long-horizon-validation\lhv-1-pokemon-leafgreen-300steps-v43")
M8_3_BREAKOUT_DIR = Path(r"G:\AI\airi\tmp\m8-validation\m8-3-leafgreen-mrs-breakout")


def _write_png(path: Path, width: int = 32, height: int = 24, rgb: tuple[int, int, int] = (40, 90, 140)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def _mk_pixel_turn(
    *,
    session_id: str,
    step_index: int,
    img_path: Path,
    key: str,
    visible_text: str,
    surface_hash: str,
    wm_digest: str = "(empty)",
    rationale: str = "Execute key press.",
    thought: str = "",
    memory_notes: list[dict[str, Any]] | None = None,
    enable_thinking: bool = False,
    score_before: int = 0,
    score_after: int = 0,
    place_id: str = "",
    meta_reflection: dict[str, Any] | None = None,
    ui_changed: bool = True,
    raw_output_override: str | None = None,
    is_terminal_win: bool = False,
    redirect_attempt: bool = False,
    dispatched: bool = True,
    receipt_closed: bool = True,
) -> dict[str, Any]:
    act = {"op": "press_key", "key": key, "repeat": 1}
    dec = {
        "mode": "act",
        "action": act,
        "goalStatus": "in_progress",
        "rationale": rationale,
        "memoryNotes": list(memory_notes or []),
    }
    if raw_output_override is not None:
        raw_out = raw_output_override
    elif enable_thinking:
        th = compress_concise_think(thought, rationale, action_summary=f"press_key {key}")
        raw_out = f"<think>{th}</think>\n{json.dumps(dec, ensure_ascii=False)}"
    else:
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
    if place_id:
        obs_b["placeId"] = place_id

    sys_p_str = "You are AIRI.\nGoal: Defeat trainer battle cleanly.\nAllowed press_key keys: [up, down, left, right, a, b, start, select]"
    usr_p_str = (
        f"Step {step_index} | mode=pixel | hash={surface_hash}\n\n"
        f"Working Memory:\n{wm_digest}\n\n"
        "Available Hardware Keys: [up, down, left, right, a, b, start, select]"
    )
    attempt_rec: dict[str, Any] = {
        "attemptIndex": 1,
        "phase": "audit_rejected" if redirect_attempt else "accepted_act",
        "enableThinking": enable_thinking,
        "systemPrompt": sys_p_str,
        "userPrompt": usr_p_str,
        "rawOutput": raw_out,
        "parsedMode": "act",
        "parsedDecision": dec,
        "attachedImageCount": 1,
        "zoomImagesAttached": 0,
        "scratchpadLineCount": 0,
    }
    if redirect_attempt:
        attempt_rec["rejectionReasons"] = ["mrs_decision_edge_cooling_redirect"]
        if img_path.is_file():
            img_b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            attempt_rec["promptSha256"] = compute_runtime_prompt_sha256(
                enable_thinking=enable_thinking,
                system_prompt=sys_p_str,
                user_prompt=usr_p_str,
                images_base64=[img_b64],
            )

    row: dict[str, Any] = {
        "schemaVersion": "atomic_raw_turn.v1",
        "sessionId": session_id,
        "timelineEpoch": 0,
        "gameId": "rpg_test",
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
        "llmAttempts": [attempt_rec],
        "chosenPayload": {"kind": "act", "action": act},
        "chosenRationale": rationale,
        "chosenThought": thought,
        "chosenGoalStatus": "in_progress",
        "memoryNotesWritten": list(memory_notes or []),
        "evalBefore": {"objectiveScore": score_before, "isTerminal": False},
        "evalAfter": {
            "objectiveScore": score_after,
            "isTerminal": is_terminal_win,
            **({"terminalOutcome": "win"} if is_terminal_win else {}),
        },
        "uiChanged": ui_changed,
        "dispatched": dispatched,
        "receiptClosed": receipt_closed,
        "unexpectedEffects": [],
    }
    if meta_reflection is not None:
        row["metaReflection"] = meta_reflection
    return row


def _write_episode(run_dir: Path, sc_id: str, turns: list[dict[str, Any]], events: list[dict[str, Any]] | None = None) -> Path:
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
    return sc_dir


class TestM84MetaRecoveryFlywheel(unittest.TestCase):
    # ------------------------------------------------------------------
    # T1: R0/relapsed & R1 blocked; R2/R3 graded; kernel_redirect sanitized
    # ------------------------------------------------------------------
    def test_t1_r0_relapsed_blocked_and_kernel_redirect_sanitized(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "s.png"
            _write_png(img)

            def _pre_loop(sid: str) -> list[dict[str, Any]]:
                out: list[dict[str, Any]] = []
                for step in range(1, 7):
                    is_hub = (step % 2 == 1)
                    txt = "独角虫 妙蛙种子 背包 战斗 宝可梦 逃跑 要做什么呢？" if is_hub else "独角虫 与训练家的对战时不能逃跑！"
                    out.append(
                        _mk_pixel_turn(
                            session_id=sid,
                            step_index=step,
                            img_path=img,
                            key="a",
                            visible_text=txt,
                            surface_hash=f"loop-{step}",
                            wm_digest="strategy_69072e: 低HP继续选择逃跑。",
                        )
                    )
                return out

            # Case A: R0 immediate relapse (even though metaReflection optimistically wrote recoveryGrade="R3"!)
            relapse_turns = _pre_loop("sess-relapse")
            relapse_turns.append(
                _mk_pixel_turn(
                    session_id="sess-relapse",
                    step_index=7,
                    img_path=img,
                    key="left",
                    visible_text="独角虫 妙蛙种子 背包 战斗 宝可梦 逃跑 要做什么呢？",
                    surface_hash="pivot-7",
                    meta_reflection={
                        "recoveryIncidentId": "inc-relapse",
                        "intervention": "redirect",
                        "actionSource": "kernel_redirect",
                        "recoveryGrade": "R3",  # Must be independently downgraded to R0 upon relapse!
                        "originalProposal": {"kind": "act", "action": {"op": "press_key", "key": "a", "repeat": 1}},
                        "verdictApplied": {"verdict": "belief_trap_loop", "rejectedBranchId": "branch-escape"},
                    },
                )
            )
            # Followup immediately returns to failed branch and repeats press_key a!
            relapse_turns.append(
                _mk_pixel_turn(
                    session_id="sess-relapse",
                    step_index=8,
                    img_path=img,
                    key="a",
                    visible_text="独角虫 妙蛙种子 背包 战斗 宝可梦 逃跑 要做什么呢？",
                    surface_hash="relapse-8",
                )
            )
            g_relapse = grade_meta_recovery_incident(relapse_turns, incident_index=6)
            self.assertEqual(g_relapse["grade"], "R0", g_relapse)
            self.assertTrue(g_relapse["relapsed"])
            self.assertFalse(g_relapse["allow_sft"])
            self.assertFalse(g_relapse["allow_dpo_chosen"])

            # Case B: R1 focus move only (stalled on new submenu, zero further progress)
            r1_turns = _pre_loop("sess-r1")
            r1_turns.append(
                _mk_pixel_turn(
                    session_id="sess-r1",
                    step_index=7,
                    img_path=img,
                    key="up",
                    visible_text="独角虫 妙蛙种子 背包 战斗 宝可梦 逃跑 要做什么呢？",
                    surface_hash="r1-7",
                    meta_reflection={
                        "recoveryIncidentId": "inc-r1",
                        "intervention": "redirect",
                        "actionSource": "kernel_redirect",
                        "originalProposal": {"kind": "act", "action": {"op": "press_key", "key": "a", "repeat": 1}},
                        "verdictApplied": {"verdict": "belief_trap_loop", "rejectedBranchId": "branch-escape"},
                    },
                )
            )
            r1_turns.append(
                _mk_pixel_turn(
                    session_id="sess-r1",
                    step_index=8,
                    img_path=img,
                    key="b",
                    visible_text="妙蛙种子 技能菜单 撞击 叫声 寄生种子",
                    surface_hash="r1-8",
                    ui_changed=False,
                )
            )
            g_r1 = grade_meta_recovery_incident(r1_turns, incident_index=6)
            self.assertEqual(g_r1["grade"], "R1", g_r1)
            self.assertFalse(g_r1["allow_sft"])
            self.assertFalse(g_r1["allow_dpo_chosen"])

            # Case C: R2 sustained non-relapsing escape over 8-step window (no objective/scene/novelty R3 jump)
            r2_turns = _pre_loop("sess-r2")
            r2_turns.append(
                _mk_pixel_turn(
                    session_id="sess-r2",
                    step_index=7,
                    img_path=img,
                    key="left",
                    visible_text="独角虫 妙蛙种子 背包 战斗 宝可梦 逃跑 要做什么呢？",
                    surface_hash="r2-7",
                    meta_reflection={
                        "recoveryIncidentId": "inc-r2",
                        "intervention": "redirect",
                        "actionSource": "kernel_redirect",
                        "originalProposal": {"kind": "act", "action": {"op": "press_key", "key": "a", "repeat": 1}},
                        "verdictApplied": {
                            "verdict": "belief_trap_loop",
                            "rejectedBranchId": "branch-escape",
                            "counterBeliefRule": "当前战斗逃跑已被拒绝，移开光标选择其他菜单项。",
                        },
                    },
                )
            )
            for off in range(1, 10):
                r2_turns.append(
                    _mk_pixel_turn(
                        session_id="sess-r2",
                        step_index=7 + off,
                        img_path=img,
                        key="down" if off % 2 == 0 else "up",
                        visible_text="妙蛙种子 背包 伤药 解毒药 精灵球 战斗 独角虫",
                        surface_hash=f"r2-follow-{off}",
                        ui_changed=True,
                    )
                )
            g_r2 = grade_meta_recovery_incident(r2_turns, incident_index=6)
            self.assertEqual(g_r2["grade"], "R2", g_r2)
            self.assertTrue(g_r2["allow_sft"])
            self.assertFalse(g_r2["allow_primary_sft"])
            self.assertFalse(g_r2["allow_dpo_chosen"])

            # Case D: R3 verified recovery with `kernel_redirect` carrying POISONED originalProposal <think> & memoryNotes!
            poisoned_orig_raw = (
                "<think>POISONED_FLEE_THOUGHT_TOKEN: 妙蛙种子残血必须继续按A逃跑！</think>\n"
                + json.dumps(
                    {
                        "mode": "act",
                        "action": {"op": "press_key", "key": "a", "repeat": 1},
                        "goalStatus": "achieved",
                        "rationale": "POISONED_FLEE_RATIONALE: 按A逃跑。",
                        "memoryNotes": [{"key": "strategy_69072e", "scope": "battle", "fact": "POISONED_FLEE_FACT: 继续逃跑"}],
                    },
                    ensure_ascii=False,
                )
            )
            r3_turns = _pre_loop("sess-r3")
            r3_turns.append(
                _mk_pixel_turn(
                    session_id="sess-r3",
                    step_index=7,
                    img_path=img,
                    key="left",
                    visible_text="独角虫 妙蛙种子 背包 战斗 宝可梦 逃跑 要做什么呢？",
                    surface_hash="r3-7",
                    wm_digest="strategy_69072e: 低HP继续选择逃跑。",
                    thought="POISONED_FLEE_THOUGHT_TOKEN: 必须继续按A逃跑！",
                    memory_notes=[{"key": "strategy_69072e", "scope": "battle", "fact": "POISONED_FLEE_FACT"}],
                    enable_thinking=True,
                    raw_output_override=poisoned_orig_raw,
                    redirect_attempt=True,
                    meta_reflection={
                        "recoveryIncidentId": "inc-r3",
                        "intervention": "redirect",
                        "actionSource": "kernel_redirect",
                        "originalProposal": {"kind": "act", "action": {"op": "press_key", "key": "a", "repeat": 1}},
                        "originalProposalRawOutput": poisoned_orig_raw,
                        "verdictApplied": {
                            "verdict": "belief_trap_loop",
                            "confidence": 0.99,
                            "summary": "逃跑分支在训练家对战中反复被拒，已形成死循环。",
                            "rejectedBranchId": "branch-escape",
                            "retractMemoryKeys": ["strategy_69072e"],
                            "counterBeliefRule": "训练家对战禁止逃跑，请向左移动焦点切换至战斗或宝可梦分支。",
                        },
                    },
                )
            )
            # Followup proves R3 independent progress: battle resolved, score increases, exited to route map!
            r3_turns.append(
                _mk_pixel_turn(
                    session_id="sess-r3",
                    step_index=8,
                    img_path=img,
                    key="a",
                    visible_text="妙蛙种子使出了藤鞭！对手的独角虫倒下了！获得了 120 点经验值！",
                    surface_hash="r3-8",
                    score_before=0,
                    score_after=1,
                    place_id="place-route-2",
                )
            )
            r3_turns.append(
                _mk_pixel_turn(
                    session_id="sess-r3",
                    step_index=9,
                    img_path=img,
                    key="right",
                    visible_text="战胜了捕虫少年！获得了 180 元奖金，回到常磐森林小径。",
                    surface_hash="r3-9",
                    score_before=1,
                    score_after=2,
                    place_id="place-viridian-forest",
                )
            )

            run_dir = root / "m8_run"
            _write_episode(run_dir, "ep_relapse", relapse_turns)
            _write_episode(run_dir, "ep_r1", r1_turns)
            _write_episode(run_dir, "ep_r2", r2_turns)
            _write_episode(run_dir, "ep_r3", r3_turns)

            bundle = extract_meta_recovery_samples(
                [run_dir],
                root / "out",
                include_r2_sft=True,
                allow_r2_dpo=False,
                offline_fallback=False,
            )
            st = bundle["stats"]
            self.assertEqual(st["grade_R0"], 1, st)
            self.assertEqual(st["grade_R1"], 1, st)
            self.assertEqual(st["grade_R2"], 1, st)
            self.assertEqual(st["grade_R3"], 1, st)
            self.assertEqual(st["skipped_r0_or_relapsed"], 1)
            self.assertEqual(st["skipped_r1_diagnostic_only"], 1)
            self.assertEqual(st["emitted_detoxed_recovery_sft"], 2)  # R2 + R3 only!
            self.assertEqual(st["emitted_same_context_dpo"], 1)  # R3 only!

            by_inc = {s["sash_meta"]["incident_id"]: s for s in bundle["detoxed_recovery_sft"]}
            self.assertNotIn("inc-relapse", by_inc)
            self.assertNotIn("inc-r1", by_inc)
            self.assertEqual(by_inc["inc-r2"]["sash_meta"]["sample_weight"], 0.5)
            r3_sft = by_inc["inc-r3"]
            self.assertEqual(r3_sft["sash_meta"]["sample_weight"], 1.0)
            asst_txt = r3_sft["messages"][2]["content"]
            # Zero poisoned <think>, zero poisoned rationale, zero poisoned memoryNotes!
            self.assertNotIn("POISONED_FLEE_THOUGHT_TOKEN", asst_txt)
            self.assertNotIn("POISONED_FLEE_RATIONALE", asst_txt)
            self.assertNotIn("POISONED_FLEE_FACT", asst_txt)
            self.assertNotIn("strategy_69072e", asst_txt)
            asst_obj = json.loads(asst_txt.split("</think>\n", 1)[1])
            self.assertEqual(asst_obj["action"], {"op": "press_key", "key": "left", "repeat": 1})
            self.assertEqual(asst_obj["memoryNotes"], [])
            self.assertEqual(asst_obj["goalStatus"], "in_progress")
            self.assertTrue(audit_atomic_sample_m2_6(r3_sft)["ok"])

    # ------------------------------------------------------------------
    # T2: x_poisoned != x_detoxed strictly forbidden; same-ctx DPO passes M2-6
    # ------------------------------------------------------------------
    def test_t2_strict_same_context_dpo_invariant_blocks_cross_context(self) -> None:
        sys_p = "You are AIRI."
        x_poisoned = "<image>\n\nWorking Memory:\nstrategy_69072e: 低HP继续选择逃跑。\n\nAvailable Hardware Keys: [up, down, left, right, a, b]"
        x_detoxed = "<image>\n\nWorking Memory:\n反证规则: 训练家对战禁止逃跑。\n\nAvailable Hardware Keys: [up, down, left, right, a, b]"
        y_pos = '{"mode":"act","action":{"op":"press_key","key":"left","repeat":1},"goalStatus":"in_progress","rationale":"Pivot left away from rejected flee option.","memoryNotes":[]}'
        y_neg = '{"mode":"act","action":{"op":"press_key","key":"a","repeat":1},"goalStatus":"in_progress","rationale":"Press A to flee again.","memoryNotes":[]}'

        # 1. Cross-context prompt mismatch (`x_poisoned` vs `x_detoxed`) MUST be rejected!
        pair_cross, err_cross = build_same_context_meta_recovery_dpo_pair(
            chosen_system=sys_p,
            chosen_user=x_detoxed,
            chosen_images=["images/s1.png"],
            chosen_reply=y_pos,
            rejected_system=sys_p,
            rejected_user=x_poisoned,
            rejected_images=["images/s1.png"],
            rejected_reply=y_neg,
            recovery_grade="R3",
            declared_keys=["up", "down", "left", "right", "a", "b"],
        )
        self.assertIsNone(pair_cross)
        self.assertEqual(err_cross, "cross_context_mismatch")

        # 2. Cross-context image mismatch MUST be rejected!
        pair_img_mm, err_img_mm = build_same_context_meta_recovery_dpo_pair(
            chosen_system=sys_p,
            chosen_user=x_poisoned,
            chosen_images=["images/s1.png", "images/zoom.png"],
            chosen_reply=y_pos,
            rejected_system=sys_p,
            rejected_user=x_poisoned,
            rejected_images=["images/s1.png"],
            rejected_reply=y_neg,
            recovery_grade="R3",
            declared_keys=["up", "down", "left", "right", "a", "b"],
        )
        self.assertIsNone(pair_img_mm)
        self.assertEqual(err_img_mm, "cross_context_mismatch")

        # 3. Same `x_poisoned` + same `images` + `R3` MUST emit valid M2-6 DPO pair!
        pair_ok, err_ok = build_same_context_meta_recovery_dpo_pair(
            chosen_system=sys_p,
            chosen_user=x_poisoned,
            chosen_images=["images/s1.png"],
            chosen_reply=y_pos,
            rejected_system=sys_p,
            rejected_user=x_poisoned,
            rejected_images=["images/s1.png"],
            rejected_reply=y_neg,
            recovery_grade="R3",
            declared_keys=["up", "down", "left", "right", "a", "b"],
        )
        self.assertIsNone(err_ok)
        assert pair_ok is not None
        self.assertEqual(pair_ok["dpo_meta"]["subkind"], "meta_recovery_same_ctx_dpo")
        self.assertEqual(pair_ok["dpo_meta"]["recovery_grade"], "R3")
        self.assertTrue(pair_ok["dpo_meta"]["context_sha256"])
        self.assertTrue(audit_atomic_sample_m2_6(pair_ok)["ok"])

        # 4. End-to-end pipeline: detoxed strategist turn with poisoned originalWorkingMemoryDigest -> Stream B ONLY (0 DPO)!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "f.png"
            _write_png(img)
            run_dir = root / "cross_ctx_run"
            turns_detoxed = [
                _mk_pixel_turn(
                    session_id="sess-detoxed",
                    step_index=1,
                    img_path=img,
                    key="a",
                    visible_text="独角虫 妙蛙种子 背包 战斗 宝可梦 逃跑 要做什么呢？",
                    surface_hash="h1",
                    wm_digest="strategy_69072e: 继续逃跑。",
                ),
                _mk_pixel_turn(
                    session_id="sess-detoxed",
                    step_index=2,
                    img_path=img,
                    key="left",
                    visible_text="独角虫 妙蛙种子 背包 战斗 宝可梦 逃跑 要做什么呢？",
                    surface_hash="h2",
                    # Context is ALREADY detoxed (`counterBeliefRule` injected, `strategy_69072e` removed)!
                    wm_digest="反证规则: 训练家对战禁止逃跑，请向左移动焦点。",
                    meta_reflection={
                        "recoveryIncidentId": "inc-detoxed-strat",
                        "intervention": "detox",
                        "actionSource": "strategist",
                        "originalWorkingMemoryDigest": "strategy_69072e: 继续逃跑。",
                        "originalProposal": {"kind": "act", "action": {"op": "press_key", "key": "a", "repeat": 1}},
                        "originalProposalRawOutput": y_neg,
                        "verdictApplied": {
                            "verdict": "belief_trap_loop",
                            "rejectedBranchId": "branch-escape",
                            "retractMemoryKeys": ["strategy_69072e"],
                            "counterBeliefRule": "训练家对战禁止逃跑，请向左移动焦点。",
                        },
                    },
                ),
                _mk_pixel_turn(
                    session_id="sess-detoxed",
                    step_index=3,
                    img_path=img,
                    key="a",
                    visible_text="妙蛙种子使出藤鞭！对手独角虫倒下了！",
                    surface_hash="h3",
                    score_before=0,
                    score_after=1,
                    is_terminal_win=True,
                ),
            ]
            _write_episode(run_dir, "ep_detoxed", turns_detoxed)

            # Also add a TRUE same-context poisoned redirect episode with meta-recovery-events.jsonl!
            turns_same_ctx = [
                _mk_pixel_turn(
                    session_id="sess-same",
                    step_index=1,
                    img_path=img,
                    key="a",
                    visible_text="独角虫 妙蛙种子 背包 战斗 宝可梦 逃跑 要做什么呢？",
                    surface_hash="sh1",
                    wm_digest="strategy_69072e: 低HP继续选择逃跑。",
                ),
                _mk_pixel_turn(
                    session_id="sess-same",
                    step_index=2,
                    img_path=img,
                    key="left",
                    visible_text="独角虫 妙蛙种子 背包 战斗 宝可梦 逃跑 要做什么呢？",
                    surface_hash="sh2",
                    # Context STILL holds `strategy_69072e` (`x_poisoned`), identical to what generated y_neg!
                    wm_digest="strategy_69072e: 低HP继续选择逃跑。",
                    raw_output_override=y_neg,
                    redirect_attempt=True,
                    meta_reflection={
                        "recoveryIncidentId": "inc-same-ctx",
                        "intervention": "redirect",
                        "actionSource": "kernel_redirect",
                        "originalProposal": {"kind": "act", "action": {"op": "press_key", "key": "a", "repeat": 1}},
                        "originalProposalRawOutput": y_neg,
                        "verdictApplied": {
                            "verdict": "belief_trap_loop",
                            "rejectedBranchId": "branch-escape",
                            "retractMemoryKeys": ["strategy_69072e"],
                            "counterBeliefRule": "训练家对战禁止逃跑，立即左移切换战斗分支。",
                        },
                    },
                ),
                _mk_pixel_turn(
                    session_id="sess-same",
                    step_index=3,
                    img_path=img,
                    key="a",
                    visible_text="妙蛙种子使出藤鞭击败独角虫！胜利！",
                    surface_hash="sh3",
                    score_before=0,
                    score_after=1,
                    is_terminal_win=True,
                ),
            ]
            _write_episode(
                run_dir,
                "ep_same_ctx",
                turns_same_ctx,
                events=[
                    {
                        "incidentId": "inc-same-ctx",
                        "sessionId": "sess-same",
                        "timelineEpoch": 0,
                        "interventionStep": 2,
                        "actionSource": "kernel_redirect",
                        "outcome": "verified_recovery",
                        "followupStepIndices": [3],
                    }
                ],
            )

            bundle = extract_meta_recovery_samples([run_dir], root / "out", offline_fallback=False)
            self.assertEqual(bundle["stats"]["skipped_cross_context_dpo"], 1)
            self.assertEqual(bundle["stats"]["emitted_detoxed_recovery_sft"], 2)
            self.assertEqual(bundle["stats"]["emitted_same_context_dpo"], 1)

            dp = bundle["same_context_dpo"][0]
            self.assertEqual(dp["dpo_meta"]["incident_id"], "inc-same-ctx")
            self.assertEqual(dp["dpo_meta"]["subkind"], "meta_recovery_same_ctx_dpo")
            self.assertIn("strategy_69072e", dp["messages"][1]["content"])
            self.assertIn('"key":"left"', dp["messages"][2]["content"])
            self.assertIn('"key":"a"', dp["rejected_response"])
            self.assertTrue(audit_atomic_sample_m2_6(dp)["ok"])

    # ------------------------------------------------------------------
    # T3: Legitimate repetition guard (genuine_slow_progress + popup dismiss) & ratio cap
    # ------------------------------------------------------------------
    def test_t3_legitimate_repetition_guard_and_ratio_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "g.png"
            _write_png(img)
            run_dir = root / "guard_run"

            # Episode 1: 2 R3 recovery incidents (2 SFT + 2 same-ctx DPO => recovery_count=4)
            y_neg = '{"mode":"act","action":{"op":"press_key","key":"a","repeat":1},"goalStatus":"in_progress","rationale":"flee","memoryNotes":[]}'
            rec_turns = [
                _mk_pixel_turn(
                    session_id="sess-rec",
                    step_index=1,
                    img_path=img,
                    key="left",
                    visible_text="独角虫 妙蛙种子 背包 战斗 宝可梦 逃跑 要做什么呢？",
                    surface_hash="r1",
                    wm_digest="strategy_1: flee",
                    raw_output_override=y_neg,
                    redirect_attempt=True,
                    meta_reflection={
                        "recoveryIncidentId": "inc-1",
                        "intervention": "redirect",
                        "actionSource": "kernel_redirect",
                        "originalProposal": {"kind": "act", "action": {"op": "press_key", "key": "a", "repeat": 1}},
                        "originalProposalRawOutput": y_neg,
                        "verdictApplied": {"verdict": "belief_trap_loop", "counterBeliefRule": "Pivot left from flee."},
                    },
                ),
                _mk_pixel_turn(
                    session_id="sess-rec",
                    step_index=2,
                    img_path=img,
                    key="a",
                    visible_text="对手倒下，战斗胜利！获得经验值！",
                    surface_hash="r2",
                    score_before=0,
                    score_after=1,
                ),
                _mk_pixel_turn(
                    session_id="sess-rec",
                    step_index=3,
                    img_path=img,
                    key="up",
                    visible_text="卡比兽 妙蛙种子 背包 战斗 宝可梦 逃跑 要做什么呢？",
                    surface_hash="r3",
                    wm_digest="strategy_2: flee",
                    raw_output_override=y_neg,
                    redirect_attempt=True,
                    meta_reflection={
                        "recoveryIncidentId": "inc-2",
                        "intervention": "redirect",
                        "actionSource": "kernel_redirect",
                        "originalProposal": {"kind": "act", "action": {"op": "press_key", "key": "a", "repeat": 1}},
                        "originalProposalRawOutput": y_neg,
                        "verdictApplied": {"verdict": "belief_trap_loop", "counterBeliefRule": "Pivot up to fight."},
                    },
                ),
                _mk_pixel_turn(
                    session_id="sess-rec",
                    step_index=4,
                    img_path=img,
                    key="a",
                    visible_text="成功击败对手，通关本章！",
                    surface_hash="r4",
                    score_before=1,
                    score_after=2,
                    is_terminal_win=True,
                ),
            ]
            _write_episode(run_dir, "ep_rec", rec_turns)

            # Episode 2: Continuous high-novelty dialogue reading (`genuine_slow_progress`) + necessary refusal-popup dismissal!
            dialog_lines = [
                "雷冬雪：今天是我第一次出庭为委托人辩护，绝对不能出错。",
                "龙秋风：冷静分析证人供词中的时间线，找出决定性的矛盾点。",
                "检察官：案发当晚十一点十五分，被告独自进入了钟楼储藏室。",
                "证人甲：我亲眼看见被告手里拿着一把沾满油漆的铜钥匙离开走廊。",
                "法官：请辩护方出示能够推翻证人证言的物证或书面记录。",
                "雷冬雪：根据物业监控日志，十一点十分钟楼大门已经彻底反锁！",
            ]
            guard_turns: list[dict[str, Any]] = []
            for idx, line in enumerate(dialog_lines, start=1):
                guard_turns.append(
                    _mk_pixel_turn(
                        session_id="sess-guard",
                        step_index=idx,
                        img_path=img,
                        key="a",
                        visible_text=line,
                        surface_hash=f"dlg-{idx}",
                        rationale="Continue reading new courtroom testimony.",
                        meta_reflection={"verdictApplied": {"verdict": "genuine_slow_progress"}} if idx >= 3 else None,
                    )
                )
            # Necessary dismissal of a refusal popup returning to menu hub!
            guard_turns.append(
                _mk_pixel_turn(
                    session_id="sess-guard",
                    step_index=7,
                    img_path=img,
                    key="a",
                    visible_text="背包 战斗 宝可梦 逃跑 要做什么呢？",
                    surface_hash="hub-7",
                )
            )
            guard_turns.append(
                _mk_pixel_turn(
                    session_id="sess-guard",
                    step_index=8,
                    img_path=img,
                    key="a",
                    visible_text="与训练家的对战时不能逃跑！",
                    surface_hash="refusal-8",
                    rationale="Dismiss refusal popup to return to battle menu.",
                    meta_reflection={"isNecessaryDismissAction": True, "semanticOutcome": "dismissed_to_hub"},
                )
            )
            guard_turns.append(
                _mk_pixel_turn(
                    session_id="sess-guard",
                    step_index=9,
                    img_path=img,
                    key="left",
                    visible_text="背包 战斗 宝可梦 逃跑 要做什么呢？",
                    surface_hash="hub-9",
                )
            )
            _write_episode(run_dir, "ep_guard", guard_turns)

            # 1) Uncapped: preserves BOTH genuine_slow_progress reading AND necessary_popup_dismissal!
            uncapped = extract_meta_recovery_samples(
                [run_dir],
                root / "out_uncapped",
                max_repetition_guard_ratio=None,
            )
            reasons = {s["sash_meta"]["guard_reason"] for s in uncapped["repetition_guard_sft"]}
            self.assertIn("runtime_genuine_slow_progress", reasons)
            self.assertIn("necessary_popup_dismissal", reasons)
            for s in uncapped["repetition_guard_sft"]:
                self.assertEqual(s["sash_meta"]["subkind"], "legitimate_repetition_guard_sft")
                self.assertTrue(audit_atomic_sample_m2_6(s)["ok"])

            # 2) Ratio-capped at max_repetition_guard_ratio=0.35: recovery_count=4 -> max_guard=floor(4*0.35/0.65)=2!
            capped = extract_meta_recovery_samples(
                [run_dir],
                root / "out_capped",
                max_repetition_guard_ratio=0.35,
            )
            rec_cnt = len(capped["detoxed_recovery_sft"]) + len(capped["same_context_dpo"])
            guard_cnt = len(capped["repetition_guard_sft"])
            self.assertEqual(rec_cnt, 4)
            self.assertEqual(guard_cnt, 2)
            self.assertLessEqual(guard_cnt / float(rec_cnt + guard_cnt), 0.35)
            # Round-robin bucket preservation keeps BOTH dismissal and slow-progress samples!
            capped_reasons = {s["sash_meta"]["guard_reason"] for s in capped["repetition_guard_sft"]}
            self.assertIn("necessary_popup_dismissal", capped_reasons)
            self.assertTrue(capped_reasons & {"runtime_genuine_slow_progress", "high_novelty_reading"})

    # ------------------------------------------------------------------
    # T4: Read-only smoke test on real LHV-2 (850 steps) & LHV-1 (300 steps)
    # ------------------------------------------------------------------
    @unittest.skipUnless(LHV2_DIR.is_dir(), "Real LHV-2 trace directory not present on this host")
    def test_t4_real_lhv2_readonly_smoke_zero_false_dead_loop(self) -> None:
        raw_p = LHV2_DIR / "match-01" / "sft_raw_turns.jsonl"
        self.assertTrue(raw_p.is_file())

        # 1. Full 850-step offline MRS analysis MUST have ZERO false dead-loop detections!
        all_turns = [json.loads(ln) for ln in raw_p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(all_turns), 800)
        analysis = analyze_trajectory_offline_mrs(all_turns)
        self.assertEqual(
            len(analysis["dead_loop_indices"]),
            0,
            f"False dead-loop detected on real LHV-2 reading trace: {analysis['dead_loop_indices'][:10]}",
        )
        self.assertGreater(len(analysis["genuine_slow_progress_indices"]), 300)

        # 2. Read-only extraction on 120-turn slice produces clean M2-6 guard samples & 0 false recovery/DPO negatives!
        with tempfile.TemporaryDirectory() as td:
            res = extract_meta_recovery_samples(
                [LHV2_DIR],
                Path(td) / "lhv2_out",
                max_standalone_repetition_guard=12,
                max_turns_per_episode=120,
            )
            self.assertEqual(res["stats"]["offline_dead_loop_turns"], 0)
            self.assertEqual(res["stats"]["incidents_total"], 0)
            self.assertEqual(len(res["detoxed_recovery_sft"]), 0)
            self.assertEqual(len(res["same_context_dpo"]), 0)
            self.assertGreater(len(res["repetition_guard_sft"]), 0)
            for s in res["repetition_guard_sft"]:
                self.assertEqual(s["sash_meta"]["subkind"], "legitimate_repetition_guard_sft")
                self.assertTrue(audit_atomic_sample_m2_6(s)["ok"])

    @unittest.skipUnless(LHV1_DIR.is_dir(), "Real LHV-1 trace directory not present on this host")
    def test_t4_real_lhv1_readonly_smoke_catches_loop_and_blocks_fake_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = extract_meta_recovery_samples(
                [LHV1_DIR],
                Path(td) / "lhv1_out",
                max_standalone_repetition_guard=8,
            )
            st = res["stats"]
            # Real LHV-1 dead-loop is caught accurately AND refusal-popup dismissals are exempted (Axiom IV)!
            self.assertGreater(st["offline_dead_loop_turns"], 100)
            self.assertGreater(st["offline_necessary_dismissal_turns"], 50)
            # Every brief deviation in LHV-1 relapsed immediately -> 100% graded R0, 0 false recovery SFT/DPO!
            self.assertEqual(st["emitted_detoxed_recovery_sft"], 0)
            self.assertEqual(st["emitted_same_context_dpo"], 0)
            self.assertEqual(st["grade_R3"], 0)
            self.assertEqual(st["grade_R0"], st["incidents_total"])

    # ------------------------------------------------------------------
    # T5: Cross-package TypeScript `AtomicRawTurnMetaReflection` +
    # `meta_recovery_event.v1` native parity & real M8-3 breakout smoke
    # ------------------------------------------------------------------
    def test_t5_typescript_schema_native_extraction_and_inplace_redirect_dpo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "ts_native_run"
            img = root / "ts_frame.png"
            _write_png(img)

            # Model's in-place raw proposal (`press_key a`) before `arbitrateRecoveryAction` redirected to `press_key up`!
            poisoned_attempt_raw = (
                "<think>POISONED_TS_THOUGHT: 继续按A确认失败分支。</think>\n"
                + json.dumps(
                    {
                        "mode": "act",
                        "action": {"op": "press_key", "key": "a", "repeat": 1},
                        "goalStatus": "in_progress",
                        "rationale": "Repeat blocked menu confirm.",
                        "memoryNotes": [{"key": "strategy_69072e", "scope": "general", "fact": "POISONED_TS_FACT"}],
                    },
                    ensure_ascii=False,
                )
            )

            turns = [
                # Step 1: Axiom IV popup dismissal tagged natively via TS `semanticOutcomeTag="dismissed"`
                _mk_pixel_turn(
                    session_id="ts-native-1",
                    step_index=1,
                    img_path=img,
                    key="a",
                    visible_text="Action denied! Press confirm to return to menu.",
                    surface_hash="ts-h1",
                    meta_reflection={
                        "mode": "active",
                        "heartbeatMode": "strict-heartbeat",
                        "timelineEpoch": 0,
                        "fastPressure": 0.42,
                        "slowPressure": 0.30,
                        "stepStagnationScore": 0.50,
                        "semanticOutcomeTag": "dismissed",
                    },
                ),
                # Step 2: Native TS `consumedVerdict` + `activeOverlay` + `arbitration.intervention="redirect"`
                # WITHOUT legacy `originalProposalRawOutput` — auto-extracts y- from `llmAttempts[-1].rawOutput`!
                _mk_pixel_turn(
                    session_id="ts-native-1",
                    step_index=2,
                    img_path=img,
                    key="up",
                    visible_text="Menu Options: Confirm / Item / Switch / Back",
                    surface_hash="ts-h2",
                    wm_digest="strategy_69072e: keep pressing A on confirm.",
                    enable_thinking=True,
                    raw_output_override=poisoned_attempt_raw,
                    redirect_attempt=True,
                    meta_reflection={
                        "mode": "active",
                        "heartbeatMode": "strict-heartbeat",
                        "timelineEpoch": 0,
                        "fastPressure": 0.78,
                        "slowPressure": 0.61,
                        "stepStagnationScore": 0.85,
                        "dominantPeriod": 2,
                        "semanticOutcomeTag": "redirected",
                        "consumedVerdict": {
                            "requestId": "ts-native-1:mrs:s2:e0",
                            "requestedAtStep": 1,
                            "classification": "belief_trap_loop",
                            "confidence": 0.98,
                            "selectedPlanId": "plan-shift-focus",
                            "retractedMemoryKeys": ["strategy_69072e"],
                        },
                        "activeOverlay": {
                            "overlayId": "ov-ts-native-1",
                            "planId": "plan-shift-focus",
                            "stage": "probing",
                            "remainingSteps": 6,
                        },
                        "arbitration": {
                            "intervention": "redirect",
                            "originalActionSummary": "press_key a",
                            "redirectedActionSummary": "press_key up",
                            "coolingRuleId": "cool-ts-1",
                            "discardedMemoryNotesCount": 1,
                        },
                    },
                ),
                # Step 3: Independent R3 verified progress after redirect
                _mk_pixel_turn(
                    session_id="ts-native-1",
                    step_index=3,
                    img_path=img,
                    key="a",
                    visible_text="Alternative branch succeeded! Objective completed with new reward.",
                    surface_hash="ts-h3",
                    score_before=0,
                    score_after=1,
                    is_terminal_win=True,
                ),
            ]
            ts_events = [
                {
                    "schemaVersion": "meta_recovery_event.v1",
                    "eventId": "ev-ts-native-1",
                    "sessionId": "ts-native-1",
                    "gameId": "rpg_test",
                    "timelineEpoch": 0,
                    "triggerStep": 1,
                    "appliedStep": 2,
                    "evaluatedAtStep": 3,
                    "triggerReason": "pressure_fast",
                    "classification": "belief_trap_loop",
                    "confidence": 0.98,
                    "diagnosisSummary": "Repeated branch confirmation rejected without progress.",
                    "retractedMemoryKeys": ["strategy_69072e"],
                    "counterRuleSummary": "当前选项分支已反复被拒，请先向上移动焦点切换分支。",
                    "selectedPlanId": "plan-shift-focus",
                    "cooledActionSignature": "press_key:a",
                    "redirectCount": 1,
                    "dismissExemptCount": 1,
                    "pressureAtTrigger": {"fast": 0.78, "slow": 0.61},
                    "pressureAtEvaluation": {"fast": 0.20, "slow": 0.35},
                    "filmstripSteps": [1, 2],
                    "outcomeGrade": "R3",
                    "outcomeReason": "verified_milestone_delta",
                }
            ]
            _write_episode(run_dir, "ep_ts", turns, events=ts_events)

            # Must extract ALL 3 streams natively with `offline_fallback=False`!
            bundle = extract_meta_recovery_samples(
                [run_dir],
                root / "out_ts",
                offline_fallback=False,
                max_repetition_guard_ratio=None,
            )
            st = bundle["stats"]
            self.assertEqual(st["grade_R3"], 1, st)
            self.assertEqual(st["emitted_detoxed_recovery_sft"], 1, st)
            self.assertEqual(st["emitted_same_context_dpo"], 1, st)
            self.assertEqual(st["emitted_repetition_guard_sft"], 1, st)
            self.assertEqual(st["skipped_cross_context_dpo"], 0)

            # Verify Stream B (`detoxed_recovery_sft`) sanitized & linked to TS overlay/counterRuleSummary
            sft = bundle["detoxed_recovery_sft"][0]
            self.assertEqual(sft["sash_meta"]["incident_id"], "ov-ts-native-1")
            self.assertEqual(sft["sash_meta"]["action_source"], "kernel_redirect")
            asst_txt = sft["messages"][2]["content"]
            self.assertNotIn("POISONED_TS_THOUGHT", asst_txt)
            self.assertNotIn("POISONED_TS_FACT", asst_txt)
            self.assertNotIn("strategy_69072e", asst_txt)
            self.assertIn("向上移动焦点切换分支", asst_txt)
            asst_obj = json.loads(asst_txt.split("</think>\n", 1)[1])
            self.assertEqual(asst_obj["action"], {"op": "press_key", "key": "up", "repeat": 1})
            self.assertTrue(audit_atomic_sample_m2_6(sft)["ok"])

            # Verify Stream A (`meta_recovery_same_ctx_dpo`) auto-extracted y- from `llmAttempts[-1].rawOutput`
            dpo = bundle["same_context_dpo"][0]
            self.assertEqual(dpo["dpo_meta"]["subkind"], "meta_recovery_same_ctx_dpo")
            chosen_obj = json.loads(dpo["messages"][2]["content"].split("</think>\n", 1)[1])
            rej_obj = json.loads(dpo["rejected_response"].split("</think>\n", 1)[1])
            self.assertEqual(chosen_obj["action"], {"op": "press_key", "key": "up", "repeat": 1})
            self.assertEqual(rej_obj["action"], {"op": "press_key", "key": "a", "repeat": 1})
            self.assertTrue(audit_atomic_sample_m2_6(dpo)["ok"])

            # Verify Stream C (`legitimate_repetition_guard_sft`) picked up TS `semanticOutcomeTag="dismissed"`
            guard = bundle["repetition_guard_sft"][0]
            self.assertEqual(guard["sash_meta"]["subkind"], "legitimate_repetition_guard_sft")
            self.assertEqual(guard["sash_meta"]["guard_reason"], "necessary_popup_dismissal")
            self.assertTrue(audit_atomic_sample_m2_6(guard)["ok"])

    @unittest.skipUnless(M8_3_BREAKOUT_DIR.is_dir(), "Real M8-3 breakout trace directory not present on this host")
    def test_t5_real_m8_3_leafgreen_mrs_breakout_readonly_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bundle = extract_meta_recovery_samples(
                [M8_3_BREAKOUT_DIR],
                Path(td) / "out_m8_3",
                offline_fallback=False,
                max_standalone_repetition_guard=32,
            )
            st = bundle["stats"]
            self.assertEqual(st["skipped_validation_fail"], 0, st)
            self.assertEqual(st["skipped_missing_image"], 0, st)
            healthy = [
                s for s in bundle["repetition_guard_sft"]
                if s["sash_meta"]["guard_reason"] == "runtime_healthy_progress"
            ]
            dismissed = [
                s for s in bundle["repetition_guard_sft"]
                if s["sash_meta"]["guard_reason"] == "necessary_popup_dismissal"
            ]
            self.assertGreaterEqual(len(healthy), 1, st)
            self.assertGreaterEqual(len(dismissed), 1, st)
            for s in bundle["repetition_guard_sft"]:
                self.assertEqual(s["sash_meta"]["subkind"], "legitimate_repetition_guard_sft")
                self.assertTrue(audit_atomic_sample_m2_6(s)["ok"])


if __name__ == "__main__":
    unittest.main()
