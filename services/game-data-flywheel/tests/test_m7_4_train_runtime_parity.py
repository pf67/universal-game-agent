"""Deterministic regression tests for Milestone 7 Wave M7-4:
Flywheel Train-Runtime Zero-Drift & Causal Isolation Hardening (`R16`, `R17`, `R18`, `B2-01`, `B2-03..09`, `B2-12`).
"""

from __future__ import annotations

import json
import math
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
    _extract_raw_turn_samples,
    _validate_action_object,
    audit_atomic_sample_m2_6,
    build_atomic_system_prompt_v32,
    compress_concise_think,
    convert_sample_to_v32,
    evaluate_episode_outcome_gate,
    is_verified_goal_completion,
    strip_legacy_audit_from_prompt,
    validate_atomic_sft_reply,
)


def _write_png(path: Path, width: int = 32, height: int = 24, rgb: tuple[int, int, int] = (34, 102, 170)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pixel = bytes(rgb)
    raw = b"".join(b"\x00" + pixel * width for _ in range(height))

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def _write_raw_turns_episode(
    run_dir: Path,
    scenario_id: str,
    turns: list[dict[str, Any]],
    *,
    ep_summary: dict[str, Any] | None = None,
) -> Path:
    sc_dir = run_dir / scenario_id
    sc_dir.mkdir(parents=True, exist_ok=True)
    if ep_summary is not None:
        (sc_dir / "summary.json").write_text(json.dumps(ep_summary, ensure_ascii=False), encoding="utf-8")
    (sc_dir / "sft_raw_turns.jsonl").write_text(
        "\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n",
        encoding="utf-8",
    )
    return sc_dir


class TestM74TrainRuntimeParity(unittest.TestCase):
    # ------------------------------------------------------------------
    # R16 (B2-01): Causal isolation of Tool Scratchpad, chosenThought, DPO
    # ------------------------------------------------------------------
    def test_r16_causal_scratchpad_thought_and_dpo_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "courtroom_run"
            img = run_dir / "ep1" / "screens" / "s1.png"
            _write_png(img, width=128, height=72)

            elements = [
                {
                    "ref": "e1",
                    "role": "button",
                    "name": "出示证物：沾血的怀表",
                    "disabled": False,
                    "bbox": {"x": 500, "y": 400, "width": 160, "height": 40},
                }
            ]
            att1_tool = {
                "attemptIndex": 1,
                "phase": "tool_call",
                "enableThinking": True,
                "systemPrompt": "Goal: 找出证词矛盾并指证凶手。",
                "userPrompt": "Step 1 | mode=dom",
                "rawOutput": json.dumps(
                    {
                        "mode": "tool_call",
                        "capability": "memory.search_narrative",
                        "input": {"query": "怀表 停摆时间"},
                        "rationale": "先检索早期案发现场证词，确认怀表停摆的具体时刻。",
                    },
                    ensure_ascii=False,
                ),
                "parsedMode": "tool_call",
                "toolCapability": "memory.search_narrative",
                "toolInput": {"query": "怀表 停摆时间"},
                "toolOutputSummary": "[line 12] 怀表停摆时间明确为 23:15，与证人宣称的 22:00 冲突。",
            }
            act_think = compress_concise_think(
                "已从档案检出怀表停摆时刻为 23:15，与证人所述 22:00 直接矛盾。",
                "立即出示沾血的怀表指证时间矛盾。",
                action_summary="click e1",
            )
            att2_act = {
                "attemptIndex": 2,
                "phase": "accepted_act",
                "enableThinking": True,
                "systemPrompt": "Goal: 找出证词矛盾并指证凶手。",
                "userPrompt": "Step 1 | mode=dom",
                "rawOutput": f"<think>{act_think}</think>\n"
                + json.dumps(
                    {
                        "mode": "act",
                        "action": {"op": "click", "ref": "e1"},
                        "goalStatus": "in_progress",
                        "rationale": "出示沾血的怀表击破时间证词。",
                        "memoryNotes": [],
                    },
                    ensure_ascii=False,
                ),
                "parsedMode": "act",
            }
            # Deliberately place attempts out of order to verify ascending attemptIndex sorting!
            turn = {
                "schemaVersion": "atomic_raw_turn.v1",
                "sessionId": "court-r16-1",
                "gameId": "innocent_court",
                "stepIndex": 1,
                "beforeScreenshotPath": str(img),
                "observationBefore": {
                    "surfaceMode": "dom",
                    "surfaceHash": "h-court-1",
                    "viewport": {"width": 1280, "height": 720},
                    "hasActiveDialog": False,
                    "hasCanvas": False,
                    "elements": elements,
                },
                "workingMemoryDigest": "(empty)",
                "recentActions": [],
                "toolScratchpad": [
                    "Tool [memory.search_narrative] => [line 12] 怀表停摆时间明确为 23:15，与证人宣称的 22:00 冲突。"
                ],
                "registeredMacros": [],
                "llmAttempts": [att2_act, att1_tool],
                "chosenPayload": {"kind": "act", "action": {"op": "click", "ref": "e1"}},
                "chosenRationale": "出示沾血的怀表击破时间证词。",
                "chosenThought": "POST_TOOL_SECRET_2315_LEAK_TOKEN: 档案证实怀表停在 23:15，直接指证！",
                "chosenGoalStatus": "in_progress",
                "evalBefore": {"isTerminal": False},
                "evalAfter": {"isTerminal": True, "terminalOutcome": "win"},
            }
            _write_raw_turns_episode(run_dir, "ep1", [turn], ep_summary={"outcome": "win"})

            stats: dict[str, int] = {"skipped_missing_image": 0, "skipped_validation_fail": 0}
            sft_samples, _ = _extract_raw_turn_samples([run_dir], root / "out", stats=stats, prompt_mode="v3.2")
            self.assertEqual(len(sft_samples), 2, stats)

            by_att = {s["sash_meta"]["attempt_index"]: s for s in sft_samples}
            s1 = by_att[1]
            s2 = by_att[2]

            # Attempt 1 (tool_call): strictly empty Tool Scratchpad & zero chosenThought leak!
            self.assertNotIn("Tool Scratchpad", s1["messages"][1]["content"])
            self.assertNotIn("23:15", s1["messages"][1]["content"])
            self.assertNotIn("POST_TOOL_SECRET_2315_LEAK_TOKEN", s1["messages"][2]["content"])
            self.assertNotIn("23:15", s1["messages"][2]["content"])

            # Attempt 2 (accepted_act): DOES see Attempt 1's tool receipt!
            self.assertIn("Tool Scratchpad (this turn):", s2["messages"][1]["content"])
            self.assertIn("23:15", s2["messages"][1]["content"])
            self.assertTrue(audit_atomic_sample_m2_6(s1)["ok"])
            self.assertTrue(audit_atomic_sample_m2_6(s2)["ok"])

            # Cross-context DPO mismatch guard: tool_blocked (pre-tool) vs accepted_act (post-tool) MUST NOT pair!
            run_dpo_mismatch = root / "dpo_mismatch_run"
            img2 = run_dpo_mismatch / "ep2" / "screens" / "s1.png"
            _write_png(img2)
            turn_mismatch = dict(turn)
            turn_mismatch["sessionId"] = "court-r16-mismatch"
            turn_mismatch["beforeScreenshotPath"] = str(img2)
            turn_mismatch["toolScratchpad"] = [
                "Full-frame screenshot is already attached; output mode='act' or zoom region.",
                "Tool [memory.search_narrative] => [line 12] 怀表停摆时间明确为 23:15。",
            ]
            turn_mismatch["llmAttempts"] = [
                {
                    "attemptIndex": 1,
                    "phase": "tool_blocked",
                    "enableThinking": True,
                    "rawOutput": '{"mode":"tool_call","capability":"ui.screenshot","input":{},"rationale":"full shot"}',
                    "rejectionReasons": ["redundant_uncropped_screenshot"],
                },
                {**att1_tool, "attemptIndex": 2},
                {**att2_act, "attemptIndex": 3},
            ]
            _write_raw_turns_episode(run_dpo_mismatch, "ep2", [turn_mismatch], ep_summary={"outcome": "win"})
            stats_m: dict[str, int] = {"skipped_missing_image": 0, "skipped_validation_fail": 0}
            _, dpo_m = _extract_raw_turn_samples([run_dpo_mismatch], root / "out_m", stats=stats_m, prompt_mode="v3.2")
            self.assertEqual(len(dpo_m), 0)
            self.assertEqual(stats_m.get("skipped_dpo_causal_mismatch"), 1)

            # Same-context post-tool DPO: tool_call -> parse_failed -> accepted_act MUST preserve tool receipt in DPO prompt!
            run_dpo_same = root / "dpo_same_run"
            img3 = run_dpo_same / "ep3" / "screens" / "s1.png"
            _write_png(img3)
            turn_same = dict(turn)
            turn_same["sessionId"] = "court-r16-same"
            turn_same["beforeScreenshotPath"] = str(img3)
            turn_same["toolScratchpad"] = [
                "Tool [memory.search_narrative] => [line 12] 怀表停摆时间明确为 23:15。",
                "Previous output failed JSON parsing.",
            ]
            turn_same["llmAttempts"] = [
                {**att1_tool, "attemptIndex": 1},
                {
                    "attemptIndex": 2,
                    "phase": "parse_failed",
                    "enableThinking": True,
                    "rawOutput": "BROKEN_NOT_JSON_OUTPUT",
                    "rejectionReasons": ["invalid_json"],
                },
                {**att2_act, "attemptIndex": 3},
            ]
            _write_raw_turns_episode(run_dpo_same, "ep3", [turn_same], ep_summary={"outcome": "win"})
            stats_s: dict[str, int] = {"skipped_missing_image": 0, "skipped_validation_fail": 0}
            _, dpo_s = _extract_raw_turn_samples([run_dpo_same], root / "out_s", stats=stats_s, prompt_mode="v3.2")
            self.assertEqual(len(dpo_s), 1)
            self.assertIn("Tool Scratchpad (this turn):", dpo_s[0]["messages"][1]["content"])
            self.assertIn("23:15", dpo_s[0]["messages"][1]["content"])

    # ------------------------------------------------------------------
    # R17 (B2-03): Unknown terminal outcome & unverified achieved guard
    # ------------------------------------------------------------------
    def test_r17_unknown_terminal_and_unverified_achieved_guards(self) -> None:
        # 1. Pure gate checks
        unknown_term = evaluate_episode_outcome_gate([{"evalAfter": {"isTerminal": True}}])
        self.assertFalse(unknown_term["allow_sft_positive"], unknown_term)
        self.assertEqual(unknown_term["reason"], "unknown_terminal_outcome")

        unverified_claim = evaluate_episode_outcome_gate(
            [{"chosenGoalStatus": "achieved", "evalAfter": {"isTerminal": False}}]
        )
        self.assertFalse(unverified_claim["allow_sft_positive"], unverified_claim)
        self.assertEqual(unverified_claim["reason"], "unverified_achieved_claim")

        fallback_critic = evaluate_episode_outcome_gate(
            [
                {
                    "chosenGoalStatus": "achieved",
                    "evalAfter": {"isTerminal": False},
                    "completionVerification": {
                        "verdict": "achieved",
                        "verifier": {"kind": "fallback_unverified"},
                    },
                }
            ]
        )
        self.assertFalse(fallback_critic["allow_sft_positive"], fallback_critic)
        self.assertFalse(is_verified_goal_completion(
            {
                "chosenGoalStatus": "achieved",
                "evalAfter": {"isTerminal": True},
                "completionVerification": {"verdict": "achieved", "verifier": {"kind": "fallback_unverified"}},
            }
        ))

        verified_win = evaluate_episode_outcome_gate([{"evalAfter": {"isTerminal": True, "terminalOutcome": "win"}}])
        self.assertTrue(verified_win["allow_sft_positive"], verified_win)
        self.assertEqual(verified_win["reason"], "verified_win_or_completed")

        verified_critic = evaluate_episode_outcome_gate(
            [
                {
                    "chosenGoalStatus": "achieved",
                    "evalAfter": {"isTerminal": False},
                    "completionVerification": {
                        "verdict": "achieved",
                        "verifier": {"kind": "critic"},
                    },
                }
            ]
        )
        self.assertTrue(verified_critic["allow_sft_positive"], verified_critic)
        self.assertTrue(is_verified_goal_completion(
            {"completionVerification": {"verdict": "achieved", "verifier": {"kind": "critic"}}}
        ))

        # 2. End-to-end raw-turn extraction check
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "r17_run"
            img = root / "frame.png"
            _write_png(img)
            els = [{"ref": "e1", "role": "button", "name": "Continue", "disabled": False, "bbox": {"x": 100, "y": 100, "width": 80, "height": 30}}]

            def _mk_turn(sid: str, eval_after: dict[str, Any], goal_status: str, cv: dict[str, Any] | None = None) -> dict[str, Any]:
                dec = {"mode": "act", "action": {"op": "click", "ref": "e1"}, "goalStatus": goal_status, "rationale": "Click continue.", "memoryNotes": []}
                row: dict[str, Any] = {
                    "schemaVersion": "atomic_raw_turn.v1",
                    "sessionId": sid,
                    "gameId": "puzzle_x",
                    "stepIndex": 1,
                    "beforeScreenshotPath": str(img),
                    "observationBefore": {
                        "surfaceMode": "dom",
                        "surfaceHash": "h1",
                        "viewport": {"width": 1280, "height": 720},
                        "hasActiveDialog": False,
                        "hasCanvas": False,
                        "elements": els,
                    },
                    "workingMemoryDigest": "(empty)",
                    "recentActions": [],
                    "toolScratchpad": [],
                    "registeredMacros": [],
                    "llmAttempts": [{"attemptIndex": 1, "phase": "accepted_act", "enableThinking": False, "rawOutput": json.dumps(dec)}],
                    "chosenPayload": {"kind": "act", "action": {"op": "click", "ref": "e1"}},
                    "chosenRationale": "Click continue.",
                    "chosenThought": "",
                    "chosenGoalStatus": goal_status,
                    "evalBefore": {"isTerminal": False},
                    "evalAfter": eval_after,
                }
                if cv is not None:
                    row["completionVerification"] = cv
                return row

            _write_raw_turns_episode(run_dir, "ep_unknown_term", [_mk_turn("s-unk", {"isTerminal": True}, "achieved")])
            _write_raw_turns_episode(run_dir, "ep_self_claim", [_mk_turn("s-claim", {"isTerminal": False}, "achieved")])
            _write_raw_turns_episode(
                run_dir,
                "ep_verified_critic",
                [_mk_turn("s-ok", {"isTerminal": False}, "achieved", cv={"verdict": "achieved", "verifier": {"kind": "critic"}})],
            )

            stats_gated: dict[str, int] = {"skipped_missing_image": 0, "skipped_validation_fail": 0}
            sft_gated, _ = _extract_raw_turn_samples([run_dir], root / "out_gated", stats=stats_gated, prompt_mode="v3.2", outcome_gate=True)
            self.assertEqual(stats_gated.get("skipped_outcome_gate_episodes"), 2)
            self.assertEqual(len(sft_gated), 1)
            self.assertEqual(sft_gated[0]["sash_meta"]["scenario_id"], "ep_verified_critic")
            self.assertEqual(sft_gated[0]["sash_meta"]["category"], "goal_achieved")

            # Even with outcome_gate=False, unverified turns must NEVER be tagged category='goal_achieved'!
            stats_open: dict[str, int] = {"skipped_missing_image": 0, "skipped_validation_fail": 0}
            sft_open, _ = _extract_raw_turn_samples([run_dir], root / "out_open", stats=stats_open, prompt_mode="v3.2", outcome_gate=False)
            by_sc = {s["sash_meta"]["scenario_id"]: s["sash_meta"]["category"] for s in sft_open}
            self.assertNotEqual(by_sc["ep_unknown_term"], "goal_achieved")
            self.assertNotEqual(by_sc["ep_self_claim"], "goal_achieved")
            self.assertEqual(by_sc["ep_verified_critic"], "goal_achieved")

    # ------------------------------------------------------------------
    # R18 (B2-04 + B2-06): surfaceMode="mixed" & runPolicy.checkpoint="forbidden"
    # ------------------------------------------------------------------
    def test_r18_mixed_surface_and_checkpoint_policy_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "mixed_run"
            img = run_dir / "ep1" / "screens" / "s1.png"
            _write_png(img, width=64, height=36)

            click_dec = {
                "mode": "act",
                "action": {"op": "click", "x": 960, "y": 540},
                "goalStatus": "in_progress",
                "rationale": "点击画面中央证物图标。",
                "memoryNotes": [],
            }
            turn = {
                "schemaVersion": "atomic_raw_turn.v1",
                "sessionId": "mixed-r18-1",
                "gameId": "win32_court",
                "stepIndex": 1,
                "runPolicy": {"checkpoint": "forbidden", "knowledge": "none", "crossEpisodeMemory": "off"},
                "safetyPolicy": {"forbiddenTextPatterns": ["Buy Now", "Matchmaking"]},
                "beforeScreenshotPath": str(img),
                "observationBefore": {
                    "surfaceMode": "mixed",
                    "surfaceHash": "h-mix-1",
                    "viewport": {"width": 1920, "height": 1080},
                    "hasActiveDialog": False,
                    "hasCanvas": True,
                    "elements": [],
                    "availableKeys": ["Enter", "Escape"],
                },
                "workingMemoryDigest": "(empty)",
                "recentActions": [],
                "toolScratchpad": [],
                "registeredMacros": [],
                "llmAttempts": [
                    {
                        "attemptIndex": 1,
                        "phase": "accepted_act",
                        "enableThinking": False,
                        "systemPrompt": "Goal: 点击桌上证物并推进庭审。",
                        "userPrompt": "Step 1 | mode=mixed",
                        "rawOutput": json.dumps(click_dec, ensure_ascii=False),
                    }
                ],
                "chosenPayload": {"kind": "act", "action": {"op": "click", "x": 960, "y": 540}},
                "chosenRationale": "点击画面中央证物图标。",
                "chosenThought": "",
                "chosenGoalStatus": "in_progress",
                "evalBefore": {"isTerminal": False},
                "evalAfter": {"isTerminal": True, "terminalOutcome": "win"},
            }
            _write_raw_turns_episode(run_dir, "ep1", [turn], ep_summary={"outcome": "win"})

            stats: dict[str, int] = {"skipped_missing_image": 0, "skipped_validation_fail": 0}
            sft_samples, _ = _extract_raw_turn_samples([run_dir], root / "out", stats=stats, prompt_mode="v3.2")
            self.assertEqual(len(sft_samples), 1, stats)

            sys_txt = sft_samples[0]["messages"][0]["content"]
            usr_txt = sft_samples[0]["messages"][1]["content"]
            meta = sft_samples[0]["sash_meta"]

            # Mixed surface retains pointer click(x,y) & drag AND declared keys; never demoted to pixel!
            self.assertEqual(meta["surface"], "mixed")
            self.assertIn('click:{op:"click",ref}|{op:"click",x,y}', sys_txt)
            self.assertIn("drag:", sys_txt)
            self.assertIn("Allowed press_key keys: [Enter, Escape]", sys_txt)
            self.assertIn("mode=mixed", usr_txt)
            self.assertNotIn("mode=pixel", usr_txt)
            self.assertNotIn("coords=norm_0_1000", usr_txt)
            self.assertIn("click(x,y)/drag", usr_txt)
            self.assertIn("Buy Now, Matchmaking", sys_txt)

            # checkpoint="forbidden" strips session.checkpoint / session.restore from System Prompt & allowlist!
            self.assertNotIn("session.checkpoint", sys_txt)
            self.assertNotIn("session.restore", sys_txt)
            self.assertNotIn("session.checkpoint", meta["allowed_capabilities"])
            self.assertNotIn("session.restore", meta["allowed_capabilities"])

            # Validator rejects disallowed session.restore, empty session.restore input, ui.act tool_call, and v3.2 tool_call with decisionAudit!
            _, allowed_no_ckpt = build_atomic_system_prompt_v32(surface_mode="mixed", run_policy={"checkpoint": "forbidden"})
            bad_restore_policy = validate_atomic_sft_reply(
                json.dumps({"mode": "tool_call", "capability": "session.restore", "input": {"slotId": "s1"}, "rationale": "restore"}),
                allowed_capabilities=allowed_no_ckpt,
                prompt_mode="v3.2",
            )
            self.assertFalse(bad_restore_policy["ok"])
            self.assertTrue(bad_restore_policy.get("disallowed_capability"))

            bad_restore_empty = validate_atomic_sft_reply(
                json.dumps({"mode": "tool_call", "capability": "session.restore", "input": {}, "rationale": "restore"}),
                prompt_mode="v3.2",
            )
            self.assertFalse(bad_restore_empty["ok"])

            bad_ui_act = validate_atomic_sft_reply(
                json.dumps({"mode": "tool_call", "capability": "ui.act", "input": {"op": "wait"}, "rationale": "bypass"}),
                prompt_mode="v3.2",
            )
            self.assertFalse(bad_ui_act["ok"])
            self.assertTrue(bad_ui_act.get("disallowed_capability"))

            bad_tool_audit = validate_atomic_sft_reply(
                json.dumps(
                    {
                        "mode": "tool_call",
                        "capability": "memory.search_narrative",
                        "input": {"query": "watch"},
                        "rationale": "search",
                        "decisionAudit": {"diagnosisId": "d1"},
                    }
                ),
                prompt_mode="v3.2",
            )
            self.assertFalse(bad_tool_audit["ok"])
            self.assertTrue(bad_tool_audit.get("legacy_decision_audit_in_v32"))

    # ------------------------------------------------------------------
    # B2-05: Unified v3.2 pixel coordinate space & coordinate bounds check
    # ------------------------------------------------------------------
    def test_b2_05_unified_v32_pixel_coords_and_bounds_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "coord_run"
            img = run_dir / "ep1" / "screens" / "s1.png"
            _write_png(img, width=64, height=36)

            els = [
                {
                    "ref": "e1",
                    "role": "button",
                    "name": "Deploy Unit",
                    "disabled": False,
                    "bbox": {"x": 1400, "y": 520, "width": 80, "height": 40},
                }
            ]
            act_dec = {
                "mode": "act",
                "action": {"op": "click", "x": 1440, "y": 540},
                "goalStatus": "in_progress",
                "rationale": "Click deploy button in pixel coordinates.",
                "memoryNotes": [],
            }
            turn = {
                "schemaVersion": "atomic_raw_turn.v1",
                "sessionId": "coord-b2-05",
                "gameId": "tactics_dom",
                "stepIndex": 1,
                "beforeScreenshotPath": str(img),
                "observationBefore": {
                    "surfaceMode": "dom",
                    "surfaceHash": "h-coord",
                    "viewport": {"width": 1920, "height": 1080},
                    "hasActiveDialog": False,
                    "hasCanvas": False,
                    "elements": els,
                },
                "workingMemoryDigest": "(empty)",
                "recentActions": [],
                "toolScratchpad": [],
                "registeredMacros": [],
                "llmAttempts": [{"attemptIndex": 1, "phase": "accepted_act", "enableThinking": False, "rawOutput": json.dumps(act_dec)}],
                "chosenPayload": {"kind": "act", "action": {"op": "click", "x": 1440, "y": 540}},
                # Stale 0..1000 normalizedAction must NOT corrupt v3.2 pixel coordinates!
                "normalizedAction": {"op": "click", "x": 750, "y": 500},
                "chosenRationale": "Click deploy button.",
                "chosenThought": "",
                "chosenGoalStatus": "in_progress",
                "evalBefore": {"isTerminal": False},
                "evalAfter": {"isTerminal": True, "terminalOutcome": "win"},
            }
            _write_raw_turns_episode(run_dir, "ep1", [turn], ep_summary={"outcome": "win"})

            stats_v32: dict[str, int] = {"skipped_missing_image": 0, "skipped_validation_fail": 0}
            sft_v32, _ = _extract_raw_turn_samples([run_dir], root / "out_v32", stats=stats_v32, prompt_mode="v3.2")
            self.assertEqual(len(sft_v32), 1, stats_v32)
            usr_v32 = sft_v32[0]["messages"][1]["content"]
            ast_v32 = json.loads(sft_v32[0]["messages"][2]["content"])
            self.assertIn("@1440,540", usr_v32)
            self.assertNotIn("coords=norm_0_1000", usr_v32)
            self.assertEqual(ast_v32["action"], {"op": "click", "x": 1440, "y": 540})
            self.assertTrue(audit_atomic_sample_m2_6(sft_v32[0])["ok"])

            # Legacy v1 WITHOUT normalizedAction converts BOTH element and action consistently to norm1000!
            turn_v1 = dict(turn)
            turn_v1.pop("normalizedAction", None)
            run_v1 = root / "coord_run_v1"
            _write_raw_turns_episode(run_v1, "ep1", [turn_v1], ep_summary={"outcome": "win"})
            stats_v1: dict[str, int] = {"skipped_missing_image": 0, "skipped_validation_fail": 0}
            sft_v1, _ = _extract_raw_turn_samples([run_v1], root / "out_v1", stats=stats_v1, prompt_mode="v1")
            self.assertEqual(len(sft_v1), 1, stats_v1)
            self.assertIn("coords=norm_0_1000", sft_v1[0]["messages"][1]["content"])
            self.assertIn("@750,500", sft_v1[0]["messages"][1]["content"])
            self.assertEqual(json.loads(sft_v1[0]["messages"][2]["content"])["action"], {"op": "click", "x": 750, "y": 500})

        # Bounds & finiteness checks in _validate_action_object
        ok_oob_px, _, _ = _validate_action_object({"op": "click", "x": 2500, "y": 540}, None, coord_space="pixel", viewport=(1920, 1080))
        self.assertFalse(ok_oob_px)
        ok_oob_norm, _, _ = _validate_action_object(
            {"op": "drag", "fromX": 500, "fromY": 1200, "toX": 500, "toY": 400}, None, coord_space="norm1000"
        )
        self.assertFalse(ok_oob_norm)
        ok_nan, _, _ = _validate_action_object({"op": "click", "x": math.nan, "y": 100}, None, coord_space="pixel", viewport=(1920, 1080))
        self.assertFalse(ok_nan)
        ok_bool, _, _ = _validate_action_object({"op": "click", "x": True, "y": 100}, None, coord_space="pixel", viewport=(1920, 1080))
        self.assertFalse(ok_bool)
        ok_neg, _, _ = _validate_action_object({"op": "click", "x": -10, "y": 100}, None)
        self.assertFalse(ok_neg)

    # ------------------------------------------------------------------
    # B2-07: Zone-budget truncation (>budget), ui.inspect_zone, disabled & empty valid_refs
    # ------------------------------------------------------------------
    def test_b2_07_zone_budget_disabled_refs_and_empty_valid_refs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "budget_run"
            img = root / "b.png"
            _write_png(img)

            # 55 enabled elements across main_board + bottom_bar + dialog, plus 2 disabled elements!
            elements: list[dict[str, Any]] = []
            for i in range(1, 51):
                elements.append(
                    {
                        "ref": f"e{i}",
                        "role": "button",
                        "name": f"Board Tile {i}",
                        "disabled": False,
                        "bbox": {"x": 100 + (i % 8) * 60, "y": 150 + (i // 8) * 40, "width": 50, "height": 32},
                    }
                )
            for i in range(51, 56):
                elements.append(
                    {
                        "ref": f"e{i}",
                        "role": "button",
                        "name": f"Bottom Action {i}",
                        "disabled": False,
                        "bbox": {"x": 100 + (i - 51) * 100, "y": 650, "width": 80, "height": 32},
                    }
                )
            elements.append(
                {
                    "ref": "e901",
                    "role": "button",
                    "name": "Locked Skill",
                    "disabled": True,
                    "bbox": {"x": 200, "y": 200, "width": 80, "height": 32},
                }
            )

            def _turn_with_action(sid: str, act_dec: dict[str, Any], elems: list[dict[str, Any]], surf: str = "dom") -> dict[str, Any]:
                return {
                    "schemaVersion": "atomic_raw_turn.v1",
                    "sessionId": sid,
                    "gameId": "dense_dom",
                    "stepIndex": 1,
                    "beforeScreenshotPath": str(img),
                    "observationBefore": {
                        "surfaceMode": surf,
                        "surfaceHash": "h-dense",
                        "viewport": {"width": 1280, "height": 720},
                        "hasActiveDialog": False,
                        "hasCanvas": surf == "mixed",
                        "elements": elems,
                    },
                    "workingMemoryDigest": "(empty)",
                    "recentActions": [],
                    "toolScratchpad": [],
                    "registeredMacros": [],
                    "llmAttempts": [{"attemptIndex": 1, "phase": "accepted_act", "enableThinking": False, "rawOutput": json.dumps(act_dec)}],
                    "chosenPayload": {"kind": "act", "action": act_dec["action"]},
                    "chosenRationale": act_dec["rationale"],
                    "chosenThought": "",
                    "chosenGoalStatus": "in_progress",
                    "evalBefore": {"isTerminal": False},
                    "evalAfter": {"isTerminal": True, "terminalOutcome": "win"},
                }

            # Case 1: Valid click on visible bottom_bar element e51 -> passes & exposes ui.inspect_zone!
            _write_raw_turns_episode(
                run_dir,
                "ep_ok",
                [_turn_with_action("s-ok", {"mode": "act", "action": {"op": "click", "ref": "e51"}, "goalStatus": "in_progress", "rationale": "Use bottom bar.", "memoryNotes": []}, elements)],
                ep_summary={"outcome": "win"},
            )
            # Case 2: Click on disabled element e901 -> REJECTED!
            _write_raw_turns_episode(
                run_dir,
                "ep_disabled",
                [_turn_with_action("s-dis", {"mode": "act", "action": {"op": "click", "ref": "e901"}, "goalStatus": "in_progress", "rationale": "Click locked skill.", "memoryNotes": []}, elements)],
                ep_summary={"outcome": "win"},
            )
            # Case 3: Click on truncated middle element e35 -> REJECTED! (Pass 3 R2-23 preserves tail footer e50!)
            _write_raw_turns_episode(
                run_dir,
                "ep_hidden",
                [_turn_with_action("s-hid", {"mode": "act", "action": {"op": "click", "ref": "e35"}, "goalStatus": "in_progress", "rationale": "Click hidden tile.", "memoryNotes": []}, elements)],
                ep_summary={"outcome": "win"},
            )
            # Case 4: Empty elements=[] mixed frame with hallucinated ref="e999" -> REJECTED!
            _write_raw_turns_episode(
                run_dir,
                "ep_empty_halluc_ref",
                [_turn_with_action("s-halluc", {"mode": "act", "action": {"op": "click", "ref": "e999"}, "goalStatus": "in_progress", "rationale": "Hallucinate ref.", "memoryNotes": []}, [], surf="mixed")],
                ep_summary={"outcome": "win"},
            )

            stats: dict[str, int] = {"skipped_missing_image": 0, "skipped_validation_fail": 0}
            sft, _ = _extract_raw_turn_samples([run_dir], root / "out", stats=stats, prompt_mode="v3.2", max_enabled_elements=30)
            self.assertEqual(len(sft), 1, stats)
            self.assertEqual(stats["skipped_validation_fail"], 3)
            ok_sample = sft[0]
            self.assertEqual(ok_sample["sash_meta"]["scenario_id"], "ep_ok")
            self.assertIn("ui.inspect_zone", ok_sample["messages"][0]["content"])
            self.assertIn("ui.inspect_zone", ok_sample["sash_meta"]["allowed_capabilities"])
            self.assertIn('call ui.inspect_zone {"zone":"main_board"}', ok_sample["messages"][1]["content"])
            self.assertNotIn("e901", ok_sample["sash_meta"]["valid_refs"])
            self.assertIn("e901", ok_sample["sash_meta"]["visible_refs"])
            self.assertNotIn("e35", ok_sample["sash_meta"]["valid_refs"])
            self.assertIn("e50", ok_sample["sash_meta"]["valid_refs"])

            # audit_atomic_sample_m2_6 enforces empty valid_refs=[] (does NOT fall back to None!)
            bad_empty_ref_sample = {
                "messages": [
                    {"role": "system", "content": ok_sample["messages"][0]["content"]},
                    {"role": "user", "content": "<image>\n\nStep 1 | mode=mixed | viewport=1280x720"},
                    {"role": "assistant", "content": '{"mode":"act","action":{"op":"click","ref":"e999"},"goalStatus":"in_progress","rationale":"bad","memoryNotes":[]}'},
                ],
                "images": ["images/a.png"],
                "sash_meta": {"prompt_format_version": "v3.2", "valid_refs": []},
            }
            aud = audit_atomic_sample_m2_6(bad_empty_ref_sample)
            self.assertFalse(aud["ok"])

    # ------------------------------------------------------------------
    # B2-08 + B2-09: Goal from systemPrompt, full layered Working Memory,
    # real progressAdvisory, and tightened legacy audit stripping regex
    # ------------------------------------------------------------------
    def test_b2_08_b2_09_goal_working_memory_advisory_and_audit_regex(self) -> None:
        # 1. Multiline OPEN DIAGNOSTIC ASSESSMENT at mid-prompt AND EOF leaves zero orphan lines!
        mid_legacy = (
            "<image>\n\nStep 9 | mode=dom | hash=h9\n\n"
            "OPEN DIAGNOSTIC ASSESSMENT:\n"
            "- diagnosisId: diag-9\n"
            "- hypothesisId: hyp-9\n"
            "- contextScope: domscope-rev-abcd\n"
            "- summary: Repeated card detail inspection.\n"
            "- diagnosticKind: repeated_action_no_progress\n"
            "- failedApproachSignatures: click:e2\n"
            "- correctionRequirements: Switch action.\n\n"
            "Working Memory:\nTurn 4 active."
        )
        cleaned_mid = strip_legacy_audit_from_prompt(mid_legacy)
        for leaked in ("OPEN DIAGNOSTIC ASSESSMENT", "contextScope", "Repeated card detail inspection", "diagnosticKind", "diagnosisId"):
            self.assertNotIn(leaked, cleaned_mid)
        self.assertIn("Working Memory:\nTurn 4 active.", cleaned_mid)

        eof_legacy = (
            "<image>\n\nStep 9 | mode=dom\n\n"
            "OPEN DIAGNOSTIC ASSESSMENT:\n"
            "- summary: Trailing diagnostic summary at EOF.\n"
            "- contextScope: scope-eof"
        )
        cleaned_eof = strip_legacy_audit_from_prompt(eof_legacy)
        self.assertNotIn("Trailing diagnostic summary", cleaned_eof)
        self.assertNotIn("contextScope", cleaned_eof)

        # convert_sample_to_v32 tags conversion mode explicitly
        conv = convert_sample_to_v32(
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": mid_legacy},
                    {"role": "assistant", "content": '{"mode":"act","action":{"op":"wait","ms":500},"goalStatus":"in_progress","rationale":"ok","memoryNotes":[]}'},
                ],
                "sash_meta": {"surface": "mixed", "category": "decision_audit"},
            }
        )
        self.assertEqual(conv["sash_meta"]["v32_conversion_mode"], "legacy_audit_stripped")
        self.assertEqual(conv["sash_meta"]["category"], "tier2_mixed")

        # 2. Goal from systemPrompt + full layered Working Memory (>280 chars preserving macro) + real progressAdvisory!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "mem_run"
            img = root / "m.png"
            _write_png(img)

            long_padding = "Recent exploration log entry detailing courtroom witnesses and room layout. " * 6
            wm_digest = (
                f"{long_padding}\n"
                "[Saved Checkpoints]: cp_branch_a(Before cross examination)\n"
                "[Registered Macros]: cross_exam_02 — Advance witness statement loop\n"
                "Registered Macros: [cross_exam_02]"
            )
            self.assertGreater(len(wm_digest), 400)
            macro_dec = {
                "mode": "run_macro",
                "macroId": "cross_exam_02",
                "goalStatus": "in_progress",
                "rationale": "Run registered cross-examination macro.",
                "memoryNotes": [],
            }
            turn = {
                "schemaVersion": "atomic_raw_turn.v1",
                "sessionId": "mem-b2-08",
                "gameId": "opaque_internal_id_042",
                "stepIndex": 5,
                "beforeScreenshotPath": str(img),
                "progressAdvisory": "[Progress Advisory]\n- Recent 3 turns had no new testimony; switch to cross_exam_02.",
                "openDiagnosisBefore": {
                    "diagnosisId": "d-old",
                    "status": "open",
                    "summary": "Legacy openDiagnosis summary should be superseded.",
                },
                "observationBefore": {
                    "surfaceMode": "dom",
                    "surfaceHash": "h-mem",
                    "viewport": {"width": 1280, "height": 720},
                    "hasActiveDialog": False,
                    "hasCanvas": False,
                    "elements": [{"ref": "e1", "role": "button", "name": "Next", "disabled": False, "bbox": {"x": 100, "y": 100, "width": 80, "height": 30}}],
                },
                "workingMemoryDigest": wm_digest,
                "recentActions": [{"stepIndex": 4, "label": "click Next", "outcome": "changed"}],
                "toolScratchpad": [],
                "registeredMacros": [{"macroId": "cross_exam_02", "name": "Cross Exam", "description": "Advance", "stepCount": 2}],
                "llmAttempts": [
                    {
                        "attemptIndex": 1,
                        "phase": "accepted_macro",
                        "enableThinking": False,
                        "systemPrompt": "You are AIRI.\nGoal: Expose the real culprit in Chapter 2 courtroom trial.\nRegistered Tools:",
                        "userPrompt": "Step 5 | mode=dom | hash=h-mem",
                        "rawOutput": json.dumps(macro_dec),
                    }
                ],
                "chosenPayload": {"kind": "run_macro", "macroId": "cross_exam_02"},
                "chosenRationale": "Run registered macro.",
                "chosenThought": "",
                "chosenGoalStatus": "in_progress",
                "evalBefore": {"isTerminal": False},
                "evalAfter": {"isTerminal": True, "terminalOutcome": "win"},
            }
            _write_raw_turns_episode(run_dir, "ep1", [turn], ep_summary={"outcome": "win"})

            stats: dict[str, int] = {"skipped_missing_image": 0, "skipped_validation_fail": 0}
            sft, _ = _extract_raw_turn_samples([run_dir], root / "out", stats=stats, prompt_mode="v3.2")
            self.assertEqual(len(sft), 1, stats)
            usr_txt = sft[0]["messages"][1]["content"]
            self.assertIn("Goal: Expose the real culprit in Chapter 2 courtroom trial.", usr_txt)
            self.assertNotIn("Goal: opaque_internal_id_042", usr_txt)
            self.assertIn("cross_exam_02", usr_txt)
            self.assertIn("[Saved Checkpoints]: cp_branch_a", usr_txt)
            self.assertIn("[Progress Advisory]", usr_txt)
            self.assertNotIn("Legacy openDiagnosis summary should be superseded", usr_txt)
            self.assertTrue(audit_atomic_sample_m2_6(sft[0])["ok"])

    # ------------------------------------------------------------------
    # B2-12: Missing-frame dual-frame reset & same-step zoom crop attachment
    # ------------------------------------------------------------------
    def test_b2_12_missing_frame_dual_reset_and_zoom_crop_attachment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "pixel_run"
            s1_img = run_dir / "ep1" / "screens" / "s1.png"
            s3_img = run_dir / "ep1" / "screens" / "s3.png"
            zoom_img = run_dir / "ep1" / "screens" / "s3_zoom.png"
            _write_png(s1_img, rgb=(10, 20, 30))
            _write_png(s3_img, rgb=(80, 120, 160))
            _write_png(zoom_img, width=20, height=20, rgb=(220, 180, 40))

            def _px_turn(step: int, img_path: Path, attempts: list[dict[str, Any]], sp: list[str] | None = None, is_win: bool = False) -> dict[str, Any]:
                return {
                    "schemaVersion": "atomic_raw_turn.v1",
                    "sessionId": "px-b2-12",
                    "gameId": "pokemon_lg",
                    "stepIndex": step,
                    "beforeScreenshotPath": str(img_path),
                    "observationBefore": {
                        "surfaceMode": "pixel",
                        "surfaceHash": f"px-{step}",
                        "viewport": {"width": 240, "height": 160},
                        "hasActiveDialog": False,
                        "hasCanvas": True,
                        "elements": [],
                        "availableKeys": ["up", "down", "left", "right", "a", "b"],
                        "frameMetrics": {"isDarkFrame": False},
                    },
                    "workingMemoryDigest": "(empty)",
                    "recentActions": [],
                    "toolScratchpad": list(sp or []),
                    "registeredMacros": [],
                    "llmAttempts": attempts,
                    "chosenPayload": {"kind": "act", "action": {"op": "press_key", "key": "right", "repeat": 1}},
                    "chosenRationale": "Move right.",
                    "chosenThought": "",
                    "chosenGoalStatus": "in_progress",
                    "evalBefore": {"isTerminal": False},
                    "evalAfter": {"isTerminal": is_win, **({"terminalOutcome": "win"} if is_win else {})},
                }

            th_zoom = compress_concise_think("Zoom into menu corner to read icon.", "Inspect zoomed region before acting.", action_summary="ui.screenshot")
            th_act = compress_concise_think("Zoom crop confirms right path is open.", "Move right after checking zoom.", action_summary="press_key right")
            turns = [
                _px_turn(
                    1,
                    s1_img,
                    [
                        {
                            "attemptIndex": 1,
                            "phase": "accepted_act",
                            "enableThinking": False,
                            "rawOutput": '{"mode":"act","action":{"op":"press_key","key":"right","repeat":1},"goalStatus":"in_progress","rationale":"Step 1 move.","memoryNotes":[]}',
                        }
                    ],
                ),
                # Step 2 has a MISSING screenshot -> MUST reset prev_before_img so Step 3 is NOT paired with Step 1!
                _px_turn(
                    2,
                    run_dir / "ep1" / "screens" / "missing_step2.png",
                    [
                        {
                            "attemptIndex": 1,
                            "phase": "accepted_act",
                            "enableThinking": False,
                            "rawOutput": '{"mode":"act","action":{"op":"press_key","key":"right","repeat":1},"goalStatus":"in_progress","rationale":"Step 2 move.","memoryNotes":[]}',
                        }
                    ],
                ),
                # Step 3 does Attempt 1 zoom tool_call -> Attempt 2 accepted_act (must NOT pair Step 1, MUST attach zoom_img only on Attempt 2!)
                _px_turn(
                    3,
                    s3_img,
                    [
                        {
                            "attemptIndex": 1,
                            "phase": "tool_call",
                            "enableThinking": True,
                            "toolCapability": "ui.screenshot",
                            "zoomImagePath": str(zoom_img),
                            "toolOutputSummary": f"Captured zoom crop at {zoom_img}",
                            "rawOutput": f"<think>{th_zoom}</think>\n"
                            + json.dumps(
                                {
                                    "mode": "tool_call",
                                    "capability": "ui.screenshot",
                                    "input": {"label": "zoom", "region": [0.1, 0.2, 0.6, 0.7]},
                                    "rationale": "Zoom into center.",
                                }
                            ),
                        },
                        {
                            "attemptIndex": 2,
                            "phase": "accepted_act",
                            "enableThinking": True,
                            "rawOutput": f"<think>{th_act}</think>\n"
                            + json.dumps(
                                {
                                    "mode": "act",
                                    "action": {"op": "press_key", "key": "right", "repeat": 1},
                                    "goalStatus": "in_progress",
                                    "rationale": "Move right after zoom.",
                                    "memoryNotes": [],
                                }
                            ),
                        },
                    ],
                    sp=[f"Tool [ui.screenshot] => Captured zoom crop at {zoom_img}"],
                    is_win=True,
                ),
            ]
            _write_raw_turns_episode(run_dir, "ep1", turns, ep_summary={"outcome": "win"})

            stats: dict[str, int] = {"skipped_missing_image": 0, "skipped_validation_fail": 0}
            sft, _ = _extract_raw_turn_samples(
                [run_dir],
                root / "out",
                stats=stats,
                enable_dual_frame=True,
                prompt_mode="v3.2",
            )
            self.assertEqual(stats["skipped_missing_image"], 1)
            self.assertEqual(len(sft), 3, stats)

            step3_rows = {s["sash_meta"]["attempt_index"]: s for s in sft if s["sash_meta"]["step_index"] == 3}
            s3_att1 = step3_rows[1]
            s3_att2 = step3_rows[2]

            # Step 3 Attempt 1: NO fake dual-frame with Step 1 AND NO zoom image yet!
            self.assertEqual(len(s3_att1["images"]), 1)
            self.assertNotIn("s1.png", s3_att1["images"][0])
            self.assertEqual(s3_att1["messages"][1]["content"].count("<image>"), 1)
            self.assertNotIn("Frame Pair:", s3_att1["messages"][1]["content"])

            # Step 3 Attempt 2: Still NO Step 1 frame, HAS [s3.png, s3_zoom.png], AND exactly 2 <image> tags!
            self.assertEqual(len(s3_att2["images"]), 2)
            self.assertTrue(s3_att2["images"][0].endswith("s3.png"))
            self.assertTrue(s3_att2["images"][1].endswith("s3_zoom.png"))
            self.assertEqual(s3_att2["messages"][1]["content"].count("<image>"), 2)
            self.assertIn("Tool Scratchpad (this turn):", s3_att2["messages"][1]["content"])


if __name__ == "__main__":
    unittest.main()
