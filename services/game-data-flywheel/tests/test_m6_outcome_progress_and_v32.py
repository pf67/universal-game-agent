"""Unit tests for Milestone 6 (M6) Outcome Gating, Reversible UI-Fidget Exclusion,
Outcome-Driven Progress DPO, and `promptMode='v3.2'` (`advisory_progress`) support.
"""

from __future__ import annotations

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

from colab.eval_qwen4_atomic import (  # noqa: E402
    aggregate_atomic_metrics,
    render_atomic_comparison_markdown,
    score_atomic_val_prediction,
)
from flywheel.exporter.atomic_sft_packer import (  # noqa: E402
    _extract_raw_turn_samples,
    audit_atomic_sample_m2_6,
    build_outcome_progress_dpo_pairs,
    compress_concise_think,
    convert_sample_to_v32,
    detect_reversible_ui_fidget_steps,
    evaluate_episode_outcome_gate,
    pack_atomic_v4_dataset,
    strip_legacy_audit_from_prompt,
    strip_legacy_audit_from_reply,
    validate_atomic_sft_reply,
)


def _write_tiny_png(path: Path, width: int = 32, height: int = 24) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = b"".join(b"\x00" + b"\x22\x66\xaa" * width for _ in range(height))

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def _make_dom_raw_turn(
    *,
    session_id: str,
    game_id: str,
    step_index: int,
    img_path: Path,
    hash_before: str,
    hash_after: str,
    action: dict[str, Any],
    target_key: str,
    rationale: str,
    elements: list[dict[str, Any]],
    score_before: int = 0,
    score_after: int = 0,
    is_terminal: bool = False,
    terminal_outcome: str | None = None,
    open_diag: dict[str, Any] | None = None,
    include_legacy_audit: bool = False,
    added_text_snippets: list[str] | None = None,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    dec: dict[str, Any] = {
        "mode": "act",
        "action": action,
        "goalStatus": "achieved" if (is_terminal and terminal_outcome == "win") else "in_progress",
        "rationale": rationale,
        "memoryNotes": [],
    }
    if include_legacy_audit and open_diag:
        dec["decisionAudit"] = {
            "diagnosisId": open_diag["diagnosisId"],
            "acknowledgedHypothesisId": open_diag["hypotheses"][0]["hypothesisId"],
            "changedApproach": True,
            "correctionSummary": "Switched away from stalled action.",
            "verificationPlan": ["Verify board state changes"],
        }
    js = json.dumps(dec, ensure_ascii=False, separators=(",", ":"))
    if enable_thinking:
        th = compress_concise_think("", rationale, action_summary=target_key)
        raw_out = f"<think>\n{th}\n</think>\n{js}"
    else:
        raw_out = js

    return {
        "schemaVersion": "atomic_raw_turn.v1",
        "sessionId": session_id,
        "gameId": game_id,
        "armId": "airi-tiered-full",
        "stepIndex": step_index,
        "executedTier": "tier2_escalated" if enable_thinking else "tier1_direct",
        "enableThinking": enable_thinking,
        "beforeScreenshotPath": str(img_path),
        "afterScreenshotPath": str(img_path),
        "observationBefore": {
            "observationId": f"obs-{step_index}-b",
            "surfaceMode": "dom",
            "viewport": {"width": 1280, "height": 720},
            "surfaceHash": hash_before,
            "hasActiveDialog": False,
            "hasCanvas": False,
            "elements": elements,
            "screenshotPath": str(img_path),
            "diffFromPrevious": {"changed": True, "addedTextSnippets": []},
        },
        "observationAfter": {
            "observationId": f"obs-{step_index}-a",
            "surfaceMode": "dom",
            "viewport": {"width": 1280, "height": 720},
            "surfaceHash": hash_after,
            "hasActiveDialog": False,
            "hasCanvas": False,
            "elements": elements,
            "screenshotPath": str(img_path),
            "diffFromPrevious": {"changed": hash_after != hash_before, "addedTextSnippets": list(added_text_snippets or [])},
        },
        "openDiagnosisBefore": open_diag,
        "workingMemoryDigest": "(empty)",
        "recentActions": [],
        "toolScratchpad": [],
        "registeredMacros": [],
        "llmAttempts": [
            {
                "attemptIndex": 1,
                "phase": "accepted_act",
                "enableThinking": enable_thinking,
                "rawOutput": raw_out,
                "parsedMode": "act",
                "parsedDecision": dec,
            }
        ],
        "chosenPayload": {"kind": "act", "action": action, "targetKey": target_key},
        "normalizedAction": action,
        "chosenRationale": rationale,
        "chosenThought": "",
        "chosenGoalStatus": dec["goalStatus"],
        "memoryNotesWritten": [],
        "evalBefore": {"objectiveScore": score_before, "isTerminal": False},
        "evalAfter": {
            "objectiveScore": score_after,
            "isTerminal": is_terminal,
            **({"terminalOutcome": terminal_outcome} if terminal_outcome else {}),
        },
        "uiChanged": hash_after != hash_before,
        "dispatched": True,
        "receiptClosed": True,
    }


class TestM6OutcomeProgressAndV32(unittest.TestCase):
    def test_evaluate_episode_outcome_gate_rules(self) -> None:
        # 1. Explicit loss / draw -> REJECT
        loss_res = evaluate_episode_outcome_gate([], episode_summary={"outcome": "loss", "objectiveScore": 0})
        self.assertFalse(loss_res["allow_sft_positive"])
        self.assertEqual(loss_res["reason"], "outcome_loss_or_draw")

        draw_res = evaluate_episode_outcome_gate([], episode_summary={"outcome": "draw", "objectiveScore": 3})
        self.assertFalse(draw_res["allow_sft_positive"])

        # 2. max_steps with 0:4 / objectiveScore=0 and zero milestone -> REJECT (proxy-reward trap!)
        heg_loss = evaluate_episode_outcome_gate(
            [{"evalBefore": {"objectiveScore": 0}, "evalAfter": {"objectiveScore": 0}}],
            run_summary={"matches": 1, "wins": 0, "matchSummaries": [{"matchId": "match-01", "outcome": "max_steps", "objectiveScore": 0}]},
            scenario_id="match-01",
        )
        self.assertFalse(heg_loss["allow_sft_positive"])
        self.assertEqual(heg_loss["reason"], "max_steps_zero_score_no_milestone")

        heg_trailing = evaluate_episode_outcome_gate(
            [],
            episode_summary={"outcome": "max_steps", "myScore": 1, "oppScore": 4, "objectiveScore": 1},
        )
        self.assertFalse(heg_trailing["allow_sft_positive"])
        self.assertEqual(heg_trailing["reason"], "max_steps_not_winning")

        # 3. Verified win / completed -> ADMIT
        win_res = evaluate_episode_outcome_gate([], episode_summary={"outcome": "win", "objectiveScore": 8})
        self.assertTrue(win_res["allow_sft_positive"])
        self.assertEqual(win_res["reason"], "verified_win_or_completed")

        comp_res = evaluate_episode_outcome_gate(
            [],
            run_summary={"scenarioSummaries": [{"scenarioId": "T4_forest", "outcome": "completed"}]},
            scenario_id="T4_forest",
        )
        self.assertTrue(comp_res["allow_sft_positive"])

        # 4. max_steps WITH verified milestone / chapter advance -> ADMIT
        milestone_res = evaluate_episode_outcome_gate(
            [
                {"evalBefore": {"chapterIndex": 1, "milestonesCompleted": 0}, "evalAfter": {"chapterIndex": 1, "milestonesCompleted": 0}},
                {"evalBefore": {"chapterIndex": 1, "milestonesCompleted": 0}, "evalAfter": {"chapterIndex": 2, "milestonesCompleted": 1}},
            ],
            episode_summary={"outcome": "max_steps", "objectiveScore": 0},
        )
        self.assertTrue(milestone_res["allow_sft_positive"])
        self.assertEqual(milestone_res["reason"], "verified_milestone_progress")

        # 5. Autonomous run requires real progression
        auto_ok = evaluate_episode_outcome_gate(
            [
                {"observationBefore": {"surfaceHash": "h1"}, "observationAfter": {"surfaceHash": "h2"}},
                {"observationBefore": {"surfaceHash": "h2"}, "observationAfter": {"surfaceHash": "h3"}},
            ],
            episode_summary={"goalMode": "autonomous"},
        )
        self.assertTrue(auto_ok["allow_sft_positive"])

        auto_stalled = evaluate_episode_outcome_gate(
            [{"observationBefore": {"surfaceHash": "h1"}, "observationAfter": {"surfaceHash": "h1"}}],
            episode_summary={"goalMode": "autonomous"},
        )
        self.assertFalse(auto_stalled["allow_sft_positive"])

    def test_detect_reversible_ui_fidget_steps_and_canonical_exemptions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "f.png"
            _write_tiny_png(img)
            els = [
                {"ref": "e1", "role": "button", "name": "派遣至地区1 上海", "bbox": {"x": 100, "y": 200, "width": 80, "height": 30}},
                {"ref": "e2", "role": "button", "name": "查看地区1 上海", "bbox": {"x": 200, "y": 200, "width": 80, "height": 30}},
                {"ref": "e3", "role": "button", "name": "关闭卡牌详情", "bbox": {"x": 300, "y": 200, "width": 80, "height": 30}},
                {"ref": "e4", "role": "button", "name": "法庭记录", "bbox": {"x": 400, "y": 200, "width": 80, "height": 30}},
            ]
            turns = [
                # Step 0: Legitimate board dispatch (score 0 -> 1, new hash) -> MUST NOT be flagged
                _make_dom_raw_turn(
                    session_id="s1", game_id="hegemony", step_index=1, img_path=img,
                    hash_before="rev-b0", hash_after="rev-b1",
                    action={"op": "click", "ref": "e1"}, target_key="派遣至地区1 上海",
                    rationale="Dispatch unit to capture Shanghai.", elements=els, score_before=0, score_after=1,
                ),
                # Step 1: Open card inspection -> hash rev-detail (no score/new-text)
                _make_dom_raw_turn(
                    session_id="s1", game_id="hegemony", step_index=2, img_path=img,
                    hash_before="rev-b1", hash_after="rev-detail",
                    action={"op": "click", "ref": "e2"}, target_key="查看地区1 上海",
                    rationale="Inspect region detail.", elements=els, score_before=1, score_after=1,
                ),
                # Step 2: Close card detail -> returns to rev-b1 (reversible open/close pair!)
                _make_dom_raw_turn(
                    session_id="s1", game_id="hegemony", step_index=3, img_path=img,
                    hash_before="rev-detail", hash_after="rev-b1",
                    action={"op": "click", "ref": "e3"}, target_key="关闭卡牌详情",
                    rationale="Close card detail.", elements=els, score_before=1, score_after=1,
                ),
                # Step 3: First-time inspection that reveals NEW unseen testimony/evidence text -> MUST NOT be flagged!
                _make_dom_raw_turn(
                    session_id="s1", game_id="courtroom", step_index=4, img_path=img,
                    hash_before="rev-b1", hash_after="rev-evidence-1",
                    action={"op": "click", "ref": "e4"}, target_key="查看证物袋",
                    rationale="Open court record to inspect crime scene photo for the first time.",
                    elements=els, score_before=1, score_after=1,
                    added_text_snippets=["证物：沾血的怀表（停在 23:15）"],
                ),
                # Step 4: Hash revisit cycle returning to rev-b0 within K=6 window (even though label isn't toggle!)
                _make_dom_raw_turn(
                    session_id="s1", game_id="hegemony", step_index=5, img_path=img,
                    hash_before="rev-evidence-1", hash_after="rev-b0",
                    action={"op": "click", "ref": "e1"}, target_key="返回上一屏",
                    rationale="Bounce back to old hash.", elements=els, score_before=1, score_after=1,
                ),
            ]
            flagged = detect_reversible_ui_fidget_steps(turns, window_k=6)
            self.assertNotIn(0, flagged)
            self.assertIn(1, flagged)
            self.assertIn(2, flagged)
            self.assertEqual(flagged[1], "reversible_toggle_pair")
            self.assertEqual(flagged[2], "reversible_toggle_pair")
            self.assertNotIn(3, flagged)  # First-time unseen evidence text is preserved!
            self.assertIn(4, flagged)
            self.assertEqual(flagged[4], "reversible_hash_revisit_k6")

    def test_v32_validation_audit_stripping_and_eval_scoring(self) -> None:
        # 1. Strip legacy audit from prompt & reply
        legacy_prompt = (
            "<image>\n\nStep 5 | mode=dom | hash=rev-1\n\n"
            "OPEN DIAGNOSTIC ASSESSMENT:\n"
            "- diagnosisId: diag-1\n"
            "- hypothesisId: hyp-1\n"
            "- failedApproachSignatures: click:e2\n"
            "- correctionRequirements: Include valid decisionAudit.\n\n"
            "Surface Diff Since Previous Step:\nchanged=true"
        )
        cleaned_p = strip_legacy_audit_from_prompt(legacy_prompt)
        self.assertNotIn("OPEN DIAGNOSTIC ASSESSMENT", cleaned_p)
        self.assertNotIn("failedApproachSignatures", cleaned_p)
        self.assertIn("Surface Diff Since Previous Step:", cleaned_p)

        th = compress_concise_think("", "Dispatch unit directly to Shanghai.", action_summary="click e1")
        legacy_reply = (
            f"<think>\n{th}\n</think>\n"
            + json.dumps(
                {
                    "mode": "act",
                    "action": {"op": "click", "ref": "e1"},
                    "goalStatus": "in_progress",
                    "rationale": "Dispatch unit.",
                    "memoryNotes": [],
                    "decisionAudit": {
                        "diagnosisId": "diag-1",
                        "acknowledgedHypothesisId": "hyp-1",
                        "changedApproach": True,
                        "correctionSummary": "Switched",
                        "verificationPlan": ["Check"],
                    },
                },
                ensure_ascii=False,
            )
        )
        # v3.2 MUST reject legacy decisionAudit!
        bad_v32 = validate_atomic_sft_reply(legacy_reply, valid_refs=["e1"], expect_think=True, prompt_mode="v3.2")
        self.assertFalse(bad_v32["ok"])
        self.assertTrue(bad_v32.get("legacy_decision_audit_in_v32"))

        # Stripped reply MUST pass v3.2!
        clean_reply = strip_legacy_audit_from_reply(legacy_reply)
        self.assertNotIn("decisionAudit", clean_reply)
        ok_v32 = validate_atomic_sft_reply(clean_reply, valid_refs=["e1"], expect_think=True, prompt_mode="v3.2")
        self.assertTrue(ok_v32["ok"], ok_v32)

        # convert_sample_to_v32 produces a 100% M2-6 & v3.2 compliant sample!
        legacy_sample = {
            "messages": [
                {"role": "system", "content": "Rule 1.\n- When OPEN DIAGNOSTIC ASSESSMENT is active, include valid decisionAudit.\nRule 2."},
                {"role": "user", "content": legacy_prompt + '\n\nInteractive Elements (2 enabled, 0 disabled):\ne1 [button] "派遣至地区1 上海" @200,300\ne2 [button] "关闭卡牌详情" @400,300'},
                {"role": "assistant", "content": legacy_reply},
            ],
            "images": ["images/a.png"],
            "sash_meta": {
                "category": "decision_audit",
                "surface": "dom",
                "tier": "tier2_escalated",
                "require_audit": True,
                "forbidden_signatures": ["click:e2"],
                "valid_refs": ["e1", "e2"],
                "element_names_by_ref": {"e1": "派遣至地区1 上海", "e2": "关闭卡牌详情"},
            },
        }
        v32_sample = convert_sample_to_v32(legacy_sample)
        aud_v32 = audit_atomic_sample_m2_6(v32_sample)
        self.assertTrue(aud_v32["ok"], aud_v32)
        self.assertFalse(aud_v32["legacy_audit_in_v32"])
        self.assertEqual(v32_sample["sash_meta"]["prompt_format_version"], "v3.2")
        self.assertFalse(v32_sample["sash_meta"]["require_audit"])

        # Eval scoring under v3.2: clean reply passes & gets progress_non_fidget_ok=True; legacy decisionAudit fails!
        sc_good = score_atomic_val_prediction(v32_sample, clean_reply)
        self.assertTrue(sc_good["json_valid"])
        self.assertIsNone(sc_good["audit_ok"])
        self.assertTrue(sc_good["v32_no_legacy_audit_ok"])
        self.assertTrue(sc_good["progress_non_fidget_ok"])

        sc_fidget = score_atomic_val_prediction(
            v32_sample,
            f"<think>\n{th}\n</think>\n" + json.dumps({"mode": "act", "action": {"op": "click", "ref": "e2"}, "goalStatus": "in_progress", "rationale": "Close detail.", "memoryNotes": []}),
        )
        self.assertTrue(sc_fidget["json_valid"])
        self.assertFalse(sc_fidget["progress_non_fidget_ok"])

        sc_legacy = score_atomic_val_prediction(v32_sample, legacy_reply)
        self.assertFalse(sc_legacy["json_valid"])
        self.assertFalse(sc_legacy["v32_no_legacy_audit_ok"])

        agg_pass = aggregate_atomic_metrics([{"score": sc_good}])
        self.assertTrue(agg_pass["gate_passed"], agg_pass)
        self.assertEqual(agg_pass["v32_count"], 1)
        self.assertEqual(agg_pass["v32_no_legacy_audit_rate"], 1.0)
        md = render_atomic_comparison_markdown({"models": [{"label": "v4_5_v32", "metrics": agg_pass}]})
        self.assertIn("v3.2 Zero Legacy-Audit Rate", md)

        agg_fail = aggregate_atomic_metrics([{"score": sc_legacy}])
        self.assertFalse(agg_fail["gate_passed"])

    def test_end_to_end_v32_outcome_gate_and_progress_dpo_builder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            els = [
                {"ref": "e1", "role": "button", "name": "派遣至地区1 上海", "bbox": {"x": 100, "y": 200, "width": 100, "height": 32}},
                {"ref": "e2", "role": "button", "name": "查看地区1 上海", "bbox": {"x": 220, "y": 200, "width": 100, "height": 32}},
                {"ref": "e3", "role": "button", "name": "关闭卡牌详情", "bbox": {"x": 340, "y": 200, "width": 100, "height": 32}},
                {"ref": "e4", "role": "button", "name": "让过", "bbox": {"x": 460, "y": 200, "width": 80, "height": 32}},
            ]
            open_diag = {
                "diagnosisId": "diag-heg-1",
                "status": "open",
                "diagnosticKind": "repeated_action_no_progress",
                "summary": "Repeated UI inspection without capturing region.",
                "hypotheses": [{"hypothesisId": "hyp-1"}],
                "failedApproachSignatures": ["click:e2"],
            }

            # Winning Hegemony 8:0 match (with 1 real dispatch + 1 open/close fidget pair that must be filtered out!)
            win_run = root / "hegemony_win_run"
            win_match = win_run / "match-01"
            win_img = win_match / "screens" / "s1.png"
            _write_tiny_png(win_img)
            (win_run / "summary.json").write_text(
                json.dumps({"gameId": "hidden_world_hegemony", "matches": 1, "wins": 1, "matchSummaries": [{"matchId": "match-01", "outcome": "win", "objectiveScore": 8}]}),
                encoding="utf-8",
            )
            win_turns = [
                _make_dom_raw_turn(
                    session_id="heg-win-01", game_id="hidden_world_hegemony", step_index=1, img_path=win_img,
                    hash_before="rev-w0", hash_after="rev-w1",
                    action={"op": "click", "ref": "e1"}, target_key="派遣至地区1 上海",
                    rationale="Commit irreversible dispatch to capture Shanghai.",
                    elements=els, score_before=0, score_after=2, open_diag=open_diag, include_legacy_audit=True, enable_thinking=True,
                ),
                _make_dom_raw_turn(
                    session_id="heg-win-01", game_id="hidden_world_hegemony", step_index=2, img_path=win_img,
                    hash_before="rev-w1", hash_after="rev-detail",
                    action={"op": "click", "ref": "e2"}, target_key="查看地区1 上海",
                    rationale="Open detail panel.", elements=els, score_before=2, score_after=2,
                ),
                _make_dom_raw_turn(
                    session_id="heg-win-01", game_id="hidden_world_hegemony", step_index=3, img_path=win_img,
                    hash_before="rev-detail", hash_after="rev-w1",
                    action={"op": "click", "ref": "e3"}, target_key="关闭卡牌详情",
                    rationale="Close detail panel.", elements=els, score_before=2, score_after=2,
                ),
                _make_dom_raw_turn(
                    session_id="heg-win-01", game_id="hidden_world_hegemony", step_index=4, img_path=win_img,
                    hash_before="rev-w1", hash_after="rev-w2",
                    action={"op": "click", "ref": "e1"}, target_key="派遣至地区1 上海",
                    rationale="Seal final winning region capture.",
                    elements=els, score_before=2, score_after=8, is_terminal=True, terminal_outcome="win",
                ),
            ]
            (win_match / "sft_raw_turns.jsonl").write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in win_turns) + "\n", encoding="utf-8")

            # Losing Hegemony 0:4 max_steps match (ALL turns must be rejected from SFT, harvested as DPO rejected!)
            loss_run = root / "hegemony_loss_run"
            loss_match = loss_run / "match-01"
            loss_img = loss_match / "screens" / "l1.png"
            _write_tiny_png(loss_img)
            (loss_run / "summary.json").write_text(
                json.dumps({"gameId": "hidden_world_hegemony", "matches": 1, "wins": 0, "matchSummaries": [{"matchId": "match-01", "outcome": "max_steps", "objectiveScore": 0, "myScore": 0, "oppScore": 4}]}),
                encoding="utf-8",
            )
            loss_turns = [
                _make_dom_raw_turn(
                    session_id="heg-loss-01", game_id="hidden_world_hegemony", step_index=1, img_path=loss_img,
                    hash_before="rev-l0", hash_after="rev-ldetail",
                    action={"op": "click", "ref": "e2"}, target_key="查看地区1 上海",
                    rationale="Inspect region without acting.", elements=els, score_before=0, score_after=0,
                ),
                _make_dom_raw_turn(
                    session_id="heg-loss-01", game_id="hidden_world_hegemony", step_index=2, img_path=loss_img,
                    hash_before="rev-ldetail", hash_after="rev-l0",
                    action={"op": "click", "ref": "e3"}, target_key="关闭卡牌详情",
                    rationale="Close card detail.", elements=els, score_before=0, score_after=0,
                ),
                _make_dom_raw_turn(
                    session_id="heg-loss-01", game_id="hidden_world_hegemony", step_index=3, img_path=loss_img,
                    hash_before="rev-l0", hash_after="rev-l1",
                    action={"op": "click", "ref": "e4"}, target_key="让过",
                    rationale="Pass turn passively.", elements=els, score_before=0, score_after=0,
                ),
            ]
            (loss_match / "sft_raw_turns.jsonl").write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in loss_turns) + "\n", encoding="utf-8")

            # 1. Extract with prompt_mode='v3.2' (outcome_gate & fidget filter default ON!)
            out_dir = root / "out_v32"
            stats: dict[str, int] = {"skipped_missing_image": 0, "skipped_validation_fail": 0}
            sft_samples, _ = _extract_raw_turn_samples([win_run, loss_run], out_dir, stats=stats, prompt_mode="v3.2")
            self.assertEqual(stats["skipped_outcome_gate_episodes"], 1)
            self.assertEqual(stats["skipped_outcome_gate_turns"], 3)
            self.assertEqual(stats["skipped_reversible_fidget"], 2)
            # Only the 2 winning progression turns survive!
            self.assertEqual(len(sft_samples), 2)
            for s in sft_samples:
                self.assertEqual(s["sash_meta"]["prompt_format_version"], "v3.2")
                self.assertNotIn("OPEN DIAGNOSTIC ASSESSMENT:", s["messages"][1]["content"])
                self.assertNotIn("decisionAudit", s["messages"][2]["content"])
                self.assertTrue(audit_atomic_sample_m2_6(s)["ok"])

            # 2. Build Outcome-Driven Progress DPO pairs directly from winning vs losing runs!
            dpo_pairs = build_outcome_progress_dpo_pairs(
                winning_runs=[win_run],
                losing_runs=[loss_run],
                out_dir=root / "dpo_out",
                prompt_mode="v3.2",
            )
            self.assertGreaterEqual(len(dpo_pairs), 2)
            for dp in dpo_pairs:
                self.assertEqual(dp["dpo_meta"]["prompt_format_version"], "v3.2")
                self.assertIn(dp["dpo_meta"]["dpo_kind"], ("outcome_progress_vs_reversible_inspect", "outcome_progress_vs_passive_pass"))
                self.assertNotIn("decisionAudit", dp["messages"][2]["content"])
                self.assertNotIn("decisionAudit", dp["rejected_response"])
                self.assertNotIn("OPEN DIAGNOSTIC ASSESSMENT:", dp["messages"][1]["content"])
                self.assertTrue(audit_atomic_sample_m2_6(dp)["ok"])

            # 3. Full pack_atomic_v4_dataset in v3.2 mode with DPO export!
            pack_out = root / "packed_v32"
            dpo_file = pack_out / "atomic_v4_5_dpo.jsonl"
            manifest = pack_atomic_v4_dataset(
                pixel_runs=[],
                web_runs=[win_run, loss_run],
                out_dir=pack_out,
                prompt_mode="v3.2",
                export_dpo_path=dpo_file,
                val_ratio=0.0,
            )
            self.assertEqual(manifest["prompt_mode"], "v3.2")
            self.assertEqual(manifest["diagnostic_policy"], "advisory_progress")
            self.assertTrue(manifest["outcome_gate"])
            self.assertTrue(manifest["filter_reversible_fidget"])
            self.assertEqual(manifest["filtering_stats"]["skipped_outcome_gate_episodes"], 1)
            self.assertEqual(manifest["filtering_stats"]["skipped_reversible_fidget"], 2)
            self.assertGreaterEqual(manifest["counts"]["outcome_progress_dpo_pairs"], 2)
            self.assertNotIn("decision_audit", manifest["counts"]["by_category_train"])


if __name__ == "__main__":
    unittest.main()
