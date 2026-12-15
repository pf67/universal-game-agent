from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.exporter.atomic_sft_packer import (  # noqa: E402
    _make_sample,
    audit_atomic_sample_m2_6,
    build_atomic_system_prompt_v32,
)
from flywheel.exporter.strategic_depth_augmenter import (  # noqa: E402
    StrategicDepthConfig,
    audit_v45_dataset_balance,
    build_strategic_depth_staging_bundle,
    format_structured_deep_think,
    mine_narrative_retrieval_samples,
    mine_tactical_depth_samples,
)


def _make_png(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (320, 200)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


class TestStrategicDepthAugmenter(unittest.TestCase):
    def test_format_structured_deep_think_enforces_200_to_600_chars(self) -> None:
        cfg = StrategicDepthConfig(deep_think_min_chars=200, deep_think_max_chars=600)

        short_out = format_structured_deep_think(
            raw_thought="Play card A.",
            rationale="Card A wins lane 1.",
            action_brief="click e3 (Card A)",
            mode="tactical",
            obs_summary="Mana 3/4, Lane 1: 2 vs 1.",
            candidate_summary="Enabled=2, Disabled=1",
            cfg=cfg,
        )
        self.assertGreaterEqual(len(short_out), 200)
        self.assertLessEqual(len(short_out), 600)
        self.assertIn("1)", short_out)
        self.assertIn("2)", short_out)
        self.assertIn("3)", short_out)

        very_long_thought = " ".join(
            [f"Sentence {i}: Evaluate mana cost 3/5 and compare threshold 4 vs 2 in region {i}." for i in range(40)]
        )
        long_out = format_structured_deep_think(
            raw_thought=very_long_thought,
            rationale="Commit legal high-value unit to secure region threshold.",
            action_brief="click e7 (Vanguard Unit)",
            mode="tactical",
            cfg=cfg,
        )
        self.assertGreaterEqual(len(long_out), 200)
        self.assertLessEqual(len(long_out), 600)

        narr_out = format_structured_deep_think(
            raw_thought="Witness claims they arrived at 15:00, contradicting the entry log.",
            rationale="Query narrative archive for entry log timestamp before presenting.",
            action_brief='memory.search_narrative(query="entry log")',
            mode="narrative_tool",
            cfg=cfg,
        )
        self.assertGreaterEqual(len(narr_out), 200)
        self.assertLessEqual(len(narr_out), 600)

    def test_audit_v45_dataset_balance_reports_search_narrative_gap_and_think_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_sft = Path(tmp) / "train.jsonl"
            p_dpo = Path(tmp) / "dpo.jsonl"
            rows = [
                {
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "u1"},
                        {"role": "assistant", "content": '{"mode":"act","action":{"op":"wait","ms":500}}'},
                    ],
                    "sash_meta": {"category": "tier1_dom", "tier": "tier1_direct", "surface": "dom", "game_id": "g_card"},
                },
                {
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "u2"},
                        {
                            "role": "assistant",
                            "content": "<think>" + ("Short thought check. " * 4) + '</think>\n{"mode":"act","action":{"op":"click","ref":"e1"}}',
                        },
                    ],
                    "sash_meta": {"category": "tier2_dom", "tier": "tier2_escalated", "surface": "dom", "game_id": "g_card"},
                },
                {
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "u3"},
                        {
                            "role": "assistant",
                            "content": "<think>" + ("Detailed check of archived testimony record. " * 7) + '</think>\n{"mode":"tool_call","capability":"memory.search_narrative","input":{"query":"logbook"}}',
                        },
                    ],
                    "sash_meta": {"category": "tool_discipline", "tier": "tier2_escalated", "surface": "mixed", "game_id": "g_story"},
                },
            ]
            p_sft.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            p_dpo.write_text(
                json.dumps(
                    {
                        "messages": rows[1]["messages"],
                        "rejected_response": '{"mode":"act","action":{"op":"wait","ms":1000}}',
                        "dpo_meta": {"subkind": "tactical_dpo"},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            audit = audit_v45_dataset_balance([p_sft], [p_dpo])
            self.assertEqual(audit["total_sft"], 3)
            self.assertEqual(audit["total_dpo"], 1)
            self.assertEqual(audit["memory_search_narrative"]["count"], 1)
            self.assertEqual(audit["memory_search_narrative"]["dpo_pairs"], 0)
            self.assertIn("zero_narrative_retrieval_dpo_pairs", audit["diagnosed_gaps"])
            self.assertEqual(audit["think_chars"]["tier2_all"]["count"], 2)

    def test_mine_narrative_retrieval_causal_chain_and_dpo_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_dir = tmp_p / "run-story"
            sc_dir = run_dir / "match-01"
            _make_png(sc_dir / "screens/s001.png", (40, 80, 120))
            _make_png(sc_dir / "screens/s002.png", (90, 60, 140))

            tool_dec = {
                "mode": "tool_call",
                "capability": "memory.search_narrative",
                "input": {"query": "Harbor Gate"},
                "rationale": "Verify exact archived testimony about Harbor Gate before selecting an option.",
            }
            act_dec = {
                "mode": "act",
                "action": {"op": "click", "ref": "e2"},
                "goalStatus": "in_progress",
                "rationale": "Retrieved archive confirms Harbor Gate was locked at 18:00; choose e2.",
                "memoryNotes": [],
            }
            turn1 = {
                "schemaVersion": "atomic_raw_turn.v1",
                "sessionId": "sess-story",
                "gameId": "generic_mystery_avg",
                "promptFormatVersion": "v3.2",
                "stepIndex": 10,
                "dispatched": True,
                "receiptClosed": True,
                "uiChanged": True,
                "beforeScreenshotPath": "screens/s001.png",
                "effectiveGoal": "Identify the contradiction in the witness statement.",
                "workingMemoryDigest": (
                    "Tracked Memory Facts:\n"
                    "- (general) log_harbor_gate: Guard log states Harbor Gate was sealed at 18:00.\n"
                    "[Meta-Recovery Directive (5/6 steps left)]: Temporary directive should be stripped."
                ),
                "observationBefore": {
                    "surfaceMode": "mixed",
                    "viewport": {"width": 1280, "height": 720},
                    "surfaceHash": "h-story-10",
                    "hasCanvas": True,
                    "availableKeys": ["Enter", "Escape"],
                    "elements": [
                        {"ref": "e1", "role": "button", "name": "North Bridge", "disabled": False, "x": 300, "y": 400},
                        {"ref": "e2", "role": "button", "name": "Harbor Gate", "disabled": False, "x": 600, "y": 400},
                        {"ref": "e3", "role": "button", "name": "West Pier", "disabled": False, "x": 900, "y": 400},
                    ],
                    "visibleTextBlocks": [{"region": "dialog", "text": "Which location contradicts the witness timeline?"}],
                    "diffFromPrevious": {"changed": True, "pixelDiffRatio": 0.2},
                },
                "toolScratchpad": [
                    'Tool [memory.search_narrative] => confirmed: {"query":"Harbor Gate","hits":[{"text":"Harbor Gate sealed at 18:00"}]}'
                ],
                "chosenPayload": {"mode": "act", "action": {"op": "click", "ref": "e2"}},
                "chosenRationale": act_dec["rationale"],
                "memoryNotesWritten": [],
                "llmAttempts": [
                    {
                        "attemptIndex": 1,
                        "phase": "tool_call",
                        "enableThinking": True,
                        "toolCapability": "memory.search_narrative",
                        "rawOutput": "<think>Check which location contradicts the witness timeline using the archive.</think>\n"
                        + json.dumps(tool_dec),
                        "parsedDecision": tool_dec,
                    },
                    {
                        "attemptIndex": 2,
                        "phase": "accepted_act",
                        "enableThinking": False,
                        "rawOutput": json.dumps(act_dec),
                        "parsedDecision": act_dec,
                    },
                ],
            }
            # Turn 2: Parser-IF puzzle command
            turn2 = {
                "schemaVersion": "atomic_raw_turn.v1",
                "sessionId": "sess-story",
                "gameId": "generic_parser_if",
                "promptFormatVersion": "v3.2",
                "stepIndex": 11,
                "dispatched": True,
                "receiptClosed": True,
                "uiChanged": True,
                "beforeScreenshotPath": "screens/s002.png",
                "effectiveGoal": "Unlock the archive door and collect the ledger.",
                "workingMemoryDigest": "Tracked Memory Facts:\n- (general) study_clue: Brass key rests on the oak desk.",
                "observationBefore": {
                    "surfaceMode": "dom",
                    "viewport": {"width": 1280, "height": 720},
                    "surfaceHash": "h-if-11",
                    "hasCanvas": False,
                    "elements": [
                        {"ref": "e1", "role": "textbox", "name": "Command input", "disabled": False, "x": 300, "y": 600},
                    ],
                    "visibleTextBlocks": [{"region": "main", "text": "Archive Study: A tarnished brass key sits on the desk."}],
                    "diffFromPrevious": {"changed": True, "pixelDiffRatio": 0.1},
                },
                "chosenPayload": {"mode": "act", "action": {"op": "type", "ref": "e1", "text": "take brass key", "submit": True}},
                "chosenRationale": "Pick up the brass key noted in room text to unlock the vault later.",
                "memoryNotesWritten": [],
                "llmAttempts": [],
            }
            (sc_dir / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(t) for t in (turn1, turn2)) + "\n", encoding="utf-8"
            )
            (run_dir / "summary.json").write_text(json.dumps({"outcome": "win"}), encoding="utf-8")

            out_dir = tmp_p / "out"
            res = mine_narrative_retrieval_samples([run_dir], out_dir)
            sft = res["sft_samples"]
            dpo = res["dpo_pairs"]
            self.assertEqual(len(sft), 3)  # tool_call + post_tool_act + parser_if_puzzle
            self.assertEqual(len(dpo), 1)

            tool_sft = next(x for x in sft if x["sash_meta"]["subkind"] == "narrative_retrieval_tool_call")
            post_sft = next(x for x in sft if x["sash_meta"]["subkind"] == "narrative_retrieval_post_tool_act")

            # Strict causal isolation: pre-tool prompt MUST NOT leak the tool receipt; post-tool prompt MUST include it!
            self.assertNotIn("Tool [memory.search_narrative]", tool_sft["messages"][1]["content"])
            self.assertIn("Tool [memory.search_narrative]", post_sft["messages"][1]["content"])
            # Transient MRS directive stripped
            self.assertNotIn("[Meta-Recovery Directive", tool_sft["messages"][1]["content"])

            # All emitted SFT and DPO pass M2-6 hard gate and enforce 200..600 char deep think
            for row in (*sft, *dpo):
                chk = audit_atomic_sample_m2_6(row)
                self.assertTrue(chk["ok"], chk)
                meta = row.get("sash_meta") or row.get("dpo_meta")
                self.assertGreaterEqual(meta["think_chars"], 200)
                self.assertLessEqual(meta["think_chars"], 600)

            # DPO rejected must be a distractor choice != e2 on the EXACT same context, with format-matched <think>
            self.assertEqual(dpo[0]["messages"][1]["content"], tool_sft["messages"][1]["content"])
            rej_raw = dpo[0]["rejected_response"]
            self.assertTrue(rej_raw.startswith("<think>") and "</think>" in rej_raw)
            rej_low = rej_raw.lower()
            for banned in ("blindly", "guessing", "without checking", "without verifying", "unaffordable", "盲猜"):
                self.assertNotIn(banned, rej_low)
            rej = json.loads(rej_raw.split("</think>", 1)[1].strip())
            self.assertEqual(rej["mode"], "act")
            self.assertNotEqual(rej["action"].get("ref"), "e2")

    def test_mine_tactical_depth_live_and_dataset_with_outcome_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # 1) Winning tactical live run
            win_run = tmp_p / "run-board-win"
            win_sc = win_run / "match-01"
            _make_png(win_sc / "screens/s001.png", (20, 120, 60))
            turn_win = {
                "schemaVersion": "atomic_raw_turn.v1",
                "sessionId": "sess-board-win",
                "gameId": "generic_card_board",
                "promptFormatVersion": "v3.2",
                "stepIndex": 5,
                "dispatched": True,
                "receiptClosed": True,
                "uiChanged": True,
                "beforeScreenshotPath": "screens/s001.png",
                "effectiveGoal": "Reach 8 victory points before opponent.",
                "workingMemoryDigest": "Tracked Memory Facts:\n- (general) board_plan: Sector B needs 2 power to score 3 points.",
                "observationBefore": {
                    "surfaceMode": "dom",
                    "viewport": {"width": 1280, "height": 800},
                    "surfaceHash": "h-board-5",
                    "hasCanvas": False,
                    "elements": [
                        {"ref": "e1", "role": "button", "name": "Heavy Golem (Cost 6, Power 4)", "disabled": True, "x": 200, "y": 700},
                        {"ref": "e2", "role": "button", "name": "Scout Unit (Cost 2, Power 2)", "disabled": False, "x": 400, "y": 700},
                        {"ref": "e3", "role": "button", "name": "Pass Turn", "disabled": False, "x": 900, "y": 700},
                    ],
                    "visibleTextBlocks": [{"region": "hud", "text": "Energy: 3/4 | Score: 5 vs 4 | Sector B threshold: 2/3"}],
                    "diffFromPrevious": {"changed": True, "pixelDiffRatio": 0.15},
                },
                "chosenPayload": {"mode": "act", "action": {"op": "click", "ref": "e2"}},
                "chosenThought": (
                    "Energy is 3/4, so Heavy Golem (Cost 6) is disabled and unaffordable. "
                    "Scout Unit costs 2 energy and adds 2 power to surpass Sector B threshold 3/3 for +3 VP. "
                    "Playing e2 secures the lead instead of passing."
                ),
                "chosenRationale": "Play legal 2-cost Scout Unit to secure Sector B threshold.",
                "memoryNotesWritten": [],
                "llmAttempts": [],
            }
            (win_sc / "sft_raw_turns.jsonl").write_text(json.dumps(turn_win) + "\n", encoding="utf-8")
            (win_run / "summary.json").write_text(json.dumps({"outcome": "win"}), encoding="utf-8")

            # 2) Losing run MUST be blocked by strict outcome gate
            loss_run = tmp_p / "run-board-loss"
            loss_sc = loss_run / "match-01"
            _make_png(loss_sc / "screens/s001.png", (180, 30, 30))
            (loss_sc / "sft_raw_turns.jsonl").write_text(json.dumps(turn_win) + "\n", encoding="utf-8")
            (loss_run / "summary.json").write_text(json.dumps({"outcome": "loss"}), encoding="utf-8")

            # 3) Channel 3B v2 style OCR tactical video dataset row
            ds_root = tmp_p / "ds_stage"
            _make_png(ds_root / "images/vid_01.jpg", (50, 90, 150), size=(960, 540))
            sys_p, _ = build_atomic_system_prompt_v32(surface_mode="mixed", goal="Defend lane and deploy unit.")
            ds_row = _make_sample(
                system_prompt=sys_p,
                user_text=(
                    "<image>\n\nGoal: Defend lane and deploy unit.\n\n"
                    "Step 9 | mode=mixed | hash=wt-123 | viewport=960x540 | activeDialog=false | hasCanvas=true\n\n"
                    "Visible Text Regions:\nDP 24 | Enemies 3/10 | Deploy Limit 4"
                ),
                assistant_reply=(
                    "<think>DP is 24 and deploy limit is 4. Center lane has heavy armor approaching, so drag 10-cost blocker to (473, 343).</think>\n"
                    '{"mode":"act","action":{"op":"drag","fromX":470,"fromY":491,"toX":473,"toY":343},"goalStatus":"in_progress","rationale":"Deploy 10-cost blocker to hold center lane.","memoryNotes":[]}'
                ),
                images=["images/vid_01.jpg"],
                meta={
                    "source": "walkthrough_video_v2",
                    "prompt_format_version": "v3.2",
                    "diagnostic_policy": "advisory_progress",
                    "surface": "mixed",
                    "coord_space": "pixel",
                    "image_size": [960, 540],
                    "episode_outcome": "win",
                    "has_ocr": True,
                    "game_id": "generic_tower_defense",
                    "run_id": "wt_td_01",
                },
            )
            ds_jsonl = ds_root / "train.jsonl"
            ds_jsonl.write_text(json.dumps(ds_row) + "\n", encoding="utf-8")

            out_dir = tmp_p / "staging_out"
            rep = build_strategic_depth_staging_bundle(
                out_dir=out_dir,
                v45_sft_paths=[ds_jsonl],
                tactical_run_dirs=[win_run, loss_run],
                tactical_dataset_jsonl_paths=[ds_jsonl],
                tactical_dataset_image_roots=[ds_root],
                cfg=StrategicDepthConfig.from_dict({"deep_think_min_chars": 200, "deep_think_max_chars": 600}),
            )
            self.assertEqual(rep["totals"]["tactical_depth_sft"], 2)  # 1 live win + 1 dataset (loss blocked!)
            self.assertEqual(rep["totals"]["tactical_depth_dpo"], 2)
            self.assertEqual(rep["mining_stats"]["tactical"]["tactical_skipped_outcome_gate"], 1)
            self.assertEqual(rep["totals"]["m2_6_dropped_post_filter"], 0)
            self.assertEqual(rep["think_chars_emitted"]["sft_all"]["pct_in_200_600"], 100.0)
            self.assertTrue((out_dir / "strategic_depth_audit_report.json").is_file())
            self.assertTrue((out_dir / "tactical_depth_dpo.jsonl").is_file())

            dpo_rows = [json.loads(ln) for ln in (out_dir / "tactical_depth_dpo.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            live_dpo = next(r for r in dpo_rows if r["dpo_meta"]["dpo_origin"] == "live_tactical_run")
            self.assertEqual(live_dpo["dpo_meta"]["rejected_kind"], "blind_click_disabled")
            live_rej_raw = live_dpo["rejected_response"]
            self.assertTrue(live_rej_raw.startswith("<think>") and "</think>" in live_rej_raw)
            for banned in ("blindly", "guessing", "without checking", "without verifying", "unaffordable", "盲猜"):
                self.assertNotIn(banned, live_rej_raw.lower())
            live_rej_payload = json.loads(live_rej_raw.split("</think>", 1)[1].strip())
            self.assertEqual(live_rej_payload["action"]["ref"], "e1")


if __name__ == "__main__":
    unittest.main()
