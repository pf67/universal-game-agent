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
    _compose_working_memory_section,
    _make_sample,
    audit_atomic_sample_m2_6,
    build_atomic_system_prompt_v32,
    sanitize_memory_notes_transient_refs,
)
from flywheel.exporter.meta_recovery_pipeline import (  # noqa: E402
    count_m83_verified_anchors,
    find_mrs_directive_leaks,
    harvest_and_audit_v32_live_runs,
    strip_meta_recovery_directives,
)


def _make_png(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (320, 200)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


class TestF1M83AnchorsAndHarvest(unittest.TestCase):
    def test_strip_directives_removes_overlay_anchors_but_preserves_learned_rules_anchors(self) -> None:
        raw_wm = "\n".join(
            [
                "Learned Rules:",
                "- [rule-counter-1] Detail View Close Button: Click top-right close icon. [Verified Target: click (1234, 35) in 1280x720 px]",
                "- [rule-counter-2] Dismiss Modal: Press Escape to exit popup. [Verified Key: press_key Escape]",
                "- [rule-counter-3] Fallback Target: Click corner icon. [Verified Target: click (827, 160) px]",
                "Tracked Memory Facts:",
                "- (general) strategy_poison_1: keep clicking broken center button",
                "- (general) scene_note: observed upper-right close affordance",
                "[Meta-Recovery Directive (4/6 steps left, stage=probing, plan=plan-inspect-or-backtrack)]: Click top-right close button. [Verified Target: click (1234, 35) in 1280x720 px] | Blocked option at hub: \"Center\"",
                "[Verified Target: click (1234, 35) in 1280x720 px]",
                "Overlay: [Meta-Recovery Directive (2/6 steps left, stage=probing, plan=plan-key)]: Try key escape.",
                "[Verified Key: press_key Tab]",
                "[Meta-Branch]: Exploring alternate route north",
            ]
        )
        cleaned = strip_meta_recovery_directives(raw_wm, retract_keys={"strategy_poison_1"})

        # Zero leakage of transient MRS directive lines or their wrapped anchor continuations
        self.assertEqual(find_mrs_directive_leaks(cleaned), [])
        self.assertNotIn("[Meta-Recovery Directive", cleaned)
        self.assertNotIn("press_key Tab", cleaned)
        self.assertNotIn("strategy_poison_1", cleaned)

        # Persisted Learned Rules & valid M8.3 anchors are 100% preserved
        self.assertIn("Learned Rules:", cleaned)
        self.assertIn("[Verified Target: click (1234, 35) in 1280x720 px]", cleaned)
        self.assertIn("[Verified Key: press_key Escape]", cleaned)
        self.assertIn("[Verified Target: click (827, 160) px]", cleaned)
        self.assertIn("[Meta-Branch]: Exploring alternate route north", cleaned)

        anchors = count_m83_verified_anchors(cleaned)
        self.assertEqual(anchors["verified_target"], 2)
        self.assertEqual(anchors["verified_key"], 1)
        self.assertEqual(anchors["total"], 3)

    def test_compose_working_memory_preserves_learned_rules_m83_anchors_under_truncation_not_directive(self) -> None:
        filler = "\n".join(f"- (general) filler_note_{i}: " + ("narrative detail " * 8) for i in range(20))
        raw_wm = "\n".join(
            [
                filler,
                "[Meta-Recovery Directive (5/6 steps left, stage=probing, plan=p1)]: Forced overlay [Verified Target: click (999, 99) in 1280x720 px]",
                "Learned Rules:",
                "- [rule-counter-1] Popup Close Icon: Use verified close point. [Verified Target: click (827, 160) in 1280x720 px]",
                "- [rule-counter-2] Cancel Menu: Use verified key. [Verified Key: press_key Escape]",
            ]
        )
        composed = _compose_working_memory_section({"workingMemoryDigest": raw_wm}, max_chars=420)
        self.assertIn("Learned Rules:", composed)
        self.assertIn("[Verified Target: click (827, 160) in 1280x720 px]", composed)
        self.assertIn("[Verified Key: press_key Escape]", composed)
        self.assertNotIn("[Meta-Recovery Directive", composed)
        self.assertNotIn("click (999, 99)", composed)

    def test_m2_6_and_memory_sanitizer_accept_m83_anchors_and_catch_sft_directive_leak(self) -> None:
        notes = [
            {
                "key": "close_icon_rule",
                "scope": "general",
                "lifetime": "episode",
                "fact": "Close modal via top-right icon [Verified Target: click (1234, 35) in 1280x720 px]",
            },
            {
                "key": "dismiss_key_rule",
                "scope": "general",
                "lifetime": "episode",
                "fact": "Dismiss panel with Escape [Verified Key: press_key Escape]",
            },
        ]
        clean_notes, san_stats = sanitize_memory_notes_transient_refs(notes)
        self.assertEqual(len(clean_notes), 2)
        self.assertEqual(san_stats["kept_clean"], 2)
        self.assertEqual(san_stats["dropped_unrewritable"], 0)

        sys_prompt, allowed_caps = build_atomic_system_prompt_v32(
            surface_mode="mixed",
            available_keys=["Escape", "Enter"],
            goal="Close detail view and continue.",
        )
        user_with_rules = (
            "<image>\n\nGoal: Close detail view and continue.\n\n"
            "Step 12 | mode=mixed | hash=h12 | viewport=1280x720 | activeDialog=false | hasCanvas=true\n\n"
            "Working Memory:\nLearned Rules:\n"
            "- [rule-counter-1] Detail Close: Click close icon [Verified Target: click (1234, 35) in 1280x720 px]\n"
            "- [rule-counter-2] Dismiss Key: Press Escape [Verified Key: press_key Escape]\n\n"
            "Interactive Elements (0 enabled, 0 disabled):\n(none)\n\n"
            "Available Hardware Keys: [Escape, Enter]\n\n"
            "Fast Mode: Tier 1 direct decision. Output strict JSON directly without <think>."
        )
        reply = json.dumps(
            {
                "mode": "act",
                "action": {"op": "click", "x": 1234, "y": 35},
                "goalStatus": "in_progress",
                "rationale": "Click the verified close button coordinate.",
                "memoryNotes": clean_notes,
            },
            ensure_ascii=False,
        )
        good_sample = _make_sample(
            system_prompt=sys_prompt,
            user_text=user_with_rules,
            assistant_reply=reply,
            images=["images/frame.png"],
            meta={
                "prompt_format_version": "v3.2",
                "diagnostic_policy": "advisory_progress",
                "subkind": "detoxed_recovery_sft",
                "coord_space": "pixel",
                "viewport": [1280, 720],
                "allowed_capabilities": allowed_caps,
            },
        )
        chk_good = audit_atomic_sample_m2_6(good_sample)
        self.assertTrue(chk_good["ok"], chk_good)
        self.assertFalse(chk_good["transient_ref_in_memory"])
        self.assertFalse(chk_good["mrs_directive_leak_in_sft"])

        # Leaked [Meta-Recovery Directive] inside detoxed_recovery_sft MUST be caught by M2-6
        leaked_sample = json.loads(json.dumps(good_sample))
        leaked_sample["messages"][1]["content"] += "\n[Meta-Recovery Directive (3/6 steps left)]: Click (1234, 35)."
        chk_leak = audit_atomic_sample_m2_6(leaked_sample)
        self.assertFalse(chk_leak["ok"])
        self.assertTrue(chk_leak["mrs_directive_leak_in_sft"])

    def test_harvest_and_audit_v32_live_runs_end_to_end_preserves_m83_anchors_and_strips_directives(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_dir = tmp_p / "run-m83-synth"
            sc_dir = run_dir / "match-01"
            screens = sc_dir / "screens"
            screens.mkdir(parents=True, exist_ok=True)

            # Build a clean 12-step synthetic recovery trajectory with M8.3 anchors in Learned Rules + active MRS directive
            turns = []
            for s in range(1, 13):
                img_path = screens / f"s{s:03d}.png"
                _make_png(img_path, ((s * 23) % 255, (s * 41) % 255, (s * 59) % 255))
                if s <= 3:
                    op_act = {"op": "click", "x": 640, "y": 360}
                    vis_txt = "Detail modal stuck open"
                    score = 0
                    wm = "Tracked Memory Facts:\n- (general) stuck_belief: click center"
                    mr = {"mode": "active", "timelineEpoch": 0}
                elif s == 4:
                    op_act = {"op": "click", "x": 1234, "y": 35}
                    vis_txt = "Detail modal stuck open"
                    score = 0
                    wm = (
                        "Learned Rules:\n"
                        "- [rule-counter-1] Close Detail Modal: Click top-right close button. "
                        "[Verified Target: click (1234, 35) in 1280x720 px]\n"
                        "- [rule-counter-2] Backup Cancel: Press Escape. [Verified Key: press_key Escape]\n"
                        "[Meta-Recovery Directive (6/6 steps left, stage=probing, plan=plan-inspect-or-backtrack)]: "
                        "Click close button. [Verified Target: click (1234, 35) in 1280x720 px]"
                    )
                    mr = {
                        "mode": "active",
                        "timelineEpoch": 0,
                        "activeEventIdAtDecision": "evt-m83-1",
                        "actionSource": "strategist",
                        "intervention": "overlay",
                        "consumedVerdict": {
                            "requestId": "req-m83-1",
                            "classification": "affordance_misgrounding",
                            "confidence": 0.95,
                            "retractedMemoryKeys": ["stuck_belief"],
                        },
                        "activeOverlay": {
                            "overlayId": "rov-s4-e0",
                            "stage": "probing",
                            "planId": "plan-inspect-or-backtrack",
                        },
                    }
                else:
                    op_act = {"op": "press_key", "key": "Enter"}
                    vis_txt = f"New hallway scene progress step {s} with distinct narrative line {s * 17}"
                    score = s - 3
                    wm = (
                        "Learned Rules:\n"
                        "- [rule-counter-1] Close Detail Modal: Click top-right close button. "
                        "[Verified Target: click (1234, 35) in 1280x720 px]"
                    )
                    mr = {"mode": "active", "timelineEpoch": 0}

                reply_obj = {
                    "mode": "act",
                    "action": op_act,
                    "goalStatus": "in_progress",
                    "rationale": f"Step {s} action.",
                    "memoryNotes": [],
                }
                turns.append(
                    {
                        "schemaVersion": "atomic_raw_turn.v1",
                        "sessionId": "sess-m83-1",
                        "timelineEpoch": 0,
                        "gameId": "generic_mixed_adventure",
                        "promptFormatVersion": "v3.2",
                        "stepIndex": s,
                        "dispatched": True,
                        "receiptClosed": True,
                        "beforeScreenshotPath": f"screens/s{s:03d}.png",
                        "workingMemoryDigest": wm,
                        "effectiveGoal": "Exit modal and advance chapter.",
                        "observationBefore": {
                            "surfaceMode": "mixed",
                            "viewport": {"width": 1280, "height": 720},
                            "surfaceHash": f"hash-{s if s >= 4 else 1}",
                            "hasCanvas": True,
                            "availableKeys": ["Enter", "Escape"],
                            "elements": [],
                            "visibleTextBlocks": [{"region": "main", "text": vis_txt}],
                            "diffFromPrevious": {"changed": s >= 4, "pixelDiffRatio": 0.25 if s >= 4 else 0.0},
                        },
                        "observationAfter": {
                            "surfaceMode": "mixed",
                            "viewport": {"width": 1280, "height": 720},
                            "surfaceHash": f"hash-{s + 1 if s >= 4 else 1}",
                            "hasCanvas": True,
                            "visibleTextBlocks": [{"region": "main", "text": f"After step {s}"}],
                        },
                        "evalBefore": {"score": max(0, score - 1)},
                        "evalAfter": {"score": score},
                        "uiChanged": s >= 4,
                        "canonicalProgress": s >= 4,
                        "chosenPayload": {"mode": "act", "action": op_act},
                        "chosenRationale": f"Step {s} action.",
                        "memoryNotesWritten": [],
                        "metaReflection": mr,
                        "llmAttempts": [
                            {
                                "attemptIndex": 1,
                                "phase": "accepted_act",
                                "enableThinking": False,
                                "rawOutput": json.dumps(reply_obj, ensure_ascii=False),
                                "parsedDecision": reply_obj,
                            }
                        ],
                    }
                )

            (sc_dir / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n",
                encoding="utf-8",
            )
            ev_line = {
                "eventId": "evt-m83-1",
                "sessionId": "sess-m83-1",
                "timelineEpoch": 0,
                "mode": "active",
                "appliedStep": 4,
                "cooledActionSignature": "click:xy(640,360)",
                "retractedMemoryKeys": ["stuck_belief"],
                "classification": "affordance_misgrounding",
                "counterRuleSummary": "Click top-right close button. [Verified Target: click (1234, 35) in 1280x720 px]",
            }
            (sc_dir / "meta-recovery-events.jsonl").write_text(
                json.dumps(ev_line, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            out_dir = tmp_p / "harvest_out"
            report = harvest_and_audit_v32_live_runs(
                [run_dir, tmp_p / "nonexistent-run"],
                out_dir,
                offline_fallback=False,
            )
            self.assertEqual(report["run_count_requested"], 2)
            self.assertEqual(report["run_count_found"], 1)
            self.assertEqual(report["totals"]["detoxed_recovery_sft"], 1)
            self.assertEqual(report["totals"]["m2_6_pass_rate"], 1.0)
            self.assertEqual(report["totals"]["mrs_directive_leaks_sft"], 0)
            self.assertGreaterEqual(report["totals"]["m83_anchors_preserved_sft"], 2)
            self.assertIn("generic_mixed_adventure", report["by_game"])
            self.assertEqual(report["skip_reasons"].get("missing_run_dir"), 1)

            detox_rows = [
                json.loads(ln)
                for ln in (out_dir / "detoxed_recovery_sft.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(detox_rows), 1)
            usr_prompt = detox_rows[0]["messages"][1]["content"]
            self.assertNotIn("[Meta-Recovery Directive", usr_prompt)
            self.assertIn("[Verified Target: click (1234, 35) in 1280x720 px]", usr_prompt)
            self.assertIn("[Verified Key: press_key Escape]", usr_prompt)
            self.assertTrue((out_dir / "live_harvest_audit_report.json").is_file())


if __name__ == "__main__":
    unittest.main()
