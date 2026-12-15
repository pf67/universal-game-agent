"""Adversarial regression tests for ALL 12 Astra (gpt-6.3-astra max) V4.6 Flywheel Audit Findings.

Covers:
- P0-1: Causal scratchpad isolation (missing intermediate receipt, attempt-owned receipt priority,
        no future-attempt advisory/goal leakage).
- P0-2: Multiline unindented `[Meta-Recovery Directive]` stripping across explicit persisted-section
        boundaries + strip-before-compress + universal MRS leakage gate across ALL SFT & ALL DPO.
- P0-3: Single-scenario / single-session / active-worldline (`timelineEpoch`) isolation + retraction
        purging + last-write-wins fact updates in `narrative_memory_qa`.
- P0-4: Global normalized answer/alias masking (including repeated tokens & entity descriptions) +
        hard post-generation stem leakage gate + cross-turn partial-number / early-stem spoofing block.
- P1-1: Zero post-hoc `<think>` / query contamination in synthetic retrieval turns + skip tool-dependent
        turns + block Path 1 -> Path 2 fallthrough.
- P1-2: DPO `<think>` format parity + zero giveaway self-incriminating phrasing + visible-only disabled
        negatives + `audit_atomic_sample_m2_6` rejected-response parity validation.
- P1-3: Block whole-episode outcome-gate exemption on failing episodes + block missing `episode_outcome`
        defaulting to `"win"` on dataset rows.
- P1-4: Strict fair A/B ablation (Arm B strictly last-N chronological visible screen text only;
        Arm A strictly superset of Arm B + active-worldline memory under unified 16000-char budget).
- P1-5: Anti-spoofing deterministic grader (step-metadata stripping, negated-clause stripping,
        exact numeric boundary matching, context-anchored body-only offline retention).
- P2-1: Atomic whole-entry rule budgeting in `_compose_working_memory_section` (never splits anchors)
        + per-sample persisted M8.3 anchor multiset diff (`m83_anchor_audit`).
- P2-2: Strict conjunction `enabled_candidates >= min_enabled_candidates_for_tactical AND has_tactical_signal`.
- P2-3: Cross-process `PYTHONHASHSEED`-invariant determinism for `generate_narrative_qa_suite`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from flywheel.eval.narrative_memory_qa import (
    DEFAULT_MEMORY_CONTEXT_MAX_CHARS,
    EntityRecord,
    NarrativeCorpus,
    NarrativeQAQuestion,
    _build_item_evidence_candidates,
    _build_speaker_candidates,
    _question_leaks_answer,
    build_ab_evaluation_contexts,
    build_full_memory_context,
    evaluate_memory_retention_offline,
    generate_narrative_qa_suite,
    load_run_narrative_corpus,
    score_qa_answer,
)
from flywheel.exporter.atomic_sft_packer import (
    _advance_causal_scratchpad,
    _attempts_up_to,
    _compose_working_memory_section,
    _extract_progress_advisory,
    _extract_raw_turn_goal,
    _scratchpad_line_matches_call_id,
    _sort_attempts_monotonic,
    advance_causal_scratchpad_strict,
    audit_atomic_sample_m2_6,
    build_atomic_system_prompt_v32,
    evaluate_episode_outcome_gate,
    is_verified_goal_completion,
    strip_mrs_overlay_blocks,
)
from flywheel.exporter.meta_recovery_pipeline import (
    harvest_and_audit_v32_live_runs,
    strip_meta_recovery_directives,
)
from flywheel.exporter.strategic_depth_augmenter import (
    StrategicDepthConfig,
    _receipt_has_verified_hits,
    _turn_has_verified_immediate_progress,
    build_strategic_depth_staging_bundle,
    format_realistic_rejected_think,
    format_structured_deep_think,
    mine_narrative_retrieval_samples,
    mine_tactical_depth_samples,
)


def _make_png(path: Path, color: tuple[int, int, int] = (40, 80, 120), size: tuple[int, int] = (640, 360)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


class TestAstraV46FlywheelAuditFixes(unittest.TestCase):
    """One dedicated adversarial test per finding in Astra 6.3 Max's audit."""

    # ------------------------------------------------------------------
    # P0-1: Causal scratchpad & attempt-boundary isolation
    # ------------------------------------------------------------------
    def test_p0_1_causal_scratchpad_no_future_receipt_steal_and_no_future_advisory(self) -> None:
        # Case A: Two consecutive `memory.search_narrative` attempts A & B where turn_scratchpad only kept B's receipt.
        # Attempt A MUST NOT steal B's receipt (returns attributed_ok=False, empty receipts)!
        att_a = {
            "attemptIndex": 1,
            "phase": "tool_call",
            "toolCapability": "memory.search_narrative",
            "parsedDecision": {
                "mode": "tool_call",
                "capability": "memory.search_narrative",
                "input": {"query": "red envelope"},
            },
        }
        att_b = {
            "attemptIndex": 2,
            "phase": "tool_call",
            "toolCapability": "memory.search_narrative",
            "parsedDecision": {
                "mode": "tool_call",
                "capability": "memory.search_narrative",
                "input": {"query": "clock tower"},
            },
        }
        only_b_scratchpad = ['Tool [memory.search_narrative] (query="clock tower") => [s14] Clock tower stopped at 16:57']

        sp_a, rec_a, cur_a, ok_a = advance_causal_scratchpad_strict(
            attempt=att_a,
            phase="tool_call",
            turn_scratchpad=only_b_scratchpad,
            sp_cursor=0,
            remaining_same_cap_calls=2,
        )
        self.assertFalse(ok_a)
        self.assertEqual(sp_a, [])
        self.assertEqual(rec_a, [])
        self.assertEqual(cur_a, 0)

        # Case B: Attempt A carries its own attempt-owned `toolOutputSummary` -> takes priority cleanly!
        att_a_own = {
            **att_a,
            "toolOutputSummary": 'Tool [memory.search_narrative] (query="red envelope") => [s8] Red envelope found in vault',
        }
        sp_a2, rec_a2, cur_a2, ok_a2 = advance_causal_scratchpad_strict(
            attempt=att_a_own,
            phase="tool_call",
            turn_scratchpad=only_b_scratchpad,
            sp_cursor=0,
            remaining_same_cap_calls=2,
        )
        self.assertTrue(ok_a2)
        self.assertEqual(cur_a2, 0)  # Did NOT prematurely consume B's cursor entry!
        self.assertIn("Red envelope", rec_a2[0])
        self.assertNotIn("Clock tower", rec_a2[0])

        # Now Attempt B consumes its own cursor entry cleanly
        sp_b, rec_b, cur_b, ok_b = advance_causal_scratchpad_strict(
            attempt=att_b,
            phase="tool_call",
            turn_scratchpad=only_b_scratchpad,
            sp_cursor=cur_a2,
            remaining_same_cap_calls=1,
        )
        self.assertTrue(ok_b)
        self.assertEqual(cur_b, 1)
        self.assertIn("Clock tower", rec_b[0])

        # Case C: `_extract_progress_advisory` & `_extract_raw_turn_goal` for attempt 1 MUST NOT leak attempt 2!
        turn = {
            "effectiveGoal": "Base Goal",
            "llmAttempts": [
                {
                    "attemptIndex": 1,
                    "systemPrompt": "Goal: Early Goal\nRules...",
                    "userPrompt": "<image>\nStep 3 | mode=dom\nNo advisory yet.",
                },
                {
                    "attemptIndex": 2,
                    "systemPrompt": "Goal: Future Attempt 2 Goal\nRules...",
                    "userPrompt": "<image>\nStep 3 | mode=dom\n\n[Progress Advisory]\nAttempt 2 discovered secret hint.\n\nElements:",
                },
            ],
        }
        adv_1 = _extract_progress_advisory(turn, attempt=turn["llmAttempts"][0])
        adv_2 = _extract_progress_advisory(turn, attempt=turn["llmAttempts"][1])
        self.assertEqual(adv_1, "")
        self.assertIn("Attempt 2 discovered secret hint", adv_2)

        goal_1 = _extract_raw_turn_goal(
            {"llmAttempts": turn["llmAttempts"]},
            attempt=turn["llmAttempts"][0],
        )
        self.assertEqual(goal_1, "Early Goal")

    # ------------------------------------------------------------------
    # P0-2: Multiline MRS stripping + strip-before-compress + universal gate
    # ------------------------------------------------------------------
    def test_p0_2_multiline_mrs_stripping_and_universal_audit_gate(self) -> None:
        # Exact Astra counterexample: unindented multiline MRS body + temporary anchor + persisted Learned Rules!
        raw_wm = (
            "[Meta-Recovery Directive]\n"
            "请直接选择第二个选项\n"
            "[Verified Key: press_key B]\n"
            "Learned Rules:\n"
            "- 正常持久化规则 [Verified Key: press_key A]\n"
        )
        cleaned = strip_mrs_overlay_blocks(raw_wm)
        self.assertNotIn("[Meta-Recovery Directive]", cleaned)
        self.assertNotIn("请直接选择第二个选项", cleaned)
        self.assertNotIn("press_key B", cleaned)
        self.assertIn("Learned Rules:", cleaned)
        self.assertIn("正常持久化规则 [Verified Key: press_key A]", cleaned)
        self.assertEqual(strip_meta_recovery_directives(raw_wm), cleaned)

        # Even under tight `max_chars` compression in `_compose_working_memory_section`, MRS MUST be stripped FIRST!
        padded_wm = (
            "Noise line " + ("x" * 300) + "\n"
            + raw_wm
        )
        composed = _compose_working_memory_section(
            {"workingMemoryDigest": padded_wm},
            max_chars=120,
            strip_mrs_directives=True,
        )
        self.assertNotIn("[Meta-Recovery Directive]", composed)
        self.assertNotIn("press_key B", composed)
        self.assertIn("press_key A", composed)

        # Universal MRS leakage gate in `audit_atomic_sample_m2_6`: rejects plain SFT AND DPO!
        sys_p, _ = build_atomic_system_prompt_v32(surface_mode="dom", goal="Test goal")
        leaked_user = (
            "<image>\n\nGoal: Test goal\n\nStep 4 | mode=dom | hash=h1 | activeDialog=false\n\n"
            "Working Memory:\n[Meta-Recovery Directive]\n请直接点 e2\n\nInteractive Elements (1 enabled):\n- [e1] button \"Next\""
        )
        valid_chosen = (
            "<think>1) Visual/Diff: Next button visible.\n2) Check: Proceed.\n3) Decision: click e1.</think>\n"
            '{"mode":"act","action":{"op":"click","ref":"e1"},"goalStatus":"in_progress","rationale":"Click Next.","memoryNotes":[]}'
        )
        sft_sample = {
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": leaked_user},
                {"role": "assistant", "content": valid_chosen},
            ],
            "images": ["images/a.png"],
            "sash_meta": {"prompt_format_version": "v3.2", "diagnostic_policy": "advisory_progress", "surface": "dom"},
        }
        chk_sft = audit_atomic_sample_m2_6(sft_sample)
        self.assertFalse(chk_sft["ok"])
        self.assertTrue(chk_sft.get("mrs_directive_leak"))

        dpo_sample = {
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": leaked_user},
                {"role": "assistant", "content": valid_chosen},
            ],
            "rejected_response": valid_chosen,
            "images": ["images/a.png"],
            "dpo_meta": {"prompt_format_version": "v3.2", "diagnostic_policy": "advisory_progress", "surface": "dom"},
        }
        chk_dpo = audit_atomic_sample_m2_6(dpo_sample)
        self.assertFalse(chk_dpo["ok"])
        self.assertTrue(chk_dpo.get("mrs_directive_leak"))

    # ------------------------------------------------------------------
    # P0-3: Active worldline isolation + retraction purge + last-write-wins
    # ------------------------------------------------------------------
    def test_p0_3_active_worldline_retraction_and_last_write_wins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-worldline"
            sc_dir = run_dir / "sc-main"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turns = [
                # Old rolled-back worldline epoch 0 has a LONGER wrong password `1842` at step 60!
                {
                    "sessionId": "sess-1",
                    "gameId": "mystery_box",
                    "timelineEpoch": 0,
                    "stepIndex": 60,
                    "observationBefore": {
                        "visibleTextBlocks": [{"region": "dialogue", "text": "旧时间线：保险箱密码似乎是 1842（已回滚误判）。"}]
                    },
                    "memoryNotesWritten": [
                        {"scope": "general", "key": "vault_code", "fact": "保险箱密码是超长错误记录 1842 位于废弃分支"}
                    ],
                },
                # Active rolled-back-to worldline epoch 1 writes a SHORTER corrected password `9051` + a retracted toxic fact!
                {
                    "sessionId": "sess-1",
                    "gameId": "mystery_box",
                    "timelineEpoch": 1,
                    "stepIndex": 5,
                    "observationBefore": {
                        "visibleTextBlocks": [{"region": "dialogue", "text": "主线开局：先记下临时线索。"}]
                    },
                    "memoryNotesWritten": [
                        {"scope": "general", "key": "vault_code", "fact": "密码初稿 0000（待核对）"},
                        {"scope": "general", "key": "bad_clue", "fact": "错误推论：凶手在屋顶"},
                    ],
                },
                {
                    "sessionId": "sess-1",
                    "gameId": "mystery_box",
                    "timelineEpoch": 1,
                    "stepIndex": 10,
                    "metaReflection": {"consumedVerdict": {"retractedMemoryKeys": ["bad_clue"]}},
                    "observationBefore": {
                        "visibleTextBlocks": [{"region": "dialogue", "text": "最新核对结果：真正的密码是 9051。"}]
                    },
                    "workingMemoryDigest": (
                        "Tracked Memory Facts:\n"
                        "- (general) vault_code: 9051\n"
                        "- (general) bad_clue: 错误推论：凶手在屋顶"
                    ),
                    "memoryNotesWritten": [
                        {"scope": "general", "key": "vault_code", "fact": "9051"},
                    ],
                },
            ]
            (sc_dir / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n", encoding="utf-8"
            )

            corpus = load_run_narrative_corpus(run_dir)
            self.assertEqual(corpus.active_timeline_epoch, 1)
            facts_map = {f.key: f.text for f in corpus.memory_facts}
            self.assertEqual(facts_map.get("vault_code"), "9051")
            self.assertNotIn("bad_clue", facts_map)

            full_ctx = build_full_memory_context(corpus)
            self.assertIn("9051", full_ctx)
            self.assertNotIn("1842", full_ctx)
            self.assertNotIn("bad_clue", full_ctx)
            self.assertNotIn("凶手在屋顶", full_ctx)

    # ------------------------------------------------------------------
    # P0-4: Global answer/alias masking + stem leakage gate + cross-turn non-triviality
    # ------------------------------------------------------------------
    def test_p0_4_global_answer_masking_and_cross_turn_spoofing_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-mask"
            sc_dir = run_dir / "sc-mask"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turns = [
                {
                    "sessionId": "sess-m",
                    "gameId": "detective_generic",
                    "timelineEpoch": 0,
                    "stepIndex": 2,
                    "observationBefore": {
                        "visibleTextBlocks": [
                            {"region": "dialogue", "text": "列车记录写着 16:57 到站，站台广播再次确认 16:57 到站。"}
                        ]
                    },
                    "workingMemoryDigest": (
                        "[Entity Table]\n"
                        "- item-silver-key (item): name=银钥匙, description=银钥匙带有红色挂绳并且刻着房间号\n"
                        "- char-guard (character): name=王保安, role=门卫\n"
                        "Tracked Memory Facts:\n"
                        "- (general) arrival_early: 王保安声称自己在 16:57 到站，站台广播再次确认 16:57 到站。"
                    ),
                    "memoryNotesWritten": [],
                },
                {
                    "sessionId": "sess-m",
                    "gameId": "detective_generic",
                    "timelineEpoch": 0,
                    "stepIndex": 45,
                    "observationBefore": {
                        "visibleTextBlocks": [
                            {"region": "dialogue", "text": "核查后发现 16:57 的签到其实由同事代签，并非本人到场。"}
                        ]
                    },
                    "workingMemoryDigest": (
                        "[Entity Table]\n"
                        "- item-silver-key (item): name=银钥匙, description=银钥匙带有红色挂绳并且刻着房间号\n"
                        "- char-guard (character): name=王保安, role=门卫\n"
                        "Tracked Memory Facts:\n"
                        "- (general) arrival_early: 王保安声称自己在 16:57 到站，站台广播再次确认 16:57 到站。\n"
                        "- (general) arrival_late: 矛盾核查推翻了王保安的证词：16:57 的签到其实由同事代签，王保安并非本人到场。"
                    ),
                    "memoryNotesWritten": [],
                },
            ]
            (sc_dir / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n", encoding="utf-8"
            )

            corpus = load_run_narrative_corpus(run_dir)
            suite = generate_narrative_qa_suite(corpus, max_per_category=5, seed=42)
            # Zero stem leakage across ALL generated questions (including repeated tokens & entity descriptions!)
            for q in suite["questions"]:
                q_low = q["question"].lower()
                for ans in q["expected_answers"]:
                    self.assertNotIn(ans.lower(), q_low, f"Answer {ans!r} leaked in stem: {q['question']!r}")

            # Cross-turn synthesis questions MUST NOT accept bare early number ("16:57") or copying early stem!
            cross_qs = [q for q in suite["questions"] if q["category"] == "cross_turn_contradiction_or_causality"]
            self.assertGreaterEqual(len(cross_qs), 1, f"Expected >=1 cross-turn Q, got: {suite['questions']}")
            for cq in cross_qs:
                sc_bare = score_qa_answer(cq, "16:57")
                self.assertNotEqual(sc_bare["verdict"], "correct", f"Bare 16:57 spoofed cross-turn Q: {cq}")
                sc_copy_early = score_qa_answer(cq, "16:57 到站，站台广播再次确认 16:57 到站。")
                self.assertNotEqual(sc_copy_early["verdict"], "correct", f"Copying early stem spoofed cross-turn Q: {cq}")

    # ------------------------------------------------------------------
    # P1-1: Zero post-hoc `<think>` / query contamination + skip tool-dependent turns
    # ------------------------------------------------------------------
    def test_p1_1_synthetic_retrieval_no_posthoc_leak_and_skips_tool_dependent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_dir = tmp_p / "run-p11"
            sc_dir = run_dir / "sc-p11"
            _make_png(sc_dir / "screens/s01.png", (30, 50, 90))
            _make_png(sc_dir / "screens/s02.png", (60, 80, 120))
            secret_token = "SECRET_POSTHOC_SOLUTION_999"

            # Turn 1: clean single-attempt turn with secret answer inside chosenThought/chosenRationale
            t_clean = {
                "schemaVersion": "atomic_raw_turn.v1",
                "sessionId": "sess-p11",
                "gameId": "vn_generic",
                "promptFormatVersion": "v3.2",
                "stepIndex": 4,
                "dispatched": True,
                "receiptClosed": True,
                "uiChanged": True,
                "beforeScreenshotPath": "screens/s01.png",
                "effectiveGoal": "Identify the contradictory record.",
                "workingMemoryDigest": (
                    "Tracked Memory Facts:\n"
                    "- (general) archive_note: Witness claimed blue cloak at 14:30 near the north gate entrance.\n"
                    "- (general) archive_note_2: Guard log recorded green hat departing at 14:45 from courtyard."
                ),
                "observationBefore": {
                    "surfaceMode": "dom",
                    "viewport": {"width": 1280, "height": 720},
                    "surfaceHash": "h-p11-1",
                    "hasCanvas": False,
                    "elements": [
                        {"ref": "e1", "role": "button", "name": "Present Blue Cloak Photo", "disabled": False, "x": 100, "y": 500},
                        {"ref": "e2", "role": "button", "name": "Present Green Hat Photo", "disabled": False, "x": 300, "y": 500},
                    ],
                    "visibleTextBlocks": [{"region": "dialogue", "text": "Which evidence contradicts the witness testimony about the cloak?"}],
                    "diffFromPrevious": {"changed": True, "pixelDiffRatio": 0.1},
                },
                "chosenPayload": {"mode": "act", "action": {"op": "click", "ref": "e1"}},
                "chosenThought": f"Because {secret_token} is the hidden final answer, pick e1 right now.",
                "chosenRationale": f"Choose e1 due to {secret_token}.",
                "memoryNotesWritten": [],
                "llmAttempts": [],
            }
            # Turn 2: tool-dependent turn (prior `ui.ocr` tool call) MUST be skipped by Path 2!
            t_tool_dep = {
                **t_clean,
                "stepIndex": 5,
                "beforeScreenshotPath": "screens/s02.png",
                "llmAttempts": [
                    {
                        "attemptIndex": 1,
                        "phase": "tool_call",
                        "toolCapability": "ui.ocr",
                        "parsedDecision": {"mode": "tool_call", "capability": "ui.ocr", "input": {"region": [0.1, 0.1, 0.5, 0.5]}},
                    },
                    {
                        "attemptIndex": 2,
                        "phase": "accepted",
                        "parsedDecision": {"mode": "act", "action": {"op": "click", "ref": "e1"}},
                    },
                ],
            }
            (sc_dir / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(t) for t in (t_clean, t_tool_dep)) + "\n", encoding="utf-8"
            )
            (run_dir / "summary.json").write_text(json.dumps({"outcome": "win"}), encoding="utf-8")

            res = mine_narrative_retrieval_samples([run_dir], tmp_p / "out")
            synth_dpo = [x for x in res["dpo_pairs"] if x["dpo_meta"]["dpo_origin"] == "grounded_memory_evidence_choice"]
            self.assertEqual(len(synth_dpo), 1)  # Turn 2 skipped because of prior `ui.ocr` dependency!
            self.assertEqual(res["stats"]["narrative_skipped_tool_dependency"], 1)
            # Pre-tool synthetic reply & rejected reply MUST NOT leak `secret_token` from post-hoc chosenThought/chosenRationale!
            self.assertNotIn(secret_token, synth_dpo[0]["messages"][2]["content"])
            self.assertNotIn(secret_token, synth_dpo[0]["rejected_response"])

    # ------------------------------------------------------------------
    # P1-2: DPO `<think>` parity + zero giveaways + visible-only disabled negatives
    # ------------------------------------------------------------------
    def test_p1_2_dpo_format_parity_no_giveaways_and_visible_disabled_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_dir = tmp_p / "run-p12"
            sc_dir = run_dir / "sc-p12"
            _make_png(sc_dir / "screens/s01.png", (20, 90, 40))

            # Construct 26 enabled elements FIRST + 1 disabled element at index 26 so the disabled element
            # is TRUNCATED outside the rendered visible refs (max 24 elements)!
            elems = [
                {"ref": f"e{i}", "role": "button", "name": f"Action Option {i} (Cost {i % 3 + 1})", "disabled": False, "x": 100 + i * 10, "y": 500}
                for i in range(1, 27)
            ]
            elems.append({"ref": "e99", "role": "button", "name": "Hidden Disabled Ultimate (Cost 9)", "disabled": True, "x": 900, "y": 700})

            turn = {
                "schemaVersion": "atomic_raw_turn.v1",
                "sessionId": "sess-p12",
                "gameId": "generic_tactics",
                "promptFormatVersion": "v3.2",
                "stepIndex": 6,
                "dispatched": True,
                "receiptClosed": True,
                "uiChanged": True,
                "beforeScreenshotPath": "screens/s01.png",
                "effectiveGoal": "Score 10 points using limited energy.",
                "workingMemoryDigest": "Tracked Memory Facts:\n- (general) plan: Energy is 3/4.",
                "observationBefore": {
                    "surfaceMode": "dom",
                    "viewport": {"width": 1280, "height": 800},
                    "surfaceHash": "h-p12",
                    "hasCanvas": False,
                    "maxElementLinesDisabled": 0,
                    "elements": elems,
                    "visibleTextBlocks": [{"region": "hud", "text": "Energy: 3/4 | Score: 6 vs 5"}],
                    "diffFromPrevious": {"changed": True, "pixelDiffRatio": 0.12},
                },
                "chosenPayload": {"mode": "act", "action": {"op": "click", "ref": "e2"}},
                "chosenThought": "Energy is 3/4. Action Option 2 costs 2 and improves board score from 6 to 8.",
                "chosenRationale": "Play Action Option 2 for +2 score.",
                "memoryNotesWritten": [],
                "llmAttempts": [],
            }
            (sc_dir / "sft_raw_turns.jsonl").write_text(json.dumps(turn) + "\n", encoding="utf-8")
            (run_dir / "summary.json").write_text(json.dumps({"outcome": "win"}), encoding="utf-8")

            res = mine_tactical_depth_samples(live_run_dirs=[run_dir], out_dir=tmp_p / "out")
            self.assertEqual(len(res["dpo_pairs"]), 1)
            dpo_row = res["dpo_pairs"][0]
            rej_raw = dpo_row["rejected_response"]
            self.assertTrue(rej_raw.startswith("<think>") and "</think>" in rej_raw)
            for banned in ("blindly", "guessing", "without checking", "without verifying", "unaffordable", "盲猜", "盲目"):
                self.assertNotIn(banned, rej_raw.lower())
            rej_obj = json.loads(rej_raw.split("</think>", 1)[1].strip())
            # MUST NOT pick hidden truncated disabled ref `e99` (excluded by `maxElementLinesDisabled=0`)!
            self.assertNotIn("e99", dpo_row["dpo_meta"]["visible_refs"])
            self.assertNotEqual(rej_obj["action"].get("ref"), "e99")
            if rej_obj["action"].get("ref"):
                self.assertIn(rej_obj["action"].get("ref"), dpo_row["dpo_meta"]["visible_refs"])

            # Audit gate MUST reject bare-JSON rejected_response when `require_think_parity=True`!
            bad_dpo = {
                **dpo_row,
                "rejected_response": json.dumps(rej_obj),
            }
            chk_bad = audit_atomic_sample_m2_6(bad_dpo)
            self.assertFalse(chk_bad["ok"])
            self.assertTrue(chk_bad.get("rejected_protocol_invalid"))

    # ------------------------------------------------------------------
    # P1-3: No whole-episode exemption on losing runs + no blind `"win"` default
    # ------------------------------------------------------------------
    def test_p1_3_losing_episode_blocks_normal_turns_and_unknown_dataset_outcome_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # 1) Failing run with 1 failed empty-hit `search_narrative` turn + 1 normal parser turn
            loss_run = tmp_p / "run-loss-narr"
            sc_dir = loss_run / "sc-loss"
            _make_png(sc_dir / "screens/s01.png", (120, 20, 20))
            _make_png(sc_dir / "screens/s02.png", (120, 40, 40))

            t_empty_search = {
                "schemaVersion": "atomic_raw_turn.v1",
                "sessionId": "sess-loss",
                "gameId": "generic_if",
                "promptFormatVersion": "v3.2",
                "stepIndex": 2,
                "dispatched": True,
                "receiptClosed": True,
                "uiChanged": False,
                "beforeScreenshotPath": "screens/s01.png",
                "effectiveGoal": "Solve room puzzle.",
                "workingMemoryDigest": "(empty)",
                "observationBefore": {
                    "surfaceMode": "dom",
                    "viewport": {"width": 1280, "height": 720},
                    "surfaceHash": "h-l1",
                    "hasCanvas": False,
                    "elements": [{"ref": "e1", "role": "button", "name": "Look Around", "disabled": False, "x": 100, "y": 400}],
                    "visibleTextBlocks": [{"region": "main", "text": "Dark room."}],
                    "diffFromPrevious": {"changed": False, "pixelDiffRatio": 0.0},
                },
                "chosenPayload": {"mode": "act", "action": {"op": "click", "ref": "e1"}},
                "chosenRationale": "Look around after empty search.",
                "turnScratchpad": ['Tool [memory.search_narrative] (query="door") => 0 hits found'],
                "llmAttempts": [
                    {
                        "attemptIndex": 1,
                        "phase": "tool_call",
                        "toolCapability": "memory.search_narrative",
                        "parsedDecision": {"mode": "tool_call", "capability": "memory.search_narrative", "input": {"query": "door"}},
                    },
                    {
                        "attemptIndex": 2,
                        "phase": "accepted",
                        "parsedDecision": {"mode": "act", "action": {"op": "click", "ref": "e1"}},
                    },
                ],
            }
            t_parser = {
                "schemaVersion": "atomic_raw_turn.v1",
                "sessionId": "sess-loss",
                "gameId": "generic_if",
                "promptFormatVersion": "v3.2",
                "stepIndex": 3,
                "dispatched": True,
                "receiptClosed": True,
                "uiChanged": True,
                "beforeScreenshotPath": "screens/s02.png",
                "effectiveGoal": "Solve room puzzle.",
                "workingMemoryDigest": "(empty)",
                "observationBefore": {
                    "surfaceMode": "dom",
                    "viewport": {"width": 1280, "height": 720},
                    "surfaceHash": "h-l2",
                    "hasCanvas": False,
                    "elements": [{"ref": "e1", "role": "textbox", "name": "Command", "disabled": False, "x": 100, "y": 500}],
                    "visibleTextBlocks": [{"region": "main", "text": "A bronze key lies on the table."}],
                    "diffFromPrevious": {"changed": True, "pixelDiffRatio": 0.1},
                },
                "chosenPayload": {"mode": "act", "action": {"op": "type", "ref": "e1", "text": "take bronze key", "submit": True}},
                "chosenRationale": "Take the bronze key.",
                "llmAttempts": [],
            }
            (sc_dir / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(t) for t in (t_empty_search, t_parser)) + "\n", encoding="utf-8"
            )
            (loss_run / "summary.json").write_text(json.dumps({"outcome": "loss"}), encoding="utf-8")

            res_n = mine_narrative_retrieval_samples([loss_run], tmp_p / "out_n")
            self.assertEqual(len(res_n["sft_samples"]), 0)
            self.assertGreaterEqual(res_n["stats"]["narrative_skipped_outcome_gate"], 1)

            # 2) Source B dataset row missing `episode_outcome` (and not `human_verified`) MUST be blocked!
            ds_root = tmp_p / "ds_unk"
            _make_png(ds_root / "images/u1.jpg", (50, 90, 120), size=(960, 540))
            sys_p, _ = build_atomic_system_prompt_v32(surface_mode="mixed", goal="Hold lane.")
            unk_row = {
                "messages": [
                    {"role": "system", "content": sys_p},
                    {
                        "role": "user",
                        "content": "<image>\n\nGoal: Hold lane.\n\nStep 5 | mode=mixed | hash=h1 | viewport=960x540 | activeDialog=false | hasCanvas=true\n\nVisible Text Regions:\nDP 20 | Enemies 2/8",
                    },
                    {
                        "role": "assistant",
                        "content": (
                            "<think>DP is 20 so deploy unit to center lane.</think>\n"
                            '{"mode":"act","action":{"op":"drag","fromX":400,"fromY":480,"toX":450,"toY":320},"goalStatus":"in_progress","rationale":"Deploy unit.","memoryNotes":[]}'
                        ),
                    },
                ],
                "images": ["images/u1.jpg"],
                "sash_meta": {
                    "source": "walkthrough_video_v2",
                    "prompt_format_version": "v3.2",
                    "diagnostic_policy": "advisory_progress",
                    "surface": "mixed",
                    "coord_space": "pixel",
                    "image_size": [960, 540],
                    "has_ocr": True,
                    "game_id": "generic_td",
                    "run_id": "wt_unk",
                    # NOTE: NO `episode_outcome` and NO `human_verified`!
                },
            }
            ds_p = ds_root / "train.jsonl"
            ds_p.write_text(json.dumps(unk_row) + "\n", encoding="utf-8")
            res_t = mine_tactical_depth_samples(
                dataset_jsonl_paths=[ds_p],
                dataset_image_roots=[ds_root],
                out_dir=tmp_p / "out_t",
            )
            self.assertEqual(len(res_t["sft_samples"]), 0)
            self.assertEqual(res_t["stats"]["tactical_skipped_unknown_outcome"], 1)

    # ------------------------------------------------------------------
    # P1-4: Strict fair A/B ablation (Arm B = tail visible screen ONLY; Arm A superset under unified budget)
    # ------------------------------------------------------------------
    def test_p1_4_strict_fair_ab_window_no_backfill_and_unified_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-ab"
            sc_dir = run_dir / "sc-ab"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turns = [
                {
                    "sessionId": "sess-ab",
                    "gameId": "generic_rpg",
                    "timelineEpoch": 0,
                    "stepIndex": 1,
                    "observationBefore": {
                        "visibleTextBlocks": [{"region": "dialogue", "text": "EARLY_SECRET_ARCHIVE_LINE: The code is 7741."}]
                    },
                    "memoryNotesWritten": [{"scope": "general", "key": "secret_code", "fact": "The code is 7741."}],
                    "chosenThought": "I must remember 7741.",
                }
            ]
            # Append 12 silent turns (empty visibleTextBlocks) with thoughts mentioning 7741
            for s in range(2, 14):
                turns.append(
                    {
                        "sessionId": "sess-ab",
                        "gameId": "generic_rpg",
                        "timelineEpoch": 0,
                        "stepIndex": s,
                        "observationBefore": {"visibleTextBlocks": []},
                        "workingMemoryDigest": "Tracked Memory Facts:\n- (general) secret_code: The code is 7741.",
                        "chosenThought": f"Step {s} walking silently while remembering 7741.",
                    }
                )
            (sc_dir / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(t) for t in turns) + "\n", encoding="utf-8"
            )

            corpus = load_run_narrative_corpus(run_dir, short_term_tail_steps=10)
            # Arm B MUST be strictly empty (last 10 turns had NO visible screen text — NEVER backfill from step 1 or thought!)
            self.assertEqual(corpus.short_term_window_text, "")
            # Arm A carries active-worldline persisted memory under unified `DEFAULT_MEMORY_CONTEXT_MAX_CHARS`
            arm_a_ctx = build_full_memory_context(corpus, max_chars=DEFAULT_MEMORY_CONTEXT_MAX_CHARS)
            self.assertIn("7741", arm_a_ctx)
            self.assertLessEqual(len(arm_a_ctx), DEFAULT_MEMORY_CONTEXT_MAX_CHARS)

    # ------------------------------------------------------------------
    # P1-5: Anti-spoofing deterministic grader & context-anchored offline retention
    # ------------------------------------------------------------------
    def test_p1_5_anti_spoofing_grader_and_offline_retention(self) -> None:
        q42 = {
            "category": "numeric_temporal_place_detail",
            "expected_answers": ["42"],
            "question": "请问房间编号是多少？",
        }
        # Exact numeric boundary: 42 MUST NOT match `142` or `step 42` or `[s42]`!
        self.assertEqual(score_qa_answer(q42, "142")["verdict"], "incorrect")
        self.assertEqual(score_qa_answer(q42, "step 42")["verdict"], "incorrect")
        self.assertEqual(score_qa_answer(q42, "[s42]")["verdict"], "incorrect")
        self.assertEqual(score_qa_answer(q42, "答案是 42。")["verdict"], "correct")

        # Negated entity stripping: `不是张三，是李四` MUST NOT credit `张三`!
        q_zh = {"category": "speaker_quote_attribution", "expected_answers": ["张三"], "question": "是谁说的？"}
        neg_zh = score_qa_answer(q_zh, "不是张三，是李四。")
        self.assertEqual(neg_zh["verdict"], "incorrect")
        q_en = {"category": "speaker_quote_attribution", "expected_answers": ["Alice"], "question": "Who said that?"}
        neg_en = score_qa_answer(q_en, "It was not Alice, it was Bob.")
        self.assertEqual(neg_en["verdict"], "incorrect")

        # Offline retention: `[s42] unrelated scene` MUST NOT pass expected `42`!
        q = NarrativeQAQuestion(
            question_id="q-test-42",
            category="numeric_temporal_place_detail",
            time_span_bucket="early",
            source_step=5,
            question="请问记录中的房间编号是多少？",
            expected_answers=["42"],
            required_numeric_tokens=["42"],
            evidence_anchor={"step_index": 5, "quote": "房间编号是 42。"},
        )
        ret = evaluate_memory_retention_offline(
            {"questions": [q.to_dict()]},
            full_memory_text="[s42] unrelated scene with zero matching digits",
            short_term_text="step 42 happened here",
        )
        self.assertEqual(ret["persisted_memory_retention"]["correct"], 0)
        self.assertEqual(ret["short_term_tail_retention"]["correct"], 0)

    # ------------------------------------------------------------------
    # P2-1: Atomic whole-entry rule budgeting + per-sample M8.3 anchor multiset diff
    # ------------------------------------------------------------------
    def test_p2_1_atomic_whole_rule_budgeting_and_m83_multiset_diff(self) -> None:
        anchor_1 = "[Verified Target: click (1234, 35) in 1280x720 px]"
        anchor_2 = "[Verified Key: press_key ArrowRight]"
        wm = (
            "Background summary " + ("a" * 200) + "\n"
            "Learned Rules:\n"
            f"- Rule 1 open menu {anchor_1}\n"
            f"- Rule 2 move east {anchor_2}\n"
        )
        # Tight budget that fits Rule 1 + header OR both rules, but MUST NEVER cut inside `[Verified Target: ...]`!
        out = _compose_working_memory_section({"workingMemoryDigest": wm}, max_chars=90)
        self.assertLessEqual(len(out), 90)
        # Check every `[Verified` occurrence in output has a matching closing `]` and is a complete original anchor!
        self.assertEqual(out.count("[Verified"), out.count("]"))
        if "[Verified Target:" in out:
            self.assertIn(anchor_1, out)
        if "[Verified Key:" in out:
            self.assertIn(anchor_2, out)

        # Verify `harvest_and_audit_v32_live_runs` emits exact per-sample `m83_anchor_audit` multiset counters!
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_dir = tmp_p / "run-m83"
            sc_dir = run_dir / "sc-m83"
            wm_with_mrs = (
                "[Meta-Recovery Directive]\n"
                "Try temporary shortcut right now\n"
                "[Verified Key: press_key X]\n"
                "Learned Rules:\n"
                f"- Persist corridor rule {anchor_2}\n"
            )
            turns_m83 = []
            for s in range(1, 13):
                _make_png(sc_dir / f"screens/s{s:03d}.png", ((s * 20) % 255, 40, 80))
                if s <= 3:
                    op_act = {"op": "press_key", "key": "ArrowLeft"}
                    score = 0
                    mr = {"mode": "active", "timelineEpoch": 0}
                    wm_s = "Tracked Memory Facts:\n- (general) old_guess: go left"
                elif s == 4:
                    op_act = {"op": "press_key", "key": "ArrowRight"}
                    score = 1
                    mr = {
                        "mode": "active",
                        "timelineEpoch": 0,
                        "activeEventIdAtDecision": "evt-p21-1",
                        "actionSource": "strategist",
                        "intervention": "overlay",
                        "consumedVerdict": {
                            "requestId": "req-p21-1",
                            "classification": "affordance_misgrounding",
                            "confidence": 0.95,
                            "retractedMemoryKeys": ["old_guess"],
                        },
                        "activeOverlay": {"overlayId": "ov-p21", "stage": "probing", "planId": "plan-p21"},
                    }
                    wm_s = wm_with_mrs
                else:
                    op_act = {"op": "press_key", "key": "ArrowUp"}
                    score = s - 2
                    mr = {"mode": "active", "timelineEpoch": 0}
                    wm_s = f"Learned Rules:\n- Persist corridor rule {anchor_2}\n"
                turns_m83.append(
                    {
                        "schemaVersion": "atomic_raw_turn.v1",
                        "sessionId": "sess-m83",
                        "timelineEpoch": 0,
                        "gameId": "generic_pixel",
                        "promptFormatVersion": "v3.2",
                        "stepIndex": s,
                        "dispatched": True,
                        "receiptClosed": True,
                        "uiChanged": s >= 4,
                        "canonicalProgress": s >= 4,
                        "beforeScreenshotPath": f"screens/s{s:03d}.png",
                        "effectiveGoal": "Navigate corridor.",
                        "workingMemoryDigest": wm_s,
                        "metaReflection": mr,
                        "observationBefore": {
                            "surfaceMode": "pixel",
                            "viewport": {"width": 640, "height": 360},
                            "surfaceHash": f"h-{s if s >= 4 else 1}",
                            "hasCanvas": True,
                            "availableKeys": ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"],
                            "elements": [],
                            "visibleTextBlocks": [{"region": "main", "text": f"Scene {s if s >= 4 else 1}"}],
                            "diffFromPrevious": {"changed": s >= 4, "pixelDiffRatio": 0.25 if s >= 4 else 0.0},
                        },
                        "observationAfter": {
                            "surfaceMode": "pixel",
                            "viewport": {"width": 640, "height": 360},
                            "surfaceHash": f"h-{s + 1 if s >= 4 else 1}",
                            "hasCanvas": True,
                            "visibleTextBlocks": [{"region": "main", "text": f"After {s}"}],
                        },
                        "evalBefore": {"score": max(0, score - 1)},
                        "evalAfter": {"score": score},
                        "chosenPayload": {"mode": "act", "action": op_act},
                        "chosenRationale": f"Step {s} corridor action.",
                        "memoryNotesWritten": [],
                        "llmAttempts": [],
                    }
                )
            (sc_dir / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(t) for t in turns_m83) + "\n", encoding="utf-8"
            )
            (run_dir / "summary.json").write_text(json.dumps({"outcome": "win"}), encoding="utf-8")
            rep = harvest_and_audit_v32_live_runs([run_dir], tmp_p / "harvest_out")
            audit = rep["totals"]["m83_anchor_audit"]
            self.assertGreaterEqual(audit["expected_total"], 1)
            self.assertEqual(audit["preserved_total"], audit["expected_total"])
            self.assertEqual(audit["lost_total"], 0)
            self.assertEqual(audit["unexpected_added_total"], 0)
            self.assertEqual(rep["totals"]["mrs_directive_leaks_sft"], 0)

    # ------------------------------------------------------------------
    # P2-2: Strict conjunction (`enabled >= min_enabled AND has_tactical_signal`)
    # ------------------------------------------------------------------
    def test_p2_2_tactical_strict_conjunction_requires_min_enabled_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_dir = tmp_p / "run-p22"
            sc_dir = run_dir / "sc-p22"
            _make_png(sc_dir / "screens/s01.png", (40, 100, 60))
            turn = {
                "schemaVersion": "atomic_raw_turn.v1",
                "sessionId": "sess-p22",
                "gameId": "generic_card",
                "promptFormatVersion": "v3.2",
                "stepIndex": 4,
                "dispatched": True,
                "receiptClosed": True,
                "uiChanged": True,
                "beforeScreenshotPath": "screens/s01.png",
                "effectiveGoal": "Win match.",
                "workingMemoryDigest": "(empty)",
                "observationBefore": {
                    "surfaceMode": "dom",
                    "viewport": {"width": 1280, "height": 800},
                    "surfaceHash": "h-p22",
                    "hasCanvas": False,
                    # ONLY 1 enabled non-chrome candidate (< min_enabled_candidates_for_tactical=2),
                    # EVEN THOUGH tactical signals (Cost/Power + disabled card) are present!
                    "elements": [
                        {"ref": "e1", "role": "button", "name": "Heavy Unit (Cost 6, Power 5)", "disabled": True, "x": 100, "y": 700},
                        {"ref": "e2", "role": "button", "name": "Only Legal Play (Cost 1, Power 1)", "disabled": False, "x": 300, "y": 700},
                    ],
                    "visibleTextBlocks": [{"region": "hud", "text": "Energy: 2/4 | Score: 3 vs 3"}],
                    "diffFromPrevious": {"changed": True, "pixelDiffRatio": 0.1},
                },
                "chosenPayload": {"mode": "act", "action": {"op": "click", "ref": "e2"}},
                "chosenRationale": "Only legal play.",
                "llmAttempts": [],
            }
            (sc_dir / "sft_raw_turns.jsonl").write_text(json.dumps(turn) + "\n", encoding="utf-8")
            (run_dir / "summary.json").write_text(json.dumps({"outcome": "win"}), encoding="utf-8")

            res = mine_tactical_depth_samples(
                live_run_dirs=[run_dir],
                out_dir=tmp_p / "out_p22",
                cfg=StrategicDepthConfig(min_enabled_candidates_for_tactical=2),
            )
            self.assertEqual(len(res["sft_samples"]), 0)
            self.assertEqual(res["stats"]["tactical_skipped_few_candidates"], 1)

    # ------------------------------------------------------------------
    # P2-3: Cross-process PYTHONHASHSEED-invariant determinism
    # ------------------------------------------------------------------
    def test_p2_3_cross_process_pythonhashseed_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-det"
            sc_dir = run_dir / "sc-det"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turns = []
            for idx, (sp, num, ent) in enumerate(
                [
                    ("林医生", "16:40", "铜钥匙"),
                    ("陈探长", "17:15", "铁怀表"),
                    ("周秘书", "18:05", "蓝笔记本"),
                    ("苏记者", "19:20", "红印章"),
                ],
                start=1,
            ):
                turns.append(
                    {
                        "sessionId": "sess-det",
                        "gameId": "generic_det",
                        "timelineEpoch": 0,
                        "stepIndex": idx * 10,
                        "observationBefore": {
                            "visibleTextBlocks": [
                                {"region": "dialogue", "text": f"{sp}：「我在 {num} 检查了 {ent}，并确认它完好无损。」"}
                            ]
                        },
                        "workingMemoryDigest": (
                            f"Entities:\n- [item] {ent}: 在走廊抽屉中发现的重要证物\n"
                            f"Tracked Memory Facts:\n- (general) clue_{idx}: {sp}于 {num} 记录了 {ent} 的核查结论。"
                        ),
                    }
                )
            (sc_dir / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n", encoding="utf-8"
            )

            pkg_root = str(Path(__file__).resolve().parents[1])
            script = (
                "import json, sys; "
                "from flywheel.eval.narrative_memory_qa import load_run_narrative_corpus, generate_narrative_qa_suite; "
                "c = load_run_narrative_corpus(sys.argv[1]); "
                "s = generate_narrative_qa_suite(c, max_per_category=4, seed=20261213); "
                "print(json.dumps(s['questions'], ensure_ascii=False, sort_keys=True))"
            )
            outputs: list[str] = []
            for hseed in ("1", "99999"):
                env = {**os.environ, "PYTHONHASHSEED": hseed, "PYTHONPATH": pkg_root}
                proc = subprocess.run(
                    [sys.executable, "-c", script, str(run_dir)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    env=env,
                    check=True,
                )
                outputs.append(proc.stdout.strip())
            self.assertGreater(len(outputs[0]), 20)
            self.assertEqual(outputs[0], outputs[1], "Output differed across PYTHONHASHSEED values!")

    # ------------------------------------------------------------------
    # Astra Final Sign-Off Counterexample Regression Suite (5 P0 + 4 P1 + 1 P2)
    # ------------------------------------------------------------------
    def test_astra_final_p0_1_identical_query_future_receipt_and_missing_attempt_index(self) -> None:
        # Counterexample 1: TWO consecutive IDENTICAL queries where turn_scratchpad only kept the 2nd receipt!
        att1 = {
            "phase": "tool_call",
            "toolCapability": "memory.search_narrative",
            "parsedDecision": {"mode": "tool_call", "capability": "memory.search_narrative", "input": {"query": "clock tower"}},
        }
        att2 = {
            "phase": "tool_call",
            "toolCapability": "memory.search_narrative",
            "parsedDecision": {"mode": "tool_call", "capability": "memory.search_narrative", "input": {"query": "clock tower"}},
        }
        sp_only_second = ['Tool [memory.search_narrative] (query="clock tower") => [s14] Clock tower stopped at 16:57']
        # Compat wrapper `_advance_causal_scratchpad` MUST accept & forward `remaining_same_cap_calls=2`!
        added_sp1, added_rec1, cur1 = _advance_causal_scratchpad(
            attempt=att1,
            phase="tool_call",
            turn_scratchpad=sp_only_second,
            sp_cursor=0,
            remaining_same_cap_calls=2,
        )
        self.assertEqual(added_sp1, [])
        self.assertEqual(added_rec1, [])
        self.assertEqual(cur1, 0)  # Call 1 MUST NOT steal Call 2's receipt!

        # `_attempts_up_to` when ALL attempts lack `attemptIndex` MUST NEVER pull attempt 2 into attempt 1!
        turn_missing_idx = {
            "llmAttempts": [
                {"userPrompt": "Step 1 clean"},
                {"userPrompt": "Step 1\n\n[Progress Advisory]\nFUTURE_LEAK_ATTEMPT_2\n\nElements:"},
            ]
        }
        self.assertEqual(len(_attempts_up_to(turn_missing_idx, None)), 1)
        self.assertEqual(_extract_progress_advisory(turn_missing_idx, None), "")
        self.assertEqual(_extract_progress_advisory(turn_missing_idx, turn_missing_idx["llmAttempts"][0]), "")
        # Shallow copy without index (unknown position) MUST NOT pull later attempts!
        self.assertEqual(_extract_progress_advisory(turn_missing_idx, {"userPrompt": "isolated"}), "")

    def test_astra_final_p0_2_chosen_think_mrs_leak_and_p1_2_bidirectional_think_and_missing_visible_refs(self) -> None:
        sys_p, _ = build_atomic_system_prompt_v32(surface_mode="dom", goal="Test goal")
        clean_user = (
            "<image>\n\nGoal: Test goal\n\nStep 4 | mode=dom | hash=h1 | activeDialog=false\n\n"
            "Working Memory:\n(empty)\n\nInteractive Elements (2 enabled):\n- [e1] button \"Go\"\n- [e2] button \"Stay\""
        )
        # 1) P0-2: MRS directive leaked inside `chosen` `<think>` MUST be caught!
        chosen_with_mrs_think = (
            "<think>[Meta-Recovery Directive] Follow override to click e1.</think>\n"
            '{"mode":"act","action":{"op":"click","ref":"e1"},"goalStatus":"in_progress","rationale":"Click e1.","memoryNotes":[]}'
        )
        sft_mrs_chosen = {
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": clean_user},
                {"role": "assistant", "content": chosen_with_mrs_think},
            ],
            "images": ["images/a.png"],
            "sash_meta": {"prompt_format_version": "v3.2", "diagnostic_policy": "advisory_progress", "surface": "dom", "valid_refs": ["e1", "e2"]},
        }
        chk_chosen_mrs = audit_atomic_sample_m2_6(sft_mrs_chosen)
        self.assertFalse(chk_chosen_mrs["ok"])
        self.assertTrue(chk_chosen_mrs["mrs_directive_leak"])

        # 2) P1-2: Bidirectional `<think>` parity: chosen has NO `<think>`, rejected HAS `<think>` -> MUST REJECT!
        chosen_no_think = '{"mode":"act","action":{"op":"click","ref":"e1"},"goalStatus":"in_progress","rationale":"Click e1.","memoryNotes":[]}'
        rej_with_think = (
            "<think>1) Visual/Diff: Evaluating options e1 and e2 carefully before clicking.\n"
            "2) Check: Compare targets.\n3) Decision: click e2.</think>\n"
            '{"mode":"act","action":{"op":"click","ref":"e2"},"goalStatus":"in_progress","rationale":"Click e2.","memoryNotes":[]}'
        )
        dpo_asym = {
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": clean_user},
                {"role": "assistant", "content": chosen_no_think},
            ],
            "rejected_response": rej_with_think,
            "images": ["images/a.png"],
            "dpo_meta": {
                "stage": "atomic_v4_6_strategic_depth",
                "prompt_format_version": "v3.2",
                "diagnostic_policy": "advisory_progress",
                "surface": "dom",
                "valid_refs": ["e1", "e2"],
                "visible_refs": ["e1", "e2"],
                "require_think_parity": True,
            },
        }
        chk_asym = audit_atomic_sample_m2_6(dpo_asym)
        self.assertFalse(chk_asym["ok"])
        self.assertTrue(chk_asym["rejected_protocol_invalid"])

        # 3) P1-2: `blind_click_disabled` on DOM WITHOUT `visible_refs` MUST REJECT (never relax to None)!
        chosen_with_think = (
            "<think>1) Cost: Check legal target e1.\n2) Board: Confirm e1 is enabled.\n3) Action: click e1.</think>\n"
            '{"mode":"act","action":{"op":"click","ref":"e1"},"goalStatus":"in_progress","rationale":"Click e1.","memoryNotes":[]}'
        )
        dpo_no_vis = {
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": clean_user},
                {"role": "assistant", "content": chosen_with_think},
            ],
            "rejected_response": rej_with_think,
            "images": ["images/a.png"],
            "dpo_meta": {
                "stage": "atomic_v4_6_strategic_depth",
                "prompt_format_version": "v3.2",
                "diagnostic_policy": "advisory_progress",
                "surface": "dom",
                "rejected_kind": "blind_click_disabled",
                "valid_refs": ["e1", "e2"],
                # Missing `visible_refs`!
                "require_think_parity": True,
            },
        }
        chk_no_vis = audit_atomic_sample_m2_6(dpo_no_vis)
        self.assertFalse(chk_no_vis["ok"])
        self.assertTrue(chk_no_vis["rejected_protocol_invalid"])

    def test_astra_final_p1_3_unknown_outcome_long_receipt_and_bare_uichanged(self) -> None:
        # 1) Unlabeled/unknown outcome under strict_outcome_gate=True -> REJECTED!
        unk_gate = evaluate_episode_outcome_gate(
            [{"stepIndex": 1, "uiChanged": True}],
            episode_summary={},
            strict_outcome_gate=True,
        )
        self.assertFalse(unk_gate["allow_sft_positive"])
        self.assertEqual(unk_gate["reason"], "unknown_or_unverified_outcome")

        # 2) Long receipt text WITHOUT concrete hit evidence -> `_receipt_has_verified_hits` MUST be False!
        self.assertFalse(
            _receipt_has_verified_hits(
                'Tool [memory.search_narrative] (query="key") => searched the entire archive thoroughly and finished scanning'
            )
        )
        self.assertFalse(_receipt_has_verified_hits('Tool [memory.search_narrative] => {"hits": [], "scanned": 420}'))
        self.assertTrue(_receipt_has_verified_hits('Tool [memory.search_narrative] => [s12] Witness dropped silver key at gate'))
        self.assertTrue(_receipt_has_verified_hits('Tool [memory.search_narrative] => {"hits": [{"step": 12, "text": "silver key"}]}'))

        # 3) Bare `uiChanged=True` without score/milestone/canonicalProgress/notes -> `_turn_has_verified_immediate_progress` False!
        self.assertFalse(_turn_has_verified_immediate_progress({"uiChanged": True}))
        self.assertTrue(_turn_has_verified_immediate_progress({"canonicalProgress": True}))
        self.assertTrue(_turn_has_verified_immediate_progress({"evalBefore": {"score": 1}, "evalAfter": {"score": 2}}))

    def test_astra_final_p0_3_structured_snapshot_lww_and_worldline_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-snap-wl"
            sc_dir = run_dir / "sc-1"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turns = [
                {
                    "sessionId": "sess-active",
                    "gameId": "generic_story",
                    "timelineEpoch": 0,
                    "stepIndex": 10,
                    "observationBefore": {"visibleTextBlocks": [{"region": "dialogue", "text": "旧分支记录：旧密码 1111。"}]},
                },
                {
                    "sessionId": "sess-active",
                    "gameId": "generic_story",
                    "timelineEpoch": 1,
                    "stepIndex": 2,
                    "memoryLedgerSnapshot": {"facts": {"code_k": {"fact": "初版密码 2222", "stepIndex": 2}}},
                    "entityTableSnapshot": [{"id": "npc-1", "kind": "character", "stepIndex": 2, "attributes": {"name": "陈医生", "alibi": "大厅"}}],
                    "observationBefore": {"visibleTextBlocks": [{"region": "dialogue", "text": "活跃世界线起点。"}]},
                },
                {
                    "sessionId": "sess-active",
                    "gameId": "generic_story",
                    "timelineEpoch": 1,
                    "stepIndex": 6,
                    # Last-write-wins update on BOTH fact and entity!
                    "memoryLedgerSnapshot": {"facts": {"code_k": {"fact": "最终密码 9999", "stepIndex": 6}}},
                    "entityTableSnapshot": [{"id": "npc-1", "kind": "character", "stepIndex": 6, "attributes": {"alibi": "图书馆"}}],
                    "observationBefore": {"visibleTextBlocks": [{"region": "dialogue", "text": "核实后改为最终密码 9999。"}]},
                },
            ]
            (sc_dir / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n", encoding="utf-8"
            )
            # Standalone snapshot from WRONG epoch (epoch 0) MUST BE IGNORED!
            (sc_dir / "memory-snapshot.json").write_text(
                json.dumps(
                    {
                        "sessionId": "sess-active",
                        "timelineEpoch": 0,
                        "memoryLedgerSnapshot": {"facts": {"foreign_epoch_fact": {"fact": "来自已回滚分支的污染事实 8888", "stepIndex": 99}}},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            corpus = load_run_narrative_corpus(run_dir)
            fmap = {f.key: f.text for f in corpus.memory_facts}
            self.assertEqual(fmap.get("code_k"), "最终密码 9999")
            self.assertNotIn("foreign_epoch_fact", fmap)
            emap = {e.entity_id: e.attributes for e in corpus.entities}
            self.assertEqual(emap["npc-1"]["alibi"], "图书馆")

    def test_astra_final_p0_4_cross_turn_abstention_bypass_and_p1_4_symmetric_ab_and_p1_5_quoted_negation(self) -> None:
        # 1) P0-4 exact Astra counterexample: stem contains `"不知道"` + verbatim answer `"因此改走北门。"`!
        leaked_cross_q = NarrativeQAQuestion(
            question_id="q-cross-leak",
            category="cross_turn_contradiction_or_causality",
            time_span_bucket="late",
            source_step=40,
            question="早期剧情（步骤 5）曾记录关于「小明」的信息：「小明不知道西门何时开放，因此改走北门。」。在后续进展（步骤 40）中，围绕「小明」出现了什么新的因果事实？",
            expected_answers=["因此改走北门。"],
            required_numeric_tokens=[],
            evidence_anchor={"step_span": 35},
        )
        self.assertTrue(_question_leaks_answer(leaked_cross_q))

        # 2) P1-4 symmetric Arm A / Arm B recent-window cap under unified total budget!
        big_short = "Recent dialogue line. " * 600  # ~13,200 chars > budget // 4
        fake_corpus = NarrativeCorpus(
            run_dir="/tmp/fake",
            game_id="generic",
            total_steps=100,
            language="en",
            final_memory_digest="Persisted important clue: vault key is in room 404.",
            short_term_window_text=big_short,
        )
        ab = build_ab_evaluation_contexts(fake_corpus, total_context_char_budget=16000)
        ba = ab["budget_audit"]
        self.assertEqual(ba["arm_a_recent_window_chars"], ba["arm_b_total_chars"])
        self.assertTrue(ba["arm_a_strictly_contains_arm_b"])
        self.assertLessEqual(ba["arm_a_total_chars"], 16000)
        self.assertLessEqual(ba["arm_b_total_chars"], 16000)
        self.assertIn("vault key is in room 404", ab["arm_a_context"])

        # 3) P1-5 quoted negation anti-spoofing (`not "Alice"`, `不是“Alice”`, `并非 "Alice"`)!
        q_alice = {"category": "speaker_attribution", "expected_answers": ["Alice"], "question": "Who spoke?"}
        for negated_ans in ('not "Alice"', "It was not 'Alice', it was Bob.", "不是“Alice”，是 Bob。", '并非 "Alice"'):
            self.assertEqual(
                score_qa_answer(q_alice, negated_ans)["verdict"],
                "incorrect",
                f"Negated answer {negated_ans!r} falsely matched Alice!",
            )
        self.assertEqual(score_qa_answer(q_alice, 'It was "Alice".')["verdict"], "correct")

    def test_astra_final_p2_1_ordinary_first_line_atomic_budget(self) -> None:
        wm = (
            "Very long ordinary background summary line with many words that exceeds a tight 60-char budget [Verified Key: press_key A]\n"
            "Short clean line fits whole."
        )
        out = _compose_working_memory_section({"workingMemoryDigest": wm}, max_chars=50)
        self.assertLessEqual(len(out), 50)
        # Never emits an unclosed `[Verified` fragment!
        self.assertEqual(out.count("[Verified"), out.count("]"))
        self.assertIn("Short clean line fits whole.", out)

    # ------------------------------------------------------------------
    # Astra Round-3 Final Polish Counterexamples (ALL 8 Core Items!)
    # ------------------------------------------------------------------
    def test_astra_r3_p0_1_call_id_boundary_blocks_call1_in_call10(self) -> None:
        # `call-1` MUST NOT match `call-10` in turn_scratchpad!
        att1 = {
            "attemptIndex": 1,
            "callId": "call-1",
            "phase": "tool_call",
            "toolCapability": "memory.search_narrative",
            "parsedDecision": {"mode": "tool_call", "capability": "memory.search_narrative", "input": {"query": "gate"}},
        }
        sp_call10_only = ['Tool [memory.search_narrative] (callId=call-10, query="gate") => [s55] Future receipt from call-10']
        added_sp, added_rec, cur, ok = advance_causal_scratchpad_strict(
            attempt=att1,
            phase="tool_call",
            turn_scratchpad=sp_call10_only,
            sp_cursor=0,
        )
        self.assertFalse(ok)
        self.assertEqual(added_sp, [])
        self.assertEqual(added_rec, [])
        self.assertEqual(cur, 0)

        # Exact match on `call-10` succeeds cleanly!
        att10 = {**att1, "attemptIndex": 2, "callId": "call-10"}
        added_sp10, added_rec10, cur10, ok10 = advance_causal_scratchpad_strict(
            attempt=att10,
            phase="tool_call",
            turn_scratchpad=sp_call10_only,
            sp_cursor=0,
        )
        self.assertTrue(ok10)
        self.assertEqual(cur10, 1)
        self.assertIn("call-10", added_rec10[0])

    def test_astra_r3_p0_2_mrs_blank_line_multiparagraph_strip_and_body_sigs(self) -> None:
        raw_wm = (
            "[Meta-Recovery Directive (4/6 steps left)]\n"
            "第一段临时指令：请立刻放弃当前按钮。\n"
            "\n"
            "第二段无标头指令正文：请改为点击右侧菜单（escapeFamily=menu_backtrack）。\n"
            "[Verified Key: press_key B]\n"
            "\n"
            "Learned Rules:\n"
            "- 持久化有效规则 [Verified Key: press_key A]\n"
        )
        cleaned = strip_mrs_overlay_blocks(raw_wm)
        self.assertNotIn("第一段临时指令", cleaned)
        self.assertNotIn("第二段无标头指令正文", cleaned)
        self.assertNotIn("escapeFamily", cleaned)
        self.assertNotIn("press_key B", cleaned)
        self.assertIn("Learned Rules:", cleaned)
        self.assertIn("持久化有效规则 [Verified Key: press_key A]", cleaned)

        # Headerless MRS body signature (`cooledActionSignature` / `escapeFamily`) MUST be caught by `audit_atomic_sample_m2_6`!
        sys_p, _ = build_atomic_system_prompt_v32(surface_mode="dom", goal="Test goal")
        leaked_body_sample = {
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": "<image>\nStep 3 | mode=dom\nWorking Memory:\ncooledActionSignature=click:e1\n"},
                {"role": "assistant", "content": '{"mode":"act","action":{"op":"click","ref":"e2"},"goalStatus":"in_progress","rationale":"Go.","memoryNotes":[]}'},
            ],
            "images": ["images/a.png"],
            "sash_meta": {"prompt_format_version": "v3.2", "diagnostic_policy": "advisory_progress", "surface": "dom", "valid_refs": ["e1", "e2"]},
        }
        chk = audit_atomic_sample_m2_6(leaked_body_sample)
        self.assertFalse(chk["ok"])
        self.assertTrue(chk["mrs_directive_leak"])

    def test_astra_r3_p1_2_missing_dpo_rejected_and_dynamic_giveaway_scrub(self) -> None:
        from flywheel.exporter.strategic_depth_augmenter import format_realistic_rejected_think

        sys_p, _ = build_atomic_system_prompt_v32(surface_mode="dom", goal="Test goal")
        clean_user = "<image>\n\nGoal: Test goal\n\nStep 4 | mode=dom | hash=h1\n\nWorking Memory:\n(empty)\n\nInteractive Elements (1 enabled):\n- [e1] button \"Go\""
        valid_chosen = (
            "<think>1) Visual/Diff: Button e1 visible.\n2) Check: Confirm target.\n3) Decision: click e1.</think>\n"
            '{"mode":"act","action":{"op":"click","ref":"e1"},"goalStatus":"in_progress","rationale":"Click e1.","memoryNotes":[]}'
        )
        # Missing `rejected_response` key on a `dpo_meta` sample MUST fail hard (never skip!)
        dpo_missing_rej = {
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": clean_user},
                {"role": "assistant", "content": valid_chosen},
            ],
            "images": ["images/a.png"],
            "dpo_meta": {
                "stage": "atomic_v4_6_strategic_depth",
                "prompt_format_version": "v3.2",
                "diagnostic_policy": "advisory_progress",
                "surface": "dom",
                "valid_refs": ["e1"],
                "visible_refs": ["e1"],
                "require_think_parity": True,
            },
        }
        chk_missing = audit_atomic_sample_m2_6(dpo_missing_rej)
        self.assertFalse(chk_missing["ok"])
        self.assertTrue(chk_missing["rejected_protocol_invalid"])

        # Dynamic template input smuggling `"Blindly"` / `"unaffordable"` MUST be scrubbed!
        th, rat = format_realistic_rejected_think(
            rejected_kind="blind_click_disabled",
            target_label="Heavy Card (unaffordable blindly)",
            action_brief="click e1",
            obs_summary="Blindly guessing without checking board.",
        )
        for gw in ("blindly", "guessing", "without checking", "unaffordable"):
            self.assertNotIn(gw, th.lower())
            self.assertNotIn(gw, rat.lower())

        # Audit gate MUST also reject giveaway phrase in rejected_response!
        dpo_with_gw = {
            **dpo_missing_rej,
            "rejected_response": (
                "<think>1) Board: Blindly clicking e1.\n2) Check: Skip checks.\n3) Decision: click e1.</think>\n"
                '{"mode":"act","action":{"op":"click","ref":"e1"},"goalStatus":"in_progress","rationale":"Go.","memoryNotes":[]}'
            ),
        }
        chk_gw = audit_atomic_sample_m2_6(dpo_with_gw)
        self.assertFalse(chk_gw["ok"])
        self.assertTrue(chk_gw["rejected_protocol_invalid"])

    def test_astra_r3_p2_1_no_first_line_char_truncation_fallback(self) -> None:
        oversized_only = "This single ordinary line is way longer than thirty characters total."
        out = _compose_working_memory_section({"workingMemoryDigest": oversized_only}, max_chars=30)
        # Oversized ordinary line skipped whole — NEVER emits a chopped 30-char fragment!
        self.assertEqual(out, "(empty)")

    def test_astra_r3_p1_3_confirmed_false_and_per_call_search_gate(self) -> None:
        # `confirmed: false` / `hit: false` / `count: 0` MUST NEVER count as verified hits!
        self.assertFalse(_receipt_has_verified_hits('Tool [memory.search_narrative] => confirmed: false'))
        self.assertFalse(_receipt_has_verified_hits('Tool [memory.search_narrative] => {"confirmed": false, "hits": []}'))
        self.assertFalse(_receipt_has_verified_hits('Tool [memory.search_narrative] => {"hit": false, "count": 0}'))
        self.assertTrue(_receipt_has_verified_hits('Tool [memory.search_narrative] => confirmed: true'))

        # Failing episode with 2 `search_narrative` calls in SAME turn: call 1 misses (`confirmed: false`), call 2 hits!
        # Call 1 MUST be skipped while ONLY call 2 is admitted!
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_dir = tmp_p / "run-per-call"
            sc_dir = run_dir / "sc-1"
            _make_png(sc_dir / "screens/s01.png", (30, 60, 90))
            turn = {
                "schemaVersion": "atomic_raw_turn.v1",
                "sessionId": "sess-pc",
                "gameId": "generic_story",
                "promptFormatVersion": "v3.2",
                "stepIndex": 10,
                "dispatched": True,
                "receiptClosed": True,
                "uiChanged": True,
                "canonicalProgress": True,
                "beforeScreenshotPath": "screens/s01.png",
                "effectiveGoal": "Verify testimony.",
                "workingMemoryDigest": "Tracked Memory Facts:\n- (general) clue: Witness mentioned gate.",
                "observationBefore": {
                    "surfaceMode": "dom",
                    "viewport": {"width": 1280, "height": 720},
                    "surfaceHash": "h-pc-1",
                    "hasCanvas": False,
                    "elements": [
                        {"ref": "e1", "role": "button", "name": "Present Key", "disabled": False, "x": 100, "y": 500},
                        {"ref": "e2", "role": "button", "name": "Present Hat", "disabled": False, "x": 300, "y": 500},
                    ],
                    "visibleTextBlocks": [{"region": "dialogue", "text": "Which evidence proves the contradiction?"}],
                    "diffFromPrevious": {"changed": True, "pixelDiffRatio": 0.1},
                },
                "chosenPayload": {"mode": "act", "action": {"op": "click", "ref": "e1"}},
                "chosenRationale": "Present Key based on verified second search.",
                "toolScratchpad": [
                    'Tool [memory.search_narrative] (callId=c1, query="wrong_miss") => confirmed: false',
                    'Tool [memory.search_narrative] (callId=c2, query="silver_key") => [s3] Silver key opened gate at 16:15',
                ],
                "llmAttempts": [
                    {
                        "attemptIndex": 1,
                        "callId": "c1",
                        "phase": "tool_call",
                        "toolCapability": "memory.search_narrative",
                        "parsedDecision": {"mode": "tool_call", "capability": "memory.search_narrative", "input": {"query": "wrong_miss"}},
                    },
                    {
                        "attemptIndex": 2,
                        "callId": "c2",
                        "phase": "tool_call",
                        "toolCapability": "memory.search_narrative",
                        "parsedDecision": {"mode": "tool_call", "capability": "memory.search_narrative", "input": {"query": "silver_key"}},
                    },
                    {
                        "attemptIndex": 3,
                        "phase": "accepted_act",
                        "parsedDecision": {"mode": "act", "action": {"op": "click", "ref": "e1"}},
                    },
                ],
            }
            (sc_dir / "sft_raw_turns.jsonl").write_text(json.dumps(turn) + "\n", encoding="utf-8")
            # P1-3 (Round 5): Failing episode MUST be 100% blocked even with local progress & hits!
            (run_dir / "summary.json").write_text(json.dumps({"outcome": "loss"}), encoding="utf-8")
            res_loss = mine_narrative_retrieval_samples([run_dir], tmp_p / "out_pc_loss")
            self.assertEqual(len(res_loss["sft_samples"]), 0)
            self.assertEqual(len(res_loss["dpo_pairs"]), 0)
            self.assertGreaterEqual(res_loss["stats"]["narrative_skipped_outcome_gate"], 1)

            # On a winning episode, per-call verification STILL drops call 1 (`confirmed: false`) and emits ONLY call 2!
            (run_dir / "summary.json").write_text(json.dumps({"outcome": "win"}), encoding="utf-8")
            res = mine_narrative_retrieval_samples([run_dir], tmp_p / "out_pc")
            tool_queries = [x["sash_meta"]["query"] for x in res["sft_samples"] if x["sash_meta"]["subkind"] == "narrative_retrieval_tool_call"]
            self.assertEqual(tool_queries, ["silver_key"])
            self.assertNotIn("wrong_miss", tool_queries)

    def test_astra_r3_p0_3_final_wm_beats_purge_and_steps_jsonl_worldline_isolation(self) -> None:
        # 1) Retracted key inside later structured snapshot MUST purge BOTH `final_wm` AND `beats`!
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-wm-beat"
            sc_dir = run_dir / "sc-1"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turns = [
                {
                    "sessionId": "s1",
                    "gameId": "generic",
                    "timelineEpoch": 0,
                    "stepIndex": 5,
                    "workingMemoryDigest": (
                        "Tracked Memory Facts:\n"
                        "- (general) toxic_key: 废弃假线索 7777\n"
                        "- (general) good_key: 有效真线索 8888\n"
                        "[Episodic Beats]\n"
                        "- beat-toxic (s5): 记录了 toxic_key 废弃假线索 7777\n"
                        "- beat-good (s5): 确认了 good_key 有效真线索 8888"
                    ),
                    "retractedMemoryKeys": ["toxic_key"],
                }
            ]
            (sc_dir / "sft_raw_turns.jsonl").write_text(json.dumps(turns[0], ensure_ascii=False) + "\n", encoding="utf-8")
            corpus = load_run_narrative_corpus(run_dir)
            self.assertNotIn("toxic_key", corpus.final_memory_digest)
            self.assertNotIn("7777", corpus.final_memory_digest)
            self.assertIn("8888", corpus.final_memory_digest)
            self.assertTrue(all("toxic_key" not in b.summary for b in corpus.beats))

        # 2) `steps.jsonl` fallback path MUST isolate active worldline (epoch 1 only, never rolled-back epoch 0)!
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-steps-wl"
            sc_dir = run_dir / "sc-1"
            sc_dir.mkdir(parents=True, exist_ok=True)
            step_rows = [
                {"sessionId": "s1", "timelineEpoch": 0, "stepIndex": 20, "visibleTextBlocks": [{"text": "已回滚分支旧密码是 1357。"}]},
                {"sessionId": "s1", "timelineEpoch": 1, "stepIndex": 4, "visibleTextBlocks": [{"text": "活跃分支新密码是 2468。"}]},
            ]
            (sc_dir / "steps.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in step_rows) + "\n", encoding="utf-8")
            c_steps = load_run_narrative_corpus(run_dir)
            joined_d = " ".join(d.text for d in c_steps.dialogue_lines)
            self.assertIn("2468", joined_d)
            self.assertNotIn("1357", joined_d)

    def test_astra_r3_p0_4_spaced_numeric_variant_leak_and_p1_5_post_negation_and_date_order(self) -> None:
        # 1) P0-4: `16 : 15` (whitespace-spaced numeric time) MUST be caught as leaking `16:15`!
        q_spaced = NarrativeQAQuestion(
            question_id="q-time-spaced",
            category="numeric_temporal_place_detail",
            time_span_bucket="early",
            source_step=5,
            question="根据记录，列车在 【____】 到站，广播确认时间为 16 : 15。",
            expected_answers=["16:15"],
            required_numeric_tokens=["16:15"],
            evidence_anchor={"step_index": 5},
        )
        self.assertTrue(_question_leaks_answer(q_spaced))

        # 2) P1-5: Post-subject negation (`Alice was not the speaker.`, `张三不是发言人`) MUST score `incorrect`!
        q_alice = {"category": "speaker_attribution", "expected_answers": ["Alice"], "question": "Who was the speaker?"}
        self.assertEqual(score_qa_answer(q_alice, "Alice was not the speaker.")["verdict"], "incorrect")
        self.assertEqual(score_qa_answer(q_alice, '"Alice" wasn\'t the witness; Bob was.')["verdict"], "incorrect")
        q_zs = {"category": "speaker_attribution", "expected_answers": ["张三"], "question": "谁是发言人？"}
        self.assertEqual(score_qa_answer(q_zs, "张三不是发言人，李四才是。")["verdict"], "incorrect")

        # 3) P1-5: Permuted date/numbers (`12月3日` vs `3月12日`, `第5章第2节` vs `第2章第5节`) MUST score `incorrect`!
        q_date = {
            "category": "numeric_temporal_place_detail",
            "expected_answers": ["3月12日"],
            "required_numeric_tokens": ["3", "12"],
            "question": "案发日期是哪一天？",
        }
        self.assertEqual(score_qa_answer(q_date, "12月3日")["verdict"], "incorrect")
        self.assertEqual(score_qa_answer(q_date, "12月3日")["score"], 0.0)
        self.assertEqual(score_qa_answer(q_date, "3月12日")["verdict"], "correct")

        q_chap = {
            "category": "numeric_temporal_place_detail",
            "expected_answers": ["第2章第5节"],
            "required_numeric_tokens": ["2", "5"],
            "question": "线索出现在哪一章节？",
        }
        self.assertEqual(score_qa_answer(q_chap, "第5章第2节")["verdict"], "incorrect")
        self.assertEqual(score_qa_answer(q_chap, "第2章第5节")["verdict"], "correct")

    # ------------------------------------------------------------------
    # Round-4 Final Closure Regression Tests (3 P0 + 3 P1)
    # ------------------------------------------------------------------
    def test_astra_r4_p0_1_json_previous_call_id_and_mixed_attempt_index_monotonic_cutoff(self) -> None:
        # 1) Embedded JSON `{"callId":"c2","previousCallId":"c1"}` MUST NOT match `c1` (only primary key `c2`)!
        json_line = 'Tool [memory.search_narrative] {"callId":"c2","previousCallId":"c1","result":"later hit"}'
        self.assertFalse(_scratchpad_line_matches_call_id(json_line, "c1"))
        self.assertTrue(_scratchpad_line_matches_call_id(json_line, "c2"))

        _, _, _, ok_c1 = advance_causal_scratchpad_strict(
            attempt={"attemptIndex": 1, "callId": "c1", "toolCapability": "memory.search_narrative"},
            phase="tool_call",
            turn_scratchpad=[json_line],
            sp_cursor=0,
        )
        self.assertFalse(ok_c1)
        added_c2, _, next_cur_c2, ok_c2 = advance_causal_scratchpad_strict(
            attempt={"attemptIndex": 2, "callId": "c2", "toolCapability": "memory.search_narrative"},
            phase="tool_call",
            turn_scratchpad=[json_line],
            sp_cursor=0,
        )
        self.assertTrue(ok_c2)
        self.assertEqual(added_c2, [json_line])
        self.assertEqual(next_cur_c2, 1)

        # 2) `_attempts_up_to` under mixed present/missing `attemptIndex`: NEVER pull later elements!
        att_a = {"phase": "tool_call", "tag": "A_unindexed_first"}
        att_b = {"attemptIndex": 2, "phase": "tool_call", "tag": "B_indexed_second"}
        att_c = {"phase": "accepted_act", "tag": "C_unindexed_third"}
        turn_mixed = {"llmAttempts": [att_a, att_b, att_c]}

        # Attempt A (pos 0, no index): strictly `[att_a]` — NEVER pulls B or C!
        self.assertEqual([a["tag"] for a in _attempts_up_to(turn_mixed, att_a)], ["A_unindexed_first"])
        # Attempt B (pos 1, idx 2): strictly `[att_b, att_a]` — NEVER pulls C!
        self.assertEqual([a["tag"] for a in _attempts_up_to(turn_mixed, att_b)], ["B_indexed_second", "A_unindexed_first"])
        # Detached copy with `attemptIndex=2`: NEVER pulls unindexed `att_c`!
        detached_b = {"attemptIndex": 2, "phase": "tool_call", "tag": "B_detached"}
        self.assertEqual([a["tag"] for a in _attempts_up_to(turn_mixed, detached_b)], ["B_detached"])
        # Default `attempt=None`: strictly `[att_a]` (position 0, never pulls later attempts)!
        self.assertEqual([a["tag"] for a in _attempts_up_to(turn_mixed, None)], ["A_unindexed_first"])

    def test_astra_r4_p0_3_missing_parent_epoch_no_fallback_and_structured_beat_retraction(self) -> None:
        # 1) Active epoch 2 declares `parentTimelineEpoch=0` + `restoredFromStep=5`, while ONLY epoch 1 exists (epoch 0 missing!):
        #    MUST NOT silently inherit from abandoned epoch 1!
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-missing-parent"
            sc_dir = run_dir / "sc-1"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turns = [
                {
                    "sessionId": "s1",
                    "gameId": "generic_rpg",
                    "timelineEpoch": 1,
                    "stepIndex": 3,
                    "observationBefore": {"visibleTextBlocks": [{"region": "dialogue", "text": "废弃分支 epoch1 秘密 1111。"}]},
                    "workingMemoryDigest": "Tracked Memory Facts:\n- (general) old_branch_code: 1111",
                },
                {
                    "sessionId": "s1",
                    "gameId": "generic_rpg",
                    "timelineEpoch": 2,
                    "parentTimelineEpoch": 0,
                    "restoredFromStep": 5,
                    "stepIndex": 6,
                    "observationBefore": {"visibleTextBlocks": [{"region": "dialogue", "text": "当前主线 epoch2 真密码 9999。"}]},
                    "workingMemoryDigest": "Tracked Memory Facts:\n- (general) active_code: 9999",
                },
            ]
            (sc_dir / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n", encoding="utf-8"
            )
            corpus = load_run_narrative_corpus(run_dir)
            full_ctx = build_full_memory_context(corpus)
            self.assertIn("9999", full_ctx)
            self.assertNotIn("1111", full_ctx)
            self.assertTrue(all("1111" not in d.text for d in corpus.dialogue_lines))

        # 2) Structured beat marked `retracted=True` MUST be purged from BOTH `corpus.beats` AND `final_memory_digest`!
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-beat-retract"
            sc_dir = run_dir / "sc-1"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turns = [
                {
                    "sessionId": "s1",
                    "gameId": "generic_rpg",
                    "timelineEpoch": 0,
                    "stepIndex": 4,
                    "workingMemoryDigest": "[Episodic Beats]\n- beat-bad (s4): 伪造的码头密约 6666\n- beat-ok (s4): 真实的钟楼钥匙 5555",
                    "episodicBeats": [
                        {"beatId": "beat-bad", "summary": "伪造的码头密约 6666", "stepIndex": 4},
                        {"beatId": "beat-ok", "summary": "真实的钟楼钥匙 5555", "stepIndex": 4},
                    ],
                },
                {
                    "sessionId": "s1",
                    "gameId": "generic_rpg",
                    "timelineEpoch": 0,
                    "stepIndex": 8,
                    "workingMemoryDigest": "[Episodic Beats]\n- beat-bad (s4): 伪造的码头密约 6666\n- beat-ok (s4): 真实的钟楼钥匙 5555",
                    "episodicBeats": [
                        {"beatId": "beat-bad", "summary": "伪造的码头密约 6666", "retracted": True, "stepIndex": 8},
                    ],
                },
            ]
            (sc_dir / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n", encoding="utf-8"
            )
            corpus = load_run_narrative_corpus(run_dir)
            self.assertTrue(all(b.beat_id != "beat-bad" and "6666" not in b.summary for b in corpus.beats))
            self.assertNotIn("6666", corpus.final_memory_digest)
            self.assertNotIn("beat-bad", corpus.final_memory_digest)
            self.assertIn("5555", build_full_memory_context(corpus))

    def test_astra_r4_p0_4_entity_display_name_excluded_and_masked(self) -> None:
        corpus = NarrativeCorpus(
            run_dir="run-ent-r4",
            game_id="generic_detective",
            language="zh",
            total_steps=20,
            entities=[
                EntityRecord(
                    step_index=6,
                    entity_id="obj-7",
                    kind="evidence",
                    attributes={
                        "displayName": "银钥匙",
                        "canonicalName": "老旧银钥匙",
                        "aliases": "银制小钥匙, 银钥",
                        "description": "在储藏室发现的银钥匙，表面刻着三道星纹",
                    },
                    raw_text="obj-7",
                )
            ],
        )
        cands = _build_item_evidence_candidates(corpus)
        self.assertEqual(len(cands), 1)
        q = cands[0]
        # Stem MUST NOT contain `displayName`, `canonicalName`, `aliases`, or any unmasked alias token!
        for leaked in ("displayName", "canonicalName", "银钥匙", "老旧银钥匙", "银制小钥匙", "obj-7"):
            self.assertNotIn(leaked, q.question)
        self.assertFalse(_question_leaks_answer(q))
        self.assertIn("银钥匙", q.expected_answers)
        self.assertIn("老旧银钥匙", q.expected_answers)

    def test_astra_r4_p1_2_unconditional_dpo_think_parity_without_stage_flag(self) -> None:
        sys_p, caps = build_atomic_system_prompt_v32(surface_mode="dom", goal="Select door.")
        usr = (
            "<image>\n\nGoal: Select door.\n\n"
            "Step 4 | mode=dom | hash=h4 | viewport=1280x800 | activeDialog=false | hasCanvas=false\n\n"
            "Working Memory:\n(empty)\n\n"
            'Interactive Elements (2 enabled, 0 disabled):\ne1 [button] "North" (200, 300)\ne2 [button] "South" (400, 300)\n\n'
            "Thinking Mode: ENABLED (Tier 2 deliberation)."
        )
        act1 = '{"mode":"act","action":{"op":"click","ref":"e1"},"goalStatus":"in_progress","rationale":"Go north.","memoryNotes":[]}'
        act2 = '{"mode":"act","action":{"op":"click","ref":"e2"},"goalStatus":"in_progress","rationale":"Go south.","memoryNotes":[]}'
        th = "<think>\n1) Visual: North door is open.\n2) Plan: Pick e1.\n3) Verify: Click e1.\n</think>\n"
        # Legacy DPO metadata WITHOUT `require_think_parity` and WITHOUT `stage="atomic_v4_6_strategic_depth"`!
        legacy_meta = {
            "prompt_format_version": "v3.2",
            "diagnostic_policy": "advisory_progress",
            "surface": "dom",
            "coord_space": "pixel",
            "viewport": [1280, 800],
            "valid_refs": ["e1", "e2"],
            "allowed_capabilities": caps,
        }
        # Direction 1: chosen HAS <think>, rejected LACKS <think> -> MUST FAIL unconditionally!
        dpo_asym_1 = {
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr},
                {"role": "assistant", "content": th + act1},
            ],
            "rejected_response": act2,
            "images": ["images/s1.png"],
            "dpo_meta": legacy_meta,
        }
        r1 = audit_atomic_sample_m2_6(dpo_asym_1)
        self.assertFalse(r1["ok"])
        self.assertTrue(r1["rejected_protocol_invalid"])

        # Direction 2: chosen LACKS <think>, rejected HAS <think> -> MUST FAIL unconditionally!
        dpo_asym_2 = {
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr},
                {"role": "assistant", "content": act1},
            ],
            "rejected_response": th + act2,
            "images": ["images/s1.png"],
            "dpo_meta": legacy_meta,
        }
        r2 = audit_atomic_sample_m2_6(dpo_asym_2)
        self.assertFalse(r2["ok"])
        self.assertTrue(r2["rejected_protocol_invalid"])

        # Both carry <think> and valid JSON -> MUST PASS!
        dpo_sym = {
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr},
                {"role": "assistant", "content": th + act1},
            ],
            "rejected_response": th + act2,
            "images": ["images/s1.png"],
            "dpo_meta": legacy_meta,
        }
        self.assertTrue(audit_atomic_sample_m2_6(dpo_sym)["ok"])

    def test_astra_r4_p1_3_zero_hit_receipt_with_step_tag_rejected(self) -> None:
        for false_receipt in (
            "Tool [memory.search_narrative] => [s7] no results",
            "Tool [memory.search_narrative] => [s12] not found",
            "Tool [memory.search_narrative] => [s3] none found",
            "Tool [memory.search_narrative] => [s4] 未找到相关记录",
            "Tool [memory.search_narrative] => [s9] 无结果",
            "Tool [memory.search_narrative] => [s2] empty",
        ):
            self.assertFalse(_receipt_has_verified_hits(false_receipt), f"Should reject zero-hit receipt: {false_receipt}")
        self.assertTrue(
            _receipt_has_verified_hits("Tool [memory.search_narrative] => [s7] Witness confirmed red coat at 18:30")
        )

    def test_astra_r4_p1_5_chinese_post_negation_mei_wei_and_offline_retention_date_order(self) -> None:
        # 1) Chinese post-subject negation `没`/`未`/`并未`/`不曾` MUST reject `张三`!
        q_zs = {"category": "speaker_attribution", "expected_answers": ["张三"], "question": "是谁说了这句话？"}
        for neg_ans in (
            "张三没说这句话。",
            "张三没有说过这件事。",
            "张三未提及此事。",
            "张三并未参与，李四才是。",
            "张三不曾去过现场。",
        ):
            self.assertEqual(score_qa_answer(q_zs, neg_ans)["verdict"], "incorrect", f"Negated answer wrongly passed: {neg_ans}")
        # Meanwhile `李四` in `"张三并未参与，李四才是。"` MUST still score `correct`!
        q_ls = {"category": "speaker_attribution", "expected_answers": ["李四"], "question": "是谁参与了？"}
        self.assertEqual(score_qa_answer(q_ls, "张三并未参与，李四才是。")["verdict"], "correct")

        # 2) `evaluate_memory_retention_offline` MUST enforce ordered structured dates (`12月3日` MUST NOT match `3月12日`)!
        q_date = NarrativeQAQuestion(
            question_id="q-date-order",
            category="numeric_temporal_place_detail",
            time_span_bucket="early",
            source_step=5,
            question="请问案发日期是哪一天？",
            expected_answers=["3月12日"],
            required_numeric_tokens=["3", "12"],
            evidence_anchor={"step_index": 5, "quote": "日期是3月12日"},
        )
        ret_swapped = evaluate_memory_retention_offline(
            {"questions": [q_date.to_dict()]},
            full_memory_text="记录显示 12月3日 发生过另一件事。",
            short_term_text="12月3日 到达码头。",
        )
        self.assertEqual(ret_swapped["persisted_memory_retention"]["correct"], 0)
        self.assertEqual(ret_swapped["short_term_tail_retention"]["correct"], 0)

        ret_exact = evaluate_memory_retention_offline(
            {"questions": [q_date.to_dict()]},
            full_memory_text="记录显示 3月12日 发生过关键事件。",
            short_term_text="",
        )
        self.assertEqual(ret_exact["persisted_memory_retention"]["correct"], 1)

    # ------------------------------------------------------------------
    # Round-5 Final Edge-Case Closure Tests (P0-1, P0-3, P1-3, P1-5)
    # ------------------------------------------------------------------
    def test_astra_r5_p0_1_mixed_missing_attempt_index_no_inversion_3_none_5(self) -> None:
        # 1) Direct helper: `[3, missing, 5]` MUST NEVER invert to `[2, 3, 5]`!
        a1 = {"attemptIndex": 3, "tag": "FIRST_CALL_3"}
        a2 = {"tag": "SECOND_CALL_MISSING_IDX"}
        a3 = {"attemptIndex": 5, "tag": "THIRD_CALL_5"}
        ordered = _sort_attempts_monotonic([a1, a2, a3])
        self.assertEqual([a["tag"] for a in ordered], ["FIRST_CALL_3", "SECOND_CALL_MISSING_IDX", "THIRD_CALL_5"])

        # All-indexed out-of-order `[3, 1, 2]` still sorts cleanly to `[1, 2, 3]`
        all_idx = _sort_attempts_monotonic([{"attemptIndex": 3, "tag": "c"}, {"attemptIndex": 1, "tag": "a"}, {"attemptIndex": 2, "tag": "b"}])
        self.assertEqual([a["tag"] for a in all_idx], ["a", "b", "c"])

        # 2) End-to-end `mine_narrative_retrieval_samples`: second unindexed call's independent receipt MUST NOT leak into first call!
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_dir = tmp_p / "run-r5-p01"
            sc_dir = run_dir / "sc-1"
            _make_png(sc_dir / "screens/s01.png", (40, 70, 110))
            turn = {
                "schemaVersion": "atomic_raw_turn.v1",
                "sessionId": "sess-r5-p01",
                "gameId": "generic_story",
                "promptFormatVersion": "v3.2",
                "stepIndex": 8,
                "dispatched": True,
                "receiptClosed": True,
                "uiChanged": True,
                "canonicalProgress": True,
                "beforeScreenshotPath": "screens/s01.png",
                "effectiveGoal": "Cross-check testimonies.",
                "workingMemoryDigest": "Tracked Memory Facts:\n- (general) clue: Check harbor and alley.",
                "observationBefore": {
                    "surfaceMode": "dom",
                    "viewport": {"width": 1280, "height": 720},
                    "surfaceHash": "h-r5-1",
                    "hasCanvas": False,
                    "elements": [
                        {"ref": "e1", "role": "button", "name": "Present Proof", "disabled": False, "x": 100, "y": 500},
                        {"ref": "e2", "role": "button", "name": "Cancel", "disabled": False, "x": 300, "y": 500},
                    ],
                    "visibleTextBlocks": [{"region": "dialogue", "text": "Verify the witness schedule."}],
                    "diffFromPrevious": {"changed": True, "pixelDiffRatio": 0.1},
                },
                "chosenPayload": {"mode": "act", "action": {"op": "click", "ref": "e1"}},
                "chosenRationale": "Present Proof after verifying both records.",
                "llmAttempts": [
                    {
                        "attemptIndex": 3,
                        "phase": "tool_call",
                        "toolCapability": "memory.search_narrative",
                        "toolOutputSummary": "Tool [memory.search_narrative] => [s2] FIRST_RECEIPT_HARBOR_101",
                        "parsedDecision": {"mode": "tool_call", "capability": "memory.search_narrative", "input": {"query": "harbor"}},
                    },
                    {
                        # Missing `attemptIndex` at pos 1 — old `pos+1=2` sorted this BEFORE `attemptIndex=3`!
                        "phase": "tool_call",
                        "toolCapability": "memory.search_narrative",
                        "toolOutputSummary": "Tool [memory.search_narrative] => [s4] SECOND_RECEIPT_ALLEY_202",
                        "parsedDecision": {"mode": "tool_call", "capability": "memory.search_narrative", "input": {"query": "alley"}},
                    },
                    {
                        "attemptIndex": 5,
                        "phase": "accepted_act",
                        "parsedDecision": {"mode": "act", "action": {"op": "click", "ref": "e1"}},
                    },
                ],
            }
            (sc_dir / "sft_raw_turns.jsonl").write_text(json.dumps(turn) + "\n", encoding="utf-8")
            (run_dir / "summary.json").write_text(json.dumps({"outcome": "win"}), encoding="utf-8")
            res = mine_narrative_retrieval_samples([run_dir], tmp_p / "out")
            tool_samples = [x for x in res["sft_samples"] if x["sash_meta"]["subkind"] == "narrative_retrieval_tool_call"]
            self.assertEqual([x["sash_meta"]["query"] for x in tool_samples], ["harbor", "alley"])
            harbor_user = tool_samples[0]["messages"][1]["content"]
            alley_user = tool_samples[1]["messages"][1]["content"]
            # First call (`harbor`) MUST NOT see `SECOND_RECEIPT_ALLEY_202`!
            self.assertNotIn("SECOND_RECEIPT_ALLEY_202", harbor_user)
            # Second call (`alley`) sees `FIRST_RECEIPT_HARBOR_101`, NOT its own future receipt!
            self.assertIn("FIRST_RECEIPT_HARBOR_101", alley_user)
            self.assertNotIn("SECOND_RECEIPT_ALLEY_202", alley_user)

    def test_astra_r5_p0_3_multihop_ancestor_chain_and_retract_key1_keeps_key10(self) -> None:
        # 1) Multi-hop ancestor inheritance: Epoch 0 -> Epoch 1 -> Epoch 2 preserves Epoch 0 prefix <= 4 + Epoch 1 prefix <= 8 + Epoch 2!
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-multihop"
            sc_dir = run_dir / "sc-1"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turns = [
                # Epoch 0: step 3 kept, step 9 abandoned
                {"sessionId": "s1", "gameId": "generic_rpg", "timelineEpoch": 0, "stepIndex": 3, "observationBefore": {"visibleTextBlocks": [{"region": "dialogue", "text": "祖先零号分支真线索 E0_1001。"}]}},
                {"sessionId": "s1", "gameId": "generic_rpg", "timelineEpoch": 0, "stepIndex": 9, "observationBefore": {"visibleTextBlocks": [{"region": "dialogue", "text": "零号回滚废弃线索 E0_DEAD。"}]}},
                # Epoch 1 (restored from Epoch 0 @ step 4): step 6 kept, step 11 abandoned
                {"sessionId": "s1", "gameId": "generic_rpg", "timelineEpoch": 1, "parentTimelineEpoch": 0, "restoredFromStep": 4, "stepIndex": 6, "observationBefore": {"visibleTextBlocks": [{"region": "dialogue", "text": "一号分支真线索 E1_2002。"}]}},
                {"sessionId": "s1", "gameId": "generic_rpg", "timelineEpoch": 1, "stepIndex": 11, "observationBefore": {"visibleTextBlocks": [{"region": "dialogue", "text": "一号回滚废弃线索 E1_DEAD。"}]}},
                # Epoch 2 (restored from Epoch 1 @ step 8): step 10 active
                {"sessionId": "s1", "gameId": "generic_rpg", "timelineEpoch": 2, "parentTimelineEpoch": 1, "restoredFromStep": 8, "stepIndex": 10, "observationBefore": {"visibleTextBlocks": [{"region": "dialogue", "text": "二号主线真线索 E2_3003。"}]}},
            ]
            (sc_dir / "sft_raw_turns.jsonl").write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n", encoding="utf-8")
            corpus = load_run_narrative_corpus(run_dir)
            joined = " ".join(d.text for d in corpus.dialogue_lines)
            self.assertIn("E0_1001", joined)
            self.assertIn("E1_2002", joined)
            self.assertIn("E2_3003", joined)
            self.assertNotIn("E0_DEAD", joined)
            self.assertNotIn("E1_DEAD", joined)

        # 2) Identifier word-boundary retraction: retracting `key1` MUST NOT delete `key10` or `key1-backup`!
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-retract-boundary"
            sc_dir = run_dir / "sc-1"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turn = {
                "sessionId": "s1",
                "gameId": "generic_rpg",
                "timelineEpoch": 0,
                "stepIndex": 6,
                "workingMemoryDigest": (
                    "Tracked Memory Facts:\n"
                    "- (general) key1: 废弃旧值 BAD_VAL\n"
                    "- (general) key10: 有效真值 GOOD_VAL_10\n"
                    "- (general) key1-backup: 有效备份 GOOD_BACKUP\n"
                    "[Episodic Beats]\n"
                    "- beat-1 (s2): 提到了 key1 的废弃线索\n"
                    "- beat-10 (s5): 确认了 key10 的核心线索"
                ),
                "leads": [
                    {"leadId": "key1", "summary": "废弃线索 key1"},
                    {"leadId": "key10", "summary": "有效线索 key10 必须保留"},
                ],
                "retractedMemoryKeys": ["key1"],
            }
            (sc_dir / "sft_raw_turns.jsonl").write_text(json.dumps(turn, ensure_ascii=False) + "\n", encoding="utf-8")
            corpus = load_run_narrative_corpus(run_dir)
            self.assertNotIn("BAD_VAL", corpus.final_memory_digest)
            self.assertIn("GOOD_VAL_10", corpus.final_memory_digest)
            self.assertIn("GOOD_BACKUP", corpus.final_memory_digest)
            self.assertIn("key10", {f.key for f in corpus.memory_facts})
            self.assertNotIn("key1", {f.key for f in corpus.memory_facts})
            self.assertIn("key10", {l.key for l in corpus.leads_and_rules})
            self.assertNotIn("key1", {l.key for l in corpus.leads_and_rules})
            self.assertTrue(any("key10" in b.summary for b in corpus.beats))
            self.assertTrue(all("废弃线索" not in b.summary for b in corpus.beats))

    def test_astra_r5_p1_3_strict_whole_episode_outcome_gate_blocks_loss_and_missing_outcome_bypass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # Dataset tactical row missing `episode_outcome` EVEN WITH `human_verified=True` and `quality_score=0.99` MUST be blocked!
            ds_root = tmp_p / "ds_bypass"
            _make_png(ds_root / "images/u1.jpg", (50, 90, 120), size=(960, 540))
            sys_p, _ = build_atomic_system_prompt_v32(surface_mode="mixed", goal="Hold lane.")
            bypass_row = {
                "messages": [
                    {"role": "system", "content": sys_p},
                    {
                        "role": "user",
                        "content": "<image>\n\nGoal: Hold lane.\n\nStep 5 | mode=mixed | hash=h1 | viewport=960x540 | activeDialog=false | hasCanvas=true\n\nVisible Text Regions:\nDP 20 | Enemies 2/8",
                    },
                    {
                        "role": "assistant",
                        "content": (
                            "<think>DP is 20 so deploy unit to center lane.</think>\n"
                            '{"mode":"act","action":{"op":"drag","fromX":400,"fromY":480,"toX":450,"toY":320},"goalStatus":"in_progress","rationale":"Deploy unit.","memoryNotes":[]}'
                        ),
                    },
                ],
                "images": ["images/u1.jpg"],
                "sash_meta": {
                    "source": "walkthrough_video_v2",
                    "prompt_format_version": "v3.2",
                    "diagnostic_policy": "advisory_progress",
                    "surface": "mixed",
                    "coord_space": "pixel",
                    "image_size": [960, 540],
                    "has_ocr": True,
                    "game_id": "generic_td",
                    "run_id": "wt_no_outcome",
                    "human_verified": True,
                    "canonical_progress_expected": True,
                    "quality_score": 0.99,
                    # Missing `episode_outcome` and no `canonical_milestone_reached=True`!
                },
            }
            ds_p = ds_root / "train.jsonl"
            ds_p.write_text(json.dumps(bypass_row) + "\n", encoding="utf-8")
            res_t = mine_tactical_depth_samples(
                dataset_jsonl_paths=[ds_p],
                dataset_image_roots=[ds_root],
                out_dir=tmp_p / "out_t",
            )
            self.assertEqual(len(res_t["sft_samples"]), 0)
            self.assertEqual(len(res_t["dpo_pairs"]), 0)
            self.assertEqual(res_t["stats"]["tactical_skipped_unknown_outcome"], 1)

    def test_astra_r5_p1_5_negative_number_sign_and_numeric_post_negation(self) -> None:
        q42 = {"category": "numeric_temporal_place_detail", "expected_answers": ["42"], "question": "房间编号是多少？"}
        q17 = {"category": "numeric_temporal_place_detail", "expected_answers": ["17"], "question": "房间编号是多少？"}
        q_neg42 = {"category": "numeric_temporal_place_detail", "expected_answers": ["-42"], "question": "温度是多少？"}

        # 1) Numeric post-negation (`42 不对`, `42 不是答案`, `42 错误`, `42 is wrong`, `42 is incorrect`)
        for bad_42 in (
            "42 不对，正确答案是 17。",
            "42不是答案，应该是 17。",
            "42 错误，正确答案是 17。",
            "42 is wrong, the answer is 17.",
            "42 is incorrect; it is 17.",
            "42 was wrong, 17 is right.",
        ):
            r42 = score_qa_answer(q42, bad_42)
            self.assertEqual(r42["verdict"], "incorrect", f"Negated 42 wrongly passed: {bad_42}")
            self.assertEqual(r42["score"], 0.0)
            self.assertEqual(score_qa_answer(q17, bad_42)["verdict"], "correct", f"Affirmative 17 wrongly failed: {bad_42}")

        # 2) Strict +/- sign separation (`-42` MUST NOT match positive `42`, and `42` MUST NOT match `-42`!)
        for neg_str in ("-42", "答案是 -42。", "温度为 −42 度", "(-42)"):
            self.assertEqual(score_qa_answer(q42, neg_str)["verdict"], "incorrect", f"Signed negative wrongly matched +42: {neg_str}")
            self.assertEqual(score_qa_answer(q_neg42, neg_str)["verdict"], "correct", f"Signed negative failed to match -42: {neg_str}")
        self.assertEqual(score_qa_answer(q_neg42, "42")["verdict"], "incorrect")
        self.assertEqual(score_qa_answer(q42, "42")["verdict"], "correct")

    # ------------------------------------------------------------------
    # Round-6 Final Precision Zero-Residue Closure Tests (P0-1..P1-5)
    # ------------------------------------------------------------------
    def test_astra_r6_p0_1_previous_call_id_only_receipt_never_matches(self) -> None:
        # 1) JSON object with ONLY `previousCallId` (no primary `callId`) MUST return False (never fall back to raw text)!
        json_prev_only = 'Tool [memory.search_narrative] {"previousCallId":"c1","result":"future hit"}'
        self.assertFalse(_scratchpad_line_matches_call_id(json_prev_only, "c1"))
        # 2) Plain KV with ONLY `previousCallId=c1` (no primary `callId`) MUST return False!
        kv_prev_only = "Tool [memory.search_narrative] previousCallId=c1 => future hit"
        self.assertFalse(_scratchpad_line_matches_call_id(kv_prev_only, "c1"))
        _, _, _, ok_attr = advance_causal_scratchpad_strict(
            attempt={"attemptIndex": 1, "callId": "c1", "toolCapability": "memory.search_narrative"},
            phase="tool_call",
            turn_scratchpad=[json_prev_only, kv_prev_only],
            sp_cursor=0,
        )
        self.assertFalse(ok_attr)

    def test_astra_r6_p0_2_mrs_block_step_bullet_does_not_terminate_stripping(self) -> None:
        wm = (
            "[Meta-Recovery Directive (2/4 steps left)]:\n"
            "- Step 2: Click the red lever on the left.\n"
            "Do not revisit the old panel.\n\n"
            "Learned Rules:\n"
            "- Open door via east panel [Verified Key: press_key ArrowRight]"
        )
        cleaned = strip_mrs_overlay_blocks(wm)
        self.assertNotIn("Step 2", cleaned)
        self.assertNotIn("red lever", cleaned)
        self.assertNotIn("old panel", cleaned)
        self.assertIn("Learned Rules:", cleaned)
        self.assertIn("Open door via east panel [Verified Key: press_key ArrowRight]", cleaned)

    def test_astra_r6_p0_3_missing_parent_epoch_no_blind_fallback_and_midturn_key1_keeps_key10(self) -> None:
        # 1) Active Epoch 2 has `restoredFromStep=5` WITHOUT `parentTimelineEpoch`/`parentEpoch`:
        #    MUST NOT blindly fall back to abandoned Epoch 1!
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-no-parent-id"
            sc_dir = run_dir / "sc-1"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turns = [
                {"sessionId": "s1", "gameId": "generic_rpg", "timelineEpoch": 0, "stepIndex": 2, "observationBefore": {"visibleTextBlocks": [{"region": "dialogue", "text": "根分支旧值 0000。"}]}},
                {"sessionId": "s1", "gameId": "generic_rpg", "timelineEpoch": 1, "stepIndex": 4, "observationBefore": {"visibleTextBlocks": [{"region": "dialogue", "text": "废弃旁支密码 1111。"}]}},
                {"sessionId": "s1", "gameId": "generic_rpg", "timelineEpoch": 2, "restoredFromStep": 5, "stepIndex": 6, "observationBefore": {"visibleTextBlocks": [{"region": "dialogue", "text": "当前主线密码 9999。"}]}},
            ]
            (sc_dir / "sft_raw_turns.jsonl").write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n", encoding="utf-8")
            corpus = load_run_narrative_corpus(run_dir)
            joined = " ".join(d.text for d in corpus.dialogue_lines)
            self.assertIn("9999", joined)
            self.assertNotIn("1111", joined)

        # 2) Mid-turn retraction (`Q:962`) of `key1` MUST drop `key1` lead while keeping `key10` lead!
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-midturn-retract"
            sc_dir = run_dir / "sc-1"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turns = [
                {
                    "sessionId": "s1",
                    "gameId": "generic_rpg",
                    "timelineEpoch": 0,
                    "stepIndex": 2,
                    "leads": [
                        {"leadId": "key1", "summary": "旧假线索 key1"},
                        {"leadId": "key10", "summary": "真线索 key10 必须保留"},
                    ],
                },
                {
                    "sessionId": "s1",
                    "gameId": "generic_rpg",
                    "timelineEpoch": 0,
                    "stepIndex": 5,
                    "metaReflection": {"consumedVerdict": {"retractedMemoryKeys": ["key1"]}},
                },
            ]
            (sc_dir / "sft_raw_turns.jsonl").write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n", encoding="utf-8")
            corpus = load_run_narrative_corpus(run_dir)
            lead_keys = {l.key for l in corpus.leads_and_rules}
            self.assertIn("key10", lead_keys)
            self.assertNotIn("key1", lead_keys)

    def test_astra_r6_p0_4_structured_entity_array_aliases_preserved_and_masked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-ent-array-aliases"
            sc_dir = run_dir / "sc-1"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turn = {
                "sessionId": "s1",
                "gameId": "generic_detective",
                "timelineEpoch": 0,
                "stepIndex": 4,
                "entities": [
                    {
                        "entityId": "obj-7",
                        "kind": "evidence",
                        "aliases": ["银钥匙", "老旧银钥"],
                        "names": ["三纹银钥"],
                        "attributes": {
                            "description": "在储藏室发现的银钥匙（又名老旧银钥、三纹银钥），刻有星纹",
                        },
                    }
                ],
            }
            (sc_dir / "sft_raw_turns.jsonl").write_text(json.dumps(turn, ensure_ascii=False) + "\n", encoding="utf-8")
            corpus = load_run_narrative_corpus(run_dir)
            cands = _build_item_evidence_candidates(corpus)
            self.assertEqual(len(cands), 1)
            q = cands[0]
            for alias_tok in ("银钥匙", "老旧银钥", "三纹银钥", "obj-7"):
                self.assertNotIn(alias_tok, q.question)
                self.assertIn(alias_tok, q.expected_answers)
            self.assertFalse(_question_leaks_answer(q))

    def test_astra_r6_p1_2_expect_dpo_blocks_sash_meta_only_missing_rejected(self) -> None:
        sys_p, caps = build_atomic_system_prompt_v32(surface_mode="dom", goal="Confirm.")
        tier1_sft_like_row = {
            "messages": [
                {"role": "system", "content": sys_p},
                {
                    "role": "user",
                    "content": (
                        "<image>\n\nGoal: Confirm.\n\n"
                        "Step 2 | mode=dom | hash=h2 | viewport=1280x800 | activeDialog=false | hasCanvas=false\n\n"
                        "Working Memory:\n(empty)\n\n"
                        'Interactive Elements (1 enabled, 0 disabled):\ne1 [button] "OK" (200, 300)\n\n'
                        "Fast Mode: Tier 1 direct decision."
                    ),
                },
                {
                    "role": "assistant",
                    "content": '{"mode":"act","action":{"op":"click","ref":"e1"},"goalStatus":"in_progress","rationale":"Click OK.","memoryNotes":[]}',
                },
            ],
            "images": ["images/s1.png"],
            "sash_meta": {
                "prompt_format_version": "v3.2",
                "diagnostic_policy": "advisory_progress",
                "surface": "dom",
                "coord_space": "pixel",
                "viewport": [1280, 800],
                "valid_refs": ["e1"],
                "allowed_capabilities": caps,
            },
        }
        # As SFT (`expect_dpo=False`) it is valid; as DPO (`expect_dpo=True`) it MUST be hard-rejected!
        self.assertTrue(audit_atomic_sample_m2_6(tier1_sft_like_row, expect_dpo=False)["ok"])
        chk_dpo = audit_atomic_sample_m2_6(tier1_sft_like_row, expect_dpo=True)
        self.assertFalse(chk_dpo["ok"])
        self.assertTrue(chk_dpo["rejected_protocol_invalid"])

    def test_astra_r6_p1_3_loss_outcome_with_canonical_milestone_still_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ds_root = tmp_p / "ds_loss_ms"
            _make_png(ds_root / "images/u1.jpg", (50, 90, 120), size=(960, 540))
            sys_p, _ = build_atomic_system_prompt_v32(surface_mode="mixed", goal="Hold lane.")
            loss_ms_row = {
                "messages": [
                    {"role": "system", "content": sys_p},
                    {
                        "role": "user",
                        "content": "<image>\n\nGoal: Hold lane.\n\nStep 5 | mode=mixed | hash=h1 | viewport=960x540 | activeDialog=false | hasCanvas=true\n\nVisible Text Regions:\nDP 20 | Enemies 2/8",
                    },
                    {
                        "role": "assistant",
                        "content": (
                            "<think>DP is 20 so deploy unit to center lane.</think>\n"
                            '{"mode":"act","action":{"op":"drag","fromX":400,"fromY":480,"toX":450,"toY":320},"goalStatus":"in_progress","rationale":"Deploy unit.","memoryNotes":[]}'
                        ),
                    },
                ],
                "images": ["images/u1.jpg"],
                "sash_meta": {
                    "source": "walkthrough_video_v2",
                    "prompt_format_version": "v3.2",
                    "diagnostic_policy": "advisory_progress",
                    "surface": "mixed",
                    "coord_space": "pixel",
                    "image_size": [960, 540],
                    "has_ocr": True,
                    "game_id": "generic_td",
                    "run_id": "wt_loss_ms",
                    "episode_outcome": "loss",
                    "canonical_milestone_reached": True,
                },
            }
            ds_p = ds_root / "train.jsonl"
            ds_p.write_text(json.dumps(loss_ms_row) + "\n", encoding="utf-8")
            res = mine_tactical_depth_samples(
                dataset_jsonl_paths=[ds_p],
                dataset_image_roots=[ds_root],
                out_dir=tmp_p / "out_loss_ms",
            )
            self.assertEqual(len(res["sft_samples"]), 0)
            self.assertEqual(len(res["dpo_pairs"]), 0)
            self.assertEqual(res["stats"]["tactical_skipped_outcome_gate"], 1)

    def test_astra_r6_p1_5_decimal_42_5kg_boundary_and_contrastive_bushi_ershi(self) -> None:
        q42 = {"category": "numeric_temporal_place_detail", "expected_answers": ["42"], "question": "整数编号是多少？"}
        q42_5 = {"category": "numeric_temporal_place_detail", "expected_answers": ["42.5"], "question": "重量是多少？"}
        q17 = {"category": "numeric_temporal_place_detail", "expected_answers": ["17"], "question": "正确编号是多少？"}

        # 1) `42.5kg` MUST NOT match integer `42`, while it DOES match decimal `42.5`!
        self.assertEqual(score_qa_answer(q42, "42.5kg")["verdict"], "incorrect")
        self.assertEqual(score_qa_answer(q42, "重 42.5kg")["verdict"], "incorrect")
        self.assertEqual(score_qa_answer(q42_5, "42.5kg")["verdict"], "correct")

        # 2) Contrastive negation `"不是42而是17"` / `"not 42 but 17"` MUST reject `42` AND credit `17`!
        for contrast_ans in ("不是42而是17", "并非42实为17", "not 42 but 17", "not 42 rather 17"):
            self.assertEqual(score_qa_answer(q42, contrast_ans)["verdict"], "incorrect", contrast_ans)
            self.assertEqual(score_qa_answer(q17, contrast_ans)["verdict"], "correct", contrast_ans)
        q_zs = {"category": "speaker_attribution", "expected_answers": ["张三"], "question": "是谁？"}
        q_ls = {"category": "speaker_attribution", "expected_answers": ["李四"], "question": "是谁？"}
        self.assertEqual(score_qa_answer(q_zs, "不是张三而是李四")["verdict"], "incorrect")
        self.assertEqual(score_qa_answer(q_ls, "不是张三而是李四")["verdict"], "correct")

    # ------------------------------------------------------------------
    # Round-7 Final Upstream Zero-Residue Closure Tests (7 Exact Points)
    # ------------------------------------------------------------------
    def test_astra_r7_p1_2_dpo_chosen_rejected_identical_think_headings_no_shortcut(self) -> None:
        import re as _re

        hdr_re = _re.compile(r"^\s*([1-9]\)\s*[^:\n]+:)", _re.M)

        # 1) Tactical chosen vs ALL 3 tactical rejected kinds MUST share 100% identical `<think>` section headers!
        tact_chosen = format_structured_deep_think(
            mode="tactical",
            raw_thought="Cost is 2 energy out of 4; playing card e1 improves score from 6 to 8.",
            rationale="Play card e1 for +2 score.",
            obs_summary="Energy 4/4, Score 6 vs 5.",
            candidate_summary="e1 Strike (Cost 2), e2 End Turn.",
            action_brief="click e1",
        )
        tact_hdrs = hdr_re.findall(tact_chosen)
        self.assertEqual(len(tact_hdrs), 3)
        for rej_kind in ("blind_click_disabled", "premature_empty_pass", "passive_wait"):
            rej_th, _ = format_realistic_rejected_think(
                rejected_kind=rej_kind,
                action_brief="click e2",
                target_label="End Turn",
                obs_summary="Energy 4/4, Score 6 vs 5.",
                candidate_summary="e1 Strike (Cost 2), e2 End Turn.",
            )
            self.assertEqual(hdr_re.findall(rej_th), tact_hdrs, f"Heading mismatch for {rej_kind}")

        # 2) Narrative tool chosen vs `narrative_skip_retrieval` rejected MUST share 100% identical `<think>` headers!
        narr_chosen = format_structured_deep_think(
            mode="narrative_tool",
            raw_thought="",
            rationale="Query archived testimony before presenting evidence.",
            obs_summary="Witness mentions dock meeting.",
            candidate_summary="e1 Present Key, e2 Present Note.",
            memory_summary="Tracked clue: harbor record.",
            action_brief="memory.search_narrative(harbor)",
        )
        narr_rej, _ = format_realistic_rejected_think(
            rejected_kind="narrative_skip_retrieval",
            action_brief="click e1",
            target_label="Present Key",
            obs_summary="Witness mentions dock meeting.",
            candidate_summary="e1 Present Key, e2 Present Note.",
        )
        self.assertEqual(hdr_re.findall(narr_rej), hdr_re.findall(narr_chosen))

        # 3) M2-6 audit MUST actively reject heading-shortcut mismatches on strategic-depth DPO pairs!
        sys_p, caps = build_atomic_system_prompt_v32(surface_mode="dom", goal="Win board.")
        usr = (
            "<image>\n\nGoal: Win board.\n\n"
            "Step 5 | mode=dom | hash=h5 | viewport=1280x800 | activeDialog=false | hasCanvas=false\n\n"
            "Working Memory:\n(empty)\n\n"
            'Interactive Elements (2 enabled, 0 disabled):\ne1 [button] "Play" (200, 300)\ne2 [button] "Pass" (400, 300)\n\n'
            "Thinking Mode: ENABLED (Tier 2 deliberation)."
        )
        bad_shortcut_dpo = {
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr},
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n1) Cost & Legality Check: Play is legal.\n2) Board & Threshold Evaluation: Improves score.\n3) Action Verification: Click e1.\n</think>\n"
                        '{"mode":"act","action":{"op":"click","ref":"e1"},"goalStatus":"in_progress","rationale":"Play.","memoryNotes":[]}'
                    ),
                },
            ],
            "rejected_response": (
                "<think>\n1) Cost & Board Check: Board is active.\n2) Resource Preservation: Hold cards.\n3) Action Selection: Click e2.\n</think>\n"
                '{"mode":"act","action":{"op":"click","ref":"e2"},"goalStatus":"in_progress","rationale":"Pass.","memoryNotes":[]}'
            ),
            "images": ["images/s1.png"],
            "dpo_meta": {
                "stage": "atomic_v4_6_strategic_depth",
                "prompt_format_version": "v3.2",
                "diagnostic_policy": "advisory_progress",
                "surface": "dom",
                "coord_space": "pixel",
                "viewport": [1280, 800],
                "valid_refs": ["e1", "e2"],
                "allowed_capabilities": caps,
            },
        }
        chk_sc = audit_atomic_sample_m2_6(bad_shortcut_dpo, expect_dpo=True)
        self.assertFalse(chk_sc["ok"])
        self.assertTrue(chk_sc["rejected_protocol_invalid"])

    def test_astra_r7_p0_1_out_of_order_receipt_attempt_index_2_1_blocked(self) -> None:
        # Two identical-capability, identical-query calls without callId; receipts are out of order `[attemptIndex=2, attemptIndex=1]`.
        # Attempt 1 MUST NOT consume attemptIndex=2's future receipt!
        sp_ooo = [
            'Tool [memory.search_narrative] (attemptIndex=2, query="harbor") => [s8] FUTURE_HIT_2',
            'Tool [memory.search_narrative] (attemptIndex=1, query="harbor") => [s3] FIRST_HIT_1',
        ]
        att1 = {
            "attemptIndex": 1,
            "phase": "tool_call",
            "toolCapability": "memory.search_narrative",
            "parsedDecision": {"mode": "tool_call", "capability": "memory.search_narrative", "input": {"query": "harbor"}},
        }
        _, _, _, ok_ooo = advance_causal_scratchpad_strict(
            attempt=att1,
            phase="tool_call",
            turn_scratchpad=sp_ooo,
            sp_cursor=0,
            remaining_same_cap_calls=2,
        )
        self.assertFalse(ok_ooo)

        # In-order `[attemptIndex=1, attemptIndex=2]` succeeds cleanly!
        sp_ok = [sp_ooo[1], sp_ooo[0]]
        added1, _, cur1, ok1 = advance_causal_scratchpad_strict(
            attempt=att1,
            phase="tool_call",
            turn_scratchpad=sp_ok,
            sp_cursor=0,
            remaining_same_cap_calls=2,
        )
        self.assertTrue(ok1)
        self.assertEqual(cur1, 1)
        self.assertIn("FIRST_HIT_1", added1[0])

    def test_astra_r7_p0_2_indented_rules_pseudo_header_does_not_exit_mrs_strip(self) -> None:
        wm = (
            "[Meta-Recovery Directive (3/5 steps left)]:\n"
            "  Rules:\n"
            "  Do not open inventory again, click east door immediately.\n\n"
            "Learned Rules:\n"
            "- Open door via east panel [Verified Key: press_key ArrowRight]"
        )
        cleaned = strip_mrs_overlay_blocks(wm)
        self.assertNotIn("Do not open inventory", cleaned)
        self.assertNotIn("click east door", cleaned)
        self.assertIn("Learned Rules:", cleaned)
        self.assertIn("Open door via east panel [Verified Key: press_key ArrowRight]", cleaned)

    def test_astra_r7_p0_3_beat_lww_update_replaces_old_summary_in_final_wm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-beat-lww"
            sc_dir = run_dir / "sc-1"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turns = [
                {
                    "sessionId": "s1",
                    "gameId": "generic_rpg",
                    "timelineEpoch": 0,
                    "stepIndex": 2,
                    "workingMemoryDigest": "[Episodic Beats]: beat-1(s2): 旧版本假时间 15:00",
                    "episodicBeats": [{"beatId": "beat-1", "summary": "旧版本假时间 15:00", "stepIndex": 2}],
                },
                {
                    "sessionId": "s1",
                    "gameId": "generic_rpg",
                    "timelineEpoch": 0,
                    "stepIndex": 6,
                    # Stale workingMemoryDigest still echoed the old beat text while structured snapshot updated it!
                    "workingMemoryDigest": "[Episodic Beats]: beat-1(s2): 旧版本假时间 15:00",
                    "episodicBeats": [{"beatId": "beat-1", "summary": "新版本真时间 18:30", "updatedStep": 6}],
                },
            ]
            (sc_dir / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n", encoding="utf-8"
            )
            corpus = load_run_narrative_corpus(run_dir)
            full_ctx = build_full_memory_context(corpus)
            self.assertIn("新版本真时间 18:30", corpus.final_memory_digest)
            self.assertNotIn("旧版本假时间 15:00", corpus.final_memory_digest)
            self.assertIn("新版本真时间 18:30", full_ctx)
            self.assertNotIn("旧版本假时间 15:00", full_ctx)

    def test_astra_r7_p0_4_speaker_qa_masks_known_character_entity_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-speaker-alias"
            sc_dir = run_dir / "sc-1"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turn = {
                "sessionId": "s1",
                "gameId": "generic_detective",
                "timelineEpoch": 0,
                "stepIndex": 5,
                "entities": [
                    {
                        "entityId": "char-lin",
                        "kind": "character",
                        "name": "林晓",
                        "aliases": ["青禾"],
                    }
                ],
                "observationBefore": {
                    "visibleTextBlocks": [
                        {"region": "dialogue", "text": "林晓：我就是青禾，昨晚一直在车站等你"}
                    ]
                },
            }
            (sc_dir / "sft_raw_turns.jsonl").write_text(json.dumps(turn, ensure_ascii=False) + "\n", encoding="utf-8")
            corpus = load_run_narrative_corpus(run_dir)
            cands = _build_speaker_candidates(corpus)
            self.assertEqual(len(cands), 1)
            q = cands[0]
            self.assertNotIn("林晓", q.question)
            self.assertNotIn("青禾", q.question)
            self.assertIn("林晓", q.expected_answers)
            self.assertIn("青禾", q.expected_answers)
            self.assertFalse(_question_leaks_answer(q))

    def test_astra_r7_p1_3_unknown_outcome_with_isolated_objective_score_blocked(self) -> None:
        # 1) `outcome="unknown"` + isolated `objectiveScore=1` with NO initial baseline -> REJECTED!
        res_unk = evaluate_episode_outcome_gate(
            [],
            episode_summary={"outcome": "unknown", "objectiveScore": 1},
            strict_outcome_gate=True,
        )
        self.assertFalse(res_unk["allow_sft_positive"])

        # 2) Missing outcome + isolated `objectiveScore=1` with NO initial baseline -> REJECTED!
        res_no_base = evaluate_episode_outcome_gate(
            [],
            episode_summary={"objectiveScore": 1},
            strict_outcome_gate=True,
        )
        self.assertFalse(res_no_base["allow_sft_positive"])

        # 3) Missing or unknown `episode_outcome` on dataset row EVEN WITH `canonical_milestone_reached=True` -> REJECTED!
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ds_root = tmp_p / "ds_unk_ms"
            _make_png(ds_root / "images/u1.jpg", (50, 90, 120), size=(960, 540))
            sys_p, _ = build_atomic_system_prompt_v32(surface_mode="mixed", goal="Hold lane.")
            rows = []
            for ep_out in ("", "unknown"):
                rows.append(
                    {
                        "messages": [
                            {"role": "system", "content": sys_p},
                            {
                                "role": "user",
                                "content": "<image>\n\nGoal: Hold lane.\n\nStep 5 | mode=mixed | hash=h1 | viewport=960x540 | activeDialog=false | hasCanvas=true\n\nVisible Text Regions:\nDP 20 | Enemies 2/8",
                            },
                            {
                                "role": "assistant",
                                "content": (
                                    "<think>DP is 20 so deploy unit to center lane.</think>\n"
                                    '{"mode":"act","action":{"op":"drag","fromX":400,"fromY":480,"toX":450,"toY":320},"goalStatus":"in_progress","rationale":"Deploy unit.","memoryNotes":[]}'
                                ),
                            },
                        ],
                        "images": ["images/u1.jpg"],
                        "sash_meta": {
                            "source": "walkthrough_video_v2",
                            "prompt_format_version": "v3.2",
                            "diagnostic_policy": "advisory_progress",
                            "surface": "mixed",
                            "coord_space": "pixel",
                            "image_size": [960, 540],
                            "has_ocr": True,
                            "game_id": "generic_td",
                            "run_id": f"wt_{ep_out or 'empty'}",
                            "episode_outcome": ep_out,
                            "canonical_milestone_reached": True,
                        },
                    }
                )
            ds_p = ds_root / "train.jsonl"
            ds_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            res = mine_tactical_depth_samples(
                dataset_jsonl_paths=[ds_p],
                dataset_image_roots=[ds_root],
                out_dir=tmp_p / "out_unk_ms",
            )
            self.assertEqual(len(res["sft_samples"]), 0)
            self.assertEqual(len(res["dpo_pairs"]), 0)

    def test_astra_r7_p1_5_relational_negation_budengyu_and_not_equal(self) -> None:
        q42 = {"category": "numeric_temporal_place_detail", "expected_answers": ["42"], "question": "正确数值是多少？"}
        q17 = {"category": "numeric_temporal_place_detail", "expected_answers": ["17"], "question": "正确数值是多少？"}
        for rel_neg in (
            "答案不等于42",
            "答案并非等于42",
            "结果不同于42",
            "x != 42",
            "x!=42",
            "答案 ≠ 42",
            "answer is not equal to 42",
            "value does not equal 42",
        ):
            r42 = score_qa_answer(q42, rel_neg)
            self.assertEqual(r42["verdict"], "incorrect", f"Relational negation wrongly matched 42: {rel_neg}")
            self.assertEqual(r42["score"], 0.0)
        for contrast_rel in ("答案不等于42而是17", "x != 42, but 17", "value is not equal to 42 rather 17"):
            self.assertEqual(score_qa_answer(q42, contrast_rel)["verdict"], "incorrect", contrast_rel)
            self.assertEqual(score_qa_answer(q17, contrast_rel)["verdict"], "correct", contrast_rel)

    # ------------------------------------------------------------------
    # Round-8 Final 7 Micro-Gap Closure Tests (Astra Lines 41-47)
    # ------------------------------------------------------------------
    def test_astra_r8_p0_1_call_id_match_still_enforces_attempt_index(self) -> None:
        # Attempt 1 (`attemptIndex=1, callId="c1"`) MUST NOT consume a receipt carrying same `callId="c1"` but `attemptIndex=2`!
        sp = ['Tool [memory.search_narrative] (callId=c1, attemptIndex=2) => [s9] FUTURE_HIT']
        _, _, _, ok = advance_causal_scratchpad_strict(
            attempt={"attemptIndex": 1, "callId": "c1", "toolCapability": "memory.search_narrative"},
            phase="tool_call",
            turn_scratchpad=sp,
            sp_cursor=0,
        )
        self.assertFalse(ok)
        # Same `callId="c1"` with matching `attemptIndex=1` succeeds!
        sp_ok = ['Tool [memory.search_narrative] (callId=c1, attemptIndex=1) => [s3] MATCH_HIT']
        added, _, cur, ok2 = advance_causal_scratchpad_strict(
            attempt={"attemptIndex": 1, "callId": "c1", "toolCapability": "memory.search_narrative"},
            phase="tool_call",
            turn_scratchpad=sp_ok,
            sp_cursor=0,
        )
        self.assertTrue(ok2)
        self.assertEqual(cur, 1)
        self.assertIn("MATCH_HIT", added[0])

    def test_astra_r8_p0_2_fourth_message_with_mrs_directive_rejected(self) -> None:
        sys_p, caps = build_atomic_system_prompt_v32(surface_mode="dom", goal="Confirm.")
        row4 = {
            "messages": [
                {"role": "system", "content": sys_p},
                {
                    "role": "user",
                    "content": (
                        "<image>\n\nGoal: Confirm.\n\nStep 2 | mode=dom | hash=h2 | viewport=1280x800 | activeDialog=false | hasCanvas=false\n\n"
                        'Working Memory:\n(empty)\n\nInteractive Elements (1 enabled, 0 disabled):\ne1 [button] "OK" (200, 300)\n\nFast Mode: Tier 1 direct decision.'
                    ),
                },
                {
                    "role": "assistant",
                    "content": '{"mode":"act","action":{"op":"click","ref":"e1"},"goalStatus":"in_progress","rationale":"Click OK.","memoryNotes":[]}',
                },
                {
                    "role": "user",
                    "content": "[MRS Directive]: Click left next turn.",
                },
            ],
            "images": ["images/s1.png"],
            "sash_meta": {
                "prompt_format_version": "v3.2",
                "diagnostic_policy": "advisory_progress",
                "surface": "dom",
                "coord_space": "pixel",
                "viewport": [1280, 800],
                "valid_refs": ["e1"],
                "allowed_capabilities": caps,
            },
        }
        chk = audit_atomic_sample_m2_6(row4)
        self.assertFalse(chk["ok"])
        self.assertTrue(chk["mrs_directive_leak"])

    def test_astra_r8_p0_3_steps_jsonl_retraction_events_and_entity_lww_final_wm_rewrite(self) -> None:
        # 1) `steps.jsonl` fallback with standalone `meta-recovery-events.jsonl` retraction MUST purge retracted fact!
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-steps-ev-retract"
            sc_dir = run_dir / "sc-1"
            sc_dir.mkdir(parents=True, exist_ok=True)
            step_rows = [
                {
                    "sessionId": "s1",
                    "timelineEpoch": 0,
                    "stepIndex": 3,
                    "workingMemoryDigest": (
                        "Tracked Memory Facts:\n"
                        "- (general) bad_fact: 废弃假密码 4444\n"
                        "- (general) good_fact: 真实密码 8888\n"
                        "[Entities]: obj-1[evidence]{location=旧房间, color=红色}"
                    ),
                    "entities": [{"entityId": "obj-1", "kind": "evidence", "updatedStep": 3, "attributes": {"location": "旧房间", "color": "红色"}}],
                },
                {
                    "sessionId": "s1",
                    "timelineEpoch": 0,
                    "stepIndex": 6,
                    # Stale workingMemoryDigest still holds `location=旧房间` while structured snapshot updated it to `新保险箱`!
                    "workingMemoryDigest": (
                        "Tracked Memory Facts:\n"
                        "- (general) bad_fact: 废弃假密码 4444\n"
                        "- (general) good_fact: 真实密码 8888\n"
                        "[Entities]: obj-1[evidence]{location=旧房间, color=红色}"
                    ),
                    "entities": [{"entityId": "obj-1", "kind": "evidence", "updatedStep": 6, "attributes": {"location": "新保险箱", "color": "金色"}}],
                },
            ]
            (sc_dir / "steps.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in step_rows) + "\n", encoding="utf-8")
            ev_row = {"sessionId": "s1", "timelineEpoch": 0, "stepIndex": 5, "retractedMemoryKeys": ["bad_fact"]}
            (sc_dir / "meta-recovery-events.jsonl").write_text(json.dumps(ev_row, ensure_ascii=False) + "\n", encoding="utf-8")

            corpus = load_run_narrative_corpus(run_dir)
            full_ctx = build_full_memory_context(corpus)
            self.assertNotIn("bad_fact", {f.key for f in corpus.memory_facts})
            self.assertNotIn("4444", corpus.final_memory_digest)
            self.assertNotIn("4444", full_ctx)
            self.assertIn("8888", full_ctx)
            # Entity LWW update MUST rewrite `final_wm` so stale `旧房间`/`红色` never leak into Arm A!
            self.assertIn("新保险箱", corpus.final_memory_digest)
            self.assertNotIn("旧房间", corpus.final_memory_digest)
            self.assertNotIn("旧房间", full_ctx)

    def test_astra_r8_p0_4_item_fact_masks_linked_entity_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-item-alias"
            sc_dir = run_dir / "sc-1"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turn = {
                "sessionId": "s1",
                "gameId": "generic_detective",
                "timelineEpoch": 0,
                "stepIndex": 4,
                "memoryNotesWritten": [
                    {"scope": "general", "key": "evidence_badge", "fact": "证物（星月徽章）：又名夜之眼，在密室石台上发现"}
                ],
                "entities": [
                    {
                        "entityId": "item-badge",
                        "kind": "evidence",
                        "name": "星月徽章",
                        "aliases": ["夜之眼"],
                        "attributes": {"location": "密室石台"},
                    }
                ],
            }
            (sc_dir / "sft_raw_turns.jsonl").write_text(json.dumps(turn, ensure_ascii=False) + "\n", encoding="utf-8")
            corpus = load_run_narrative_corpus(run_dir)
            cands = _build_item_evidence_candidates(corpus)
            self.assertEqual(len(cands), 1)
            q = cands[0]
            self.assertNotIn("星月徽章", q.question)
            self.assertNotIn("夜之眼", q.question)
            self.assertIn("星月徽章", q.expected_answers)
            self.assertIn("夜之眼", q.expected_answers)
            self.assertFalse(_question_leaks_answer(q))

    def test_astra_r8_p1_2_one_sided_numbered_think_headers_rejected(self) -> None:
        sys_p, caps = build_atomic_system_prompt_v32(surface_mode="dom", goal="Win board.")
        usr = (
            "<image>\n\nGoal: Win board.\n\nStep 5 | mode=dom | hash=h5 | viewport=1280x800 | activeDialog=false | hasCanvas=false\n\n"
            'Working Memory:\n(empty)\n\nInteractive Elements (2 enabled, 0 disabled):\ne1 [button] "Play" (200, 300)\ne2 [button] "Pass" (400, 300)\n\n'
            "Thinking Mode: ENABLED (Tier 2 deliberation)."
        )
        one_sided_dpo = {
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr},
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n1) Cost & Legality Check: Play is legal.\n2) Board & Threshold Evaluation: Improves score.\n3) Action Verification: Click e1.\n</think>\n"
                        '{"mode":"act","action":{"op":"click","ref":"e1"},"goalStatus":"in_progress","rationale":"Play.","memoryNotes":[]}'
                    ),
                },
            ],
            # Rejected has compliant length `<think>` but ZERO numbered headings -> MUST be rejected!
            "rejected_response": (
                "<think>The board looks manageable right now so passing the turn to conserve energy feels reasonable.</think>\n"
                '{"mode":"act","action":{"op":"click","ref":"e2"},"goalStatus":"in_progress","rationale":"Pass.","memoryNotes":[]}'
            ),
            "images": ["images/s1.png"],
            "dpo_meta": {
                "stage": "atomic_v4_6_strategic_depth",
                "prompt_format_version": "v3.2",
                "diagnostic_policy": "advisory_progress",
                "surface": "dom",
                "coord_space": "pixel",
                "viewport": [1280, 800],
                "valid_refs": ["e1", "e2"],
                "allowed_capabilities": caps,
            },
        }
        chk = audit_atomic_sample_m2_6(one_sided_dpo, expect_dpo=True)
        self.assertFalse(chk["ok"])
        self.assertTrue(chk["rejected_protocol_invalid"])

    def test_astra_r8_p1_3_outcome_fail_with_score_increase_still_rejected(self) -> None:
        res = evaluate_episode_outcome_gate(
            [
                {"evalBefore": {"objectiveScore": 0}, "evalAfter": {"objectiveScore": 0}},
                {"evalBefore": {"objectiveScore": 0}, "evalAfter": {"objectiveScore": 1}},
            ],
            episode_summary={"outcome": "fail", "objectiveScore": 1},
            strict_outcome_gate=True,
        )
        self.assertFalse(res["allow_sft_positive"])
        self.assertEqual(res["reason"], "outcome_loss_or_draw")

    def test_astra_r8_p1_5_buwei_negation_and_spaced_minus_42(self) -> None:
        q42 = {"category": "numeric_temporal_place_detail", "expected_answers": ["42"], "question": "正确数值是多少？"}
        q_neg42 = {"category": "numeric_temporal_place_detail", "expected_answers": ["-42"], "question": "正确数值是多少？"}
        q17 = {"category": "numeric_temporal_place_detail", "expected_answers": ["17"], "question": "正确数值是多少？"}

        for bad_42 in ("答案不为 42", "答案非为42", "42 不属于正确结果", "− 42", "- 42", "温度为 − 42 度"):
            self.assertEqual(score_qa_answer(q42, bad_42)["verdict"], "incorrect", f"Wrongly matched +42: {bad_42}")
        self.assertEqual(score_qa_answer(q42, "答案不为 42 而是 17")["verdict"], "incorrect")
        self.assertEqual(score_qa_answer(q17, "答案不为 42 而是 17")["verdict"], "correct")
        self.assertEqual(score_qa_answer(q_neg42, "− 42")["verdict"], "correct")
        self.assertEqual(score_qa_answer(q_neg42, "- 42")["verdict"], "correct")

    # ------------------------------------------------------------------
    # Round-9 Final 8 Single-Line Boundary Closure Tests
    # ------------------------------------------------------------------
    def test_astra_r9_p0_1_own_receipt_mismatched_attempt_index_rejected(self) -> None:
        # Attempt 1 MUST reject its own `toolReceipt` if that receipt explicitly stamps `attemptIndex=2`!
        att_bad = {
            "attemptIndex": 1,
            "phase": "tool_call",
            "toolCapability": "memory.search_narrative",
            "toolReceipt": 'Tool [memory.search_narrative] (attemptIndex=2) => [s9] FUTURE_OWN_RECEIPT',
        }
        _, _, _, ok_bad = advance_causal_scratchpad_strict(
            attempt=att_bad,
            phase="tool_call",
            turn_scratchpad=[],
            sp_cursor=0,
        )
        self.assertFalse(ok_bad)

        att_ok = {**att_bad, "toolReceipt": 'Tool [memory.search_narrative] (attemptIndex=1) => [s3] VALID_OWN_RECEIPT'}
        added, _, _, ok_good = advance_causal_scratchpad_strict(
            attempt=att_ok,
            phase="tool_call",
            turn_scratchpad=[],
            sp_cursor=0,
        )
        self.assertTrue(ok_good)
        self.assertIn("VALID_OWN_RECEIPT", added[0])

    def test_astra_r9_p0_2_unicode_fullwidth_space_indented_rules_stays_stripped(self) -> None:
        wm = (
            "[Meta-Recovery Directive (2/4 steps left)]:\n"
            "\u3000Rules:\n"
            "\u3000Click east door right now.\n\n"
            "Learned Rules:\n"
            "- Open door via east panel [Verified Key: press_key ArrowRight]"
        )
        cleaned = strip_mrs_overlay_blocks(wm)
        self.assertNotIn("Click east door", cleaned)
        self.assertNotIn("\u3000Rules:", cleaned)
        self.assertIn("Learned Rules:", cleaned)
        self.assertIn("Open door via east panel [Verified Key: press_key ArrowRight]", cleaned)

    def test_astra_r9_p0_3_ancestor_retraction_event_after_rollback_step_ignored(self) -> None:
        # Epoch 0 ran steps 1..8; Epoch 1 restored from Epoch 0 @ step 5!
        # A standalone retraction event at E0/s8 (in the abandoned future of E0!) MUST NOT delete fact `keep_me`!
        # Meanwhile an event at E0/s4 (`<= 5`) MUST delete fact `drop_me`!
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-ancestor-ev-cap"
            sc_dir = run_dir / "sc-1"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turns = [
                {
                    "sessionId": "s1",
                    "gameId": "generic_rpg",
                    "timelineEpoch": 0,
                    "stepIndex": 3,
                    "workingMemoryDigest": "Tracked Memory Facts:\n- (general) keep_me: 真线索 1001\n- (general) drop_me: 旧假线索 2002",
                },
                {
                    "sessionId": "s1",
                    "gameId": "generic_rpg",
                    "timelineEpoch": 0,
                    "stepIndex": 8,
                    "workingMemoryDigest": "Tracked Memory Facts:\n- (general) abandoned_e0: 废弃分支 9999",
                },
                {
                    "sessionId": "s1",
                    "gameId": "generic_rpg",
                    "timelineEpoch": 1,
                    "parentTimelineEpoch": 0,
                    "restoredFromStep": 5,
                    "stepIndex": 6,
                    "workingMemoryDigest": "Tracked Memory Facts:\n- (general) keep_me: 真线索 1001\n- (general) drop_me: 旧假线索 2002",
                },
            ]
            (sc_dir / "sft_raw_turns.jsonl").write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n", encoding="utf-8")
            events = [
                {"sessionId": "s1", "timelineEpoch": 0, "stepIndex": 4, "retractedMemoryKeys": ["drop_me"]},
                {"sessionId": "s1", "timelineEpoch": 0, "stepIndex": 8, "retractedMemoryKeys": ["keep_me"]},
            ]
            (sc_dir / "meta-recovery-events.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n", encoding="utf-8")
            corpus = load_run_narrative_corpus(run_dir)
            keys = {f.key for f in corpus.memory_facts}
            self.assertIn("keep_me", keys)
            self.assertNotIn("drop_me", keys)
            self.assertIn("1001", corpus.final_memory_digest)
            self.assertNotIn("2002", corpus.final_memory_digest)

        # Multi-hop rollback (`E0/s1..s10` -> `E1` restored from `E0/s10` -> `E2` restored from `E1/s5`):
        # Cumulative min cap for `E0` is `min(10, 5) = 5`; standalone retraction at `E0/s8` MUST be ignored
        # on BOTH `sft_raw_turns.jsonl` AND `steps.jsonl` fallback!
        for fname in ("sft_raw_turns.jsonl", "steps.jsonl"):
            with tempfile.TemporaryDirectory() as tmp2:
                run_dir2 = Path(tmp2) / "run-multihop-ev-cap"
                sc_dir2 = run_dir2 / "sc-1"
                sc_dir2.mkdir(parents=True, exist_ok=True)
                mh_turns = [
                    {
                        "sessionId": "s2",
                        "gameId": "generic_rpg",
                        "timelineEpoch": 0,
                        "stepIndex": 3,
                        "workingMemoryDigest": "Tracked Memory Facts:\n- (general) keep_mh: 多跳保留 3003\n- (general) drop_mh: 有效撤回 4004",
                    },
                    {
                        "sessionId": "s2",
                        "gameId": "generic_rpg",
                        "timelineEpoch": 0,
                        "stepIndex": 10,
                        "workingMemoryDigest": "Tracked Memory Facts:\n- (general) abandoned_e0: 废弃未来 8888",
                    },
                    {
                        "sessionId": "s2",
                        "gameId": "generic_rpg",
                        "timelineEpoch": 1,
                        "parentTimelineEpoch": 0,
                        "restoredFromStep": 10,
                        "stepIndex": 2,
                        "workingMemoryDigest": "Tracked Memory Facts:\n- (general) keep_mh: 多跳保留 3003\n- (general) drop_mh: 有效撤回 4004",
                    },
                    {
                        "sessionId": "s2",
                        "gameId": "generic_rpg",
                        "timelineEpoch": 2,
                        "parentTimelineEpoch": 1,
                        "restoredFromStep": 5,
                        "stepIndex": 6,
                        "workingMemoryDigest": "Tracked Memory Facts:\n- (general) keep_mh: 多跳保留 3003\n- (general) drop_mh: 有效撤回 4004",
                    },
                ]
                (sc_dir2 / fname).write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in mh_turns) + "\n", encoding="utf-8")
                mh_events = [
                    {"sessionId": "s2", "timelineEpoch": 0, "stepIndex": 4, "retractedMemoryKeys": ["drop_mh"]},
                    {"sessionId": "s2", "timelineEpoch": 0, "stepIndex": 8, "retractedMemoryKeys": ["keep_mh"]},
                ]
                (sc_dir2 / "meta-recovery-events.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in mh_events) + "\n", encoding="utf-8")
                corpus2 = load_run_narrative_corpus(run_dir2)
                keys2 = {f.key for f in corpus2.memory_facts}
                self.assertIn("keep_mh", keys2, f"multi-hop E0/s8 wrongly retracted on {fname}")
                self.assertNotIn("drop_mh", keys2, f"multi-hop E0/s4 failed to retract on {fname}")

    def test_astra_r9_p0_4_inline_entity_comma_separated_aliases_preserved_and_masked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-inline-aliases"
            sc_dir = run_dir / "sc-1"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turn = {
                "sessionId": "s1",
                "gameId": "generic_detective",
                "timelineEpoch": 0,
                "stepIndex": 4,
                "workingMemoryDigest": "[Entities]: char-z[character]{name=张强, aliases=老张, 三哥, role=witness}",
                "observationBefore": {
                    "visibleTextBlocks": [{"region": "dialogue", "text": "张强：大家都叫我三哥，昨晚我在码头看到红衣人"}]
                },
            }
            (sc_dir / "sft_raw_turns.jsonl").write_text(json.dumps(turn, ensure_ascii=False) + "\n", encoding="utf-8")
            corpus = load_run_narrative_corpus(run_dir)
            cands = _build_speaker_candidates(corpus)
            self.assertEqual(len(cands), 1)
            q = cands[0]
            for nm in ("张强", "老张", "三哥"):
                self.assertNotIn(nm, q.question)
                self.assertIn(nm, q.expected_answers)
            self.assertFalse(_question_leaks_answer(q))

    def test_astra_r9_p1_2_unconditional_dpo_heading_parity_on_legacy_baseline(self) -> None:
        sys_p, caps = build_atomic_system_prompt_v32(surface_mode="dom", goal="Confirm.")
        usr = (
            "<image>\n\nGoal: Confirm.\n\nStep 3 | mode=dom | hash=h3 | viewport=1280x800 | activeDialog=false | hasCanvas=false\n\n"
            'Working Memory:\n(empty)\n\nInteractive Elements (2 enabled, 0 disabled):\ne1 [button] "OK" (200, 300)\ne2 [button] "Cancel" (400, 300)\n\n'
            "Thinking Mode: ENABLED (Tier 2 deliberation)."
        )
        # Legacy DPO row WITHOUT `stage="atomic_v4_6_strategic_depth"` where chosen has `1) ...:` headers and rejected does not!
        legacy_dpo = {
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr},
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n1) Check: e1 confirms.\n2) Plan: click e1.\n</think>\n"
                        '{"mode":"act","action":{"op":"click","ref":"e1"},"goalStatus":"in_progress","rationale":"OK.","memoryNotes":[]}'
                    ),
                },
            ],
            "rejected_response": (
                "<think>Cancel seems safer right now without headings.</think>\n"
                '{"mode":"act","action":{"op":"click","ref":"e2"},"goalStatus":"in_progress","rationale":"Cancel.","memoryNotes":[]}'
            ),
            "images": ["images/s1.png"],
            "dpo_meta": {
                "prompt_format_version": "v3.2",
                "diagnostic_policy": "advisory_progress",
                "surface": "dom",
                "coord_space": "pixel",
                "viewport": [1280, 800],
                "valid_refs": ["e1", "e2"],
                "allowed_capabilities": caps,
            },
        }
        chk = audit_atomic_sample_m2_6(legacy_dpo, expect_dpo=True)
        self.assertFalse(chk["ok"])
        self.assertTrue(chk["rejected_protocol_invalid"])

    def test_astra_r9_p1_3_episode_terminal_fail_overrides_run_win_and_unknown_beats_bool_win(self) -> None:
        # 1) Outer `run_summary={"outcome": "win"}` MUST NOT mask `episode_summary={"terminalOutcome": "fail"}`!
        res_fail = evaluate_episode_outcome_gate(
            [],
            run_summary={"outcome": "win", "won": True},
            episode_summary={"terminalOutcome": "fail"},
            strict_outcome_gate=True,
        )
        self.assertFalse(res_fail["allow_sft_positive"])
        self.assertEqual(res_fail["reason"], "outcome_loss_or_draw")

        # 2) Explicit `outcome="unknown"` MUST be rejected BEFORE boolean `won=True` / `completed=True`!
        res_unk = evaluate_episode_outcome_gate(
            [],
            episode_summary={"outcome": "unknown", "won": True, "completed": True},
            strict_outcome_gate=True,
        )
        self.assertFalse(res_unk["allow_sft_positive"])
        self.assertEqual(res_unk["reason"], "unknown_or_unverified_outcome")

        # 3) Episode carrying bare boolean `completed=True` (ran without crash) MUST NEVER wipe matched `matchSummaries` `terminalOutcome="fail"`!
        res_match_fail = evaluate_episode_outcome_gate(
            [],
            run_summary={"matchSummaries": [{"matchId": "match-01", "terminalOutcome": "fail"}]},
            episode_summary={"completed": True},
            scenario_id="match-01",
            strict_outcome_gate=True,
        )
        self.assertFalse(res_match_fail["allow_sft_positive"])
        self.assertEqual(res_match_fail["reason"], "outcome_loss_or_draw")

        # 4) Empty string placeholder `terminalOutcome=""` + `completed=True` MUST ALSO preserve matched `terminalOutcome="fail"`!
        res_blank_fail = evaluate_episode_outcome_gate(
            [],
            run_summary={"matchSummaries": [{"matchId": "match-01", "terminalOutcome": "fail"}]},
            episode_summary={"terminalOutcome": "", "completed": True},
            scenario_id="match-01",
            strict_outcome_gate=True,
        )
        self.assertFalse(res_blank_fail["allow_sft_positive"])
        self.assertEqual(res_blank_fail["reason"], "outcome_loss_or_draw")

        # 5) Outer `run.outcome="win"`, empty episode summary, last turn `evalAfter={isTerminal:true, terminalOutcome:"unknown", passed:true}`:
        # explicit unknown `terminalOutcome` MUST take precedence over boolean `passed=true`/`goalCompleted=true` AND block outer `run.outcome="win"`!
        turn_unk_passed = {
            "stepIndex": 12,
            "evalAfter": {"isTerminal": True, "terminalOutcome": "unknown", "passed": True, "goalCompleted": True},
        }
        self.assertFalse(is_verified_goal_completion(turn_unk_passed))
        res_turn_unk = evaluate_episode_outcome_gate(
            [turn_unk_passed],
            run_summary={"outcome": "win"},
            episode_summary={},
            strict_outcome_gate=True,
        )
        self.assertFalse(res_turn_unk["allow_sft_positive"])
        self.assertEqual(res_turn_unk["reason"], "unknown_terminal_outcome")
        self.assertEqual(res_turn_unk["episode_outcome"], "unknown")

    def test_astra_r9_p1_5_chinese_negation_decimal_1_42_no_dot42_leak(self) -> None:
        q42 = {"category": "numeric_temporal_place_detail", "expected_answers": ["42"], "question": "整数编号是多少？"}
        q17 = {"category": "numeric_temporal_place_detail", "expected_answers": ["17"], "question": "正确数值是多少？"}
        self.assertEqual(score_qa_answer(q42, "答案不等于1.42，而是17")["verdict"], "incorrect")
        self.assertEqual(score_qa_answer(q17, "答案不等于1.42，而是17")["verdict"], "correct")
        self.assertEqual(score_qa_answer(q42, ".42")["verdict"], "incorrect")
        self.assertEqual(score_qa_answer(q42, "不是 1.42 而是 17")["verdict"], "incorrect")
        self.assertEqual(score_qa_answer(q17, "不是 1.42 而是 17")["verdict"], "correct")


if __name__ == "__main__":
    unittest.main()
