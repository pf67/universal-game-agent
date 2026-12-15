"""Synthetic, CPU-only tests of wave collection and disk verification."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from flywheel.exporter.v46_bundle_assembler import _read_jsonl, _write_jsonl
from flywheel.exporter.v47_bundle_assembler import holdout_patterns
from flywheel.harvest_waves import harvest_waves
from flywheel.v48_dryrun import _STAGING, _audit_wave_evidence, _historical_extras, run_dryrun
from test_v47_bundle_assembler import _make_v32_sample, _write_unique_png


class TestWaveHarvest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.wave = self.root / "wave"
        self.match = self.wave / "g9-example" / "match-01"
        self.match.mkdir(parents=True)
        self.path = self.match / "sft_raw_turns.jsonl"

    def turn(self, step=1, before=40, after=120):
        for shade in (before, after):
            Image.new("RGB", (64, 40), (shade,) * 3).save(self.match / f"{shade}.png")
        dec = {"mode": "act", "action": {"op": "click", "x": 25, "y": 18},
               "goalStatus": "in_progress", "memoryNotes": [], "rationale": "Advance the current panel."}
        system = '{"mode":"tool_call","capability":"epistemic.consult|epistemic.search"}'
        return {
            "gameId": "generic_rpg", "sessionId": "session-a", "stepIndex": step,
            "uiChanged": before != after, "canonicalProgress": True, "dispatched": True, "receiptClosed": True,
            "observationBefore": {"surfaceMode": "pixel", "viewport": {"width": 64, "height": 40}},
            "observationAfter": {}, "beforeScreenshotPath": f"{before}.png", "afterScreenshotPath": f"{after}.png",
            "normalizedAction": {"op": "click", "x": 390, "y": 450 + step % 2},
            "chosenPayload": {"action": dec["action"]},
            "llmAttempts": [{"phase": "accepted_act", "attemptIndex": 1, "rawOutput": json.dumps(dec),
                             "systemPrompt": system, "userPrompt": f"Step {step} | inspect the panel",
                             "attachedImageCount": 1}],
        }

    def harvest(self, turns):
        _write_jsonl(self.path, turns)
        rows, (report,) = harvest_waves([self.wave])
        return rows, report

    def decisions(self):
        good, bad = self.turn(1), self.turn(2, 40, 40)
        for t, x in ((good, 25), (bad, 11)):
            t.update(promptFormatVersion="v3.2", effectiveGoal="Open the panel",
                     metaReflection={"semanticOutcomeTag": "advanced" if t is good else "no_effect"},
                     progressClassification="canonical_progress" if t is good else "no_surface_change",
                     canonicalProgress=t is good, workingMemoryDigest="same objective")
            t["observationBefore"]["layerV2"] = {"sceneKey": "panel"}
            a = t["llmAttempts"][0]
            record = json.loads(a["rawOutput"])
            record["action"]["x"] = x
            record["rationale"] = f"Select option at position {x}."
            t["chosenPayload"]["action"] = record["action"]
            t["normalizedAction"] = {"op": "click", "x": round(1000*x/64), "y": 450}
            a["rawOutput"] = json.dumps(record)
        return good, bad

    def test_exact_observed_pair_provenance_and_no_amplification(self):
        good, bad = self.decisions()
        rows, report = self.harvest([good, bad, dict(bad, stepIndex=3)])
        sft, pair = rows
        self.assertEqual(report["dpo"]["candidates"], 1)
        self.assertEqual(report["dpo"]["side_drops"], {"redundant_side": 1})
        self.assertEqual(pair["messages"][:2], sft["messages"][:2])
        self.assertEqual(pair["messages"][-1]["content"], good["llmAttempts"][0]["rawOutput"])
        self.assertEqual(pair["rejected_response"], bad["llmAttempts"][0]["rawOutput"])
        meta = pair["dpo_meta"]
        self.assertEqual((meta["chosen"]["step"], meta["rejected"]["step"]), (1, 2))
        self.assertEqual(meta["rejected"]["episode"], sft["sash_meta"]["run_id"])
        self.assertEqual(meta["chosen"]["before_sha256"], meta["rejected"]["before_sha256"])
        self.assertEqual(meta["rejected"]["outcome"], "no_effect")

    def test_pair_requires_same_decision_and_confirmed_distinct_actions(self):
        for change in ("game", "session", "viewport", "pixels", "goal", "memory", "history", "prompt",
                       "system", "scene", "tier", "timeline", "same_action", "same_dispatch"):
            with self.subTest(change=change):
                good, bad = self.decisions()
                a = bad["llmAttempts"][0]
                if change == "game":
                    bad["gameId"] = "other"
                elif change == "session":
                    bad["sessionId"] = "other"
                elif change == "viewport":
                    bad["observationBefore"]["viewport"]["width"] += 1
                elif change == "pixels":
                    self.turn(4, 41, 41)
                    bad.update(beforeScreenshotPath="41.png", afterScreenshotPath="41.png")
                elif change == "goal":
                    bad["effectiveGoal"] = "Close the panel"
                elif change == "memory":
                    bad["workingMemoryDigest"] = "changed"
                elif change == "history":
                    bad["recentActions"] = ["intervening action"]
                elif change == "prompt":
                    a["userPrompt"] += " with a different objective"
                elif change == "system":
                    a["systemPrompt"] += " other controls"
                elif change == "scene":
                    bad["observationBefore"]["layerV2"]["sceneKey"] = "other"
                elif change == "tier":
                    bad["executedTier"] = "tier2_escalated"
                elif change == "timeline":
                    bad["metaReflection"]["timelineEpoch"] = 2
                elif change == "same_action":
                    a["rawOutput"] = good["llmAttempts"][0]["rawOutput"]
                    bad["chosenPayload"] = good["chosenPayload"]
                else:
                    bad["normalizedAction"] = good["normalizedAction"]
                self.assertEqual(self.harvest([good, bad])[1]["dpo"]["candidates"], 0)

    def test_both_preference_sides_fail_closed(self):
        for which in (0, 1):
            for kind in ("secret", "tool", "unconfirmed", "malformed", "legacy", "blank", "action", "effects",
                         "epistemic", "progress", "outcome", "bad_ref", *holdout_patterns()):
                with self.subTest(which=which, kind=kind):
                    pair = self.decisions()
                    t = pair[which]
                    a = t["llmAttempts"][0]
                    if kind == "secret":
                        t["notes"] = "Bearer " + "x" * 24
                    elif kind == "tool":
                        t["llmAttempts"].insert(0, dict(a, phase="tool_call", toolCapability="epistemic.search"))
                    elif kind == "unconfirmed":
                        t["receiptClosed"] = False
                    elif kind == "malformed":
                        a["rawOutput"] += " extra"
                    elif kind == "legacy":
                        t["promptFormatVersion"] = "v2"
                    elif kind == "blank":
                        self.turn(3, 0, 255)
                        t["afterScreenshotPath"] = "0.png" if which else "255.png"
                    elif kind == "action":
                        t["chosenPayload"]["action"]["x"] = 1
                    elif kind == "effects":
                        t["unexpectedEffects"] = ["unintended"]
                    elif kind == "epistemic":
                        t["workingMemoryDigest"] = "origin=external_hypothesis"
                    elif kind == "progress":
                        t["canonicalProgress"] = bool(which)
                    elif kind == "outcome":
                        t["metaReflection"]["semanticOutcomeTag"] = "pending" if which else "rejected"
                    elif kind == "bad_ref":
                        rec = json.loads(a["rawOutput"])
                        rec["action"] = t["chosenPayload"]["action"] = {"op": "click", "ref": "ghost"}
                        a["rawOutput"] = json.dumps(rec)
                    else:
                        t["sessionId"] = kind
                    rows, report = self.harvest(pair)
                    self.assertFalse(any("rejected_response" in r for r in rows))
                    self.assertEqual(report["dpo"]["candidates"], 0)
                    self.assertNotIn("x" * 24, json.dumps(report))

    def test_outcome_frame_and_scene_are_split_barriers(self):
        good, bad = self.decisions()
        self.turn(3, 67, 67)
        bad["afterScreenshotPath"] = "67.png"
        bad["metaReflection"]["semanticOutcomeTag"] = "rejected"
        bad["observationAfter"]["sceneKey"] = "negative-only"
        rows, _ = self.harvest([good, bad])
        sft, pair = rows
        meta = pair["dpo_meta"]
        extra = set(meta["wave_evidence"]) - set(sft["sash_meta"]["wave_evidence"])
        self.assertIn(meta["rejected"]["after_sha256"], extra)
        self.assertTrue(any(k.startswith("scene:") for k in extra))
        hashes = {pair["images"][0]: meta["chosen"]["before_sha256"]}
        for key in extra:
            held = copy.deepcopy(sft)
            held["images"] = ["other"]
            held["sash_meta"]["wave_evidence"] = [key, "other"]
            held["sample_id"] = "other"
            result = _audit_wave_evidence({"dpo_train": [pair], "val_fast": [held]},
                                          dict(hashes, other="other"), [*rows, held])
            self.assertEqual(result["evidence_overlap"], 1)
        pair["rejected_response"] = pair["messages"][-1]["content"]
        self.assertGreater(_audit_wave_evidence({"dpo_val": [pair]}, hashes, rows)["invalid_wave_rows"], 0)

    def test_incomplete_extra_match_not_opened(self):
        self.path.write_text("unfinished", encoding="utf-8")
        marker = self.match / "match-summary.json"
        for summary in (None, {}, {"outcome": "in_progress", "steps": 1}):
            if summary is not None:
                marker.write_text(json.dumps(summary), encoding="utf-8")
            with patch("flywheel.harvest_waves._harvest_match") as read:
                with self.assertRaisesRegex(ValueError, "final summary"):
                    harvest_waves([], completed_matches=(self.match,))
                read.assert_not_called()
        _write_jsonl(self.path, self.decisions())
        marker.write_text('{"steps":2,"outcome":"max_steps"}', encoding="utf-8")
        rows, (report,) = harvest_waves([], completed_matches=(self.match,))
        self.assertEqual((len(rows), report["dpo"]["candidates"]), (2, 1))

    def test_session_reuse_requires_disjoint_captures_and_preserves_atomic_split(self):
        import shutil
        first = self.decisions()
        for i, t in enumerate(first):
            t["observationBefore"]["capturedAt"] = f"2025-01-01T00:0{i}:00Z"
            t["observationAfter"]["capturedAt"] = f"2025-01-01T00:0{i}:20Z"
        _write_jsonl(self.path, first)
        second = self.root / "later" / "g9-v2-example" / "match-01"
        shutil.copytree(self.match, second)
        (second / "match-summary.json").write_text('{"steps":2,"outcome":"max_steps"}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "overlapping"):
            harvest_waves([self.wave], completed_matches=(second,))
        for t in first:
            for key in ("observationBefore", "observationAfter"):
                t[key]["capturedAt"] = t[key]["capturedAt"].replace("01-01", "01-02")
        _write_jsonl(second / self.path.name, first)
        rows, (original, extra) = harvest_waves([self.wave], completed_matches=(second,))
        self.assertEqual(original["episode"], extra["episode"])
        self.assertEqual(extra["tag"], "G9-V2")
        self.assertEqual(extra["dpo"]["pair_drops"], {"repeat_context": 1})
        self.assertEqual(len({r["sample_id"] for r in rows}), 3)
        self.assertEqual({(r.get("sash_meta") or r["dpo_meta"])["run_id"] for r in rows}, {original["episode"]})
        self.assertEqual(rows[-1]["sash_meta"]["capture_id"], extra["capture_id"])

    def test_all_black_and_white_override_false_progress_and_hashes(self):
        for shade, name in ((0, "black"), (255, "white")):
            ts = [self.turn(i, shade, shade) for i in range(1, 5)]
            for t in ts:
                t["uiChanged"] = True
                t["observationBefore"]["surfaceHash"] = str(t["stepIndex"])
            rows, report = self.harvest(ts)
            self.assertFalse(rows)
            self.assertEqual(report["quarantine"], "blank_" + name)
            self.assertEqual(report["blank_frames"][name], 8)

    def test_strips_animated_click_run_including_first_tap(self):
        turns = [self.turn()] + [self.turn(i, 100 + i, 101 + i) for i in range(2, 10)]
        turns[-1]["narrativeEvidence"] = [{"stepIndex": 1, "text": "stale"}]
        rows, report = self.harvest(turns)
        self.assertEqual(report["stalled_steps"], list(range(2, 10)))
        self.assertEqual([r["sash_meta"]["step_index"] for r in rows], [1])

    def test_repeated_dialogue_and_exploration_survive(self):
        turns = [self.turn(i, 80 + i, 81 + i) for i in range(1, 9)]
        for t in turns:
            t["narrativeEvidence"] = [{"stepIndex": t["stepIndex"], "text": str(t["stepIndex"])}]
        turns.append(self.turn(9, 95, 180))
        turns[-1]["canonicalProgress"] = False
        rows, report = self.harvest(turns)
        self.assertEqual(len(rows), 9)
        self.assertEqual(report["reasons"], {"narrative": 8, "exploration": 1})

    def test_only_executed_consult_kept_without_answer_or_later_action(self):
        ts = [self.turn(1, 40, 40), self.turn(2, 90, 90), self.turn(3, 95, 160)]
        for t, status in zip(ts, ("hypotheses_staged", "skipped")):
            dec = {"mode": "tool_call", "capability": "epistemic.consult",
                   "input": {"question": "Which control is active?"}, "rationale": "Resolve visual ambiguity."}
            call = dict(t["llmAttempts"][0], phase="tool_call", rawOutput=json.dumps(dec),
                        toolInput=dec["input"], toolCapability=dec["capability"], scratchpadLineCount=0,
                        toolOutputSummary=f"status={status} private-result-canary")
            t["llmAttempts"].insert(0, call)
        rows, report = self.harvest(ts)
        self.assertEqual(report["reasons"], {"epistemic.consult": 1, "progress": 1})
        self.assertEqual(report["tool_drops"], {"unconfirmed_or_followup": 1})
        self.assertNotIn("private-result-canary", json.dumps([rows, report]))

    def test_aborted_wave_summary_and_mismatch(self):
        t = self.turn()
        summary = {"runs": [{"gameId": t["gameId"], "steps": 1, "sftRawTurnsPath": str(self.path)}]}
        (self.wave / "wave_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        self.assertEqual(self.harvest([t])[1]["summary_source"], "wave_summary")
        (self.match.parent / "summary.json").write_text('{"steps":4}', encoding="utf-8")
        self.assertEqual(self.harvest([t])[1]["quarantine"], "inconsistent_match")

    def test_denylist_secondary_identifiers_and_secret_redaction(self):
        for slug in holdout_patterns():
            t = self.turn()
            t["sessionId"] = "run-" + slug.upper().replace("_", "-")
            rows, report = self.harvest([t])
            self.assertFalse(rows)
            self.assertEqual(report["quarantine"], "zero_shot")
        t = self.turn()
        canary = "Bearer " + "x" * 24
        t["llmAttempts"][0]["userPrompt"] += " " + canary
        rows, report = self.harvest([t])
        self.assertEqual(report["action_drops"], {"secret": 1})
        self.assertNotIn(canary, json.dumps([rows, report]))
        self.assertFalse(rows)

    def test_missing_frame_and_frozen_match_fail_closed(self):
        t = self.turn(1, 77, 77)
        self.assertEqual(self.harvest([t])[1]["quarantine"], "frozen")
        t["afterScreenshotPath"] = "../unavailable.png"
        self.assertEqual(self.harvest([t])[1]["quarantine"], "missing_or_invalid_frame")

    def sample(self, root, i, dpo=False):
        name = f"images/frame-{i}.png"
        _write_unique_png(root / name, (i, 77, 66))
        return _make_v32_sample(img_rel=name, game_id="generic", group_key=f"event{i}:ep",
                                tier="tier1_direct", step_idx=i, is_dpo=dpo)

    def test_historical_extras_skip_boosts_and_old_seeds(self):
        history = self.root / "history"
        extra = self.sample(history, 1)
        extra["sash_meta"]["v4_7_source_tag"] = "extra_harvest_01_sft"
        other = self.sample(history, 2)
        other["sash_meta"]["v4_7_source_tag"] = "v47_epistemic_seed"
        _write_jsonl(history / "atomic_v4_7_train.jsonl", [extra, copy.deepcopy(extra), other])
        _write_jsonl(history / "atomic_v4_7_dpo.jsonl", [])
        recovered, = _historical_extras(history)
        self.assertEqual(recovered["sample_id"], extra["sample_id"])
        self.assertTrue(Path(recovered["images"][0]).is_file())

    def test_dryrun_real_assembler_disk_recheck_stratified_and_no_archive(self):
        base, stage, out = [self.root / key for key in ("base", "stage", "out")]
        for i, name in enumerate(("train", "dpo", "val", "val_full", "dpo_val"), 1):
            _write_jsonl(base / f"atomic_v4_6_{name}.jsonl", [self.sample(base, i, name.startswith("dpo"))])
        for i, name in enumerate(_STAGING):
            _write_jsonl(stage / f"{name}.jsonl", [self.sample(stage, j) for j in range(10 + 20*i, 30 + 20*i)])
        # Legacy training candidates can also contain blank screens. The
        # historical files must remain unchanged while bad rows are excluded.
        for split, shade in (("train", "black"), ("dpo", "white")):
            path = base / f"atomic_v4_6_{split}.jsonl"
            blank_row = self.sample(base, 80 + len(split), split == "dpo")
            Image.new("RGB", (64, 40), shade).save(base / blank_row["images"][0])
            _write_jsonl(path, [*_read_jsonl(path), blank_row])
        t, rejected = self.decisions()
        _write_jsonl(self.path, [t, rejected])
        original = self.path.read_bytes()
        blank = self.wave / "g10-blank" / "match-01"
        blank.mkdir(parents=True)
        Image.new("RGB", (64, 40), "white").save(blank / "white.png")
        bad = dict(t, sessionId="session-b", gameId="blank_game", uiChanged=False,
                   beforeScreenshotPath="white.png", afterScreenshotPath="white.png")
        _write_jsonl(blank / self.path.name, [bad])
        with patch("flywheel.exporter.v47_bundle_assembler._pack_directory_to_tar", side_effect=AssertionError), \
                patch("flywheel.exporter.v47_bundle_assembler._link_or_copy", side_effect=AssertionError):
            result = run_dryrun(waves=[self.wave], base=base, staging=stage, out=out)
        self.assertTrue(result["gate_passed"] and result["zero_leakage_verified"])
        self.assertFalse(result["training_budget_met"])
        self.assertEqual(result["held_out_events"], round((60 + 28 + 1) * 0.15))
        self.assertEqual(result["seed_rows"], 490)
        self.assertEqual(result["wave_dpo"]["candidates"], 1)
        self.assertEqual(result["wave_dpo"]["train"] + result["wave_dpo"]["val"], 1)
        self.assertEqual(result["wave_audit"], {"invalid_wave_rows": 0, "evidence_overlap": 0})
        self.assertFalse(result["blank_frames"]["hits"])
        self.assertEqual(result["drop_stats"]["v46_base_train:blank_black"], 1)
        self.assertEqual(result["drop_stats"]["v46_base_dpo:blank_white"], 1)
        self.assertEqual(len(_read_jsonl(base / "atomic_v4_6_train.jsonl")), 2)
        source = next(m for m in result["matches"] if m["tag"] == "G9")
        self.assertEqual(source["dpo"]["val"], source["split_exposures"]["val_fast"])
        self.assertEqual(result["counts"]["images_materialized"], 0)
        self.assertEqual(result["quarantined_matches"], 1)
        self.assertEqual(result["quarantine_leaks"], 0)
        self.assertEqual({m["tag"]: m["emitted_unique"] for m in result["matches"]}, {"G9": 1, "G10": 0})
        self.assertEqual(result["zero_shot_training_leaks"], dict.fromkeys(holdout_patterns(), 0))
        self.assertEqual(self.path.read_bytes(), original)
        self.assertFalse(list(out.rglob("*.tar")))
        for split, scores in result["gold_self_score"].items():
            self.assertEqual(len(scores), 6)
            self.assertEqual(scores["unauthorized_escalation_rate"]["numerator"], 0)
            self.assertTrue(all(v["denominator"] > 0 for v in scores.values()))
            self.assertEqual(scores["two_hop_authorized_recall"]["numerator"], 4)
            self.assertEqual(scores["unauthorized_escalation_rate"]["denominator"], 16)
        self.assertFalse(result["model_inference"])
        self.assertEqual(result["seed_exposures"]["val_fast"], 48)
        self.assertIn("val_fast", (out / "v48_dryrun_summary.md").read_text(encoding="utf-8"))
        self.assertEqual(json.loads((out / "v48_dryrun_manifest.json").read_text(encoding="utf-8")), result)
        self.assertTrue(_read_jsonl(out / "splits/atomic_v4_7_val_full.jsonl"))
