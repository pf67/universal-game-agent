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
from flywheel.v48_dryrun import _STAGING, _historical_extras, run_dryrun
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
        t = self.turn()
        _write_jsonl(self.path, [t])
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
        self.assertEqual(result["held_out_events"], round((60 + 8 + 1) * 0.15))
        self.assertEqual(result["seed_rows"], 116)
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
            self.assertEqual(scores["two_hop_authorized_recall"]["numerator"], 1)
        self.assertFalse(result["model_inference"])
        self.assertEqual(result["seed_exposures"]["val_fast"], 9)
        self.assertIn("val_fast", (out / "v48_dryrun_summary.md").read_text(encoding="utf-8"))
        self.assertEqual(json.loads((out / "v48_dryrun_manifest.json").read_text(encoding="utf-8")), result)
        self.assertTrue(_read_jsonl(out / "splits/atomic_v4_7_val_full.jsonl"))
