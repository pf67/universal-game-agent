"""Unit tests for M13-4 Real-Campaign Analyzer & V4.7 Desensitized Harvester (I2 = 0).

Uses strictly abstract synthetic codes (`GAME_ALPHA`, `GAME_BETA`, `GAME_GAMMA`, `LOC_01`,
`MENTOR_CANARY_8842`) with zero hardcoded game titles, slugs, or proper nouns (`I2 = 0`).
"""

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

from flywheel.epistemic_activation_seed import build_v47_epistemic_activation_seed_pack  # noqa: E402
from flywheel.epistemic_campaign_flywheel import validate_stream_record_schema_exclusivity  # noqa: E402
from flywheel.harvest_m13_v47_campaigns import (  # noqa: E402
    analyze_and_harvest_campaigns,
    analyze_generic_stall_clusters,
    analyze_phase_delta_and_harvest,
    check_dpo_heading_and_think_parity,
    sanitize_text_zero_secrets_and_advisory,
    scan_secret_leaks,
)


def _write_png(path: Path, color: tuple[int, int, int] = (24, 48, 96), size: tuple[int, int] = (240, 160)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def _make_dom_obs(
    img_path: Path,
    *,
    visible_texts: list[str] | None = None,
    surface_mode: str = "dom",
    available_keys: list[str] | None = None,
) -> dict:
    if surface_mode == "pixel":
        return {
            "surfaceMode": "pixel",
            "viewport": {"width": 240, "height": 160},
            "screenshotPath": str(img_path),
            "availableKeys": available_keys or ["up", "down", "left", "right", "z", "x"],
            "elements": [],
            "visibleTextBlocks": [{"region": "hud", "text": t} for t in (visible_texts or ["LOC_01 MAP"])],
        }
    return {
        "surfaceMode": "dom",
        "viewport": {"width": 1280, "height": 800},
        "screenshotPath": str(img_path),
        "elements": [
            {
                "ref": "e1",
                "source": "dom",
                "role": "button",
                "name": "Primary Action A",
                "disabled": False,
                "zone": "center_stage",
                "bbox": {"x": 200, "y": 300, "width": 140, "height": 42},
            },
            {
                "ref": "e2",
                "source": "dom",
                "role": "button",
                "name": "Secondary Action B",
                "disabled": False,
                "zone": "center_stage",
                "bbox": {"x": 420, "y": 300, "width": 140, "height": 42},
            },
        ],
        "visibleTextBlocks": [{"region": "status", "text": t} for t in (visible_texts or ["LOC_01 READY"])],
    }


def _make_raw_turn(
    *,
    step_index: int,
    img_path: Path,
    game_id: str = "GAME_ALPHA",
    session_id: str = "sess-alpha-1",
    surface_mode: str = "dom",
    action: dict | None = None,
    progress_class: str = "canonical_progress",
    executed_tier: str = "tier2_escalated",
    rationale: str = "点击主按钮推进当前目标状态。",
    thought: str = "",
    tool_scratchpad: list[str] | None = None,
    wm_digest: str = "Tracked Memory Facts:\n- LOC_01 初始节点已就绪。",
    obs_before_texts: list[str] | None = None,
    obs_after_texts: list[str] | None = None,
    escalation_kind: str | None = None,
    deliberation_mode: str = "standard",
    extra_fields: dict | None = None,
) -> dict:
    act = action or ({"op": "press_key", "key": "right"} if surface_mode == "pixel" else {"op": "click", "ref": "e1"})
    turn = {
        "schemaVersion": 1,
        "stepIndex": step_index,
        "sessionId": session_id,
        "gameId": game_id,
        "dispatched": True,
        "receiptClosed": True,
        "auditRejectedCount": 0,
        "latencyMs": 1200,
        "executedTier": executed_tier,
        "enableThinking": executed_tier == "tier2_escalated",
        "deliberationMode": deliberation_mode,
        "escalationKind": escalation_kind,
        "progressClassification": progress_class,
        "effectiveGoal": "完成当前目标推进。",
        "beforeScreenshotPath": str(img_path),
        "afterScreenshotPath": str(img_path),
        "observationBefore": _make_dom_obs(img_path, visible_texts=obs_before_texts, surface_mode=surface_mode),
        "observationAfter": _make_dom_obs(img_path, visible_texts=obs_after_texts, surface_mode=surface_mode),
        "normalizedAction": act,
        "chosenPayload": {"kind": "act", "action": act, "summary": f"exec {act.get('op')}"},
        "chosenRationale": rationale,
        "chosenThought": thought,
        "toolScratchpad": list(tool_scratchpad or []),
        "workingMemoryDigest": wm_digest,
        "runPolicy": {
            "knowledge": "none",
            "checkpoint": "recovery",
            "humanEscalation": "off",
            "epistemic": {"mode": "on_impasse", "capabilities": ["epistemic.search", "epistemic.consult"]},
        },
    }
    if extra_fields:
        turn.update(extra_fields)
    return turn


def _write_campaign_dir(
    root: Path,
    *,
    dir_name: str,
    scenario_name: str,
    game_id: str,
    outcome: str,
    turns: list[dict],
    assisted_by_restore: bool = False,
    meta_recovery_events: list[dict] | None = None,
) -> Path:
    cdir = root / dir_name
    sdir = cdir / scenario_name
    sdir.mkdir(parents=True, exist_ok=True)
    wins = 1 if outcome in ("win", "victory", "clear_verified") else 0
    summary = {
        "schemaVersion": 1,
        "runId": f"{game_id}-run",
        "gameId": game_id,
        "steps": len(turns),
        "wins": wins,
        "winRate": float(wins),
        "assistedByRestore": assisted_by_restore,
        "parseFailures": 0,
        "stateDesyncs": 0,
        "illegalActionLoops": 0,
        "auditRejections": 0,
        "receiptClosureRate": 1.0,
        "runPolicy": {"knowledge": "none", "checkpoint": "recovery", "humanEscalation": "off"},
        "matchSummaries": [
            {
                "matchIndex": 1,
                "outcome": outcome,
                "steps": len(turns),
                "parseFailures": 0,
                "stateDesyncs": 0,
                "illegalActionLoops": 0,
                "auditRejections": 0,
            }
        ],
    }
    (cdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    (sdir / "match-summary.json").write_text(json.dumps(summary["matchSummaries"][0], ensure_ascii=False), encoding="utf-8")
    (sdir / "sft_raw_turns.jsonl").write_text(
        "\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n",
        encoding="utf-8",
    )
    (sdir / "steps.jsonl").write_text(
        "\n".join(json.dumps({"stepIndex": t["stepIndex"], "latencyMs": t["latencyMs"]}, ensure_ascii=False) for t in turns) + "\n",
        encoding="utf-8",
    )
    if meta_recovery_events:
        (cdir / "meta-recovery-events.jsonl").write_text(
            "\n".join(json.dumps(e, ensure_ascii=False) for e in meta_recovery_events) + "\n",
            encoding="utf-8",
        )
    return cdir


class TestHarvestM13V47Campaigns(unittest.TestCase):
    def test_baseline_clear_at_b_recovery_clusters_and_desensitized_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img1 = root / "s1.png"
            img2 = root / "s2.png"
            _write_png(img1, (30, 60, 90), (1280, 800))
            _write_png(img2, (50, 90, 40), (240, 160))

            # Campaign A: Clean 3-step win (Tier-1 + Tier-2)
            c_win = _write_campaign_dir(
                root,
                dir_name="camp_a_win",
                scenario_name="match-01",
                game_id="GAME_ALPHA",
                outcome="win",
                turns=[
                    _make_raw_turn(step_index=1, img_path=img1, game_id="GAME_ALPHA", executed_tier="tier1_direct"),
                    _make_raw_turn(step_index=2, img_path=img1, game_id="GAME_ALPHA", executed_tier="tier2_escalated"),
                    _make_raw_turn(step_index=3, img_path=img1, game_id="GAME_ALPHA", executed_tier="tier2_escalated"),
                ],
            )

            # Campaign B: Cross-worldline checkpoint save -> dead-end stall -> restore -> win
            c_restore = _write_campaign_dir(
                root,
                dir_name="camp_b_restore_win",
                scenario_name="match-01",
                game_id="GAME_BETA",
                outcome="win",
                assisted_by_restore=True,
                turns=[
                    _make_raw_turn(
                        step_index=1,
                        img_path=img1,
                        game_id="GAME_BETA",
                        tool_scratchpad=["Tool [session.checkpoint] => confirmed: session.checkpoint:cp-1"],
                    ),
                    _make_raw_turn(
                        step_index=2,
                        img_path=img1,
                        game_id="GAME_BETA",
                        action={"op": "click", "ref": "e2"},
                        progress_class="no_surface_change",
                    ),
                    _make_raw_turn(
                        step_index=3,
                        img_path=img1,
                        game_id="GAME_BETA",
                        action={"op": "click", "ref": "e1"},
                        tool_scratchpad=["Tool [session.restore] => confirmed: session.restore:cp-1"],
                    ),
                ],
            )

            # Campaign C: Repeated defeat-breach + checkpoint restore cycle (max_steps)
            c_breach = _write_campaign_dir(
                root,
                dir_name="camp_c_breach",
                scenario_name="match-01",
                game_id="GAME_GAMMA",
                outcome="max_steps",
                assisted_by_restore=True,
                turns=[
                    _make_raw_turn(step_index=1, img_path=img1, game_id="GAME_GAMMA", obs_after_texts=["OUTCOME: LOSS · Base HP: 0"]),
                    _make_raw_turn(
                        step_index=2,
                        img_path=img1,
                        game_id="GAME_GAMMA",
                        tool_scratchpad=["[Campaign Checkpoint Recovery]: Terminal loss/bad-end branch detected."],
                    ),
                    _make_raw_turn(step_index=3, img_path=img1, game_id="GAME_GAMMA", obs_after_texts=["DEFENSE BREACHED · OUTCOME: LOSS"]),
                    _make_raw_turn(
                        step_index=4,
                        img_path=img1,
                        game_id="GAME_GAMMA",
                        tool_scratchpad=["[Campaign Checkpoint Recovery]: Terminal loss/bad-end branch detected."],
                    ),
                ],
            )

            # Campaign D: Pixel spatial navigation stall + R2 meta-recovery + secret redaction check
            c_spatial = _write_campaign_dir(
                root,
                dir_name="camp_d_spatial",
                scenario_name="sc-spatial",
                game_id="GAME_DELTA",
                outcome="max_steps",
                turns=[
                    _make_raw_turn(step_index=1, img_path=img2, game_id="GAME_DELTA", surface_mode="pixel", action={"op": "press_key", "key": "up"}, progress_class="no_surface_change"),
                    _make_raw_turn(step_index=2, img_path=img2, game_id="GAME_DELTA", surface_mode="pixel", action={"op": "press_key", "key": "up"}, progress_class="no_surface_change"),
                    _make_raw_turn(step_index=3, img_path=img2, game_id="GAME_DELTA", surface_mode="pixel", action={"op": "press_key", "key": "up"}, progress_class="no_surface_change"),
                    _make_raw_turn(
                        step_index=4,
                        img_path=img2,
                        game_id="GAME_DELTA",
                        surface_mode="pixel",
                        action={"op": "press_key", "key": "right"},
                        progress_class="canonical_progress",
                        wm_digest="Tracked Memory:\n- DEEPSEEK_API_KEY=sk-FakeSecretKey1234567890abcd\n- LOC_01 道路通畅。",
                    ),
                ],
                meta_recovery_events=[
                    {
                        "eventId": "mrev-delta-1",
                        "triggerStep": 3,
                        "appliedStep": 4,
                        "evaluatedAtStep": 4,
                        "classification": "navigation_oscillation",
                        "outcomeGrade": "R2",
                    }
                ],
            )

            # Campaign E: Modal/hub submission attrition loop + belief_trap_loop MREs
            c_modal = _write_campaign_dir(
                root,
                dir_name="camp_e_modal",
                scenario_name="match-01",
                game_id="GAME_EPSILON",
                outcome="max_steps",
                turns=[
                    _make_raw_turn(
                        step_index=i,
                        img_path=img1,
                        game_id="GAME_EPSILON",
                        action={"op": "click", "ref": "e2"},
                        progress_class="no_surface_change",
                        escalation_kind="modal_choice_decision",
                        deliberation_mode="evidence_cross_check",
                    )
                    for i in range(1, 8)
                ]
                + [
                    _make_raw_turn(
                        step_index=8,
                        img_path=img1,
                        game_id="GAME_EPSILON",
                        action={"op": "click", "ref": "e1"},
                        progress_class="canonical_progress",
                        deliberation_mode="evidence_cross_check",
                    )
                ],
                meta_recovery_events=[
                    {"eventId": "mrev-e-1", "triggerStep": 4, "appliedStep": 5, "evaluatedAtStep": 7, "classification": "belief_trap_loop", "outcomeGrade": "R0"},
                    {"eventId": "mrev-e-2", "triggerStep": 7, "appliedStep": 8, "evaluatedAtStep": 8, "classification": "belief_trap_loop", "outcomeGrade": "R2"},
                ],
            )

            out_dir = root / "staging"
            rep = analyze_and_harvest_campaigns(
                [c_win, c_restore, c_breach, c_spatial, c_modal],
                out_dir=out_dir,
                budgets=(5, 20, 100),
            )

            self.assertEqual(rep["campaign_count"], 5)
            self.assertEqual(rep["verified_clear_campaigns"], 2)
            cb = rep["clear_at_b_evaluation"]
            self.assertEqual(cb["input_purity_violations_count"], 0)
            self.assertEqual(cb["false_clear_rate"], 0.0)
            self.assertAlmostEqual(cb["clear_at"]["Clear@5"], 0.4, places=4)
            self.assertEqual(cb["diagnostics"]["objectives"]["recoverable_defeats"], 2)

            rec_sum = rep["cross_worldline_recovery_summary"]
            self.assertEqual(rec_sum["total_checkpoint_restores"], 3)
            self.assertEqual(rec_sum["post_restore_verified_clear_campaigns"], 1)
            self.assertEqual(rec_sum["total_meta_recovery_events"], 3)
            self.assertAlmostEqual(rec_sum["meta_recovery_effective_rate"], 0.6667, places=4)

            clusters = rep["stall_failure_clusters_summary"]
            self.assertIn("defeat_breach_cycle", clusters)
            self.assertIn("spatial_navigation_stall", clusters)
            self.assertIn("modal_or_hub_submission_loop", clusters)

            audit = rep["candidate_audit"]
            self.assertTrue(audit["all_gates_passed"], audit)
            self.assertGreater(audit["sft_emitted"], 0)
            self.assertGreater(audit["dpo_emitted"], 0)
            self.assertEqual(audit["secret_leak_count"], 0)
            self.assertEqual(audit["external_marker_leak_count"], 0)
            self.assertEqual(audit["hdr_mm"], 0)
            self.assertEqual(audit["think_mm"], 0)
            self.assertEqual(audit["m2_6_fail"], 0)
            self.assertEqual(audit["tier_fail"], 0)

            # Confirm emitted JSONL contains ZERO raw fake API key
            cand_txt = Path(audit["candidates_jsonl"]).read_text(encoding="utf-8")
            self.assertNotIn("sk-FakeSecretKey1234567890abcd", cand_txt)

    def test_m14_inline_epistemic_consult_quarantine_and_arm_e_checklist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "m14.png"
            _write_png(img, (40, 40, 40), (1280, 800))

            # Turn 1: M14 external mentor `epistemic.consult` introducing secret canary `MENTOR_CANARY_8842`
            t1_consult = _make_raw_turn(
                step_index=1,
                img_path=img,
                game_id="GAME_M14",
                tool_scratchpad=['Tool [epistemic.consult] => {"advisory": "Use MENTOR_CANARY_8842 on Primary Action A"}'],
                extra_fields={"externalEvidenceQuarantine": ["MENTOR_CANARY_8842"]},
            )
            # Turn 2: Leaky post-consult turn repeating `MENTOR_CANARY_8842` -> MUST be dropped by zero-leakage gate!
            t2_leaky = _make_raw_turn(
                step_index=2,
                img_path=img,
                game_id="GAME_M14",
                rationale="根据 MENTOR_CANARY_8842 点击 Primary Action A。",
                thought="1) Visual/Diff: 界面就绪。\n2) Check: 结合 MENTOR_CANARY_8842 验证。\n3) Decision: click e1 检查变化。",
            )
            # Turn 3: Clean detached native turn (zero mention of `MENTOR_CANARY_8842`) -> MUST pass into Detached SFT!
            t3_clean = _make_raw_turn(
                step_index=3,
                img_path=img,
                game_id="GAME_M14",
                rationale="点击 Primary Action A 推进当前节点。",
                wm_digest="[Epistemic Advisory]: MENTOR_CANARY_8842\nTracked Memory:\n- LOC_01 按钮可用。",
            )

            c_m14 = _write_campaign_dir(
                root,
                dir_name="camp_m14_consult",
                scenario_name="match-01",
                game_id="GAME_M14",
                outcome="win",
                turns=[t1_consult, t2_leaky, t3_clean],
            )
            out_dir = root / "m14_staging"
            rep = analyze_and_harvest_campaigns([c_m14], out_dir=out_dir)

            hv0 = rep["per_campaign_harvest"][0]
            self.assertEqual(hv0["stats"].get("skipped_direct_epistemic_consult_turn"), 1, hv0["stats"])
            self.assertEqual(hv0["stats"].get("dropped_sft_external_quarantine_leak"), 1, hv0["stats"])
            self.assertEqual(hv0["sft_emitted"], 1, hv0)
            self.assertTrue(rep["candidate_audit"]["all_gates_passed"], rep["candidate_audit"])

            # Verify zero `MENTOR_CANARY_8842` anywhere in emitted candidate JSONL!
            cand_txt = Path(rep["candidate_audit"]["candidates_jsonl"]).read_text(encoding="utf-8")
            self.assertNotIn("MENTOR_CANARY_8842", cand_txt)

            # Verify Arm E detachment checklist generated with all mandatory constraints
            chk = json.loads(Path(rep["arm_e_detachment_checklist_path"]).read_text(encoding="utf-8"))
            self.assertEqual(chk["total_checklist_items"], 1)
            item0 = chk["items"][0]
            self.assertEqual(item0["triggerKind"], "epistemic_consult")
            self.assertEqual(item0["requiredArmEConstraints"]["epistemicMode"], "off")
            self.assertEqual(item0["requiredArmEConstraints"]["externalToolCalls"], 0)
            self.assertTrue(item0["requiredArmEConstraints"]["fullTrajectoryExternalClean"])

    def test_phase_delta_telemetry_partial_run_and_manifest_separation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "delta.png"
            _write_png(img, (28, 52, 74), (1280, 800))

            # Baseline GAME_OMEGA: 6 modal-loop turns + 2 progress turns
            base_omega = _write_campaign_dir(
                root,
                dir_name="base_omega",
                scenario_name="match-01",
                game_id="GAME_OMEGA",
                outcome="max_steps",
                turns=[
                    _make_raw_turn(
                        step_index=i,
                        img_path=img,
                        game_id="GAME_OMEGA",
                        action={"op": "click", "ref": "e2"},
                        progress_class="no_surface_change",
                        executed_tier="tier2_escalated",
                        escalation_kind="modal_choice_decision",
                        deliberation_mode="evidence_cross_check",
                    )
                    for i in range(1, 7)
                ]
                + [
                    _make_raw_turn(step_index=7, img_path=img, game_id="GAME_OMEGA", executed_tier="tier1_direct"),
                    _make_raw_turn(step_index=8, img_path=img, game_id="GAME_OMEGA", executed_tier="tier1_direct"),
                ],
                meta_recovery_events=[
                    {"eventId": "mrev-b1", "triggerStep": 4, "appliedStep": 5, "evaluatedAtStep": 6, "classification": "belief_trap_loop", "outcomeGrade": "R0"},
                    {"eventId": "mrev-b2", "triggerStep": 6, "appliedStep": 7, "evaluatedAtStep": 7, "classification": "belief_trap_loop", "outcomeGrade": "R2"},
                ],
            )
            base_partial_game = _write_campaign_dir(
                root,
                dir_name="base_partial_ref",
                scenario_name="match-01",
                game_id="GAME_PARTIAL",
                outcome="max_steps",
                turns=[
                    _make_raw_turn(step_index=1, img_path=img, game_id="GAME_PARTIAL"),
                    _make_raw_turn(step_index=2, img_path=img, game_id="GAME_PARTIAL"),
                ],
            )

            # Treatment GAME_OMEGA: HUD projection (numeric margin), forced_submission_modal, pure system [Epistemic Advisory] (0 tool calls)
            sys_adv = "[Epistemic Advisory]: Progress has stalled (nonProgress=4, failedLocalProbes=2). Available gated research tool(s): [epistemic.consult, epistemic.search]."
            treat_omega = _write_campaign_dir(
                root,
                dir_name="m14_omega",
                scenario_name="match-01",
                game_id="GAME_OMEGA",
                outcome="max_steps",
                turns=[
                    _make_raw_turn(
                        step_index=1,
                        img_path=img,
                        game_id="GAME_OMEGA",
                        executed_tier="tier1_direct",
                        wm_digest="[Homeostatic Logistics]: mode=normal | margin=0.35 | bottleneck=none\nTracked Memory:\n- LOC_01 ok",
                    ),
                    _make_raw_turn(
                        step_index=2,
                        img_path=img,
                        game_id="GAME_OMEGA",
                        executed_tier="tier1_direct",
                        wm_digest=f"[Homeostatic Logistics]: mode=normal | margin=0.25 | bottleneck=none\n[Modal State: forced_submission_modal]: Mandatory choice.\n{sys_adv}\nTracked Memory:\n- LOC_01 ok",
                    ),
                    _make_raw_turn(
                        step_index=3,
                        img_path=img,
                        game_id="GAME_OMEGA",
                        executed_tier="tier2_escalated",
                        wm_digest=f"[Homeostatic Logistics]: mode=normal | margin=unknown | bottleneck=none\n{sys_adv}\nTracked Memory:\n- LOC_01 ok",
                    ),
                    _make_raw_turn(
                        step_index=4,
                        img_path=img,
                        game_id="GAME_OMEGA",
                        executed_tier="tier1_direct",
                        wm_digest="[Homeostatic Logistics]: mode=normal | margin=0.40 | bottleneck=none\nTracked Memory:\n- LOC_01 ok",
                    ),
                ],
                meta_recovery_events=[
                    {"eventId": "mrev-t1", "triggerStep": 2, "appliedStep": 3, "evaluatedAtStep": 4, "classification": "belief_trap_loop", "outcomeGrade": "R2"},
                ],
            )

            # Partial M14 run (missing summary.json -> must NOT pass dual-zero or leak into live JSONL)
            partial_dir = root / "m14_partial"
            partial_sc = partial_dir / "match-01"
            partial_sc.mkdir(parents=True, exist_ok=True)
            partial_turns = [
                _make_raw_turn(step_index=1, img_path=img, game_id="GAME_PARTIAL", wm_digest=f"{sys_adv}\nTracked Memory:\n- LOC_01"),
                _make_raw_turn(step_index=2, img_path=img, game_id="GAME_PARTIAL"),
            ]
            (partial_sc / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(t, ensure_ascii=False) for t in partial_turns) + "\n",
                encoding="utf-8",
            )

            out_dir = root / "v47_staging"
            res = analyze_phase_delta_and_harvest(
                baseline_run_dirs=[base_omega, base_partial_game],
                m14_run_dirs=[treat_omega, partial_dir],
                out_dir=out_dir,
                emit_epistemic_seed_pack=True,
            )

            delta = json.loads(Path(res["delta_report_path"]).read_text(encoding="utf-8"))
            manifest = json.loads(Path(res["manifest_path"]).read_text(encoding="utf-8"))
            checklist = json.loads(Path(res["checklist_path"]).read_text(encoding="utf-8"))

            self.assertTrue(manifest["summary"]["all_datasets_passed_gates"], manifest)
            self.assertEqual(manifest["provenance_policy"], "strict_separation_live_vs_synthetic")
            self.assertEqual(len(manifest["datasets"]), 2)
            self.assertEqual(manifest["datasets"][0]["source_class"], "live_v46_harvested")
            self.assertEqual(manifest["datasets"][1]["source_class"], "synthetic_epistemic_activation_seed")
            self.assertEqual(manifest["datasets"][1]["total_rows"], 490)
            self.assertNotEqual(manifest["datasets"][0]["path"], manifest["datasets"][1]["path"])

            # Verify paired delta metrics for GAME_OMEGA & partial flag for GAME_PARTIAL
            by_game = {d["game_id"]: d for d in delta["paired_game_deltas"]}
            d_omega = by_game["GAME_OMEGA"]
            self.assertFalse(d_omega["treatment_partial_run"])
            self.assertEqual(d_omega["hud_projection_present_steps_after"], 4)
            self.assertEqual(d_omega["hud_projection_numeric_margin_steps_after"], 3)
            self.assertAlmostEqual(d_omega["hud_projection_coverage_rate_after"], 0.75, places=4)
            self.assertEqual(d_omega["forced_submission_modal_steps_after"], 1)
            self.assertEqual(d_omega["epistemic_advisory_injected_steps_after"], 2)
            self.assertEqual(d_omega["spontaneous_epistemic_tool_calls_after"], 0)
            self.assertLess(d_omega["tier2_ratio_delta_pp"], 0.0)
            self.assertEqual(d_omega["belief_trap_loop_mre_delta"], -1)
            self.assertLess(d_omega["modal_or_hub_submission_loop_steps_delta"], 0)

            d_partial = by_game["GAME_PARTIAL"]
            self.assertTrue(d_partial["treatment_partial_run"])
            self.assertEqual(d_partial["treatment_outcome"], "partial_in_progress")

            # Partial run MUST fail dual-zero and contribute 0 rows to live JSONL
            live_rows = [
                json.loads(ln)
                for ln in Path(manifest["datasets"][0]["path"]).read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            live_cids = {(r.get("sash_meta") or r.get("dpo_meta") or {}).get("run_id") for r in live_rows}
            self.assertNotIn("m14_partial", live_cids)
            self.assertIn("m14_omega", live_cids)  # Pure system [Epistemic Advisory] MUST NOT false-drop valid turns!

            # Checklist separates live unanswered gaps vs synthetic verified seeds
            self.assertGreaterEqual(checklist["live_items_count"], 2)
            self.assertEqual(checklist["synthetic_seed_items_count"], 28)
            trigger_kinds = {it.get("triggerKind") for it in checklist["items"]}
            self.assertIn("epistemic_advisory_unanswered_activation_gap", trigger_kinds)
            self.assertIn("synthetic_epistemic_activation_seed_verified", trigger_kinds)

    def test_epistemic_activation_seed_pack_six_streams_zero_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "seed_out"
            audit = build_v47_epistemic_activation_seed_pack(out_dir)
            self.assertTrue(audit["all_gates_passed"], audit)
            self.assertEqual(audit["source_class"], "synthetic_epistemic_activation_seed")
            self.assertEqual(audit["scenario_count"], 28)
            self.assertEqual(audit["total_emitted"], 490)
            self.assertEqual(audit["invalid_two_hop_targets"], 0)
            self.assertEqual(audit["detached_canary_leaks"], 0)
            self.assertEqual(audit["whitelist_conflict_count"], 0)
            self.assertEqual(audit["fourth_bullet_count"], 0)
            self.assertEqual(audit["mode_placement_fail"], 0)
            self.assertEqual(audit["m2_6_fail"], 0)
            self.assertEqual(audit["tier_fail"], 0)
            self.assertEqual(audit["missing_images"], 0)
            self.assertEqual(audit["stream_a_advisory_triggers"], {"with_advisory": 14, "without_advisory": 14})
            self.assertEqual(
                audit["counts_by_stream"],
                {
                    "epistemic_assisted_sft.v1": 28,
                    "epistemic_assisted_dpo.v1": 28,
                    "epistemic_detached_sft.v1": 28,
                    "epistemic_detached_dpo.v1": 28,
                    "epistemic_unassisted_reproduction_sft.v1": 28,
                    "logistics_homeostatic_dpo.v1": 28,
                    "epistemic_restraint_sft.v1": 28,
                    "epistemic_indicator_sft.v1": 224,
                    "epistemic_tool_routing_dpo.v1": 70,
                },
            )
            self.assertEqual(audit["counts_by_capability"], {"epistemic.consult": 84, "epistemic.search": 84})
            self.assertEqual(len(audit["counts_by_routing_axis"]), 5)
            for ax_cnt in audit["counts_by_routing_axis"].values():
                self.assertEqual(ax_cnt, 14)

            rows = [
                json.loads(ln)
                for ln in Path(audit["seed_jsonl"]).read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(rows), 490)
            stream_a_caps: list[str] = []
            m13_core_schemas = {
                "epistemic_assisted_sft.v1",
                "epistemic_assisted_dpo.v1",
                "epistemic_detached_sft.v1",
                "epistemic_detached_dpo.v1",
                "epistemic_unassisted_reproduction_sft.v1",
                "logistics_homeostatic_dpo.v1",
            }
            for r in rows:
                meta = r.get("sash_meta") or r.get("dpo_meta") or {}
                sch = meta["stream_schema"]
                if sch in m13_core_schemas:
                    ok_sch, errs = validate_stream_record_schema_exclusivity(r, sch)
                    self.assertTrue(ok_sch, f"{sch}: {errs}")
                self.assertEqual(scan_secret_leaks(r), [])
                if "rejected_response" in r:
                    think_ok, hdr_ok = check_dpo_heading_and_think_parity(r)
                    self.assertTrue(think_ok, f"{sch}: think parity failed")
                    self.assertTrue(hdr_ok, f"{sch}: heading skeleton parity failed")
                if sch == "epistemic_assisted_sft.v1":
                    asst = r["messages"][-1]["content"]
                    obj = json.loads(asst.split("</think>\n", 1)[1])
                    stream_a_caps.append(obj["capability"])
            self.assertEqual(stream_a_caps.count("epistemic.consult"), 14)
            self.assertEqual(stream_a_caps.count("epistemic.search"), 14)

    def test_security_sanitizer_and_i2_domain_purity(self) -> None:
        raw = "[Epistemic Advisory]: hidden tip\nDEEPSEEK_API_KEY=sk-1234567890abcdef12345678\nLOC_01 ok"
        clean = sanitize_text_zero_secrets_and_advisory(raw)
        self.assertNotIn("Epistemic Advisory", clean)
        self.assertNotIn("sk-1234567890abcdef12345678", clean)
        self.assertIn("LOC_01 ok", clean)
        self.assertEqual(scan_secret_leaks(clean), [])
        self.assertTrue(bool(scan_secret_leaks({"k": "sk-1234567890abcdef12345678"})))

        # I2 = 0 domain purity scan across harvester, seed generator, emitted seed JSONL, and tests
        i2_forbidden = [
            "pokemon", "firered", "leafgreen", "platinum", "pikachu", "mtmoon", "pewter", "cerulean",
            "arknights", "trials_of_innocence", "hidden_world_hegemony", "slaythespire", "undertale",
            "宝可梦", "口袋妖怪", "火红", "叶绿", "白金", "月见山", "尼比市", "华蓝市", "无罪之庭", "明日方舟",
        ]
        mod_src = (SERVICE_DIR / "flywheel" / "harvest_m13_v47_campaigns.py").read_text(encoding="utf-8").lower()
        seed_src = (SERVICE_DIR / "flywheel" / "epistemic_activation_seed.py").read_text(encoding="utf-8").lower()
        tst_src = Path(__file__).read_text(encoding="utf-8").lower()
        self.assertEqual([w for w in i2_forbidden if w in mod_src], [])
        self.assertEqual([w for w in i2_forbidden if w in seed_src], [])
        tst_head = tst_src.split("def test_security_sanitizer_and_i2_domain_purity")[0]
        self.assertEqual([w for w in i2_forbidden if w in tst_head], [])
        with tempfile.TemporaryDirectory() as tmp:
            seed_audit = build_v47_epistemic_activation_seed_pack(Path(tmp))
            seed_jsonl_low = Path(seed_audit["seed_jsonl"]).read_text(encoding="utf-8").lower()
            self.assertEqual([w for w in i2_forbidden if w in seed_jsonl_low], [])


if __name__ == "__main__":
    unittest.main()
