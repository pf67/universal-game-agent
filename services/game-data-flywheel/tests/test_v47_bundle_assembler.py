"""Unit tests for V4.7 Unified Bundle Assembler, Contract Fixes & Colab v4_7 Resolution (I2 = 0).

Uses strictly domain-agnostic synthetic codes (`GAME_A`, `GAME_B`, `SLICE_X`) with zero
hardcoded game titles or proper nouns outside the explicit `I2 = 0` self-test.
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

from colab.run_qwen4_v4_atomic import resolve_atomic_dataset_files  # noqa: E402
from colab.train_qwen4_lora import build_qwen4_swift_dpo_command  # noqa: E402
from flywheel.epistemic_activation_seed import build_v47_epistemic_activation_seed_pack  # noqa: E402
from flywheel.exporter.atomic_sft_packer import (  # noqa: E402
    canonicalize_v32_prompt_mode_signals,
    compress_concise_think,
    has_fourth_bullet_in_think,
    normalize_tier2_think_max_3_bullets,
)
from flywheel.exporter.v47_bundle_assembler import (  # noqa: E402
    V47BundleConfig,
    assemble_v47_bundle,
    check_epistemic_tool_whitelist_consistency,
    recover_game_id_from_metadata,
    resolve_row_provenance,
)


def _write_unique_png(path: Path, rgb: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (320, 200), rgb).save(path)


def _make_v32_sample(
    *,
    img_rel: str,
    game_id: str,
    group_key: str,
    tier: str,
    step_idx: int,
    source: str = "raw_turn_v1",
    is_dpo: bool = False,
    add_4th_bullet: bool = False,
    put_mode_in_user: bool = False,
    subkind: str = "generic_step",
) -> dict:
    sys_base = (
        "You are AIRI, a general-purpose interactive game agent operating purely through universal atomic observation, input & memory tools.\n"
        "Registered Tools:\n"
        "- ui.surface (ui.observe, ui.screenshot, ui.ocr, ui.act, ui.run_macro)\n"
        "- memory.ledger (memory.query, memory.write, memory.record_rule, memory.register_macro, memory.search_narrative, memory.query_topology)\n"
        "- session.state (session.checkpoint, session.restore)\n\n"
        "Output ONE JSON object only (no markdown outside JSON):\n"
        '1. Optional tool call before acting:\n'
        '   {"mode":"tool_call","capability":"ui.screenshot|ui.ocr|session.checkpoint|session.restore|memory.query_topology|memory.search_narrative|memory.query|memory.write|memory.record_rule|memory.register_macro","input":{...},"rationale":"..."}\n'
        "2. Atomic input action:\n"
        '   {"mode":"act","action":{"op":"click|select|type|press_key|drag|scroll|hover|wait",...},"goalStatus":"in_progress|achieved","rationale":"...","memoryNotes":[{"key":"...","scope":"general","fact":"...","hidden":false}]}\n'
        "General Exploration Rules:\n"
        "- Concise Thinking Mode: when Thinking Mode is ENABLED, write <= 3 concise bullet points inside <think>...</think> (total 180..750 chars), then close </think> and emit ONE strict JSON object.\n"
    )
    if put_mode_in_user:
        sys_txt = sys_base + "- Fast Mode (Tier 1): output NO <think> block and emit ONE strict JSON object directly."
    elif tier == "tier2_escalated":
        sys_txt = sys_base + "Thinking Mode: ENABLED (Tier 2 deliberation). Reason concisely and decisively, then immediately output the single JSON object."
    else:
        sys_txt = sys_base + "Fast Mode: Tier 1 direct decision. Output strict JSON directly."

    usr_txt = (
        "<image>\n\n"
        f"Goal: Advance generic objective {step_idx}.\n\n"
        f"Step {step_idx} | mode=dom | hash=h-{step_idx} | viewport=1280x800 | activeDialog=false | hasCanvas=false\n\n"
        "Interactive Elements (2 enabled, 0 disabled):\n"
        'e1 [button] "Advance Control" @220,300\n'
        'e2 [button] "Idle Control" @460,300'
    )
    if put_mode_in_user:
        usr_txt += (
            "\n\nThinking Mode: ENABLED (Tier 2 deliberation). Reason concisely in <=3 bullets."
            if tier == "tier2_escalated"
            else "\n\nFast Mode: Tier 1 direct decision. Output strict JSON directly."
        )

    act_good = {"mode": "act", "action": {"op": "click", "ref": "e1"}, "goalStatus": "in_progress", "rationale": f"Click e1 to advance step {step_idx}.", "memoryNotes": []}
    act_bad = {"mode": "act", "action": {"op": "click", "ref": "e2"}, "goalStatus": "in_progress", "rationale": f"Click e2 to recheck step {step_idx}.", "memoryNotes": []}

    if tier == "tier2_escalated":
        th_good = (
            f"1) Visual/Diff: Visible screen shows e1 (Advance Control) and e2 (Idle Control) at step {step_idx} with clear diff.\n"
            f"2) Check: Constraints favor advancing through e1 while avoiding stagnant clicks on e2.\n"
            f"3) Decision: click ref=e1 to advance step {step_idx} and confirm state transition."
        )
        if add_4th_bullet:
            th_good += f"\n4) Verify: Confirm step {step_idx} advances cleanly."
        asst = f"<think>\n{th_good}\n</think>\n{json.dumps(act_good, ensure_ascii=False)}"

        th_bad = (
            f"1) Visual/Diff: Visible screen shows e1 (Advance Control) and e2 (Idle Control) at step {step_idx} with clear diff.\n"
            f"2) Check: Re-inspecting e2 before switching controls keeps current panel active.\n"
            f"3) Decision: click ref=e2 to recheck step {step_idx} state."
        )
        if add_4th_bullet:
            th_bad += f"\n4) Verify: Check whether e2 updates step {step_idx}."
        rej = f"<think>\n{th_bad}\n</think>\n{json.dumps(act_bad, ensure_ascii=False)}"
    else:
        asst = json.dumps(act_good, ensure_ascii=False)
        rej = json.dumps(act_bad, ensure_ascii=False)

    meta = {
        "prompt_format_version": "v3.2",
        "diagnostic_policy": "advisory_progress",
        "source": source,
        "category": "tier2_dom" if tier == "tier2_escalated" else "tier1_dom",
        "tier": tier,
        "subkind": subkind,
        "surface": "dom",
        "coord_space": "pixel",
        "viewport": [1280, 800],
        "game_id": game_id,
        "group_key": group_key,
        "run_id": group_key.split(":")[0],
        "scenario_id": f"sc-{step_idx}",
        "valid_refs": ["e1", "e2"],
        "visible_refs": ["e1", "e2"],
        "element_names_by_ref": {"e1": "Advance Control", "e2": "Idle Control"},
    }
    row: dict = {
        "sample_id": f"ut:{group_key}:{step_idx}:{'dpo' if is_dpo else 'sft'}",
        "messages": [
            {"role": "system", "content": sys_txt},
            {"role": "user", "content": usr_txt},
            {"role": "assistant", "content": asst},
        ],
        "images": [img_rel],
    }
    if is_dpo:
        row["rejected_response"] = rej
        row["dpo_meta"] = meta
    else:
        row["sash_meta"] = meta
    return row


class TestV47BundleAssemblerAndContractFixes(unittest.TestCase):
    def test_compress_concise_think_and_normalizer_never_emit_4th_bullet(self) -> None:
        # Short input that previously triggered `4) Verify:` padding in atomic_sft_packer.py
        th = compress_concise_think("", "点击按钮推进。", min_chars=180, max_chars=750, obs_hint="界面就绪。", strategy_hint="核对约束。", action_summary="click e1")
        self.assertFalse(has_fourth_bullet_in_think(f"<think>\n{th}\n</think>\n{{}}"), th)
        self.assertGreaterEqual(len(th), 180)
        self.assertLessEqual(len(th), 750)
        self.assertIn("1) Visual/Diff:", th)
        self.assertIn("2) Check:", th)
        self.assertIn("3) Decision:", th)

        # Folding an existing 4-bullet reply preserves JSON payload byte-for-byte & drops 4th bullet
        old_reply = (
            "<think>\n"
            "1) Visual/Diff: 界面展示主按钮。\n"
            "2) Check: 约束允许直接推进。\n"
            "3) Decision: click e1。\n"
            "4) Verify: 执行后核对画面更新。\n"
            '</think>\n{"mode":"act","action":{"op":"click","ref":"e1"},"rationale":"ok"}'
        )
        fixed, mod = normalize_tier2_think_max_3_bullets(old_reply)
        self.assertTrue(mod)
        self.assertFalse(has_fourth_bullet_in_think(fixed))
        self.assertTrue(fixed.endswith('{"mode":"act","action":{"op":"click","ref":"e1"},"rationale":"ok"}'))

    def test_game_id_recovery_provenance_and_epistemic_whitelist_checker(self) -> None:
        # Recover unknown game_id from group_key
        row_unk = _make_v32_sample(
            img_rel="images/v31_alpha_world/f1.png",
            game_id="unknown",
            group_key="m5_r1:desktop_alpha_world",
            tier="tier1_direct",
            step_idx=1,
        )
        gid, rec = recover_game_id_from_metadata(row_unk)
        self.assertTrue(rec)
        self.assertEqual(gid, "desktop_alpha_world")

        # Provenance classification distinguishes autonomous / teacher_forced / synthetic
        self.assertEqual(resolve_row_provenance({"sash_meta": {"source": "harvest_m13_v47_campaigns"}}), "autonomous")
        self.assertEqual(resolve_row_provenance({"sash_meta": {"source": "walkthrough_video_verified"}}), "teacher_forced")
        self.assertEqual(resolve_row_provenance({"sash_meta": {"source": "epistemic_activation_seed"}}), "synthetic")

        # Epistemic whitelist checker rejects undeclared epistemic.consult
        bad_ep = _make_v32_sample(img_rel="images/a.png", game_id="GAME_A", group_key="g:1", tier="tier2_escalated", step_idx=1)
        bad_ep["messages"][2]["content"] = (
            "<think>\n1) Visual/Diff: A\n2) Check: B\n3) Decision: C\n</think>\n"
            '{"mode":"tool_call","capability":"epistemic.consult","input":{"question":"q"},"rationale":"r"}'
        )
        ok_wl, err_wl = check_epistemic_tool_whitelist_consistency(bad_ep)
        self.assertFalse(ok_wl)
        self.assertIn("epistemic.consult", str(err_wl))

    def test_assemble_v47_bundle_caps_zero_leakage_mode_unification_and_extra_harvest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "v46_base"
            st7_dir = root / "v47_staging"
            extra_dir = root / "step_b_extra"
            out_dir = root / "v47_out"
            base_dir.mkdir()
            st7_dir.mkdir()
            extra_dir.mkdir()

            # Create V4.6 base splits with split-placement mode bugs & 4th bullets to verify automatic repair!
            base_train = []
            for i in range(1, 31):
                img_rel = f"images/base_tr_{i:02d}.png"
                _write_unique_png(base_dir / img_rel, (10 + i, 20 + i, 30 + i))
                gid = "GAME_DOMINANT" if i <= 20 else ("unknown" if i <= 24 else "GAME_DIVERSE")
                tier = "tier2_escalated" if i % 2 == 0 else "tier1_direct"
                base_train.append(
                    _make_v32_sample(
                        img_rel=img_rel,
                        game_id=gid,
                        group_key=f"base_tr_{i:02d}:ep",
                        tier=tier,
                        step_idx=i,
                        add_4th_bullet=(tier == "tier2_escalated" and i <= 10),
                        put_mode_in_user=(i <= 15),
                    )
                )

            base_val = []
            for i in range(1, 5):
                img_rel = f"images/base_val_{i:02d}.png"
                _write_unique_png(base_dir / img_rel, (200 + i, 10 + i, 10 + i))
                base_val.append(
                    _make_v32_sample(
                        img_rel=img_rel,
                        game_id="GAME_VAL_HELD",
                        group_key=f"base_val_{i:02d}:ep",
                        tier="tier2_escalated" if i % 2 == 0 else "tier1_direct",
                        step_idx=i,
                        put_mode_in_user=True,
                    )
                )

            base_dpo = []
            for i in range(1, 11):
                img_rel = f"images/base_dpo_{i:02d}.png"
                _write_unique_png(base_dir / img_rel, (50 + i, 120 + i, 10 + i))
                base_dpo.append(
                    _make_v32_sample(
                        img_rel=img_rel,
                        game_id="GAME_DIVERSE",
                        group_key=f"base_dpo_{i:02d}:ep",
                        tier="tier2_escalated",
                        step_idx=i,
                        is_dpo=True,
                        add_4th_bullet=(i <= 4),
                        put_mode_in_user=True,
                    )
                )

            base_dpo_val = []
            for i in range(1, 3):
                img_rel = f"images/base_dpoval_{i:02d}.png"
                _write_unique_png(base_dir / img_rel, (180 + i, 180 + i, 20 + i))
                base_dpo_val.append(
                    _make_v32_sample(
                        img_rel=img_rel,
                        game_id="GAME_VAL_HELD",
                        group_key=f"base_dpoval_{i:02d}:ep",
                        tier="tier2_escalated",
                        step_idx=i,
                        is_dpo=True,
                    )
                )

            (base_dir / "atomic_v4_6_train.jsonl").write_text("\n".join(json.dumps(x) for x in base_train) + "\n", encoding="utf-8")
            (base_dir / "atomic_v4_6_val.jsonl").write_text("\n".join(json.dumps(x) for x in base_val) + "\n", encoding="utf-8")
            (base_dir / "atomic_v4_6_val_full.jsonl").write_text("\n".join(json.dumps(x) for x in base_val) + "\n", encoding="utf-8")
            (base_dir / "atomic_v4_6_dpo.jsonl").write_text("\n".join(json.dumps(x) for x in base_dpo) + "\n", encoding="utf-8")
            (base_dir / "atomic_v4_6_dpo_val.jsonl").write_text("\n".join(json.dumps(x) for x in base_dpo_val) + "\n", encoding="utf-8")

            # Include the full synthetic routing pack in the event split.
            build_v47_epistemic_activation_seed_pack(st7_dir)

            # Create Step-B extra harvest JSONL (real-screenshot autonomous breakthrough)
            extra_rows = []
            for i in range(1, 5):
                img_rel = f"images/extra_{i:02d}.png"
                _write_unique_png(extra_dir / img_rel, (10 + i, 180 + i, 90 + i))
                extra_rows.append(
                    _make_v32_sample(
                        img_rel=img_rel,
                        game_id="GAME_STEP_B_TD",
                        group_key=f"stepb_{i:02d}:ep",
                        tier="tier2_escalated",
                        step_idx=i,
                        source="step_b_live_harvest",
                        subkind="verified_recovery_breakthrough",
                    )
                )
            extra_jsonl = extra_dir / "step_b_harvest.jsonl"
            extra_jsonl.write_text("\n".join(json.dumps(x) for x in extra_rows) + "\n", encoding="utf-8")

            # Confirm standalone Phase 5 duplicate file is hard-refused!
            dup_p5 = extra_dir / "v47_phase5_campaign_candidates.jsonl"
            dup_p5.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                assemble_v47_bundle(
                    out_dir=out_dir,
                    v46_base_dir=base_dir,
                    v47_staging_dir=st7_dir,
                    extra_harvest_jsonls=[dup_p5],
                    cfg=V47BundleConfig(materialize_images=False),
                )

            cfg = V47BundleConfig(
                sft_exposure_target=60,
                sft_tier1_ratio=0.50,
                sft_tier2_ratio=0.50,
                dpo_exposure_target=60,
                new_event_val_ratio=0.25,  # Tests atomic 6-stream + routing same-split holdout!
                family_cap_rules=[
                    {"family_id": "dominant_family", "max_sft_ratio": 0.15, "max_dpo_ratio": 0.25, "match_tokens": ["game_dominant"]},
                    {"family_id": "unknown_unclassified", "max_sft_ratio": 0.10, "max_dpo_ratio": 0.10, "match_exact_game_ids": ["unknown"]},
                ],
                max_single_synthetic_template_sft_ratio=0.10,
                max_single_synthetic_template_dpo_ratio=0.15,
                materialize_images=True,
            )
            mf = assemble_v47_bundle(
                out_dir=out_dir,
                v46_base_dir=base_dir,
                v47_staging_dir=st7_dir,
                extra_harvest_jsonls=[extra_jsonl],
                cfg=cfg,
            )

            self.assertTrue(mf["gate_passed"], mf["gate_failures"])
            self.assertTrue(mf["anti_leakage"]["zero_leakage_verified"], mf["anti_leakage"])
            self.assertEqual(sum(mf["counts"]["fourth_bullet_fail_by_split"].values()), 0)
            self.assertEqual(sum(mf["counts"]["mode_signal_fail_by_split"].values()), 0)
            self.assertEqual(sum(mf["counts"]["epistemic_whitelist_fail_by_split"].values()), 0)
            self.assertEqual(sum(mf["counts"]["m2_6_fail_by_split"].values()), 0)
            self.assertEqual(sum(mf["counts"]["tier_fail_by_split"].values()), 0)
            self.assertEqual(mf["counts"]["dpo_parity_fail"], 0)

            # Verify hard cap enforced on dominant_family (<= 15% of 60 = 9)
            sft_5d = mf["five_dimensional_distributions"]["train_sft"]
            self.assertLessEqual(sft_5d["by_capped_family"]["dominant_family"]["count"], 9)
            self.assertEqual(sft_5d["cap_violations"], [])
            self.assertEqual(sft_5d["oversampling_violations"], [])
            # Verify provenance explicitly separates autonomous vs synthetic
            self.assertGreater(sft_5d["by_provenance"]["autonomous"], 0)
            self.assertGreater(sft_5d["by_provenance"]["synthetic"], 0)

            # Verify `run_qwen4_v4_atomic.resolve_atomic_dataset_files` recognizes `v4_7` cleanly!
            ds_res = resolve_atomic_dataset_files(out_dir, enable_dpo=True, dry_run=False)
            self.assertEqual(ds_res["dataset_version"], "v4_7")
            self.assertEqual(ds_res["train_jsonl"].name, "atomic_v4_7_train.jsonl")
            self.assertEqual(ds_res["dpo_jsonl"].name, "atomic_v4_7_dpo.jsonl")

            # Verify DPO command passes `--disable_ignore_empty_think true` and defaults to `--max_length 8192`
            dpo_cmd = build_qwen4_swift_dpo_command(
                model_path=root / "m",
                dpo_jsonl=ds_res["dpo_jsonl"],
                output_dir=root / "o",
            )
            self.assertIn("--disable_ignore_empty_think", dpo_cmd)
            self.assertEqual(dpo_cmd[dpo_cmd.index("--max_length") + 1], "8192")

    def test_v47_rc2_colab_training_and_eval_alignment(self) -> None:
        from unittest import mock

        from colab.eval_qwen4_atomic import compare_atomic_models, evaluate_atomic_single_model
        from colab.run_qwen4_v4_atomic import build_parser, run_v4_atomic_relay

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Verify defaults: `--max-length 8192`, `--train-reasoning-effort high`, two-stage SFT+DPO eval!
            args_dpo = build_parser().parse_args(
                [
                    "--work-root", str(root / "w_dpo"),
                    "--sash-dir", str(root / "sash"),
                    "--skip-web-grounding",
                    "--enable-dpo",
                    "--dry-run",
                ]
            )
            self.assertEqual(args_dpo.max_length, 8192)
            self.assertEqual(args_dpo.train_reasoning_effort, "high")
            res_dpo = run_v4_atomic_relay(args_dpo)
            self.assertEqual(res_dpo["effective_train_reasoning_effort"], "high")
            self.assertEqual(res_dpo["train_cmd"][res_dpo["train_cmd"].index("--max_length") + 1], "8192")
            self.assertEqual(res_dpo["dpo_cmd"][res_dpo["dpo_cmd"].index("--max_length") + 1], "8192")
            self.assertIn("--disable_ignore_empty_think", res_dpo["dpo_cmd"])
            eval_cmd = res_dpo["eval_cmd"]
            self.assertIn("--sft-model-dir", eval_cmd)
            self.assertTrue(eval_cmd[eval_cmd.index("--sft-model-dir") + 1].endswith("merged_sft_fp8"))
            self.assertEqual(eval_cmd[eval_cmd.index("--fast-concise-effort") + 1], "high")
            self.assertEqual(eval_cmd[eval_cmd.index("--min-tier1-direct-rate") + 1], "0.98")
            self.assertEqual(eval_cmd[eval_cmd.index("--min-tier2-concise-rate") + 1], "0.8")

            # 2. Verify when ms-swift lacks `--reasoning_effort`, even requested `low` aligns eval to `high`!
            bundle_dir = root / "src_bundle"
            bundle_dir.mkdir(parents=True, exist_ok=True)
            (bundle_dir / "atomic_v4_7_train.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")
            (bundle_dir / "atomic_v4_7_val.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")
            import tarfile

            tar_p = root / "b47.tar"
            with tarfile.open(tar_p, "w") as tf:
                for fn in ("atomic_v4_7_train.jsonl", "atomic_v4_7_val.jsonl"):
                    tf.add(bundle_dir / fn, arcname=fn)
            base_dir = root / "base_fp8"
            base_dir.mkdir(parents=True, exist_ok=True)
            args_g4 = build_parser().parse_args(
                [
                    "--bundle-tar", str(tar_p),
                    "--drive-root", str(root / "drv"),
                    "--work-root", str(root / "wrk"),
                    "--local-base-dir", str(base_dir),
                    "--sash-replay-count", "0",
                    "--general-replay-count", "0",
                    "--skip-web-grounding",
                    "--train-reasoning-effort", "low",
                    "--skip-merge",
                    "--skip-export",
                    "--skip-eval",
                ]
            )
            with (
                mock.patch("colab.run_qwen4_v4_atomic._prepare_base_model", return_value=base_dir),
                mock.patch("colab.run_qwen4_v4_atomic._probe_swift_supported_flags", return_value={"--tuner_type", "--torch_dtype"}),
                mock.patch("colab.run_qwen4_v4_atomic._run_subprocess"),
            ):
                res_g4 = run_v4_atomic_relay(args_g4)
            self.assertEqual(res_g4["dataset_version"], "v4_7")
            self.assertEqual(res_g4["effective_train_reasoning_effort"], "high")
            self.assertEqual(res_g4["eval_cmd"][res_g4["eval_cmd"].index("--fast-concise-effort") + 1], "high")

            # 3. Verify `eval_qwen4_atomic` fast_concise_effort='high' & two-stage SFT vs DPO comparison report
            img = root / "ev_img.png"
            _write_unique_png(img, (40, 80, 120))
            val_rows = [
                _make_v32_sample(
                    img_rel="ev_img.png",
                    game_id="generic_dom_eval",
                    group_key="ev:t1",
                    tier="tier1_direct",
                    step_idx=1,
                ),
                _make_v32_sample(
                    img_rel="ev_img.png",
                    game_id="generic_dom_eval",
                    group_key="ev:t2",
                    tier="tier2_escalated",
                    step_idx=2,
                ),
            ]
            val_jsonl = root / "ev_val.jsonl"
            val_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")

            class _EffortStub:
                def __init__(self) -> None:
                    self.reasoning_effort = "off"
                    self.seen: list[tuple[str, bool | None]] = []

                def complete_hf(self, **kwargs: object) -> str:
                    idx = len(self.seen)
                    self.seen.append((self.reasoning_effort, kwargs.get("enable_thinking")))  # type: ignore[arg-type]
                    return str(val_rows[idx]["messages"][-1]["content"])

            stub = _EffortStub()
            single_res = evaluate_atomic_single_model(
                model_dir=root / "m_sft",
                val_jsonl=val_jsonl,
                image_root=root,
                label="v4_sft_qwen4_fp8",
                fast_concise_effort="high",
                min_tier1_direct_rate=0.98,
                min_tier2_concise_rate=0.80,
                client=stub,
            )
            self.assertEqual(stub.seen, [("off", False), ("high", True)])
            self.assertEqual(single_res["fast_concise_effort"], "high")
            self.assertTrue(single_res["metrics"]["gate_passed"], single_res["metrics"])

            cmp_rep = compare_atomic_models(
                model_specs=[
                    ("base_qwen4_fp8", root / "base"),
                    ("v4_sft_qwen4_fp8", root / "merged_sft_fp8"),
                    ("v4_atomic_qwen4_fp8", root / "merged_qwen4_fp8"),
                ],
                val_jsonl=val_jsonl,
                image_root=root,
                out_json=root / "cmp.json",
                out_md=root / "cmp.md",
                fast_concise_effort="high",
                min_tier1_direct_rate=0.98,
                min_tier2_concise_rate=0.80,
                dry_run=True,
            )
            self.assertEqual(cmp_rep["fast_concise_effort"], "high")
            self.assertTrue(cmp_rep["sft_gate_passed"])
            self.assertTrue(cmp_rep["ft_gate_passed"])
            self.assertIn("deltas_ft_minus_sft", cmp_rep)

    def test_v47_assembler_normalizes_absolute_image_paths_and_writes_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_dir = root / "v46_base"
            ext_dir = root / "ext_pack"
            out_dir = root / "out_v47"
            tar_staging = root / "atomic_v4_7_bundle.tar.staging"

            for idx, name in enumerate(("tr1", "val1", "dpo1", "dpov1", "ext1"), start=1):
                p = (ext_dir if name == "ext1" else base_dir) / "images" / f"{name}.png"
                _write_unique_png(p, (idx * 35 % 250, idx * 61 % 250, idx * 89 % 250))

            (base_dir / "atomic_v4_6_train.jsonl").write_text(
                json.dumps(_make_v32_sample(img_rel="images/tr1.png", game_id="generic_a", group_key="g:tr1", tier="tier1_direct", step_idx=1)) + "\n",
                encoding="utf-8",
            )
            val_r = _make_v32_sample(img_rel="images/val1.png", game_id="generic_b", group_key="g:val1", tier="tier2_escalated", step_idx=2)
            (base_dir / "atomic_v4_6_val.jsonl").write_text(json.dumps(val_r) + "\n", encoding="utf-8")
            (base_dir / "atomic_v4_6_val_full.jsonl").write_text(json.dumps(val_r) + "\n", encoding="utf-8")
            (base_dir / "atomic_v4_6_dpo.jsonl").write_text(
                json.dumps(_make_v32_sample(img_rel="images/dpo1.png", game_id="generic_c", group_key="g:dpo1", tier="tier2_escalated", step_idx=3, is_dpo=True)) + "\n",
                encoding="utf-8",
            )
            (base_dir / "atomic_v4_6_dpo_val.jsonl").write_text(
                json.dumps(_make_v32_sample(img_rel="images/dpov1.png", game_id="generic_d", group_key="g:dpov1", tier="tier2_escalated", step_idx=4, is_dpo=True)) + "\n",
                encoding="utf-8",
            )

            # External harvest row referencing an ABSOLUTE image path (simulating Step B's G:/... paths!)
            abs_img = str((ext_dir / "images" / "ext1.png").resolve()).replace("\\", "/")
            ext_row = _make_v32_sample(img_rel=abs_img, game_id="generic_ext", group_key="g:ext1", tier="tier2_escalated", step_idx=5)
            ext_jsonl = ext_dir / "sft.jsonl"
            ext_jsonl.write_text(json.dumps(ext_row) + "\n", encoding="utf-8")

            seed = build_v47_epistemic_activation_seed_pack(root / "seed")
            mf = assemble_v47_bundle(
                out_dir=out_dir,
                v46_base_dir=base_dir,
                epistemic_seed_jsonl=seed["seed_jsonl"],
                extra_harvest_jsonls=[ext_jsonl],
                # Leave room for the absolute-path row after scarce routing samples.
                cfg=V47BundleConfig(sft_exposure_target=seed["total_emitted"] + 2, dpo_exposure_target=10,
                                    materialize_images=True),
                pack_tar_path=tar_staging,
            )
            self.assertTrue(mf["gate_passed"], mf["gate_failures"])
            self.assertEqual(mf["counts"]["non_portable_image_paths"], 0)
            self.assertEqual(mf["counts"]["missing_materialized_images"], 0)
            # Confirm emitted JSONL contains only clean relative paths and `.sha256` file was written!
            # The external event can also fall in validation after the seed pool grows.
            emitted = [json.loads(ln) for split in ("train", "val_full")
                       for ln in (out_dir / f"atomic_v4_7_{split}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            external = [r for r in emitted if r["sash_meta"].get("game_id") == "generic_ext"]
            self.assertEqual(len(external), 1)
            self.assertTrue(external[0]["images"][0].startswith("images/v47_harvest/"))
            self.assertTrue(tar_staging.is_file())
            sha_p = root / "atomic_v4_7_bundle.tar.staging.sha256"
            self.assertTrue(sha_p.is_file())
            self.assertIn(mf["archive"]["sha256"], sha_p.read_text(encoding="utf-8"))

    def test_v47_assembler_i2_zero_domain_purity(self) -> None:
        i2_forbidden = [
            "pokemon", "firered", "leafgreen", "platinum", "pikachu", "mtmoon", "pewter", "cerulean",
            "arknights", "trials_of_innocence", "hidden_world_hegemony", "slaythespire", "undertale",
            "宝可梦", "口袋妖怪", "火红", "叶绿", "白金", "月见山", "尼比市", "华蓝市", "无罪之庭", "明日方舟",
        ]
        asm_src = (SERVICE_DIR / "flywheel" / "exporter" / "v47_bundle_assembler.py").read_text(encoding="utf-8").lower()
        self.assertEqual([w for w in i2_forbidden if w in asm_src], [])
        tst_head = Path(__file__).read_text(encoding="utf-8").lower().split("def test_v47_assembler_i2_zero_domain_purity")[0]
        self.assertEqual([w for w in i2_forbidden if w in tst_head], [])


if __name__ == "__main__":
    unittest.main()
