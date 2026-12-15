from __future__ import annotations

import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

from PIL import Image

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.exporter.atomic_sft_packer import (  # noqa: E402
    _make_sample,
    build_atomic_system_prompt_v32,
)
from flywheel.exporter.v46_bundle_assembler import (  # noqa: E402
    V46BundleConfig,
    _ensure_canonical_sample_id,
    _extract_canonical_episode_key,
    _extract_canonical_episode_keys,
    assemble_v46_rc1_bundle,
    check_tier_category_think_conflict,
    normalize_and_enforce_tier_consistency,
    verify_v46_cross_split_zero_leakage,
)


def _make_png(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (320, 200), color).save(path)


def _sample_v32(
    *,
    img_rel: str,
    group_key: str,
    game_id: str,
    reply_obj: dict,
    think: str = "",
    subkind: str = "raw_step",
    is_dpo: bool = False,
    rejected_obj: dict | None = None,
    extra_user: str = "",
) -> dict:
    sys_p, caps = build_atomic_system_prompt_v32(surface_mode="dom", goal="Complete level.")
    usr = (
        "<image>\n\nGoal: Complete level.\n\n"
        "Step 3 | mode=dom | hash=h3 | viewport=1280x800 | activeDialog=false | hasCanvas=false\n\n"
        "Working Memory:\n(empty)\n\n"
        'Interactive Elements (2 enabled, 0 disabled):\ne1 [button] "Confirm" (300, 400)\ne2 [button] "Cancel" (600, 400)\n\n'
        + (extra_user + "\n\n" if extra_user else "")
        + (
            "Thinking Mode: ENABLED (Tier 2 deliberation)."
            if think
            else "Fast Mode: Tier 1 direct decision."
        )
    )
    js = json.dumps(reply_obj, ensure_ascii=False, separators=(",", ":"))
    ast = f"<think>\n{think}\n</think>\n{js}" if think else js
    meta = {
        "prompt_format_version": "v3.2",
        "diagnostic_policy": "advisory_progress",
        "surface": "dom",
        "coord_space": "pixel",
        "viewport": [1280, 800],
        "category": "tier2_dom" if think else "tier1_dom",
        "tier": "tier2_escalated" if think else "tier1_direct",
        "game_id": game_id,
        "subkind": subkind,
        "group_key": group_key,
        "sample_id": f"sid:{group_key}:{img_rel}:{'dpo' if is_dpo else 'sft'}",
        "valid_refs": ["e1", "e2"],
        "allowed_capabilities": caps,
        "element_names_by_ref": {"e1": "Confirm", "e2": "Cancel"},
    }
    if not is_dpo:
        return _make_sample(system_prompt=sys_p, user_text=usr, assistant_reply=ast, images=[img_rel], meta=meta)
    rej_js = json.dumps(
        rejected_obj
        or {"mode": "act", "action": {"op": "wait", "ms": 1000}, "goalStatus": "in_progress", "rationale": "Wait", "memoryNotes": []},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    rej_reply = (
        f"<think>\n1) Cost & Legality: Review current controls.\n2) Board Evaluation: Pause briefly before committing.\n3) Action Verification: Wait one beat.\n</think>\n{rej_js}"
        if think
        else rej_js
    )
    return {
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": usr},
            {"role": "assistant", "content": ast},
        ],
        "rejected_response": rej_reply,
        "images": [img_rel],
        "dpo_meta": meta,
    }


class TestV46BundleAssembler(unittest.TestCase):
    def test_assemble_rc1_merges_sources_blocks_three_level_val_leakage_and_packs_tar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v45 = root / "v45"
            f1 = root / "f1"
            f2 = root / "f2"
            out_rc1 = root / "rc1"

            # Distinct images for baseline train/val, F1, F2, plus a deliberate byte-identical image colliding with V4.5 val!
            _make_png(v45 / "images/tr1.png", (10, 20, 30))
            _make_png(v45 / "images/va1.png", (200, 10, 10))
            _make_png(v45 / "images/dtr1.png", (10, 90, 30))
            _make_png(v45 / "images/dva1.png", (200, 90, 10))
            _make_png(f1 / "images/f1_ok.png", (30, 130, 230))
            _make_png(f1 / "images/f1_leak_img.png", (200, 10, 10))  # SAME bytes as v45/images/va1.png!
            _make_png(f2 / "images/f2_ep1.png", (60, 160, 60))
            _make_png(f2 / "images/f2_ep2.png", (90, 60, 190))

            act_e1 = {"mode": "act", "action": {"op": "click", "ref": "e1"}, "goalStatus": "in_progress", "rationale": "Click e1.", "memoryNotes": []}
            tool_sn = {"mode": "tool_call", "capability": "memory.search_narrative", "input": {"query": "Harbor"}, "rationale": "Search archive first."}
            deep_th = (
                "1) Cost & Legality: Confirm button e1 is enabled.\n"
                "2) Board Evaluation: Verifying archived record prevents wrong choice.\n"
                "3) Action Verification: Execute verified step safely."
            )

            (v45 / "atomic_v4_train.jsonl").write_text(
                json.dumps(_sample_v32(img_rel="images/tr1.png", group_key="raw:base_tr_1", game_id="g_base", reply_obj=act_e1)) + "\n",
                encoding="utf-8",
            )
            val_row = _sample_v32(img_rel="images/va1.png", group_key="raw:base_val_1", game_id="g_base", reply_obj=act_e1)
            (v45 / "atomic_v4_val.jsonl").write_text(json.dumps(val_row) + "\n", encoding="utf-8")
            (v45 / "atomic_v4_val_full.jsonl").write_text(json.dumps(val_row) + "\n", encoding="utf-8")
            (v45 / "atomic_v4_5_dpo.jsonl").write_text(
                json.dumps(_sample_v32(img_rel="images/dtr1.png", group_key="raw:base_dtr_1", game_id="g_base", reply_obj=act_e1, is_dpo=True)) + "\n",
                encoding="utf-8",
            )
            (v45 / "atomic_v4_5_dpo_val.jsonl").write_text(
                json.dumps(_sample_v32(img_rel="images/dva1.png", group_key="raw:base_dva_1", game_id="g_base", reply_obj=act_e1, is_dpo=True)) + "\n",
                encoding="utf-8",
            )

            # F1 has 1 clean detoxed SFT, 1 byte-identical image leak against val (MUST BE BLOCKED!), and 1 directive leak (MUST BE BLOCKED!)
            f1_rows = [
                _sample_v32(img_rel="images/f1_ok.png", group_key="mrs:f1_ep1:e0", game_id="g_rpg", reply_obj=act_e1, subkind="detoxed_recovery_sft"),
                _sample_v32(img_rel="images/f1_leak_img.png", group_key="mrs:f1_other:e0", game_id="g_rpg", reply_obj=act_e1, subkind="detoxed_recovery_sft"),
                _sample_v32(
                    img_rel="images/f1_ok.png",
                    group_key="mrs:f1_leaked_dir:e0",
                    game_id="g_rpg",
                    reply_obj=act_e1,
                    subkind="detoxed_recovery_sft",
                    extra_user="[Meta-Recovery Directive (4/6 steps left)]: Click e1.",
                ),
            ]
            (f1 / "detoxed_recovery_sft.jsonl").write_text("\n".join(json.dumps(r) for r in f1_rows) + "\n", encoding="utf-8")
            (f1 / "repetition_guard_sft.jsonl").write_text("", encoding="utf-8")
            (f1 / "same_context_dpo.jsonl").write_text("", encoding="utf-8")

            # F2 has 2 distinct new episodes -> holdout splits 1 into val/dpo_val and 1 into train/dpo_train with ZERO overlap!
            f2_sft = [
                _sample_v32(img_rel="images/f2_ep1.png", group_key="narr:ep_new_1", game_id="g_story", reply_obj=tool_sn, think=deep_th, subkind="narrative_retrieval_tool_call"),
                _sample_v32(img_rel="images/f2_ep2.png", group_key="narr:ep_new_2", game_id="g_story", reply_obj=tool_sn, think=deep_th, subkind="narrative_retrieval_tool_call"),
            ]
            f2_dpo = [
                _sample_v32(img_rel="images/f2_ep1.png", group_key="narr:ep_new_1", game_id="g_story", reply_obj=tool_sn, think=deep_th, subkind="narrative_retrieval_vs_blind_guess_dpo", is_dpo=True),
                _sample_v32(img_rel="images/f2_ep2.png", group_key="narr:ep_new_2", game_id="g_story", reply_obj=tool_sn, think=deep_th, subkind="narrative_retrieval_vs_blind_guess_dpo", is_dpo=True),
            ]
            (f2 / "narrative_retrieval_sft.jsonl").write_text("\n".join(json.dumps(r) for r in f2_sft) + "\n", encoding="utf-8")
            (f2 / "narrative_retrieval_dpo.jsonl").write_text("\n".join(json.dumps(r) for r in f2_dpo) + "\n", encoding="utf-8")
            (f2 / "tactical_depth_sft.jsonl").write_text("", encoding="utf-8")
            (f2 / "tactical_depth_dpo.jsonl").write_text("", encoding="utf-8")

            tar_out = root / "atomic_v4_6_bundle_rc1.tar"
            manifest = assemble_v46_rc1_bundle(
                out_dir=out_rc1,
                v45_staging_dir=v45,
                f1_live_harvest_dirs=[f1],
                f2_strategic_depth_dirs=[f2],
                cfg=V46BundleConfig(
                    seed=42,
                    holdout_val_ratio=0.5,
                    f1_detoxed_sft_weight=2,
                    f2_narrative_tool_sft_weight=3,
                    materialize_images=True,
                ),
                pack_tar_path=tar_out,
            )

            self.assertTrue(manifest["counts"]["all_m2_6_passed"])
            self.assertTrue(manifest["anti_leakage"]["zero_leakage_verified"])
            self.assertEqual(manifest["counts"]["decision_audit_residuals"], 0)
            self.assertEqual(manifest["counts"]["mrs_directive_leaks_sft"], 0)
            # 1 base train + 1*2 F1 clean + 1*3 F2 train = 6 train rows (leaked image & leaked directive dropped!)
            self.assertEqual(manifest["counts"]["train_total"], 6)
            # 1 base val + 1 held-out F2 episode = 2 val rows
            self.assertEqual(manifest["counts"]["val_full_total"], 2)
            # 1 base dpo + 1 F2 dpo train = 2; 1 base dpo val + 1 F2 dpo val = 2
            self.assertEqual(manifest["counts"]["dpo_train_total"], 2)
            self.assertEqual(manifest["counts"]["dpo_val_total"], 2)
            self.assertEqual(manifest["drop_stats"].get("f1_detoxed_sft:val_image_sha256_collision"), 1)
            self.assertEqual(manifest["drop_stats"].get("f1_detoxed_recovery_sft:mrs_directive_leak"), 1)
            # Verify optional .tar & .sha256 packing
            self.assertTrue(tar_out.is_file())
            self.assertTrue(tar_out.with_name(tar_out.name + ".sha256").is_file())
            with tarfile.open(tar_out, "r") as tf:
                names = set(tf.getnames())
            self.assertIn("atomic_v4_6_train.jsonl", names)
            self.assertIn("atomic_v4_6_val.jsonl", names)
            self.assertIn("atomic_v4_6_val_full.jsonl", names)
            self.assertIn("atomic_v4_6_dpo.jsonl", names)
            self.assertIn("atomic_v4_6_dpo_val.jsonl", names)
            self.assertNotIn("atomic_v4_train.jsonl", names)
            self.assertNotIn("atomic_v4_val.jsonl", names)
            self.assertIn("v4_6_rc1_manifest.json", names)
            self.assertEqual(manifest["counts"]["tier_conflict_count"], 0)
            self.assertTrue(manifest["counts"]["all_tier_consistent"])

            # Verify strict cross-process contract with `colab/run_qwen4_v4_atomic.py:resolve_atomic_dataset_files`!
            from colab.run_qwen4_v4_atomic import resolve_atomic_dataset_files

            resolved = resolve_atomic_dataset_files(out_rc1, enable_dpo=True)
            self.assertEqual(resolved["dataset_version"], "v4_6")
            self.assertEqual(resolved["train_jsonl"].name, "atomic_v4_6_train.jsonl")
            self.assertEqual(resolved["val_jsonl"].name, "atomic_v4_6_val.jsonl")
            self.assertEqual(resolved["dpo_jsonl"].name, "atomic_v4_6_dpo.jsonl")
            self.assertEqual(resolved["dpo_val_jsonl"].name, "atomic_v4_6_dpo_val.jsonl")

    def test_tier_category_think_consistency_repair_and_rejection(self) -> None:
        act_e1 = {"mode": "act", "action": {"op": "click", "ref": "e1"}, "goalStatus": "in_progress", "rationale": "Click e1.", "memoryNotes": []}
        deep_th = "1) Visual/Diff: Check button state.\n2) Check: Confirm target.\n3) Decision: click e1."

        # 1) Legacy V4.5 drift: category='tier1_dom' while tier='tier2_escalated' AND non-empty `<think>` -> repaired to 'tier2_dom'
        r_t1_drift = _sample_v32(img_rel="images/a.png", group_key="g1", game_id="g", reply_obj=act_e1, think=deep_th)
        r_t1_drift["sash_meta"]["category"] = "tier1_dom"
        r_t1_drift["sash_meta"]["tier"] = "tier2_escalated"
        fixed_1, drop_1, rep_1 = normalize_and_enforce_tier_consistency(r_t1_drift)
        self.assertIsNotNone(fixed_1)
        self.assertIsNone(drop_1)
        self.assertTrue(rep_1)
        self.assertEqual(fixed_1["sash_meta"]["category"], "tier2_dom")
        self.assertEqual(fixed_1["sash_meta"]["tier"], "tier2_escalated")
        self.assertTrue(check_tier_category_think_conflict(fixed_1)["ok"])

        # 2) Legacy V4.5 drift: category='tier2_dom' while tier='tier1_direct' AND NO `<think>` -> repaired to 'tier1_dom'
        r_t2_drift = _sample_v32(img_rel="images/b.png", group_key="g2", game_id="g", reply_obj=act_e1, think="")
        r_t2_drift["sash_meta"]["category"] = "tier2_dom"
        r_t2_drift["sash_meta"]["tier"] = "tier1_direct"
        fixed_2, drop_2, rep_2 = normalize_and_enforce_tier_consistency(r_t2_drift)
        self.assertIsNotNone(fixed_2)
        self.assertIsNone(drop_2)
        self.assertTrue(rep_2)
        self.assertEqual(fixed_2["sash_meta"]["category"], "tier1_dom")
        self.assertEqual(fixed_2["sash_meta"]["tier"], "tier1_direct")
        self.assertTrue(check_tier_category_think_conflict(fixed_2)["ok"])

        # 3) Truly corrupted: category='tier2_dom' + tier='tier2_escalated' with 0 think -> HARD DROPPED!
        r_broken_t2 = _sample_v32(img_rel="images/c.png", group_key="g3", game_id="g", reply_obj=act_e1, think="")
        r_broken_t2["sash_meta"]["category"] = "tier2_dom"
        r_broken_t2["sash_meta"]["tier"] = "tier2_escalated"
        fixed_3, drop_3, _ = normalize_and_enforce_tier_consistency(r_broken_t2)
        self.assertIsNone(fixed_3)
        self.assertEqual(drop_3, "tier_conflict_tier2_zero_think")

        # 4) Truly corrupted: empty `<think></think>` -> HARD DROPPED!
        r_empty_t = _sample_v32(img_rel="images/d.png", group_key="g4", game_id="g", reply_obj=act_e1, think="")
        r_empty_t["messages"][2]["content"] = "<think>\n   \n</think>\n" + r_empty_t["messages"][2]["content"]
        r_empty_t["sash_meta"]["category"] = "tier2_dom"
        r_empty_t["sash_meta"]["tier"] = "tier2_escalated"
        fixed_4, drop_4, _ = normalize_and_enforce_tier_consistency(r_empty_t)
        self.assertIsNone(fixed_4)
        self.assertEqual(drop_4, "tier_conflict_empty_think")

        # 5) Inherently escalated category (`strategic_depth`) with 0 think -> HARD DROPPED!
        r_sd_zero = _sample_v32(img_rel="images/e.png", group_key="g5", game_id="g", reply_obj=act_e1, think="")
        r_sd_zero["sash_meta"]["category"] = "strategic_depth"
        r_sd_zero["sash_meta"]["tier"] = "tier1_direct"
        fixed_5, drop_5, _ = normalize_and_enforce_tier_consistency(r_sd_zero)
        self.assertIsNone(fixed_5)
        self.assertEqual(drop_5, "tier_conflict_escalated_zero_think")

    def test_astra_p0_same_relpath_different_sha_rekeyed_and_sft_train_x_dpo_val_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v45 = root / "v45"
            f2 = root / "f2"
            out_rc2 = root / "rc2"

            # SAME relative path `images/shared.png` with DIFFERENT content bytes in `dpo_val` vs `f2_train`!
            _make_png(v45 / "images/tr1.png", (10, 20, 30))
            _make_png(v45 / "images/va1.png", (200, 10, 10))
            _make_png(v45 / "images/dtr1.png", (10, 90, 30))
            _make_png(v45 / "images/shared.png", (220, 40, 40))  # DPO val image (red)
            _make_png(f2 / "images/shared.png", (40, 220, 90))   # F2 train image (green — DIFFERENT bytes!)

            act_e1 = {"mode": "act", "action": {"op": "click", "ref": "e1"}, "goalStatus": "in_progress", "rationale": "Click e1.", "memoryNotes": []}
            deep_th = "1) Cost & Legality: Confirm e1 is enabled. 2) Board Evaluation: Verify state cleanly. 3) Action Verification: Click e1 safely."

            (v45 / "atomic_v4_train.jsonl").write_text(
                json.dumps(_sample_v32(img_rel="images/tr1.png", group_key="raw:base_tr_1", game_id="g_base", reply_obj=act_e1)) + "\n",
                encoding="utf-8",
            )
            val_row = _sample_v32(img_rel="images/va1.png", group_key="raw:base_val_1", game_id="g_base", reply_obj=act_e1)
            (v45 / "atomic_v4_val.jsonl").write_text(json.dumps(val_row) + "\n", encoding="utf-8")
            (v45 / "atomic_v4_val_full.jsonl").write_text(json.dumps(val_row) + "\n", encoding="utf-8")
            (v45 / "atomic_v4_5_dpo.jsonl").write_text(
                json.dumps(_sample_v32(img_rel="images/dtr1.png", group_key="raw:base_dtr_1", game_id="g_base", reply_obj=act_e1, is_dpo=True)) + "\n",
                encoding="utf-8",
            )
            (v45 / "atomic_v4_5_dpo_val.jsonl").write_text(
                json.dumps(_sample_v32(img_rel="images/shared.png", group_key="raw:base_dva_1", game_id="g_base", reply_obj=act_e1, is_dpo=True)) + "\n",
                encoding="utf-8",
            )

            f2_row = _sample_v32(img_rel="images/shared.png", group_key="tact:ep_green_1", game_id="g_tact", reply_obj=act_e1, think=deep_th, subkind="tactical_depth_live_sft")
            (f2 / "tactical_depth_sft.jsonl").write_text(json.dumps(f2_row) + "\n", encoding="utf-8")
            (f2 / "narrative_retrieval_sft.jsonl").write_text("", encoding="utf-8")
            (f2 / "narrative_retrieval_dpo.jsonl").write_text("", encoding="utf-8")
            (f2 / "tactical_depth_dpo.jsonl").write_text("", encoding="utf-8")

            manifest = assemble_v46_rc1_bundle(
                out_dir=out_rc2,
                v45_staging_dir=v45,
                f2_strategic_depth_dirs=[f2],
                cfg=V46BundleConfig(holdout_val_ratio=0.0, materialize_images=True),
            )
            # Same-path different-SHA conflict MUST be safely re-keyed, NEVER silently aliased to dpo_val!
            self.assertEqual(manifest["anti_leakage"]["image_path_conflicts_rekeyed"], 1)
            self.assertTrue(manifest["anti_leakage"]["zero_leakage_verified"])
            self.assertEqual(manifest["anti_leakage"]["train_dpo_val_image_rel_path_overlap"], 0)
            self.assertEqual(manifest["anti_leakage"]["train_dpo_val_image_sha256_overlap"], 0)

            tr_rows = [json.loads(ln) for ln in (out_rc2 / "atomic_v4_6_train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            f2_tr = next(r for r in tr_rows if (r.get("sash_meta") or {}).get("game_id") == "g_tact")
            self.assertTrue(f2_tr["images"][0].startswith("images/content_addressed/"))
            # Verify materialized bytes match the GREEN f2 image, NOT the RED dpo_val image!
            self.assertEqual((out_rc2 / f2_tr["images"][0]).read_bytes(), (f2 / "images/shared.png").read_bytes())
            self.assertNotEqual((out_rc2 / f2_tr["images"][0]).read_bytes(), (v45 / "images/shared.png").read_bytes())

            # Full cross-split matrix MUST detect `SFT train x DPO val` leakage!
            leaked_check = verify_v46_cross_split_zero_leakage(
                train_sft=[_sample_v32(img_rel="images/shared.png", group_key="raw:base_dva_1", game_id="g", reply_obj=act_e1)],
                dpo_train=[],
                val_fast=[],
                val_full=[],
                dpo_val=[_sample_v32(img_rel="images/shared.png", group_key="raw:base_dva_1", game_id="g", reply_obj=act_e1, is_dpo=True)],
                img_plan={"images/shared.png": v45 / "images/shared.png"},
                img_plan_sha={"images/shared.png": "deadbeef"},
                sha_cache={},
            )
            self.assertFalse(leaked_check["zero_leakage_verified"])
            self.assertEqual(leaked_check["train_dpo_val_group_overlap"], 1)
            self.assertEqual(leaked_check["train_dpo_val_image_rel_path_overlap"], 1)
            self.assertEqual(leaked_check["train_dpo_val_image_sha256_overlap"], 1)

            # Fail-closed tar AND JSONL refusal when `verify_v46_cross_split_zero_leakage` reports leakage!
            from unittest import mock

            bad_out = root / "rc2_fail"
            bad_tar = root / "must_not_exist.tar"
            with mock.patch(
                "flywheel.exporter.v46_bundle_assembler.verify_v46_cross_split_zero_leakage",
                return_value={**leaked_check, "zero_leakage_verified": False},
            ):
                with self.assertRaises(RuntimeError):
                    assemble_v46_rc1_bundle(
                        out_dir=bad_out,
                        v45_staging_dir=v45,
                        cfg=V46BundleConfig(materialize_images=False),
                        pack_tar_path=bad_tar,
                    )
            self.assertFalse(bad_tar.exists())
            # Fail-closed write-after-gate: NONE of the 5 JSONL files may exist on disk when gate fails!
            for jf in (
                "atomic_v4_6_train.jsonl",
                "atomic_v4_6_val.jsonl",
                "atomic_v4_6_val_full.jsonl",
                "atomic_v4_6_dpo.jsonl",
                "atomic_v4_6_dpo_val.jsonl",
            ):
                self.assertFalse((bad_out / jf).exists(), f"Fail-closed violated: {jf} written despite failed gate!")

    def test_astra_r3_mandatory_category_and_unified_canonical_episode_key(self) -> None:
        act_e1 = {"mode": "act", "action": {"op": "click", "ref": "e1"}, "goalStatus": "in_progress", "rationale": "Click e1.", "memoryNotes": []}
        # 1) Missing/blank `category` MUST be flagged as conflict & rejected!
        r_no_cat = _sample_v32(img_rel="images/a.png", group_key="raw:R1:S1", game_id="g", reply_obj=act_e1, think="")
        r_no_cat["sash_meta"]["category"] = ""
        self.assertFalse(check_tier_category_think_conflict(r_no_cat)["ok"])
        self.assertIn("missing_category", check_tier_category_think_conflict(r_no_cat)["reasons"])
        fixed_no_cat, drop_no_cat, _ = normalize_and_enforce_tier_consistency(r_no_cat)
        self.assertIsNone(fixed_no_cat)
        self.assertEqual(drop_no_cat, "tier_conflict_missing_category")

        # 2) Unified canonical episode key: `raw:R:S`, `R:S`, `R/S`, `R\S`, and `(run_id=R, scenario_id=S)` ALL match!
        variants = [
            {"sash_meta": {"group_key": "raw:RunAlpha:Scene1"}},
            {"sash_meta": {"group_key": "RunAlpha:Scene1"}},
            {"sash_meta": {"group_key": "RunAlpha/Scene1"}},
            {"sash_meta": {"group_key": r"RunAlpha\Scene1"}},
            {"sash_meta": {"run_id": "RunAlpha", "scenario_id": "Scene1"}},
        ]
        canon = {_extract_canonical_episode_key(v) for v in variants}
        self.assertEqual(canon, {"runalpha/scene1"})

        # 3) Keyless row MUST NOT bypass `verify_v46_cross_split_zero_leakage`!
        r_keyless = _sample_v32(img_rel="images/a.png", group_key="", game_id="g", reply_obj=act_e1, think="")
        chk_keyless = verify_v46_cross_split_zero_leakage(
            train_sft=[r_keyless],
            dpo_train=[],
            val_fast=[],
            val_full=[],
            dpo_val=[],
            img_plan={},
            img_plan_sha={},
            sha_cache={},
        )
        self.assertFalse(chk_keyless["zero_leakage_verified"])
        self.assertEqual(chk_keyless["missing_group_key_total"], 1)

    def test_astra_r4_unconditional_dpo_think_parity_blocks_legacy_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v45 = root / "v45"
            out_rc = root / "rc_r4"
            _make_png(v45 / "images/tr1.png", (10, 20, 30))
            _make_png(v45 / "images/va1.png", (200, 10, 10))
            _make_png(v45 / "images/dtr_ok.png", (20, 120, 40))
            _make_png(v45 / "images/dtr_bad1.png", (20, 120, 80))
            _make_png(v45 / "images/dtr_bad2.png", (20, 120, 120))
            _make_png(v45 / "images/dva_ok.png", (180, 80, 10))

            act_e1 = {"mode": "act", "action": {"op": "click", "ref": "e1"}, "goalStatus": "in_progress", "rationale": "Click e1.", "memoryNotes": []}
            act_wait = {"mode": "act", "action": {"op": "wait", "ms": 1000}, "goalStatus": "in_progress", "rationale": "Wait.", "memoryNotes": []}
            deep_th = (
                "1) Cost & Legality: Button e1 is enabled.\n"
                "2) Board Evaluation: Direct action progresses state.\n"
                "3) Action Verification: Execute e1."
            )

            (v45 / "atomic_v4_train.jsonl").write_text(
                json.dumps(_sample_v32(img_rel="images/tr1.png", group_key="raw:base_tr_1", game_id="g_base", reply_obj=act_e1)) + "\n",
                encoding="utf-8",
            )
            val_row = _sample_v32(img_rel="images/va1.png", group_key="raw:base_val_1", game_id="g_base", reply_obj=act_e1)
            (v45 / "atomic_v4_val.jsonl").write_text(json.dumps(val_row) + "\n", encoding="utf-8")
            (v45 / "atomic_v4_val_full.jsonl").write_text(json.dumps(val_row) + "\n", encoding="utf-8")

            # Clean legacy DPO (both have <think>) vs 2 asymmetric legacy DPOs WITHOUT `require_think_parity` or `stage`!
            dpo_ok = _sample_v32(img_rel="images/dtr_ok.png", group_key="raw:base_dtr_ok", game_id="g_base", reply_obj=act_e1, think=deep_th, is_dpo=True)
            dpo_chosen_think_rej_bare = _sample_v32(
                img_rel="images/dtr_bad1.png", group_key="raw:base_dtr_bad1", game_id="g_base", reply_obj=act_e1, think=deep_th, is_dpo=True
            )
            dpo_chosen_think_rej_bare["rejected_response"] = json.dumps(act_wait, ensure_ascii=False, separators=(",", ":"))
            dpo_chosen_bare_rej_think = _sample_v32(
                img_rel="images/dtr_bad2.png", group_key="raw:base_dtr_bad2", game_id="g_base", reply_obj=act_e1, think="", is_dpo=True
            )
            dpo_chosen_bare_rej_think["rejected_response"] = f"<think>\n{deep_th}\n</think>\n" + json.dumps(act_wait, ensure_ascii=False, separators=(",", ":"))

            (v45 / "atomic_v4_5_dpo.jsonl").write_text(
                "\n".join(json.dumps(r) for r in (dpo_ok, dpo_chosen_think_rej_bare, dpo_chosen_bare_rej_think)) + "\n",
                encoding="utf-8",
            )
            (v45 / "atomic_v4_5_dpo_val.jsonl").write_text(
                json.dumps(_sample_v32(img_rel="images/dva_ok.png", group_key="raw:base_dva_ok", game_id="g_base", reply_obj=act_e1, is_dpo=True)) + "\n",
                encoding="utf-8",
            )

            manifest = assemble_v46_rc1_bundle(
                out_dir=out_rc,
                v45_staging_dir=v45,
                cfg=V46BundleConfig(materialize_images=False),
            )
            self.assertTrue(manifest["gate_passed"])
            self.assertEqual(manifest["counts"]["dpo_train_total"], 1)
            self.assertEqual(manifest["counts"]["dpo_think_parity_mismatch_count"], 0)
            self.assertEqual(manifest["counts"]["mrs_directive_leaks_dpo"], 0)
            m26_drops = sum(v for k, v in manifest["drop_stats"].items() if ":m2_6_fail:" in k)
            self.assertGreaterEqual(m26_drops, 2)

    def test_astra_r5_independent_episode_keys_not_shadowed_by_group_key(self) -> None:
        act_e1 = {"mode": "act", "action": {"op": "click", "ref": "e1"}, "goalStatus": "in_progress", "rationale": "Click e1.", "memoryNotes": []}
        # Two rows from the SAME `(run_id, scenario_id)` with DIFFERENT `group_key` (`g1` vs `g2`), different images & sample_ids!
        r_tr = _sample_v32(img_rel="images/tr_distinct.png", group_key="g1", game_id="g", reply_obj=act_e1)
        r_tr["sash_meta"]["sample_id"] = "sid-tr-1"
        r_tr["sash_meta"]["run_id"] = "RunSame"
        r_tr["sash_meta"]["scenario_id"] = "ScSame"

        r_va = _sample_v32(img_rel="images/va_distinct.png", group_key="g2", game_id="g", reply_obj=act_e1)
        r_va["sash_meta"]["sample_id"] = "sid-va-2"
        r_va["sash_meta"]["run_id"] = "RunSame"
        r_va["sash_meta"]["scenario_id"] = "ScSame"

        self.assertIn("runsame/scsame", _extract_canonical_episode_keys(r_tr))
        self.assertIn("runsame/scsame", _extract_canonical_episode_keys(r_va))

        chk = verify_v46_cross_split_zero_leakage(
            train_sft=[r_tr],
            dpo_train=[],
            val_fast=[r_va],
            val_full=[r_va],
            dpo_val=[],
            img_plan={},
            img_plan_sha={"images/tr_distinct.png": "aaa111", "images/va_distinct.png": "bbb222"},
            sha_cache={},
        )
        self.assertFalse(chk["zero_leakage_verified"])
        self.assertEqual(chk["train_val_episode_overlap"], 1)
        self.assertEqual(chk["matrix"]["train_sft_x_val_fast"]["episode_key"], 1)

        # End-to-end `assemble_v46_rc1_bundle` MUST drop the same-episode train row even when group_key/images/sample_id differ!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v45 = root / "v45"
            out_rc = root / "rc_r5"
            _make_png(v45 / "images/tr_distinct.png", (10, 20, 30))
            _make_png(v45 / "images/va_distinct.png", (200, 10, 10))
            _make_png(v45 / "images/tr_clean.png", (40, 120, 60))
            _make_png(v45 / "images/dtr.png", (10, 90, 30))
            _make_png(v45 / "images/dva.png", (200, 90, 10))

            r_clean = _sample_v32(img_rel="images/tr_clean.png", group_key="g_other", game_id="g", reply_obj=act_e1)
            r_clean["sash_meta"]["run_id"] = "RunOther"
            r_clean["sash_meta"]["scenario_id"] = "ScOther"

            (v45 / "atomic_v4_train.jsonl").write_text(
                "\n".join(json.dumps(x) for x in (r_tr, r_clean)) + "\n", encoding="utf-8"
            )
            (v45 / "atomic_v4_val.jsonl").write_text(json.dumps(r_va) + "\n", encoding="utf-8")
            (v45 / "atomic_v4_val_full.jsonl").write_text(json.dumps(r_va) + "\n", encoding="utf-8")
            (v45 / "atomic_v4_5_dpo.jsonl").write_text(
                json.dumps(_sample_v32(img_rel="images/dtr.png", group_key="raw:dtr_ep", game_id="g", reply_obj=act_e1, is_dpo=True)) + "\n",
                encoding="utf-8",
            )
            (v45 / "atomic_v4_5_dpo_val.jsonl").write_text(
                json.dumps(_sample_v32(img_rel="images/dva.png", group_key="raw:dva_ep", game_id="g", reply_obj=act_e1, is_dpo=True)) + "\n",
                encoding="utf-8",
            )

            manifest = assemble_v46_rc1_bundle(
                out_dir=out_rc,
                v45_staging_dir=v45,
                cfg=V46BundleConfig(materialize_images=False),
            )
            self.assertTrue(manifest["gate_passed"])
            self.assertEqual(manifest["counts"]["train_total"], 1)
            self.assertEqual(manifest["drop_stats"].get("v45_train:val_episode_key_collision"), 1)
            self.assertTrue(manifest["anti_leakage"]["zero_leakage_verified"])

    def test_astra_r6_dpo_split_rejects_sash_only_and_empty_split_fails_closed(self) -> None:
        act_e1 = {"mode": "act", "action": {"op": "click", "ref": "e1"}, "goalStatus": "in_progress", "rationale": "Click e1.", "memoryNotes": []}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v45 = root / "v45"
            out_rc = root / "rc_r6_fail"
            tar_out = root / "must_not_emit.tar"
            _make_png(v45 / "images/tr1.png", (10, 20, 30))
            _make_png(v45 / "images/va1.png", (200, 10, 10))
            _make_png(v45 / "images/dtr1.png", (10, 90, 30))
            _make_png(v45 / "images/dva1.png", (200, 90, 10))

            (v45 / "atomic_v4_train.jsonl").write_text(
                json.dumps(_sample_v32(img_rel="images/tr1.png", group_key="raw:tr_1", game_id="g", reply_obj=act_e1)) + "\n",
                encoding="utf-8",
            )
            val_row = _sample_v32(img_rel="images/va1.png", group_key="raw:va_1", game_id="g", reply_obj=act_e1)
            (v45 / "atomic_v4_val.jsonl").write_text(json.dumps(val_row) + "\n", encoding="utf-8")
            (v45 / "atomic_v4_val_full.jsonl").write_text(json.dumps(val_row) + "\n", encoding="utf-8")
            # Put a malformed Tier 1 SFT-only row (ONLY `sash_meta`, NO `rejected_response`) inside `atomic_v4_5_dpo.jsonl`!
            # `expect_dpo=True` MUST drop it -> `dpo_train` becomes empty -> non-empty split gate MUST fail closed!
            bad_sft_in_dpo = _sample_v32(img_rel="images/dtr1.png", group_key="raw:dtr_1", game_id="g", reply_obj=act_e1, is_dpo=False)
            (v45 / "atomic_v4_5_dpo.jsonl").write_text(json.dumps(bad_sft_in_dpo) + "\n", encoding="utf-8")
            (v45 / "atomic_v4_5_dpo_val.jsonl").write_text(
                json.dumps(_sample_v32(img_rel="images/dva1.png", group_key="raw:dva_1", game_id="g", reply_obj=act_e1, is_dpo=True)) + "\n",
                encoding="utf-8",
            )

            with self.assertRaises(RuntimeError) as ctx:
                assemble_v46_rc1_bundle(
                    out_dir=out_rc,
                    v45_staging_dir=v45,
                    cfg=V46BundleConfig(materialize_images=False),
                    pack_tar_path=tar_out,
                )
            self.assertIn("empty_split:dpo_train", str(ctx.exception))
            self.assertFalse(tar_out.exists())
            self.assertFalse((out_rc / "atomic_v4_6_dpo.jsonl").exists())

    def test_astra_r9_missing_sample_id_fails_closed_in_zero_leakage_matrix(self) -> None:
        act_e1 = {"mode": "act", "action": {"op": "click", "ref": "e1"}, "goalStatus": "in_progress", "rationale": "Click e1.", "memoryNotes": []}
        r_no_sid = _sample_v32(img_rel="images/a.png", group_key="raw:tr_1", game_id="g", reply_obj=act_e1)
        r_no_sid["sash_meta"].pop("sample_id", None)
        chk = verify_v46_cross_split_zero_leakage(
            train_sft=[r_no_sid],
            dpo_train=[],
            val_fast=[],
            val_full=[],
            dpo_val=[],
            img_plan={},
            img_plan_sha={"images/a.png": "aaa111"},
            sha_cache={},
        )
        self.assertFalse(chk["zero_leakage_verified"])
        self.assertEqual(chk["missing_sample_id_total"], 1)

        # Row with ONLY legacy `id="abc"` (no canonical `sample_id`) MUST STILL fail closed in zero-leakage check!
        r_legacy_id = _sample_v32(img_rel="images/a.png", group_key="raw:tr_1", game_id="g", reply_obj=act_e1)
        r_legacy_id["sash_meta"].pop("sample_id", None)
        r_legacy_id["id"] = "abc"
        chk_legacy = verify_v46_cross_split_zero_leakage(
            train_sft=[r_legacy_id],
            dpo_train=[],
            val_fast=[],
            val_full=[],
            dpo_val=[],
            img_plan={},
            img_plan_sha={"images/a.png": "aaa111"},
            sha_cache={},
        )
        self.assertFalse(chk_legacy["zero_leakage_verified"])
        self.assertEqual(chk_legacy["missing_sample_id_total"], 1)

        # `_ensure_canonical_sample_id` MUST explicitly backfill top-level `row["sample_id"]` AND `meta["sample_id"]` from `id="abc"`!
        promoted = _ensure_canonical_sample_id(r_legacy_id, ["aaa111"])
        self.assertEqual(promoted.get("sample_id"), "abc")
        self.assertEqual(promoted["sash_meta"].get("sample_id"), "abc")
        chk_promoted = verify_v46_cross_split_zero_leakage(
            train_sft=[promoted],
            dpo_train=[],
            val_fast=[],
            val_full=[],
            dpo_val=[],
            img_plan={},
            img_plan_sha={"images/a.png": "aaa111"},
            sha_cache={},
        )
        self.assertTrue(chk_promoted["zero_leakage_verified"])
        self.assertEqual(chk_promoted["missing_sample_id_total"], 0)


if __name__ == "__main__":
    unittest.main()
