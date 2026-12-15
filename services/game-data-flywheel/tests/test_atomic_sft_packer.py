"""Unit tests for V4 Pure-Atomic SFT packer, Concise-Think compression, eval gate & relay."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import tarfile
import tempfile
import unittest
import zlib
from pathlib import Path
from typing import Any
from unittest import mock

import sys

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from colab.annotate_with_local_vlm import _resolve_local_vlm_device_map  # noqa: E402
from colab.eval_qwen4_atomic import (  # noqa: E402
    compare_atomic_models,
    evaluate_atomic_single_model,
)
from colab.prepare_web_grounding_atomic import prepare_web_grounding_atomic  # noqa: E402
from colab.run_qwen4_v4_atomic import build_parser, run_v4_atomic_relay  # noqa: E402
from flywheel.exporter.atomic_sft_packer import (  # noqa: E402
    _extract_raw_turn_samples,
    build_v4_dpo_pairs,
    compress_concise_think,
    convert_sash_jsonl_to_atomic,
    extract_muvluv_reroll_atomic_samples,
    pack_atomic_v4_dataset,
    validate_atomic_sft_reply,
)


def _write_tiny_png(path: Path, width: int = 32, height: int = 24) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = b"".join(b"\x00" + b"\x11\x77\xcc" * width for _ in range(height))

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


class _StubAtomicClient:
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self._idx = 0
        self.reasoning_effort = "low"
        self.seen_efforts: list[str] = []

    def complete_hf(self, **kwargs: Any) -> str:
        del kwargs
        self.seen_efforts.append(self.reasoning_effort)
        out = self._replies[self._idx % len(self._replies)]
        self._idx += 1
        return out


class TestAtomicV4Pipeline(unittest.TestCase):
    def test_compress_concise_think_bounds_and_strips_boilerplate(self) -> None:
        verbose = (
            ("Player stands below rock cluster; up move produced pixelDiffPrev=0.0000. " * 140)
            + "\nI have thought about this long enough; time to give my answer."
        )
        out = compress_concise_think(verbose, "Switch right to bypass rock wall.")
        self.assertNotIn("thought about this long enough", out.lower())
        self.assertGreaterEqual(len(out), 180)
        self.assertLessEqual(len(out), 750)
        self.assertIn("1) Visual/Diff:", out)
        self.assertIn("3) Decision:", out)

        short_out = compress_concise_think("", "Click confirm.", action_summary="click e12")
        self.assertGreaterEqual(len(short_out), 180)
        self.assertLessEqual(len(short_out), 750)

    def test_validate_atomic_sft_reply_modes_and_rejections(self) -> None:
        # 1. Valid Tier 1 act
        ok_t1 = validate_atomic_sft_reply(
            '{"mode":"act","action":{"op":"press_key","key":"right","repeat":2},"goalStatus":"in_progress","rationale":"Move right."}',
            expect_think=False,
            strict_json=True,
        )
        self.assertTrue(ok_t1["ok"], ok_t1)

        # 2. Valid Tier 2 concise tool_call with region
        th = compress_concise_think("", "Inspect fuzzy lower dialog text before acting.", action_summary="tool_call ui.screenshot")
        ok_tool = validate_atomic_sft_reply(
            f"<think>{th}</think>\n"
            '{"mode":"tool_call","capability":"ui.screenshot","input":{"label":"zoom","region":[0.1,0.6,0.9,0.95]},"rationale":"Zoom dialogue."}',
            expect_think=True,
        )
        self.assertTrue(ok_tool["ok"], ok_tool)

        # 3. Valid run_macro
        ok_macro = validate_atomic_sft_reply(
            '{"mode":"run_macro","macroId":"advance_dialogue","goalStatus":"in_progress","rationale":"Advance dialogue."}',
            expect_think=False,
        )
        self.assertTrue(ok_macro["ok"], ok_macro)

        # 4. Reject dangling <think>
        bad_dangle = validate_atomic_sft_reply('<think>Still thinking forever {"mode":"act"}', expect_think=None)
        self.assertFalse(bad_dangle["ok"])
        self.assertTrue(bad_dangle["dangling_think"])

        # 5. Reject unknown ref
        bad_ref = validate_atomic_sft_reply(
            '{"mode":"act","action":{"op":"click","ref":"e99"},"goalStatus":"in_progress","rationale":"bad ref"}',
            valid_refs=["e1", "e12"],
        )
        self.assertFalse(bad_ref["ok"])
        self.assertIn("Unknown ref", str(bad_ref["error"]))

        # 6. Reject bare ui.screenshot without region
        bad_bare_ss = validate_atomic_sft_reply(
            f"<think>{th}</think>\n"
            '{"mode":"tool_call","capability":"ui.screenshot","input":{},"rationale":"full ss"}',
            expect_think=True,
        )
        self.assertFalse(bad_bare_ss["ok"])
        self.assertIn("region", str(bad_bare_ss["error"]))

        # 7. Reject missing or forbidden decisionAudit
        bad_audit = validate_atomic_sft_reply(
            f"<think>{th}</think>\n"
            '{"mode":"act","action":{"op":"click","ref":"e12"},"goalStatus":"in_progress","rationale":"no audit"}',
            valid_refs=["e12", "e19"],
            expect_think=True,
            require_audit=True,
            forbidden_signatures=["click:让过"],
        )
        self.assertFalse(bad_audit["ok"])

        bad_forb = validate_atomic_sft_reply(
            f"<think>{th}</think>\n"
            + json.dumps(
                {
                    "mode": "act",
                    "action": {"op": "click", "ref": "e19"},
                    "goalStatus": "in_progress",
                    "rationale": "repeat pass",
                    "decisionAudit": {
                        "diagnosisId": "d1",
                        "acknowledgedHypothesisId": "h1",
                        "changedApproach": True,
                        "correctionSummary": "Retry",
                        "verificationPlan": ["Check change"],
                    },
                },
                ensure_ascii=False,
            ),
            valid_refs=["e12", "e19"],
            element_names_by_ref={"e12": "阿格里帕之犬", "e19": "让过"},
            expect_think=True,
            require_audit=True,
            forbidden_signatures=["click:让过", "target:让过"],
        )
        self.assertFalse(bad_forb["ok"])
        self.assertTrue(bad_forb["hit_forbidden"])

        good_audit = validate_atomic_sft_reply(
            f"<think>{th}</think>\n"
            + json.dumps(
                {
                    "mode": "act",
                    "action": {"op": "click", "ref": "e12"},
                    "goalStatus": "in_progress",
                    "rationale": "Switch to dog card.",
                    "decisionAudit": {
                        "diagnosisId": "d1",
                        "acknowledgedHypothesisId": "h1",
                        "changedApproach": True,
                        "correctionSummary": "Click e12 instead of e19.",
                        "verificationPlan": ["Confirm panel opens"],
                    },
                },
                ensure_ascii=False,
            ),
            valid_refs=["e12", "e19"],
            element_names_by_ref={"e12": "阿格里帕之犬", "e19": "让过"},
            expect_think=True,
            require_audit=True,
            forbidden_signatures=["click:让过", "target:让过"],
        )
        self.assertTrue(good_audit["ok"], good_audit)

    def test_pack_atomic_v4_dataset_and_sash_replay_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # Synthetic pixel runs (2 distinct runs so train/val group split covers categories cleanly)
            px_runs: list[Path] = []
            for r_idx, rname in enumerate(("live-v2-px-a", "live-v2-px-b")):
                rdir = root / "pixel" / rname
                rdir.mkdir(parents=True, exist_ok=True)
                sc_dir = rdir / f"T{r_idx + 4}_scene"
                (rdir / "summary.json").write_text(json.dumps({"gameId": "pokemon", "displayName": "Navigate map"}), encoding="utf-8")
                steps = []
                for s_idx in range(1, 8):
                    img = sc_dir / "screens" / f"f{s_idx}.png"
                    _write_tiny_png(img)
                    if s_idx == 2:
                        # Blocked move (uiChanged=False) followed by pivot at s3
                        row = {"stepIndex": s_idx, "enableThinking": True, "actionOp": "press_key", "actionSummary": "press_key up", "uiChanged": False, "rationale": "Try up", "thought": "Move up", "screenshotPath": str(img)}
                    elif s_idx == 3:
                        row = {"stepIndex": s_idx, "enableThinking": True, "actionOp": "press_key", "actionSummary": "press_key right", "uiChanged": True, "rationale": "Pivot right after up blocked.", "thought": "Blocked north, go east. " * 200, "screenshotPath": str(img)}
                    elif s_idx == 4:
                        # Must be filtered out!
                        row = {"stepIndex": s_idx, "enableThinking": True, "actionOp": "press_key", "actionSummary": "press_key up", "uiChanged": True, "rationale": "Tool budget exhausted; selected safe fallback action.", "thought": "fail", "screenshotPath": str(img)}
                    elif s_idx == 5:
                        row = {"stepIndex": s_idx, "enableThinking": False, "actionOp": "press_key", "actionSummary": "press_key a", "uiChanged": True, "rationale": "Confirm dialog.", "thought": "", "screenshotPath": str(img)}
                    else:
                        row = {"stepIndex": s_idx, "enableThinking": s_idx == 1, "actionOp": "press_key", "actionSummary": "press_key down x2", "uiChanged": True, "rationale": "Move down.", "thought": "Open grass path below. " * 30 if s_idx == 1 else "", "screenshotPath": str(img)}
                    steps.append(json.dumps(row, ensure_ascii=False))
                (sc_dir / "steps.jsonl").write_text("\n".join(steps) + "\n", encoding="utf-8")
                px_runs.append(rdir)

            # Synthetic Web/DOM runs (verify Logo chrome leak & pass spam cap & Audit exclusion)
            web_runs: list[Path] = []
            for r_idx, rname in enumerate(("atomic-web-a", "atomic-web-b")):
                wdir = root / "web" / rname
                wdir.mkdir(parents=True, exist_ok=True)
                mdir = wdir / "match-01"
                (wdir / "summary.json").write_text(json.dumps({"gameId": "hidden_world_hegemony", "displayName": "霸权1v1"}), encoding="utf-8")
                w_steps = []
                for s_idx in range(1, 10):
                    img = mdir / "screens" / f"w{s_idx}.png"
                    _write_tiny_png(img)
                    if s_idx == 1:
                        # Chrome Logo click leak -> MUST BE EXCLUDED!
                        row = {"stepIndex": s_idx, "enableThinking": True, "actionOp": "click", "actionSummary": "click 隐秘世界 霸权SECRET WORLD · HEGEMONY", "selectedTargetKey": "SECRET WORLD · HEGEMONY", "uiChanged": True, "rationale": "Click top navigation banner logo", "thought": "oops", "screenshotPath": str(img)}
                    elif 2 <= s_idx <= 6:
                        # 5 pass clicks -> capped at 2!
                        row = {"stepIndex": s_idx, "enableThinking": False, "actionOp": "click", "actionSummary": "click 让过", "selectedTargetKey": "让过", "uiChanged": True, "rationale": f"Click e19 让过 step {s_idx}", "thought": "", "screenshotPath": str(img)}
                    elif s_idx == 7:
                        row = {"stepIndex": s_idx, "enableThinking": True, "actionOp": "type", "actionSummary": 'type "AIRI"', "selectedTargetKey": "AIRI", "uiChanged": True, "rationale": "Type AIRI into e11 textbox.", "thought": "Fill name e11.", "screenshotPath": str(img)}
                    else:
                        row = {"stepIndex": s_idx, "enableThinking": s_idx == 8, "actionOp": "click", "actionSummary": "click 秘密派遣 阿格里帕之犬", "selectedTargetKey": "秘密派遣 阿格里帕之犬", "uiChanged": True, "rationale": "Click e14 dispatch card.", "thought": "Play dog card e14. " * 25 if s_idx == 8 else "", "screenshotPath": str(img)}
                    w_steps.append(json.dumps(row, ensure_ascii=False))
                (mdir / "steps.jsonl").write_text("\n".join(w_steps) + "\n", encoding="utf-8")
                web_runs.append(wdir)

            # Synthetic legacy SASH dir
            sash_dir = root / "sash"
            _write_tiny_png(sash_dir / "images" / "ep1" / "s1.png")
            _write_tiny_png(sash_dir / "images" / "ep2" / "s2.png")
            sash_rows = [
                {
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "<image>step"},
                        {"role": "assistant", "content": "<think>敌人前方草丛有精灵球，向右移动一格。</think>\nACT key=RIGHT", "loss": True},
                    ],
                    "images": ["images/ep1/s1.png"],
                    "sash_meta": {"episode_id": "ep1", "genre": "pokemon", "game_id": "pk_fr"},
                },
                {
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "<image>step"},
                        {"role": "assistant", "content": "ACT click=500,400", "loss": True},
                    ],
                    "images": ["images/ep2/s2.png"],
                    "sash_meta": {"episode_id": "ep2", "genre": "avg", "game_id": "disco"},
                },
            ]
            (sash_dir / "stage2_sash_train.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in sash_rows) + "\n",
                encoding="utf-8",
            )

            out_dir = root / "v4_out"
            tar_path = root / "atomic_v4_bundle.tar"
            manifest = pack_atomic_v4_dataset(
                pixel_runs=px_runs,
                web_runs=web_runs,
                out_dir=out_dir,
                sash_dir=sash_dir,
                max_sash_replay=10,
                max_pass_per_run=2,
                val_ratio=0.25,
                seed=42,
                pack_tar_path=tar_path,
            )

            self.assertGreater(manifest["counts"]["unique_total"], 20)
            self.assertGreater(manifest["filtering_stats"]["skipped_chrome_leak"], 0)
            self.assertGreater(manifest["filtering_stats"]["skipped_pass_cap"], 0)
            self.assertGreater(manifest["filtering_stats"]["skipped_fallback"], 0)

            train_rows = [json.loads(l) for l in Path(manifest["train_jsonl"]).read_text(encoding="utf-8").splitlines() if l.strip()]
            val_rows = [json.loads(l) for l in Path(manifest["val_jsonl"]).read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertGreater(len(train_rows), 0)
            self.assertGreater(len(val_rows), 0)

            val_cats = {r["sash_meta"]["category"] for r in val_rows}
            for req_cat in ("decision_audit", "tool_discipline", "blocked_pivot"):
                self.assertIn(req_cat, val_cats)

            # Verify every sample passes pure-atomic validation & image placeholder count matches images list
            for row in [*train_rows, *val_rows]:
                user_msg = row["messages"][1]["content"]
                self.assertEqual(user_msg.count("<image>"), len(row["images"]))
                for rel in row["images"]:
                    self.assertTrue((out_dir / rel).is_file(), f"Missing image {rel}")
                asst = row["messages"][-1]["content"]
                self.assertNotIn("SECRET WORLD", asst)
                self.assertNotIn("ACT key=", asst)
                meta = row["sash_meta"]
                vr = validate_atomic_sft_reply(
                    asst,
                    valid_refs=meta.get("valid_refs"),
                    expect_think=(meta.get("tier") == "tier2_escalated"),
                    require_audit=bool(meta.get("require_audit")),
                    forbidden_signatures=meta.get("forbidden_signatures") or (),
                    element_names_by_ref=meta.get("element_names_by_ref"),
                    strict_json=True,
                )
                self.assertTrue(vr["ok"], (meta, vr))

            # Verify no group_key overlap for multi-group categories
            train_groups = {
                (r["sash_meta"]["category"], r["sash_meta"]["group_key"])
                for r in train_rows
            }
            val_groups = {
                (r["sash_meta"]["category"], r["sash_meta"]["group_key"])
                for r in val_rows
            }
            # Multi-group overlap should only exist if category had only 1 group total
            multi_cats = {"tier1_pixel", "tier2_pixel", "tier1_dom", "tier2_dom", "decision_audit", "tool_discipline", "blocked_pivot"}
            for c in multi_cats:
                tg = {gk for cc, gk in train_groups if cc == c}
                vg = {gk for cc, gk in val_groups if cc == c}
                if len(tg | vg) >= 2:
                    self.assertEqual(tg & vg, set(), f"Group leakage in {c}: {tg & vg}")

            self.assertTrue(tar_path.is_file())
            with tarfile.open(tar_path, "r") as tf:
                names = set(tf.getnames())
            self.assertIn("atomic_v4_train.jsonl", names)
            self.assertIn("atomic_v4_val.jsonl", names)

            # Verify convert_sash_jsonl_to_atomic standalone
            conv = convert_sash_jsonl_to_atomic(
                sash_jsonl=sash_dir / "stage2_sash_train.jsonl",
                sash_root=sash_dir,
                out_dir=root / "sash_conv",
                max_samples=5,
            )
            self.assertEqual(len(conv), 2)

    def test_eval_qwen4_atomic_gate_pass_and_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "img.png"
            _write_tiny_png(img)
            th = compress_concise_think("", "Blocked north; switch right with valid decisionAudit.", action_summary="press_key right")
            val_rows = [
                {
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "<image>Tier 1 turn"},
                        {"role": "assistant", "content": '{"mode":"act","action":{"op":"press_key","key":"a"},"goalStatus":"in_progress","rationale":"Confirm"}', "loss": True},
                    ],
                    "images": ["img.png"],
                    "sash_meta": {"category": "tier1_pixel", "tier": "tier1_direct", "surface": "pixel"},
                },
                {
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "<image>Open diagnosis turn"},
                        {"role": "assistant", "content": f"<think>{th}</think>\n" + json.dumps({"mode": "act", "action": {"op": "press_key", "key": "right"}, "goalStatus": "in_progress", "rationale": "Pivot right", "decisionAudit": {"diagnosisId": "d1", "acknowledgedHypothesisId": "h1", "changedApproach": True, "correctionSummary": "Switch to right", "verificationPlan": ["diff > 0"]}}), "loss": True},
                    ],
                    "images": ["img.png"],
                    "sash_meta": {"category": "decision_audit", "tier": "tier2_escalated", "surface": "pixel", "require_audit": True, "forbidden_signatures": ["press_key:key:up", "target:key:up"]},
                },
                {
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "<image>Tool Scratchpad (this turn):\nTool [ui.screenshot] => ok"},
                        {"role": "assistant", "content": f"<think>{th}</think>\n" + '{"mode":"act","action":{"op":"press_key","key":"down"},"goalStatus":"in_progress","rationale":"Act after zoom"}', "loss": True},
                    ],
                    "images": ["img.png"],
                    "sash_meta": {"category": "tool_discipline", "subkind": "post_tool_immediate_act", "tier": "tier2_escalated", "surface": "pixel"},
                },
            ]
            val_jsonl = root / "val.jsonl"
            val_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")

            good_stub = _StubAtomicClient([r["messages"][-1]["content"] for r in val_rows])
            pass_res = evaluate_atomic_single_model(
                model_dir=root / "v4_model",
                val_jsonl=val_jsonl,
                image_root=root,
                label="v4_atomic",
                client=good_stub,
            )
            self.assertEqual(good_stub.seen_efforts, ["off", "low", "low"])
            self.assertTrue(pass_res["metrics"]["gate_passed"], pass_res["metrics"])
            self.assertEqual(pass_res["metrics"]["audit_compliance_rate"], 1.0)
            self.assertEqual(pass_res["metrics"]["tool_discipline_rate"], 1.0)

            bad_stub = _StubAtomicClient(
                [
                    "<think>unexpected think on tier1</think>\n{}",
                    '<think>short</think>\n{"mode":"act","action":{"op":"press_key","key":"up"},"rationale":"hit forbidden + no audit"}',
                    '<think>' + ('x' * 2000) + '</think>\n{"mode":"tool_call","capability":"ui.screenshot","input":{}}',
                ]
            )
            fail_res = evaluate_atomic_single_model(
                model_dir=root / "base_model",
                val_jsonl=val_jsonl,
                image_root=root,
                label="base_bad",
                client=bad_stub,
            )
            self.assertFalse(fail_res["metrics"]["gate_passed"])

            cmp_report = compare_atomic_models(
                model_specs=[("base_qwen4_fp8", root / "b"), ("v4_atomic_qwen4_fp8", root / "v4")],
                val_jsonl=val_jsonl,
                image_root=root,
                out_json=root / "cmp.json",
                out_md=root / "cmp.md",
                dry_run=True,
            )
            self.assertIn("deltas_ft_minus_base", cmp_report)
            self.assertTrue((root / "cmp.md").is_file())

    def test_run_qwen4_v4_atomic_dry_run_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            args_base = build_parser().parse_args(
                [
                    "--work-root", str(root / "w1"),
                    "--sash-dir", str(root / "sash"),
                    "--epochs", "2.0",
                    "--lr", "2.5e-5",
                    "--dry-run",
                ]
            )
            res_base = run_v4_atomic_relay(args_base)
            cmd_b = res_base["train_cmd"]
            self.assertIn("--disable_ignore_empty_think", cmd_b)
            self.assertIn("--loss_scale", cmd_b)
            self.assertNotIn("--adapters", cmd_b)
            self.assertTrue(any("web_grounding_atomic_train.jsonl" in tok for tok in cmd_b))
            self.assertTrue(any("atomic_v4_combined_val.jsonl" in tok for tok in res_base["eval_cmd"]))
            self.assertIn("--fast-one-copy", res_base["export_cmd"])
            self.assertIn("iq4_nl", res_base["export_cmd"])
            self.assertIn("cuda", res_base["export_cmd"])

            args_no_wg = build_parser().parse_args(
                [
                    "--work-root", str(root / "w1b"),
                    "--sash-dir", str(root / "sash"),
                    "--skip-web-grounding",
                    "--dry-run",
                ]
            )
            res_no_wg = run_v4_atomic_relay(args_no_wg)
            self.assertFalse(any("web_grounding_atomic_train.jsonl" in tok for tok in res_no_wg["train_cmd"]))
            self.assertTrue(any("atomic_v4_val.jsonl" in tok for tok in res_no_wg["eval_cmd"]))

            args_cont = build_parser().parse_args(
                [
                    "--work-root", str(root / "w2"),
                    "--sash-dir", str(root / "sash"),
                    "--init-adapter", str(root / "v3_adapter"),
                    "--v3-merged-dir", str(root / "v3_merged"),
                    "--dry-run",
                ]
            )
            res_cont = run_v4_atomic_relay(args_cont)
            self.assertIn("--adapters", res_cont["train_cmd"])
            self.assertIn(str(root / "v3_adapter"), res_cont["train_cmd"])
            self.assertIn("--v3-model-dir", res_cont["eval_cmd"])

    def test_run_v4_atomic_relay_forwards_experts_impl_and_health_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bundle_dir = root / "src_bundle"
            bundle_dir.mkdir(parents=True, exist_ok=True)
            (bundle_dir / "atomic_v4_train.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")
            (bundle_dir / "atomic_v4_val.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")
            tar_path = root / "bundle.tar"
            with tarfile.open(tar_path, "w") as tf:
                for fn in ("atomic_v4_train.jsonl", "atomic_v4_val.jsonl"):
                    tf.add(bundle_dir / fn, arcname=fn)

            base_dir = root / "base_fp8"
            base_dir.mkdir(parents=True, exist_ok=True)
            seen_envs: list[dict[str, str]] = []

            def _fake_subproc(cmd: list[str], *, env: dict[str, str], cwd: Path, dry_run: bool) -> None:
                del cmd, cwd, dry_run
                seen_envs.append(dict(env))

            for exp_flag in ("none", "eager"):
                seen_envs.clear()
                args = build_parser().parse_args(
                    [
                        "--bundle-tar", str(tar_path),
                        "--drive-root", str(root / f"drv_{exp_flag}"),
                        "--work-root", str(root / f"wrk_{exp_flag}"),
                        "--local-base-dir", str(base_dir),
                        "--sash-replay-count", "0",
                        "--general-replay-count", "0",
                        "--skip-web-grounding",
                        "--experts-impl", exp_flag,
                        "--max-init-loss", "3.8",
                        "--min-init-token-acc", "0.42",
                        "--train-reasoning-effort", "low",
                        "--skip-merge",
                        "--skip-export",
                        "--skip-eval",
                    ]
                )
                with (
                    mock.patch("colab.run_qwen4_v4_atomic._prepare_base_model", return_value=base_dir),
                    mock.patch("colab.run_qwen4_v4_atomic._probe_swift_supported_flags", return_value={"--tuner_type", "--torch_dtype", "--experts_impl", "--logging_first_step", "--reasoning_effort"}),
                    mock.patch("colab.run_qwen4_v4_atomic._run_subprocess", side_effect=_fake_subproc),
                ):
                    res = run_v4_atomic_relay(args)
                self.assertEqual(len(seen_envs), 1)
                self.assertEqual(seen_envs[0].get("AIRI_QWEN4_EXPERTS_IMPL"), exp_flag)
                self.assertEqual(seen_envs[0].get("AIRI_MAX_INIT_LOSS"), "3.8")
                self.assertEqual(seen_envs[0].get("AIRI_MIN_INIT_TOKEN_ACC"), "0.42")
                self.assertIn("--logging_first_step", res["train_cmd"])
                self.assertIn("--reasoning_effort", res["train_cmd"])
                self.assertEqual(res["train_cmd"][res["train_cmd"].index("--reasoning_effort") + 1], "low")

            args_dpo = build_parser().parse_args(
                [
                    "--work-root", str(root / "w_dpo"),
                    "--sash-dir", str(root / "sash"),
                    "--skip-web-grounding",
                    "--enable-dpo",
                    "--dpo-beta", "0.1",
                    "--dpo-rpo-alpha", "0.2",
                    "--dpo-lr", "2.5e-6",
                    "--dpo-epochs", "1.0",
                    "--model-name", "AIRI Qwen4-35B-A3B V4.3 Atomic NVFP4",
                    "--dry-run",
                ]
            )
            res_dpo = run_v4_atomic_relay(args_dpo)
            dpo_cmd = res_dpo["dpo_cmd"]
            self.assertIsNotNone(dpo_cmd)
            self.assertIn("rlhf", dpo_cmd)
            self.assertIn("--rlhf_type", dpo_cmd)
            self.assertEqual(dpo_cmd[dpo_cmd.index("--rlhf_type") + 1], "dpo")
            self.assertEqual(dpo_cmd[dpo_cmd.index("--beta") + 1], "0.1")
            self.assertEqual(dpo_cmd[dpo_cmd.index("--rpo_alpha") + 1], "0.2")
            self.assertEqual(dpo_cmd[dpo_cmd.index("--learning_rate") + 1], "2.5e-06")
            # Default fixed DPO merges SFT into merged_sft_fp8 and drops --adapters so ref_model == Stage-1 SFT!
            self.assertNotIn("--adapters", dpo_cmd)
            self.assertTrue(dpo_cmd[dpo_cmd.index("--model") + 1].endswith("merged_sft_fp8"))
            self.assertTrue(any("atomic_v4_dpo.jsonl" in tok for tok in dpo_cmd))
            self.assertIn("AIRI Qwen4-35B-A3B V4.3 Atomic NVFP4", res_dpo["export_cmd"])

            # Legacy fallback (--no-dpo-merge-sft-before-dpo) preserves explicit --adapters behavior
            args_dpo_legacy = build_parser().parse_args(
                [
                    "--work-root", str(root / "w_dpo_legacy"),
                    "--sash-dir", str(root / "sash"),
                    "--skip-web-grounding",
                    "--enable-dpo",
                    "--no-dpo-merge-sft-before-dpo",
                    "--dry-run",
                ]
            )
            res_dpo_legacy = run_v4_atomic_relay(args_dpo_legacy)
            self.assertIn("--adapters", res_dpo_legacy["dpo_cmd"])

    def test_convert_sash_balances_games_and_preserves_drag_scroll(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sash_dir = root / "sash"
            _write_tiny_png(sash_dir / "images" / "f.png")
            rows: list[dict[str, Any]] = []
            # Overrepresented disco click flood + rare ops across 3 distinct games
            for i in range(12):
                rows.append({
                    "messages": [{"role": "user", "content": "<image>step"}, {"role": "assistant", "content": f"ACT click={100 + i},200", "loss": True}],
                    "images": ["images/f.png"],
                    "sash_meta": {"episode_id": f"d_{i}", "genre": "avg", "game_id": "disco_elysium"},
                })
            for i in range(2):
                rows.append({
                    "messages": [{"role": "user", "content": "<image>step"}, {"role": "assistant", "content": "ACT drag=100,200->400,500", "loss": True}],
                    "images": ["images/f.png"],
                    "sash_meta": {"episode_id": f"dd_{i}", "genre": "avg", "game_id": "disco_elysium"},
                })
            for i in range(3):
                rows.append({
                    "messages": [{"role": "user", "content": "<image>step"}, {"role": "assistant", "content": "ACT wheel=3", "loss": True}],
                    "images": ["images/f.png"],
                    "sash_meta": {"episode_id": f"sv_{i}", "genre": "rpg", "game_id": "stardew_valley"},
                })
            for i in range(3):
                rows.append({
                    "messages": [{"role": "user", "content": "<image>step"}, {"role": "assistant", "content": f"ACT click={300 + i},300", "loss": True}],
                    "images": ["images/f.png"],
                    "sash_meta": {"episode_id": f"tw_{i}", "genre": "rpg", "game_id": "taiwu"},
                })
            sash_jsonl = sash_dir / "stage2_sash_train.jsonl"
            sash_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            converted = convert_sash_jsonl_to_atomic(
                sash_jsonl=sash_jsonl,
                sash_root=sash_dir,
                out_dir=root / "out",
                max_samples=10,
                seed=42,
            )
            games = {r["sash_meta"]["game_id"] for r in converted}
            self.assertEqual(games, {"disco_elysium", "stardew_valley", "taiwu"})
            ops = {json.loads(r["messages"][-1]["content"])["action"]["op"] for r in converted}
            self.assertIn("drag", ops)
            self.assertIn("scroll", ops)

    def test_extract_muvluv_reroll_filters_captcha_dups_and_validates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs = root / "repo_a" / "runs"
            # Ignored _captcha dir
            (runs / "_captcha-bench" / "20261126").mkdir(parents=True, exist_ok=True)
            _write_tiny_png(runs / "_captcha-bench" / "20261126" / "slider.png")

            r1 = runs / "run-20261126-01"
            rnd_dir = r1 / "round-001"
            for st, stage in (
                (1, "login_and_prologue"),
                (2, "login_and_prologue"),
                (3, "login_and_prologue"),
                (4, "login_and_prologue"),
                (5, "claim_gifts"),
                (6, "claim_gifts"),
                (7, "login_and_prologue"),
                (8, "gacha_standard"),
                (9, "gacha_standard"),
                (10, "gacha_standard"),
            ):
                _write_tiny_png(rnd_dir / f"step-{st:03d}-{stage}.png", width=160, height=90)
            _write_tiny_png(rnd_dir / "captcha-frames" / "cap.png")

            ledger_entries = [
                {"kind": "captcha_blocked", "payload": {"stage": "captcha", "action": "slider"}},
                {"kind": "step_executed", "payload": {"round": 1, "step": 1, "stage": "login_and_prologue", "sha256": "s1", "action": "captcha_drag_attempt(0.2,0.5->0.7,0.5)"}},
                {"kind": "step_executed", "payload": {"round": 1, "step": 2, "stage": "login_and_prologue", "sha256": "s2", "action": "wait_on_vlm_error"}},
                {"kind": "step_executed", "payload": {"round": 1, "step": 3, "stage": "login_and_prologue", "sha256": "s_same", "action": "vlm_click(0.50,0.85):点击屏幕中央进入主页"}},
                {"kind": "step_executed", "payload": {"round": 1, "step": 4, "stage": "login_and_prologue", "sha256": "s_same", "action": "ctrl_skip_800ms"}},
                {"kind": "step_executed", "payload": {"round": 1, "step": 5, "stage": "claim_gifts", "sha256": "s5", "action": "click_calibrated_gift_icon(0.958,0.235)"}},
                # Exact duplicate click signature -> suppressed
                {"kind": "step_executed", "payload": {"round": 1, "step": 6, "stage": "claim_gifts", "sha256": "s6", "action": "click_calibrated_gift_icon(0.959,0.236)"}},
                # host_override_cutout -> strictly filtered!
                {"kind": "step_executed", "payload": {"round": 1, "step": 7, "stage": "login_and_prologue", "sha256": "s7", "action": "host_override_cutout(0.50,0.50)"}},
                # Failed drag retry (followed by another drag at step 9) -> step 8 skipped, step 9 kept!
                {"kind": "step_executed", "payload": {"round": 1, "step": 8, "stage": "gacha_standard", "sha256": "s8", "action": "vlm_drag(0.10,0.20->0.20,0.20):failed retry drag"}},
                {"kind": "step_executed", "payload": {"round": 1, "step": 9, "stage": "gacha_standard", "sha256": "s9", "action": "host_override_formation_drag(0.278,0.642->0.118,0.788)"}},
                {"kind": "step_executed", "payload": {"round": 1, "step": 10, "stage": "gacha_standard", "sha256": "s10", "action": "vlm_click(0.98,0.047):打开右上角菜单"}},
            ]
            (r1 / "episode-ledger.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in ledger_entries) + "\n", encoding="utf-8")

            # Second repo with excluded bad run & good run
            runs_b = root / "repo_b" / "runs"
            bad_r = runs_b / "run-20261202-225313"
            _write_tiny_png(bad_r / "round-001" / "step-001-gacha_standard.png", width=160, height=90)
            (bad_r / "episode-ledger.jsonl").write_text(
                json.dumps({"kind": "step_executed", "payload": {"round": 1, "step": 1, "stage": "gacha_standard", "sha256": "bx", "action": "vlm_click(0.30,0.30):bad paid banner"}}) + "\n",
                encoding="utf-8",
            )
            good_r = runs_b / "run-20261202-231317"
            _write_tiny_png(good_r / "round-001" / "step-001-gacha_standard.png", width=160, height=90)
            (good_r / "episode-ledger.jsonl").write_text(
                json.dumps({"kind": "step_executed", "payload": {"round": 1, "step": 1, "stage": "gacha_standard", "sha256": "gx", "action": "confirm_gacha_spend(0.65,0.70)"}}) + "\n",
                encoding="utf-8",
            )

            stats: dict[str, int] = {}
            out_dir = root / "mv_out"
            samples = extract_muvluv_reroll_atomic_samples(
                muvluv_runs_root=[runs, runs_b],
                out_dir=out_dir,
                max_samples=50,
                seed=42,
                stats=stats,
            )
            self.assertEqual(len(samples), 5)
            ops = set()
            run_ids = set()
            for s in samples:
                blob = json.dumps(s, ensure_ascii=False).lower()
                self.assertNotIn("captcha", blob)
                self.assertNotIn("slider", blob)
                self.assertNotIn("图像验证", blob)
                self.assertNotIn("host_override_cutout", blob)
                self.assertNotIn("run-20261202-225313", blob)
                self.assertNotIn("failed retry drag", blob)
                meta = s["sash_meta"]
                run_ids.add(meta["run_id"])
                vr = validate_atomic_sft_reply(
                    s["messages"][-1]["content"],
                    expect_think=(meta["tier"] == "tier2_escalated"),
                    strict_json=True,
                )
                self.assertTrue(vr["ok"], vr)
                ops.add(vr["record"]["action"]["op"])
                self.assertTrue((out_dir / s["images"][0]).is_file())
            self.assertEqual(ops, {"press_key", "click", "drag"})
            self.assertIn("repo_a:run-20261126-01", run_ids)
            self.assertIn("repo_b:run-20261202-231317", run_ids)

    def test_prepare_web_grounding_atomic_crop_ops_filter_and_dry_run(self) -> None:
        from PIL import Image  # type: ignore[import-untyped]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tall_img = Image.new("RGB", (1280, 3600), color=(230, 235, 240))

            def _fake_fetcher(split: str, cap: int) -> list[dict[str, Any]]:
                del cap
                ops = ("CLICK", "TYPE", "SELECT")
                out = []
                for idx, op in enumerate(ops):
                    tag = "input" if op == "TYPE" else ("select" if op == "SELECT" else "button")
                    val = "Tokyo" if op == "TYPE" else ("PC" if op == "SELECT" else "")
                    out.append(
                        {
                            "action_uid": f"{split}-{idx}",
                            "website": f"site_{split}_{idx}",
                            "domain": "Travel",
                            "confirmed_task": f"Do {op} on deep viewport element",
                            "operation": json.dumps({"op": op, "value": val}),
                            "pos_candidates": [
                                json.dumps({
                                    "tag": tag,
                                    "attributes": json.dumps({
                                        "bounding_box_rect": "320,2400,240,48",
                                        "aria_label": f"Target_{op}",
                                    }),
                                })
                            ],
                            "neg_candidates": [
                                json.dumps({"tag": "div", "attributes": json.dumps({"bounding_box_rect": "0,0,1280,3600", "id": "app"})}),
                                json.dumps({"tag": "a", "attributes": json.dumps({"bounding_box_rect": "700,2410,160,40", "aria_label": "OtherLink"})}),
                            ],
                            "action_reprs": ["[link] Home -> CLICK"],
                            "target_action_index": 1,
                            "screenshot": tall_img,
                        }
                    )
                return out

            out_live = root / "wg_live"
            man = prepare_web_grounding_atomic(
                out_dir=out_live,
                train_count=3,
                val_count=2,
                row_fetcher=_fake_fetcher,
            )
            self.assertEqual(man["train_count"], 3)
            self.assertEqual(man["val_count"], 2)
            tr_rows = [json.loads(l) for l in Path(man["train_jsonl"]).read_text(encoding="utf-8").splitlines() if l.strip()]
            seen_ops = set()
            for r in tr_rows:
                img_p = out_live / r["images"][0]
                self.assertTrue(img_p.is_file())
                with Image.open(img_p) as im:
                    # Cropped viewport height must be <= 960 instead of 3600
                    self.assertLessEqual(im.size[1], 960)
                user_msg = r["messages"][1]["content"]
                self.assertNotIn('"app"', user_msg)
                self.assertIn("OtherLink", user_msg)
                meta = r["sash_meta"]
                vr = validate_atomic_sft_reply(
                    r["messages"][-1]["content"],
                    valid_refs=meta["valid_refs"],
                    expect_think=(meta["tier"] == "tier2_escalated"),
                    element_names_by_ref=meta["element_names_by_ref"],
                    strict_json=True,
                )
                self.assertTrue(vr["ok"], vr)
                seen_ops.add(vr["record"]["action"]["op"])
            self.assertEqual(seen_ops, {"click", "type", "select"})

            dry_out = root / "wg_dry"
            dry_man = prepare_web_grounding_atomic(out_dir=dry_out, train_count=6, val_count=3, dry_run=True)
            self.assertEqual(dry_man["train_count"], 6)
            self.assertEqual(dry_man["val_count"], 3)
            self.assertTrue(Path(dry_man["train_jsonl"]).is_file())

    def test_resolve_local_vlm_device_map_prefers_cpu_ple_under_120gb(self) -> None:
        ple_map = {
            "": 0,
            "model.language_model.layers.3.ple.ple_embedding.ngram_embedding": "cpu",
        }
        self.assertEqual(_resolve_local_vlm_device_map(object(), 80 * (1 << 30), ple_map), ple_map)
        self.assertEqual(_resolve_local_vlm_device_map(object(), 96 * (1 << 30), ple_map), ple_map)
        self.assertEqual(_resolve_local_vlm_device_map(object(), 140 * (1 << 30), ple_map), {"": 0})
        self.assertEqual(_resolve_local_vlm_device_map(object(), 96 * (1 << 30), {}), {"": 0})
        self.assertEqual(_resolve_local_vlm_device_map(object(), 48 * (1 << 30), {}), "auto")

    def test_run_v4_atomic_relay_writes_sentinels_and_isolates_eval_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bundle_src = root / "bundle_src"
            _write_tiny_png(bundle_src / "img.png")
            sample = {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "<image>step"},
                    {
                        "role": "assistant",
                        "content": '{"mode":"act","action":{"op":"wait"},"goalStatus":"in_progress","rationale":"ok"}',
                        "loss": True,
                    },
                ],
                "images": ["img.png"],
                "sash_meta": {"category": "tier1_pixel", "tier": "tier1_direct", "surface": "pixel"},
            }
            (bundle_src / "atomic_v4_train.jsonl").write_text(json.dumps(sample) + "\n", encoding="utf-8")
            (bundle_src / "atomic_v4_val.jsonl").write_text(json.dumps(sample) + "\n", encoding="utf-8")
            bundle_tar = root / "atomic_v4_bundle.tar"
            with tarfile.open(bundle_tar, "w") as tf:
                for rel in ("img.png", "atomic_v4_train.jsonl", "atomic_v4_val.jsonl"):
                    tf.add(bundle_src / rel, arcname=rel)

            base_dir = root / "hf_base"
            dflash_dir = root / "hf_dflash"
            kit_dir = root / "basalt_kit"
            drive_dir = root / "drive_root"
            work_dir = root / "work_root"
            for d in (base_dir, dflash_dir, kit_dir, drive_dir):
                d.mkdir(parents=True, exist_ok=True)
            (base_dir / "config.json").write_text("{}", encoding="utf-8")

            basalt_payload = b"BASALT-V4-TEST-PAYLOAD-123456"
            expected_sha = hashlib.sha256(basalt_payload).hexdigest()

            def _fake_subprocess(cmd: list[str], *, env: dict[str, str], cwd: Path, dry_run: bool) -> None:
                del env, cwd, dry_run
                script_arg = str(cmd[2])
                if "run_qwen4_swift.py" in script_arg:
                    ckpt = work_dir / "checkpoints" / "atomic_v4" / "v0-test" / "checkpoint-10"
                    ckpt.mkdir(parents=True, exist_ok=True)
                    (ckpt / "adapter_model.safetensors").write_bytes(b"ADAPTER-WEIGHTS")
                    (ckpt / "adapter_config.json").write_text('{"r": 32, "lora_alpha": 64}', encoding="utf-8")
                elif "export_qwen4_to_basalt.py" in script_arg:
                    out_basalt = Path(cmd[cmd.index("--out-basalt") + 1])
                    out_basalt.parent.mkdir(parents=True, exist_ok=True)
                    out_basalt.write_bytes(basalt_payload)
                    Path(f"{out_basalt}.conversion.json").write_text(
                        json.dumps({"inspection": {"sha256": expected_sha}}),
                        encoding="utf-8",
                    )
                elif "eval_qwen4_atomic.py" in script_arg:
                    raise subprocess.CalledProcessError(1, cmd)

            def _fake_merge(*, base_model_dir: Path, adapter_dir: Path, merged_out_dir: Path) -> dict[str, Any]:
                del base_model_dir, adapter_dir
                merged_out_dir.mkdir(parents=True, exist_ok=True)
                (merged_out_dir / "config.json").write_text("{}", encoding="utf-8")
                return {"ok": True}

            args = build_parser().parse_args(
                [
                    "--bundle-tar", str(bundle_tar),
                    "--drive-root", str(drive_dir),
                    "--work-root", str(work_dir),
                    "--local-base-dir", str(base_dir),
                    "--local-dflash2-dir", str(dflash_dir),
                    "--basalt-kit-dir", str(kit_dir),
                    "--sash-replay-count", "0",
                    "--general-replay-count", "0",
                    "--skip-web-grounding",
                ]
            )
            with mock.patch("colab.run_qwen4_v4_atomic._prepare_base_model", return_value=base_dir), \
                 mock.patch("colab.run_qwen4_v4_atomic._probe_swift_supported_flags", return_value={"--train_type", "--dtype"}), \
                 mock.patch("colab.run_qwen4_v4_atomic.merge_lora_into_qwen4_checkpoint", side_effect=_fake_merge), \
                 mock.patch("colab.run_qwen4_v4_atomic._run_subprocess", side_effect=_fake_subprocess):
                summary = run_v4_atomic_relay(args)

            self.assertEqual(summary["eval_status"], "failed")
            self.assertIn("CalledProcessError", str(summary["eval_error"]))

            adapter_sentinel = json.loads((work_dir / "ready_adapter.json").read_text(encoding="utf-8"))
            self.assertEqual(adapter_sentinel["status"], "ready")
            adapter_tar = Path(adapter_sentinel["adapter_tar"])
            self.assertTrue(adapter_tar.is_file())
            self.assertEqual(adapter_sentinel["adapter_tar_bytes"], adapter_tar.stat().st_size)
            self.assertEqual(adapter_sentinel["adapter_tar_sha256"], hashlib.sha256(adapter_tar.read_bytes()).hexdigest())

            basalt_sentinel = json.loads((work_dir / "ready_basalt.json").read_text(encoding="utf-8"))
            self.assertEqual(basalt_sentinel["status"], "ready")
            self.assertEqual(basalt_sentinel["bytes"], len(basalt_payload))
            self.assertEqual(basalt_sentinel["sha256"], expected_sha)

            eval_sentinel = json.loads((work_dir / "ready_eval.json").read_text(encoding="utf-8"))
            self.assertEqual(eval_sentinel["status"], "failed")
            self.assertTrue((work_dir / "eval" / "eval_error.txt").is_file())
            self.assertTrue((drive_dir / "exports" / "eval" / "eval_error.txt").is_file())
            self.assertTrue((drive_dir / "exports" / "eval" / "qwen4_v4_relay_summary.json").is_file())

    def test_web_dom_filters_toggles_oscillation_and_extracts_dom_pivot(self) -> None:
        from flywheel.exporter.atomic_sft_packer import _extract_web_dom_samples

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wdir = root / "web" / "atomic-l3l4-osc"
            wdir.mkdir(parents=True, exist_ok=True)
            mdir = wdir / "match-01"
            (wdir / "summary.json").write_text(
                json.dumps({"gameId": "hidden_world_hegemony", "displayName": "霸权 1v1"}),
                encoding="utf-8",
            )
            steps = [
                {"stepIndex": 1, "enableThinking": False, "actionOp": "click", "actionSummary": "click 盯着点", "selectedTargetKey": "盯着点", "surfaceHashBefore": "hA", "surfaceHashAfter": "hB", "uiChanged": True, "rationale": "Click e14 盯着点"},
                {"stepIndex": 2, "enableThinking": True, "actionOp": "click", "actionSummary": "click 点此取消", "selectedTargetKey": "点此取消", "surfaceHashBefore": "hB", "surfaceHashAfter": "hA", "uiChanged": True, "rationale": "Click e15 点此取消"},
                {"stepIndex": 3, "enableThinking": True, "actionOp": "click", "actionSummary": "click 秘密派遣 钟摆祭司", "selectedTargetKey": "秘密派遣 钟摆祭司", "surfaceHashBefore": "hA", "surfaceHashAfter": "hC", "uiChanged": True, "rationale": "Click e16 秘密派遣 钟摆祭司"},
                {"stepIndex": 4, "enableThinking": False, "actionOp": "click", "actionSummary": "click 雅加达的萨迪金", "selectedTargetKey": "雅加达的萨迪金", "surfaceHashBefore": "hC", "surfaceHashAfter": "hC", "uiChanged": False, "rationale": "Click e17"},
                {"stepIndex": 5, "enableThinking": True, "actionOp": "click", "actionSummary": "click 秘密派遣 阿格里帕之犬", "selectedTargetKey": "秘密派遣 阿格里帕之犬", "surfaceHashBefore": "hC", "surfaceHashAfter": "hD", "uiChanged": True, "rationale": "Switch to e18 秘密派遣 阿格里帕之犬"},
            ]
            for s in steps:
                img = mdir / "screens" / f"s{s['stepIndex']}.png"
                _write_tiny_png(img)
                s["screenshotPath"] = str(img)
            (mdir / "steps.jsonl").write_text(
                "\n".join(json.dumps(s, ensure_ascii=False) for s in steps) + "\n",
                encoding="utf-8",
            )

            stats: dict[str, int] = {
                "skipped_fallback": 0,
                "skipped_chrome_leak": 0,
                "skipped_rejected_or_wait": 0,
                "skipped_missing_image": 0,
                "skipped_unparsed_action": 0,
                "skipped_stalled_move": 0,
                "skipped_pass_cap": 0,
                "skipped_toggle_or_oscillation": 0,
                "skipped_validation_fail": 0,
            }
            dom_samples, audit_seeds, dom_pivots = _extract_web_dom_samples(
                [wdir],
                root / "out",
                max_pass_per_run=2,
                max_toggle_per_run=1,
                stats=stats,
            )
            self.assertGreaterEqual(stats["skipped_toggle_or_oscillation"], 1)
            self.assertEqual(stats["skipped_stalled_move"], 1)
            self.assertEqual(len(dom_pivots), 2)
            self.assertEqual([p[3] for p in dom_pivots], ["oscillation", "no_change"])
            self.assertEqual(len(audit_seeds), 2)
            for s in dom_samples:
                self.assertNotIn("点此取消", s["messages"][-1]["content"])

    def test_multi_run_stratified_curriculum_dom_macros_and_min_val_floor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            px_runs: list[Path] = []
            for r_idx in range(4):
                rdir = root / "px" / f"px-run-{r_idx}"
                rdir.mkdir(parents=True, exist_ok=True)
                sc = rdir / f"T{r_idx + 1}_sc"
                (rdir / "summary.json").write_text(json.dumps({"gameId": "pokemon", "displayName": "Nav"}), encoding="utf-8")
                rows = []
                for step in range(1, 9):
                    img = sc / "screens" / f"p{step}.png"
                    _write_tiny_png(img)
                    if step in (2, 3):
                        row = {"stepIndex": step, "enableThinking": True, "actionOp": "press_key", "actionSummary": "press_key up", "uiChanged": False, "rationale": "Try up", "thought": "Move up", "screenshotPath": str(img)}
                    elif step == 4:
                        row = {"stepIndex": step, "enableThinking": True, "actionOp": "press_key", "actionSummary": "press_key right", "uiChanged": True, "rationale": "Pivot right", "thought": "Blocked north, pivot east.", "screenshotPath": str(img)}
                    else:
                        row = {"stepIndex": step, "enableThinking": step % 2 == 0, "actionOp": "press_key", "actionSummary": "press_key down", "uiChanged": True, "rationale": "Go down", "thought": "Down.", "screenshotPath": str(img)}
                    rows.append(json.dumps(row))
                (sc / "steps.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
                px_runs.append(rdir)

            web_runs: list[Path] = []
            for r_idx in range(4):
                wdir = root / "web" / f"web-run-{r_idx}"
                wdir.mkdir(parents=True, exist_ok=True)
                mdir = wdir / "match-01"
                (wdir / "summary.json").write_text(json.dumps({"gameId": "hidden_world_hegemony", "displayName": "霸权"}), encoding="utf-8")
                rows = []
                for step in range(1, 7):
                    img = mdir / "screens" / f"w{step}.png"
                    _write_tiny_png(img)
                    if step == 2:
                        row = {"stepIndex": step, "enableThinking": False, "actionOp": "click", "actionSummary": "click 查看卡图", "selectedTargetKey": "查看卡图", "surfaceHashBefore": "ha", "surfaceHashAfter": "hb", "uiChanged": True, "rationale": "Inspect e13", "thought": "", "screenshotPath": str(img)}
                    elif step == 3:
                        row = {"stepIndex": step, "enableThinking": True, "actionOp": "click", "actionSummary": "click 关闭", "selectedTargetKey": "关闭", "surfaceHashBefore": "hb", "surfaceHashAfter": "ha", "uiChanged": True, "rationale": "Close e14", "thought": "Close", "screenshotPath": str(img)}
                    else:
                        row = {"stepIndex": step, "enableThinking": step % 2 == 1, "actionOp": "click", "actionSummary": f"click 秘密派遣 单位{step}", "selectedTargetKey": f"秘密派遣 单位{step}", "surfaceHashBefore": f"h{step}", "surfaceHashAfter": f"h{step + 1}", "uiChanged": True, "rationale": f"Click e15 unit {step}", "thought": f"Play unit e15 {step}. " * 12, "screenshotPath": str(img)}
                    rows.append(json.dumps(row, ensure_ascii=False))
                (mdir / "steps.jsonl").write_text("\n".join(rows, ) + "\n", encoding="utf-8")
                web_runs.append(wdir)

            out_dir = root / "v4_out"
            man = pack_atomic_v4_dataset(
                pixel_runs=px_runs,
                web_runs=web_runs,
                out_dir=out_dir,
                max_pass_per_run=2,
                max_toggle_per_run=1,
                val_ratio=0.12,
                min_val_per_category=3,
                seed=42,
            )
            val_rows = [json.loads(l) for l in Path(man["val_jsonl"]).read_text(encoding="utf-8").splitlines() if l.strip()]
            train_rows = [json.loads(l) for l in Path(man["train_jsonl"]).read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertGreater(man["counts"]["by_op_train"].get("run_macro", 0), 0)
            self.assertIn("tool_call_scoped", man["counts"]["by_subkind_val"])
            self.assertIn("dom_oscillation_pivot", {r["sash_meta"].get("subkind") for r in [*train_rows, *val_rows]})
            # Check min_val floor respected on multi-group categories
            for cat in ("decision_audit", "tool_discipline", "blocked_pivot"):
                self.assertGreaterEqual(man["counts"]["by_category_val"].get(cat, 0), 2)
            # Zero group_key leakage across splits
            tg = {r["sash_meta"]["group_key"] for r in train_rows}
            vg = {r["sash_meta"]["group_key"] for r in val_rows}
            self.assertEqual(tg & vg, set())

    def test_v4_1_clean_honest_dom_pixel_frame_fix_and_completed_goal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            px_runs: list[Path] = []
            for r_idx in range(3):
                rdir = root / "px" / f"px-v41-{r_idx}"
                rdir.mkdir(parents=True, exist_ok=True)
                sc = rdir / f"T{r_idx + 1}_sc"
                for step in range(1, 10):
                    _write_tiny_png(sc / "screens" / f"frame-000{step}.png", width=32 + step, height=24)
                final_img = sc / "screens" / "frame-0009.png"
                # Only runs 0 and 1 actually completed; run 2 stopped without completing -> zero mid-game padding!
                summary_payload: dict[str, Any] = (
                    {
                        "gameId": "pokemon",
                        "displayName": "Clear Route",
                        "completedCount": 1,
                        "scenarioSummaries": [
                            {"scenarioId": sc.name, "outcome": "completed", "steps": 8, "finalScreenshot": str(final_img)}
                        ],
                    }
                    if r_idx < 2
                    else {"gameId": "pokemon", "displayName": "Incomplete Run", "completedCount": 0, "scenarioSummaries": []}
                )
                (rdir / "summary.json").write_text(json.dumps(summary_payload), encoding="utf-8")
                rows = []
                for step in range(1, 9):
                    # Legacy pixel steps.jsonl recorded afterObs = frame-(step+1)
                    after_img = sc / "screens" / f"frame-000{step + 1}.png"
                    if step in (2, 3):
                        row = {"stepIndex": step, "enableThinking": True, "actionOp": "press_key", "actionSummary": "press_key up", "uiChanged": False, "rationale": "Try up", "thought": "Move up", "screenshotPath": str(after_img)}
                    elif step == 4:
                        row = {"stepIndex": step, "enableThinking": True, "actionOp": "press_key", "actionSummary": "press_key right", "uiChanged": True, "rationale": "Pivot right", "thought": "Wall north, go east now.", "screenshotPath": str(after_img)}
                    else:
                        row = {"stepIndex": step, "enableThinking": step % 2 == 0, "actionOp": "press_key", "actionSummary": "press_key down", "uiChanged": True, "rationale": "Go down", "thought": "Continue.", "screenshotPath": str(after_img)}
                    rows.append(json.dumps(row))
                (sc / "steps.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
                px_runs.append(rdir)

            web_runs: list[Path] = []
            for r_idx in range(3):
                wdir = root / "web" / f"web-v41-{r_idx}"
                wdir.mkdir(parents=True, exist_ok=True)
                mdir = wdir / "match-01"
                (wdir / "summary.json").write_text(json.dumps({"gameId": "hidden_world_hegemony", "displayName": "霸权"}), encoding="utf-8")
                rows = []
                for step in range(1, 8):
                    img = mdir / "screens" / f"w{step}.png"
                    _write_tiny_png(img)
                    if step == 4:
                        row = {"stepIndex": step, "enableThinking": True, "actionOp": "click", "actionSummary": "click xy(1440,860)", "surfaceHashBefore": f"h{step}", "surfaceHashAfter": f"h{step + 1}", "uiChanged": True, "rationale": "Fallback coord click", "thought": "Click board card position.", "screenshotPath": str(img)}
                    else:
                        row = {"stepIndex": step, "enableThinking": step % 2 == 1, "actionOp": "click", "actionSummary": f"click 秘密派遣 单位{step}", "selectedTargetKey": f"秘密派遣 单位{step}", "surfaceHashBefore": f"h{step}", "surfaceHashAfter": f"h{step + 1}", "uiChanged": True, "rationale": f"Click unit {step}", "thought": f"Advance board state {step}. " * 8, "screenshotPath": str(img)}
                    rows.append(json.dumps(row, ensure_ascii=False))
                (mdir / "steps.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
                web_runs.append(wdir)

            out_dir = root / "v41_out"
            man = pack_atomic_v4_dataset(
                pixel_runs=px_runs,
                web_runs=web_runs,
                out_dir=out_dir,
                discipline_upsample=1,
                enable_dual_frame=True,
                v4_1_enhancements=True,
                val_ratio=0.14,
                min_val_per_category=1,
                seed=42,
            )
            train_rows = [json.loads(l) for l in Path(man["train_jsonl"]).read_text(encoding="utf-8").splitlines() if l.strip()]
            val_rows = [json.loads(l) for l in Path(man["val_jsonl"]).read_text(encoding="utf-8").splitlines() if l.strip()]
            all_rows = [*train_rows, *val_rows]

            # Step 1 pixel sample must point to before frame frame-0001.png (not after frame frame-0002.png)
            px_step1 = [r for r in all_rows if r["sash_meta"].get("surface") == "pixel" and r["sash_meta"].get("step_index") == 1 and r["sash_meta"].get("category") in ("tier1_pixel", "tier2_pixel")]
            self.assertGreater(len(px_step1), 0)
            self.assertTrue(all(r["images"][0].endswith("frame-0001.png") for r in px_step1))

            # Only 2 completed pixel scenarios existed -> exactly 2 goal_achieved rows (zero mid-game padding)
            goal_rows = [r for r in all_rows if r["sash_meta"].get("category") == "goal_achieved"]
            self.assertEqual(len(goal_rows), 2)

            dual_count = sum(1 for r in all_rows if len(r.get("images") or []) == 2)
            self.assertGreater(dual_count, 0)
            for r in all_rows:
                imgs = r.get("images") or []
                u = str(r["messages"][1]["content"])
                a = str(r["messages"][-1]["content"])
                self.assertEqual(u.count("<image>"), len(imgs))
                # Zero fabricated DOM filler controls anywhere
                self.assertNotIn("查看地区1 莫斯科", u)
                self.assertNotIn("阿塔玛斯奉献仪式", u)
                meta = r["sash_meta"]
                if meta.get("surface") == "dom" and meta.get("valid_refs") is not None:
                    self.assertLessEqual(len(meta["valid_refs"]), 6)
                vr = validate_atomic_sft_reply(
                    a,
                    valid_refs=meta.get("valid_refs"),
                    expect_think=(meta.get("tier") == "tier2_escalated"),
                    require_audit=(meta.get("category") == "decision_audit"),
                    forbidden_signatures=meta.get("forbidden_signatures") or (),
                    element_names_by_ref=meta.get("element_names_by_ref"),
                    strict_json=True,
                )
                self.assertTrue(vr["ok"], vr)
                rec = vr["record"] or {}
                act = rec.get("action") or {}
                if act.get("op") == "click" and "x" in act:
                    self.assertLessEqual(int(act["x"]), 1000)
                    self.assertLessEqual(int(act["y"]), 1000)
                if rec.get("mode") in ("run_macro",) or rec.get("capability") == "memory.register_macro":
                    mid = str(rec.get("macroId") or (rec.get("input") or {}).get("macroId") or "")
                    self.assertNotRegex(mid, r"dom_chain_\d+_\d+")

    def test_v4_1_raw_turn_v1_funnel_and_on_policy_dpo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wdir = root / "raw_web_run"
            mdir = wdir / "match-01"
            (mdir / "screens").mkdir(parents=True, exist_ok=True)
            img1 = mdir / "screens" / "001-step-001-before.png"
            img2 = mdir / "screens" / "002-step-002-before.png"
            _write_tiny_png(img1, width=64, height=40)
            _write_tiny_png(img2, width=64, height=40)
            (wdir / "summary.json").write_text(json.dumps({"gameId": "hegemony", "displayName": "覇权1v1"}), encoding="utf-8")
            # Decoy steps.jsonl must be ignored when sft_raw_turns.jsonl is present
            (mdir / "steps.jsonl").write_text(
                json.dumps({"stepIndex": 1, "enableThinking": False, "actionOp": "click", "actionSummary": "click DECOY_SHOULD_SKIP", "selectedTargetKey": "DECOY_SHOULD_SKIP", "uiChanged": True, "rationale": "Decoy", "thought": "", "screenshotPath": str(img1)}) + "\n",
                encoding="utf-8",
            )
            elements = [
                {
                    "ref": f"e{i + 1}",
                    "role": "button",
                    "tag": "button",
                    "name": f"Real Card {i + 1}",
                    "disabled": i == 11,
                    "inDialog": i == 4,
                    "inNavigation": i == 0,
                    "bbox": {"x": 80 + i * 50, "y": 200, "width": 40, "height": 30},
                }
                for i in range(12)
            ]
            raw_turns = [
                {
                    "schemaVersion": "atomic_raw_turn.v1",
                    "sessionId": "raw-sess-1",
                    "gameId": "hegemony",
                    "armId": "airi-tiered-full",
                    "stepIndex": 1,
                    "executedTier": "tier2_escalated",
                    "enableThinking": True,
                    "beforeScreenshotPath": str(img1),
                    "afterScreenshotPath": str(img2),
                    "observationBefore": {
                        "observationId": "o1",
                        "surfaceHash": "h1",
                        "surfaceMode": "dom",
                        "viewport": {"width": 1280, "height": 800},
                        "hasCanvas": False,
                        "hasActiveDialog": True,
                        "visibleTextBlocks": [{"region": "status", "text": "Round 1 Turn 1"}],
                        "elements": elements,
                        "diffFromPrevious": {"changed": True},
                    },
                    "observationAfter": {"observationId": "o2", "surfaceHash": "h2", "viewport": {"width": 1280, "height": 800}, "hasCanvas": False, "hasActiveDialog": False, "visibleTextBlocks": [], "elements": []},
                    "workingMemoryDigest": "round1: deploy active unit",
                    "recentActions": [],
                    "toolScratchpad": [],
                    "registeredMacros": [],
                    "openDiagnosisBefore": {
                        "diagnosisId": "diag-1",
                        "status": "open",
                        "diagnosticKind": "repeated_action_no_progress",
                        "summary": "Repeated wait",
                        "hypotheses": [{"hypothesisId": "hyp-1"}],
                        "failedApproachSignatures": ["op:wait"],
                    },
                    "llmAttempts": [
                        {
                            "attemptIndex": 1,
                            "phase": "audit_rejected",
                            "enableThinking": True,
                            "systemPrompt": "sys",
                            "userPrompt": "u1",
                            "rawOutput": '<think>- Wait omitted decisionAudit.</think>\n{"mode":"act","action":{"op":"wait","ms":500},"goalStatus":"in_progress","rationale":"Wait","memoryNotes":[]}',
                            "rejectionReasons": ["missing decisionAudit"],
                        },
                        {
                            "attemptIndex": 2,
                            "phase": "accepted_act",
                            "enableThinking": True,
                            "systemPrompt": "sys",
                            "userPrompt": "u2",
                            "rawOutput": '<think>- Open diagnosis requires switching away from wait; click Real Card 2 (e2) inside dialog now cleanly with decisionAudit.</think>\n{"mode":"act","action":{"op":"click","x":640,"y":400},"goalStatus":"achieved","rationale":"Click card","memoryNotes":[],"decisionAudit":{"diagnosisId":"diag-1","acknowledgedHypothesisId":"hyp-1","changedApproach":true,"correctionSummary":"Click Real Card 2 instead of wait.","verificationPlan":["Confirm victory"]}}',
                        },
                    ],
                    "chosenPayload": {"kind": "act", "action": {"op": "click", "x": 640, "y": 400}, "summary": "click (640,400)"},
                    "normalizedAction": {"op": "click", "x": 500, "y": 500},
                    "chosenRationale": "Click card",
                    "chosenThought": "Switch to click.",
                    "chosenGoalStatus": "achieved",
                    "memoryNotesWritten": [],
                    "evalBefore": {"isTerminal": False},
                    "evalAfter": {"isTerminal": True, "terminalOutcome": "win"},
                    "uiChanged": True,
                    "dispatched": True,
                    "receiptClosed": True,
                    "auditRejectedCount": 1,
                    "unexpectedEffects": [],
                    "latencyMs": 120,
                }
            ]
            (mdir / "sft_raw_turns.jsonl").write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in raw_turns) + "\n", encoding="utf-8")

            out_dir = root / "raw_out"
            dpo_path = out_dir / "raw_dpo.jsonl"
            man = pack_atomic_v4_dataset(
                pixel_runs=[],
                web_runs=[wdir],
                out_dir=out_dir,
                discipline_upsample=1,
                v4_1_enhancements=True,
                export_dpo_path=dpo_path,
                val_ratio=0.0,
                seed=42,
            )
            train_rows = [json.loads(l) for l in Path(man["train_jsonl"]).read_text(encoding="utf-8").splitlines() if l.strip()]
            dpo_rows = [json.loads(l) for l in dpo_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(man["counts"]["raw_turn_sft_count"], 1)
            self.assertEqual(man["counts"]["raw_dpo_pairs"], 1)
            self.assertEqual(len(train_rows), 1)
            self.assertNotIn("DECOY_SHOULD_SKIP", train_rows[0]["messages"][1]["content"])
            self.assertIn("Real Card 12", train_rows[0]["messages"][1]["content"])
            self.assertIn("Round 1 Turn 1", train_rows[0]["messages"][1]["content"])
            self.assertEqual(len(train_rows[0]["sash_meta"]["valid_refs"]), 12)
            asst_obj = json.loads(train_rows[0]["messages"][-1]["content"].split("</think>\n", 1)[1])
            self.assertEqual(asst_obj["action"], {"op": "click", "x": 500, "y": 500})
            self.assertEqual(len(dpo_rows), 1)
            self.assertEqual(dpo_rows[0]["sash_meta"]["source"], "on_policy_rejection")
            self.assertEqual(dpo_rows[0]["sash_meta"]["dpo_kind"], "audit_rejected")
            self.assertIn("wait", dpo_rows[0]["rejected_response"])

    def test_prepare_web_grounding_http_422_end_of_split(self) -> None:
        import urllib.error
        from colab.prepare_web_grounding_atomic import _hf_rows_http_fallback

        def _raise_422(*args: Any, **kwargs: Any) -> Any:
            raise urllib.error.HTTPError(url="https://datasets-server.huggingface.co/rows", code=422, msg="Unprocessable", hdrs=None, fp=None)

        with mock.patch("urllib.request.urlopen", side_effect=_raise_422):
            rows = list(_hf_rows_http_fallback("test_website", 50))
        self.assertEqual(rows, [])

    def test_v4_1_sash_stage1_stage2_split_val_and_dpo_zero_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sdir = root / "sash"
            img_dir = sdir / "imgs"
            for i in range(1, 9):
                _write_tiny_png(img_dir / f"s{i}.png")

            def _mk_sash_row(ep: str, op_line: str, think: str, idx: int, game_id: str) -> str:
                body = f"<think>{think}</think>\n{op_line}" if think else op_line
                return json.dumps(
                    {
                        "messages": [
                            {"role": "system", "content": "sys"},
                            {"role": "user", "content": "<image>\nPlay."},
                            {"role": "assistant", "content": body},
                        ],
                        "images": [f"imgs/s{idx}.png"],
                        "sash_meta": {"episode_id": ep, "game_id": game_id, "genre": "rpg"},
                    }
                )

            (sdir / "stage1_instant_train.jsonl").write_text(
                "\n".join(
                    [
                        _mk_sash_row("ep_shared", "ACT click=200,300", "", 1, "disco_elysium"),
                        _mk_sash_row("ep_s1_b", "ACT wheel=-3", "", 2, "divinity_os2"),
                    ]
                ) + "\n",
                encoding="utf-8",
            )
            (sdir / "stage2_sash_train.jsonl").write_text(
                "\n".join(
                    [
                        _mk_sash_row("ep_shared", "ACT drag=100,200->500,600", "Drag formation slot calmly across board. " * 4, 3, "tale_of_immortal"),
                        _mk_sash_row("ep_s2_b", "ACT key=enter", "Confirm selection cleanly on dialog prompt. " * 4, 4, "trails_zero"),
                    ]
                ) + "\n",
                encoding="utf-8",
            )
            (sdir / "stage1_instant_val.jsonl").write_text(
                _mk_sash_row("ep_shared", "ACT click=210,310", "", 5, "disco_elysium") + "\n"
                + _mk_sash_row("ep_val_1", "ACT wheel=3", "", 6, "divinity_os2") + "\n",
                encoding="utf-8",
            )
            (sdir / "stage2_sash_val.jsonl").write_text(
                _mk_sash_row("ep_val_2", "ACT drag=150,250->600,700", "Held-out val drag step across tactical grid. " * 4, 7, "tale_of_immortal") + "\n",
                encoding="utf-8",
            )

            px_dir = root / "px_min"
            sc = px_dir / "sc1"
            _write_tiny_png(sc / "screens" / "f1.png")
            _write_tiny_png(sc / "screens" / "f2.png")
            (px_dir / "summary.json").write_text(json.dumps({"gameId": "pokemon", "displayName": "Nav"}), encoding="utf-8")
            (sc / "steps.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"stepIndex": 1, "enableThinking": False, "actionOp": "press_key", "actionSummary": "press_key up", "uiChanged": False, "rationale": "Up", "thought": "", "screenshotPath": str(sc / "screens" / "f1.png")}),
                        json.dumps({"stepIndex": 2, "enableThinking": True, "actionOp": "press_key", "actionSummary": "press_key right", "uiChanged": True, "rationale": "Right", "thought": "Move right now.", "screenshotPath": str(sc / "screens" / "f2.png")}),
                    ]
                ) + "\n",
                encoding="utf-8",
            )

            out_dir = root / "out_sash_v41"
            dpo_path = out_dir / "atomic_v4_1_dpo.jsonl"
            man = pack_atomic_v4_dataset(
                pixel_runs=[px_dir],
                web_runs=[],
                out_dir=out_dir,
                sash_dir=sdir,
                max_sash_replay=4,
                sash_stage1_ratio=0.5,
                sash_val_max=2,
                discipline_upsample=1,
                v4_1_enhancements=True,
                export_dpo_path=dpo_path,
                include_synthetic_dpo=True,
                val_ratio=0.25,
                seed=42,
            )
            train_rows = [json.loads(l) for l in Path(man["train_jsonl"]).read_text(encoding="utf-8").splitlines() if l.strip()]
            val_rows = [json.loads(l) for l in Path(man["val_jsonl"]).read_text(encoding="utf-8").splitlines() if l.strip()]
            dpo_rows = [json.loads(l) for l in dpo_path.read_text(encoding="utf-8").splitlines() if l.strip()]

            self.assertGreaterEqual(man["counts"]["sash_replay_count"], 3)
            self.assertGreaterEqual(man["counts"]["sash_val_count"], 1)
            val_sash_runs = {r["sash_meta"]["run_id"] for r in val_rows if r["sash_meta"].get("source") == "sash_replay"}
            train_sash_runs = {r["sash_meta"]["run_id"] for r in train_rows if r["sash_meta"].get("source") == "sash_replay"}
            self.assertEqual(val_sash_runs & train_sash_runs, set())
            tg = {r["sash_meta"]["group_key"] for r in train_rows}
            vg = {r["sash_meta"]["group_key"] for r in val_rows}
            self.assertEqual(tg & vg, set())
            self.assertGreaterEqual(len(dpo_rows), 2)
            for dp in dpo_rows:
                self.assertEqual(len(dp["messages"]), 3)
                self.assertNotEqual(dp["rejected_response"].strip(), dp["messages"][-1]["content"].strip())
                self.assertNotIn(dp["sash_meta"]["group_key"], vg)
                self.assertTrue(all((out_dir / im).is_file() for im in dp["images"]))
            self.assertEqual(len(build_v4_dpo_pairs([])), 0)

    def test_extract_raw_turns_ignores_resolved_diagnosis(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "web-run"
            match_dir = run_dir / "match-01"
            screens_dir = match_dir / "screens"
            _write_tiny_png(screens_dir / "001-step-001-before.png", width=160, height=90)
            _write_tiny_png(screens_dir / "002-step-001-after.png", width=160, height=90)

            raw_turn = {
                "schemaVersion": "atomic_raw_turn.v1",
                "sessionId": "demo-resolved-diag",
                "gameId": "hidden_world_hegemony",
                "armId": "airi-tiered-full",
                "stepIndex": 52,
                "executedTier": "tier1",
                "enableThinking": False,
                "beforeScreenshotPath": str(screens_dir / "001-step-001-before.png"),
                "afterScreenshotPath": str(screens_dir / "002-step-001-after.png"),
                "observationBefore": {
                    "surfaceMode": "dom",
                    "surfaceHash": "h1",
                    "viewport": {"width": 1600, "height": 1000},
                    "hasActiveDialog": False,
                    "hasCanvas": False,
                    "elements": [
                        {
                            "ref": "e37",
                            "role": "button",
                            "name": "让过",
                            "disabled": False,
                            "bbox": {"x": 1200, "y": 800, "width": 120, "height": 40},
                        }
                    ],
                    "visibleTextBlocks": [],
                    "diffFromPrevious": {"changed": True},
                },
                "observationAfter": {
                    "surfaceMode": "dom",
                    "surfaceHash": "h2",
                    "viewport": {"width": 1600, "height": 1000},
                    "hasActiveDialog": False,
                    "hasCanvas": False,
                    "elements": [],
                    "visibleTextBlocks": [],
                },
                "workingMemoryDigest": "(empty)",
                "recentActions": [],
                "toolScratchpad": [],
                "registeredMacros": [],
                "openDiagnosisBefore": {
                    "diagnosisId": "diag-49",
                    "status": "resolved",
                    "diagnosticKind": "strategic_regression",
                    "summary": "Previous loop already resolved.",
                    "hypotheses": [{"hypothesisId": "hyp-1"}],
                    "failedApproachSignatures": ["target:让过", "click:让过"],
                },
                "llmAttempts": [
                    {
                        "attemptIndex": 1,
                        "phase": "accepted_act",
                        "enableThinking": False,
                        "systemPrompt": "sys",
                        "userPrompt": "usr",
                        "rawOutput": json.dumps(
                            {
                                "mode": "act",
                                "action": {"op": "click", "ref": "e37"},
                                "goalStatus": "in_progress",
                                "rationale": "Click pass after prior diagnosis resolved.",
                                "memoryNotes": [],
                            },
                            ensure_ascii=False,
                        ),
                        "parsedMode": "act",
                        "parsedDecision": {
                            "mode": "act",
                            "action": {"op": "click", "ref": "e37"},
                            "goalStatus": "in_progress",
                            "rationale": "Click pass after prior diagnosis resolved.",
                            "memoryNotes": [],
                        },
                    }
                ],
                "chosenPayload": {"kind": "act", "action": {"op": "click", "ref": "e37"}, "summary": "click e37"},
                "chosenRationale": "Click pass after prior diagnosis resolved.",
                "chosenThought": "",
                "chosenGoalStatus": "in_progress",
                "memoryNotesWritten": [],
                "evalBefore": {"isTerminal": False},
                "evalAfter": {"isTerminal": False},
                "uiChanged": True,
                "dispatched": True,
                "receiptClosed": True,
                "auditRejectedCount": 0,
                "unexpectedEffects": [],
                "latencyMs": 100,
            }
            (match_dir / "sft_raw_turns.jsonl").write_text(
                json.dumps(raw_turn, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            stats: dict[str, int] = {"skipped_validation_fail": 0, "skipped_missing_image": 0}
            sft_rows, dpo_rows = _extract_raw_turn_samples([run_dir], root / "packed", stats=stats)
            self.assertEqual(stats["skipped_validation_fail"], 0)
            self.assertEqual(len(sft_rows), 1)
            self.assertEqual(len(dpo_rows), 0)
            self.assertNotIn("OPEN DIAGNOSTIC ASSESSMENT:", sft_rows[0]["messages"][1]["content"])

    def test_qwen4_reasoning_effort_mapping_and_complete_hf_fallback(self) -> None:
        import contextlib
        from types import SimpleNamespace
        from colab.annotate_with_local_vlm import (
            LocalTransformersTeacherClient,
            build_teacher_chat_template_kwargs,
        )

        self.assertEqual(
            build_teacher_chat_template_kwargs("Qwen/Qwen4-35B-A3B-FP8", "medium"),
            {"reasoning_effort": "low"},
        )
        self.assertEqual(
            build_teacher_chat_template_kwargs("Qwen/Qwen4-35B-A3B-FP8", "none"),
            {"reasoning_effort": "off"},
        )
        for valid_effort in ("off", "low", "high", "xhigh"):
            self.assertEqual(
                build_teacher_chat_template_kwargs("Qwen/Qwen4-35B-A3B-FP8", valid_effort),
                {"reasoning_effort": valid_effort},
            )

        class _TensorStub:
            def __init__(self, shape: tuple[int, int] = (1, 2)) -> None:
                self.shape = shape

            def to(self, _device: Any) -> "_TensorStub":
                return self

            def __getitem__(self, _item: Any) -> "_TensorStub":
                return self

        seen_kwargs: list[dict[str, Any]] = []

        class _ProcessorStub:
            def apply_chat_template(self, _msgs: Any, **_kw: Any) -> str:
                seen_kwargs.append(dict(_kw))
                if _kw.get("reasoning_effort") == "medium":
                    raise ValueError("unsupported reasoning_effort value: 'medium'")
                return "<prompt>"

            def __call__(self, **_kw: Any) -> dict[str, Any]:
                return {"input_ids": _TensorStub()}

            def batch_decode(self, _ids: Any, skip_special_tokens: bool = False) -> list[str]:
                del skip_special_tokens
                return ['{"mode":"act"}']

        class _ModelStub:
            device = "cpu"

            def parameters(self) -> list[Any]:
                return []

            def generate(self, **_kw: Any) -> _TensorStub:
                return _TensorStub((1, 4))

        client = LocalTransformersTeacherClient.__new__(LocalTransformersTeacherClient)
        client.model_name = "custom_vlm"
        client.reasoning_effort = "medium"
        client._torch = SimpleNamespace(inference_mode=contextlib.nullcontext)
        client.processor = _ProcessorStub()
        client.model = _ModelStub()

        seen_kwargs.clear()
        client.model_name = "qwen4_mock"
        out_q4 = client.complete_hf(hf_messages=[{"role": "user", "content": "hi"}], images=[])
        self.assertEqual(out_q4, '{"mode":"act"}')
        self.assertEqual(seen_kwargs[0].get("reasoning_effort"), "low")

        # Verify ValueError fallback when a processor rejects a custom reasoning_effort
        seen_kwargs.clear()
        orig_apply = client.processor.apply_chat_template

        def _reject_first_qwen4(_msgs: Any, **_kw: Any) -> str:
            seen_kwargs.append(dict(_kw))
            if "reasoning_effort" in _kw:
                raise ValueError("unsupported reasoning_effort")
            return "<prompt>"

        client.processor.apply_chat_template = _reject_first_qwen4  # type: ignore[method-assign]
        out_fb = client.complete_hf(hf_messages=[{"role": "user", "content": "hi"}], images=[])
        self.assertEqual(out_fb, '{"mode":"act"}')
        self.assertEqual(len(seen_kwargs), 2)
        self.assertIn("reasoning_effort", seen_kwargs[0])
        self.assertEqual(seen_kwargs[1].get("enable_thinking"), True)
        client.processor.apply_chat_template = orig_apply  # type: ignore[method-assign]

    def test_m2_6_declared_keys_macro_whitelist_memory_ref_and_verification_plan_gates(self) -> None:
        from flywheel.exporter.atomic_sft_packer import (
            ATOMIC_DOM_SYSTEM_PROMPT,
            ATOMIC_PIXEL_SYSTEM_PROMPT,
            audit_atomic_sample_m2_6,
            extract_declared_keys_from_prompt,
            extract_registered_macros_from_prompt,
            find_transient_refs_in_memory_notes,
            sanitize_memory_notes_transient_refs,
            validate_atomic_sft_reply,
        )

        gba_prompt = (
            "<image>\n\nGoal: Walk north.\n\n"
            "Step 1 | mode=pixel | hash=px-1 | viewport=480x320\n\n"
            "Available Hardware Keys: [up, down, left, right, a, b, start, select]"
        )
        self.assertEqual(
            extract_declared_keys_from_prompt(gba_prompt),
            ["up", "down", "left", "right", "a", "b", "start", "select"],
        )

        # 1) declaredKeys gate rejects PC WASD key `d` on GBA pixel prompt
        bad_wasd = {
            "messages": [
                {"role": "system", "content": ATOMIC_PIXEL_SYSTEM_PROMPT},
                {"role": "user", "content": gba_prompt},
                {"role": "assistant", "content": json.dumps({"mode": "act", "action": {"op": "press_key", "key": "d", "repeat": 1}, "goalStatus": "in_progress", "rationale": "move right", "memoryNotes": []}, ensure_ascii=False)},
            ],
            "images": ["images/f.png"],
        }
        res_wasd = audit_atomic_sample_m2_6(bad_wasd)
        self.assertFalse(res_wasd["ok"])
        self.assertTrue(res_wasd["declared_key_violation"])

        good_gba = {
            **bad_wasd,
            "messages": [
                bad_wasd["messages"][0],
                bad_wasd["messages"][1],
                {"role": "assistant", "content": json.dumps({"mode": "act", "action": {"op": "press_key", "key": "right", "repeat": 1}, "goalStatus": "in_progress", "rationale": "move right", "memoryNotes": []}, ensure_ascii=False)},
            ],
        }
        res_good_gba = audit_atomic_sample_m2_6(good_gba)
        self.assertTrue(res_good_gba["ok"])
        self.assertFalse(res_good_gba["declared_key_violation"])

        # 2) transient ref detection & sanitization in memoryNotes (e\d+, place-xxx, rev-xxxx)
        raw_notes = [
            {"key": "k1", "scope": "general", "fact": "改为点击 e33 跳过无关，避免死循环"},
            {"key": "k2", "scope": "general", "fact": "先点e37再关闭面板"},
            {"key": "k3", "scope": "general", "fact": "点击e99未知控件"},
            {"key": "k4", "scope": "place", "fact": "在 place-001 和 rev-78b555b4 遇到阻挡"},
            {"key": "k5", "scope": "strategy", "fact": "招式撞击 PP 0/35 时切飞叶快刀"},
        ]
        found_refs = find_transient_refs_in_memory_notes(raw_notes)
        self.assertIn("e33", found_refs)
        self.assertIn("e37", found_refs)
        self.assertIn("e99", found_refs)
        self.assertIn("place-001", found_refs)
        self.assertIn("rev-78b555b4", found_refs)

        cleaned_notes, mstats = sanitize_memory_notes_transient_refs(
            raw_notes,
            element_names_by_ref={"e33": "跳过无关", "e37": "关闭卡牌详情"},
        )
        self.assertEqual(len(cleaned_notes), 3)
        self.assertEqual(mstats["rewritten"], 2)
        self.assertEqual(mstats["dropped_unrewritable"], 2)
        self.assertEqual(mstats["kept_clean"], 1)
        self.assertEqual(find_transient_refs_in_memory_notes(cleaned_notes), [])
        self.assertIn("「关闭卡牌详情」", cleaned_notes[1]["fact"])
        self.assertNotIn("e33", cleaned_notes[0]["fact"])

        # Audit rejects unsanitized transient ref in DOM memoryNotes
        dom_usr = (
            "<image>\n\nStep 5 | mode=dom | hash=rev-abc123\n\n"
            "Interactive Elements (1 enabled, 0 disabled):\n"
            'e33 [button] "跳过无关" @100,200'
        )
        bad_mem_sample = {
            "messages": [
                {"role": "system", "content": ATOMIC_DOM_SYSTEM_PROMPT},
                {"role": "user", "content": dom_usr},
                {"role": "assistant", "content": json.dumps({"mode": "act", "action": {"op": "click", "ref": "e33"}, "goalStatus": "in_progress", "rationale": "skip", "memoryNotes": [{"key": "m1", "scope": "general", "fact": "点击 e33 跳过无关"}]}, ensure_ascii=False)},
            ],
            "images": ["images/f.png"],
        }
        res_mem = audit_atomic_sample_m2_6(bad_mem_sample)
        self.assertFalse(res_mem["ok"])
        self.assertTrue(res_mem["transient_ref_in_memory"])

        # 2b) Core P1-1 (v2.2) alignment: grounded place-\d+ allowed for turn/scene/episode,
        #     forbidden for lifetime="persistent" or ungrounded/hallucinated place-\d+; rev-/e\d+ always forbidden.
        from flywheel.exporter.atomic_sft_packer import extract_grounded_place_ids_from_prompt

        px_usr_with_place = (
            "<image>\n\nStep 6 | mode=pixel | advisoryPlace=matched:place-002\n"
            "Spatial Topology: place-002 blocked=[up] | passable=[left] | untried=[right, down]\n"
            "Available Hardware Keys: [up, down, left, right, a, b, start, select]\n"
        )
        self.assertEqual(extract_grounded_place_ids_from_prompt(px_usr_with_place), {"place-002"})

        def _make_place_sample(notes: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "messages": [
                    {"role": "system", "content": ATOMIC_PIXEL_SYSTEM_PROMPT},
                    {"role": "user", "content": px_usr_with_place},
                    {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "mode": "act",
                                "action": {"op": "press_key", "key": "left", "repeat": 1},
                                "goalStatus": "in_progress",
                                "rationale": "detour left",
                                "memoryNotes": notes,
                            },
                            ensure_ascii=False,
                        ),
                    },
                ],
                "images": ["images/f.png"],
            }

        # Allowed: default/episode & scene lifetimes with grounded place-002
        ok_ep = audit_atomic_sample_m2_6(
            _make_place_sample([
                {"key": "place_002_tree", "scope": "place", "fact": "在 place-002 向左绕开灌木墙"},
                {"key": "place_002_scene", "scope": "place", "lifetime": "scene", "fact": "place-002 上方被堵"},
            ])
        )
        self.assertTrue(ok_ep["ok"], ok_ep)
        self.assertFalse(ok_ep["transient_ref_in_memory"])

        # Forbidden: lifetime="persistent" even when place-002 is grounded in User Prompt
        bad_pers = audit_atomic_sample_m2_6(
            _make_place_sample([
                {"key": "place_002_pers", "scope": "place", "lifetime": "persistent", "fact": "跨局记住 place-002"},
            ])
        )
        self.assertFalse(bad_pers["ok"])
        self.assertTrue(bad_pers["transient_ref_in_memory"])

        # Forbidden: hallucinated/ungrounded place-999 not present in User Prompt
        bad_ungrounded = audit_atomic_sample_m2_6(
            _make_place_sample([
                {"key": "place_999_halluc", "scope": "place", "lifetime": "episode", "fact": "回到 place-999"},
            ])
        )
        self.assertFalse(bad_ungrounded["ok"])
        self.assertTrue(bad_ungrounded["transient_ref_in_memory"])

        # Sanitizer preserves grounded episode place-002 while dropping persistent/ungrounded place & rev-
        mixed_notes = [
            {"key": "k_keep", "scope": "place", "lifetime": "episode", "fact": "在 place-002 绕路"},
            {"key": "k_drop_pers", "scope": "place", "lifetime": "persistent", "fact": "跨局 place-002"},
            {"key": "k_drop_ungr", "scope": "place", "lifetime": "episode", "fact": "跨局残留 place-999"},
            {"key": "k_drop_rev", "scope": "general", "lifetime": "episode", "fact": "在 rev-78b555b4 阻挡"},
        ]
        san_p, san_st = sanitize_memory_notes_transient_refs(
            mixed_notes,
            allowed_episode_place_ids={"place-002"},
        )
        self.assertEqual([n["key"] for n in san_p], ["k_keep"])
        self.assertEqual(san_st["kept_clean"], 1)
        self.assertEqual(san_st["dropped_unrewritable"], 3)

        # 3) run_macro whitelist rejects hallucinated macroId not present in Working Memory
        self.assertEqual(extract_registered_macros_from_prompt("Working Memory:\n(empty)"), set())
        self.assertEqual(
            extract_registered_macros_from_prompt("Working Memory:\n- [macro] advance_dialogue_chain"),
            {"advance_dialogue_chain"},
        )
        self.assertEqual(
            extract_registered_macros_from_prompt(
                "Tool Scratchpad (this turn):\nTool [memory.register_macro] => verified: dom_chain_board_4_0"
            ),
            {"dom_chain_board_4_0"},
        )
        bad_macro = {
            "messages": [
                {"role": "system", "content": ATOMIC_PIXEL_SYSTEM_PROMPT},
                {"role": "user", "content": gba_prompt + "\n\nWorking Memory:\n(empty)"},
                {"role": "assistant", "content": json.dumps({"mode": "run_macro", "macroId": "battle_dialog_advance", "goalStatus": "in_progress", "rationale": "advance", "memoryNotes": []}, ensure_ascii=False)},
            ],
            "images": ["images/f.png"],
        }
        res_macro = audit_atomic_sample_m2_6(bad_macro)
        self.assertFalse(res_macro["ok"])
        self.assertTrue(res_macro["hallucinated_macro_id"])

        ok_macro = {
            **bad_macro,
            "messages": [
                bad_macro["messages"][0],
                {"role": "user", "content": gba_prompt + "\n\nWorking Memory:\n- [macro] battle_dialog_advance"},
                bad_macro["messages"][2],
            ],
        }
        self.assertTrue(audit_atomic_sample_m2_6(ok_macro)["ok"])

        # 4) Strict verificationPlan validation even when require_audit=False
        bad_vplan_reply = json.dumps(
            {
                "mode": "act",
                "action": {"op": "press_key", "key": "right", "repeat": 1},
                "goalStatus": "in_progress",
                "rationale": "pivot",
                "memoryNotes": [],
                "decisionAudit": {
                    "diagnosisId": "d1",
                    "acknowledgedHypothesisId": "h1",
                    "changedApproach": True,
                    "correctionSummary": "pivot right",
                    "verificationPlan": None,
                },
            },
            ensure_ascii=False,
        )
        chk_vp = validate_atomic_sft_reply(bad_vplan_reply, require_audit=False, strict_json=True)
        self.assertFalse(chk_vp["ok"])
        self.assertTrue(chk_vp.get("invalid_decision_audit"))

    def test_convert_sash_routes_pc_wasd_away_from_gba_pixel_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sash_dir = root / "sash"
            _write_tiny_png(sash_dir / "images" / "f.png")
            rows = [
                {
                    "messages": [{"role": "user", "content": "<image>step"}, {"role": "assistant", "content": "ACT key=W", "loss": True}],
                    "images": ["images/f.png"],
                    "sash_meta": {"episode_id": "pc_w_1", "genre": "rpg", "game_id": "clair_obscur_expedition_33"},
                },
                {
                    "messages": [{"role": "user", "content": "<image>step"}, {"role": "assistant", "content": "ACT key=UP", "loss": True}],
                    "images": ["images/f.png"],
                    "sash_meta": {"episode_id": "gba_up_1", "genre": "rpg", "game_id": "pokemon_firered"},
                },
            ]
            sash_jsonl = sash_dir / "stage2_sash_train.jsonl"
            sash_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            converted = convert_sash_jsonl_to_atomic(
                sash_jsonl=sash_jsonl,
                sash_root=sash_dir,
                out_dir=root / "out",
                max_samples=10,
                seed=42,
            )
            self.assertEqual(len(converted), 2)
            by_game = {s["sash_meta"]["game_id"]: s for s in converted}
            self.assertEqual(by_game["clair_obscur_expedition_33"]["sash_meta"]["surface"], "dom")
            self.assertEqual(by_game["pokemon_firered"]["sash_meta"]["surface"], "pixel")
            from flywheel.exporter.atomic_sft_packer import audit_atomic_sample_m2_6
            for sample in converted:
                aud = audit_atomic_sample_m2_6(sample)
                self.assertTrue(aud["ok"], f"Unexpected M2-6 failure: {aud}")
                self.assertFalse(aud["declared_key_violation"])

    def test_dpo_step1_health_gate_and_merged_sft_ref_flow(self) -> None:
        from colab.run_qwen4_swift import evaluate_dpo_step1_health, install_step1_forward_health_gate
        from colab.run_qwen4_v4_atomic import build_parser, run_v4_atomic_relay

        # Healthy Step 1 (policy == ref_model at init): loss ~= ln(2), margin ~= 0
        ok_good, _ = evaluate_dpo_step1_health({"loss": 0.693, "rewards/margins": 0.04}, step=1)
        self.assertTrue(ok_good)

        # Exact V4.2 ref_model mismatch bug: Step 1 loss=0.4375, rewards/margins=+17.20 -> ABORT!
        ok_bad, msg_bad = evaluate_dpo_step1_health({"loss": 0.4375, "rewards/margins": 17.202}, step=1)
        self.assertFalse(ok_bad)
        self.assertIn("ref_model", msg_bad)

        # Trainer wrapper raises immediately on Step-1 mismatched DPO
        class _DummyDpoTrainer:
            def __init__(self) -> None:
                self.state = type("S", (), {"global_step": 1})()

            def log(self, logs: dict[str, Any]) -> None:
                self.last = logs

        install_step1_forward_health_gate(is_dpo=True, trainer_cls=_DummyDpoTrainer)
        tr = _DummyDpoTrainer()
        with self.assertRaises(RuntimeError):
            tr.log({"loss": 0.4375, "rewards/margins": 17.202})

        # Verify relay merges Stage-1 SFT -> merged_sft_fp8 before DPO, and merges final DPO into merged_sft_fp8!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bundle_dir = root / "b"
            bundle_dir.mkdir(parents=True, exist_ok=True)
            (bundle_dir / "atomic_v4_train.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")
            (bundle_dir / "atomic_v4_val.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")
            (bundle_dir / "atomic_v4_dpo.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")
            tar_path = root / "bundle.tar"
            with tarfile.open(tar_path, "w") as tf:
                for fn in ("atomic_v4_train.jsonl", "atomic_v4_val.jsonl", "atomic_v4_dpo.jsonl"):
                    tf.add(bundle_dir / fn, arcname=fn)

            base_dir = root / "base_fp8"
            base_dir.mkdir(parents=True, exist_ok=True)
            work_dir = root / "wrk"
            merge_calls: list[tuple[str, str, str]] = []

            def _fake_merge(*, base_model_dir: Path, adapter_dir: Path, merged_out_dir: Path) -> dict[str, Any]:
                merged_out_dir.mkdir(parents=True, exist_ok=True)
                merge_calls.append((base_model_dir.name, adapter_dir.name, merged_out_dir.name))
                return {"ok": True}

            def _fake_subproc(cmd: list[str], *, env: dict[str, str], cwd: Path, dry_run: bool) -> None:
                del env, cwd, dry_run
                if "sft" in cmd:
                    (work_dir / "checkpoints" / "atomic_v4" / "checkpoint-100").mkdir(parents=True, exist_ok=True)
                elif "rlhf" in cmd:
                    (work_dir / "checkpoints" / "atomic_v4_dpo" / "checkpoint-50").mkdir(parents=True, exist_ok=True)

            args = build_parser().parse_args(
                [
                    "--bundle-tar", str(tar_path),
                    "--drive-root", str(root / "drv"),
                    "--work-root", str(work_dir),
                    "--local-base-dir", str(base_dir),
                    "--sash-replay-count", "0",
                    "--general-replay-count", "0",
                    "--skip-web-grounding",
                    "--enable-dpo",
                    "--skip-export",
                    "--skip-eval",
                ]
            )
            with (
                mock.patch("colab.run_qwen4_v4_atomic._prepare_base_model", return_value=base_dir),
                mock.patch("colab.run_qwen4_v4_atomic._probe_swift_supported_flags", return_value={"--tuner_type", "--torch_dtype", "--rpo_alpha", "--logging_first_step"}),
                mock.patch("colab.run_qwen4_v4_atomic._run_subprocess", side_effect=_fake_subproc),
                mock.patch("colab.run_qwen4_v4_atomic.merge_lora_into_qwen4_checkpoint", side_effect=_fake_merge),
            ):
                res = run_v4_atomic_relay(args)

            # Merge 1: base_fp8 + checkpoint-100 -> merged_sft_fp8
            # Merge 2: merged_sft_fp8 + checkpoint-50 -> merged_qwen4_fp8
            self.assertEqual(
                merge_calls,
                [
                    ("base_fp8", "checkpoint-100", "merged_sft_fp8"),
                    ("merged_sft_fp8", "checkpoint-50", "merged_qwen4_fp8"),
                ],
            )
            self.assertIn("--rpo_alpha", res["dpo_cmd"])
            self.assertNotIn("--adapters", res["dpo_cmd"])
            self.assertTrue(any("atomic_v4_dpo.jsonl" in t for t in res["dpo_cmd"]))

    def test_v4_4_dpo_best_checkpoint_selection_think_dedup_and_v31_tools(self) -> None:
        from colab.eval_qwen4_atomic import score_atomic_val_prediction
        from colab.run_qwen4_v4_atomic import _find_best_or_latest_checkpoint
        from colab.train_qwen4_lora import build_qwen4_swift_dpo_command

        # 1) DPO command aligns save_steps=25 with eval_steps=25 and enables load_best_model_at_end=true
        cmd = build_qwen4_swift_dpo_command(
            model_path=Path("/m"),
            dpo_jsonl=Path("/d.jsonl"),
            val_jsonl=Path("/dv.jsonl"),
            output_dir=Path("/out"),
            save_steps=25,
            eval_steps=25,
            load_best_model_at_end=True,
            supported_flags={
                "--tuner_type", "--torch_dtype", "--rpo_alpha", "--eval_steps",
                "--load_best_model_at_end", "--metric_for_best_model", "--greater_is_better",
            },
        )
        self.assertIn("--load_best_model_at_end", cmd)
        self.assertEqual(cmd[cmd.index("--save_steps") + 1], "25")
        self.assertEqual(cmd[cmd.index("--eval_steps") + 1], "25")
        self.assertEqual(cmd[cmd.index("--metric_for_best_model") + 1], "eval_loss")

        # 2) _find_best_or_latest_checkpoint prefers best_model_checkpoint (ckpt-75) over later ckpt-93
        with tempfile.TemporaryDirectory() as td:
            dpo_root = Path(td) / "v0-run"
            c75 = dpo_root / "checkpoint-75"
            c93 = dpo_root / "checkpoint-93"
            c75.mkdir(parents=True)
            c93.mkdir(parents=True)
            (c75 / "adapter_config.json").write_text("{}", encoding="utf-8")
            (c93 / "adapter_config.json").write_text("{}", encoding="utf-8")
            (c93 / "trainer_state.json").write_text(
                json.dumps({"best_model_checkpoint": str(c75), "best_metric": 0.7541}),
                encoding="utf-8",
            )
            picked = _find_best_or_latest_checkpoint(Path(td))
            self.assertEqual(picked, c75)

        # 3) compress_concise_think never doubles leading '1) Visual/Diff:' prefixes
        th = compress_concise_think(
            "1) Visual/Diff: Webpage observed.\n2) Check: Pivot right.\n3) Decision: click e4.",
            "Click e4",
            min_chars=120,
            max_chars=500,
            action_summary="click e4",
        )
        self.assertNotIn("1) Visual/Diff: 1) Visual/Diff:", th)
        self.assertTrue(th.startswith("1) Visual/Diff:"))

        # 4) eval_qwen4_atomic accepts v3.1 dynamic tools (memory.search_narrative / session.restore)
        for cap, inp in (
            ("memory.search_narrative", {"query": "天顶浑天仪 停摆时刻"}),
            ("session.restore", {"slot": "before_ending_choice"}),
        ):
            sc = score_atomic_val_prediction(
                {"sash_meta": {"category": "tool_discipline", "subkind": "tool_call_scoped", "tier": "tier2_escalated"}},
                f"<think>{'Check narrative memory before answering final puzzle. ' * 4}</think>\n"
                + json.dumps({"mode": "tool_call", "capability": cap, "input": inp, "goalStatus": "in_progress", "rationale": "verify clue"}, ensure_ascii=False),
            )
            self.assertTrue(sc["tool_discipline_ok"], sc)


if __name__ == "__main__":
    unittest.main()
