"""Unit tests for V3 anti-collapse data packing, training flags, and Tier 2 Thinking Gate."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from colab.eval_qwen4_sash import (  # noqa: E402
    compare_models,
    evaluate_tier2_thinking_gate,
    score_tier2_gate_prediction,
)
from colab.export_qwen4_to_basalt import inspect_basalt_pack  # noqa: E402
from colab.train_qwen4_lora import build_parser, build_qwen4_swift_stage_command  # noqa: E402
from flywheel.config import resolve_config  # noqa: E402
from flywheel.db import FlywheelDB  # noqa: E402
from flywheel.exporter.sash_packer import (  # noqa: E402
    STALL_RECOVERY_PROMPT_PREFIX,
    export_sash_dataset,
)
from flywheel.exporter.tiered_sft_packer import pack_tiered_runs_to_sft  # noqa: E402


def _write_tiny_png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 8, 8
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * w for _ in range(h))

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


class _StubClient:
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self._idx = 0
        self.reasoning_effort = "auto"
        self.seen_efforts: list[str] = []

    def complete_hf(self, **kwargs) -> str:
        del kwargs
        self.seen_efforts.append(self.reasoning_effort)
        out = self._replies[self._idx % len(self._replies)]
        self._idx += 1
        return out


class TestQwen4V3Pipeline(unittest.TestCase):
    def test_sash_packer_stall_recovery_and_stage1_think_retention(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = resolve_config(root / "fw")
            cfg.ensure_dirs()
            db = FlywheelDB(cfg.db_path)

            for ep_idx, ep_id in enumerate(("ep_train_01", "ep_val_02")):
                raw_dir = root / "raw" / ep_id
                frames = raw_dir / "frames"
                for seq in range(4):
                    _write_tiny_png(frames / f"f{seq}.png")
                    _write_tiny_png(frames / f"f{seq}_after.png")

                events = [
                    {
                        "seq": 0,
                        "ts_ms": 100,
                        "frame_before": "frames/f0.png",
                        "frame_after": "frames/f0_after.png",
                        "action_dsl": "ACT key=UP",
                        "screen_diff": 0.001,
                        "step_mode": "think",
                        "thought_text": "初始观察需要向上移动对齐门洞位置。",
                    },
                    {
                        "seq": 1,
                        "ts_ms": 200,
                        "frame_before": "frames/f1.png",
                        "frame_after": "frames/f1_after.png",
                        "action_dsl": "ACT key=UP",
                        "screen_diff": 0.0005,
                        "step_mode": "instant",
                        "thought_text": "",
                    },
                    {
                        "seq": 2,
                        "ts_ms": 300,
                        "frame_before": "frames/f2.png",
                        "frame_after": "frames/f2_after.png",
                        "action_dsl": "ACT key=RIGHT",
                        "screen_diff": 0.05,
                        "step_mode": "instant",
                        "thought_text": "",
                    },
                    {
                        "seq": 3,
                        "ts_ms": 400,
                        "frame_before": "frames/f3.png",
                        "frame_after": "frames/f3_after.png",
                        "action_dsl": "ACT key=UP",
                        "screen_diff": 0.25,
                        "step_mode": "instant",
                        "thought_text": "",
                    },
                ]
                db.upsert_episode_with_events(
                    episode_id=ep_id,
                    source="manual",
                    genre="pokemon",
                    game_id="pokemon_firered",
                    raw_dir=str(raw_dir),
                    source_ref=f"ref:{ep_id}",
                    meta={"goal": "进入宝可梦中心"},
                    events=events,
                    enqueue_annotate=False,
                )
                for db_ev in db.get_episode_events(ep_id):
                    src_ev = events[int(db_ev["seq"])]
                    db.update_event_annotation(
                        event_id=int(db_ev["id"]),
                        step_mode=src_ev["step_mode"],
                        thought_text=src_ev["thought_text"] or None,
                    )
                    db.update_event_verification(
                        event_id=int(db_ev["id"]),
                        verify_status="pass",
                        reasons=[],
                    )
                db.update_episode_status(episode_id=ep_id, status="verified", think_count=1)

            out_v3 = root / "sash_v3"
            manifest = export_sash_dataset(
                db=db,
                cfg=cfg,
                out_dir=out_v3,
                val_ratio=0.5,
                balance_genres=False,
                enable_stall_recovery=True,
                stall_streak_trigger=2,
                stage1_keep_think_ratio=1.0,
            )
            self.assertEqual(manifest["recipe"]["enable_stall_recovery"], True)
            self.assertEqual(manifest["recipe"]["stage1_keep_think_ratio"], 1.0)
            self.assertTrue(STALL_RECOVERY_PROMPT_PREFIX.startswith("【连续停滞告警】"))
            self.assertGreaterEqual(manifest["files"]["stage1_instant_train.jsonl"]["kept_think_turns"], 1)
            self.assertGreaterEqual(manifest["files"]["stage2_sash_train.jsonl"]["stall_recovery_turns"], 1)

            s2_rows = [
                json.loads(line)
                for line in (out_v3 / "stage2_sash_train.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            has_stall_alert = any(
                STALL_RECOVERY_PROMPT_PREFIX in str(m.get("content", ""))
                and "<think>" in str(row["messages"][idx + 1].get("content", ""))
                for row in s2_rows
                for idx, m in enumerate(row["messages"])
                if m.get("role") == "user"
            )
            self.assertTrue(has_stall_alert)

    def test_tiered_sft_packer_filters_collapsed_and_synthesizes_spatial_diagnosis(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "ab-airi-tiered-sample"
            for sid in ("T1_center", "T2_collapsed", "T4_forest"):
                emu_dir = run_dir / sid / "emu"
                for i in range(4):
                    _write_tiny_png(emu_dir / f"step_{i:04d}.png")

            long_think_t1 = "主角红帽在蓝色门洞左下方约一格位置，连续向上顶墙无位移，对比像素需要向右调整一格再上移进门。" * 3
            long_think_t4 = "当前森林画面右下花丛旁可见精灵球，刚才对话框已结束或受花丛边缘阻挡，应当绕向下方空白格推进。" * 3
            raw_t1_tier2 = (
                f"<think>{long_think_t1}\n\nI have thought about this long enough; time to give my answer.</think>\n"
                + json.dumps(
                    {
                        "scene": "overworld",
                        "goal_status": "in_progress",
                        "action": "right",
                        "steps": 1,
                        "evidence": "主角偏在蓝色门洞左侧墙壁前",
                        "plan": "向右移动一格对齐正门洞",
                    },
                    ensure_ascii=False,
                )
            )
            raw_t4_tier2 = f"<think>{long_think_t4}</think>\n" + json.dumps(
                {
                    "scene": "overworld",
                    "goal_status": "in_progress",
                    "action": "down",
                    "steps": 1,
                    "evidence": "精灵球位于主角右下方花丛边",
                    "plan": "先向下移一格对齐道具行",
                },
                ensure_ascii=False,
            )
            raw_t2_collapsed = json.dumps(
                {
                    "scene": "overworld",
                    "goal_status": "in_progress",
                    "action": "left",
                    "steps": 1,
                    "evidence": "室内大厅",
                    "plan": "左移",
                },
                ensure_ascii=False,
            )

            t1_rows = [
                {
                    "step_index": 1,
                    "tier": "tier1_direct",
                    "frame_before": r"T1_center\emu\step_0000.png",
                    "screen_diff": 0.12,
                    "effective_change": True,
                    "raw_output": json.dumps(
                        {
                            "scene": "overworld",
                            "goal_status": "in_progress",
                            "action": "up",
                            "steps": 2,
                            "evidence": "中心正门在正上方",
                            "plan": "向上走两步",
                        },
                        ensure_ascii=False,
                    ),
                },
                {
                    "step_index": 2,
                    "tier": "tier1_direct",
                    "frame_before": r"T1_center\emu\step_0001.png",
                    "screen_diff": 0.0,
                    "effective_change": False,
                    "raw_output": json.dumps(
                        {
                            "scene": "overworld",
                            "goal_status": "in_progress",
                            "action": "up",
                            "steps": 1,
                            "evidence": "大门上方",
                            "plan": "继续上移",
                        },
                        ensure_ascii=False,
                    ),
                },
                {
                    "step_index": 3,
                    "tier": "tier2_escalated",
                    "frame_before": r"T1_center\emu\step_0002.png",
                    "screen_diff": 0.09,
                    "effective_change": True,
                    "raw_output": raw_t1_tier2,
                },
            ]
            t2_rows = [
                {
                    "step_index": 1,
                    "tier": "tier2_escalated",
                    "frame_before": r"T2_collapsed\emu\step_0000.png",
                    "screen_diff": 0.0,
                    "effective_change": False,
                    "raw_output": raw_t2_collapsed,
                }
            ]
            t4_rows = [
                {
                    "step_index": 1,
                    "tier": "tier2_escalated",
                    "frame_before": r"T4_forest\emu\step_0000.png",
                    "screen_diff": 0.08,
                    "effective_change": True,
                    "raw_output": raw_t4_tier2,
                }
            ]

            for sid, rows in (("T1_center", t1_rows), ("T2_collapsed", t2_rows), ("T4_forest", t4_rows)):
                (run_dir / sid / "steps.jsonl").write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8",
                )

            summary = {
                "run_id": "ab-airi-tiered-sample",
                "scenarios": {
                    "T1_center": {"goal": "进入宝可梦中心", "metrics": {"task_status": "achieved"}},
                    "T2_collapsed": {"goal": "回复", "metrics": {"task_status": "budget_exhausted"}},
                    "T4_forest": {"goal": "捡精灵球", "metrics": {"task_status": "budget_exhausted"}},
                },
            }
            (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")

            out_sft = root / "out_sft"
            manifest = pack_tiered_runs_to_sft(
                run_dirs=[run_dir],
                out_dir=out_sft,
                min_tier2_think_chars=120,
                upsample_tier2=3,
                val_ratio=0.15,
            )
            counts = manifest["counts"]
            self.assertEqual(counts["tier1_unique"], 1)
            self.assertEqual(counts["skipped_stalled_tier1"], 1)
            self.assertEqual(counts["tier2_unique"], 2)
            self.assertEqual(counts["skipped_zero_think_tier2"], 1)
            self.assertEqual(counts["tier2_val"], 1)
            self.assertEqual(counts["tier2_train_upsampled"], 3)

            all_rows = [
                json.loads(line)
                for fn in ("tiered_sft_train.jsonl", "tiered_sft_val.jsonl")
                for line in (out_sft / fn).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            t2_exported = [r for r in all_rows if r["sash_meta"]["tier"] == "tier2_escalated"]
            self.assertTrue(t2_exported)
            for row in t2_exported:
                for img_rel in row["images"]:
                    self.assertNotIn("\\", img_rel)
                    self.assertTrue((out_sft / img_rel).is_file())
                reply = row["messages"][-1]["content"]
                self.assertNotIn("I have thought about this long enough", reply)
                self.assertIn("<think>", reply)
                json_part = json.loads(reply.split("</think>\n", 1)[1])
                self.assertEqual(list(json_part.keys())[0], "spatial_diagnosis")
                self.assertTrue(json_part["spatial_diagnosis"])

    def test_train_flags_and_tier2_thinking_gate(self) -> None:
        args = build_parser().parse_args(
            [
                "--stage1-extra-datasets",
                "/tmp/a.jsonl,/tmp/b.jsonl",
                "--stage2-extra-datasets",
                "/tmp/tiered_train.jsonl",
                "--stage1-keep-think-ratio",
                "0.25",
                "--enable-stall-recovery",
            ]
        )
        self.assertEqual(args.stage1_keep_think_ratio, 0.25)
        self.assertTrue(args.enable_stall_recovery)

        cmd = build_qwen4_swift_stage_command(
            model_path=Path("/m"),
            train_jsonl=Path("/train.jsonl"),
            val_jsonl=None,
            output_dir=Path("/out"),
            lora_rank=32,
            lora_alpha=64,
            num_epochs=1.5,
            learning_rate=4e-5,
            max_length=6144,
            batch_size=1,
            grad_accum=16,
            save_steps=100,
            general_mix_dataset="/mix.jsonl",
            extra_datasets=["/tiered_train.jsonl"],
        )
        ds_idx = cmd.index("--dataset")
        self.assertEqual(cmd[ds_idx + 1 : ds_idx + 4], [str(Path("/train.jsonl")), "/mix.jsonl", "/tiered_train.jsonl"])

        # Direct scoring + pass/fail gate test
        good_reply = (
            f"<think>{'分析主角在蓝色门洞下方偏左一格的像素位置。' * 10}</think>\n"
            + '{"spatial_diagnosis":"偏左1格","scene":"overworld","action":"right","steps":1}'
        )
        collapsed_reply = '{"spatial_diagnosis":"none","scene":"overworld","action":"left","steps":1}'
        self.assertTrue(score_tier2_gate_prediction(good_reply)["has_think"])
        self.assertFalse(score_tier2_gate_prediction(collapsed_reply)["has_think"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "images" / "t.png"
            _write_tiny_png(img)
            tiered_val = root / "tiered_sft_val.jsonl"
            sample = {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "<image>Tier2 warning"},
                    {"role": "assistant", "content": good_reply, "loss": True},
                ],
                "images": ["images/t.png"],
                "sash_meta": {"stage": "tiered_sft", "tier": "tier2_escalated"},
            }
            tiered_val.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")

            pass_res = evaluate_tier2_thinking_gate(
                model_dir=root / "m",
                tiered_val_jsonl=tiered_val,
                image_root=root,
                label="v3",
                client=_StubClient([good_reply]),
            )
            self.assertTrue(pass_res["gate_passed"])
            self.assertEqual(pass_res["think_rate"], 1.0)
            self.assertGreaterEqual(pass_res["avg_think_chars"], 120.0)

            fail_res = evaluate_tier2_thinking_gate(
                model_dir=root / "m",
                tiered_val_jsonl=tiered_val,
                image_root=root,
                label="v2_collapsed",
                client=_StubClient([collapsed_reply]),
            )
            self.assertFalse(fail_res["gate_passed"])
            self.assertEqual(fail_res["think_rate"], 0.0)

            # End-to-end compare_models dry-run with Tier 2 gate rendering
            sash_dir = root / "sash"
            sash_dir.mkdir(parents=True, exist_ok=True)
            sash_img = sash_dir / "images" / "ep" / "f0.png"
            _write_tiny_png(sash_img)
            sash_row = {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "<image>next"},
                    {"role": "assistant", "content": "<think>short</think>\nACT key=UP", "loss": True},
                ],
                "images": ["images/ep/f0.png"],
                "sash_meta": {"stage": "stage2_sash", "genre": "pokemon", "game_id": "pokemon_firered"},
            }
            (sash_dir / "stage2_sash_val.jsonl").write_text(
                json.dumps(sash_row, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            report = compare_models(
                base_model_dir=root / "base",
                ft_model_dir=root / "ft",
                sash_dir=sash_dir,
                out_json=root / "eval.json",
                out_md=root / "eval.md",
                tiered_val_jsonl=tiered_val,
                tiered_image_root=root,
                dry_run=True,
            )
            self.assertTrue(report["tier2_gate"]["ft"]["gate_passed"])
            md = (root / "eval.md").read_text(encoding="utf-8")
            self.assertIn("Tier 2 Thinking Wake-Up Gate", md)

    def test_run_qwen4_v3_relay_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SERVICE_DIR / "colab" / "run_qwen4_v3_relay.py"),
                    "--drive-root",
                    str(root / "drive"),
                    "--v1-work-root",
                    str(root / "v1"),
                    "--v3-work-root",
                    str(root / "v3"),
                    "--local-base-dir",
                    str(root / "base"),
                    "--local-dflash2-dir",
                    str(root / "dflash2"),
                    "--basalt-kit-dir",
                    str(root / "basalt_kit"),
                    "--skip-annotate",
                    "--dry-run",
                ],
                cwd=str(SERVICE_DIR),
                capture_output=True,
                text=True,
                check=True,
            )
            summary_path = root / "v3" / "eval" / "qwen4_v3_relay_summary.json"
            self.assertTrue(summary_path.is_file(), proc.stdout)
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertTrue(payload["dry_run"])
            train_cmd = payload["stage3_v3_train"]["command"]
            self.assertIn("--enable-stall-recovery", train_cmd)
            self.assertIn("--stage1-keep-think-ratio", train_cmd)
            self.assertIn("--stage2-extra-datasets", train_cmd)
            eval_cmd = payload["stage4_v3_export_eval"]["eval"]["command"]
            self.assertIn("--tiered-val-jsonl", eval_cmd)
            export_cmd = payload["stage4_v3_export_eval"]["export"]["command"]
            self.assertIn("--fast-one-copy", export_cmd)
            self.assertIn("--ple-q", export_cmd)
            self.assertIn("iq4_nl", export_cmd)

    def test_fast_one_copy_basalt_export_and_inspect(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SERVICE_DIR / "colab" / "export_qwen4_to_basalt.py"),
                    "--drive-root",
                    str(root / "drive"),
                    "--work-root",
                    str(root / "work"),
                    "--merged-dir",
                    str(root / "merged"),
                    "--basalt-kit-dir",
                    str(root / "basalt_kit"),
                    "--out-basalt",
                    str(root / "work" / "airi_v3.basalt"),
                    "--fast-one-copy",
                    "--ple-q",
                    "iq4_nl",
                    "--expert-device",
                    "cuda",
                    "--workers",
                    "4",
                    "--dry-run",
                ],
                cwd=str(SERVICE_DIR),
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout[proc.stdout.index("{") :])
            self.assertTrue(payload["fast_one_copy"])
            self.assertEqual(payload["ple_q"], "iq4_nl")
            self.assertEqual(payload["expert_device"], "cuda")
            self.assertIsNone(payload["attach_dflash2_cmd"])
            self.assertIn("--ple-q", payload["convert_cmd"])
            self.assertIn("iq4_nl", payload["convert_cmd"])
            self.assertIn("--dense-i8", payload["convert_cmd"])
            self.assertIn("only", payload["convert_cmd"])
            self.assertIn("--expert-device", payload["convert_cmd"])
            self.assertIn("cuda", payload["convert_cmd"])
            self.assertIn("--head-i8", payload["splice_head_hc_cmd"])
            self.assertIn("--hc-fp8", payload["splice_head_hc_cmd"])
            self.assertIn("--drafter", payload["splice_head_hc_cmd"])
            self.assertIn("--one-copy", payload["one_copy_cmd"])
            self.assertIn("--splice", payload["one_copy_cmd"])

        basalt_dir = Path(r"G:\AI\llama-server\basalt-qwen4\basalt")
        if (basalt_dir / "tools" / "model_file.py").is_file():
            tools_dir = str(basalt_dir / "tools")
            if tools_dir not in sys.path:
                sys.path.insert(0, tools_dir)
            from model_file import ModelWriter  # type: ignore[import-untyped]

            def _write_pack(path: Path, sections: tuple[str, ...]) -> None:
                w = ModelWriter(str(path))
                for sec in sections:
                    w.add_bytes(sec, f"payload-{sec}".encode("utf-8"))
                w.add_bytes(
                    "meta",
                    json.dumps(
                        {
                            "format": "basalt",
                            "version": 2,
                            "name": "FastAIRI",
                            "tensors": {"per_layer_token_embd.weight": {"type": "IQ4_NL"}},
                        }
                    ).encode("utf-8"),
                )
                w.close()

            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                good_pack = root / "fast.basalt"
                _write_pack(
                    good_pack,
                    (
                        "experts",
                        "experts.layout",
                        "dense",
                        "dense.index",
                        "gguf",
                        "dense_i8",
                        "head_i8",
                        "hc_fp8",
                        "mtp/dense",
                        "mtp/experts",
                        "vision/mmproj",
                        "dflash2",
                    ),
                )
                info = inspect_basalt_pack(
                    basalt_kit_dir=basalt_dir,
                    basalt_path=good_pack,
                    require_dflash2=True,
                    require_vision=True,
                    require_fast_one_copy=True,
                    compute_sha256=False,
                )
                self.assertTrue(info["has_dense_i8"])
                self.assertTrue(info["has_head_i8"])
                self.assertTrue(info["has_hc_fp8"])
                self.assertEqual(info["ple_quant"], "IQ4_NL")

                bad_hc8 = root / "bad_hc8.basalt"
                _write_pack(
                    bad_hc8,
                    (
                        "experts",
                        "experts.layout",
                        "dense",
                        "dense.index",
                        "gguf",
                        "dense_i8",
                        "head_i8",
                        "hc_fp8",
                        "hc8",
                        "mtp/dense",
                        "mtp/experts",
                        "vision/mmproj",
                        "dflash2",
                    ),
                )
                with self.assertRaises(ValueError):
                    inspect_basalt_pack(
                        basalt_kit_dir=basalt_dir,
                        basalt_path=bad_hc8,
                        require_dflash2=True,
                        require_vision=True,
                        require_fast_one_copy=True,
                        compute_sha256=False,
                    )

                bad_missing_i8 = root / "bad_missing_i8.basalt"
                _write_pack(
                    bad_missing_i8,
                    (
                        "experts",
                        "experts.layout",
                        "dense",
                        "dense.index",
                        "gguf",
                        "head_i8",
                        "hc_fp8",
                        "mtp/dense",
                        "mtp/experts",
                        "vision/mmproj",
                        "dflash2",
                    ),
                )
                with self.assertRaises(ValueError):
                    inspect_basalt_pack(
                        basalt_kit_dir=basalt_dir,
                        basalt_path=bad_missing_i8,
                        require_dflash2=True,
                        require_vision=True,
                        require_fast_one_copy=True,
                        compute_sha256=False,
                    )


if __name__ == "__main__":
    unittest.main()
