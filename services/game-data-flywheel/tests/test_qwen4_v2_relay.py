import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from colab.annotate_with_local_vlm import clean_decoded_qwen4_reply  # noqa: E402
from colab.eval_qwen4_sash import (  # noqa: E402
    aggregate_eval_metrics,
    compare_models,
    extract_think_and_action,
    render_comparison_markdown,
    sash_sample_to_eval_prompt,
    score_prediction,
    select_stratified_val_samples,
)
from colab.prepare_general_mix import (  # noqa: E402
    normalize_hf_multimodal_row,
    prepare_general_mix,
)
from colab.run_qwen4_v2_relay import _stage0_verify_and_free_v1_basalt  # noqa: E402
from colab.train_qwen4_lora import run_qwen4_training_pipeline  # noqa: E402


def _write_synthetic_sash_dir(sash_dir: Path) -> None:
    sash_dir.mkdir(parents=True, exist_ok=True)
    for rel in ("images/ep1/f0.jpg", "images/ep1/f1.jpg", "images/ep2/f0.jpg", "images/ep2/f1.jpg"):
        img_path = sash_dir / rel
        img_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (48, 32), color=(40, 120, 180)).save(img_path, format="JPEG")

    s1_rows = [
        {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "<image>请输出下一步动作。"},
                {"role": "assistant", "content": "ACT key=Z", "loss": True},
            ],
            "images": ["images/ep1/f0.jpg"],
            "sash_meta": {"stage": "stage1_instant", "genre": "pokemon", "game_id": "leafgreen", "episode_id": "ep1"},
        },
        {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "<image>请输出下一步动作。"},
                {"role": "assistant", "content": "ACT click=300,400", "loss": True},
            ],
            "images": ["images/ep2/f0.jpg"],
            "sash_meta": {"stage": "stage1_instant", "genre": "avg", "game_id": "volcano", "episode_id": "ep2"},
        },
    ]
    s2_rows = [
        {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "<image>[历史关键局面] 请决策并输出动作。"},
                {"role": "assistant", "content": "<think>打开菜单。</think>\nACT key=ENTER", "loss": False},
                {"role": "user", "content": "<image>请结合当前局面与历史记忆输出动作。"},
                {"role": "assistant", "content": "<think>确认对话选项。</think>\nACT click=500,600", "loss": True},
            ],
            "images": ["images/ep1/f0.jpg", "images/ep2/f1.jpg"],
            "sash_meta": {"stage": "stage2_sash", "genre": "rpg", "game_id": "octopath", "episode_id": "ep2"},
        },
    ]
    (sash_dir / "stage1_instant_val.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in s1_rows) + "\n",
        encoding="utf-8",
    )
    (sash_dir / "stage2_sash_val.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in s2_rows) + "\n",
        encoding="utf-8",
    )


class Qwen4V2RelayTests(unittest.TestCase):
    def test_eval_parsing_scoring_stratified_selection_and_dry_run_compare(self) -> None:
        parsed_think = extract_think_and_action("<think>选择按钮。</think>\nACT click=120,340")
        self.assertTrue(parsed_think["has_think"])
        self.assertTrue(parsed_think["dsl_valid"])
        self.assertEqual(parsed_think["kind"], "click")
        self.assertEqual(parsed_think["primary_point"], (120, 340))
        self.assertFalse(parsed_think["repetition_flagged"])

        parsed_tight = extract_think_and_action("<think>思考。</think>ACT click=922,466")
        self.assertTrue(parsed_tight["has_think"])
        self.assertTrue(parsed_tight["dsl_valid"])
        self.assertEqual(parsed_tight["kind"], "click")
        self.assertEqual(parsed_tight["primary_point"], (922, 466))

        parsed_empty_think = extract_think_and_action("<think></think>ACT key=Z")
        self.assertFalse(parsed_empty_think["has_think"])
        self.assertEqual(parsed_empty_think["think_chars"], 0)
        self.assertTrue(parsed_empty_think["dsl_valid"])
        self.assertEqual(parsed_empty_think["canonical"], "ACT key=Z")

        self.assertEqual(
            clean_decoded_qwen4_reply("思考。</think>ACT click=922,466<|im_end|>", prepend_open_think=True),
            "<think>思考。</think>ACT click=922,466",
        )
        self.assertEqual(
            clean_decoded_qwen4_reply("</think>ACT key=Z<|im_end|>", prepend_open_think=True),
            "<think></think>ACT key=Z",
        )

        parsed_unclosed = extract_think_and_action("<think>still thinking forever")
        self.assertTrue(parsed_unclosed["has_think"])
        self.assertFalse(parsed_unclosed["dsl_valid"])

        parsed_rep = extract_think_and_action(("Repeat-loop-segment-24ch " * 5) + "\nACT key=Z")
        self.assertTrue(parsed_rep["repetition_flagged"])

        sc_click = score_prediction("ACT click=100,300", "ACT click=130,340")
        self.assertTrue(sc_click["dsl_valid"])
        self.assertTrue(sc_click["kind_match"])
        self.assertFalse(sc_click["exact_match"])
        self.assertAlmostEqual(sc_click["click_l2"], 50.0)
        self.assertTrue(sc_click["click_within_100"])

        sc_key = score_prediction("ACT key=Z", "<think>press</think>\nACT hold=Z 200")
        self.assertTrue(sc_key["key_match"])
        self.assertFalse(sc_key["kind_match"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sash_dir = root / "sash"
            _write_synthetic_sash_dir(sash_dir)

            samples = select_stratified_val_samples(sash_dir, max_per_stage=2, seed=42)
            self.assertEqual(len(samples), 3)
            hf_msgs, images, gold = sash_sample_to_eval_prompt(samples[-1], sash_dir)
            self.assertEqual(len(images), 2)
            self.assertIn("<think>确认对话选项。</think>", gold)
            self.assertEqual(hf_msgs[2]["role"], "assistant")
            self.assertEqual(hf_msgs[2]["reasoning_content"], "打开菜单。")
            self.assertEqual(hf_msgs[2]["content"], "ACT key=ENTER")
            self.assertEqual(hf_msgs[-1]["role"], "user")

            out_json = root / "eval" / "compare.json"
            out_md = root / "eval" / "compare.md"
            base_cache = root / "eval" / "base_cached.json"
            report = compare_models(
                base_model_dir=root / "base",
                ft_model_dir=root / "ft",
                sash_dir=sash_dir,
                out_json=out_json,
                out_md=out_md,
                save_base_json=base_cache,
                max_per_stage=2,
                dry_run=True,
            )
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())
            self.assertTrue(base_cache.is_file())
            self.assertEqual(report["ft"]["metrics"]["overall"]["exact_action_acc"], 1.0)
            self.assertIn("Qwen4 SASH Offline Eval", render_comparison_markdown(report))

            reused = compare_models(
                base_model_dir=None,
                ft_model_dir=root / "ft2",
                sash_dir=sash_dir,
                out_json=root / "eval" / "compare2.json",
                out_md=root / "eval" / "compare2.md",
                reuse_base_json=base_cache,
                max_per_stage=2,
                dry_run=True,
            )
            self.assertEqual(reused["base"]["metrics"]["overall"]["count"], 3)
            agg = aggregate_eval_metrics(reused["ft"]["records"])
            self.assertIn("stage2_sash", agg["by_stage"])

    def test_prepare_general_mix_resilience_and_sash_schema(self) -> None:
        img = Image.new("RGB", (32, 32), color=(10, 20, 30))
        norm1 = normalize_hf_multimodal_row(
            {"images": [img], "texts": [{"user": "<image>\nWhat year?", "assistant": "2025"}]},
            "cauldron/docvqa",
        )
        self.assertIsNotNone(norm1)
        assert norm1 is not None
        self.assertEqual(norm1[1], "What year?")
        self.assertEqual(norm1[2], "2025")

        norm2 = normalize_hf_multimodal_row(
            {"image": img, "query": "Bar height?", "label": ["42"]},
            "ChartQA/default",
        )
        self.assertIsNotNone(norm2)
        assert norm2 is not None
        self.assertEqual(norm2[2], "42")

        def _flaky_fetcher(repo_id: str, cfg_name: str, split: str, limit: int):
            del split
            if cfg_name in ("broken1", "broken2"):
                raise RuntimeError("503 Service Unavailable")
            out = []
            for i in range(limit):
                tile = Image.new("RGB", (1400, 700), color=(50 + i % 100, 80, 120))
                out.append(
                    {
                        "images": [tile],
                        "texts": [{"user": f"Prompt {cfg_name} {i}", "assistant": f"Ans {i}"}],
                    }
                )
            return out

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "sash_export"
            manifest = prepare_general_mix(
                out_dir=out_dir,
                stage1_count=6,
                stage2_count=12,
                sources=(
                    ("HuggingFaceM4/the_cauldron", "broken1", "train"),
                    ("HuggingFaceM4/the_cauldron", "docvqa", "train"),
                    ("HuggingFaceM4/the_cauldron", "broken2", "train"),
                    ("HuggingFaceM4/the_cauldron", "ocrvqa", "train"),
                ),
                row_fetcher=_flaky_fetcher,
            )
            self.assertEqual(manifest["stage1_count"], 6)
            self.assertEqual(manifest["stage2_count"], 12)
            self.assertEqual(len(manifest["errors"]), 2)
            rows_s2 = [
                json.loads(line)
                for line in (out_dir / "general_mix_stage2.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows_s2), 12)
            first = rows_s2[0]
            self.assertTrue(first["messages"][0]["content"].startswith("<image>"))
            self.assertTrue(first["messages"][1]["loss"])
            self.assertTrue((out_dir / first["images"][0]).is_file())
            with Image.open(out_dir / first["images"][0]) as saved_img:
                self.assertLessEqual(max(saved_img.size), 1280)

    def test_train_qwen4_lora_isolated_subdir_and_stage2_general_mix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            args = SimpleNamespace(
                drive_root=str(root / "drive"),
                work_root=str(root / "v2_work"),
                base_model="Qwen/Qwen4-35B-A3B-FP8",
                local_base_dir=str(root / "base"),
                tar_dirs=None,
                sash_dir=str(root / "sash"),
                sash_tar=None,
                val_ratio=0.10,
                no_balance=False,
                lora_rank=32,
                lora_alpha=64,
                stage1_epochs=2.0,
                stage2_epochs=2.0,
                stage1_lr=1e-4,
                stage2_lr=5e-5,
                max_length=6144,
                per_device_batch_size=1,
                grad_accum=16,
                save_steps=100,
                experts_impl="auto",
                general_mix_dataset=str(root / "s1_mix.jsonl"),
                stage2_general_mix_dataset=str(root / "s2_mix.jsonl"),
                drive_checkpoint_subdir="qwen4_sash_v2",
                resume_from_drive=False,
                cache_base_to_drive=False,
                skip_merge=False,
                dry_run=True,
            )
            plan = run_qwen4_training_pipeline(args)
            s1_cmd = plan["commands"]["stage1_sft"]
            s2_cmd = plan["commands"]["stage2_sft"]
            self.assertIn(str(root / "s1_mix.jsonl"), s1_cmd)
            self.assertNotIn(str(root / "s2_mix.jsonl"), s1_cmd)
            self.assertIn(str(root / "s2_mix.jsonl"), s2_cmd)
            self.assertNotIn(str(root / "s1_mix.jsonl"), s2_cmd)

    def test_annotate_max_minutes_parser_and_v2_relay_dry_run_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            drive = root / "drive"
            v1_work = root / "v1_work"
            v2_work = root / "v2_work"
            _write_synthetic_sash_dir(v1_work / "sash_export")

            v1_drive_basalt = drive / "exports" / "basalt" / "Qwen4-35B-A3B-AIRI-NVFP4.basalt"
            v1_drive_basalt.parent.mkdir(parents=True, exist_ok=True)
            v1_drive_basalt.write_bytes(b"basalt-v1-payload")
            v1_local_basalt = v1_work / "Qwen4-35B-A3B-AIRI-NVFP4.basalt"
            v1_local_basalt.parent.mkdir(parents=True, exist_ok=True)
            v1_local_basalt.write_bytes(b"basalt-v1-payload")

            proc_ann = subprocess.run(
                [
                    sys.executable,
                    str(SERVICE_DIR / "colab" / "annotate_with_local_vlm.py"),
                    "--drive-root",
                    str(drive),
                    "--work-root",
                    str(root / "ann"),
                    "--max-minutes",
                    "15",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            ann_out = json.loads(proc_ann.stdout)
            self.assertTrue(ann_out["dry_run"])

            proc_relay = subprocess.run(
                [
                    sys.executable,
                    str(SERVICE_DIR / "colab" / "run_qwen4_v2_relay.py"),
                    "--drive-root",
                    str(drive),
                    "--v1-work-root",
                    str(v1_work),
                    "--v2-work-root",
                    str(v2_work),
                    "--harvest-games",
                    "volcano_princess",
                    "--general-stage1-count",
                    "4",
                    "--general-stage2-count",
                    "8",
                    "--eval-per-stage",
                    "2",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("stage6_v2_export_eval", proc_relay.stdout)
            summary_file = v2_work / "eval" / "qwen4_v2_relay_summary.json"
            self.assertTrue(summary_file.is_file())
            relay_summary = json.loads(summary_file.read_text(encoding="utf-8"))
            self.assertTrue(relay_summary["dry_run"])
            self.assertEqual(relay_summary["stage5_v2_train"]["drive_checkpoint_subdir"], "qwen4_sash_v2")
            self.assertTrue(relay_summary["stage5_v2_train"]["stage1_mix"].endswith("general_mix_stage1.jsonl"))
            self.assertTrue(relay_summary["stage5_v2_train"]["stage2_mix"].endswith("general_mix_stage2.jsonl"))
            self.assertIn("Qwen4-35B-A3B-AIRI-V2-NVFP4.basalt", relay_summary["stage6_v2_export_eval"]["export"]["out_basalt"])
            self.assertTrue((v2_work / "eval" / "qwen4_v1_base_vs_ft.md").is_file())
            self.assertTrue((v2_work / "eval" / "qwen4_v2_base_vs_ft.md").is_file())
            self.assertTrue(v1_local_basalt.is_file())

            # Verify live-mode Stage 0 removes local V1 copy only when Drive copy matches/verified.
            s0 = _stage0_verify_and_free_v1_basalt(drive_root=drive, v1_work_root=v1_work, dry_run=False)
            self.assertTrue(s0["local_removed"])
            self.assertFalse(v1_local_basalt.exists())
            self.assertTrue(v1_drive_basalt.is_file())


if __name__ == "__main__":
    unittest.main()
