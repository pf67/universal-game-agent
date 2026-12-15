import json
import re
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.annotator.teacher_client import create_teacher_client  # noqa: E402
from flywheel.annotator.worker import run_annotation_worker  # noqa: E402
from flywheel.cli import main as cli_main  # noqa: E402
from flywheel.config import FlywheelConfig  # noqa: E402
from flywheel.db import FlywheelDB  # noqa: E402
from flywheel.exporter.archive_sync import (  # noqa: E402
    backup_sqlite_db,
    pack_episodes_to_tars,
    unpack_episode_tars,
)


def _save_noisy_jpg(path: Path, seed: int, size: tuple[int, int] = (900, 600)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr).save(path, format="JPEG", quality=95)


class ArchiveSyncTests(unittest.TestCase):
    def _seed_rich_episodes(self, cfg: FlywheelConfig, db: FlywheelDB, count: int = 3, large: bool = False) -> None:
        cfg.ensure_dirs()
        frame_size = (1200, 900) if large else (320, 180)
        for ep_idx in range(count):
            genre = ("pokemon", "rpg", "card")[ep_idx % 3]
            game_id = f"test_{genre}"
            ep_id = f"ep_rich_{ep_idx:02d}"
            raw_dir = cfg.raw_episodes_dir / genre / game_id / ep_id
            events = []
            for seq in range(4):
                fb = f"frames/ev_{seq:04d}_before.jpg"
                fa = f"frames/ev_{seq:04d}_after.jpg"
                _save_noisy_jpg(raw_dir / fb, seed=ep_idx * 100 + seq * 2 + 1, size=frame_size)
                _save_noisy_jpg(raw_dir / fa, seed=ep_idx * 100 + seq * 2 + 2, size=frame_size)
                events.append(
                    {
                        "seq": seq,
                        "ts_ms": seq * 500,
                        "frame_before": fb,
                        "frame_after": fa,
                        "action_dsl": "ACT key=Z" if genre == "pokemon" else f"ACT click={320 + seq * 40},600",
                        "screen_diff": 0.10 if seq == 0 else 0.03,
                        "step_mode": "instant",
                        "tags": [genre, "test"],
                    }
                )
            db.upsert_episode_with_events(
                episode_id=ep_id,
                source="human_rec",
                genre=genre,
                game_id=game_id,
                raw_dir=str(raw_dir),
                source_ref=f"test:{ep_id}",
                meta={"goal": f"Beat {game_id}", "system_prompt_hint": "Play cleanly"},
                events=events,
            )

        # Annotate first two episodes cleanly; leave last episode raw to verify mixed status handling.
        teacher = create_teacher_client(provider="dry-run", cfg=cfg)
        run_annotation_worker(
            cfg=cfg,
            db=db,
            teacher=teacher,
            once=True,
            limit=2,
            ignore_idle_guard=True,
        )
        # Mark a custom human review on ep_rich_00 seq 0 to test full metadata roundtrip.
        db.sync_human_review("ep_rich_00", 0, "pass", "verified human review marker")

    def test_pack_unpack_roundtrip_splits_shards_and_preserves_state(self) -> None:
        with tempfile.TemporaryDirectory() as src_tmp, tempfile.TemporaryDirectory() as dst_tmp:
            src_cfg = FlywheelConfig(data_root=Path(src_tmp) / "src")
            src_db = FlywheelDB(src_cfg.db_path)
            self._seed_rich_episodes(src_cfg, src_db, count=3, large=True)

            tar_dir = Path(src_tmp) / "tars"
            pack_res = pack_episodes_to_tars(
                db=src_db,
                cfg=src_cfg,
                out_dir=tar_dir,
                prefix="multi",
                max_shard_mb=1,
            )
            self.assertEqual(pack_res["episodes_packed"], 3)
            self.assertEqual(pack_res["missing_frames"], 0)
            self.assertGreaterEqual(len(pack_res["tar_files"]), 2)

            # Verify TAR member paths use POSIX forward slashes and zero traversal.
            for tpath in pack_res["tar_files"]:
                with tarfile.open(tpath, "r") as tf:
                    names = tf.getnames()
                    self.assertTrue(all("\\" not in name for name in names))
                    self.assertTrue(any(name.endswith("/manifest.json") for name in names))

            # Incremental pack should skip unchanged episodes.
            inc_res = pack_episodes_to_tars(
                db=src_db,
                cfg=src_cfg,
                out_dir=tar_dir,
                prefix="multi",
                max_shard_mb=1,
            )
            self.assertEqual(inc_res["episodes_packed"], 0)
            self.assertEqual(inc_res["episodes_skipped"], 3)

            # Unpack into brand-new destination DB/root.
            dst_cfg = FlywheelConfig(data_root=Path(dst_tmp) / "dst")
            dst_db = FlywheelDB(dst_cfg.db_path)
            unpack_res = unpack_episode_tars(
                tar_paths=[tar_dir],
                db=dst_db,
                cfg=dst_cfg,
            )
            self.assertEqual(unpack_res["episodes_restored"], 3)
            self.assertEqual(unpack_res["events_restored"], 12)
            self.assertEqual(unpack_res["missing_frames"], 0)

            dst_ep0 = dst_db.get_episode("ep_rich_00")
            self.assertIsNotNone(dst_ep0)
            assert dst_ep0 is not None
            self.assertEqual(dst_ep0["status"], "verified")
            dst_evs0 = dst_db.get_episode_events("ep_rich_00")
            self.assertEqual(dst_evs0[0]["human_review_status"], "pass")
            self.assertEqual(dst_evs0[0]["step_mode"], "think")
            self.assertTrue(bool(dst_evs0[0]["thought_text"]))
            self.assertEqual(dst_db.get_episode("ep_rich_02")["status"], "raw")  # type: ignore[index]

            # Idempotent re-unpack skips existing records.
            unpack_again = unpack_episode_tars(tar_paths=[tar_dir], db=dst_db, cfg=dst_cfg)
            self.assertEqual(unpack_again["episodes_restored"], 0)
            self.assertEqual(unpack_again["episodes_skipped"], 3)

            # Overwrite restores cleanly.
            unpack_ow = unpack_episode_tars(
                tar_paths=[tar_dir], db=dst_db, cfg=dst_cfg, overwrite_existing=True
            )
            self.assertEqual(unpack_ow["episodes_restored"], 3)

    def test_backup_sqlite_db_creates_wal_free_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = FlywheelConfig(data_root=root / "work")
            db = FlywheelDB(cfg.db_path)
            self._seed_rich_episodes(cfg, db, count=2, large=False)

            snap = root / "drive_db" / "snapshot.db"
            res = backup_sqlite_db(cfg.db_path, snap)
            self.assertTrue(snap.is_file())
            self.assertGreater(res["bytes"], 0)
            self.assertFalse(Path(f"{snap}-wal").exists())

            with closing(sqlite3.connect(snap)) as conn:
                ep_count = conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
                ev_count = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            self.assertEqual(ep_count, 2)
            self.assertEqual(ev_count, 8)

    def test_cli_archive_and_export_sash_tar_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "data"
            cfg = FlywheelConfig(data_root=data_root)
            db = FlywheelDB(cfg.db_path)
            self._seed_rich_episodes(cfg, db, count=2, large=False)

            sash_dir = root / "sash_out"
            sash_tar = root / "sash_bundle.tar"
            tar_dir = root / "ep_tars"
            snap_db = root / "snap.db"

            self.assertEqual(
                cli_main(
                    [
                        "--data-root",
                        str(data_root),
                        "export-sash",
                        "--out",
                        str(sash_dir),
                        "--tar-out",
                        str(sash_tar),
                    ]
                ),
                0,
            )
            self.assertTrue(sash_tar.is_file())
            with tarfile.open(sash_tar, "r") as tf:
                names = set(tf.getnames())
            self.assertIn("manifest.json", names)
            self.assertIn("stage1_instant_train.jsonl", names)
            self.assertIn("stage2_sash_train.jsonl", names)

            self.assertEqual(
                cli_main(
                    [
                        "--data-root",
                        str(data_root),
                        "pack-episodes",
                        "--out",
                        str(tar_dir),
                        "--prefix",
                        "cli_pack",
                    ]
                ),
                0,
            )
            self.assertTrue((tar_dir / "cli_pack_000.tar").is_file())
            self.assertEqual(
                cli_main(["--data-root", str(data_root), "backup-db", "--out", str(snap_db)]),
                0,
            )
            self.assertTrue(snap_db.is_file())

    def test_colab_notebooks_valid_json_and_secret_free(self) -> None:
        nb_paths = [
            SERVICE_DIR / "colab" / "01_colab_cpu_harvest_to_drive.ipynb",
            SERVICE_DIR / "colab" / "02_colab_gpu_qlora_and_ninfer.ipynb",
        ]
        for nb_path in nb_paths:
            self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
            raw_text = nb_path.read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"\bhf_[A-Za-z0-9]{12,}", raw_text))
            self.assertIsNone(re.search(r"\bsk-[A-Za-z0-9]{12,}", raw_text))
            nb = json.loads(raw_text)
            self.assertEqual(nb.get("nbformat"), 4)
            self.assertGreaterEqual(len(nb.get("cells", [])), 4)

        gpu_nb_text = (SERVICE_DIR / "colab" / "02_colab_gpu_qlora_and_ninfer.ipynb").read_text(
            encoding="utf-8"
        )
        self.assertIn("Qwen/Qwen4-35B-A3B-FP8", gpu_nb_text)
        self.assertIn("/content/vllm_venv/bin/python", gpu_nb_text)
        self.assertIn("--cleanup-teacher-model", gpu_nb_text)
        self.assertIn("REANNOTATE_EXISTING", gpu_nb_text)
        self.assertIn("Qwen/Qwen3.8-27B", gpu_nb_text)
        self.assertIn("subprocess.Popen", gpu_nb_text)
        self.assertIn("subprocess.STDOUT", gpu_nb_text)

    def test_quantize_recipe_matches_ninfer_contract(self) -> None:
        from colab.quantize_to_ninfer import (
            build_ninfer_quantization_recipe,
            validate_quantized_config_dict,
        )

        proc = subprocess.run(
            [sys.executable, str(SERVICE_DIR / "colab" / "quantize_to_ninfer.py"), "--print-recipe"],
            capture_output=True,
            text=True,
            check=True,
        )
        recipe = json.loads(proc.stdout)
        validate_quantized_config_dict(recipe)
        self.assertEqual(list(recipe["config_groups"].keys()), ["group_0", "group_1"])
        self.assertEqual(recipe["config_groups"]["group_0"]["format"], "float-quantized")
        self.assertEqual(recipe["config_groups"]["group_1"]["format"], "nvfp4-pack-quantized")

        bad_order = build_ninfer_quantization_recipe()
        bad_order["config_groups"] = {
            "group_1": bad_order["config_groups"]["group_1"],
            "group_0": bad_order["config_groups"]["group_0"],
        }
        with self.assertRaises(ValueError):
            validate_quantized_config_dict(bad_order)

    def test_train_qwen38_qlora_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_cfg = FlywheelConfig(data_root=root / "src")
            src_db = FlywheelDB(src_cfg.db_path)
            self._seed_rich_episodes(src_cfg, src_db, count=2, large=False)

            drive_root = root / "drive" / "airi_flywheel_30tb"
            pack_episodes_to_tars(
                db=src_db,
                cfg=src_cfg,
                out_dir=drive_root / "bundles" / "local",
                prefix="local_episodes",
            )

            work_root = root / "train_work"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SERVICE_DIR / "colab" / "train_qwen38_qlora.py"),
                    "--drive-root",
                    str(drive_root),
                    "--work-root",
                    str(work_root),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("CMD: swift sft", proc.stdout)
            plan = json.loads((work_root / "train_plan.json").read_text(encoding="utf-8"))
            self.assertTrue(plan["dry_run"])
            self.assertEqual(plan["unpack"]["episodes_restored"], 2)
            self.assertIn("--quant_method", plan["commands"]["stage1_sft"])
            self.assertIn("--quant_bits", plan["commands"]["stage1_sft"])
            self.assertNotIn("--bits", plan["commands"]["stage1_sft"])
            self.assertIn("--tuner_type", plan["commands"]["stage1_sft"])
            self.assertIn("--merge_lora", plan["commands"]["merge_lora"])
            self.assertIn("--model", plan["commands"]["merge_lora"])
            self.assertIn("--torch_dtype", plan["commands"]["merge_lora"])
            self.assertIn("bfloat16", plan["commands"]["merge_lora"])

    def test_build_swift_commands_adapt_between_swift3_and_swift4_flags(self) -> None:
        from colab.train_qwen38_qlora import build_swift_merge_command, build_swift_stage_command

        swift4_sft_flags = {"--tuner_type", "--quant_bits", "--dtype", "--use_liger"}
        cmd4 = build_swift_stage_command(
            model_path=Path("/models/Qwen3.8-27B"),
            train_jsonl=Path("/data/train.jsonl"),
            val_jsonl=None,
            output_dir=Path("/out"),
            lora_rank=64,
            lora_alpha=128,
            quant_bits=4,
            num_epochs=2.0,
            learning_rate=1e-4,
            max_length=8192,
            batch_size=1,
            grad_accum=16,
            save_steps=100,
            use_liger_kernel=True,
            supported_flags=swift4_sft_flags,
        )
        self.assertIn("--tuner_type", cmd4)
        self.assertNotIn("--train_type", cmd4)
        self.assertIn("--quant_bits", cmd4)
        self.assertNotIn("--bits", cmd4)
        self.assertIn("--dtype", cmd4)
        self.assertNotIn("--torch_dtype", cmd4)
        self.assertIn("--use_liger", cmd4)

        swift3_sft_flags = {"--train_type", "--quant_bits", "--torch_dtype", "--use_liger_kernel"}
        cmd3 = build_swift_stage_command(
            model_path=Path("/models/Qwen3.8-27B"),
            train_jsonl=Path("/data/train.jsonl"),
            val_jsonl=None,
            output_dir=Path("/out"),
            lora_rank=64,
            lora_alpha=128,
            quant_bits=4,
            num_epochs=2.0,
            learning_rate=1e-4,
            max_length=8192,
            batch_size=1,
            grad_accum=16,
            save_steps=100,
            use_liger_kernel=True,
            supported_flags=swift3_sft_flags,
        )
        self.assertIn("--train_type", cmd3)
        self.assertIn("--quant_bits", cmd3)
        self.assertIn("--torch_dtype", cmd3)
        self.assertIn("--use_liger_kernel", cmd3)

        merge4 = build_swift_merge_command(
            model_path=Path("/models/Qwen3.8-27B"),
            adapters_dir=Path("/ckpt"),
            merged_out_dir=Path("/merged"),
            supported_flags={"--dtype", "--merge_lora"},
        )
        self.assertIn("--dtype", merge4)
        self.assertNotIn("--safe_serialization", merge4)

    def test_preserve_mtp_weights_from_base(self) -> None:
        from colab.train_qwen38_qlora import preserve_mtp_weights_from_base

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "base_bf16"
            merged_dir = root / "merged_bf16"
            base_dir.mkdir(parents=True)
            merged_dir.mkdir(parents=True)

            (base_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_5",
                        "text_config": {"vocab_size": 248320, "mtp_num_hidden_layers": 1},
                    }
                ),
                encoding="utf-8",
            )
            (merged_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_5",
                        "quantization_config": {"bits": 4},
                        "text_config": {"vocab_size": 248320},
                    }
                ),
                encoding="utf-8",
            )
            (base_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

            try:
                from safetensors.numpy import load_file as np_load_file  # type: ignore[import-untyped]
                from safetensors.numpy import save_file as np_save_file  # type: ignore[import-untyped]

                has_st = True
            except Exception:
                has_st = False

            if has_st:
                np_save_file(
                    {
                        "model.language_model.norm.weight": np.ones((4,), dtype=np.float32),
                        "mtp.fc.weight": np.full((4, 8), 2.0, dtype=np.float32),
                    },
                    str(base_dir / "model-00001-of-00001.safetensors"),
                )
                np_save_file(
                    {"model.language_model.norm.weight": np.ones((4,), dtype=np.float32)},
                    str(merged_dir / "model-00001-of-00001.safetensors"),
                )
                (base_dir / "model.safetensors.index.json").write_text(
                    json.dumps(
                        {
                            "weight_map": {
                                "model.language_model.norm.weight": "model-00001-of-00001.safetensors",
                                "mtp.fc.weight": "model-00001-of-00001.safetensors",
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                (merged_dir / "model.safetensors.index.json").write_text(
                    json.dumps(
                        {
                            "weight_map": {
                                "model.language_model.norm.weight": "model-00001-of-00001.safetensors",
                            }
                        }
                    ),
                    encoding="utf-8",
                )

            res = preserve_mtp_weights_from_base(base_dir, merged_dir)
            self.assertTrue(res["config_updated"])
            self.assertIn("tokenizer.json", res["copied_resources"])
            merged_cfg = json.loads((merged_dir / "config.json").read_text(encoding="utf-8"))
            self.assertNotIn("quantization_config", merged_cfg)
            self.assertEqual(merged_cfg["text_config"]["mtp_num_hidden_layers"], 1)
            self.assertTrue((merged_dir / "tokenizer.json").is_file())

            if has_st:
                self.assertTrue(res["checked"])
                self.assertEqual(res["transplanted_mtp_tensors"], 1)
                mtp_shard = merged_dir / "model-mtp-preserved.safetensors"
                self.assertTrue(mtp_shard.is_file())
                loaded = np_load_file(str(mtp_shard))
                self.assertIn("mtp.fc.weight", loaded)
                merged_idx = json.loads(
                    (merged_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
                )
                self.assertEqual(
                    merged_idx["weight_map"]["mtp.fc.weight"],
                    "model-mtp-preserved.safetensors",
                )

    def test_openai_messages_to_hf_multimodal_decodes_images(self) -> None:
        from colab.annotate_with_local_vlm import openai_messages_to_hf_multimodal
        from flywheel.annotator.teacher_client import encode_image_data_url

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "frame.jpg"
            _save_noisy_jpg(img_path, seed=7, size=(64, 48))
            data_url = encode_image_data_url(img_path)
            messages = [
                {"role": "system", "content": "System prompt"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Analyze before/after"},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ]
            hf_msgs, images = openai_messages_to_hf_multimodal(messages)
            self.assertEqual(hf_msgs[0], {"role": "system", "content": "System prompt"})
            self.assertEqual(
                hf_msgs[1]["content"],
                [{"type": "text", "text": "Analyze before/after"}, {"type": "image"}],
            )
            self.assertEqual(len(images), 1)
            self.assertEqual(images[0].mode, "RGB")
            self.assertEqual(images[0].size, (64, 48))

    def test_annotate_with_local_vlm_dry_run_persists_and_supersedes(self) -> None:
        from colab.train_qwen38_qlora import discover_drive_tars

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_cfg = FlywheelConfig(data_root=root / "src")
            src_db = FlywheelDB(src_cfg.db_path)
            self._seed_rich_episodes(src_cfg, src_db, count=3, large=False)

            drive_root = root / "drive" / "airi_flywheel_30tb"
            pack_episodes_to_tars(
                db=src_db,
                cfg=src_cfg,
                out_dir=drive_root / "bundles" / "local",
                prefix="local_episodes",
            )

            work_root = root / "train_work"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SERVICE_DIR / "colab" / "annotate_with_local_vlm.py"),
                    "--drive-root",
                    str(drive_root),
                    "--work-root",
                    str(work_root),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            summary = json.loads(proc.stdout)
            self.assertFalse(summary.get("skipped", False))
            self.assertEqual(summary["pending_before"], 1)
            ann_tar = drive_root / "bundles" / "annotated" / "annotated_episodes_000.tar"
            ann_snap = drive_root / "db" / "annotated_flywheel_snapshot.db"
            self.assertTrue(ann_tar.is_file())
            self.assertTrue(ann_snap.is_file())

            tars = discover_drive_tars(drive_root)
            self.assertEqual(tars[-1].resolve(), ann_tar.resolve())

            fresh_cfg = FlywheelConfig(data_root=root / "fresh")
            fresh_db = FlywheelDB(fresh_cfg.db_path)
            unpack_episode_tars(tar_paths=tars, db=fresh_db, cfg=fresh_cfg, overwrite_existing=True)
            stats = fresh_db.get_stats()
            self.assertEqual(stats["episodes_by_status"].get("raw", 0), 0)
            self.assertEqual(stats["episodes_by_status"].get("verified", 0), 3)

    def test_annotate_with_local_vlm_sync_every_emits_incremental_shards(self) -> None:
        from colab.train_qwen38_qlora import discover_drive_tars

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_cfg = FlywheelConfig(data_root=root / "src")
            src_db = FlywheelDB(src_cfg.db_path)
            self._seed_rich_episodes(src_cfg, src_db, count=4, large=False)

            drive_root = root / "drive" / "airi_flywheel_30tb"
            pack_episodes_to_tars(
                db=src_db,
                cfg=src_cfg,
                out_dir=drive_root / "bundles" / "local",
                prefix="local_episodes",
            )

            work_root = root / "train_work"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SERVICE_DIR / "colab" / "annotate_with_local_vlm.py"),
                    "--drive-root",
                    str(drive_root),
                    "--work-root",
                    str(work_root),
                    "--sync-every",
                    "1",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["pending_before"], 2)
            self.assertEqual(summary["annotate"]["jobs_processed"], 2)
            ann_dir = drive_root / "bundles" / "annotated"
            self.assertTrue((ann_dir / "annotated_episodes_000.tar").is_file())
            self.assertTrue((ann_dir / "annotated_episodes_001.tar").is_file())
            self.assertEqual(len(summary["synced_annotated_tars"]), 2)

            fresh_cfg = FlywheelConfig(data_root=root / "fresh")
            fresh_db = FlywheelDB(fresh_cfg.db_path)
            unpack_episode_tars(
                tar_paths=discover_drive_tars(drive_root),
                db=fresh_db,
                cfg=fresh_cfg,
                overwrite_existing=True,
            )
            stats = fresh_db.get_stats()
            self.assertEqual(stats["episodes_by_status"].get("raw", 0), 0)
            self.assertEqual(stats["episodes_by_status"].get("verified", 0), 4)

    def test_drive_model_cache_name_and_prepare_distinct_dirs(self) -> None:
        from colab.train_qwen38_qlora import _drive_model_cache_name, _prepare_base_model

        self.assertEqual(_drive_model_cache_name("Qwen/Qwen3.8-27B"), "Qwen3.8-27B-bf16")
        self.assertEqual(_drive_model_cache_name("Qwen/Qwen4-35B-A3B-FP8"), "Qwen4-35B-A3B-FP8")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive_root = root / "drive"
            q4_drive = drive_root / "models" / "Qwen4-35B-A3B-FP8"
            q4_drive.mkdir(parents=True)
            (q4_drive / "config.json").write_text('{"model_type":"qwen4_moe"}', encoding="utf-8")

            local_q4 = root / "local" / "Qwen4-35B-A3B-FP8"
            resolved = _prepare_base_model(
                base_model="Qwen/Qwen4-35B-A3B-FP8",
                local_base_dir=local_q4,
                drive_root=drive_root,
                cache_to_drive=False,
                dry_run=False,
            )
            self.assertEqual(resolved, local_q4)
            self.assertTrue((local_q4 / "config.json").is_file())
            self.assertIn("qwen4_moe", (local_q4 / "config.json").read_text(encoding="utf-8"))

    def test_qwen4_chat_template_kwargs_and_vllm_server_cmd(self) -> None:
        from colab.annotate_with_local_vlm import (
            build_teacher_chat_template_kwargs,
            build_vllm_server_cmd,
        )

        self.assertEqual(
            build_teacher_chat_template_kwargs("Qwen/Qwen4-35B-A3B-FP8", "off"),
            {"reasoning_effort": "off"},
        )
        self.assertEqual(
            build_teacher_chat_template_kwargs("Qwen/Qwen4-35B-A3B-FP8", "low"),
            {"reasoning_effort": "low"},
        )
        self.assertEqual(
            build_teacher_chat_template_kwargs("Qwen/Qwen3.8-27B", "off"),
            {"enable_thinking": False},
        )
        self.assertEqual(
            build_teacher_chat_template_kwargs("Qwen/Qwen3.8-27B", "low"),
            {},
        )

        cmd_off = build_vllm_server_cmd(
            vllm_python="/content/vllm_venv/bin/python",
            model_dir="/content/hf_models/Qwen4-35B-A3B-FP8",
            teacher_model="Qwen/Qwen4-35B-A3B-FP8",
            port=8000,
            max_model_len=16384,
            gpu_memory_utilization=0.90,
            kv_cache_dtype="auto",
            reasoning_parser="auto",
            reasoning_effort="off",
            extra_args=["--enforce-eager"],
        )
        self.assertEqual(cmd_off[0], "/content/vllm_venv/bin/python")
        self.assertIn("16384", cmd_off)
        self.assertIn("auto", cmd_off)
        self.assertNotIn("--reasoning-parser", cmd_off)
        self.assertEqual(cmd_off[-1], "--enforce-eager")

        cmd_low = build_vllm_server_cmd(
            vllm_python="/content/vllm_venv/bin/python",
            model_dir="/content/hf_models/Qwen4-35B-A3B-FP8",
            teacher_model="Qwen/Qwen4-35B-A3B-FP8",
            port=8000,
            max_model_len=16384,
            reasoning_parser="auto",
            reasoning_effort="low",
        )
        self.assertIn("--reasoning-parser", cmd_low)
        rp_idx = cmd_low.index("--reasoning-parser")
        self.assertEqual(cmd_low[rp_idx + 1], "qwen4")

    def test_openai_compat_client_sends_chat_template_kwargs_and_reasoning_fallback(self) -> None:
        from flywheel.annotator.teacher_client import OpenAICompatTeacherClient

        captured_payloads: list[dict[str, object]] = []
        mock_response = mock.MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "reasoning_content": '{"thought":"ok","expected_outcome":"e","observed_outcome":"o","action_reasonable":true,"confidence":0.9,"tags":["rpg"],"refined_action_dsl":null}',
                    }
                }
            ]
        }

        def _fake_post(url: str, headers: dict[str, str], json: dict[str, object]):
            del url, headers
            captured_payloads.append(json)
            return mock_response

        fake_client = mock.MagicMock()
        fake_client.__enter__.return_value = fake_client
        fake_client.__exit__.return_value = False
        fake_client.post.side_effect = _fake_post

        client = OpenAICompatTeacherClient(
            provider_name="custom-openai",
            base_url="http://127.0.0.1:8000/v1/chat/completions",
            model_name="Qwen/Qwen4-35B-A3B-FP8",
            disable_thinking=False,
            chat_template_kwargs={"reasoning_effort": "low"},
            default_max_tokens=1536,
        )
        with mock.patch("flywheel.annotator.teacher_client.httpx.Client", return_value=fake_client):
            reply = client.complete(messages=[{"role": "user", "content": "hi"}], max_tokens=384)

        self.assertIn('"thought":"ok"', reply)
        self.assertEqual(len(captured_payloads), 1)
        self.assertEqual(captured_payloads[0]["chat_template_kwargs"], {"reasoning_effort": "low"})
        self.assertEqual(captured_payloads[0]["max_tokens"], 1536)

    def test_reannotate_teacher_mismatch_preserves_human_pass_and_writes_qwen4_subdir(self) -> None:
        from colab.train_qwen38_qlora import discover_drive_tars

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_cfg = FlywheelConfig(data_root=root / "src")
            src_db = FlywheelDB(src_cfg.db_path)
            self._seed_rich_episodes(src_cfg, src_db, count=3, large=False)

            # Mark both initially-verified episodes as previously annotated by Qwen3.8-27B.
            # ep_rich_00 has seq 0 human_review_status='pass' from _seed_rich_episodes, so it must NOT reset.
            with src_db.connect() as conn:
                conn.execute(
                    "UPDATE events SET teacher_model = 'Qwen/Qwen3.8-27B' WHERE episode_id IN ('ep_rich_00', 'ep_rich_01') AND step_mode = 'think'"
                )

            drive_root = root / "drive" / "airi_flywheel_30tb"
            pack_episodes_to_tars(
                db=src_db,
                cfg=src_cfg,
                out_dir=drive_root / "bundles" / "local",
                prefix="local_episodes",
                statuses=("raw",),
            )
            prior_ann_res = pack_episodes_to_tars(
                db=src_db,
                cfg=src_cfg,
                out_dir=drive_root / "bundles" / "annotated",
                prefix="annotated_episodes",
                statuses=("verified", "annotated"),
            )
            prior_tar = Path(prior_ann_res["tar_files"][0])
            self.assertTrue(prior_tar.is_file())

            work_root = root / "train_work"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SERVICE_DIR / "colab" / "annotate_with_local_vlm.py"),
                    "--drive-root",
                    str(drive_root),
                    "--work-root",
                    str(work_root),
                    "--teacher-model",
                    "Qwen/Qwen4-35B-A3B-FP8",
                    "--reannotate-teacher-mismatch",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["reannotated_reset"], 1)
            self.assertEqual(summary["pending_before"], 2)
            self.assertEqual(summary["annotate"]["jobs_processed"], 2)
            self.assertTrue(prior_tar.is_file())

            q4_dir = drive_root / "bundles" / "annotated" / "qwen4"
            q4_tar = q4_dir / "annotated_episodes_000.tar"
            self.assertTrue(q4_tar.is_file())

            tars = discover_drive_tars(drive_root)
            self.assertEqual(tars[-1].resolve(), q4_tar.resolve())
            self.assertLess(tars.index(prior_tar), tars.index(q4_tar))

            fresh_cfg = FlywheelConfig(data_root=root / "fresh")
            fresh_db = FlywheelDB(fresh_cfg.db_path)
            unpack_episode_tars(tar_paths=tars, db=fresh_db, cfg=fresh_cfg, overwrite_existing=True)
            stats = fresh_db.get_stats()
            self.assertEqual(stats["episodes_by_status"].get("raw", 0), 0)
            self.assertEqual(stats["episodes_by_status"].get("verified", 0), 3)

            evs0 = fresh_db.get_episode_events("ep_rich_00")
            self.assertEqual(evs0[0]["human_review_status"], "pass")
            self.assertEqual(evs0[0]["teacher_model"], "Qwen/Qwen3.8-27B")

            evs1 = fresh_db.get_episode_events("ep_rich_01")
            think1 = [e for e in evs1 if e["step_mode"] == "think"]
            self.assertTrue(think1)
            self.assertEqual(think1[0]["teacher_model"], "dry-run-template-v1")
