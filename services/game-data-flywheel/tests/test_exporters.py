import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.annotator.teacher_client import create_teacher_client  # noqa: E402
from flywheel.annotator.worker import run_annotation_worker  # noqa: E402
from flywheel.config import FlywheelConfig  # noqa: E402
from flywheel.db import FlywheelDB  # noqa: E402
from flywheel.exporter.dashboard_export import export_to_dashboard, sync_dashboard_reviews  # noqa: E402
from flywheel.exporter.sash_packer import export_sash_dataset  # noqa: E402


def _save_jpg(path: Path, tone: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((180, 320, 3), tone, dtype=np.uint8)
    arr[30:90, 60:150] = [240, 220, 40]
    Image.fromarray(arr).save(path, format="JPEG")


class ExporterTests(unittest.TestCase):
    def _seed_two_episodes(self, cfg: FlywheelConfig, db: FlywheelDB) -> None:
        for idx, (genre, game) in enumerate([("pokemon", "pokemon_leafgreen"), ("card", "slay_the_spire")]):
            ep_id = f"ep_seed_{idx}"
            ep_dir = cfg.raw_episodes_dir / genre / game / ep_id
            events = []
            for seq in range(5):
                fb = f"frames/ev_{seq:04d}_before.jpg"
                fa = f"frames/ev_{seq:04d}_after.jpg"
                _save_jpg(ep_dir / fb, 50 + seq * 15 + idx * 10)
                _save_jpg(ep_dir / fa, 60 + seq * 15 + idx * 10)
                events.append(
                    {
                        "seq": seq,
                        "ts_ms": seq * 400,
                        "frame_before": fb,
                        "frame_after": fa,
                        "action_dsl": "ACT key=Z" if genre == "pokemon" else f"ACT click={300+seq*20},700",
                        "screen_diff": 0.08 if seq in (0, 3) else 0.02,
                        "step_mode": "instant",
                        "tags": [genre],
                    }
                )
            db.upsert_episode_with_events(
                episode_id=ep_id,
                source="human_rec",
                genre=genre,
                game_id=game,
                raw_dir=str(ep_dir),
                source_ref=f"seed:{ep_id}",
                meta={"goal": f"Play {game}"},
                events=events,
            )

    def test_dashboard_roundtrip_and_sash_packer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = FlywheelConfig(
                data_root=root / "data",
                dashboard_runs_root=root / "dashboard",
            )
            cfg.ensure_dirs()
            db = FlywheelDB(cfg.db_path)
            self._seed_two_episodes(cfg, db)

            teacher = create_teacher_client(provider="dry-run", cfg=cfg)
            run_annotation_worker(cfg=cfg, db=db, teacher=teacher, once=True)

            dash = export_to_dashboard(db=db, cfg=cfg, batch_id="unit-b1", limit=20)
            run_dir = Path(dash["run_dir"])
            self.assertTrue((run_dir / "visual-evaluation.json").is_file())
            cases_lines = (run_dir / "visual-evaluation-cases.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(cases_lines), 10)

            first_case = json.loads(cases_lines[0])
            second_case = json.loads(cases_lines[1])
            # Simulate human dashboard review file
            review_doc = {
                "schemaVersion": 1,
                "runId": dash["run_id"],
                "updatedAt": "2026-12-03T12:00:00Z",
                "cases": {
                    first_case["id"]: {"status": "rejected", "conclusion": "bad click"},
                    second_case["id"]: {"status": "approved", "conclusion": "looks good"},
                },
            }
            (run_dir / "visual-evaluation-review.json").write_text(
                json.dumps(review_doc), encoding="utf-8"
            )
            synced = sync_dashboard_reviews(db=db, run_dir=run_dir)
            self.assertEqual(synced["synced"], 2)
            self.assertEqual(synced["rejected"], 1)
            self.assertEqual(synced["approved"], 1)

            out_dir = root / "sash_export"
            manifest = export_sash_dataset(db=db, cfg=cfg, out_dir=out_dir, val_ratio=0.5)
            self.assertEqual(manifest["episode_splits"]["train"], 1)
            self.assertEqual(manifest["episode_splits"]["val"], 1)

            s2_train = (out_dir / "stage2_sash_train.jsonl").read_text(encoding="utf-8").splitlines()
            s2_val = (out_dir / "stage2_sash_val.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertTrue(len(s2_train) >= 1)
            self.assertTrue(len(s2_val) >= 1)

            # Verify zero episode leakage across splits & upper-sash loss=False masking
            train_eps = {json.loads(l)["sash_meta"]["episode_id"] for l in s2_train}
            val_eps = {json.loads(l)["sash_meta"]["episode_id"] for l in s2_val}
            self.assertTrue(train_eps.isdisjoint(val_eps))

            all_rows = [json.loads(l) for l in s2_train + s2_val]
            saw_upper_loss_false = any(
                m.get("loss") is False
                for r in all_rows
                for m in r["messages"]
                if m["role"] == "assistant"
            )
            self.assertTrue(saw_upper_loss_false)
            for r in all_rows:
                for img_rel in r["images"]:
                    self.assertTrue((out_dir / img_rel).is_file())


if __name__ == "__main__":
    unittest.main()
