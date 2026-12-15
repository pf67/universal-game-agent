import sys
import tempfile
import unittest
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.db import FlywheelDB  # noqa: E402


class DBTests(unittest.TestCase):
    def test_idempotent_upsert_and_job_lease(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = FlywheelDB(Path(td) / "test.db")
            events = [
                {
                    "seq": 0,
                    "ts_ms": 100,
                    "frame_before": "frames/ev_0000_before.jpg",
                    "frame_after": "frames/ev_0000_after.jpg",
                    "action_dsl": "ACT key=Z",
                    "screen_diff": 0.12,
                    "step_mode": "instant",
                    "tags": ["pokemon"],
                }
            ]
            ok1 = db.upsert_episode_with_events(
                episode_id="ep_1",
                source="airi_pokemon",
                genre="pokemon",
                game_id="pokemon_leafgreen",
                raw_dir=str(Path(td) / "ep_1"),
                source_ref="airi:ep_1",
                meta={"goal": "test"},
                events=events,
            )
            ok2 = db.upsert_episode_with_events(
                episode_id="ep_1_dup",
                source="airi_pokemon",
                genre="pokemon",
                game_id="pokemon_leafgreen",
                raw_dir=str(Path(td) / "ep_1"),
                source_ref="airi:ep_1",
                meta={"goal": "test"},
                events=events,
            )
            self.assertTrue(ok1)
            self.assertFalse(ok2)
            self.assertTrue(db.has_source_ref("airi:ep_1"))

            job = db.claim_next_job("annotate_episode", "worker-1", lease_seconds=60)
            self.assertIsNotNone(job)
            assert job is not None
            self.assertEqual(job["ref_id"], "ep_1")
            self.assertIsNone(db.claim_next_job("annotate_episode", "worker-2", lease_seconds=60))

            db.complete_job(int(job["job_id"]))
            stats = db.get_stats()
            self.assertEqual(stats["episodes_total"], 1)
            self.assertEqual(stats["events_total"], 1)
            self.assertEqual(stats["jobs_by_status"].get("done"), 1)


if __name__ == "__main__":
    unittest.main()
