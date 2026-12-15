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

from flywheel.annotator.hindsight import parse_hindsight_response, sanitize_hindsight_thought  # noqa: E402
from flywheel.annotator.segmenter import classify_episode_steps  # noqa: E402
from flywheel.annotator.teacher_client import TeacherClient, create_teacher_client  # noqa: E402
from flywheel.annotator.worker import annotate_episode, run_annotation_worker  # noqa: E402
from flywheel.config import FlywheelConfig  # noqa: E402
from flywheel.db import FlywheelDB  # noqa: E402


def _save_jpg(path: Path, tone: int, draw_box: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((180, 320, 3), tone, dtype=np.uint8)
    if draw_box:
        arr[40:100, 80:160] = [210, 90, 50]
    Image.fromarray(arr).save(path, format="JPEG")


class AnnotatorPipelineTests(unittest.TestCase):
    def test_spoiler_sanitization_and_json_parsing(self) -> None:
        cleaned, flagged = sanitize_hindsight_thought(
            "当前站在商店门口准备按Z交互。结果看到画面弹出商店界面。"
        )
        self.assertTrue(flagged)
        self.assertNotIn("结果看到", cleaned)
        self.assertIn("当前站在商店门口", cleaned)

        raw = "<think>internal</think>\n```json\n" + json.dumps(
            {
                "thought": "敌人血量见底，点击卡牌击杀。",
                "expected_outcome": "击败敌人",
                "observed_outcome": "敌人消失",
                "action_reasonable": True,
                "confidence": 0.92,
                "tags": ["card_play"],
                "refined_action_dsl": "ACT click=450,700",
            },
            ensure_ascii=False,
        ) + "\n```"
        parsed = parse_hindsight_response(raw)
        self.assertEqual(parsed.refined_action_dsl, "ACT click=450,700")
        self.assertAlmostEqual(parsed.confidence, 0.92)

    def test_segmenter_and_dead_loop_worker(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = FlywheelConfig(data_root=root / "data")
            cfg.ensure_dirs()
            db = FlywheelDB(cfg.db_path)

            ep_dir = cfg.raw_episodes_dir / "rpg" / "demo" / "ep_loop"
            events = []
            for seq in range(9):
                fb = f"frames/ev_{seq:04d}_before.jpg"
                fa = f"frames/ev_{seq:04d}_after.jpg"
                _save_jpg(ep_dir / fb, 60 + seq * 3)
                _save_jpg(ep_dir / fa, 62 + seq * 3)
                # Steps 1..6 are an identical dead loop with low screen_diff
                is_loop = 1 <= seq <= 6
                events.append(
                    {
                        "seq": seq,
                        "ts_ms": seq * 300,
                        "frame_before": fb,
                        "frame_after": fa,
                        "action_dsl": "ACT key=UP" if is_loop else "ACT click=500,500",
                        "screen_diff": 0.002 if is_loop else 0.12,
                        "step_mode": "instant",
                        "tags": ["test"],
                    }
                )

            modes = classify_episode_steps(events, force_think_interval=12)
            self.assertEqual(modes[0], "think")
            self.assertEqual(modes[7], "think")  # modality switch + diff jump

            db.upsert_episode_with_events(
                episode_id="ep_loop",
                source="human_rec",
                genre="rpg",
                game_id="demo",
                raw_dir=str(ep_dir),
                source_ref="human_rec:ep_loop",
                meta={"goal": "break loop"},
                events=events,
            )

            teacher = create_teacher_client(provider="dry-run", cfg=cfg)
            summary = run_annotation_worker(cfg=cfg, db=db, teacher=teacher, once=True)
            self.assertEqual(summary["jobs_processed"], 1)

            evs = db.get_episode_events("ep_loop")
            for seq in range(1, 7):
                self.assertEqual(evs[seq]["verify_status"], "reject")
            self.assertEqual(evs[0]["verify_status"], "pass")
            self.assertEqual(evs[7]["verify_status"], "pass")
            self.assertTrue(bool(evs[0]["thought_text"]))

    def test_json_recovery_for_unescaped_inner_quotes_and_trailing_commas(self) -> None:
        malformed = """{
  "thought": "角色面对NPC说"你好"，准备按E交互，继续剧情。",
  "expected_outcome": "触发"对话"框",
  "observed_outcome": "点击了"开始"按钮后进入农场",
  "action_reasonable": true,
  "confidence": 0.91,
  "tags": ["rpg", "dialogue",],
  "refined_action_dsl": null,
}"""
        parsed = parse_hindsight_response(malformed)
        self.assertIn('NPC说"你好"', parsed.thought)
        self.assertIn('点击了"开始"按钮后进入农场', parsed.observed_outcome)
        self.assertTrue(parsed.action_reasonable)
        self.assertAlmostEqual(parsed.confidence, 0.91)
        self.assertEqual(parsed.tags, ["rpg", "dialogue"])
        self.assertIsNone(parsed.refined_action_dsl)

    def test_annotate_episode_retries_flaky_json_and_gracefully_records_unrecoverable_event(self) -> None:
        class _FlakyTeacher(TeacherClient):
            provider_name = "flaky"
            model_name = "flaky-vlm"

            def __init__(self) -> None:
                self.calls = 0

            def complete(self, *, messages, max_tokens: int = 384, temperature: float = 0.2) -> str:
                del messages, max_tokens, temperature
                self.calls += 1
                if self.calls == 1:
                    return "not valid json at all"
                if self.calls == 2:
                    return json.dumps(
                        {
                            "thought": "点击界面按钮继续游戏流程。",
                            "expected_outcome": "推进界面",
                            "observed_outcome": "界面顺利切换",
                            "action_reasonable": True,
                            "confidence": 0.9,
                            "tags": ["rpg"],
                            "refined_action_dsl": None,
                        },
                        ensure_ascii=False,
                    )
                return "still completely broken non-json"

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = FlywheelConfig(data_root=root / "data")
            cfg.ensure_dirs()
            db = FlywheelDB(cfg.db_path)

            ep_dir = cfg.raw_episodes_dir / "rpg" / "demo" / "ep_retry"
            events = []
            # Make seq 0 and seq 1 both trigger 'think' via modality switch (mouse -> key).
            for seq, (action, diff) in enumerate(
                [("ACT click=400,400", 0.10), ("ACT key=Z", 0.12), ("ACT key=Z", 0.01)]
            ):
                fb = f"frames/ev_{seq:04d}_before.jpg"
                fa = f"frames/ev_{seq:04d}_after.jpg"
                _save_jpg(ep_dir / fb, 50 + seq * 10)
                _save_jpg(ep_dir / fa, 55 + seq * 10)
                events.append(
                    {
                        "seq": seq,
                        "ts_ms": seq * 400,
                        "frame_before": fb,
                        "frame_after": fa,
                        "action_dsl": action,
                        "screen_diff": diff,
                        "step_mode": "instant",
                        "tags": ["rpg"],
                    }
                )
            db.upsert_episode_with_events(
                episode_id="ep_retry",
                source="human_rec",
                genre="rpg",
                game_id="demo",
                raw_dir=str(ep_dir),
                source_ref="human_rec:ep_retry",
                meta={"goal": "test retries"},
                events=events,
            )

            teacher = _FlakyTeacher()
            res = annotate_episode(episode_id="ep_retry", db=db, cfg=cfg, teacher=teacher, max_event_retries=3)
            self.assertEqual(teacher.calls, 5)
            self.assertEqual(res["think_newly_annotated"], 2)
            self.assertEqual(res["status"], "verified")

            evs = db.get_episode_events("ep_retry")
            self.assertEqual(evs[0]["verify_status"], "pass")
            self.assertEqual(evs[1]["verify_status"], "reject")
            self.assertIn("teacher_parse_error", json.loads(evs[1]["tags_json"]))


if __name__ == "__main__":
    unittest.main()
