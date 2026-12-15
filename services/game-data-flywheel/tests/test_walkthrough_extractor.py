import sys
import tempfile
import unittest
from pathlib import Path

import av
import numpy as np

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.collectors.walkthrough_extractor import extract_walkthrough_video  # noqa: E402
from flywheel.config import FlywheelConfig  # noqa: E402
from flywheel.db import FlywheelDB  # noqa: E402


class WalkthroughExtractorTests(unittest.TestCase):
    def test_extracts_localized_click_and_scene_transition(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = FlywheelConfig(data_root=root / "data")
            cfg.ensure_dirs()
            db = FlywheelDB(cfg.db_path)

            vid = root / "card_demo.mp4"
            container = av.open(str(vid), mode="w")
            stream = container.add_stream("libx264", rate=4)
            stream.width = 320
            stream.height = 180
            stream.pix_fmt = "yuv420p"

            # Phase 1: stable base card board (frames 0..7)
            base = np.full((180, 320, 3), 30, dtype=np.uint8)
            base[120:170, 40:100] = [60, 120, 200]
            # Phase 2: localized highlight change in small region around (160, 90) (frames 8..15)
            local = base.copy()
            local[75:115, 140:180] = [240, 230, 60]
            # Phase 3: full scene cut to bright menu (frames 16..23)
            scene2 = np.full((180, 320, 3), 210, dtype=np.uint8)
            scene2[20:80, 50:270] = [40, 50, 90]

            for arr in [*([base] * 8), *([local] * 8), *([scene2] * 8)]:
                fr = av.VideoFrame.from_ndarray(arr, format="rgb24")
                for pkt in stream.encode(fr):
                    container.mux(pkt)
            for pkt in stream.encode():
                container.mux(pkt)
            container.close()

            res = extract_walkthrough_video(
                video_path=vid,
                genre="card",
                game_id="slay_the_spire",
                cfg=cfg,
                db=db,
                sample_fps=2.0,
            )
            self.assertEqual(res["episodes_created"], 1)
            eps = db.list_episodes()
            evs = db.get_episode_events(eps[0]["episode_id"])
            self.assertEqual(len(evs), 2)
            self.assertTrue(evs[0]["action_dsl"].startswith("ACT click="))
            self.assertEqual(evs[1]["action_dsl"], "ACT wait=300")


if __name__ == "__main__":
    unittest.main()
