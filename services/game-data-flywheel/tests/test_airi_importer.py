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

from flywheel.collectors.airi_importer import import_airi_artifacts  # noqa: E402
from flywheel.collectors.windows_recorder import match_window_profile  # noqa: E402
from flywheel.config import FlywheelConfig, GameProfile  # noqa: E402
from flywheel.db import FlywheelDB  # noqa: E402


def _write_png(path: Path, tone: int) -> None:
    arr = np.full((160, 240, 3), tone, dtype=np.uint8)
    arr[20:60, 20:80] = [220, 120, 30]
    Image.fromarray(arr).save(path)


class AiriImporterAndRecorderTests(unittest.TestCase):
    def test_pokemon_summary_with_pruned_frames(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = FlywheelConfig(data_root=root / "data")
            cfg.ensure_dirs()
            db = FlywheelDB(cfg.db_path)

            run_dir = root / "artifacts" / "sample_run"
            run_dir.mkdir(parents=True)
            # Only create frames 101 & 102 (frame 98 pruned!)
            _write_png(run_dir / "frame-101.png", 60)
            _write_png(run_dir / "frame-102.png", 140)
            _write_png(run_dir / "lease-102-00-0.png", 180)

            summary = {
                "goal": "Talk to Oak",
                "acceptance": {"passed": True},
                "brainState": {"game": {"id": "pokemon-leafgreen"}},
                "samples": [
                    {"frameIndex": 98, "executedButtons": ["a"], "executionOk": True},
                    {"frameIndex": 101, "executedButtons": ["a"], "executionOk": True, "screenKind": "dialogue"},
                    {"frameIndex": 102, "executedButtons": ["up"], "executionOk": True, "screenKind": "map"},
                ],
            }
            (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

            res = import_airi_artifacts(root=root / "artifacts", cfg=cfg, db=db)
            self.assertEqual(res["episodes_created"], 1)
            self.assertEqual(res["events_created"], 2)
            self.assertEqual(res["skipped_missing_frames"], 1)

            # Second run should be idempotent
            res2 = import_airi_artifacts(root=root / "artifacts", cfg=cfg, db=db)
            self.assertEqual(res2["episodes_created"], 0)

    def test_window_profile_matching(self) -> None:
        profiles = [
            GameProfile(
                game_id="slay_the_spire",
                genre="card",
                display_name="Slay the Spire",
                process_names=("javaw.exe", "slaythespire.exe"),
                window_title_keywords=("slay the spire",),
            ),
            GameProfile(
                game_id="pokemon_leafgreen",
                genre="pokemon",
                display_name="Pokemon",
                process_names=("visualboyadvance-m.exe",),
                window_title_keywords=("leafgreen",),
            ),
        ]
        # javaw.exe without matching title should NOT match Slay the Spire
        self.assertIsNone(match_window_profile("javaw.exe", "Minecraft Launcher", profiles))
        self.assertEqual(
            match_window_profile("javaw.exe", "Slay the Spire", profiles).game_id,  # type: ignore[union-attr]
            "slay_the_spire",
        )
        self.assertEqual(
            match_window_profile("visualboyadvance-m.exe", "VBA-M", profiles).game_id,  # type: ignore[union-attr]
            "pokemon_leafgreen",
        )


if __name__ == "__main__":
    unittest.main()
