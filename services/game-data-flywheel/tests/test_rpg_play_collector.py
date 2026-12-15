"""Unit tests for human RPG auto-collector, floating GUI settings/smoke-check, CLI & Pure-Atomic exporter."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.cli import build_parser, main as cli_main  # noqa: E402
from flywheel.collectors.rpg_play_collector import (  # noqa: E402
    HumanRpgEpisodeWriter,
    build_atomic_action_from_input,
    detect_rpg_engine,
    export_human_rpg_to_atomic_jsonl,
    match_watched_game,
)
from flywheel.exporter.atomic_sft_packer import (  # noqa: E402
    _extract_raw_turn_samples,
    validate_atomic_sft_reply,
)
from flywheel.image_utils import compute_screen_diff  # noqa: E402
from tools.rpg_collector_gui import (  # noqa: E402
    load_collector_settings,
    main as gui_main,
    save_collector_settings,
)


def _make_frame(
    *,
    size: tuple[int, int] = (120, 90),
    bg: tuple[int, int, int] = (18, 24, 36),
    box: tuple[int, int, int, int] | None = None,
    box_color: tuple[int, int, int] = (230, 90, 50),
) -> Image.Image:
    img = Image.new("RGB", size, bg)
    if box is not None:
        draw = ImageDraw.Draw(img)
        draw.rectangle(box, fill=box_color)
    return img


class TestRpgEngineAndWatchMatch(unittest.TestCase):
    def test_detect_rpg_engines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            mv = root / "mv_game"
            (mv / "www" / "js").mkdir(parents=True)
            (mv / "nw.exe").write_bytes(b"")
            (mv / "www" / "js" / "rpg_core.js").write_text("", encoding="utf-8")
            self.assertEqual(detect_rpg_engine(mv), "rpgmaker_mv_mz")

            vx = root / "vx_game"
            vx.mkdir()
            (vx / "Game.rgss3a").write_bytes(b"")
            self.assertEqual(detect_rpg_engine(vx), "rpgmaker_vx_xp")

            unity = root / "unity_game"
            unity.mkdir()
            (unity / "UnityPlayer.dll").write_bytes(b"")
            self.assertEqual(detect_rpg_engine(unity), "unity")

            wolf = root / "wolf_game"
            (wolf / "Data").mkdir(parents=True)
            (wolf / "Data" / "BasicData.wolf").write_bytes(b"")
            self.assertEqual(detect_rpg_engine(wolf), "wolf_rpg")

            renpy = root / "renpy_game"
            (renpy / "renpy").mkdir(parents=True)
            self.assertEqual(detect_rpg_engine(renpy), "renpy")

            other = root / "generic_game"
            other.mkdir()
            self.assertEqual(detect_rpg_engine(other), "generic")

    def test_match_watched_game_case_insensitive_and_nested(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            watch = Path(tmp) / "DonJin"
            game_dir = watch / "SecretGameA"
            sub_dir = game_dir / "bin"
            sub_dir.mkdir(parents=True)
            (game_dir / "nw.exe").write_bytes(b"")
            (game_dir / "index.html").write_text("<html></html>", encoding="utf-8")
            nested_exe = sub_dir / "Game.exe"
            nested_exe.write_bytes(b"")

            other_exe = Path(tmp) / "Other" / "notepad.exe"
            other_exe.parent.mkdir(parents=True)
            other_exe.write_bytes(b"")

            match_a = match_watched_game(str(nested_exe).lower(), [str(watch).upper()])
            self.assertIsNotNone(match_a)
            assert match_a is not None
            self.assertEqual(match_a.folder_name.lower(), "secretgamea")
            self.assertEqual(match_a.engine, "rpgmaker_mv_mz")
            self.assertTrue(match_a.game_id.startswith("rpg_"))
            self.assertEqual(len(match_a.game_id), 14)

            match_same = match_watched_game(str(game_dir / "nw.exe"), [watch])
            self.assertIsNotNone(match_same)
            assert match_same is not None
            self.assertEqual(match_same.folder_name, "SecretGameA")
            self.assertEqual(match_a.game_id, match_same.game_id)

            self.assertIsNone(match_watched_game(other_exe, [watch]))
            self.assertIsNone(match_watched_game("", [watch]))


class TestHumanRpgEpisodeWriter(unittest.TestCase):
    def test_diff_filter_dialogue_spam_clamp_and_undo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            watch = root / "donjin"
            game_dir = watch / "TitleAlpha"
            game_dir.mkdir(parents=True)
            (game_dir / "Game.rgss3a").write_bytes(b"")
            exe = game_dir / "Game.exe"
            exe.write_bytes(b"")

            match = match_watched_game(exe, [watch])
            assert match is not None
            out_root = root / "raw_rpg"

            writer = HumanRpgEpisodeWriter(
                match=match,
                out_root=out_root,
                max_events=20,
                min_screen_diff=0.003,
                max_low_diff_streak=4,
            )

            # Base has a static top dialogue border of color (240, 240, 240) so adding a tiny text pip keeps HSV hist stable.
            base = _make_frame(box=(0, 0, 120, 20), box_color=(240, 240, 240))
            low_diff_frame = base.copy()
            ImageDraw.Draw(low_diff_frame).rectangle((10, 60, 18, 66), fill=(240, 240, 240))
            low_diff = compute_screen_diff(base, low_diff_frame)
            self.assertGreaterEqual(low_diff, 0.003)
            self.assertLess(low_diff, 0.015)

            big_frame_1 = _make_frame(box=(10, 10, 95, 75), box_color=(240, 80, 40))
            big_frame_2 = _make_frame(box=(20, 15, 110, 85), box_color=(50, 210, 120))

            # 1) Zero-diff dropped
            kept, _ = writer.add_event(
                ts_ms=100,
                img_before=base,
                img_after=base.copy(),
                action_dsl="KEY(ENTER)",
                atomic_action={"op": "press_key", "key": "enter"},
                rationale="noop",
                tags=["key:ENTER"],
                recorded_at=100.0,
            )
            self.assertFalse(kept)
            self.assertEqual(writer.dropped_zero_diff, 1)

            # 2) Dialogue spam: 4 low-diff advance taps kept, 5th dropped
            for i in range(5):
                kept_i, _ = writer.add_event(
                    ts_ms=200 + i * 100,
                    img_before=base,
                    img_after=low_diff_frame,
                    action_dsl="CLICK(500,900)",
                    atomic_action={"op": "click", "x": 500, "y": 900, "button": "left"},
                    rationale="advance",
                    tags=["mouse:left"],
                    recorded_at=110.0 + i,
                )
                if i < 4:
                    self.assertTrue(kept_i)
                else:
                    self.assertFalse(kept_i)
            self.assertEqual(writer.dropped_dialogue_spam, 1)
            self.assertEqual(len(writer.events), 4)

            # 3) High-diff event resets spam streak and clamps coords
            clamped = build_atomic_action_from_input(
                action_dsl="CLICK(1200,-5)",
                atomic_action={"op": "click", "x": 1200, "y": -5, "button": "left"},
            )
            self.assertEqual(clamped["x"], 1000)
            self.assertEqual(clamped["y"], 0)

            kept_big, _ = writer.add_event(
                ts_ms=900,
                img_before=base,
                img_after=big_frame_1,
                action_dsl="DRAG(100,200->400,500)",
                atomic_action={"op": "drag", "fromX": 100, "fromY": 200, "toX": 400, "toY": 500},
                rationale="drag party",
                tags=["mouse:drag"],
                scene_tag="menu",
                recorded_at=190.0,
            )
            self.assertTrue(kept_big)

            kept_recent, _ = writer.add_event(
                ts_ms=1000,
                img_before=big_frame_1,
                img_after=big_frame_2,
                action_dsl="WHEEL(500,500,-120)",
                atomic_action={"op": "scroll", "x": 500, "y": 500, "deltaY": -120},
                rationale="scroll inventory",
                tags=["mouse:wheel"],
                scene_tag="menu",
                recorded_at=195.0,
            )
            self.assertTrue(kept_recent)
            self.assertEqual(len(writer.events), 6)

            # 4) Retroactive discard (last 15s relative to t=200 -> removes recorded_at >= 185.0)
            removed = writer.discard_recent(15.0, now_monotonic=200.0)
            self.assertEqual(removed, 2)
            self.assertEqual(len(writer.events), 4)
            self.assertEqual([rt["stepIndex"] for rt in writer.raw_turns], [1, 2, 3, 4])

            count = writer.finalize()
            self.assertEqual(count, 4)
            self.assertTrue((writer.ep_dir / "meta.json").is_file())
            self.assertTrue((writer.ep_dir / "sft_raw_turns.jsonl").is_file())
            self.assertTrue((out_root / "game_index.json").is_file())

            # Round-trip check via atomic_sft_packer
            stats: dict[str, int] = {"skipped_missing_image": 0, "skipped_validation_fail": 0}
            samples, _ = _extract_raw_turn_samples(
                [out_root / match.game_id],
                root / "packer_tmp",
                stats=stats,
                enable_dual_frame=False,
            )
            self.assertEqual(len(samples), 4)

    def test_empty_writer_cleans_up_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            watch = root / "donjin"
            game_dir = watch / "EmptyGame"
            game_dir.mkdir(parents=True)
            exe = game_dir / "Game.exe"
            exe.write_bytes(b"")
            match = match_watched_game(exe, [watch])
            assert match is not None

            writer = HumanRpgEpisodeWriter(match=match, out_root=root / "raw_rpg")
            ep_dir = writer.ep_dir
            self.assertTrue(ep_dir.is_dir())
            self.assertEqual(writer.finalize(), 0)
            self.assertFalse(ep_dir.exists())


class TestExportHumanRpgAtomicAndCli(unittest.TestCase):
    def test_export_atomic_jsonl_and_cli_and_gui_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            watch = root / "donjin"
            raw_root = root / "raw_rpg"
            export_dir = root / "export_atomic"

            specs: list[tuple[str, list[dict[str, Any]]]] = [
                (
                    "RpgGameAlpha",
                    [
                        {"op": "click", "x": 420, "y": 680, "button": "left"},
                        {"op": "press_key", "key": "enter"},
                        {"op": "drag", "fromX": 150, "fromY": 300, "toX": 520, "toY": 310},
                        {"op": "scroll", "x": 500, "y": 500, "deltaY": -120},
                    ],
                ),
                (
                    "RpgGameBeta",
                    [
                        {"op": "press_key", "key": "down"},
                        {"op": "click", "x": 760, "y": 240, "button": "right"},
                        {"op": "press_key", "key": "escape"},
                    ],
                ),
            ]

            f_before = _make_frame()
            f_after = _make_frame(box=(5, 5, 115, 85), box_color=(80, 200, 120))

            for gname, actions in specs:
                gdir = watch / gname
                gdir.mkdir(parents=True)
                (gdir / "UnityPlayer.dll").write_bytes(b"")
                exe = gdir / "Game.exe"
                exe.write_bytes(b"")
                match = match_watched_game(exe, [watch])
                assert match is not None
                writer = HumanRpgEpisodeWriter(match=match, out_root=raw_root, min_screen_diff=0.003)
                for idx, act in enumerate(actions):
                    kept, _ = writer.add_event(
                        ts_ms=1000 + idx * 300,
                        img_before=f_before,
                        img_after=f_after,
                        action_dsl=f"ACT_{idx}",
                        atomic_action=act,
                        rationale=f"human step {idx}",
                        tags=[f"op:{act['op']}"],
                        scene_tag="battle" if idx % 2 == 0 else "explore",
                        recorded_at=100.0 + idx,
                    )
                    self.assertTrue(kept)
                writer.finalize()

            manifest = export_human_rpg_to_atomic_jsonl(
                raw_root=raw_root,
                export_dir=export_dir,
                val_ratio=0.35,
                seed=7,
            )
            self.assertEqual(manifest["total_valid"], 7)
            self.assertEqual(manifest["group_overlap"], 0)
            self.assertEqual(manifest["train_count"] + manifest["val_count"], 7)
            self.assertEqual(set(manifest["op_counts"].keys()), {"click", "press_key", "drag", "scroll"})

            for split_file in (Path(manifest["train_jsonl"]), Path(manifest["val_jsonl"])):
                lines = [ln for ln in split_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
                for ln in lines:
                    row = json.loads(ln)
                    asst = row["messages"][-1]["content"]
                    vr = validate_atomic_sft_reply(asst, expect_think=False, strict_json=True)
                    self.assertTrue(vr["ok"], msg=f"Validation failed: {vr}")
                    act = (vr["record"] or {}).get("action") or {}
                    for k in ("x", "y", "fromX", "fromY", "toX", "toY"):
                        if k in act and act[k] is not None:
                            self.assertGreaterEqual(act[k], 0)
                            self.assertLessEqual(act[k], 1000)

            # CLI parser & --export-atomic round-trip
            parsed = build_parser().parse_args(
                ["rpg-collect", "--watch-dir", str(watch), "--out-dir", str(raw_root), "--export-atomic", str(export_dir)]
            )
            self.assertEqual(parsed.command, "rpg-collect")
            self.assertEqual(parsed.watch_dir, [str(watch)])

            cli_export = root / "export_atomic_cli"
            rc = cli_main(
                [
                    "--data-root",
                    str(root / "fw_data"),
                    "rpg-collect",
                    "--out-dir",
                    str(raw_root),
                    "--export-atomic",
                    str(cli_export),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((cli_export / "human_rpg_atomic_manifest.json").is_file())

            # GUI settings persistence & --smoke-check
            settings_path = root / "gui_settings.json"
            save_collector_settings(
                {
                    "watch_roots": [str(watch)],
                    "out_root": str(raw_root),
                    "export_dir": str(export_dir),
                    "topmost": False,
                    "min_screen_diff": 0.005,
                    "max_events_per_episode": 150,
                },
                settings_path=settings_path,
            )
            loaded = load_collector_settings(settings_path)
            self.assertEqual(loaded["watch_roots"], [str(watch)])
            self.assertFalse(loaded["topmost"])
            self.assertEqual(loaded["max_events_per_episode"], 150)
            self.assertEqual(gui_main(["--smoke-check", "--settings", str(settings_path)]), 0)


if __name__ == "__main__":
    unittest.main()
