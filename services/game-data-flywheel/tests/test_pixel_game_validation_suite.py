from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.benchmark.pixel_game_runner import (  # noqa: E402
    DEFAULT_PIXEL_SUITE_PATH,
    build_pixel_game_runner_command,
    compare_pixel_game_runs,
    load_pixel_game_suite,
)
from flywheel.cli import build_parser  # noqa: E402
from flywheel.config import FlywheelConfig  # noqa: E402


class PixelGameValidationSuiteTests(unittest.TestCase):
    def test_pixel_suite_loads_and_validates(self) -> None:
        suite = load_pixel_game_suite(DEFAULT_PIXEL_SUITE_PATH)
        self.assertEqual(suite["suiteId"], "pixel-pokemon-atomic-v1")
        self.assertEqual(suite["driver"], "vbam-headless")
        scenario_ids = [item["scenarioId"] for item in suite["scenarios"]]
        self.assertIn("T1_overworld_center_entry", scenario_ids)
        self.assertIn("T5_mtmoon_post_warp_recovery", scenario_ids)

    def test_build_pixel_runner_command_and_cli_parser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = FlywheelConfig(repo_root=tmp_path)
            cmd = build_pixel_game_runner_command(
                repo_root=cfg.repo_root,
                profile_path=DEFAULT_PIXEL_SUITE_PATH,
                scenario="T2_indoor_heal_navigation",
                arm_id="airi-tiered-full",
                max_steps=40,
                out_dir=tmp_path / "run-t2",
                api_url="http://127.0.0.1:18080/v1",
                model="qwen4-35b-a3b",
                ocr_url="http://127.0.0.1:18086/",
                dashboard_dir=tmp_path / "dash",
            )
            self.assertTrue(cmd[3].endswith("generic-pixel-game-validation.ts"))
            self.assertIn("--scenario", cmd)
            self.assertIn("T2_indoor_heal_navigation", cmd)
            self.assertIn("--max-steps", cmd)
            self.assertIn("40", cmd)
            self.assertIn("--model-base-url", cmd)
            self.assertIn("http://127.0.0.1:18080", cmd)
            self.assertIn("--ocr-url", cmd)
            self.assertIn("http://127.0.0.1:18086", cmd)
            self.assertIn("--dashboard-dir", cmd)

            with self.assertRaises(ValueError):
                build_pixel_game_runner_command(
                    repo_root=cfg.repo_root,
                    profile_path=DEFAULT_PIXEL_SUITE_PATH,
                    arm_id="airi-tiered-full",
                    out_dir=tmp_path / "bad",
                )

            parser = build_parser()
            args = parser.parse_args(
                [
                    "bench-pixel-game",
                    "--scenario",
                    "T3_wild_battle_combat",
                    "--arm",
                    "airi-tiered-full",
                    "--max-steps",
                    "40",
                    "--auto-ocr",
                    "--api-key-env",
                    "GEMINI_TEACHER_API_KEY",
                    "--thinking-protocol",
                    "gemini-openai",
                    "--dump-training-trace",
                ]
            )
            self.assertEqual(args.command, "bench-pixel-game")
            self.assertEqual(args.scenario, "T3_wild_battle_combat")
            self.assertEqual(args.max_steps, 40)
            self.assertTrue(args.auto_ocr)
            self.assertEqual(args.api_key_env, "GEMINI_TEACHER_API_KEY")
            self.assertEqual(args.thinking_protocol, "gemini-openai")
            self.assertTrue(args.dump_training_trace)

            for raw_url in (
                "https://generativelanguage.googleapis.com/v1beta/openai",
                "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            ):
                cmd_gemini = build_pixel_game_runner_command(
                    repo_root=cfg.repo_root,
                    profile_path=DEFAULT_PIXEL_SUITE_PATH,
                    scenario="T4_overworld_item_forest",
                    arm_id="airi-tiered-full",
                    max_steps=55,
                    out_dir=tmp_path / "run-gemini",
                    api_url=raw_url,
                    model="gemini-3.1-pro-preview",
                    api_key_env="GEMINI_TEACHER_API_KEY",
                    thinking_protocol="gemini-openai",
                    dump_training_trace=True,
                )
                self.assertEqual(
                    cmd_gemini[cmd_gemini.index("--model-base-url") + 1],
                    "https://generativelanguage.googleapis.com/v1beta/openai",
                )
                self.assertEqual(
                    cmd_gemini[cmd_gemini.index("--api-key-env") + 1],
                    "GEMINI_TEACHER_API_KEY",
                )
                self.assertEqual(
                    cmd_gemini[cmd_gemini.index("--thinking-protocol") + 1],
                    "gemini-openai",
                )
                self.assertIn("--dump-training-trace", cmd_gemini)

    def test_compare_pixel_game_runs_generates_l1_to_l4_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bare_dir = tmp_path / "bare"
            full_dir = tmp_path / "full"
            bare_dir.mkdir(parents=True)
            full_dir.mkdir(parents=True)

            (bare_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "suiteId": "pixel-pokemon-atomic-v1",
                        "displayName": "Pokemon FireRed (Headless Framebuffer + Atomic Tools)",
                        "run_id": "t1-bare",
                        "armId": "bare-think",
                        "scenarioFilter": "T1_overworld_center_entry",
                        "scenariosRun": 1,
                        "completedCount": 1,
                        "steps": 8,
                        "llmCalls": 8,
                        "dynamicToolCalls": 0,
                        "tier1Count": 0,
                        "tier2Count": 8,
                        "thinkingCalls": 8,
                        "macroCount": 0,
                        "diagnosticTriggers": [],
                        "auditRejections": 0,
                        "illegalActionLoops": 0,
                        "parseFailures": 0,
                        "receiptClosureRate": 1.0,
                        "meanStepLatencyMs": 5937.5,
                    }
                ),
                encoding="utf-8",
            )
            (full_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "suiteId": "pixel-pokemon-atomic-v1",
                        "displayName": "Pokemon FireRed (Headless Framebuffer + Atomic Tools)",
                        "run_id": "t1-tiered",
                        "armId": "airi-tiered-full",
                        "scenarioFilter": "T1_overworld_center_entry",
                        "scenariosRun": 1,
                        "completedCount": 1,
                        "steps": 9,
                        "llmCalls": 9,
                        "dynamicToolCalls": 1,
                        "tier1Count": 5,
                        "tier2Count": 4,
                        "thinkingCalls": 4,
                        "macroCount": 1,
                        "diagnosticTriggers": ["repeated_action_no_progress"],
                        "auditRejections": 1,
                        "illegalActionLoops": 0,
                        "parseFailures": 0,
                        "receiptClosureRate": 1.0,
                        "meanStepLatencyMs": 4331.4,
                    }
                ),
                encoding="utf-8",
            )

            out_dir = tmp_path / "compare"
            res = compare_pixel_game_runs([bare_dir, full_dir], out_dir)
            md = (out_dir / "compare-report.md").read_text(encoding="utf-8")
            self.assertIn("`t1-bare`", md)
            self.assertIn("`t1-tiered`", md)
            self.assertEqual(len(res["runs"]), 2)
            self.assertEqual(res["runs"][1]["macro_count"], 1)


if __name__ == "__main__":
    unittest.main()
