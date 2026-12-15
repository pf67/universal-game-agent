from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.benchmark.web_game_runner import (  # noqa: E402
    DEFAULT_HEGEMONY_SUITE_PATH,
    DEFAULT_PUZZLE_2048_SUITE_PATH,
    build_web_game_runner_command,
    compare_web_game_runs,
    load_web_game_suite,
)
from flywheel.cli import build_parser  # noqa: E402
from flywheel.config import DEFAULT_CONFIG_DIR, FlywheelConfig  # noqa: E402


class WebGameValidationSuiteTests(unittest.TestCase):
    def test_whitelist_includes_hegemony(self) -> None:
        whitelist_path = DEFAULT_CONFIG_DIR / "whitelist_games.json"
        data = json.loads(whitelist_path.read_text(encoding="utf-8"))
        games = {item["game_id"]: item for item in data["games"]}
        self.assertIn("hidden_world_hegemony", games)
        self.assertEqual(games["hidden_world_hegemony"]["genre"], "card")
        self.assertEqual(games["hidden_world_hegemony"]["control_mode"], "mouse")

    def test_profiles_are_pure_without_entry_flow_or_action_rules(self) -> None:
        hegemony = load_web_game_suite(DEFAULT_HEGEMONY_SUITE_PATH)
        self.assertEqual(hegemony["gameId"], "hidden_world_hegemony")
        self.assertIn("寻找对手", hegemony["safetyPolicy"]["forbiddenTextPatterns"])
        self.assertNotIn("entryFlow", hegemony)
        self.assertNotIn("actionCategoryRules", hegemony)
        self.assertNotIn("surfacePreferences", hegemony)
        self.assertIn("你的秘社取得了霸权", hegemony["evaluator"]["terminalPatterns"]["win"])
        self.assertNotIn("平局", hegemony["evaluator"]["terminalPatterns"]["draw"])

        puzzle = load_web_game_suite(DEFAULT_PUZZLE_2048_SUITE_PATH)
        self.assertEqual(puzzle["gameId"], "puzzle_2048")
        self.assertIn("New Game", puzzle["safetyPolicy"]["forbiddenTextPatterns"])
        self.assertNotIn("entryFlow", puzzle)
        self.assertNotIn("actionCategoryRules", puzzle)
        self.assertTrue(puzzle["evaluator"]["scorePatterns"]["mine"])

    def test_build_web_game_runner_command_and_cli_parser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = FlywheelConfig(repo_root=tmp_path)
            cmd = build_web_game_runner_command(
                repo_root=cfg.repo_root,
                profile_path=DEFAULT_PUZZLE_2048_SUITE_PATH,
                arm_id="heuristic-smoke",
                matches=1,
                max_steps=8,
                out_dir=tmp_path / "smoke",
                export_dashboard=False,
            )
            self.assertIn("scripts", cmd[3])
            self.assertTrue(cmd[3].endswith("generic-web-game-validation.ts"))
            self.assertIn("--arm", cmd)
            self.assertIn("heuristic-smoke", cmd)
            self.assertIn("--no-dashboard", cmd)
            self.assertNotIn("--read-help-on-start", cmd)

            parser = build_parser()
            args = parser.parse_args(
                [
                    "bench-web-game",
                    "--arm",
                    "airi-tiered-full",
                    "--matches",
                    "2",
                    "--api-key-env",
                    "GEMINI_TEACHER_API_KEY",
                    "--thinking-protocol",
                    "gemini-openai",
                    "--dump-training-trace",
                ]
            )
            self.assertEqual(args.command, "bench-web-game")
            self.assertEqual(args.arm, "airi-tiered-full")
            self.assertEqual(args.matches, 2)
            self.assertEqual(args.api_key_env, "GEMINI_TEACHER_API_KEY")
            self.assertEqual(args.thinking_protocol, "gemini-openai")
            self.assertTrue(args.dump_training_trace)

            cmd_local = build_web_game_runner_command(
                repo_root=cfg.repo_root,
                profile_path=DEFAULT_PUZZLE_2048_SUITE_PATH,
                arm_id="airi-tiered-full",
                matches=1,
                max_steps=12,
                out_dir=tmp_path / "local",
                api_url="http://127.0.0.1:18080/v1",
            )
            self.assertEqual(
                cmd_local[cmd_local.index("--model-base-url") + 1],
                "http://127.0.0.1:18080",
            )

            for raw_url in (
                "https://generativelanguage.googleapis.com/v1beta/openai",
                "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            ):
                cmd_gemini = build_web_game_runner_command(
                    repo_root=cfg.repo_root,
                    profile_path=DEFAULT_PUZZLE_2048_SUITE_PATH,
                    arm_id="airi-tiered-full",
                    matches=1,
                    max_steps=12,
                    out_dir=tmp_path / "gemini",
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

    def test_compare_web_game_runs_generates_l1_to_l4_scorecard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bare_dir = tmp_path / "bare-think"
            full_dir = tmp_path / "airi-tiered-full"
            bare_dir.mkdir(parents=True)
            full_dir.mkdir(parents=True)

            (bare_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "gameId": "hidden_world_hegemony",
                        "displayName": "隐秘世界 · 霸权",
                        "armId": "bare-think",
                        "matches": 2,
                        "winRate": 0.5,
                        "steps": 20,
                        "llmCalls": 20,
                        "dynamicToolCalls": 0,
                        "shortCircuitCount": 0,
                        "tier1Count": 0,
                        "tier2Count": 20,
                        "thinkingCalls": 20,
                        "macroCount": 0,
                        "diagnosticTriggers": [],
                        "auditRejections": 0,
                        "illegalActionLoops": 0,
                        "receiptClosureRate": 1.0,
                        "meanStepLatencyMs": 2200.0,
                        "matchSummaries": [
                            {"objectiveScore": 8, "opponentObjectiveScore": 5},
                            {"objectiveScore": 4, "opponentObjectiveScore": 8},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (full_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "gameId": "hidden_world_hegemony",
                        "displayName": "隐秘世界 · 霸权",
                        "armId": "airi-tiered-full",
                        "matches": 2,
                        "winRate": 1.0,
                        "steps": 20,
                        "llmCalls": 12,
                        "dynamicToolCalls": 2,
                        "shortCircuitCount": 8,
                        "tier1Count": 4,
                        "tier2Count": 8,
                        "thinkingCalls": 8,
                        "macroCount": 1,
                        "diagnosticTriggers": ["strategic_regression"],
                        "auditRejections": 1,
                        "illegalActionLoops": 0,
                        "receiptClosureRate": 1.0,
                        "meanStepLatencyMs": 1100.0,
                        "matchSummaries": [
                            {"objectiveScore": 8, "opponentObjectiveScore": 3},
                            {"objectiveScore": 8, "opponentObjectiveScore": 4},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            out_dir = tmp_path / "compare"
            result = compare_web_game_runs([bare_dir, full_dir], out_dir)
            md = (out_dir / "compare-report.md").read_text(encoding="utf-8")
            self.assertIn("| `bare-think` |", md)
            self.assertIn("| `airi-tiered-full` |", md)
            self.assertEqual(len(result["runs"]), 2)
            self.assertEqual(result["runs"][1]["avg_score_diff"], 4.5)
            self.assertEqual(result["runs"][1]["macro_count"], 1)


if __name__ == "__main__":
    unittest.main()
