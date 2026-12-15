"""Unit tests for Pokemon A/B benchmark scorecard Pass Rate and Tier 2 real-CoT metrics."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.benchmark.compare import compare_benchmark_runs  # noqa: E402


def _make_run_dir(
    root: Path,
    *,
    arm_id: str,
    model_label: str,
    statuses: dict[str, str | None],
    tier2_raws: dict[str, list[str]] | None = None,
    missing_steps: bool = False,
) -> Path:
    run_dir = root / arm_id
    run_dir.mkdir(parents=True, exist_ok=True)
    scenarios: dict[str, dict] = {}
    for sid, st in statuses.items():
        sc_dir = run_dir / sid
        sc_dir.mkdir(parents=True, exist_ok=True)
        scenarios[sid] = {
            "title": sid,
            "goal": f"Goal {sid}",
            "metrics": {
                "steps": 10,
                "model_calls": 10,
                "emulated_seconds": 5.0,
                "parse_ok_rate": 1.0,
                "effective_change_rate": 0.9,
                "final_diff_from_start": 0.1,
                "unique_states": 8,
                "thinking_rate": 0.2,
                "latency_mean_ms": 1000.0,
                "task_status": st,
            },
        }
        if not missing_steps and tier2_raws and sid in tier2_raws:
            lines = [
                json.dumps(
                    {
                        "step_index": i + 1,
                        "tier": "tier2_escalated",
                        "raw_output": raw,
                        "thought": "",
                    },
                    ensure_ascii=False,
                )
                for i, raw in enumerate(tier2_raws[sid])
            ]
            (sc_dir / "steps.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "run_id": arm_id,
        "run_dir": str(run_dir),
        "arm_id": arm_id,
        "model_label": model_label,
        "overall": {
            "steps": 40,
            "model_calls": 40,
            "emulated_seconds": 20.0,
            "parse_ok_rate": 1.0,
            "non_noop_rate": 1.0,
            "thinking_rate": 0.2,
            "effective_change_rate": 0.9,
            "unique_states": 30,
            "latency_mean_ms": 1000.0,
            "latency_p95_ms": 1500.0,
            "errors": 0,
        },
        "scenarios": scenarios,
        "dashboard": {"dashboard_run_id": arm_id},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_dir


class TestPokemonABCompare(unittest.TestCase):
    def test_compare_reports_pass_rate_and_tier2_real_cot_health(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_arm = _make_run_dir(
                root,
                arm_id="raw-arm",
                model_label="qwen4-raw",
                statuses={"T1": None, "T2": "-", "T3": None, "T4": None},
            )
            base_tiered = _make_run_dir(
                root,
                arm_id="base-tiered",
                model_label="qwen4-base",
                statuses={"T1": "achieved", "T2": "achieved", "T3": "won", "T4": "budget_exhausted"},
                tier2_raws={
                    "T1": [f"<think>{'空' * 500}</think>\n" + '{"action":"right"}'],
                    "T4": [f"<think>{'找' * 500}</think>\n" + '{"action":"a"}'],
                },
            )
            v2_tiered = _make_run_dir(
                root,
                arm_id="v2-tiered",
                model_label="qwen4-v2",
                statuses={"T1": "budget_exhausted", "T2": "budget_exhausted", "T3": "won", "T4": "budget_exhausted"},
                tier2_raws={
                    "T1": ['{"scene":"overworld","action":"left"}'],
                    "T2": ['{"scene":"overworld","action":"left","spatial_diagnosis":"moved"}'],
                },
            )
            missing_steps = _make_run_dir(
                root,
                arm_id="missing-steps",
                model_label="qwen4-nojsonl",
                statuses={"T1": "completed", "T2": "blocked"},
                tier2_raws={"T1": ["ignored"]},
                missing_steps=True,
            )

            out_dir = root / "compare"
            payload = compare_benchmark_runs([raw_arm, base_tiered, v2_tiered, missing_steps], out_dir)
            md = (out_dir / "compare-report.md").read_text(encoding="utf-8")

            runs_by_id = {r["arm_id"]: r["diagnostics"] for r in payload["runs"]}
            self.assertIsNone(runs_by_id["raw-arm"]["pass_rate"])
            self.assertEqual(runs_by_id["raw-arm"]["pass_display"], "-")
            self.assertEqual(runs_by_id["raw-arm"]["tier2_think_display"], "-")

            self.assertEqual(runs_by_id["base-tiered"]["passed_scenarios"], 3)
            self.assertEqual(runs_by_id["base-tiered"]["judged_scenarios"], 4)
            self.assertEqual(runs_by_id["base-tiered"]["pass_display"], "3/4 (75%)")
            self.assertEqual(runs_by_id["base-tiered"]["tier2_steps"], 2)
            self.assertEqual(runs_by_id["base-tiered"]["tier2_cot_steps"], 2)
            self.assertEqual(runs_by_id["base-tiered"]["tier2_cot_avg_chars"], 500.0)
            self.assertEqual(runs_by_id["base-tiered"]["tier2_think_display"], "100%/500字")

            self.assertEqual(runs_by_id["v2-tiered"]["pass_display"], "1/4 (25%)")
            self.assertEqual(runs_by_id["v2-tiered"]["tier2_steps"], 2)
            self.assertEqual(runs_by_id["v2-tiered"]["tier2_cot_steps"], 0)
            self.assertEqual(runs_by_id["v2-tiered"]["tier2_spatial_diag_steps"], 1)
            self.assertEqual(runs_by_id["v2-tiered"]["tier2_think_display"], "0%/0字")

            self.assertEqual(runs_by_id["missing-steps"]["pass_display"], "1/2 (50%)")
            self.assertEqual(runs_by_id["missing-steps"]["tier2_think_display"], "-")

            self.assertIn("| `base-tiered` | `qwen4-base` | 3/4 (75%) |", md)
            self.assertIn("| `v2-tiered` | `qwen4-v2` | 1/4 (25%) |", md)
            self.assertIn("Tier2思考(率/均字)", md)
            self.assertIn("100%/500字", md)
            self.assertIn("0%/0字", md)


if __name__ == "__main__":
    unittest.main()
