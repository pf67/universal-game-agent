"""Side-by-side scorecard comparison across Pokemon A/B benchmark runs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

from flywheel.db import utc_now_iso

PASS_TASK_STATUSES = frozenset({"achieved", "won", "completed"})
_THINK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.I)
_SPATIAL_DIAG_RE = re.compile(r'["\']spatial_diagnosis["\']\s*:\s*["\']([^"\']+)["\']|\[spatial_diagnosis\]\s*\S+')


def _pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def _summarize_run_diagnostics(run: dict[str, Any]) -> dict[str, Any]:
    """Compute scenario Pass Rate and real `<think>` health on Tier 2 escalation steps."""
    scenarios = run.get("scenarios") or {}
    judged = 0
    passed = 0
    for sc in scenarios.values():
        if not isinstance(sc, dict):
            continue
        metrics = sc.get("metrics") or {}
        tstatus = str(metrics.get("task_status") or "").strip().lower()
        if tstatus and tstatus != "-":
            judged += 1
            if tstatus in PASS_TASK_STATUSES:
                passed += 1

    pass_rate = round(passed / judged, 4) if judged else None
    pass_display = f"{passed}/{judged} ({passed / judged * 100:.0f}%)" if judged else "-"

    tier2_steps = 0
    tier2_cot_steps = 0
    tier2_cot_total_chars = 0
    tier2_spatial_diag_steps = 0
    raw_run_dir = run.get("run_dir")
    run_dir_path = Path(raw_run_dir) if raw_run_dir else None
    if run_dir_path is not None and run_dir_path.is_dir():
        for sid in scenarios:
            steps_file = run_dir_path / str(sid) / "steps.jsonl"
            if not steps_file.is_file():
                continue
            for line in steps_file.read_text(encoding="utf-8", errors="replace").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    row = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if row.get("tier") != "tier2_escalated":
                    continue
                tier2_steps += 1
                raw_output = str(row.get("raw_output") or "")
                thought = str(row.get("thought") or "")
                think_chars = sum(len(m.strip()) for m in _THINK_RE.findall(raw_output))
                if think_chars > 0:
                    tier2_cot_steps += 1
                    tier2_cot_total_chars += think_chars
                if _SPATIAL_DIAG_RE.search(raw_output) or _SPATIAL_DIAG_RE.search(thought):
                    tier2_spatial_diag_steps += 1

    tier2_cot_rate = round(tier2_cot_steps / tier2_steps, 4) if tier2_steps else None
    tier2_cot_avg_chars = round(tier2_cot_total_chars / tier2_steps, 1) if tier2_steps else None
    tier2_think_display = (
        f"{tier2_cot_steps / tier2_steps * 100:.0f}%/{tier2_cot_total_chars / tier2_steps:.0f}字"
        if tier2_steps
        else "-"
    )

    return {
        "judged_scenarios": judged,
        "passed_scenarios": passed,
        "pass_rate": pass_rate,
        "pass_display": pass_display,
        "tier2_steps": tier2_steps,
        "tier2_cot_steps": tier2_cot_steps,
        "tier2_cot_rate": tier2_cot_rate,
        "tier2_cot_avg_chars": tier2_cot_avg_chars,
        "tier2_spatial_diag_steps": tier2_spatial_diag_steps,
        "tier2_think_display": tier2_think_display,
    }


def compare_benchmark_runs(
    run_dirs: Sequence[Path | str],
    out_dir: Path | str,
) -> dict[str, Any]:
    """Load multiple benchmark `summary.json` files and emit Markdown + JSON comparison reports."""
    resolved_runs: list[dict[str, Any]] = []
    for raw_dir in run_dirs:
        p = Path(raw_dir)
        summary_file = p if p.name == "summary.json" else (p / "summary.json")
        if not summary_file.is_file():
            raise FileNotFoundError(f"Benchmark summary not found: {summary_file}")
        resolved_runs.append(json.loads(summary_file.read_text(encoding="utf-8")))

    if not resolved_runs:
        raise ValueError("At least one benchmark run directory is required")

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    scenario_order: list[str] = []
    for run in resolved_runs:
        for sid in run.get("scenarios", {}):
            if sid not in scenario_order:
                scenario_order.append(sid)

    run_diags = [_summarize_run_diagnostics(r) for r in resolved_runs]

    lines: list[str] = [
        "# Pokemon GBA 模型对比评测报告",
        "",
        f"- 生成时间: `{utc_now_iso()}`",
        f"- 参与评测 Arms: {', '.join(f'`{r['arm_id']}` ({r['model_label']})' for r in resolved_runs)}",
        "",
        "## 1. 总体指标对比",
        "",
        "| Arm | 模型 | 通过率 | 总步数 | 模型调用 | 模拟时长(s) | 合法率 | 非空操作率 | 思考触发率 | Tier2思考(率/均字) | 有效变化率 | 唯一状态数 | 平均延迟(ms) | P95延迟(ms) | 错误数 | Dashboard Run ID |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]

    for run, diag in zip(resolved_runs, run_diags):
        ov = run["overall"]
        dash_id = run.get("dashboard", {}).get("dashboard_run_id", "-")
        calls = ov.get("model_calls", ov["steps"])
        lines.append(
            f"| `{run['arm_id']}` | `{run['model_label']}` | {diag['pass_display']} | {ov['steps']} | {calls} | "
            f"{ov['emulated_seconds']:.2f} | {_pct(ov['parse_ok_rate'])} | "
            f"{_pct(ov['non_noop_rate'])} | {_pct(ov['thinking_rate'])} | {diag['tier2_think_display']} | "
            f"{_pct(ov['effective_change_rate'])} | {ov['unique_states']} | "
            f"{ov['latency_mean_ms']:.1f} | {ov['latency_p95_ms']:.1f} | "
            f"{ov['errors']} | `{dash_id}` |"
        )

    per_scenario: dict[str, list[dict[str, Any]]] = {}
    lines.extend(["", "## 2. 分场景详细对比", ""])
    for sid in scenario_order:
        title = sid
        goal = ""
        rows: list[dict[str, Any]] = []
        for run in resolved_runs:
            sc = run.get("scenarios", {}).get(sid)
            if not sc:
                continue
            title = sc.get("title", sid)
            goal = sc.get("goal", goal)
            rows.append({"arm_id": run["arm_id"], "model_label": run["model_label"], **sc["metrics"]})
        per_scenario[sid] = rows

        lines.extend(
            [
                f"### {title} (`{sid}`)",
                "",
                f"- **任务目标**: {goal}",
                "",
                "| Arm | 步数 | 调用数 | 模拟时长(s) | 合法率 | 有效变化率 | 末帧/初帧差异 | 唯一状态数 | 思考触发率 | 平均延迟(ms) | 任务状态 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in rows:
            calls = row.get("model_calls", row["steps"])
            tstatus = row.get("task_status") or "-"
            lines.append(
                f"| `{row['arm_id']}` | {row['steps']} | {calls} | {row['emulated_seconds']:.2f} | "
                f"{_pct(row['parse_ok_rate'])} | {_pct(row['effective_change_rate'])} | "
                f"{row['final_diff_from_start']:.4f} | {row['unique_states']} | "
                f"{_pct(row['thinking_rate'])} | {row['latency_mean_ms']:.1f} | `{tstatus}` |"
            )
        lines.append("")

    lines.extend(
        [
            "## 3. 人工视觉复核指引",
            "",
            "在 Visual Evaluation Dashboard (`http://127.0.0.1:4178`) 中按上方各 Arm 的 `Dashboard Run ID` "
            "即可逐帧对比两个模型在相同 `before/after` 画面下的思考内容、动作指令与实际推进结果。",
            "",
        ]
    )

    report_md = target_dir / "compare-report.md"
    report_json = target_dir / "compare-summary.json"
    report_md.write_text("\n".join(lines), encoding="utf-8")

    payload = {
        "generated_at": utc_now_iso(),
        "runs": [
            {
                "run_id": r["run_id"],
                "run_dir": r["run_dir"],
                "arm_id": r["arm_id"],
                "model_label": r["model_label"],
                "overall": r["overall"],
                "diagnostics": diag,
                "dashboard": r.get("dashboard"),
            }
            for r, diag in zip(resolved_runs, run_diags)
        ],
        "scenarios": per_scenario,
        "report_md": str(report_md),
        "report_json": str(report_json),
    }
    report_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
