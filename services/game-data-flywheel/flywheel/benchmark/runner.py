"""Scenario execution loop, metrics aggregation, and Visual Evaluation Dashboard export."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from flywheel.benchmark.policies import BasePokemonPolicy, PolicyDecision
from flywheel.benchmark.vbam_env import GBA_FPS, VbamHeadlessEnv
from flywheel.config import DEFAULT_CONFIG_DIR, FlywheelConfig
from flywheel.db import utc_now_iso
from flywheel.image_utils import compute_screen_diff, resize_and_save_jpeg

DEFAULT_SUITE_PATH = DEFAULT_CONFIG_DIR / "pokemon_ab_suite.json"
DEFAULT_BENCHMARK_ROOT = FlywheelConfig().repo_root / "tmp" / "pokemon-ab-benchmark"
EFFECTIVE_DIFF_THRESHOLD = 0.005


def load_benchmark_suite(suite_path: Path | str | None = None) -> dict[str, Any]:
    """Load the standardized Pokemon A/B scenario suite manifest."""
    path = Path(suite_path) if suite_path else DEFAULT_SUITE_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark suite config not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _sanitize_run_id(raw_id: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in raw_id.strip())
    return safe or f"run-{int(time.time())}"


def _resolve_scenario_budgets(
    *,
    scenario: dict[str, Any],
    arm_id: str,
    max_steps_override: int | None,
    max_game_frames_override: int | None,
) -> tuple[int, int]:
    default_steps = (
        int(scenario.get("max_steps_lumine2", 60))
        if arm_id.startswith("lumine2")
        else int(scenario.get("max_steps_qwen4", 36))
    )
    max_steps = int(max_steps_override) if max_steps_override else default_steps
    max_frames = (
        int(max_game_frames_override)
        if max_game_frames_override
        else int(scenario.get("max_game_frames", 720))
    )
    return max_steps, max_frames


def _ab_review_template() -> dict[str, Any]:
    return {
        "id": "pokemon-ab-eval-v1",
        "label": "宝可梦对比评测 (Lumine2 vs Qwen4-SASH)",
        "taskKind": "gameplay",
        "description": "逐场景核验两套视觉智能体在相同初始存档下的画面理解、思考合理性、动作执行接地与目标推进效果。",
        "dimensions": [
            {
                "id": "scene-reading",
                "label": "画面理解",
                "description": "是否准确识别当前场景、障碍物、NPC 或菜单状态。",
            },
            {
                "id": "thought-quality",
                "label": "思考质量",
                "description": "触发思考时是否贴合目标并有效纠偏（Instant 或直出步骤可跳过）。",
            },
            {
                "id": "action-grounding",
                "label": "动作接地",
                "description": "按键组合、持续时长与协议输出是否准确执行期望操作。",
            },
            {
                "id": "task-progress",
                "label": "任务推进",
                "description": "操作后画面状态是否切实朝场景目标推进而非卡墙或无效空转。",
            },
        ],
    }


def _compute_metrics_from_steps(
    steps: list[dict[str, Any]],
    *,
    initial_sha256: str,
    wall_seconds: float,
) -> dict[str, Any]:
    total = len(steps)
    frames_advanced = sum(int(s["frames_advanced"]) for s in steps)
    emulated_seconds = round(frames_advanced / GBA_FPS, 3)

    parse_ok_cnt = sum(1 for s in steps if s["parsed_ok"])
    non_noop_cnt = sum(1 for s in steps if not s["is_noop"])
    thinking_cnt = sum(1 for s in steps if s["reasoning_emitted"])
    effective_cnt = sum(1 for s in steps if s["effective_change"])
    error_cnt = sum(1 for s in steps if s["error"])

    diffs = [float(s["screen_diff"]) for s in steps]
    latencies = [float(s["latency_ms"]) for s in steps if s["latency_ms"] >= 0]
    unique_hashes = {initial_sha256}
    unique_hashes.update(str(s["after_sha256"]) for s in steps if s.get("after_sha256"))
    unique_states = len(unique_hashes)

    return {
        "steps": total,
        "frames_advanced": frames_advanced,
        "emulated_seconds": emulated_seconds,
        "parse_ok_rate": round(parse_ok_cnt / total, 4) if total else 0.0,
        "non_noop_rate": round(non_noop_cnt / total, 4) if total else 0.0,
        "thinking_rate": round(thinking_cnt / total, 4) if total else 0.0,
        "effective_change_rate": round(effective_cnt / total, 4) if total else 0.0,
        "mean_screen_diff": round(sum(diffs) / total, 5) if total else 0.0,
        "final_diff_from_start": round(float(steps[-1]["diff_from_start"]), 5) if total else 0.0,
        "unique_states": unique_states,
        "unique_states_per_sec": round(unique_states / max(0.1, emulated_seconds), 4)
        if total
        else 0.0,
        "latency_mean_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "latency_p50_ms": round(_percentile(latencies, 50.0), 2) if latencies else 0.0,
        "latency_p95_ms": round(_percentile(latencies, 95.0), 2) if latencies else 0.0,
        "wall_seconds": round(wall_seconds, 2),
        "errors": error_cnt,
    }


def _export_benchmark_dashboard(
    *,
    cfg: FlywheelConfig,
    summary: dict[str, Any],
    all_cases: list[dict[str, Any]],
) -> dict[str, Any]:
    safe_id = summary["run_id"]
    dash_run_id = safe_id if safe_id.startswith("ab-") else f"ab-{safe_id}"
    dash_dir = cfg.dashboard_runs_root / dash_run_id
    screens_dir = dash_dir / "screens"
    screens_dir.mkdir(parents=True, exist_ok=True)

    jsonl_lines: list[str] = []
    for idx, item in enumerate(all_cases, 1):
        sid = item["scenario_id"]
        step_idx = int(item["step_index"])
        rel_b = f"screens/{sid}_s{step_idx:04d}_before.jpg"
        rel_a = f"screens/{sid}_s{step_idx:04d}_after.jpg"
        resize_and_save_jpeg(
            Path(item["frame_before_abs"]),
            dash_dir / rel_b,
            max_side=max(cfg.max_frame_side, 480),
            quality=cfg.jpeg_quality,
        )
        resize_and_save_jpeg(
            Path(item["frame_after_abs"]),
            dash_dir / rel_a,
            max_side=max(cfg.max_frame_side, 480),
            quality=cfg.jpeg_quality,
        )

        status = "complete" if item["parsed_ok"] else "partial"
        case_obj = {
            "id": f"{sid}:step-{step_idx:04d}",
            "sequence": idx,
            "title": f"[{summary['arm_id']}] {sid} · step {step_idx}",
            "taskKind": "gameplay",
            "lane": sid,
            "timestampMs": int(idx * 200),
            "observation": {
                "summary": (
                    f"Arm={summary['arm_id']} ({summary['model_label']}), "
                    f"场景={sid}, 差异度={item['screen_diff']:.4f}"
                ),
                "progression": item["goal"],
                "facts": [
                    f"解析模式: {item['parse_mode']}",
                    f"指令摘要: {item['action_summary']}",
                    f"耗时: {item['latency_ms']:.1f} ms, 推进帧数: {item['frames_advanced']}",
                ],
                "uncertainties": [item["error"]] if item.get("error") else [],
                "forbiddenClaims": [],
            },
            "output": {
                "kind": "action",
                "label": "思考与动作" if item["reasoning_emitted"] else "直出动作",
                "text": item["thought"] or item["raw_output"] or item["action_summary"],
                "model": summary["model_label"],
                "action": {
                    "name": item["parse_mode"],
                    "arguments": {
                        "summary": item["action_summary"],
                        "raw": item["raw_output"][:240],
                    },
                    "expectedResult": "推进场景状态并避免无效空转",
                },
                "metadata": {
                    "arm_id": summary["arm_id"],
                    "reasoning_emitted": item["reasoning_emitted"],
                    "is_noop": item["is_noop"],
                    "latency_ms": item["latency_ms"],
                },
            },
            "outcome": {
                "status": status,
                "expected": item["goal"],
                "observed": (
                    f"screen_diff={item['screen_diff']:.4f}, "
                    f"diff_from_start={item['diff_from_start']:.4f}, "
                    f"effective_change={item['effective_change']}"
                ),
            },
            "evidence": [
                {
                    "id": "before",
                    "kind": "supporting-frame",
                    "label": "执行前",
                    "summary": f"Step {step_idx} 决策前画面",
                    "timestampMs": int(idx * 200),
                    "image": {"relativePath": rel_b, "mimeType": "image/jpeg"},
                    "metadata": {},
                },
                {
                    "id": "after",
                    "kind": "anchor-frame",
                    "label": "执行后",
                    "summary": f"推进 {item['frames_advanced']} 帧后画面",
                    "timestampMs": int(idx * 200 + 180),
                    "image": {"relativePath": rel_a, "mimeType": "image/jpeg"},
                    "metadata": {},
                },
            ],
            "anchorEvidenceId": "after",
            "automatedChecks": [
                {
                    "id": "protocol-parse",
                    "label": "协议解析",
                    "status": "pass" if item["parsed_ok"] else "fail",
                    "detail": item["error"] or item["parse_mode"],
                },
                {
                    "id": "effective-change",
                    "label": "有效画面变化",
                    "status": "pass" if item["effective_change"] else "warning",
                    "detail": f"diff={item['screen_diff']:.4f}",
                },
            ],
            "review": {
                "status": "unreviewed",
                "model": {
                    "reviewer": summary["arm_id"],
                    "overall": None,
                    "dimensions": {},
                    "notes": "",
                },
                "human": {"reviewer": "", "overall": None, "dimensions": {}, "notes": ""},
                "issueTags": [item["error"]] if item.get("error") else [],
                "conclusion": "",
            },
            "tags": [
                summary["arm_id"],
                sid,
                "think" if item["reasoning_emitted"] else "instant",
            ],
            "metadata": {
                "arm_id": summary["arm_id"],
                "scenario_id": sid,
                "step_index": step_idx,
            },
        }
        jsonl_lines.append(json.dumps(case_obj, ensure_ascii=False))

    (dash_dir / "visual-evaluation-cases.jsonl").write_text(
        ("\n".join(jsonl_lines) + "\n") if jsonl_lines else "",
        encoding="utf-8",
    )

    overall = summary["overall"]
    now = utc_now_iso()
    manifest = {
        "schemaVersion": 1,
        "title": f"Pokemon A/B · {summary['arm_id']} ({safe_id})",
        "taskKind": "gameplay",
        "state": "complete",
        "sourceLabel": f"pokemon-ab:{summary['arm_id']}",
        "startedAt": summary["started_at"],
        "updatedAt": now,
        "casesFile": "visual-evaluation-cases.jsonl",
        "template": _ab_review_template(),
        "metrics": [
            {"id": "steps", "label": "总步数", "value": overall["steps"]},
            {
                "id": "parse-ok",
                "label": "协议合法率",
                "value": f"{overall['parse_ok_rate'] * 100:.1f}%",
                "tone": "positive" if overall["parse_ok_rate"] >= 0.95 else "warning",
            },
            {
                "id": "eff-change",
                "label": "有效变化率",
                "value": f"{overall['effective_change_rate'] * 100:.1f}%",
            },
            {
                "id": "think-rate",
                "label": "思考触发率",
                "value": f"{overall['thinking_rate'] * 100:.1f}%",
            },
            {
                "id": "lat-mean",
                "label": "平均延迟",
                "value": f"{overall['latency_mean_ms']:.0f} ms",
            },
        ],
        "pipeline": [
            {
                "id": sid,
                "label": sid,
                "state": "complete",
                "count": sc["metrics"]["steps"],
            }
            for sid, sc in summary["scenarios"].items()
        ],
        "tags": ["pokemon-ab", summary["arm_id"]],
    }
    (dash_dir / "visual-evaluation.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"dashboard_run_id": dash_run_id, "dashboard_dir": str(dash_dir)}


def run_pokemon_benchmark(
    *,
    policy: BasePokemonPolicy,
    suite: dict[str, Any],
    cfg: FlywheelConfig,
    run_id: str,
    scenario_ids: Sequence[str] | None = None,
    out_root: Path | str | None = None,
    max_steps_override: int | None = None,
    max_game_frames_override: int | None = None,
    export_dashboard: bool = True,
    env_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Execute selected Pokemon A/B scenarios via headless emulator and export metrics."""
    safe_run_id = _sanitize_run_id(run_id)
    base_root = Path(out_root) if out_root else DEFAULT_BENCHMARK_ROOT
    run_dir = base_root / safe_run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    selected = list(suite.get("scenarios", []))
    if scenario_ids:
        wanted = {sid.strip() for sid in scenario_ids if sid.strip()}
        selected = [sc for sc in selected if sc["scenario_id"] in wanted]
        if not selected:
            raise ValueError(f"No matching scenarios found for {sorted(wanted)}")

    started_at = utc_now_iso()
    factory = env_factory or VbamHeadlessEnv
    scenario_results: dict[str, Any] = {}
    all_step_records: list[dict[str, Any]] = []
    dashboard_cases: list[dict[str, Any]] = []
    total_wall = 0.0
    total_unique_states = 0

    for sc in selected:
        sid = str(sc["scenario_id"])
        goal = str(sc["goal"])
        sc_dir = run_dir / sid
        sc_dir.mkdir(parents=True, exist_ok=True)
        steps_jsonl = sc_dir / "steps.jsonl"

        max_steps, max_frames = _resolve_scenario_budgets(
            scenario=sc,
            arm_id=policy.arm_id,
            max_steps_override=max_steps_override,
            max_game_frames_override=max_game_frames_override,
        )

        sc_started = time.perf_counter()
        policy.reset(goal)

        sc_steps: list[dict[str, Any]] = []
        consecutive_transport_errors = 0

        with factory(
            vbam_binary=suite["vbam_binary"],
            rom_path=suite["rom_path"],
            state_path=sc["state_path"],
            output_dir=sc_dir / "emu",
            wsl_distro=suite.get("wsl_distro", "Ubuntu-24.04"),
        ) as env:
            initial_png = env.capture("step_0000.png")
            initial_sha256 = hashlib.sha256(initial_png.read_bytes()).hexdigest()
            current_png = initial_png
            frames_elapsed = 0

            with steps_jsonl.open("w", encoding="utf-8") as fout:
                for step_idx in range(1, max_steps + 1):
                    if frames_elapsed >= max_frames:
                        break

                    decision: PolicyDecision = policy.act(current_png, step_idx - 1)
                    if decision.transport_error:
                        consecutive_transport_errors += 1
                    else:
                        consecutive_transport_errors = 0

                    advanced = env.execute_steps(decision.steps)
                    frames_elapsed += advanced
                    next_png = env.capture(f"step_{step_idx:04d}.png")
                    after_sha256 = hashlib.sha256(next_png.read_bytes()).hexdigest()

                    screen_diff = compute_screen_diff(current_png, next_png)
                    diff_from_start = compute_screen_diff(initial_png, next_png)
                    effective_change = screen_diff >= EFFECTIVE_DIFF_THRESHOLD
                    policy.observe_outcome(
                        action_summary=decision.action_summary,
                        screen_diff=screen_diff,
                        effective_change=effective_change,
                    )

                    rec = {
                        "scenario_id": sid,
                        "step_index": step_idx,
                        "frame_before": str(current_png.relative_to(run_dir)),
                        "frame_after": str(next_png.relative_to(run_dir)),
                        "frames_advanced": advanced,
                        "emulated_seconds": round(frames_elapsed / GBA_FPS, 3),
                        "raw_output": decision.raw_output,
                        "thought": decision.thought,
                        "action_summary": decision.action_summary,
                        "parsed_ok": decision.parsed_ok,
                        "parse_mode": decision.parse_mode,
                        "error": decision.error,
                        "latency_ms": decision.latency_ms,
                        "reasoning_emitted": decision.reasoning_emitted,
                        "is_noop": decision.is_noop,
                        "screen_diff": screen_diff,
                        "diff_from_start": diff_from_start,
                        "effective_change": effective_change,
                        "after_sha256": after_sha256,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    sc_steps.append(rec)
                    all_step_records.append(rec)
                    dashboard_cases.append(
                        {
                            **rec,
                            "goal": goal,
                            "frame_before_abs": str(current_png),
                            "frame_after_abs": str(next_png),
                        }
                    )

                    current_png = next_png
                    if consecutive_transport_errors >= 5:
                        break

        sc_wall = time.perf_counter() - sc_started
        total_wall += sc_wall
        sc_metrics = _compute_metrics_from_steps(
            sc_steps,
            initial_sha256=initial_sha256,
            wall_seconds=sc_wall,
        )
        total_unique_states += sc_metrics["unique_states"]
        scenario_results[sid] = {
            "title": sc.get("title", sid),
            "category": sc.get("category", ""),
            "goal": goal,
            "state_path": sc["state_path"],
            "budget": {"max_steps": max_steps, "max_game_frames": max_frames},
            "aborted_on_transport_errors": consecutive_transport_errors >= 5,
            "metrics": sc_metrics,
        }

    overall = _compute_metrics_from_steps(
        all_step_records,
        initial_sha256="",
        wall_seconds=total_wall,
    )
    overall["unique_states"] = total_unique_states
    overall["unique_states_per_sec"] = (
        round(total_unique_states / max(0.1, overall["emulated_seconds"]), 4)
        if all_step_records
        else 0.0
    )

    summary: dict[str, Any] = {
        "schema_version": 1,
        "run_id": safe_run_id,
        "run_dir": str(run_dir),
        "suite_id": suite.get("suite_id", "pokemon-firered-ab-v1"),
        "arm_id": policy.arm_id,
        "model_label": policy.model_label,
        "started_at": started_at,
        "completed_at": utc_now_iso(),
        "overall": overall,
        "scenarios": scenario_results,
    }

    if export_dashboard:
        dash_info = _export_benchmark_dashboard(
            cfg=cfg,
            summary=summary,
            all_cases=dashboard_cases,
        )
        summary["dashboard"] = dash_info

    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary
