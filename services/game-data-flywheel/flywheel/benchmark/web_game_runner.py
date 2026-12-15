"""Generic profile-driven web game validation runner and cross-arm comparison."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

from flywheel.config import DEFAULT_CONFIG_DIR, FlywheelConfig
from flywheel.db import utc_now_iso

DEFAULT_HEGEMONY_SUITE_PATH = DEFAULT_CONFIG_DIR / "hegemony_validation_suite.json"
DEFAULT_PUZZLE_2048_SUITE_PATH = DEFAULT_CONFIG_DIR / "puzzle2048_validation_suite.json"
DEFAULT_WEB_GAME_OUT_ROOT = FlywheelConfig().repo_root / "tmp" / "web-game-validation"
SUPPORTED_WEB_GAME_ARMS = frozenset(
    {"heuristic-smoke", "bare-think", "airi-tiered-no-diag", "airi-tiered-full"}
)


def load_web_game_suite(suite_path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate a game-agnostic web validation profile JSON."""
    path = Path(suite_path) if suite_path else DEFAULT_HEGEMONY_SUITE_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Web-game validation suite not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("profileId", "gameId", "entryUrl", "goal"):
        if not str(data.get(key) or "").strip():
            raise ValueError(f"Web-game profile missing required field: {key}")

    safety_policy = data.get("safetyPolicy")
    if isinstance(safety_policy, dict) and isinstance(safety_policy.get("forbiddenTextPatterns"), list):
        return data
    if isinstance(data.get("forbiddenControlPatterns"), list):
        data["safetyPolicy"] = {"forbiddenTextPatterns": list(data["forbiddenControlPatterns"])}
        return data
    raise ValueError("Web-game profile must define safetyPolicy.forbiddenTextPatterns list")


def _normalize_model_base_url(api_url: str) -> str:
    """Normalize an OpenAI-compatible URL for TS runners while preserving `/v1beta/openai`."""
    base = str(api_url).strip().rstrip("/")
    if base.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")]
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    return base.rstrip("/")


def build_web_game_runner_command(
    *,
    repo_root: Path,
    profile_path: Path | str,
    arm_id: str,
    matches: int,
    max_steps: int,
    out_dir: Path,
    api_url: str | None = None,
    model: str | None = None,
    api_key_env: str | None = None,
    thinking_protocol: str | None = None,
    dump_training_trace: bool = False,
    export_dashboard: bool = True,
    dashboard_dir: Path | None = None,
) -> list[str]:
    """Build the `pnpm exec tsx scripts/generic-web-game-validation.ts` CLI invocation."""
    if arm_id not in SUPPORTED_WEB_GAME_ARMS:
        raise ValueError(f"Unsupported web-game validation arm: {arm_id}")
    if arm_id != "heuristic-smoke" and not (api_url and str(api_url).strip()):
        raise ValueError(f"LLM arm {arm_id!r} requires --api-url")

    cmd = [
        "pnpm",
        "exec",
        "tsx",
        str(Path(repo_root) / "scripts" / "generic-web-game-validation.ts"),
        "--profile",
        str(profile_path),
        "--arm",
        arm_id,
        "--matches",
        str(max(1, int(matches))),
        "--max-steps",
        str(max(1, int(max_steps))),
        "--out-dir",
        str(out_dir),
    ]
    if api_url:
        cmd.extend(["--model-base-url", _normalize_model_base_url(api_url)])
    if model:
        cmd.extend(["--model", str(model)])
    if api_key_env:
        cmd.extend(["--api-key-env", str(api_key_env)])
    if thinking_protocol:
        cmd.extend(["--thinking-protocol", str(thinking_protocol)])
    if dump_training_trace:
        cmd.append("--dump-training-trace")
    if not export_dashboard:
        cmd.append("--no-dashboard")
    elif dashboard_dir is not None:
        cmd.extend(["--dashboard-dir", str(dashboard_dir)])
    return cmd


def run_web_game_benchmark(
    *,
    suite_path: Path | str | None,
    cfg: FlywheelConfig,
    run_id: str,
    arm_id: str,
    matches: int = 1,
    max_steps: int = 12,
    api_url: str | None = None,
    model: str | None = None,
    api_key_env: str | None = None,
    thinking_protocol: str | None = None,
    dump_training_trace: bool = False,
    out_root: Path | str | None = None,
    export_dashboard: bool = True,
) -> dict[str, Any]:
    """Execute the TypeScript generic atomic web-game runner and return its structured summary."""
    resolved_suite = Path(suite_path) if suite_path else DEFAULT_HEGEMONY_SUITE_PATH
    load_web_game_suite(resolved_suite)
    root_dir = Path(out_root) if out_root else DEFAULT_WEB_GAME_OUT_ROOT
    run_dir = root_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    dashboard_dir = cfg.dashboard_runs_root / f"web-{run_id}" if export_dashboard else None

    cmd = build_web_game_runner_command(
        repo_root=cfg.repo_root,
        profile_path=resolved_suite,
        arm_id=arm_id,
        matches=matches,
        max_steps=max_steps,
        out_dir=run_dir,
        api_url=api_url,
        model=model,
        api_key_env=api_key_env,
        thinking_protocol=thinking_protocol,
        dump_training_trace=dump_training_trace,
        export_dashboard=export_dashboard,
        dashboard_dir=dashboard_dir,
    )

    exec_cmd = list(cmd)
    local_tsx = cfg.repo_root / "node_modules" / ".bin" / ("tsx.CMD" if os.name == "nt" else "tsx")
    if exec_cmd[:3] == ["pnpm", "exec", "tsx"] and local_tsx.is_file():
        exec_cmd = [str(local_tsx), *exec_cmd[3:]]
    elif exec_cmd and exec_cmd[0] == "pnpm":
        exec_cmd[0] = shutil.which("pnpm") or "pnpm"

    proc = subprocess.run(
        exec_cmd,
        cwd=str(cfg.repo_root),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Web-game validation runner exited with code {proc.returncode}: {proc.stderr or proc.stdout}"
        )

    summary_file = run_dir / "summary.json"
    if not summary_file.is_file():
        raise FileNotFoundError(f"Expected summary.json missing after run: {summary_file}")
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    summary["run_id"] = run_id
    summary["dashboard_dir"] = str(dashboard_dir) if dashboard_dir else None
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _pct(val: float) -> str:
    return f"{float(val) * 100:.1f}%"


def _avg_score_diff(summary: dict[str, Any]) -> float:
    matches = summary.get("matchSummaries") or []
    diffs: list[float] = []
    for item in matches:
        if not isinstance(item, dict):
            continue
        mine = item.get("objectiveScore")
        opp = item.get("opponentObjectiveScore")
        if isinstance(mine, (int, float)) and isinstance(opp, (int, float)):
            diffs.append(float(mine) - float(opp))
        elif isinstance(mine, (int, float)):
            diffs.append(float(mine))
    return round(sum(diffs) / len(diffs), 2) if diffs else 0.0


def compare_web_game_runs(
    run_dirs: Sequence[Path | str],
    out_dir: Path | str,
) -> dict[str, Any]:
    """Compare L1-L4 metrics across web-game benchmark arms and write Markdown/JSON reports."""
    resolved_runs: list[dict[str, Any]] = []
    for raw_dir in run_dirs:
        p = Path(raw_dir)
        summary_file = p if p.name == "summary.json" else (p / "summary.json")
        if not summary_file.is_file():
            raise FileNotFoundError(f"Web-game summary not found: {summary_file}")
        resolved_runs.append(json.loads(summary_file.read_text(encoding="utf-8")))

    if not resolved_runs:
        raise ValueError("At least one web-game run directory is required")

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "# Web Strategy Game Architecture Benchmark Comparison (L1-L4)",
        "",
        f"- Generated At: `{utc_now_iso()}`",
        f"- Game: `{resolved_runs[0].get('displayName', resolved_runs[0].get('gameId', 'unknown'))}`",
        "",
        "| Arm | Matches | Win Rate | Avg Score / Diff | Steps | LLM Calls | Tool Calls | Short-Circuit % | Tier1 / Tier2 | Thinking % | Macros | Diag Triggers | Audit Rej | Illegal Loops | Receipt Closure | Mean Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    normalized_rows: list[dict[str, Any]] = []
    for run in resolved_runs:
        steps = int(run.get("steps", 0))
        short_circuits = int(run.get("shortCircuitCount", 0))
        llm_calls = int(run.get("llmCalls", 0))
        thinking_calls = int(run.get("thinkingCalls", 0))
        sc_pct = _pct(short_circuits / steps) if steps > 0 else "0.0%"
        think_pct = _pct(thinking_calls / llm_calls) if llm_calls > 0 else "0.0%"
        avg_diff = _avg_score_diff(run)
        triggers = run.get("diagnosticTriggers") or []
        tier1 = int(run.get("tier1Count", 0))
        tier2 = int(run.get("tier2Count", 0))
        row = {
            "arm_id": run.get("armId"),
            "matches": int(run.get("matches", 0)),
            "win_rate": float(run.get("winRate", 0.0)),
            "avg_score_diff": avg_diff,
            "steps": steps,
            "llm_calls": llm_calls,
            "dynamic_tool_calls": int(run.get("dynamicToolCalls", 0)),
            "short_circuit_count": short_circuits,
            "tier1_count": tier1,
            "tier2_count": tier2,
            "thinking_calls": thinking_calls,
            "macro_count": int(run.get("macroCount", 0)),
            "diagnostic_triggers": len(triggers),
            "audit_rejections": int(run.get("auditRejections", 0)),
            "illegal_action_loops": int(run.get("illegalActionLoops", 0)),
            "receipt_closure_rate": float(run.get("receiptClosureRate", 1.0)),
            "mean_step_latency_ms": float(run.get("meanStepLatencyMs", 0.0)),
        }
        normalized_rows.append(row)
        lines.append(
            f"| `{row['arm_id']}` | {row['matches']} | {_pct(row['win_rate'])} | {row['avg_score_diff']:+.2f} | "
            f"{row['steps']} | {row['llm_calls']} | {row['dynamic_tool_calls']} | {sc_pct} | "
            f"{tier1} / {tier2} | {think_pct} | {row['macro_count']} | {row['diagnostic_triggers']} | {row['audit_rejections']} | "
            f"{row['illegal_action_loops']} | {_pct(row['receipt_closure_rate'])} | {row['mean_step_latency_ms']:.1f} |"
        )

    report_md = target_dir / "compare-report.md"
    report_json = target_dir / "compare-summary.json"
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload = {
        "generated_at": utc_now_iso(),
        "runs": normalized_rows,
        "report_md": str(report_md),
        "report_json": str(report_json),
    }
    report_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
