"""Generic profile-driven pixel/gamepad validation runner and cross-arm comparison."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

import httpx

from flywheel.benchmark.airi_agent_runner import WslOcrServer
from flywheel.config import DEFAULT_CONFIG_DIR, FlywheelConfig
from flywheel.db import utc_now_iso

DEFAULT_PIXEL_SUITE_PATH = DEFAULT_CONFIG_DIR / "pixel_pokemon_atomic_suite.json"
DEFAULT_PIXEL_GAME_OUT_ROOT = FlywheelConfig().repo_root / "tmp" / "pixel-game-validation"
DEFAULT_PIXEL_OCR_REPO_LINUX = "/home/user/pokemon-agent-runtime/gameplay-mtmoon-l5-v110-20261208"
SUPPORTED_PIXEL_GAME_ARMS = frozenset(
    {"heuristic-smoke", "bare-think", "airi-tiered-no-diag", "airi-tiered-full"}
)


def load_pixel_game_suite(suite_path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate a declarative pixel/gamepad validation suite JSON."""
    path = Path(suite_path) if suite_path else DEFAULT_PIXEL_SUITE_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Pixel-game validation suite not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("suiteId", "driver", "vbamBinary", "romPath"):
        if not str(data.get(key) or "").strip():
            raise ValueError(f"Pixel-game suite missing required field: {key}")

    scenarios = data.get("scenarios")
    if not isinstance(scenarios, list) or len(scenarios) == 0:
        raise ValueError("Pixel-game suite must define a non-empty scenarios list")
    for idx, sc in enumerate(scenarios):
        if not isinstance(sc, dict):
            raise ValueError(f"Pixel-game scenario #{idx} must be a JSON object")
        for key in ("scenarioId", "statePath", "goal"):
            if not str(sc.get(key) or "").strip():
                raise ValueError(f"Pixel-game scenario #{idx} missing required field: {key}")
    return data


def _normalize_model_base_url(api_url: str) -> str:
    """Normalize an OpenAI-compatible URL for TS runners while preserving `/v1beta/openai`."""
    base = str(api_url).strip().rstrip("/")
    if base.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")]
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    return base.rstrip("/")


def build_pixel_game_runner_command(
    *,
    repo_root: Path,
    profile_path: Path | str,
    scenario: str = "all",
    arm_id: str = "airi-tiered-full",
    max_steps: int | None = None,
    out_dir: Path,
    api_url: str | None = None,
    model: str | None = None,
    api_key_env: str | None = None,
    thinking_protocol: str | None = None,
    dump_training_trace: bool = False,
    ocr_url: str | None = None,
    export_dashboard: bool = True,
    dashboard_dir: Path | None = None,
) -> list[str]:
    """Build the `pnpm exec tsx scripts/generic-pixel-game-validation.ts` CLI invocation."""
    if arm_id not in SUPPORTED_PIXEL_GAME_ARMS:
        raise ValueError(f"Unsupported pixel-game validation arm: {arm_id}")
    if arm_id != "heuristic-smoke" and not (api_url and str(api_url).strip()):
        raise ValueError(f"LLM arm {arm_id!r} requires --api-url")

    cmd = [
        "pnpm",
        "exec",
        "tsx",
        str(Path(repo_root) / "scripts" / "generic-pixel-game-validation.ts"),
        "--profile",
        str(profile_path),
        "--scenario",
        str(scenario or "all"),
        "--arm",
        arm_id,
        "--out-dir",
        str(out_dir),
    ]
    if max_steps is not None:
        cmd.extend(["--max-steps", str(max(1, int(max_steps)))])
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
    if ocr_url:
        cmd.extend(["--ocr-url", str(ocr_url).rstrip("/")])
    if not export_dashboard:
        cmd.append("--no-dashboard")
    elif dashboard_dir is not None:
        cmd.extend(["--dashboard-dir", str(dashboard_dir)])
    return cmd


def _resolve_windows_ocr_url(port: int, wsl_distro: str) -> str:
    """Resolve an HTTP URL reachable from Windows for the WSL OCR service."""
    loopback = f"http://127.0.0.1:{port}"
    try:
        resp = httpx.get(f"{loopback}/health", timeout=2.0)
        if resp.status_code == 200 and resp.json().get("ready"):
            return loopback
    except (httpx.HTTPError, ValueError):
        pass

    candidates = [loopback]
    try:
        probe_ip = subprocess.run(
            ["wsl.exe", "-d", wsl_distro, "--", "bash", "-lc", "hostname -I | awk '{print $1}'"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
        wsl_ip = probe_ip.stdout.strip()
        if wsl_ip:
            candidates.append(f"http://{wsl_ip}:{port}")
    except (OSError, subprocess.SubprocessError):
        pass

    for candidate in candidates[1:]:
        try:
            resp = httpx.get(f"{candidate}/health", timeout=2.0)
            if resp.status_code == 200 and resp.json().get("ready"):
                return candidate
        except (httpx.HTTPError, ValueError):
            continue
    raise ConnectionError(
        f"WSL OCR server started on port {port}, but none of {candidates} responded healthy from Windows"
    )


def run_pixel_game_benchmark(
    *,
    suite_path: Path | str | None,
    cfg: FlywheelConfig,
    run_id: str,
    scenario: str = "all",
    arm_id: str = "airi-tiered-full",
    max_steps: int | None = None,
    api_url: str | None = None,
    model: str | None = None,
    api_key_env: str | None = None,
    thinking_protocol: str | None = None,
    dump_training_trace: bool = False,
    ocr_url: str | None = None,
    auto_ocr: bool = False,
    ocr_port: int = 18086,
    out_root: Path | str | None = None,
    export_dashboard: bool = True,
) -> dict[str, Any]:
    """Execute the TypeScript generic atomic pixel/gamepad runner and return its summary."""
    resolved_suite = Path(suite_path) if suite_path else DEFAULT_PIXEL_SUITE_PATH
    suite = load_pixel_game_suite(resolved_suite)
    root_dir = Path(out_root) if out_root else DEFAULT_PIXEL_GAME_OUT_ROOT
    run_dir = root_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    dashboard_dir = cfg.dashboard_runs_root / f"pixel-{run_id}" if export_dashboard else None

    wsl_distro = str(suite.get("wslDistro") or "Ubuntu-24.04")
    effective_ocr_url = ocr_url.rstrip("/") if ocr_url else None

    with contextlib.ExitStack() as stack:
        if auto_ocr and not effective_ocr_url:
            ocr_server = stack.enter_context(
                WslOcrServer(
                    port=ocr_port,
                    wsl_distro=wsl_distro,
                    repo_linux=DEFAULT_PIXEL_OCR_REPO_LINUX,
                )
            )
            effective_ocr_url = _resolve_windows_ocr_url(ocr_server.port, wsl_distro)

        cmd = build_pixel_game_runner_command(
            repo_root=cfg.repo_root,
            profile_path=resolved_suite,
            scenario=scenario,
            arm_id=arm_id,
            max_steps=max_steps,
            out_dir=run_dir,
            api_url=api_url,
            model=model,
            api_key_env=api_key_env,
            thinking_protocol=thinking_protocol,
            dump_training_trace=dump_training_trace,
            ocr_url=effective_ocr_url,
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
                f"Pixel-game validation runner exited with code {proc.returncode}: {proc.stderr or proc.stdout}"
            )

    summary_file = run_dir / "summary.json"
    if not summary_file.is_file():
        raise FileNotFoundError(f"Expected summary.json missing after run: {summary_file}")
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    summary["run_id"] = run_id
    summary["dashboard_dir"] = str(dashboard_dir) if dashboard_dir else None
    summary["ocr_url"] = effective_ocr_url
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _pct(val: float) -> str:
    return f"{float(val) * 100:.1f}%"


def compare_pixel_game_runs(
    run_dirs: Sequence[Path | str],
    out_dir: Path | str,
) -> dict[str, Any]:
    """Compare L1-L4 metrics across pixel/gamepad validation runs and write Markdown/JSON reports."""
    resolved_runs: list[dict[str, Any]] = []
    for raw_dir in run_dirs:
        p = Path(raw_dir)
        summary_file = p if p.name == "summary.json" else (p / "summary.json")
        if not summary_file.is_file():
            raise FileNotFoundError(f"Pixel-game summary not found: {summary_file}")
        resolved_runs.append(json.loads(summary_file.read_text(encoding="utf-8")))

    if not resolved_runs:
        raise ValueError("At least one pixel-game run directory is required")

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "# Pixel / Gamepad Architecture Validation Comparison (L1-L4)",
        "",
        f"- Generated At: `{utc_now_iso()}`",
        f"- Suite: `{resolved_runs[0].get('displayName', resolved_runs[0].get('suiteId', 'unknown'))}`",
        "",
        "| Run / Arm | Scenario | Completed | Steps | LLM Calls | Tool Calls | Tier1 / Tier2 | Thinking % | Macros | Diag Triggers | Audit Rej | Illegal Loops | Parse Fail | Receipt Closure | Mean Latency (ms) |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    normalized_rows: list[dict[str, Any]] = []
    for run in resolved_runs:
        steps = int(run.get("steps", 0))
        llm_calls = int(run.get("llmCalls", 0))
        thinking_calls = int(run.get("thinkingCalls", 0))
        think_pct = _pct(thinking_calls / llm_calls) if llm_calls > 0 else "0.0%"
        triggers = run.get("diagnosticTriggers") or []
        tier1 = int(run.get("tier1Count", 0))
        tier2 = int(run.get("tier2Count", 0))
        scenarios_run = int(run.get("scenariosRun", 0))
        completed_count = int(run.get("completedCount", 0))
        label = str(run.get("run_id") or run.get("runId") or run.get("armId") or "unknown")
        row = {
            "label": label,
            "arm_id": run.get("armId"),
            "scenario_filter": run.get("scenarioFilter", "all"),
            "scenarios_run": scenarios_run,
            "completed_count": completed_count,
            "steps": steps,
            "llm_calls": llm_calls,
            "dynamic_tool_calls": int(run.get("dynamicToolCalls", 0)),
            "tier1_count": tier1,
            "tier2_count": tier2,
            "thinking_calls": thinking_calls,
            "macro_count": int(run.get("macroCount", 0)),
            "diagnostic_triggers": len(triggers),
            "audit_rejections": int(run.get("auditRejections", 0)),
            "illegal_action_loops": int(run.get("illegalActionLoops", 0)),
            "parse_failures": int(run.get("parseFailures", 0)),
            "receipt_closure_rate": float(run.get("receiptClosureRate", 1.0)),
            "mean_step_latency_ms": float(run.get("meanStepLatencyMs", 0.0)),
        }
        normalized_rows.append(row)
        lines.append(
            f"| `{label}` (`{row['arm_id']}`) | `{row['scenario_filter']}` | "
            f"{completed_count}/{scenarios_run} | {row['steps']} | {row['llm_calls']} | "
            f"{row['dynamic_tool_calls']} | {tier1} / {tier2} | {think_pct} | "
            f"{row['macro_count']} | {row['diagnostic_triggers']} | {row['audit_rejections']} | "
            f"{row['illegal_action_loops']} | {row['parse_failures']} | "
            f"{_pct(row['receipt_closure_rate'])} | {row['mean_step_latency_ms']:.1f} |"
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
